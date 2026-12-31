"""Image to mesh with Kandinsky3D: a coarse stage gives the overall shape, a detail stage refines it.

Only one model is on the GPU at a time. The staging, sampling and decoding follow the upstream
Kandinsky3DGeometryPipeline; weights are read directly because its diffusers loader cannot find
model classes that live inside a custom node.
"""

import gc
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.utils.stateless import _reparametrize_module

from . import int8
from .image import BackgroundRemover, ImageEncoder, prepare_canvas
from .mesh_processor import coarse_mesh_to_anchors, rotate_vertices
from .models.autoencoders.autoencoder_hybrid import AutoencoderHybrid
from .models.transformers.transformer_hybrid_flow import HybridFlowTransformerModel
from .ops.mesh import simplify
from .sampling import sample_flow_latents
from .schedulers import KandinskyFlowMatchEulerScheduler

log = logging.getLogger("ComfyUI-Kandinsky3D")

WEIGHTS = "diffusion_pytorch_model.safetensors"
MODELS = {
    "coarse_transformer": HybridFlowTransformerModel,
    "coarse_vae": AutoencoderHybrid,
    "transformer": HybridFlowTransformerModel,
    "vae": AutoencoderHybrid,
}
OFFLOAD_MODES = ("model", "disk")
# The detail transformer is the largest model. The others need less VRAM than it does in INT8, so converting
# the coarse one would only change the overall shape.
INT8_MODEL = "transformer"
# Only extreme meshes are reduced, to this many faces: a leafy tree has over 100 million, too many for ComfyUI's
# Decimate Mesh on 16 GB. Other objects usually have 10 to 20 million.
MAX_FACES = 20_000_000
ANCHOR_SEED = 42  # upstream samples the detail anchors with a fixed seed


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _checkpoint(path):
    """Read the inference weights as fp16; older checkpoints prefix names and include training-only heads."""
    state = {}
    for key, tensor in load_file(path).items():
        key = key.removeprefix("dit.").removeprefix("vae.")
        if key.startswith(("encoder.", "field.out_grad.")):
            continue
        state[key] = tensor.half() if tensor.is_floating_point() else tensor
    return state


class Kandinsky3DPipeline:
    def __init__(self, repo, *, image_encoder, int8_weights=False, offload="model", local_files_only=False):
        """repo: model folder. image_encoder: DINOv3 repository or folder.

        int8_weights: convert the detail transformer to INT8 when it is read.
        offload: "model" keeps models in RAM between stages and runs, "disk" reads them again each time.
        """
        if offload not in OFFLOAD_MODES:
            raise ValueError(f"offload must be one of {OFFLOAD_MODES}, got {offload!r}")
        self.repo = Path(repo)
        self.image_encoder = image_encoder
        self.int8_weights = int8_weights
        self.offload = offload
        self.local_files_only = local_files_only
        self.device = torch.device("cuda")
        self._canvas = _read_json(self.repo / "image_processor" / "preprocessor_config.json")
        self._models = {}

    def to(self, device):
        self.device = torch.device(device)
        return self

    def _read_model(self, name):
        folder = self.repo / name
        config = {key: value for key, value in _read_json(folder / "config.json").items() if not key.startswith("_")}
        with torch.device("meta"):
            model = MODELS[name](**config)
        state = _checkpoint(folder / WEIGHTS)
        int8.prepare(model, state)
        model.load_state_dict(state, strict=True, assign=True)
        if self.int8_weights and name == INT8_MODEL:
            int8.to_int8(model, self.device)
        return model.eval().requires_grad_(False)

    def _model(self, name):
        model = self._models.get(name)
        if model is None:
            if name == "image_encoder":
                model = ImageEncoder(self.image_encoder, local_files_only=self.local_files_only)
            elif name == "background_remover":
                model = BackgroundRemover(self.local_files_only)
            else:
                model = self._read_model(name)
            if self.offload == "model":
                self._models[name] = model
        return model

    @contextmanager
    def _stage(self, name):
        """Yield model `name` with its weights on the GPU, without moving the CPU copy."""
        started = time.perf_counter()
        model = self._model(name)
        # Blocks cached by the previous stage can push this one past the physical VRAM.
        torch.cuda.empty_cache()
        weights = {key: tensor.to(self.device, non_blocking=True)
                   for key, tensor in (*model.named_parameters(), *model.named_buffers())}
        with _reparametrize_module(model, weights, strict=True, stack_weights=True):
            yield model
        log.info("Kandinsky3D %s: %.0f s", name, time.perf_counter() - started)

    def remove_background(self, image):
        """Return image as RGBA, with the foreground segmented by BiRefNet."""
        return self._model("background_remover")(image, self.device)

    def _sample(self, name, condition, positions, *, steps, guidance_scale, seed, on_step, check_interrupt):
        folder = "scheduler" if name == "transformer" else "coarse_scheduler"
        scheduler = KandinskyFlowMatchEulerScheduler.from_config(_read_json(self.repo / folder / "scheduler_config.json"))
        features, image_positions = condition
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with self._stage(name) as model:
            # A full-resolution step takes many seconds, so look for a cancel request before every block.
            hooks = [] if check_interrupt is None else [
                block.register_forward_pre_hook(lambda *_: check_interrupt()) for block in model.flow.blocks
            ]
            try:
                return sample_flow_latents(
                    model, image_embeds=[features], image_positions=[image_positions], image_token=None,
                    key_pcd=positions, generator=generator, scheduler=scheduler,
                    num_inference_steps=steps, guidance_scale=guidance_scale,
                    callback=None if on_step is None else lambda *_: on_step(),
                )
            finally:
                for hook in hooks:
                    hook.remove()

    @torch.inference_mode()
    def __call__(self, image, *, seed=42, steps=None, coarse_steps=None, guidance_scale=None, num_tokens=None,
                 on_step=None, check_interrupt=None):
        """Generate one mesh from an RGBA PIL image. Return (vertices, faces, conditioning image [H, W, 3]).

        The mesh is the full-resolution surface, in RAM, with at most about MAX_FACES triangles.

        num_tokens: exact number of detail latents (32768 in the checkpoint); fewer are faster and less detailed.
        None takes the checkpoint's value for steps and guidance.
        on_step is called after every sampling step of both stages; check_interrupt may raise to cancel.
        """
        if image.mode != "RGBA":
            raise ValueError("The image must be RGBA with its background removed.")
        with torch.cuda.device(self.device):
            canvas = prepare_canvas(
                np.asarray(image, dtype=np.uint8), int(self._canvas["resolution"]),
                recenter=bool(self._canvas["recenter"]), obj_scale=float(self._canvas["obj_scale"]),
            )
            # Upstream rounds the canvas to fp16.
            pixels = torch.from_numpy(canvas).to(self.device, torch.float16).movedim(-1, 0)[None]
            conditions, dit = {}, {}
            with self._stage("image_encoder") as encoder:
                for name in ("coarse_transformer", "transformer"):
                    dit[name] = _read_json(self.repo / name / "config.json")["dit_config"]
                    conditions[name] = encoder(
                        pixels, size=int(dit[name]["img_res"]), mask_image=bool(dit[name]["mask_image"]),
                        luma=bool(dit[name]["luma"]),
                    )
            del pixels
            options = dict(guidance_scale=guidance_scale, seed=seed, on_step=on_step, check_interrupt=check_interrupt)

            latents = self._sample("coarse_transformer", conditions["coarse_transformer"], None,
                                   steps=coarse_steps, **options)
            with self._stage("coarse_vae") as vae:
                coarse = vae.decode(latents)
            anchors = coarse_mesh_to_anchors(
                coarse.vertices[0], coarse.faces[0], vox_res=int(dit["transformer"]["res"]),
                n_queries=int(num_tokens or dit["transformer"]["latent_res"]),
                voxel_generator=torch.Generator(device=self.device).manual_seed(ANCHOR_SEED),
            ).key_pcd
            del coarse, latents

            latents = self._sample("transformer", conditions["transformer"], anchors, steps=steps, **options)
            if check_interrupt is not None:
                check_interrupt()
            with self._stage("vae") as vae:
                detail = vae.decode(latents, anchors)
            vertices, faces = detail.vertices[0], detail.faces[0]
            del detail, latents, anchors
            if len(faces) < 4 or not torch.isfinite(vertices).all():
                raise RuntimeError("Geometry decode returned an empty or invalid mesh")
            if len(faces) > MAX_FACES:
                log.info("Kandinsky3D: reducing a very dense mesh of %d faces", len(faces))
                torch.cuda.empty_cache()
                vertices, faces = simplify(vertices, faces, MAX_FACES, max_iters=512)
            vertices, faces = rotate_vertices(vertices).cpu(), faces.cpu()
        return vertices, faces, torch.from_numpy(canvas[..., :3]).float()
