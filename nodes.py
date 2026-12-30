"""ComfyUI nodes for Kandinsky3D: generate a detailed mesh from one image."""

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import SafetensorError, safe_open

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import IO, Types
from comfy_extras.nodes_save_3d import pack_variable_mesh_batch

from .kandinsky3d.pipeline import MODELS, OFFLOAD_MODES, WEIGHTS, Kandinsky3DPipeline, free_memory

log = logging.getLogger("ComfyUI-Kandinsky3D")

MODEL_FOLDER = "Kandinsky3D"
folder_paths.add_model_folder_path(MODEL_FOLDER, os.path.join(folder_paths.models_dir, MODEL_FOLDER))

# Models offered in the loader even before they are downloaded: folder name -> Hugging Face repository.
HF_MODELS = {"Kandinsky3D-geo": "ai-forever/Kandinsky3D-geo"}
DEFAULT_MODEL = "Kandinsky3D-geo"
MODEL_FILES = ["*.json", "*.safetensors"]
DINOV3 = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DINOV3_MIRROR = "visualbruno/dinov3-vith16plus-pretrain-lvd1689m"  # ungated, byte-identical copy of DINOV3
BIREFNET = "ZhengPeng7/BiRefNet"
# Detail latents per resolution. 32768 is the trained count, for a 2048³ surface; the others scale it
# with the surface area.
RESOLUTIONS = {"2048": 32768, "1536": 18432, "1024": 8192}
# VRAM freed from other ComfyUI models before generating (measured peak plus headroom).
VRAM_REQUIRED = 14 * 1024**3

Kandinsky3DModel = IO.Custom("KANDINSKY3D_MODEL")


def _is_model(path):
    """Whether ``path`` holds a complete model. Opening a safetensors file fails if it is cut short."""
    if not (path / "model_index.json").is_file():
        return False
    try:
        for name in MODELS:
            if not (path / name / "config.json").is_file():
                return False
            with safe_open(path / name / WEIGHTS, framework="pt"):
                pass
    except (OSError, SafetensorError):
        return False
    return True


def _local_models():
    """Map folder name -> path for every Kandinsky3D model under the configured model folders."""
    found = {}
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        root = Path(root)
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name not in found and _is_model(child):
                found[child.name] = child
    return found


def _ensure_model(name):
    """Return the folder of model ``name``, downloading it into models/Kandinsky3D/ when it is not there."""
    path = _local_models().get(name)
    if path is not None:
        return path
    if name not in HF_MODELS:
        raise FileNotFoundError(f"Kandinsky3D model folder '{name}' not found in models/{MODEL_FOLDER}/")
    from huggingface_hub import snapshot_download

    target = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0]) / name
    log.info("Downloading %s to %s", HF_MODELS[name], target)
    # Files already in the Hugging Face cache are copied instead of downloaded again.
    snapshot_download(HF_MODELS[name], local_dir=target, allow_patterns=MODEL_FILES)
    if not _is_model(target):
        raise FileNotFoundError(f"Download of {HF_MODELS[name]} to {target} is incomplete")
    return target


def _in_hf_cache(repo_id):
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo_id, "config.json"), str)


def _to_pil(image, mask):
    """Convert one ComfyUI IMAGE item (H, W, C) and optional MASK (H, W) to PIL.

    A mask (foreground = 1) or a 4th image channel becomes the alpha channel. The result is RGB when
    there is neither, or when the mask is a single value: Load Image sends a blank mask for images
    without transparency.
    """
    pixels = (image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    rgb = pixels[..., :3]
    if mask is not None:
        height, width = pixels.shape[:2]
        if mask.shape[-2:] != (height, width):
            mask = F.interpolate(mask[None, None].float(), size=(height, width), mode="bilinear")[0, 0]
        alpha = (mask.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    elif pixels.shape[-1] == 4:
        alpha = pixels[..., 3]
    else:
        return Image.fromarray(rgb)
    if alpha.min() == alpha.max():
        return Image.fromarray(rgb)
    return Image.fromarray(np.dstack((rgb, alpha)))


def _mesh_output(results):
    vertices = [torch.from_numpy(np.asarray(result.vertices, dtype=np.float32)) for result in results]
    faces = [torch.from_numpy(np.asarray(result.faces, dtype=np.int64)) for result in results]
    if len(results) == 1:
        return Types.MESH(vertices[0][None], faces[0][None])
    return pack_variable_mesh_batch(vertices, faces)


class Kandinsky3DModelLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Kandinsky3DModelLoader",
            display_name="Load Kandinsky3D Model",
            category="Kandinsky3D",
            description=(
                "Prepares a Kandinsky3D geometry model from a folder in models/Kandinsky3D/. If "
                "Kandinsky3D-geo is not there, it is downloaded from Hugging Face (15 GB). Weights are only read when a "
                "generation needs them."
            ),
            inputs=[
                IO.Combo.Input(
                    "model", options=list(dict.fromkeys([*HF_MODELS, *_local_models()])), default=DEFAULT_MODEL,
                    tooltip=f"Folder in models/{MODEL_FOLDER}/. Kandinsky3D-geo is downloaded if missing.",
                ),
                IO.Combo.Input(
                    "precision", options=["auto", "int8"], default="auto",
                    tooltip="auto: keep the stored format (FP16, or INT8 for a converted model). "
                            "int8: convert the detail transformer to INT8 while loading. Sampling then needs about "
                            "4 GB less VRAM and is slightly slower; decoding still needs about 10 GB.",
                ),
                IO.Combo.Input(
                    "offload", options=list(OFFLOAD_MODES), default="model",
                    tooltip="Only the active model is on the GPU. model: the others wait in RAM. "
                            "disk: models are read from disk when needed and freed after (least RAM, slower).",
                ),
            ],
            outputs=[Kandinsky3DModel.Output(display_name="kandinsky3d_model")],
        )

    @classmethod
    def execute(cls, model, precision, offload) -> IO.NodeOutput:
        path = _ensure_model(model)
        recorded = json.loads((path / "model_index.json").read_text(encoding="utf-8")).get("dino_model_id", DINOV3)
        # Meta's DINOv3 repository is gated: use a cached copy of it, else the ungated mirror.
        encoder = DINOV3_MIRROR if recorded == DINOV3 and not _in_hf_cache(DINOV3) else recorded
        log.info("Loading Kandinsky3D from %s (precision %s, offload %s)", path, precision, offload)
        return IO.NodeOutput(Kandinsky3DPipeline(
            path, image_encoder=encoder, int8_weights=precision == "int8", offload=offload,
            # Skip Hugging Face update checks when every helper model is already cached.
            local_files_only=_in_hf_cache(encoder) and _in_hf_cache(BIREFNET),
        ).to(mm.get_torch_device()))


class Kandinsky3DImageToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Kandinsky3DImageToMesh",
            display_name="Kandinsky3D Image to Mesh",
            category="Kandinsky3D",
            description="Generates a detailed, untextured mesh from one image of an object.",
            inputs=[
                Kandinsky3DModel.Input("kandinsky3d_model"),
                IO.Image.Input("image", tooltip="Reference image. Each batch item produces one mesh."),
                IO.Combo.Input(
                    "resolution", options=list(RESOLUTIONS), default="2048",
                    tooltip="Amount of surface detail (32768, 18432 or 8192 latents). 2048 is what the model was "
                            "trained for. 1536 is about twice as fast, with softer small patterns. 1024 is a rough "
                            "preview.",
                ),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                IO.Int.Input("steps", default=10, min=1, max=100,
                             tooltip="Sampling steps of the detail stage. Upstream uses 30; 10 is very close to it."),
                IO.Int.Input("coarse_steps", default=20, min=1, max=100,
                             tooltip="Sampling steps of the coarse stage, which sets the overall shape. Upstream uses "
                                     "50; 20 gives a slightly different shape of similar quality."),
                IO.Float.Input("guidance_scale", default=3.0, min=0.0, max=20.0, step=0.1,
                               tooltip="How closely both stages follow the image. 0 turns guidance off, which "
                                       "is faster."),
                IO.Int.Input("target_faces", default=600000, min=10000, max=5000000, step=10000,
                             tooltip="The mesh is simplified to about this many triangles."),
                IO.Mask.Input("mask", optional=True,
                              tooltip="White is the object. Without a mask, or with a blank one, the background is "
                                      "removed with BiRefNet. Load Image's MASK needs an Invert Mask first."),
            ],
            outputs=[IO.Mesh.Output(display_name="mesh"), IO.Image.Output(display_name="conditioning_image")],
        )

    @classmethod
    def execute(cls, kandinsky3d_model, image, resolution, seed, steps, coarse_steps, guidance_scale, target_faces,
                mask=None) -> IO.NodeOutput:
        pipe = kandinsky3d_model
        masks = None if mask is None else mask.reshape(-1, *mask.shape[-2:])
        if masks is not None and len(masks) not in (1, len(image)):
            raise ValueError(f"mask has {len(masks)} items; use 1 or {len(image)} to match the image.")
        device = mm.get_torch_device()
        pipe.to(device)
        pbar = comfy.utils.ProgressBar(len(image) * (steps + coarse_steps))
        meshes, previews = [], []
        for index in range(len(image)):
            # Make room: other ComfyUI models leave the GPU if Kandinsky3D needs the space.
            mm.free_memory(VRAM_REQUIRED, device)
            mm.soft_empty_cache()
            try:
                source = _to_pil(image[index], None if masks is None else masks[index % len(masks)])
                if source.mode != "RGBA":
                    source = pipe.remove_background(source)
                mesh, preview = pipe(
                    source, seed=(seed + index) % 2**64, steps=steps, coarse_steps=coarse_steps,
                    guidance_scale=guidance_scale, num_tokens=RESOLUTIONS[resolution], target_faces=target_faces,
                    on_step=lambda: pbar.update(1),
                    check_interrupt=mm.throw_exception_if_processing_interrupted,
                )
            finally:
                free_memory()
            log.info("Kandinsky3D mesh %d/%d: %d vertices, %d faces", index + 1, len(image),
                     len(mesh.vertices), len(mesh.faces))
            meshes.append(mesh)
            previews.append(preview)
        return IO.NodeOutput(_mesh_output(meshes), torch.stack(previews))


NODES = [Kandinsky3DModelLoader, Kandinsky3DImageToMesh]
