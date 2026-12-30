"""Decode-only hybrid VAE for step1 — decoder graph owned by this module (no hybrid_vae wrapper)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional

import torch
from diffusers.configuration_utils import ConfigMixin
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils.accelerate_utils import apply_forward_hook

from ...utils.torch_utils import cuda_inference_amp_dtype
from ..configuration_utils import constructor_parameters, validate_config
from ...nn.vae import (
    HybridField,
    HybridOccupancyDecoder,
    HybridTransformerDecoder,
    HybridUpsampler,
)
from ...nn.vae.decode import GeometryDecodeBackend


class AutoencoderHybrid(ModelMixin, ConfigMixin):
    """Geometry VAE (coarse + detail): decoder / occ / upsampler / field only (no encoder submodule)."""

    _no_split_modules = ["HybridTransformerDecoder", "HybridUpsampler"]

    def __init__(self, vae_inference_config: dict, decode_repr_config: dict):
        super().__init__()
        allowed = set().union(*(constructor_parameters(module) for module in (
            HybridTransformerDecoder, HybridOccupancyDecoder, HybridUpsampler, HybridField,
        ))) - {"field_dim", "fine_res"}
        model_config = validate_config(
            vae_inference_config,
            allowed=allowed | {"key_fix", "key_bcc", "res_fix", "latent_res",
                               "max_points", "occ_threshold"},
            name="vae_inference_config",
        )
        decode_config = validate_config(
            decode_repr_config,
            allowed={"fmc_iso", "fmc_cell_repair", "grid_res"},
            name="decode_repr_config",
        )
        self.register_to_config(
            vae_inference_config=model_config, decode_repr_config=decode_config,
        )
        up_dims = model_config.get("up_dims", (768, 384, 192))
        res = int(model_config.get("res", 128))
        fine_res = res << (len(up_dims) - 1)

        self.decoder = HybridTransformerDecoder(**model_config)
        self.occ_decoder = HybridOccupancyDecoder(**model_config)
        self.upsampler = HybridUpsampler.from_vae_inference_config(model_config)
        self.field = HybridField(
            field_dim=up_dims[-1],
            fine_res=fine_res,
            **{key: value for key, value in model_config.items() if key not in ("fine_res", "field_dim")},
        )
        self.res_fix = int(model_config.get("res_fix", 24))
        self._occ_res = int(model_config.get("occ_res", 128))
        self._occ_threshold = float(model_config.get("occ_threshold", 0.0))
        self._decode_backend = None

    def _ensure_decode_backend(self) -> None:
        if self._decode_backend is not None:
            self._decode_backend.device = self.device
            dtype = cuda_inference_amp_dtype(self.dtype)
            self._decode_backend.dtype = dtype
            self._decode_backend.fp16 = dtype in (torch.float16, torch.bfloat16)
            self._decode_backend.mesh_extractor.amp_dtype = dtype
            return
        self._decode_backend = GeometryDecodeBackend(
            vae_inference_config=dict(self.config.vae_inference_config),
            decode_repr_config=dict(self.config.decode_repr_config),
            decoder=self.decoder,
            occ_decoder=self.occ_decoder,
            upsampler=self.upsampler,
            field=self.field,
            device=self.device,
            dtype=cuda_inference_amp_dtype(self.dtype),
        )

    def _autocast(self, device=None):
        device = self.device if device is None else device
        if device.type != "cuda":
            return nullcontext()
        amp_dtype = cuda_inference_amp_dtype(self.dtype)
        return torch.amp.autocast(enabled=True, dtype=amp_dtype, device_type="cuda")

    @apply_forward_hook
    def decode(
        self,
        latents: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ):
        self._ensure_decode_backend()
        with self._autocast(latents.device):
            output = self._decode_backend.decode_latents(latents, key_pcd=positions)
        if not return_dict:
            return (output.vertices, output.faces)
        return output

    @apply_forward_hook
    def occupancy(
        self,
        latents: List[torch.Tensor],
        chunk_size: int = 1 << 18,
        *,
        resolution: Optional[int] = None,
        occ_threshold: Optional[float] = None,
    ) -> List[torch.Tensor]:
        from ...runtime.mesh_utils import get_bcc

        device = self.device
        res = int(resolution if resolution is not None else self._occ_res)
        threshold = float(occ_threshold if occ_threshold is not None else self._occ_threshold)
        positions = get_bcc(device, self.res_fix // 2).view(1, -1, 3)
        axis = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / res * 2 - 1
        points = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).view(-1, 3)
        volumes = []
        for latent in latents:
            with self._autocast():
                feats = self.decoder(latent.to(device), positions)["feats"]
                logits = torch.cat([
                    self.occ_decoder(positions, feats, chunk, [slice(None)])
                    for chunk in points.split(chunk_size)
                ])
            volumes.append(torch.sigmoid(logits.float().view(-1) - threshold).view(res, res, res))
        return volumes

    def forward(self, latents, positions=None, return_dict: bool = True):
        return self.decode(latents, positions, return_dict)
