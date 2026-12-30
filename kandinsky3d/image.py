"""Reference image preparation: segmentation, conditioning canvas and DINOv3 tokens."""

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

LEADING_TOKENS = 5  # class token and four registers


def prepare_canvas(rgba: np.ndarray, res: int, *, recenter: bool, obj_scale: float) -> np.ndarray:
    """RGBA uint8 [H, W, 4] to a float32 [res, res, 4] canvas: white background, alpha last.

    With recenter, the alpha bounding box is rescaled to obj_scale of the canvas and centered
    (only when the object does not touch the border).
    """
    img, mask = rgba[..., :3], rgba[..., -1:]
    if img.shape[:2] != (res, res):
        img = cv2.resize(img, (res, res), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (res, res), interpolation=cv2.INTER_LINEAR)[..., None]

    img, mask = img.astype(np.float32) / 255, mask.astype(np.float32) / 255
    img = np.concatenate([img * mask + (1 - mask), mask], axis=-1)

    coords = np.nonzero(mask[..., 0] > 0)
    if len(coords[0]) == 0:
        raise ValueError("Conditioning image has an empty alpha mask")
    x0, x1 = coords[1].min(), coords[1].max()
    y0, y1 = coords[0].min(), coords[0].max()
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        raise ValueError("Invalid foreground mask")

    if recenter and x0 > 0 and y0 > 0 and x1 < res - 1 and y1 < res - 1:
        result = np.full((res, res, 3), 255, dtype=np.uint8)
        result = np.concatenate([result, np.zeros((res, res, 1), dtype=np.uint8)], axis=-1)
        obj_res = int(res * obj_scale)
        scale = obj_res / max(y1 - y0, x1 - x0)
        hh, ww = max(1, int((y1 - y0) * scale)), max(1, int((x1 - x0) * scale))
        if hh < 1 or ww < 1:
            raise ValueError("Conditioning alpha crop is degenerate")
        xx0, yy0 = (res - ww) // 2, (res - hh) // 2
        result[yy0 : yy0 + hh, xx0 : xx0 + ww] = cv2.resize(
            np.round(img[y0 : y1 + 1, x0 : x1 + 1] * 255).astype(np.uint8),
            (ww, hh),
            interpolation=cv2.INTER_AREA,
        )
        img = result.astype(np.float32) / 255
    return img


class BackgroundRemover:
    """BiRefNet foreground segmentation, on the GPU only while it runs."""

    def __init__(self, local_files_only=False):
        from transformers import AutoModelForImageSegmentation

        self.model = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", trust_remote_code=True, local_files_only=local_files_only,
        ).eval()

    def __call__(self, image: Image.Image, device) -> Image.Image:
        from torchvision import transforms

        rgb = image.convert("RGB")
        transform = transforms.Compose([
            transforms.Resize((1024, 1024)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.model.to(device)
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                alpha = self.model(transform(rgb).unsqueeze(0).to(device))[-1].sigmoid()[0, 0].cpu()
        finally:
            self.model.cpu()
        rgb.putalpha(transforms.ToPILImage()(alpha).resize(rgb.size))
        return rgb


class ImageEncoder(torch.nn.Module):
    """DINOv3 ViT-H+/16 tokens before its final norm, with the rotary embedding Kandinsky3D was trained with."""

    def __init__(self, model_id, *, local_files_only=False, subfolder=""):
        super().__init__()
        from transformers import DINOv3ViTModel

        # The checkpoints expect fp32 weights under bf16 autocast.
        self.backbone = DINOv3ViTModel.from_pretrained(
            model_id, dtype=torch.float32, local_files_only=local_files_only, subfolder=subfolder,
        ).eval()

    def _rope(self, patches, device):
        config = self.backbone.config
        head_dim = config.hidden_size // config.num_attention_heads
        exponents = 2 * torch.arange(head_dim // 4, dtype=torch.float32) / (head_dim // 2)
        periods = (config.rope_theta ** exponents).to(device)
        axis = torch.arange(0.5, patches, dtype=torch.float32, device=device) / patches
        coords = 2.0 * torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).flatten(0, 1) - 1.0
        angles = (2 * math.pi * coords[:, :, None] / periods).flatten(1, 2).tile(2)
        return angles.cos(), angles.sin()

    def forward(self, canvas, *, size, mask_image, luma):
        """Return (tokens, positions in [-1, 1]) of a [1, 4, H, W] canvas.

        With mask_image, patches without any foreground are dropped.
        """
        image = F.interpolate(canvas.float(), size=(size, size), mode="bilinear", align_corners=False)
        device, patches = image.device, size // 16
        keep = torch.ones(patches * patches, dtype=torch.bool, device=device)
        if mask_image:
            keep = (image[0, 3] >= 1 / 255).view(patches, 16, patches, 16).any(dim=3).any(dim=1).view(-1)
        rgb = image[:, :3]
        if luma:
            gray = 0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]
            rgb = gray[:, None].expand(-1, 3, -1, -1)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        rope = self._rope(patches, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.backbone.embeddings((rgb - mean) / std)
            # Depending on the transformers version, the blocks sit on the backbone or on a nested encoder.
            for block in getattr(self.backbone, "model", self.backbone).layer:
                tokens = block(tokens, position_embeddings=rope)
        tokens = F.layer_norm(tokens[0].float(), tokens.shape[-1:], eps=1e-6)

        axis = torch.arange(patches, device=device, dtype=torch.float32) + 0.5
        grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).view(-1, 2)
        lead = LEADING_TOKENS
        features = torch.cat((tokens[:lead], tokens[lead:][keep]))
        positions = torch.cat((grid.new_zeros(lead, 2), grid[keep] / patches * 2 - 1))
        return features, positions
