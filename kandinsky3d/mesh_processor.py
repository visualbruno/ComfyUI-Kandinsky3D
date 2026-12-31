"""Mesh steps between the two stages: coarse mesh to detail anchors."""

import logging
import math
from dataclasses import dataclass
from typing import Optional

import torch
import trimesh

log = logging.getLogger("ComfyUI-Kandinsky3D")

# Detail-frame margin after coarse surface normalization.
SOURCE_SHRINK = 1 - 2 * math.sqrt(3) / 256
SOURCE_EPS_FACTOR = 1 - 1e-6
SOURCE_MARGIN = SOURCE_SHRINK * SOURCE_EPS_FACTOR


def get_vox_queries(vox_idx, n_queries: int = 4096, res: int = 128, generator=None):
    """Exactly n_queries voxel centers in [-1, 1]: FPS when there are more, dilation when fewer."""
    from .runtime.mesh_utils import fps_large
    from .ops.mesh import dilate_coords, voxel_fps

    vox_idx = vox_idx.int().unique(dim=0)
    vox_pcd = (vox_idx.float() + 0.5) / res * 2 - 1
    log.info("Kandinsky3D: %d tokens for %d surface cells", n_queries, len(vox_idx))

    if len(vox_pcd) >= n_queries:
        fps_idx = voxel_fps(vox_idx, n_queries, res)
        if not fps_idx.numel():
            fps_idx = fps_large(vox_pcd, n_fps=n_queries, start_idx=0)
        vox_pcd = vox_pcd[fps_idx]
        vox_idx = vox_idx[fps_idx]
    else:
        while len(vox_pcd) < n_queries:
            vox_dil = dilate_coords(
                torch.cat([torch.zeros_like(vox_idx[:, :1]), vox_idx], dim=1),
                dilate=1, grid_res=res
            )[:, 1:]

            res_offset = torch.tensor([res * res, res, 1], device=vox_dil.device, dtype=torch.int32)
            exist_idx = torch.searchsorted(
                vox_idx.mul(res_offset).sum(dim=-1, dtype=torch.int32),
                vox_dil.mul(res_offset).sum(dim=-1, dtype=torch.int32),
                out_int32=True
            ).clamp(min=0, max=len(vox_idx) - 1)
            new_idx = vox_dil[~(vox_idx[exist_idx] == vox_dil).all(dim=-1)]

            if len(new_idx) > n_queries - len(vox_pcd):
                new_idx = new_idx[torch.randperm(len(new_idx), device=new_idx.device, dtype=torch.int32,
                                                 generator=generator)[:n_queries - len(vox_pcd)]]

            vox_idx = torch.cat([vox_idx, new_idx]).unique(dim=0)
            vox_pcd = (vox_idx.float() + 0.5) / res * 2 - 1

    return vox_pcd


@torch.no_grad()
def surface_rms(vertices, faces, chunk_size: int = 1 << 20):
    """Training normalization: surface centroid and maximum coordinate radius."""
    v = vertices.double()
    origin = v.mean(0)
    area = v.new_zeros(())
    first = v.new_zeros(3)
    for chunk in faces.split(chunk_size):
        tri = v[chunk.long()] - origin
        weights = torch.linalg.vector_norm(
            torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1
        ) * 0.5
        area += weights.sum()
        first += (weights[:, None] * tri.sum(1) / 3).sum(0)
    shift = first / area + origin
    radius = (v - shift).abs().amax()
    return shift.float(), radius.float()


def rotate_vertices(verts):
    rot = torch.tensor([
            [1, 0, 0],
            [0, 0, 1],
            [0, -1, 0]
    ], device=verts.device, dtype=torch.float32)
    verts = verts @ rot.transpose(0, 1)

    # Extra turn that aligns the front with the image.
    rot = torch.tensor([
            [0, 0, -1],
            [0, 1, 0],
            [1, 0, 0]
            ], device=verts.device, dtype=torch.float32)
    verts = verts @ rot.transpose(0, 1)
    return verts


@dataclass
class DetailAnchors:
    """Detail-stage anchor points derived from the coarse mesh.

    key_pcd [1, N, 3] lies in the detail frame; points of the coarse frame map to it as
    (p - shift) * scale * margin. coarse_mesh is the normalized coarse mesh in the export frame.
    """

    key_pcd: torch.Tensor
    shift: torch.Tensor
    scale: torch.Tensor
    margin: torch.Tensor
    coarse_mesh: trimesh.Trimesh


@torch.no_grad()
def coarse_mesh_to_anchors(
    vertices,
    faces,
    *,
    vox_res: int,
    n_queries: int,
    voxel_generator: Optional[torch.Generator] = None,
) -> DetailAnchors:
    """Surface-RMS normalize the coarse mesh and voxelize it into detail anchors."""
    from .runtime.mesh_utils import sample_voxels

    cverts, cfaces = vertices.float(), faces.int()
    if len(cverts) <= 1 or len(cfaces) <= 3:
        raise RuntimeError("key_fix first stage produced an empty mesh")

    shift, radius = surface_rms(cverts, cfaces)
    cverts = (cverts - shift) / radius
    scale = radius.reciprocal()
    cverts = cverts * SOURCE_SHRINK * SOURCE_EPS_FACTOR

    vox_idx = sample_voxels(
        cverts, cfaces, grid_res=vox_res, n_points=1 << 20, shift=0.0, extent=1e-6,
        generator=voxel_generator,
    )[2]
    key_pcd = get_vox_queries(vox_idx, n_queries=n_queries, res=vox_res, generator=voxel_generator).view(
        1, n_queries, 3
    )
    coarse_mesh = trimesh.Trimesh(
        rotate_vertices(cverts).detach().cpu().numpy(), cfaces.detach().cpu().numpy(), process=False, validate=False
    )
    return DetailAnchors(
        key_pcd=key_pcd,
        shift=shift,
        scale=scale,
        margin=torch.tensor(SOURCE_MARGIN, dtype=torch.float32),
        coarse_mesh=coarse_mesh,
    )
