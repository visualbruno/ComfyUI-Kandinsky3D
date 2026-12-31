"""Sparse VAE field to an FMC mesh, inference only."""

from __future__ import annotations

import gc
from math import gcd
from typing import Any, List, Mapping, Optional

import numpy as np
import torch

from ...runtime.order import encode
from ...ops.grid import corner_keys_to_world, sparse_cube_keys
from ...ops.decode_ops import (
    CellRepairError, fmc_corner_indices, field_support, prepare_fmc_or_skip, surface_cube_indices,
)
from ...ops.mesh import fmc, fmc_chunked
from ...ops.sparse import pcd_knn

from ...utils.torch_utils import cuda_workspace, flush, trim_cache
from ...models.modeling_outputs import HybridDecoderOutput, TriangleMesh


def resolve_eval_grid_res(
    eval_grid_res: Optional[int],
    decode_repr_config: Mapping[str, Any],
    fine_res: int,
) -> int:
    grid = eval_grid_res if eval_grid_res is not None else decode_repr_config.get("grid_res", 256)
    return max(int(grid), int(fine_res))


class SparseFieldMeshExtractor:
    def __init__(
        self,
        *,
        fine_res: int,
        max_points: int,
        field: torch.nn.Module,
        eval_grid_res: int,
        amp_dtype: torch.dtype,
        fmc_cell_repair: bool,
        fmc_iso: float,
        fast_fmc: bool = True,
        vae: Optional[Any] = None,
    ) -> None:
        self.fine_res = int(fine_res)
        self.max_points = int(max_points)
        self.field = field
        self.eval_grid_res = int(eval_grid_res)
        self.amp_dtype = amp_dtype
        self._vae = vae
        self.fast_fmc = bool(fast_fmc)

        self.fmc_cell_repair = bool(fmc_cell_repair)
        self.fmc_iso = float(fmc_iso)

        self._cell_res = gcd(self.eval_grid_res, self.fine_res)
        self._cube_res = self.eval_grid_res // self._cell_res

        if self.fmc_cell_repair:
            if self._cube_res != 2 or self.eval_grid_res > 2048:
                raise CellRepairError("unsupported_input", "requires q=2 FMC and grid <=2048")

    def _amp_dtype(self) -> torch.dtype:
        if self._vae is not None and getattr(self._vae, "dtype", None) is not None:
            return self._vae.dtype
        return self.amp_dtype

    def _field_sdf(
        self,
        x: torch.Tensor,
        *,
        sp_pcd: torch.Tensor,
        sp_feats: torch.Tensor,
        chunk_support=None,
        corner_table=None,
        lattice_index=None,
    ) -> torch.Tensor:
        out_sdf = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)

        amp_dtype = self._amp_dtype()
        use_amp = amp_dtype in (torch.float16, torch.bfloat16)

        code = x.clone().div_(2).add_(0.5).mul_(1024).floor_().clamp_(0, 1023).int()
        code = encode(torch.cat([torch.zeros_like(code[:, :1]), code], dim=1), "h")
        order = torch.argsort(code)

        for start in range(0, x.shape[0], self.max_points):
            end = min(start + self.max_points, x.shape[0])
            chunk_idxs = order[start:end]
            chunk = x[chunk_idxs]

            if chunk_support is None:
                used_keys = pcd_knn(
                    chunk,
                    sp_pcd,
                    K=self.field.field_attn_k,
                    radius=3 * (1 - 1e-6) * np.sqrt(3) / self.fine_res,
                )[0].view(-1)
                used_keys = used_keys[used_keys >= 0].unique()
            else:
                used_keys = chunk_support

            lattice_lookup = None
            if lattice_index is not None and isinstance(used_keys, slice):
                lattice_lookup = (lattice_index, used_keys.start)

            with torch.no_grad(), torch.amp.autocast(
                enabled=use_amp,
                dtype=amp_dtype,
                device_type="cuda",
            ):
                out = self.field(
                    sp_pcd[used_keys],
                    sp_feats[used_keys],
                    chunk,
                    corner_table=corner_table,
                    lattice_lookup=lattice_lookup,
                )

            out_sdf[chunk_idxs] = out.float()

            del chunk_idxs, chunk, used_keys, out
            # Reuse CUDA blocks across chunks. _sample_field releases them before repair.
            gc.collect(0)

        return out_sdf

    def _sample_field(
        self,
        sp_coords: torch.Tensor,
        sp_feats: torch.Tensor,
    ):
        # Building the cube and corner lists takes about 200 bytes per voxel.
        workspace = 200 * len(sp_coords)
        trim_cache(sp_coords.device, workspace)
        sp_pcd = (sp_coords[:, 1:].float() + 0.5) / self.fine_res * 2 - 1

        cell_coords = sp_coords
        if self._cell_res != self.fine_res:
            cell_coords = sp_coords.clone()
            cell_coords[:, 1:] //= self.fine_res // self._cell_res
            cell_coords = cell_coords.unique(dim=0)
        cubes = sparse_cube_keys(
            cell_coords,
            cube_res=self._cube_res,
            grid=self.eval_grid_res,
            coord_start=1,
        )
        cell_coords_for_repair = cell_coords if self.fmc_cell_repair else None
        del cell_coords

        eval_grid_res = self.eval_grid_res

        trim_cache(sp_coords.device, workspace)
        corners, cube2vidx = fmc_corner_indices(
            sp_coords, cubes, self._cube_res, eval_grid_res, self.fast_fmc
        )
        if cube2vidx is not None:
            cubes = None

        def positions(keys):
            return corner_keys_to_world(keys, eval_grid_res, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])

        # A deferred cube map means memory is short: compute positions chunk by chunk.
        n_corners = len(corners)
        v_pos = positions(corners) if cubes is None else None
        if not self.fmc_cell_repair and cube2vidx is not None:
            corners = None
        flush(generation=0)

        with torch.no_grad():
            # Reserve both the SDF chunks and their concatenation. Budget 3 KiB
            # per query for projections, attention and the field MLP.
            available = cuda_workspace(sp_coords.device) - 8 * n_corners
            points = self.max_points
            while points > 65536 and points * 3072 > available:
                points //= 2
            if v_pos is None:
                chunks = map(positions, corners.split(points))
                # The lattice index only reads the first and last query of each chunk.
                first = torch.arange(0, n_corners, points, device=corners.device)
                last = (first + points - 1).clamp_(max=n_corners - 1)
                queries, query_step = positions(corners[torch.stack((first, last), 1).view(-1)]), 2
            else:
                chunks, queries, query_step = v_pos.split(points), v_pos, points
            support = None
            lattice_index = None
            corner_table = None
            if self.fast_fmc and self._vae is not None and sp_feats is not None:
                lattice_index, support, corner_table = field_support(
                    self._vae,
                    sp_coords,
                    sp_pcd,
                    queries,
                    eval_grid_res,
                    query_step,
                )
                if v_pos is None and lattice_index is None:
                    support = None  # Other lookups need every query, so search neighbors per chunk.
            v_sdf = torch.empty(n_corners, dtype=torch.float32, device=sp_coords.device)
            for start, chunk in zip(range(0, n_corners, points), chunks):
                v_sdf[start:start + points] = self._field_sdf(
                    chunk,
                    sp_pcd=sp_pcd,
                    sp_feats=sp_feats,
                    chunk_support=None if support is None else support.popleft(),
                    corner_table=corner_table,
                    lattice_index=lattice_index,
                )
            del chunks, queries, support, lattice_index, corner_table
            flush(generation=0)

        return v_pos, v_sdf, cube2vidx, corners, cell_coords_for_repair, cubes

    def _extract_fmc(self, v_pos, v_sdf, cube2vidx) -> TriangleMesh:
        if not len(cube2vidx):
            return TriangleMesh(vertices=v_pos.new_empty((0, 3)), faces=cube2vidx.new_empty((0, 3)))
        verts, faces = fmc(v_pos, v_sdf, cube2vidx, iso=self.fmc_iso)
        return TriangleMesh(vertices=verts, faces=faces)

    def _extract_deferred(self, field: list) -> TriangleMesh:
        """Repair and mesh without holding every corner position. Empties field so its tensors can be freed."""
        cells, corners, v_sdf, cubes = field
        field.clear()
        device, grid = corners.device, self.eval_grid_res
        cube2vidx = surface_cube_indices(cubes, corners, v_sdf, grid, self.fmc_iso)
        del cubes
        if self.fmc_cell_repair:
            torch.cuda.empty_cache()
            # Repair needs this much to start. Leave it one block: the field evaluation fragments the memory.
            if (grid // self._cube_res) ** 3 + 256 * len(cells) > torch.cuda.mem_get_info(device)[0] * 9 // 10:
                cube2vidx = cube2vidx.cpu()
                cells, corners, v_sdf = cells.cpu(), corners.cpu(), v_sdf.cpu()
                flush(generation=0)
                cells, corners, v_sdf = cells.to(device), corners.to(device), v_sdf.to(device)
            keys, v_sdf, added, _ = prepare_fmc_or_skip(
                cells[:, 1:].long(), corners, None, v_sdf, torch.empty((0, 8), dtype=cube2vidx.dtype, device=device),
                grid, self.fmc_iso,
            )
            if len(added):
                corners, cube2vidx = keys, torch.cat((cube2vidx, added.to(cube2vidx.device)))
            del keys, added
        del cells
        flush(generation=0)
        verts, faces = fmc_chunked(
            lambda ids: corner_keys_to_world(corners[ids], grid, [-1.] * 3, [1.] * 3), v_sdf, cube2vidx, self.fmc_iso,
        )
        return TriangleMesh(vertices=verts, faces=faces)

    def extract(
        self,
        sparse_coords: torch.Tensor,
        sparse_feats: torch.Tensor,
        batch_size: int,
    ) -> HybridDecoderOutput:
        vertices: List[torch.Tensor] = []
        faces: List[torch.Tensor] = []
        device = sparse_coords.device

        for bidx in range(batch_size):
            if batch_size == 1:
                sp_coords, sp_feats = sparse_coords, sparse_feats
            else:
                sp_mask = sparse_coords[:, 0] == bidx
                sp_coords, sp_feats = sparse_coords[sp_mask], sparse_feats[sp_mask]
            if len(sp_coords) < 16:
                if self.fmc_cell_repair:
                    raise CellRepairError("unsupported_input", "fewer than 16 sparse cells for this object")
                vertices.append(torch.zeros(1, 3, device=device))
                faces.append(torch.zeros(1, 3, device=device, dtype=torch.int32))
                continue

            # Reuse the upsampler's workspace for corners. _sample_field releases it before field evaluation.
            v_pos, v_sdf, cube2vidx, corners, cells, cubes = self._sample_field(sp_coords, sp_feats)
            # Drop the upsampled features before allocating repair and FMC workspaces.
            del sp_feats
            if batch_size == 1:
                del sparse_feats
            if cubes is not None:
                field = [cells, corners, v_sdf, cubes]
                del cells, corners, v_sdf, cubes
                mesh = self._extract_deferred(field)
                vertices.append(mesh.vertices)
                faces.append(mesh.faces)
                continue
            if self.fmc_cell_repair:
                v_pos, v_sdf, cube2vidx, _ = prepare_fmc_or_skip(
                    cells[:, 1:].long(), corners, v_pos, v_sdf, cube2vidx,
                    self.eval_grid_res, self.fmc_iso,
                )
            del corners, cells
            mesh = self._extract_fmc(v_pos, v_sdf, cube2vidx)
            vertices.append(mesh.vertices.float())
            faces.append(mesh.faces.int())
            del v_pos, v_sdf, cube2vidx

        flush(generation=0)
        return HybridDecoderOutput(vertices=vertices, faces=faces)
