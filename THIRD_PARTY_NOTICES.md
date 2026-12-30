# Third-party notices

## Kandinsky3D

`kandinsky3d/` and `third_party/kandinsky3d_ops/` come from [Kandinsky3D](https://github.com/ai-forever/Kandinsky3D),
under the Apache License 2.0 (see `LICENSE`). Changes made for this node pack:

- Only the geometry part is included, with package-relative imports.
- `pipeline.py`, `image.py`, `int8.py` and `quantize_int8.py` are new or rewritten.
- The compiled modules always come from the `kandinsky3d_ops` wheel instead of being compiled at run time.
- `curope/attention.cuh` accepts any sequence length, not only the lengths of the default settings.
- `setup.py` builds with MSVC and the CUDA 13 headers.

## NVIDIA CUTIL math

File: `third_party/kandinsky3d_ops/libmesh/cutil_math.h`

Copyright 1993-2010 NVIDIA Corporation. All rights reserved. This file keeps its original NVIDIA copyright and
licensing notice. It is governed by the NVIDIA EULA referenced in that notice, not by the Apache License 2.0.

## FlexGEMM

The `flex_gemm` wheels in `wheels/` are builds of [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM). Its license is
inside each wheel.

## Models

Model weights keep their own licenses: Kandinsky3D-geo is under Apache 2.0, DINOv3 under Meta's DINOv3 License and
BiRefNet under MIT.
