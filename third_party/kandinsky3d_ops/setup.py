"""Build the four Kandinsky3D geometry modules (libmesh, libsparse, librope, librepair_ops) as one wheel."""

import os
import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from build_info import wheel_version  # noqa: E402

# The CUDA 13 headers (CCCL) reject MSVC's traditional preprocessor. The defines keep windows.h
# from leaking the min/max and `small` macros, which break the torch headers.
cxx_flags, nvcc_flags = [], []
if sys.platform == "win32":
    defines = ["-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX"]
    cxx_flags = ["/Zc:preprocessor", *defines]
    nvcc_flags = ["-Xcompiler", "/Zc:preprocessor", *defines]


def extension(name, folder, files, includes=(), cxx=(), nvcc=()):
    return CUDAExtension(
        name,
        sources=[os.path.normpath(f"{folder}/{file}") for file in files],
        include_dirs=[str(ROOT / path) for path in (folder, *includes)],
        # --threads compiles the GPU architectures of one file in parallel.
        extra_compile_args={"cxx": [*cxx_flags, *cxx], "nvcc": ["--threads", "4", *nvcc_flags, *nvcc]},
    )


setup(
    name="kandinsky3d_ops",
    version=wheel_version("0.1.5"),
    license="Apache-2.0",
    packages=[],
    ext_modules=[
        extension("libmesh", "libmesh", ["fmc.cu", "simplify.cu", "geo.cu", "fps.cu", "libmesh.cpp"]),
        extension("libsparse", "libsparse", ["../libmesh/bvh.cu", "pcd_attn.cu", "lattice_field.cu", "libsparse.cpp"],
                  includes=("libmesh",)),
        extension("librope", "curope", ["rope.cu"]),
        extension("librepair_ops", "librepair_ops",
                  ["bvh.cu", "intersect.cu", "repair.cu", "cell_background.cu", "cell_bk.cpp"],
                  cxx=["-O2"], nvcc=["-O1"]),
    ],
    cmdclass={"build_ext": BuildExtension},
)
