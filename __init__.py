import importlib
import logging

import torch  # noqa: F401  (the compiled extensions need torch's libraries loaded first)
from comfy_api.latest import ComfyExtension, IO
from typing_extensions import override


def _ensure_extensions():
    """Install the bundled CUDA extension wheels if they are not importable yet."""
    try:
        import flex_gemm  # noqa: F401
        import librope  # noqa: F401
        return
    except ImportError:
        pass
    from .install import ensure_wheels

    logging.getLogger("ComfyUI-Kandinsky3D").info("Installing the Kandinsky3D CUDA extensions")
    ensure_wheels()
    importlib.invalidate_caches()


_ensure_extensions()

from .nodes import NODES  # noqa: E402


class Kandinsky3DExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return NODES


async def comfy_entrypoint() -> Kandinsky3DExtension:
    return Kandinsky3DExtension()
