"""Install the prebuilt kandinsky3d_ops and FlexGEMM wheels that match this environment.

ComfyUI-Manager runs this file after installing the node; it can also be run by hand with the
ComfyUI Python. Wheels live in wheels/windows and wheels/linux and belong to one torch / CUDA build
(see third_party/build_info.py): kandinsky3d_ops has it in its file name, FlexGEMM is in a folder
named after it. Without a matching wheel, build kandinsky3d_ops with third_party/build_wheels.py.
"""

import subprocess
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _build_tag():
    sys.path.insert(0, str(HERE / "third_party"))
    try:
        from build_info import build_tag
    finally:
        sys.path.pop(0)
    return build_tag()


def _installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _install(wheel):
    print(f"[Kandinsky3D] Installing {wheel.name}")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)], check=True)


def ensure_wheels():
    """Install the wheels that are missing or outdated. Return the packages that are still missing."""
    tag = _build_tag()
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    windows = sys.platform == "win32"
    suffix = f"{python}-{python}-{'win_amd64' if windows else 'linux_x86_64'}.whl"
    folder = HERE / "wheels" / ("windows" if windows else "linux")
    missing = []

    installed = _installed_version("kandinsky3d_ops")
    wheels = sorted(folder.glob(f"kandinsky3d_ops-*+{tag}-{suffix}"))
    if wheels and wheels[-1].name.split("-")[1] != installed:
        _install(wheels[-1])
    elif not wheels and installed is None:
        missing.append("kandinsky3d_ops")
        print(f"[Kandinsky3D] No prebuilt kandinsky3d_ops wheel for {tag} / {suffix}. Build it with "
              f"'{sys.executable} {HERE / 'third_party' / 'build_wheels.py'}', then run install.py again.")

    # Other node packs (Trellis2) use FlexGEMM too: never replace an installed one.
    if _installed_version("flex_gemm") is None:
        wheels = sorted((folder / tag).glob(f"flex_gemm-*-{suffix}"))
        if wheels:
            _install(wheels[-1])
        else:
            missing.append("flex_gemm")
            print(f"[Kandinsky3D] No prebuilt FlexGEMM wheel for {tag} / {suffix}. "
                  "Install it from https://github.com/JeffreyXiang/FlexGEMM.")
    return missing


if __name__ == "__main__":
    sys.exit(1 if ensure_wheels() else 0)
