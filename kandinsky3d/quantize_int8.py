"""Convert a Kandinsky3D geometry model to INT8 ("kandinsky3d-w8g32", see int8.py).

    python -m kandinsky3d.quantize_int8 ai-forever/Kandinsky3D-geo ../../models/Kandinsky3D/Kandinsky3D-geo-INT8

Run it from the node's folder with ComfyUI's Python. The source is a model folder or a Hugging Face
repository. Every large Linear weight of the detail transformer becomes int8 with one fp16 scale per
group of 32 inputs. The other models and all configs are copied unchanged.
"""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import int8
from .pipeline import INT8_MODEL, MODELS, WEIGHTS, Kandinsky3DPipeline


def main():
    parser = argparse.ArgumentParser(description="Convert a Kandinsky3D geometry model to INT8 (w8g32).")
    parser.add_argument("source", help="model folder or Hugging Face repository, e.g. ai-forever/Kandinsky3D-geo")
    parser.add_argument("output", type=Path, help="folder for the INT8 model")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_dir():
        from huggingface_hub import snapshot_download

        source = Path(snapshot_download(args.source, ignore_patterns=["assets/*"]))
    args.output.mkdir(parents=True, exist_ok=True)
    for path in source.rglob("*.json"):
        target = args.output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    pipeline = Kandinsky3DPipeline(source, image_encoder=None, int8_weights=True, offload="disk")
    for name in MODELS:
        target = args.output / name / WEIGHTS
        if name == INT8_MODEL:
            print(f"Quantizing {name}", flush=True)
            with torch.inference_mode():
                state = {key: tensor.contiguous() for key, tensor in pipeline._read_model(name).state_dict().items()}
            save_file(state, target, metadata={"format": int8.FORMAT, "group": str(int8.GROUP)})
        else:
            shutil.copyfile(source / name / WEIGHTS, target)
    print(f"INT8 model written to {args.output}")


if __name__ == "__main__":
    main()
