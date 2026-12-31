# ComfyUI-Kandinsky3D

ComfyUI nodes for [Kandinsky3D](https://github.com/ai-forever/Kandinsky3D). They turn one image of an object into a detailed, untextured mesh. A coarse stage finds the overall shape, then a detail stage refines its surface on a 2048³ grid.

Meshes use ComfyUI's native `MESH` type, so they work with the core mesh nodes. Connect the mesh to **Decimate Mesh** to reduce it, then to **Save 3D Model** (`SaveGLB`). To color a mesh, connect it with the same image to **Direct3D-V3 Texture Mesh** from [ComfyUI-Direct3D-V3](https://github.com/visualbruno/ComfyUI-Direct3D-V3). Kandinsky3D's own texture model is not included.

## Requirements

- An NVIDIA GPU with 16 GB of VRAM, RTX 30 series (Ampere) or newer.
- Two compiled CUDA extensions, `kandinsky3d_ops` and [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM). Prebuilt wheels are in `wheels/`:

  | Folder | Python | torch | CUDA |
  | --- | --- | --- | --- |
  | `wheels/windows` | 3.13 | 2.10 | 13.0 |
  | `wheels/linux` (x86_64) | 3.13 | 2.11 | 12.8 |

  `install.py` installs the wheels that match the running Python, torch and CUDA build. ComfyUI-Manager runs it on install, and the node pack also runs it at startup if an extension can't be imported. An installed FlexGEMM, for example from ComfyUI-Trellis2, is never replaced.

  For other versions, build `kandinsky3d_ops` with `third_party/build_wheels.py`; its docstring explains how.
- Python dependencies:

  ```bash
  pip install -r requirements.txt
  ```

`flash-attn` is not needed: `kandinsky3d_ops` has its own attention kernel.

## Models

Models live in `ComfyUI/models/Kandinsky3D/<name>/`, laid out like the Hugging Face repository. **Load Kandinsky3D Model** lists every such folder, plus `Kandinsky3D-geo` ([ai-forever/Kandinsky3D-geo](https://huggingface.co/ai-forever/Kandinsky3D-geo), 15 GB). If that one isn't in the folder, it is downloaded there the first time the node runs. Files already in the Hugging Face cache are copied instead.

The DINOv3 image encoder (3.4 GB) is kept in the Hugging Face cache. Meta's repository is gated, so if it isn't cached, the ungated, byte-identical copy `visualbruno/dinov3-vith16plus-pretrain-lvd1689m` is downloaded instead. BiRefNet (`ZhengPeng7/BiRefNet`) is downloaded the first time a background has to be removed.

### INT8

Set **precision** to `int8` to convert the detail transformer, the largest model, while loading. To save an INT8 copy (10 GB instead of 15 GB) that loads directly, run this from the node's folder with ComfyUI's Python:

```
python -m kandinsky3d.quantize_int8 ai-forever/Kandinsky3D-geo ../../models/Kandinsky3D/Kandinsky3D-geo-INT8
```

INT8 saves memory, not time. Sampling needs about 4 GB less VRAM and is about 8% slower. Decoding is not affected and still needs about 10 GB.

## Nodes

| Node | Purpose |
| --- | --- |
| **Load Kandinsky3D Model** | Prepares the pipeline. Weights are read only when a generation needs them. |
| **Kandinsky3D Image to Mesh** | Takes an image and an optional mask. Outputs a full-resolution `MESH`, plus the `conditioning_image` the model saw. |

### Loader options

- **precision**: `auto` keeps the stored format, `int8` converts to INT8. See [INT8](#int8).
- **offload**: only the active model is ever on the GPU. `model` (default) keeps the others in RAM, `disk` reads each one when it's needed and frees it afterwards.

### Image to Mesh parameters

- **tokens**: how much surface detail is generated. The surface is always extracted on a 2048³ grid; this sets the exact number of points on the object that describe it, from 4,096 to 65,536.
  - `32768` (default) is what the model was trained for.
  - `18432` is about twice as fast. Faces and hands stay clean, small patterns get softer.
  - `8192` is a rough preview.
  - More than `32768` is experimental, and its effect on quality is untested. It should only help objects with more surface cells than that, such as foliage; the console shows the object's count. One detail step takes about 2 times longer at `49152` and 3.4 times longer at `65536`, which needs about 15 GB of VRAM.

  This input replaces `resolution`. In workflows saved before the change, set it again: `2048` is now `32768`, `1536` is `18432` and `1024` is `8192`.
- **steps**: detail steps. Upstream uses 30. 10 (default) gave practically the same mesh in our test.
- **coarse_steps**: coarse steps, which set the overall shape. Upstream uses 50. 20 (default) gives a slightly different shape of similar quality, much like another seed.
- **guidance_scale**: how closely both stages follow the image. 0 turns guidance off.
- **mask**: white is the object. Without a mask, or with a blank one, the node removes the background with BiRefNet. The `MASK` output of **Load Image** is inverted alpha, so pass it through **Invert Mask** first.

Each image in a batch produces one mesh with seed + i.

### Number of triangles

The mesh keeps the full resolution of the surface, usually 10 to 20 million triangles. Reduce it with ComfyUI's **Decimate Mesh**, which takes a few seconds and can be run again with another target without generating again. 600,000 suits most objects. Foliage and other dense, thin structures need several million.

A leafy tree can have over 100 million triangles. Meshes above 20 million are reduced to about that number before they are output, because Decimate Mesh can't fit more in 16 GB of VRAM.

### Timings

Measured in ComfyUI on an RTX 3080 Laptop (16 GB) with the default steps, for one image including model loading:

| Tokens | Precision | Coarse sampling | Detail sampling | Decoding | Total |
| --- | --- | --- | --- | --- | --- |
| `32768` | `auto` (FP16) | 51 s | 335 s | 40 s | 7 min 24 s |
| `18432` | `int8` | 45 s | 138 s | 24 s | 3 min 46 s |

## Example workflow

`example_workflows/Kandinsky3D - Image to Mesh.json`

## License

The code is under the Apache License 2.0, like Kandinsky3D. See `LICENSE` and `THIRD_PARTY_NOTICES.md` for the exceptions and the changes.
