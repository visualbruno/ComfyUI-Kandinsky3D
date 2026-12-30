"""INT8 weight storage for the Kandinsky3D detail transformer ("kandinsky3d-w8g32").

Weights are int8 with one fp16 scale per group of 32 inputs and are rebuilt in the input dtype right
before each matmul. This halves the weight memory; it does not make the matmul itself faster.
A checkpoint stores `<layer>.weight` as `<layer>.q8` and `<layer>.scale`.
"""

import torch
import torch.nn.functional as F

from .nn.layers.common import Linear

FORMAT = "kandinsky3d-w8g32"
GROUP = 32
MIN_PARAMS = 65_536


class Int8Linear(torch.nn.Module):
    def __init__(self, q8, scale, bias):
        super().__init__()
        self.q8 = torch.nn.Parameter(q8, requires_grad=False)
        self.scale = torch.nn.Parameter(scale, requires_grad=False)
        self.bias = bias

    def forward(self, x):
        weight = (self.q8.to(x.dtype) * self.scale.to(x.dtype)).flatten(1)
        return F.linear(x, weight, None if self.bias is None else self.bias.to(x.dtype))


def quantize(weight):
    """Return (int8 [out, groups, 32], fp16 scale [out, groups, 1])."""
    groups = weight.float().view(len(weight), -1, GROUP)
    scale = groups.abs().amax(dim=2, keepdim=True) / 127
    # All-zero groups get scale 0; dividing by a tiny value keeps their int8 values at 0.
    q8 = (groups / scale.clamp_min(torch.finfo(torch.float32).tiny)).round_().clamp_(-127, 127)
    return q8.to(torch.int8), scale.half()


def _replace(model, name, module):
    parent, _, attribute = name.rpartition(".")
    setattr(model.get_submodule(parent), attribute, module)


@torch.no_grad()
def to_int8(model, device):
    """Replace the large Linear layers of a CPU model in place. device only runs the conversion."""
    for name, layer in list(model.named_modules()):
        if type(layer) is Linear and layer.weight.numel() >= MIN_PARAMS and layer.in_features % GROUP == 0:
            q8, scale = quantize(layer.weight.to(device))
            _replace(model, name, Int8Linear(q8.cpu(), scale.cpu(), layer.bias))
    return model


def prepare(model, state):
    """Swap in empty INT8 layers for the ones an INT8 checkpoint stores."""
    for key, q8 in state.items():
        if key.endswith(".q8"):
            name = key.removesuffix(".q8")
            _replace(model, name, Int8Linear(q8, state[f"{name}.scale"], model.get_submodule(name).bias))
