import gc

import torch


def cuda_workspace(device):
    """Bytes available for new tensors, including cached blocks and a 5% safety margin."""
    free, total = torch.cuda.mem_get_info(device)
    capacity = min(free + torch.cuda.memory_reserved(device),
                   int(total * torch.cuda.get_per_process_memory_fraction(device)))
    return max(0, capacity * 19 // 20 - torch.cuda.memory_allocated(device))


def trim_cache(device, needed):
    """Release cached blocks when less than `needed` bytes of VRAM are free.

    On Windows PyTorch would otherwise grow into shared memory, which is many times slower, instead of
    reusing its cache.
    """
    if torch.cuda.mem_get_info(device)[0] < needed:
        torch.cuda.empty_cache()


def flush(*, generation: int = 2) -> None:
    """Collect the requested GC generation and release unused CUDA cache blocks."""
    gc.collect(generation)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_inference_amp_dtype(parameter_dtype: torch.dtype) -> torch.dtype:
    """Use geometry weight precision for CUDA AMP; fp32 weights infer in fp16."""
    if parameter_dtype in (torch.float16, torch.bfloat16):
        return parameter_dtype
    return torch.float16
