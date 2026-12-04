''' One pass global sum '''
import torch
import triton
import triton.language as tl

@triton.jit
def atomix_sum_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load elements within bounds, using 0.0 as padding
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # Sum the loaded block (removed invalid dtype parameter from tl.sum)
    block_sum = tl.sum(x, axis=0)
    # Atomically add the block's sum to the single global output pointer
    tl.atomic_add(out_ptr, block_sum)

def sum_one_pass(x: torch.Tensor, block_size: int = 1024):
    assert x.is_cuda and x.ndim == 1
    n = x.numel()

    out = torch.zeros((1,), device = x.device, dtype = torch.float32)
    grid = (triton.cdiv(n, block_size),)
    atomix_sum_kernel[grid](x, out, n, BLOCK_SIZE=block_size)
    return out[0]