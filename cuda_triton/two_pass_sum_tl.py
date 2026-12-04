''' Two pass global sum using partial results ''' 
import torch 
import triton 
import triton.language as tl 

@triton.jit 
def partial_sum_kernel(
        x_ptr, 
        partial_ptr, 
        n_elements, 
        BLOCK_SIZE: tl.constexpr
    ):
    pid = tl.program_id(0) 
    block_start = pid * BLOCK_SIZE 
    offsets = block_start + tl.arange(0, BLOCK_SIZE) 
    mask = offsets < n_elements 

    # Load elements within bounds, using 0.0 as padding
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # Sum the loaded block
    partial_sum = tl.sum(x, axis=0)
    # Store the scalar sum to the block's unique index in partial_ptr
    # We do not use the vector mask here because we are writing a single scalar
    tl.store(partial_ptr + pid, partial_sum)

@triton.jit 
def final_sum_kernel(
        partial_ptr, 
        out_ptr, 
        n_partials, 
        BLOCK_SIZE: tl.constexpr
    ):
    offsets = tl.arange(0, BLOCK_SIZE) 
    mask = offsets < n_partials 

    # Load the partial sums from the first pass
    x = tl.load(partial_ptr + offsets, mask=mask, other=0.0)
    # Compute the final global sum
    final_sum = tl.sum(x, axis=0)
    # Store the final scalar result
    tl.store(out_ptr, final_sum) 

def sum_two_pass(x: torch.Tensor, block_size: int = 1024):
    assert x.is_cuda and x.ndim == 1 
    n = x.numel() 
    grid0 = (triton.cdiv(n, block_size),) 
    partial = torch.empty((grid0[0],), device = x.device, dtype = torch.float32)
    partial_sum_kernel[grid0](x, partial, n, BLOCK_SIZE=block_size)
    assert partial.numel() <= block_size 
    grid1 = (1,) 
    out = torch.empty((1,), device = x.device, dtype = torch.float32)
    final_sum_kernel[grid1](partial, out, partial.numel(), BLOCK_SIZE=block_size) 

    return out[0]