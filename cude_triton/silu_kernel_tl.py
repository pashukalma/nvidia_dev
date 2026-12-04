''' SiLU kernel ''' 
import torch 
import triton 
import triton.language as tl 

@triton.jit 
def silu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE:tl.constexpr):
    pid = tl.program_id(0) 
    # Calculate starting pointer offset for the block
    block_start = pid * BLOCK_SIZE 
    offsets = block_start + tl.arange(0, BLOCK_SIZE) 
    # Boundary guard mask
    mask = offsets < n_elements 
    # Load input from global memory
    x = tl.load(x_ptr + offsets, mask = mask)
    # Compute SiLU (x * sigmoid(x))
    y = tl.sigmoid(x) * x 
    # Store the result back to global memory
    tl.store(y_ptr + offsets, y, mask=mask) 

def solve(input_tensor: torch.Tensor, output_tensor: torch.Tensor, N: int): 
    BLOCK_SIZE = 1024 
    # Calculate grid dimension using ceiling division
    grid = (triton.cdiv(N, BLOCK_SIZE),) 
    silu_kernel[grid](input_tensor, output_tensor, N, BLOCK_SIZE = BLOCK_SIZE)