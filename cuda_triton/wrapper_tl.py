import triton
import torch 
import triton.language as tl 

''' Mark the function as a Triton kernel '''
@triton.jit 
def add_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE:tl.constexpr):
    pid = tl.program_id(0) 
    block_start = pid * BLOCK_SIZE 
    offsets = block_start + tl.arange(0, BLOCK_SIZE) 
    mask = offsets < n_elements 
    x = tl.load(x_ptr + offsets, mask = mask)
    y = tl.load(y_ptr + offsets, mask = mask)
    tl.store(z_ptr + offsets, x + y, mask = mask) 


def add(x: torch.Tensor, y: torch.Tensor, BLOCK_SIZE: int =1024):
    ''' defines the host side wrapper that launches the kernel ''' 
    assert x.is_cuda and y.is_cuda, 'Input on CUDA device'
    assert x.shape == y.shape, 'Input shapes must match'    
    z = torch.zeros_like(x)  
    n_elements = x.numel()  
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),) 
    add_kernel[grid](x, y, z, n_elements, BLOCK_SIZE = BLOCK_SIZE)
    return z

if __name__ == '__main__':
    torch.manual_seed(0)
    size  = 98432 
    x = torch.randn(size, device = 'cuda', dtype=torch.float32)
    y = torch.randn(size, device = 'cuda', dtype=torch.float32)
    out_torch = x +y 
    out_triton = add(x, y)
    max_diff = torch.max(torch.abs(out_torch - out_triton))
    print(f'Max abs difference: {max_diff}') 
    assert torch.allclose(out_triton, out_torch)
    print('Success! Triton result matches torch')