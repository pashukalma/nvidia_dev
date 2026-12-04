''' Row-wise sum and max using block accumulation ''' 
import torch 
import triton 
import triton.language as tl

@triton.jit 
def row_sum_max_kernel(x_ptr, out_sum_ptr, out_max_ptr, 
                       stride_x, 
                       N_COLS: tl.constexpr, 
                       BLOCK_SIZE: tl.constexpr):
    
    # Each program instance processes a single row
    row = tl.program_id(0) 
    x_row_ptr = x_ptr + row * stride_x 

    # Accumulators for local grid reductions
    acc_sum = tl.zeros([BLOCK_SIZE], dtype = tl.float32)
    acc_max = tl.zeros([BLOCK_SIZE], dtype = tl.float32)
    neg_inf = tl.full([BLOCK_SIZE], -float('inf'), dtype = tl.float) 

    # Iterate over columns in chunks of BLOCK_SIZE
    for offset in tl.static_range(0, N_COLS, BLOCK_SIZE):
        cols = offset + tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS

        x = tl.load(x_row_ptr + cols, mask = mask, other=0.0).to(tl.float32)
        acc_sum += x 
        # Reduce maximum considering out of bounds mask values
        acc_max = tl.maximum(acc_max, tl.where(mask, x, neg_inf)) 

    # Intra-thread block level parallel reduction
    row_sum = tl.sum(acc_sum, axis=0)
    row_max = tl.max(acc_max, axis=0)

    # Save final row metrics to global memory
    tl.store(out_sum_ptr + row, row_sum)
    tl.store(out_max_ptr + row, row_max)


def row_sum_max(x: torch.Tensor, block_size: int = 1024):
    assert x.is_cuda and x.ndim == 2 
    n_rows, n_cols = x.shape 

    out_sum = torch.zeros(
        (n_rows,), device = x.device, dtype = torch.float32)
    out_max = torch.zeros(
        (n_rows,), device = x.device, dtype = torch.float32)
    
    # 1D grid layout where each row gets a program block
    grid = (n_rows, ) 
    row_sum_max_kernel[grid](
        x, out_sum, out_max, x.stride(0), N_COLS=n_cols, BLOCK_SIZE=block_size, num_warps=4
    )
    return out_sum, out_max