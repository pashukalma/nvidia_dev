'''SwiGLU kernel in Triton ''' 
@triton.jit 
def swiglu_kernel(input_ptr, output_ptr, N, BLOCK_SIZE:tl.constexpr):
    # Retrieve program ID
    pid = tl.program_id(0) 
    # Half dimension since SwiGLU splits the vector into two halves
    H = N // 2 
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < H 
    # Load first half x1 and second half x2
    x1 = tl.load(input_ptr + offset, mask = mask, other=0.0) 
    x2 = tl.load(input_ptr + H + offset, mask = mask, other=0.0) 
    # Swish (SiLU) gate: x1 * sigmoid(x1)
    silu = x1 * tl.sigmoid(x1)
    # Element-wise gate product: SiLU(x1) * x2
    out = silu * x2 
    # Store results to output
    tl.store(output_ptr + offset, out, mask = mask)