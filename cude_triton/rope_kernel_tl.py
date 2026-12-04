''' RoPE kernel (LLaMA style) ''' 
@triton.jit 
def rope_kernel(
        x_ptr,       
        output_ptr, 
        cos_ptr, 
        sin_ptr, 
        seq_len,
        feature_dim,  
        BLOCK_SIZE:tl.constexpr
    ):
        # Row-index program ID
        pid = tl.program_id(0)
        half_dim = feature_dim // 2 
        local_idx = tl.arange(0, BLOCK_SIZE)
        mask = local_idx < half_dim
        
        # Offsets for first half and second half of features
        row_start = pid * feature_dim 
        first_offset = row_start + local_idx 
        second_offset = row_start + local_idx + half_dim  
 
        # Load the feature coordinates
        x1 = tl.load(x_ptr + first_offset, mask = mask)
        x2 = tl.load(x_ptr + second_offset, mask = mask)

        # Locate appropriate rotation angles
        angle_row_start = pid * half_dim
        angle_offset = angle_row_start + local_idx 

        cos_val = tl.load(cos_ptr + angle_offset, mask = mask)
        sin_val = tl.load(sin_ptr + angle_offset, mask = mask) 

        # Perform complex rotation: out1 = x1*cos - x2*sin, out2 = x1*sin + x2*cos
        out1 = x1 * cos_val - x2 * sin_val 
        out2 = x1 * sin_val + x2 * cos_val

        # Write back to global memory
        tl.store(output_ptr + first_offset, out1, mask = mask)
        tl.store(output_ptr + second_offset, out2, mask = mask)