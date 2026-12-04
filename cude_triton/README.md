#### Implementation of Triton Kernels

**Vector Addition**: 
Implements element-wise vector addition ($Z = X + Y$$Z = X + Y$) utilizing 1D indexing thread blocks, memory masking boundary guards, and validation checks comparing Triton against a baseline PyTorch implementation.

**Vector Addition Performance Benchmarking**: 
Evaluates and generates custom GB/s memory bandwidth scaling plots comparison of CPU-based Python list calculations, standard PyTorch, and our custom Triton addition kernel across a range of exponential memory sizes ($2^{12}$$2^{12}$ to $2^{27}$$2^{27}$).

**SiLU Activation**: 
Points out memory blocks to calculate the Sigmoid Linear Unit ($\text{SiLU}(x) = x \cdot \sigma(x)$$\text{SiLU}(x) = x \cdot \sigma(x)$) activation function sequentially over large arrays using safe out-of-bounds pointer offsets.

**SwiGLU Kernel**: 
Splits the input tensor into two separate parallel streams, gates the first half utilizing a Swish (SiLU) activation module, and computes the element-wise gate product with the second half.

**Rotary Positional Embeddings - RoPE**: 
Performs high-speed LLaMA-style rotary positional embeddings by rotating paired coordinates ($x_1, x_2$$x_1, x_2$) in parallel across a sequence length dimension. 

**Row-wise Sum & Max reductions**: 
Reduces a 2D matrix horizontally into individual sum and maximum vectors per row. Employs robust -inf mask padding and intra-block register accumulation sweeps. 

**Two-pass Global Sum**: 
Reduces a giant 1D vector to a single scalar sum by first calculating thread-block sub-sums into memory, then calling a single-block finalizer kernel to perform the secondary reduction pass. 

**One-pass Global Sum**:  
Obtains a single-value global sum in a single execution pass using hardware-accelerated GPU atomic addition operations (tl.atomic_add) straight from parallel register reductions.