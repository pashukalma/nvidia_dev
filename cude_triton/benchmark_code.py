''' Benchmarking the code ''' 
import time 

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],
        x_vals=[2**i for i in range(12, 28, 1)],
        x_log=True,
        line_arg='provider',
        line_vals=['torch', 'triton'],
        line_names=['PyTorch', 'Triton'],
        styles=[('blue', '-'), ('green', '-')], 
        ylabel='GB/s', 
        plot_name='vector-add-performance', 
        args={} 
        )
    )

def benchmark(size, provider):
    x_gpu = torch.rand(size, device='cuda', dtype=torch.float32)
    y_gpu = torch.rand_like(x_gpu)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'python':
        x_cpu = x_gpu.cpu().tolist()
        y_cpu = y_gpu.cpu().tolist()

        def python_add():
            return [x + y for x, y  in zip(x_cpu, y_cpu)]
        for _ in range(5):
            python_add()
        n_reps = 20 
        time_ms = [] 
        for _ in range(n_reps):
            start = time.time()
            python_add()
            time_ms.append(time.time() - start)
        time_ms.sort()
        ms = time_ms[n_reps//2]
        min_ms = time_ms[int(n_reps*0.2)]
        max_ms = time_ms[int(n_reps*0.8)]
    elif provider == 'torch':
        ''' do_bench measures kernel execution ''' 
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: x_gpu + y_gpu, quantiles=quantiles)   
    elif provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: add(x_gpu, y_gpu), quantiles=quantiles)
    gbps = lambda ms: 12*size / (ms*1e-3) / 1e9
    return ms, min_ms, max_ms

if __name__ == '__main__':
    benchmark.run(show_plots=True, print_data=True, save_paths='./vec_add_perf')