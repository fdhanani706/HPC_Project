"""
main.py
Authors: Farheen Dhanani & Hajeera Hajeera
Project: Optimization in High-Performance Computing
Description:
This script compares the performance of a naive matrix multiplication
implementation against an optimized NumPy-based implementation that leverages
cache-friendly memory access patterns.
"""

import time
import numpy as np
from matrix_naive import naive_matrix_multiply
from matrix_optimized import optimized_matrix_multiply


def benchmark(matrix_size: int = 500):
    """Benchmark both implementations and compare their runtime."""
    print(f"\nRunning HPC Optimization Benchmark for {matrix_size}x{matrix_size} matrices...\n")

    # Generate random matrices
    A = np.random.rand(matrix_size, matrix_size)
    B = np.random.rand(matrix_size, matrix_size)

    # Benchmark naive version
    start = time.time()
    naive_matrix_multiply(A, B)
    naive_time = time.time() - start
    print(f"Naive Implementation Time: {naive_time:.4f} seconds")

    # Benchmark optimized version
    start = time.time()
    optimized_matrix_multiply(A, B)
    optimized_time = time.time() - start
    print(f"Optimized Implementation Time: {optimized_time:.4f} seconds")

    # Calculate speedup
    speedup = naive_time / optimized_time if optimized_time > 0 else 0
    print(f"\nSpeedup Achieved: {speedup:.2f}x")

    # Save results
    with open("benchmark_results.txt", "w") as f:
        f.write("=== HPC Optimization Benchmark Results ===\n")
        f.write(f"Matrix Size: {matrix_size}x{matrix_size}\n")
        f.write(f"Naive Time: {naive_time:.4f} seconds\n")
        f.write(f"Optimized Time: {optimized_time:.4f} seconds\n")
        f.write(f"Speedup: {speedup:.2f}x\n")

    print("\nResults saved to 'benchmark_results.txt'.")


if __name__ == "__main__":
    benchmark(500)
