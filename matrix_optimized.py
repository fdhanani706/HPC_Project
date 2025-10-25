"""
matrix_optimized.py
Optimized implementation using NumPy's vectorized operations.
Leverages cache-friendly contiguous memory access and underlying BLAS libraries.
"""

import numpy as np

def optimized_matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # NumPy’s dot function uses highly optimized C/Fortran code (BLAS)
    return np.dot(A, B)
