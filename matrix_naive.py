"""
matrix_naive.py
Naive implementation of matrix multiplication.
Demonstrates poor data locality and high computational cost.
"""

import numpy as np

def naive_matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return C
