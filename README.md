# HPC Optimization Project

### Authors:
Farheen Dhanani & Hajeera Hajeera  
University of the Cumberlands – MSCS532 Program  

---

## Overview

This project demonstrates **data structure optimization in High-Performance Computing (HPC)** by comparing two implementations of matrix multiplication:

1. **Naive Implementation** – uses triple nested loops (poor data locality and no optimization).  
2. **Optimized Implementation** – uses NumPy’s vectorized operations backed by BLAS libraries for efficient memory access.

---

## Objective

To show how **memory access optimization** improves runtime efficiency and reduces cache misses, even on small-scale systems.

---

## How It Works

1. **Naive Version:** Performs element-wise multiplication using three nested loops.  
2. **Optimized Version:** Uses `numpy.dot()`, which:
   - Utilizes contiguous memory blocks.
   - Takes advantage of SIMD vectorization.
   - Uses optimized low-level libraries for matrix math.

---

## Running the Project

### 1. Install Dependencies
```bash
pip install numpy
