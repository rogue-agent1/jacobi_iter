#!/usr/bin/env python3
"""Jacobi iteration for solving Ax=b — zero deps."""

def jacobi(A, b, x0=None, tol=1e-10, max_iter=1000):
    n = len(b); x = list(x0) if x0 else [0.0]*n
    for it in range(max_iter):
        x_new = [0.0]*n
        for i in range(n):
            s = sum(A[i][j]*x[j] for j in range(n) if j!=i)
            x_new[i] = (b[i]-s)/A[i][i]
        if max(abs(x_new[i]-x[i]) for i in range(n)) < tol: return x_new, it+1
        x = x_new
    return x, max_iter

def is_diag_dominant(A):
    n = len(A)
    return all(abs(A[i][i]) > sum(abs(A[i][j]) for j in range(n) if j!=i) for i in range(n))

def test():
    A = [[10,2,-1],[1,5,1],[-1,1,4]]
    b = [7,-8,6]
    assert is_diag_dominant(A)
    x, iters = jacobi(A, b)
    for i in range(3):
        res = sum(A[i][j]*x[j] for j in range(3))
        assert abs(res-b[i]) < 1e-6, f"Row {i}: {res} != {b[i]}"
    print(f"Solution: {[f'{v:.6f}' for v in x]} in {iters} iterations")
    print("All tests passed!")

if __name__ == "__main__": test()
