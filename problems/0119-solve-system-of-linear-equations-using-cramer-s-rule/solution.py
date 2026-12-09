import numpy as np

def cramers_rule(A, b):
    # Your code here
    if np.linalg.det(A) == 0:
        return -1

    A_inv = np.linalg.inv(A)

    return A_inv @ b