import numpy as np

def ridge_loss(
    X: np.ndarray, 
    w: np.ndarray, 
    y_true: np.ndarray, 
    alpha: float) -> float:
    # Your code here

    y_pred = X @ w
    mse = np.mean(np.power((y_pred-y_true), 2)) # i had a loop here lol. It was a bad code lol.
    ridge_penalty = alpha * np.sum(w ** 2)

    return mse + ridge_penalty