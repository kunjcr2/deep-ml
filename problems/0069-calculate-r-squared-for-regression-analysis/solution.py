
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    y_true_mean = np.mean(y_true, keepdims=True)
    num = np.sum(np.power((y_true-y_pred), 2))
    den = np.sum(np.power((y_true-y_true_mean), 2))

    return 1 - (num/den)