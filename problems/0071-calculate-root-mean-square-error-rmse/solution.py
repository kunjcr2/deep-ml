
import numpy as np

def rmse(y_true, y_pred):
    # Write your code here
    if y_pred.size != y_true.size:
        raise ValueError

    if y_pred.size == 0:
        raise ValueError

    rmse_res = np.sqrt(np.mean(np.power((y_true-y_pred), 2)))
    return round(rmse_res,3)
