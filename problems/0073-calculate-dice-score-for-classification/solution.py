from sklearn.metrics import confusion_matrix
import numpy as np

def dice_score(y_true, y_pred):
    # Write your code here
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    denom = 2 * tp + fp + fn

    if denom == 0:
        return 0.0

    res = (2 * tp) / denom

    return round(res, 3)
