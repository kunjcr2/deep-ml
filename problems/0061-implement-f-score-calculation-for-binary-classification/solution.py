import numpy as np
from sklearn.metrics import confusion_matrix

def f_score(y_true, y_pred, beta):
    """
    Calculate F-Score for a binary classification task.

    :param y_true: Numpy array of true labels
    :param y_pred: Numpy array of predicted labels
    :param beta: Weight of recall relative to precision (beta > 1 favours recall)
    :return: F-Score rounded to three decimal places
    """
    cm = confusion_matrix(y_true, y_pred)
    TN = cm[0][0]
    FP = cm[0][1]
    FN = cm[1][0]
    TP = cm[1][1]

    prec = TP/(TP+FP)
    rec = TP/(TP+FN)

    return round((1+beta**2)*((prec*rec)/(((beta**2)*prec)+rec)),3)