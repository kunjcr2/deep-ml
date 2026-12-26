import numpy as np

def divide_on_feature(X, feature_i, threshold):
    # Your code here
    ans1 = []
    ans2 = []
    for x in X:
        if x[feature_i] >= threshold:
            ans1.append(x)
        else:
            ans2.append(x)

    return [ans1, ans2]