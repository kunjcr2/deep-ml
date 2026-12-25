import numpy as np

def softmax_derivative(x: list[float]) -> list[list[float]]:
    """
    Compute the Jacobian matrix of the softmax function.
    
    Args:
        x: Input vector of real numbers
        
    Returns:
        Jacobian matrix J where J[i][j] = d(softmax_i)/d(x_j)
    """
    # Your code here
    sm = softmax(x)
    ans = []
    for i in range(len(x)):
        temp = []
        for j in range(len(x)):
            if i==j:
                temp.append(sm[i]*(1-sm[i]))
            else:
                temp.append(-sm[i]*sm[j])
        ans.append(temp)

    return ans

def softmax(x):
    shifted = x - np.max(x)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)
