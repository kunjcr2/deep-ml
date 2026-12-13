import numpy as np

def warmup_cosine_schedule(T: int, W: int, lr_max: float, lr_min: float) -> list[float]:
    """
    Compute learning rate schedule with linear warmup and cosine decay.
    
    Args:
        T: Total number of training steps
        W: Number of warmup steps
        lr_max: Maximum learning rate (reached after warmup)
        lr_min: Minimum learning rate (reached at end of training)
    
    Returns:
        List of learning rates for each step
    """
    # Your code here
    warmup = np.linspace(0, lr_max, W+1).tolist()
    if W == 0:
        warmup = [lr_max]
    if W == T:
        return np.linspace(0, lr_max, T + 1)[:-1].tolist()
    
    for t in range(W+1, T): # continuing from wheres left
        lr_t = lr_min + 0.5*(lr_max-lr_min)*(1 + np.cos(((t-W)/(T-W))*np.pi)) # How far am I from the currrent, how many steps there are to take
        warmup.append(float(lr_t))
    
    return warmup
