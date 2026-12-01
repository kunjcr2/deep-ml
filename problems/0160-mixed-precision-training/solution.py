import numpy as np

class MixedPrecision:
    def __init__(self, loss_scale=1024.0):
        # Initialize loss scaling factor
        self.loss_scale = loss_scale
    
    def forward(self, weights, inputs, targets):
        # Perform forward pass with float16, return scaled loss as a Python float
        inputs = np.array(inputs, dtype=np.float16)
        targets = np.array(targets, dtype=np.float16)
        weights = np.array(weights, dtype=np.float16) # i assumed weights to be float16
        logits = inputs @ weights

        mse = np.array(np.mean(np.power((targets-logits), 2)))

        return float(mse*self.loss_scale)
    
    def backward(self, gradients):
        # Unscale gradients and check for overflow, return as float32
        if gradients is None:
            return float(np.zeros_like(gradients))

        gradients = np.asarray(gradients, dtype=np.float32) # ???

        if not np.all(np.isfinite(gradients)):
            return np.zeros_like(gradients, dtype=np.float32)
        
        return gradients/self.loss_scale