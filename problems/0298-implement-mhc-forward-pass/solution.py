import numpy as np

def mhc_forward(
    x: np.ndarray,
    H_pre_raw: np.ndarray,
    H_post_raw: np.ndarray,
    H_res_raw: np.ndarray,
    layer_output: np.ndarray,
    sinkhorn_iters: int = 5
) -> np.ndarray:
    """
    Compute mHC forward pass with manifold-constrained mappings.
    
    The mHC formula is:
        x_out = H_res @ x + H_post.T @ layer_output
    
    Where:
        - H_pre (not used here, already applied to get layer_output)
        - H_post = 2 * sigmoid(H_post_raw)  (non-negative constraint)
        - H_res = Sinkhorn(exp(H_res_raw))  (doubly stochastic constraint)
    
    Args:
        x: Hidden states, shape (n, C) where n is num streams
        H_pre_raw: Raw pre-mapping coefficients, shape (1, n) - not used in this step
        H_post_raw: Raw post-mapping coefficients, shape (1, n)
        H_res_raw: Raw residual mapping coefficients, shape (n, n)
        layer_output: Output from layer F, shape (1, C)
        sinkhorn_iters: Number of Sinkhorn iterations
    
    Returns:
        x_out: Updated hidden states, shape (n, C)
    
    Notes:
        - sigmoid(z) = 1 / (1 + exp(-z))
        - Sinkhorn: start with exp(H_res_raw), alternate row/column normalization
    """
    H_res = np.exp(H_res_raw)
    for iter in range(sinkhorn_iters):
        # row normalization
        H_res = H_res / np.sum(H_res, axis=-1, keepdims=True)
        # col
        H_res = H_res / np.sum(H_res, axis=-2, keepdims=True)

    H_post = 2 * sigmoid(H_post_raw)

    ft = H_res@x
    st = H_post.T@layer_output
    
    return ft + st

def sigmoid(x):
    return 1/(1+np.exp(-x))

