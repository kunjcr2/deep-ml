import numpy as np

def multiquery_attention(X: np.ndarray, W_queries: list, W_key: np.ndarray, W_value: np.ndarray, W_out: np.ndarray) -> np.ndarray:
    """
    Compute Multi-Query Attention.
    
    Args:
        X: Input array of shape (seq_len, d_model)
        W_queries: List of query weight matrices, each (d_model, d_k), one per head
        W_key: Shared key weight matrix of shape (d_model, d_k)
        W_value: Shared value weight matrix of shape (d_model, d_v)
        W_out: Output projection matrix of shape (num_heads * d_v, d_model)
    
    Returns:
        Output array of shape (seq_len, d_model), rounded to 4 decimal places
    """
    S, D_M = X.shape

    Q = X @ W_queries
    K = X @ W_key
    V = X @ W_value

    d_k = K.shape[-1] # last dim for normalization

    attn_scores = Q @ K.T / np.sqrt(d_k)
    attn_weights = softmax(attn_scores)

    out = attn_weights @ V

    # bringing the num_heads and d_k together to get final (S, d_v)
    out = out.transpose(1, 0, 2).reshape(S, -1)
    out = out @ W_out

    return np.round(out, 4)

def softmax(x):
    # I was doing softmax along the wrong axis
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

