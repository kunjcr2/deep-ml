import numpy as np

def multi_head_latent_attention(
    X: np.ndarray,
    W_dkv: np.ndarray,
    W_uk: np.ndarray,
    W_uv: np.ndarray,
    W_dq: np.ndarray,
    W_uq: np.ndarray,
    W_o: np.ndarray,
    n_heads: int
) -> tuple:
    """
    Perform Multi-Head Latent Attention (MLA).
    
    Args:
        X: Input tensor of shape (seq_len, d_model)
        W_dkv: Down-projection for KV compression (d_model, d_c_kv)
        W_uk: Up-projection for keys (d_c_kv, d_model)
        W_uv: Up-projection for values (d_c_kv, d_model)
        W_dq: Down-projection for query compression (d_model, d_c_q)
        W_uq: Up-projection for queries (d_c_q, d_model)
        W_o: Output projection (d_model, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Tuple of (output, c_kv) where:
        - output: shape (seq_len, d_model)
        - c_kv: compressed KV latent of shape (seq_len, d_c_kv)
    """

    # down project and up project
    s, d = X.shape
    c_kv = X @ W_dkv # (seq_len, d_c_kv)
    c_q = X @ W_dq # (seq_len, d_c_q)

    K = c_kv @ W_uk # (seq_len, d_model)
    V = c_kv @ W_uv # (seq_len, d_model)
    Q = c_q @ W_uq # (seq_len, d_model)

    # attention now
    Q = Q.reshape(s, n_heads, -1).transpose(1,0,2)
    K = K.reshape(s, n_heads, -1).transpose(1,0,2)
    V = V.reshape(s, n_heads, -1).transpose(1,0,2)
    # All three matrix above are at (n_heads, seq_len, d_head)

    attn_scores = (Q @ K.transpose(0,2,1))/(np.sqrt(K.shape[-1])) # (n_heads, s, s) <- forgot the sqrt - 1
    # changing the loops - 2
    attn_weights = [] # shape same as above
    for n_head in attn_scores:
        temp1 = []
        for attn_score in n_head:
            temp1.append(softmax_stable(attn_score))
        attn_weights.append(temp1)
    attn_weights = np.array(attn_weights)

    out = attn_weights @ V # (n_heads, s, s) @ (n_heads, s, d_head) -> (n_heads, s, d_head)
    out = out.transpose(1,0,2) # (s, n_heads, d_head)
    out = out.reshape(s, d)
    out = out @ W_o # (s, d_model)

    return out, c_kv

def softmax_stable(x):
    return np.exp(x - np.max(x)) / np.sum(np.exp(x - np.max(x)), axis=0)

