import numpy as np

def moe(
    x: np.ndarray, 
    We: np.ndarray, 
    Wg: np.ndarray, 
    n_experts: int, 
    top_k: int) -> np.ndarray:
    """
    Args:
        x: Input tensor of shape (n_batch, l_seq, d_model)
        We: Expert weights of shape (n_experts, d_model, d_model)
        Wg: Gating weights of shape (d_model, n_experts)
        n_experts: Number of experts
        top_k: Number of experts to route each token to
    Returns:
        Output tensor of shape (n_batch, l_seq, d_model)
    """
    logits_experts_gating = np.array([softmax(i) for i in x @ Wg])

    topk_idx = np.argsort(logits_experts_gating, axis=-1)[..., -top_k:]
    topk_vals = np.take_along_axis(logits_experts_gating, topk_idx, axis=-1)

    topk_probs = topk_vals / np.sum(
        topk_vals,
        axis=-1,
        keepdims=True
    ) # normalizing it

    # holy lol. GPT did help me work with this.
    out = []
    for b in range(len(x)):
        batch_out = []
        for s in range(len(x[0])):
            token_out = []
            for e in topk_idx[b, s]:
                token_out.append(x[b][s] @ We[e])
            batch_out.append(token_out)
        out.append(batch_out)
    # out is output of experts. Now need to multiply them with the weights of the gate and then sum the topk to get the final logits.

    weights = topk_probs[..., None]
    out = np.sum(out*weights, axis=-2)

    return out

def softmax(x):
    shifted = x - np.max(x)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)