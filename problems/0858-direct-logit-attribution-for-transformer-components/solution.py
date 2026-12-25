import numpy as np

def direct_logit_attribution(components, ln_scale, W_U, target_token, baseline_token):
    """
    Decompose the logit difference (target - baseline) into per-component contributions.

    Args:
        components: array-like of shape (n_components, d_model)
        ln_scale: positive float, final-norm scaling factor
        W_U: array-like of shape (d_model, vocab_size)
        target_token: int, index of target token
        baseline_token: int, index of baseline token

    Returns:
        List of n_components floats: contribution of each component
        to (logit[target] - logit[baseline]).
    """
    W_U = np.array(W_U)
    diff = np.array(W_U.T[target_token]) - np.array(W_U.T[baseline_token])

    contri = np.dot(np.array(components), diff)

    return contri/ln_scale
