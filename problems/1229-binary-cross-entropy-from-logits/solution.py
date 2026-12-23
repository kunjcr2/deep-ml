import torch

def bce_with_logits(logits, targets):
    """Mean BCE-with-logits loss, numerically stable, rounded to 4 decimals.

    Args:
        logits (torch.Tensor): 1-D raw logits.
        targets (torch.Tensor): 1-D binary targets in {0, 1}, same shape.

    Returns:
        float: mean loss rounded to 4 decimal places.
    """
    # TODO: stable BCE-with-logits, mean, round to 4 decimals
    zeroes = torch.zeros_like(logits)
    
    ft = torch.maximum(logits, zeroes)
    st = logits * targets
    
    nexp_logits = torch.exp(torch.tensor([-abs(logit) for logit in logits]))
    tt = torch.log(1 + nexp_logits)

    return torch.mean(ft - st + tt).item()