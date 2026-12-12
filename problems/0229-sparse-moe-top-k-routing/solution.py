import torch

def moe_topk_routing(
    router_logits: torch.Tensor,
    expert_outputs: torch.Tensor,
    k: int
) -> torch.Tensor:
    """
    Perform top-k expert routing for a Mixture-of-Experts layer.
    
    For each token:
    1. Select the top-k experts based on router_logits
    2. Compute softmax weights over only the selected experts
    3. Return weighted combination of the selected expert outputs
    
    Args:
        router_logits: Shape (batch_size, num_experts)
                      Raw scores from the router for each expert
        expert_outputs: Shape (batch_size, num_experts, hidden_dim)
                       Output from each expert for each input
        k: Number of experts to select per token
        
    Returns:
        Shape (batch_size, hidden_dim) - weighted combination of expert outputs
    """
    # 1. Find top-k experts
    topk_logits, topk_indices = torch.topk(
        router_logits, k, dim=-1
    )

    # 2. Softmax ONLY the selected experts
    weights = torch.softmax(topk_logits, dim=-1)

    ans = []

    # 3. For each token
    for tok in range(len(router_logits)):

        weighted_output = torch.zeros_like(expert_outputs[tok, 0])

        for j in range(k):
            expert_idx = topk_indices[tok, j]

            weighted_output += (
                weights[tok, j] *
                expert_outputs[tok, expert_idx]
            )

        ans.append(weighted_output)

    return torch.stack(ans)