def assign_layer_types(num_layers: int, num_dense_hca: int) -> list:
    """Return a list of 'HCA'/'CSA' strings per layer."""
    num_dense_hca = min(num_dense_hca, num_layers)

    num_both = num_layers - num_dense_hca
    ans = ["HCA"] * num_dense_hca

    for i in range(num_both):
        if len(ans) == 0 or ans[-1] == "HCA":
            ans.append("CSA")
        else:
            ans.append("HCA")

    return ans