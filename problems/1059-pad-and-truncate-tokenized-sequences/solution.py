def pad_and_truncate(sequences, pad_token_id, max_length=None):
    """
    Pad and/or truncate tokenized sequences to a uniform length.

    Args:
        sequences: list of lists of int token ids
        pad_token_id: int, token id used for padding
        max_length: int or None, target length. If None, use the longest sequence length.

    Returns:
        list of lists of int token ids, each of length max_length.
    """
    if sequences == []:
        return []

    if max_length is None:
        max_length = max(len(s) for s in sequences)
    
    ans = []
    for s in sequences:
        if len(s) == max_length:
            ans.append(s)
        elif len(s) > max_length:
            ans.append(s[:max_length])
        else:
            ans.append(s + [pad_token_id]*(max_length - len(s)))

    return ans