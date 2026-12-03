def extract_boxed_answer(response: str) -> str:
    """
    Extract the answer from within \boxed{...} in a model response.
    
    Args:
        response: The model's text response containing a boxed answer
    
    Returns:
        The content inside the last \boxed{}, or empty string if not found
    """
    # Your code here
    response_pieces = response.split("\\boxed")
    if response_pieces[0] == response:
        return ""

    ans = ""
    temp = False
    depth = 0
    for c in response_pieces[-1]:
        if c=="{":
            depth += 1
            if depth == 1:
                temp = True
                continue
            ans += "{"
            continue

        elif c=="}":
            depth -= 1
            if depth == 0:
                break

            ans += "}"
            continue
        
        if temp:
            ans += c

    return ans
