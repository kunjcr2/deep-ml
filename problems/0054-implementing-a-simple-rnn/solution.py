import numpy as np

def rnn_forward(
    input_sequence: list[list[float]], initial_hidden_state: list[float], 
    Wx: list[list[float]], 
    Wh: list[list[float]], 
    b: list[float]) -> list[float]:
    # Your code here
    final_hidden_state = initial_hidden_state
    for input in input_sequence:
        ft = np.array(Wh) @ np.array(final_hidden_state)
        st = np.array(Wx) @ np.array(input)

        final_hidden_state = np.tanh(ft + st + b)
    
    return final_hidden_state