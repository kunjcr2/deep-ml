import numpy as np

class LSTM:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize weights and biases
        self.Wf = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wi = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wc = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wo = np.random.randn(hidden_size, input_size + hidden_size)

        self.bf = np.zeros((hidden_size, 1))
        self.bi = np.zeros((hidden_size, 1))
        self.bc = np.zeros((hidden_size, 1))
        self.bo = np.zeros((hidden_size, 1))

    def forward(self, x, initial_hidden_state, initial_cell_state):
        """
        Processes a sequence of inputs and returns the hidden states, final hidden state, and final cell state.
        """
        T = x.shape[0]
        for t in range(T):
            temp_x = x[t][:, None]
            zt = np.concatenate([initial_hidden_state, temp_x])
            ft = self.sigmoid(self.Wf @ zt + self.bf)
            it = self.sigmoid(self.Wi @ zt + self.bi)
            c_t = np.tanh(self.Wc @ zt + self.bc)
            ot = self.sigmoid(self.Wo @ zt + self.bo)

            ct = (ft * initial_cell_state) + (it * c_t)
            ht = ot * np.tanh(ct)

            initial_hidden_state = ht
            initial_cell_state = ct

        return zt, initial_hidden_state, initial_cell_state

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

