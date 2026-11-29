class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
    def __repr__(self):
        def fmt(x):
            return int(x) if float(x).is_integer() else round(x, 4)
        return f"Value(data={fmt(self.data)}, grad={fmt(self.grad)})"

    def __add__(self, other):
        # Implement addition here
        out = Value(self.data + other.data, _children=(self, other), _op='+')

        def _backward():
            self.grad += 1.0*(out.grad)
            other.grad += 1.0*(out.grad)
        out._backward = _backward

        return out

    def __mul__(self, other):
        # Implement multiplication here
        out = Value(self.data*other.data, _children=(self, other), _op="*")

        def _backward():
            # its .data not .grad
            self.grad += other.data*out.grad
            other.grad += self.data*out.grad
        out._backward = _backward

        return out

    def relu(self):
        # Implement ReLU here
        out = Value(max(0, self.data), _children=(self,), _op="relu") # forgot to add a comma

        def _backward():
            if out.data == 0:
                self.grad += 0.
            else:
                self.grad += 1.0*out.grad
        out._backward = _backward

        return out

    def backward(self):
        # Implement backward pass here
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self) # need to keep outside
        
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()