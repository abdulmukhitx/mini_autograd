class Value:
    def __init__(self, data, _children=()):
        self.data= data
        self.grad = 0.0
        self.prev=set(_children)
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        out= Value(self.data + other.data, (self, other))
    
        def _backward(): 
                self.grad +=1.0 * out.grad
                other.grad += 1.0 * out.grad
        out._backward= _backward
        return out
    def __mul__ (self, other):
            out= Value(self.data * other.data, (self, other))

            def _backward():
                 self.grad += other.data * out.grad
                 other.grad= self.data * out.grad

            out._backward= _backward
            return out
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other, (self,))

        def _backward():
            self.grad += (other * (self.data ** (other - 1))) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

if __name__ == "__main__":
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    f = Value(-2.0)

    # Forward pass: L = (a * b + c) * f
    e = a * b
    d = e + c
    L = d * f

    # Backward pass (seed L.grad = 1.0 because dL/dL = 1)
    L.grad = 1.0
    L._backward()
    d._backward()
    e._backward()

    print("a:", a)
    print("b:", b)
    print("c:", c)
    print("f:", f)
         

        