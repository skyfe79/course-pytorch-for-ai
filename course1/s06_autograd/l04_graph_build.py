class Node:
    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.parents = tuple(parents)
        self.op = op

    def __repr__(self):
        return f"Node({self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        return Node(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        return Node(self.data * other.data, (self, other), "*")

    def __radd__(self, other):
        return self + other


def build_graph():
    a, b = Node(2.0), Node(3.0)
    c = a * b + 1
    print(f"{c.data=}")
    print(f"{c.op=}")
    print(f"{[p.data for p in c.parents]=}")

    x = Node(4.0)
    y = 1 + x
    print(f"{y.data=}")
    print(f"{y.op=}")
    print(f"{[p.data for p in y.parents]=}")


def build_topo(root):
    topo, visited = [], set()

    def visit(v):
        if v in visited:
            return
        visited.add(v)
        for p in v.parents:
            visit(p)
        topo.append(v)

    visit(root)
    return topo


def topo_order():
    a, b = Node(2.0), Node(3.0)
    e = a * b
    d = e + a
    print([n.data for n in build_topo(d)])
    print([n.data for n in reversed(build_topo(d))])


def main():
    build_graph()
    print()
    topo_order()


if __name__ == "__main__":
    main()
