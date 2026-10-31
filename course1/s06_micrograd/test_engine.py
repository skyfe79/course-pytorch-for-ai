from s06_micrograd.value import Value


def test_add_same_node():
    x = Value(3.0)
    y = x + x
    y.backward()
    assert x.grad == 2.0, f"x.grad={x.grad}"


def test_mul_same_node():
    x = Value(3.0)
    z = x * x
    z.backward()
    assert x.grad == 6.0, f"x.grad={x.grad}"


def test_shared_middle():
    x = Value(2.0)
    a = x * 3
    y = a * a + a
    y.backward()
    assert x.grad == 39.0, f"x.grad={x.grad}"


def test_repeated_backward():
    x = Value(2.0)
    a = x * 3
    y = a * a + a
    y.backward()
    y.backward()
    assert x.grad == 39.0, f"x.grad={x.grad}"


TESTS = [
    test_add_same_node,
    test_mul_same_node,
    test_shared_middle,
    test_repeated_backward,
]


def main():
    passed = 0
    for test in TESTS:
        try:
            test()
            print(f"{test.__name__} ok")
            passed += 1
        except AssertionError as e:
            print(f"{test.__name__} FAIL {e}")
    print(f"{passed}/{len(TESTS)} passed")


if __name__ == "__main__":
    main()
