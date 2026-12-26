"""Tests for the pure Python dynamic tensor and autograd engine."""

import numpy as np
import pytest
from app.services.tensor_engine import Tensor, trace_computational_graph


def test_tensor_initialization_and_attributes():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    assert t.shape == (2, 2)
    assert t.dtype == np.float32
    assert t.requires_grad is True
    assert t.grad is None


def test_tensor_addition_and_gradient():
    a = Tensor([2.0, 3.0], requires_grad=True)
    b = Tensor([4.0, 5.0], requires_grad=True)
    c = a + b
    loss = c.sum()
    loss.backward()

    np.testing.assert_allclose(c.data, np.array([6.0, 8.0]))
    np.testing.assert_allclose(a.grad, np.array([1.0, 1.0]))
    np.testing.assert_allclose(b.grad, np.array([1.0, 1.0]))


def test_tensor_multiplication_and_gradient():
    x = Tensor([3.0, -2.0], requires_grad=True)
    y = Tensor([4.0, 5.0], requires_grad=True)
    z = x * y
    loss = z.sum()
    loss.backward()

    np.testing.assert_allclose(z.data, np.array([12.0, -10.0]))
    np.testing.assert_allclose(x.grad, np.array([4.0, 5.0]))
    np.testing.assert_allclose(y.grad, np.array([3.0, -2.0]))


def test_tensor_matmul_and_gradient():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    w = Tensor([[0.5, -0.5], [1.0, 2.0]], requires_grad=True)
    out = x @ w
    loss = out.sum()
    loss.backward()

    # Manual analytical gradient: d(sum(X @ W))/dX = 1 @ W^T, d/dW = X^T @ 1
    expected_out = np.array([[2.5, 3.5], [5.5, 6.5]], dtype=np.float32)
    np.testing.assert_allclose(out.data, expected_out)
    assert x.grad is not None
    assert w.grad is not None


def test_tensor_relu_and_gelu_activations():
    x = Tensor([-2.0, 0.0, 3.0], requires_grad=True)
    r = x.relu()
    np.testing.assert_allclose(r.data, np.array([0.0, 0.0, 3.0]))
    r.sum().backward()
    np.testing.assert_allclose(x.grad, np.array([0.0, 0.0, 1.0]))

    # Test GELU forward values
    y = Tensor([0.0, 1.0], requires_grad=True)
    g = y.gelu()
    np.testing.assert_allclose(g.data[0], 0.0, atol=1e-5)
    assert g.data[1] > 0.8  # GELU(1.0) approx 0.8413


def test_computational_graph_tracing():
    inp = Tensor([1.0, 2.0], requires_grad=False)
    w = Tensor([0.5, 0.5], requires_grad=True)
    b = Tensor([0.1, 0.1], requires_grad=True)
    out = (inp * w + b).relu()

    nodes, edges = trace_computational_graph(out)
    assert len(nodes) >= 4
    assert len(edges) >= 3
    op_types = [n["op_type"] for n in nodes]
    assert "relu" in op_types
    assert "add" in op_types


def test_tensor_mean_and_gradient():
    # Test scalar mean
    x = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    m = x.mean()
    np.testing.assert_allclose(m.data, 2.5)
    m.backward()
    np.testing.assert_allclose(x.grad, np.array([0.25, 0.25, 0.25, 0.25]))

    # Test mean with axis
    y = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    m2 = y.mean(axis=0)
    np.testing.assert_allclose(m2.data, np.array([2.0, 3.0]))
    m2.backward(np.ones_like(m2.data))
    np.testing.assert_allclose(y.grad, np.array([[0.5, 0.5], [0.5, 0.5]]))


def test_tensor_mean_and_gradient_keepdims():
    # Test mean with axis and keepdims=True
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    m = x.mean(axis=0, keepdims=True)
    np.testing.assert_allclose(m.data, np.array([[2.0, 3.0]]))
    m.backward(np.ones_like(m.data))
    np.testing.assert_allclose(x.grad, np.array([[0.5, 0.5], [0.5, 0.5]]))

    # Test mean with keepdims=True, no axis (scalar -> keepdims retains dims)
    y = Tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    n = y.mean(keepdims=True)
    np.testing.assert_allclose(n.data, np.array([2.5]))
    n.backward()
    np.testing.assert_allclose(y.grad, np.array([0.25, 0.25, 0.25, 0.25]))


def test_tensor_mean_and_gradient_negative_axis():
    # Test mean with negative axis
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    m = x.mean(axis=-1)
    np.testing.assert_allclose(m.data, np.array([2.0, 5.0]))
    m.backward(np.ones_like(m.data))
    np.testing.assert_allclose(x.grad, np.full_like(x.data, 1.0 / 3.0))

    # Test mean with negative axis and keepdims
    y = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    n = y.mean(axis=-2, keepdims=True)
    np.testing.assert_allclose(n.data, np.array([[3.0, 4.0]]))
    n.backward(np.ones_like(n.data))
    np.testing.assert_allclose(y.grad, np.full_like(y.data, 1.0 / 3.0))


def test_tensor_transpose_and_gradient():
    # Test 2D transpose
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    tp = x.transpose()
    np.testing.assert_allclose(tp.data, np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]))
    tp.backward(np.ones_like(tp.data))
    np.testing.assert_allclose(x.grad, np.ones_like(x.data))

    # Test 3D transpose with custom axes
    z = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4), requires_grad=True)
    tp3 = z.transpose(2, 0, 1)
    assert tp3.shape == (4, 2, 3)
    tp3.backward(np.ones_like(tp3.data))
    np.testing.assert_allclose(z.grad, np.ones_like(z.data))


def test_tensor_reshape_and_gradient():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    r = x.reshape(4)
    np.testing.assert_allclose(r.data, np.array([1.0, 2.0, 3.0, 4.0]))
    r.backward(np.ones_like(r.data))
    np.testing.assert_allclose(x.grad, np.ones_like(x.data))


def test_tensor_mean_and_gradient_multiple_axes():
    # Test mean with tuple of axes, keepdims=False
    x = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4), requires_grad=True)
    m = x.mean(axis=(0, 2))
    np.testing.assert_allclose(m.data, np.array([7.5, 11.5, 15.5]))
    m.backward(np.ones_like(m.data))
    expected = np.full_like(x.data, 1.0 / 8.0)
    np.testing.assert_allclose(x.grad, expected)

    # Test mean with tuple of axes, keepdims=True
    # axis=(0,2) on (2,3,4) reduces axes 0 and 2, keepdims retains them as size 1
    # shape becomes (1, 3, 1)
    x2 = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4), requires_grad=True)
    m2 = x2.mean(axis=(0, 2), keepdims=True)
    # Data shape is (1, 3, 1), values are the means over the reduced axes
    np.testing.assert_allclose(m2.data, np.array([[[7.5], [11.5], [15.5]]]))
    m2.backward(np.ones_like(m2.data))
    expected2 = np.full_like(x2.data, 1.0 / 8.0)
    np.testing.assert_allclose(x2.grad, expected2)


def test_tensor_mean_and_gradient_negative_axes():
    # Test mean with negative axes
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    m = x.mean(axis=-1)
    np.testing.assert_allclose(m.data, np.array([2.0, 5.0]))
    m.backward(np.ones_like(m.data))
    np.testing.assert_allclose(x.grad, np.full_like(x.data, 1.0 / 3.0))

    # Test mean with negative axes and keepdims
    y = Tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], requires_grad=True)
    n = y.mean(axis=-2, keepdims=True)
    # axis=-2 on 3D tensor means axis 1 (middle), shape becomes (2, 1, 2)
    np.testing.assert_allclose(n.data, np.array([[[2., 3.]], [[6., 7.]]]))
    n.backward(np.ones_like(n.data))
    np.testing.assert_allclose(y.grad, np.full_like(y.data, 1.0 / 2.0))


def test_tensor_mean_and_gradient_negative_tuple_axes():
    # Test mean with negative tuple axes
    # axis=(-1,-2) on 3D tensor reduces last two axes
    x = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4), requires_grad=True)
    m = x.mean(axis=(-1, -2))
    # Reduces axes -1 (size 4) and -2 (size 3), keeps axis 0 (size 2)
    # shape becomes (2,), values are means over the reduced axes
    np.testing.assert_allclose(m.data, np.array([5.5, 17.5]))
    m.backward(np.ones_like(m.data))
    # Gradient is 1/(3*4) = 1/12 since we reduced over 2 axes with 3 and 4 elements
    expected = np.full_like(x.data, 1.0 / 12.0)
    np.testing.assert_allclose(x.grad, expected)

    # Test mean with negative tuple axes and keepdims
    y = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4), requires_grad=True)
    n = y.mean(axis=(-1, -2), keepdims=True)
    # shape becomes (2, 1, 1) - reduced axes retained as size 1
    np.testing.assert_allclose(n.data, np.array([[[5.5]], [[17.5]]]))
    n.backward(np.ones_like(n.data))
    expected2 = np.full_like(y.data, 1.0 / 12.0)
    np.testing.assert_allclose(y.grad, expected2)
