import numpy as np

from .filters import Model


def motion(dt=1.0, acceleration=0.2, measurement=20.0, bias=0.0):
    g = np.array([[dt**2 / 2], [dt]])
    return Model(
        np.array([[1.0, dt], [0.0, 1.0]]),
        np.array([[1.0, 0.0]]),
        acceleration * g,
        np.array([[measurement]]),
        10 * np.eye(2),
        np.array([[2.0], [0.0]]),
        bias * g,
    )


def satellite(delta=None):
    f = np.array([[1, 1, 0.5, 0.5], [0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0.606]])
    b = np.array([[0], [0], [0], [np.sqrt(0.0063)]])
    if delta is None:
        h, v, l0 = np.eye(1, 4), np.ones((1, 1)), np.diag([1.0, 1.0, 1.0, 0.1])
    else:
        h = np.ones((2, 4))
        h[1, 3] += delta
        v, l0 = delta * np.eye(2), np.eye(4)
    return Model(f, h, b, v, l0, np.zeros((4, 1)), np.zeros((4, 1)))


def dense(n, m, seed=485):
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(n, n)))[0]
    f = (basis * np.linspace(0.65, 0.99, n)) @ basis.T
    return Model(
        f,
        rng.normal(size=(m, n)) / np.sqrt(n),
        0.12 * np.eye(n),
        0.3 * np.eye(m),
        np.eye(n),
        np.zeros((n, 1)),
        np.zeros((n, 1)),
    )


def rescale(model, scales):
    d = scales[:, None]
    return Model(
        d * model.F / d.T,
        model.H / d.T,
        d * model.B,
        model.V,
        d * model.L0,
        d * model.x0,
        d * model.drift,
    )


def simulate(model, steps, runs, seed, initial=None):
    rng = np.random.default_rng(seed)
    x = model.x0 + model.L0 @ rng.normal(size=(len(model.x0), runs))
    if initial is not None:
        x[:] = initial
    truth, observations = [], []
    for _ in range(steps):
        x = (
            model.F @ x
            + model.drift
            + model.B @ rng.normal(size=(model.B.shape[1], runs))
        )
        z = model.H @ x + model.V @ rng.normal(size=(model.V.shape[1], runs))
        truth.append(x)
        observations.append(z)
    return np.array(truth), np.array(observations)
