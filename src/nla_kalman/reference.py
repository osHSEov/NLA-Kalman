"""Independent arbitrary-precision recursion on the exact binary inputs."""

import mpmath as mp
import numpy as np


def matrix(array):
    return mp.matrix(np.asarray(array, dtype=float).tolist())


def double(a):
    return np.array(a.tolist(), dtype=float)


def reference(model, observations, digits=80):
    with mp.workdps(digits):
        F, H, B, V, L, x, drift = map(
            matrix,
            (model.F, model.H, model.B, model.V, model.L0, model.x0, model.drift),
        )
        P, Q, R = L * L.T, B * B.T, V * V.T
        history = []
        for z in observations:
            x = F * x + drift
            P = F * P * F.T + Q
            S = H * P * H.T + R
            gain = P * H.T * S**-1
            r = matrix(z) - H * x
            x = x + gain * r
            P = P - gain * S * gain.T
            history.append((x, P, S))
        return history


def covariance_metrics(filt, P, direction):
    from .filters import FACTORED

    value = matrix(filt.value)
    actual = value * value.T if filt.method in FACTORED else value
    error = actual - P
    norm = mp.norm(actual)
    return (
        float(mp.norm(error) / mp.norm(P)),
        float(
            abs((direction.T * error * direction)[0]) / (direction.T * P * direction)[0]
        ),
        float(mp.norm(actual - actual.T) / norm) if norm else 0.0,
    )
