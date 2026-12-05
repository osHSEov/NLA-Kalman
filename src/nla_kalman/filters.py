"""Dense linear filters. Columns of x and z are independent realizations."""

from dataclasses import dataclass, fields

import numpy as np
from scipy.linalg import cho_solve, cholesky, inv, qr, solve, solve_triangular, svd

METHODS = ("Covariance", "Joseph", "QR", "SVD")
FACTORED = ("QR", "SVD")


@dataclass
class Model:
    F: np.ndarray
    H: np.ndarray
    B: np.ndarray  # Q = B B.T, including rectangular B
    V: np.ndarray  # R = V V.T
    L0: np.ndarray
    x0: np.ndarray
    drift: np.ndarray

    def cast(self, dtype):
        return Model(
            *(np.asarray(getattr(self, f.name), dtype=dtype) for f in fields(self))
        )


def triangular_root(array):
    upper = qr(array.T, mode="r", check_finite=False)[0][: array.shape[0]]
    signs = np.where(upper.diagonal() < 0, -1, 1).astype(upper.dtype)
    return upper.T * signs


def spectral_root(array):
    basis, scales, _ = svd(array, full_matrices=False)
    return basis * scales


class Filter:
    def __init__(self, model, method, runs=1):
        if method not in (*METHODS, "Joseph-LU", "Paper-inverse"):
            raise ValueError(method)
        self.model = model
        self.method = method
        self.x = np.repeat(model.x0, runs, axis=1)
        self.eye = np.eye(len(self.x), dtype=self.x.dtype)
        if method in FACTORED:
            self.value = model.L0.copy()
        else:
            self.value = model.L0 @ model.L0.T
            self.Q = model.B @ model.B.T
            self.R = model.V @ model.V.T

    def covariance(self):
        value = self.value.astype(np.float64)
        return value @ value.T if self.method in FACTORED else value

    def predict(self):
        m = self.model
        self.x = m.F @ self.x + m.drift
        if self.method in FACTORED:
            array = np.column_stack((m.F @ self.value, m.B))
            root = triangular_root if self.method == "QR" else spectral_root
            self.value = root(array)
        else:
            self.value = m.F @ self.value @ m.F.T + self.Q

    def update(self, z):
        """Return innovation and S (covariance methods) or a root of S (QR/SVD)."""
        m = self.model
        innovation = z - m.H @ self.x
        if self.method == "QR":
            count = len(m.H)
            lower = triangular_root(
                np.block(
                    [
                        [m.V, m.H @ self.value],
                        [
                            np.zeros((len(self.x), count), dtype=self.x.dtype),
                            self.value,
                        ],
                    ]
                )
            )
            root = lower[:count, :count]
            self.x += lower[count:, :count] @ solve_triangular(
                root, innovation, lower=True, check_finite=False
            )
            self.value = lower[count:, count:].copy()
            return innovation, root
        if self.method == "SVD":
            projected = m.H @ self.value
            basis, scales, _ = svd(
                np.column_stack((m.V, projected)), full_matrices=False
            )
            # Eqs. 19–23. Associate H.T @ basis before multiplying by P.
            rotated = self.value @ (self.value.T @ (m.H.T @ basis))
            scaled = rotated / (scales * scales)
            gain = scaled @ basis.T
            self.x += scaled @ (basis.T @ innovation)
            self.value = spectral_root(
                np.column_stack(((self.eye - gain @ m.H) @ self.value, gain @ m.V))
            )
            return innovation, basis * scales
        cross = self.value @ m.H.T
        S = m.H @ cross + self.R
        if self.method == "Paper-inverse":
            gain = cross @ inv(S, check_finite=False)
        elif self.method == "Joseph-LU":
            gain = solve(S.T, cross.T, assume_a="gen", check_finite=False).T
        else:
            gain = cho_solve(
                (cholesky(S, lower=True, check_finite=False), True),
                cross.T,
                check_finite=False,
            ).T
        self.x += gain @ innovation
        A = self.eye - gain @ m.H
        if self.method in ("Joseph", "Joseph-LU"):
            self.value = A @ self.value @ A.T + gain @ self.R @ gain.T
        else:
            self.value = A @ self.value
        return innovation, S
