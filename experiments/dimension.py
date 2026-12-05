"""One dense measurement update; analytically reduce the oracle to a 2-D subspace."""

import mpmath as mp
import numpy as np
from common import save

from nla_kalman.filters import METHODS, Filter, Model
from nla_kalman.reference import double, matrix


def run():
    rows = []
    rng = np.random.default_rng(537)
    for n in (4, 16, 32, 64, 128):
        signs = rng.choice([-1.0, 1.0], n)
        contrast = np.ones(n)
        contrast[rng.permutation(n)[: n // 2]] = -1.0
        for delta in (0.01, 0.0001, 1e-7, 1e-9):
            h = np.stack((signs, signs * (1 + delta * contrast)))
            for dtype in (np.float32, np.float64):
                model = Model(
                    np.eye(n),
                    h,
                    np.zeros((n, 1)),
                    np.sqrt(n) * delta * np.eye(2),
                    np.eye(n),
                    np.zeros((n, 1)),
                    np.zeros((n, 1)),
                ).cast(dtype)
                z = np.array([[0.25], [0.25 + delta]], dtype=dtype)
                with mp.workdps(80):
                    # The rounded measurement rows lie in the same 2-D span.
                    # Orthogonal complement keeps unit variance and zero mean.
                    U = matrix(np.column_stack((signs, signs * contrast))) / mp.sqrt(n)
                    h2 = matrix(model.H) * U
                    noise = matrix(model.V)
                    S = h2 * h2.T + noise * noise.T
                    gain = h2.T * S**-1
                    P = double(mp.eye(n) - U * (gain * h2) * U.T)
                    x = double(U * gain * matrix(z))
                    ev = mp.eigsy(S, eigvals_only=True)
                    cond = float(ev[1] / ev[0])
                for method in METHODS:
                    filt = Filter(model, method)
                    row = {
                        "n": n,
                        "delta": delta,
                        "dtype": dtype.__name__,
                        "method": method,
                        "cond_S": cond,
                    }
                    try:
                        filt.predict()
                        filt.update(z)
                        err = filt.covariance() - P
                        row.update(
                            rel_P=np.linalg.norm(err) / np.linalg.norm(P),
                            spectral_P=np.linalg.norm(err, 2),
                            abs_x=np.linalg.norm(filt.x - x),
                            failure="",
                        )
                    except np.linalg.LinAlgError as error:
                        row["failure"] = str(error)
                    rows.append(row)
    save("dimension", rows)


if __name__ == "__main__":
    run()
