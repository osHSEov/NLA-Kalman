"""Per-step comparisons against the HW6 covariance equations in binary64."""

import numpy as np
from common import save

from nla_kalman.filters import FACTORED, METHODS, Filter
from nla_kalman.models import dense, motion, simulate


def run():
    rows = []
    multivariate = dense(4, 2)
    multivariate.V[1, 0] = 0.12
    for case, model in (("raft", motion()), ("coupled", multivariate)):
        initial = np.array([[5.0], [1.0]]) if case == "raft" else None
        truth, obs = simulate(model, 200, 1, 67, initial)
        for dtype in (np.float32, np.float64):
            for method in METHODS:
                filt = Filter(model.cast(dtype), method)
                x, p = model.x0.copy(), model.L0 @ model.L0.T
                for k, z in enumerate(obs):
                    x = model.F @ x + model.drift
                    p = model.F @ p @ model.F.T + model.B @ model.B.T
                    filt.predict()
                    pred_x = np.linalg.norm(filt.x - x)
                    pred_p = np.linalg.norm(filt.covariance() - p)
                    skip = 51 <= k < 60
                    serr, corr = 0.0, 0.0
                    if not skip:
                        s = model.H @ p @ model.H.T + model.V @ model.V.T
                        gain = p @ model.H.T @ np.linalg.inv(s)
                        dx = gain @ (z - model.H @ x)
                        x += dx
                        p = (np.eye(len(x)) - gain @ model.H) @ p
                        prev = filt.x.copy()
                        _, returned = filt.update(z.astype(dtype))
                        returned = returned.astype(float)
                        if method in FACTORED:
                            returned = returned @ returned.T
                        serr = np.linalg.norm(returned - s)
                        corr = np.linalg.norm(filt.x - prev - dx)
                    rows.append(
                        {
                            "case": case,
                            "dtype": dtype.__name__,
                            "method": method,
                            "step": k + 1,
                            "missing": skip,
                            "pred_x": pred_x,
                            "pred_P": pred_p,
                            "S_error": serr,
                            "correction_error": corr,
                            "post_x": np.linalg.norm(filt.x - x),
                            "post_P": np.linalg.norm(filt.covariance() - p),
                            "error_truth": np.linalg.norm(filt.x - truth[k]),
                        }
                    )
    save("equivalence", rows)


if __name__ == "__main__":
    run()
