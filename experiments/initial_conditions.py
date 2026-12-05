"""Sensitivity of the paper's RMSE statistic to sampling of the prior."""

import numpy as np
from common import save

from nla_kalman.filters import Filter
from nla_kalman.models import satellite, simulate


def run():
    rows = []
    for delta in (None, 0.1, 1e-7):
        model = satellite(delta)
        fixed = model.L0 @ np.random.default_rng(42).normal(size=(4, 1))
        for label, initial in (
            ("draw_each", None),
            ("fixed_draw", fixed),
            ("fixed_mean", model.x0),
        ):
            truth, z = simulate(model, 100, 500, 9301, initial)
            filt = Filter(model, "QR", 500)
            total = np.zeros(500)
            for x, obs in zip(truth, z):
                filt.predict()
                filt.update(obs)
                total += ((x - filt.x) ** 2).sum(axis=0) / len(z)
            rows.append(
                {
                    "delta": delta,
                    "initial": label,
                    "rmse": np.sqrt(total.mean()),
                    "se": total.std(ddof=1) / (2 * np.sqrt(500 * total.mean())),
                }
            )
    save("initial_conditions", rows)


if __name__ == "__main__":
    run()
