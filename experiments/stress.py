"""Examples 1 and 2, same 500 random paths for every method at each delta."""

import warnings

import mpmath as mp
import numpy as np
from common import save
from scipy.linalg import LinAlgWarning

from nla_kalman.filters import METHODS, Filter
from nla_kalman.models import satellite, simulate
from nla_kalman.reference import covariance_metrics, matrix, reference


def run():
    summary, trace, precision = [], [], []
    for exponent in range(15):
        delta = 10.0**-exponent if exponent else None
        original = satellite(delta)
        truth, observations = simulate(original, 100, 500, 9301)
        for dtype in (np.float32, np.float64):
            model, z = original.cast(dtype), observations.astype(dtype)
            ref = reference(model, z[:, :, :1])
            with mp.workdps(80):
                directions = [mp.eigsy(p)[1][:, 0] for _, p, _ in ref]
                conditions = []
                for _, _, s in ref:
                    ev = mp.eigsy(s, eigvals_only=True)
                    conditions.append(float(ev[ev.rows - 1] / ev[0]))
            expected_rmse = float(
                mp.sqrt(
                    sum(mp.fsum(p[i, i] for i in range(4)) for _, p, _ in ref)
                    / len(ref)
                )
            )
            if exponent in (0, 7, 14):
                check = reference(model, z[:, :, :1], 120)
                with mp.workdps(120):
                    precision.append(
                        {
                            "exponent": exponent,
                            "dtype": dtype.__name__,
                            "max_relative_P": float(
                                max(
                                    mp.norm(p - q) / mp.norm(q)
                                    for (_, p, _), (_, q, _) in zip(ref, check)
                                )
                            ),
                            "max_abs_x": float(
                                max(
                                    mp.norm(x - y)
                                    for (x, _, _), (y, _, _) in zip(ref, check)
                                )
                            ),
                        }
                    )
            for method in (*METHODS, "Paper-inverse", "Joseph-LU"):
                filt = Filter(model, method, 500)
                errors, failure, first_psd = [], "", None
                key = {
                    "example": 2 if exponent else 1,
                    "exponent": exponent,
                    "delta": delta,
                    "dtype": dtype.__name__,
                    "method": method,
                }
                try:
                    with (
                        np.errstate(over="raise", invalid="raise", divide="raise"),
                        mp.workdps(80),
                        warnings.catch_warnings(record=True) as notices,
                    ):
                        warnings.simplefilter("always", LinAlgWarning)
                        for k, measure in enumerate(z):
                            filt.predict()
                            filt.update(measure)
                            if (
                                not np.isfinite(filt.x).all()
                                or not np.isfinite(filt.value).all()
                            ):
                                raise FloatingPointError(
                                    "nonfinite state or covariance"
                                )
                            rx, p, _ = ref[k]
                            pe, weak, skew = covariance_metrics(filt, p, directions[k])
                            actual = filt.covariance()
                            eig = np.linalg.eigvalsh((actual + actual.T) / 2)
                            min_scaled = eig[0] / max(np.max(abs(eig)), 1e-300)
                            if (
                                first_psd is None
                                and min_scaled < -10 * np.finfo(dtype).eps
                            ):
                                first_psd = k + 1
                            trace.append(
                                dict(
                                    **key,
                                    step=k + 1,
                                    rel_P=pe,
                                    weak_error=weak,
                                    skew=skew,
                                    min_eig_scaled=min_scaled,
                                    cond_S_ref=conditions[k],
                                    abs_x_error=float(
                                        mp.norm(matrix(filt.x[:, :1]) - rx)
                                    ),
                                )
                            )
                            errors.append((filt.x.astype(float) - truth[k]) ** 2)
                except (np.linalg.LinAlgError, FloatingPointError, ValueError) as err:
                    failure = str(err)
                row = dict(
                    **key,
                    completed_steps=len(errors),
                    runs=500,
                    solver_warnings=sum(
                        issubclass(w.category, LinAlgWarning) for w in notices
                    ),
                    failure=failure,
                    first_failed_step=k + 1 if failure else None,
                    first_psd_step=first_psd,
                    rows_distinct=bool(exponent and model.H[1, -1] != model.H[0, -1]),
                    max_cond_S=max(conditions),
                    matched_model_rmse=expected_rmse,
                )
                if not failure:
                    mse_by_run = np.mean(errors, axis=0).sum(axis=0)
                    rms = np.sqrt(np.mean(errors, axis=(0, 2)))
                    row.update(
                        rmse_norm=np.linalg.norm(rms),
                        rmse_se=mse_by_run.std(ddof=1)
                        / (2 * np.sqrt(500 * mse_by_run.mean())),
                        **{f"rmse_x{i + 1}": v for i, v in enumerate(rms)},
                    )
                summary.append(row)
    save("satellite", summary)
    save("satellite_steps", trace)
    save("reference_precision", precision)


if __name__ == "__main__":
    run()
