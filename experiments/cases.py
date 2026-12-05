import mpmath as mp
import numpy as np
from common import ROOT, save

from nla_kalman.filters import FACTORED, METHODS, Filter
from nla_kalman.models import Model, dense, motion, rescale, simulate
from nla_kalman.reference import double, reference


def scaling():
    original = dense(4, 2)
    _, z = simulate(original, 100, 1, 287)
    ref = reference(original, z)
    rows = []
    for exponent in (0, 2, 4, 6, 8, 10, 12):
        scales = np.geomspace(1.0, 10.0**exponent, 4)
        transformed = rescale(original, scales)
        with mp.workdps(80):
            D = mp.diag(scales.tolist())
            spectra = [mp.eigsy(D * p * D, eigvals_only=True) for _, p, _ in ref]
            conditions = [float(e[e.rows - 1] / e[0]) for e in spectra]
        for dtype in (np.float32, np.float64):
            model = transformed.cast(dtype)
            obs = z.astype(dtype)
            rounded = reference(model, obs)
            for method in METHODS:
                filt = Filter(model, method)
                for k, measure in enumerate(obs):
                    filt.predict()
                    filt.update(measure)
                    p = filt.covariance() / scales[:, None] / scales
                    state = filt.x / scales[:, None]
                    xref, pref, sref = map(double, ref[k])
                    xr, pr, sr = map(double, rounded[k])
                    pr = pr / scales[:, None] / scales
                    rows.append(
                        {
                            "exponent": exponent,
                            "dtype": dtype.__name__,
                            "method": method,
                            "step": k + 1,
                            "cond_P_ref": conditions[k],
                            "cond_S_ref": np.linalg.cond(sref),
                            "rel_S_input": np.linalg.norm(sr - sref)
                            / np.linalg.norm(sref),
                            "rel_P": np.linalg.norm(p - pref) / np.linalg.norm(pref),
                            "abs_x": np.linalg.norm(state - xref),
                            "rel_P_arithmetic": np.linalg.norm(p - pr)
                            / np.linalg.norm(pr),
                            "abs_x_arithmetic": np.linalg.norm(
                                state - xr / scales[:, None]
                            ),
                        }
                    )
    save("scaling", rows)


def applications():
    gps = np.loadtxt(ROOT / "data/train_gps.txt")
    solar = np.loadtxt(ROOT / "data/solar_flux.txt")
    solar_model = motion(1.0, 0.8, 12.0)
    solar_model.x0 = np.array([[solar[0, 2]], [0.0]])
    cases = [
        ("train", motion(2.0, bias=0.2), gps, 0),
        ("solar", solar_model, solar[1:, 2], int(0.8 * len(solar)) - 1),
    ]
    rows, steps = [], []
    for name, original, values, start in cases:
        base = Filter(original, "Joseph")
        states = []
        for value in values:
            base.predict()
            base.update(np.array([[value]]))
            states.append(base.x[:, 0].copy())
        for exponent in (0, 6):
            scales = np.array([1.0, 10.0**exponent])
            for dtype in (np.float32, np.float64):
                model = rescale(original, scales).cast(dtype)
                for method in METHODS:
                    filt = Filter(model, method)
                    residuals, whitened, diffs = [], [], []
                    for k, value in enumerate(values):
                        filt.predict()
                        forecast = (model.H @ filt.x).item()
                        r, s = filt.update(np.array([[value]], dtype=dtype))
                        sd = abs(s.item()) if method in FACTORED else np.sqrt(s.item())
                        state = filt.x[:, 0].astype(float) / scales
                        diffs.append(abs(state - states[k]))
                        residuals.append(value - forecast)
                        whitened.append(r.item() / sd)
                        steps.append(
                            {
                                "case": name,
                                "dtype": dtype.__name__,
                                "exponent": exponent,
                                "method": method,
                                "step": k + 1,
                                "scored": k >= start,
                                "observed": value,
                                "prediction": forecast,
                                "state1": state[0],
                                "state2": state[1],
                                "innovation": r.item(),
                                "normalized": r.item() / sd,
                            }
                        )
                    r = np.array(residuals[start:])
                    diff = np.max(diffs[start:], axis=0)
                    rows.append(
                        {
                            "case": name,
                            "dtype": dtype.__name__,
                            "exponent": exponent,
                            "method": method,
                            "n_scored": len(r),
                            "pred_rmse": np.sqrt(np.mean(r**2)),
                            "mean_innovation": r.mean(),
                            "mean_NIS": np.mean(np.square(whitened[start:])),
                            "max_state1_gap": diff[0],
                            "max_state2_gap": diff[1],
                        }
                    )
    save("applications", rows)
    save("application_steps", steps)


def duration():
    model = motion()
    truth, z = simulate(model, 10000, 1, 434)
    rows = []
    for dtype in (np.float32, np.float64):
        m, obs = model.cast(dtype), z.astype(dtype)
        ref = reference(m, obs)
        for method in METHODS:
            filt = Filter(m, method)
            squared = np.zeros(2)
            for k, measure in enumerate(obs):
                filt.predict()
                filt.update(measure)
                squared += (filt.x[:, 0].astype(float) - truth[k, :, 0]) ** 2
                if k + 1 in (1, 10, 100, 1000, 10000):
                    x, p, _ = map(double, ref[k])
                    rows.append(
                        {
                            "dtype": dtype.__name__,
                            "method": method,
                            "steps": k + 1,
                            "rel_P": np.linalg.norm(filt.covariance() - p)
                            / np.linalg.norm(p),
                            "position_gap": abs(x[0, 0] - filt.x[0, 0]),
                            "speed_gap": abs(x[1, 0] - filt.x[1, 0]),
                            "position_rmse": np.sqrt(squared[0] / (k + 1)),
                            "speed_rmse": np.sqrt(squared[1] / (k + 1)),
                        }
                    )
    save("duration", rows)


def radar():
    # HW12's first measurement corresponds to truth at t=0; use its predict-first convention.
    F = np.kron(np.eye(2), [[1.0, 2.0], [0.0, 1.0]])
    H = np.eye(4)[[0, 2]]
    rows, failures = [], []
    rng = np.random.default_rng(67)
    for distance, sd, sb in ((13500, 20, 0.02), (3500, 20, 0.02), (3500, 50, 0.0015)):
        t = 2 * np.arange(26)
        truth = distance / np.sqrt(2) + t[:, None] * np.array([-50.0, -45.0])
        D = np.linalg.norm(truth, axis=1)
        angle = np.arctan2(truth[:, 0], truth[:, 1])
        ranges = D + sd * rng.normal(size=(500, 26))
        bearings = angle + sb * rng.normal(size=(500, 26))
        for dtype in (np.float32, np.float64):
            for method in METHODS:
                squared, max_r, max_s, failed = [], 0.0, 0.0, 0
                for run, (d, b) in enumerate(zip(ranges, bearings)):
                    m = Model(
                        F,
                        H,
                        np.zeros((4, 1)),
                        np.eye(2),
                        1e5 * np.eye(4),
                        np.array([[40000.0], [-20.0], [40000.0], [-20.0]]),
                        np.zeros((4, 1)),
                    ).cast(dtype)
                    filt = Filter(m, method)
                    err = []
                    try:
                        for k, (radius, theta) in enumerate(zip(d, b)):
                            sin, cos = np.sin(theta), np.cos(theta)
                            m.V = np.array(
                                [
                                    [sd * sin, radius * sb * cos],
                                    [sd * cos, -radius * sb * sin],
                                ],
                                dtype=dtype,
                            )
                            R = m.V @ m.V.T
                            if method not in FACTORED:
                                filt.R = R
                            filt.predict()
                            _, s = filt.update(
                                np.array([[radius * sin], [radius * cos]], dtype=dtype)
                            )
                            s = s.astype(float)
                            max_r = max(max_r, np.linalg.cond(R.astype(float)))
                            max_s = max(
                                max_s,
                                np.linalg.cond(s) ** (2 if method in FACTORED else 1),
                            )
                            err.append(np.sum((filt.x[[0, 2], 0] - truth[k]) ** 2))
                    except np.linalg.LinAlgError as error:
                        failures.append(
                            {
                                "distance": distance,
                                "range_sd": sd,
                                "bearing_sd": sb,
                                "dtype": dtype.__name__,
                                "method": method,
                                "run": run,
                                "step": k + 1,
                                "reason": str(error),
                            }
                        )
                        failed += 1
                        continue
                    squared.extend(err)
                rows.append(
                    {
                        "distance": distance,
                        "range_sd": sd,
                        "bearing_sd": sb,
                        "dtype": dtype.__name__,
                        "method": method,
                        "completed": 500 - failed,
                        "max_cond_R": max_r,
                        "max_cond_S": max_s,
                        "position_rmse": np.sqrt(np.mean(squared)) if squared else None,
                    }
                )
    save("radar", rows)
    save("radar_failures", failures)


if __name__ == "__main__":
    scaling()
    applications()
    duration()
    radar()
