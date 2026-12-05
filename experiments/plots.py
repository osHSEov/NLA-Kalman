"""Figures from the saved measurements; no filtering or timing here."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import FIG, OUT

from nla_kalman.filters import METHODS

STYLE = dict(zip(METHODS, ["#067673", "#d36b24", "#374bab", "#a93872"]))
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "font.size": 10,
    }
)


def finish(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def stress():
    summary = pd.read_csv(OUT / "satellite.csv").query("example==2")
    steps = pd.read_csv(OUT / "satellite_steps.csv").query("example==2")
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
    for col, dtype in enumerate(("float32", "float64")):
        ax[0, col].set_title(dtype)
        for method, color in STYLE.items():
            subset = summary.query("dtype==@dtype and method==@method")
            complete = subset.completed_steps == 100
            good = subset[complete]
            ax[0, col].semilogy(
                good.exponent, good.rmse_norm, ".-", color=color, label=method
            )
            bad = subset[~complete]
            ax[0, col].scatter(
                bad.exponent,
                np.full(len(bad), 0.05 + 0.01 * list(METHODS).index(method)),
                marker="x",
                color=color,
            )
            frame = steps.query("dtype==@dtype and method==@method")
            err = frame.groupby("exponent").rel_P.max().reindex(good.exponent)
            ax[1, col].semilogy(err.index, err.values, ".-", color=color)
        ax[1, col].set_xlabel(r"$-\log_{10}\delta$")
        ax[1, col].set_xticks([1, 3, 5, 7, 9, 11, 13, 14])
    ax[0, 0].set_ylabel("State RMSE norm, 500 paths")
    ax[1, 0].set_ylabel("Max relative covariance error")
    ax[0, 1].legend(ncol=2)
    fig.suptitle("Satellite stress test   /   crosses mark interrupted runs")
    finish(fig, "satellite")


def scaling():
    data = pd.read_csv(OUT / "scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, dtype in zip(axes, ("float32", "float64")):
        for method, color in STYLE.items():
            y = (
                data.query("dtype==@dtype and method==@method")
                .groupby("exponent")
                .rel_P.max()
            )
            ax.semilogy(y.index, y, "o-", color=color, label=method)
        ax.set(xlabel="Coordinate scale exponent j", title=dtype)
    axes[0].set_ylabel("Max relative covariance error in original units")
    axes[1].legend()
    finish(fig, "scaling")


def cost():
    data = pd.read_csv(OUT / "cost.csv").query('dtype=="float64" and m==n/2')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, color in STYLE.items():
        d = data.query("method==@method")
        axes[0].loglog(d.n, d.us_step, "o-", color=color, label=method)
        axes[0].fill_between(d.n, d.min_us, d.max_us, color=color, alpha=0.12)
        axes[1].loglog(d.n, d.traced_peak_bytes / 1024, "o-", color=color)
    for ax in axes:
        ax.set_xlabel("State dimension n")
        ax.set_xticks([4, 16, 32, 64, 128], labels=["4", "16", "32", "64", "128"])
    axes[0].set_ylabel("Median microseconds per step (range shaded)")
    axes[1].set_ylabel("Peak traced allocations (KiB)")
    axes[0].legend()
    fig.suptitle("Dense filters in float64, m = n/2")
    finish(fig, "cost")


def applications():
    data = pd.read_csv(OUT / "application_steps.csv").query(
        'method=="Joseph" and dtype=="float64" and exponent==0'
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    for ax, case in zip(axes, ("train", "solar")):
        d = data.query("case==@case and scored==True")
        x = d.step * 2 if case == "train" else d.step
        ax.plot(x, d.observed, label="Observation", color="#888888")
        ax.plot(x, d.prediction, label="One-step forecast", color=STYLE["QR"], lw=1.2)
        ax.set_xlabel("Time (s)" if case == "train" else "Months since Nov 1951")
        ax.set_ylabel(
            "GPS position (m)" if case == "train" else "Solar radio flux (series units)"
        )
    axes[0].legend()
    finish(fig, "applications")


def diagnostics():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    sat = pd.read_csv(OUT / "satellite_steps.csv").query(
        'exponent==7 and dtype=="float64"'
    )
    dim = pd.read_csv(OUT / "dimension.csv").query('delta==1e-7 and dtype=="float64"')
    for method, color in STYLE.items():
        d = sat.query("method==@method")
        axes[0].semilogy(d.step, d.weak_error, color=color, label=method)
        d = dim.query("method==@method")
        axes[1].loglog(d.n, d.spectral_P, "o-", color=color)
    axes[0].set(xlabel="Satellite update", ylabel="Relative error in weakest variance")
    axes[0].legend()
    axes[1].set(xlabel="State dimension n", ylabel="Spectral norm of covariance error")
    axes[1].set_xticks([4, 16, 32, 64, 128], labels=["4", "16", "32", "64", "128"])
    fig.suptitle(r"Covariance diagnostics in float64, $\delta=10^{-7}$")
    finish(fig, "diagnostics")


if __name__ == "__main__":
    stress()
    scaling()
    cost()
    applications()
    diagnostics()
