import numpy as np
import pytest

from nla_kalman.filters import FACTORED, METHODS, Filter
from nla_kalman.models import dense, motion, satellite, simulate
from nla_kalman.reference import double, reference


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", ["rank_one", "correlated"])
def test_updates_against_independent_reference(case, method, dtype):
    model = motion() if case == "rank_one" else dense(4, 2)
    model.V[-1, 0] += 0.2
    model = model.cast(dtype)
    _, obs = simulate(model, 5, 1, 173)
    obs = obs.astype(dtype)
    oracle = reference(model, obs)
    filt = Filter(model, method)
    tol = 60 * np.finfo(dtype).eps
    for z, (x, p, s) in zip(obs, oracle):
        filt.predict()
        assert filt.value.dtype == dtype
        r, cov = filt.update(z)
        assert all(v.dtype == dtype for v in (r, cov, filt.value, filt.x))
        cov = cov.astype(float)
        if method in FACTORED:
            cov = cov @ cov.T
        for a, b in ((filt.x, x), (filt.covariance(), p), (cov, s)):
            np.testing.assert_allclose(a, double(b), atol=tol, rtol=tol)


def test_one_gain_for_many_trajectories():
    model = satellite(0.01)
    _, z = simulate(model, 10, 5, 56)
    for method in METHODS:
        one, batch = Filter(model, method), Filter(model, method, 5)
        for k, obs in enumerate(z):
            one.predict()
            batch.predict()
            if k != 4:
                one.update(obs[:, :1])
                batch.update(obs)
            np.testing.assert_allclose(one.x, batch.x[:, :1], atol=1e-10)
            np.testing.assert_array_equal(one.value, batch.value)
