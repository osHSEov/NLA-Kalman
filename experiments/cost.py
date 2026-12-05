"""One fresh worker per configuration; time, RSS, and traced allocations separately."""

import json
import os
import platform
import resource
import subprocess
import sys
import time
import tracemalloc

import numpy as np
from common import OUT, save
from threadpoolctl import threadpool_info, threadpool_limits

from nla_kalman.filters import METHODS, Filter
from nla_kalman.models import dense


def worker(n, m, dtype, method):
    model = dense(n, m).cast(dtype)
    obs = np.random.default_rng(98).normal(size=(30, m, 1)).astype(dtype)

    def advance(filt, observations):
        for z in observations:
            filt.predict()
            filt.update(z)

    def rss():
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return raw if sys.platform == "darwin" else raw * 1024

    with threadpool_limits(limits=1):
        filt = Filter(model, method)
        prior_rss = rss()
        advance(filt, obs[:5])
        samples = []
        for _ in range(5):
            filt = Filter(model, method)
            start = time.perf_counter_ns()
            advance(filt, obs)
            samples.append((time.perf_counter_ns() - start) / len(obs) / 1e3)
        peak_rss = rss()
        retained = filt.x.nbytes + filt.value.nbytes
        filt = Filter(model, method)
        tracemalloc.start()
        advance(filt, obs)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return dict(
        n=n,
        m=m,
        dtype=dtype,
        method=method,
        us_step=np.median(samples),
        min_us=min(samples),
        max_us=max(samples),
        state_bytes=retained,
        peak_process_bytes=peak_rss,
        rss_growth_bytes=peak_rss - prior_rss,
        traced_peak_bytes=peak,
        **{f"rep_{i + 1}_us": v for i, v in enumerate(samples)},
    )


def run():
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    rows = []
    for n in (4, 16, 32, 64, 128):
        for m in sorted({2, n // 2}):
            for dtype in ("float32", "float64"):
                for method in (*METHODS, "Joseph-LU"):
                    out = subprocess.check_output(
                        [sys.executable, __file__, str(n), str(m), dtype, method],
                        env=env,
                        text=True,
                    )
                    rows.append(json.loads(out))
        print(f"timing complete n={n}", flush=True)
    save("cost", rows)
    with threadpool_limits(limits=1):
        libraries = threadpool_info()
    import scipy

    metadata = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "machine": platform.machine(),
        "python": sys.version,
        "numpy": np.__version__,
        "blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
        "scipy": scipy.__version__,
        "libraries": libraries,
        "worker_thread_env": {
            k: env[k]
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }
    if sys.platform == "darwin":
        metadata["chip"] = (
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
            or "unavailable"
        )
    (OUT / "environment.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(worker(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])))
    else:
        run()
