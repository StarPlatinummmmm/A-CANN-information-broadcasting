"""Verify reference files, endpoint aggregates, and each paired-test family."""

import hashlib
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parent


def verify_metrics():
    for name, expected in json.loads((ROOT / "inputs.json").read_text()).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch in {name}")
    with (ROOT / "reference/selected_seed_endpoints.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    keys = [(r["group"], int(r["seed"])) for r in rows]
    assert len(keys) == len(set(keys)), "Duplicate group/seed endpoint"

    def values(group, region, seeds):
        lookup = {
            int(r["seed"]): float(r[region])
            for r in rows
            if r["group"] == group and r[region] != ""
        }
        return np.array([lookup[seed] for seed in seeds])

    metrics = json.loads((ROOT / "reference/final_metrics.json").read_text())
    with (ROOT / "reference/final_metrics.csv").open() as handle:
        csv_metrics = list(csv.DictReader(handle))
    assert len(metrics) == len(csv_metrics)
    aggregate_checks = 0
    for result, csv_result in zip(metrics, csv_metrics):
        for key in ["experiment", "condition", "region", "endpoint_group"]:
            assert result[key] == csv_result[key]
        for key in ["duration_s", "n", "mean", "sample_sd"]:
            assert float(result[key]) == float(csv_result[key])
        assert result["seeds"] == [int(x) for x in csv_result["seeds"].split(";") if x]
        if result["endpoint_group"]:
            seeds = result["seeds"]
            assert result["n"] == len(seeds) == len(set(seeds))
            v = values(result["endpoint_group"], result["region"], seeds)
            np.testing.assert_allclose(v.mean(), result["mean"], rtol=1e-12)
            np.testing.assert_allclose(v.std(ddof=1), result["sample_sd"], rtol=1e-12)
            aggregate_checks += 1
    stats = json.loads((ROOT / "reference/paired_tests.json").read_text())
    for result in stats:
        region, seeds = result["region"], result["seeds"]
        assert result["n"] == len(seeds) == len(set(seeds))
        a = values(result["a"], region, seeds)
        b = values(result["b"], region, seeds)
        for actual, name in [
            (a.mean(), "a_mean"),
            (a.std(ddof=1), "a_sd"),
            (b.mean(), "b_mean"),
            (b.std(ddof=1), "b_sd"),
            ((a - b).mean(), "mean_difference"),
        ]:
            np.testing.assert_allclose(actual, result[name], rtol=1e-12)
        test = ttest_rel(a, b)
        np.testing.assert_allclose(test.pvalue, result["p_t"], rtol=1e-10)
        np.testing.assert_allclose(test.statistic, result["t"], rtol=1e-10)
        assert result["df"] == len(seeds) - 1
    families = sorted({r["family"] for r in stats})
    for family in families:
        members = [r for r in stats if r["family"] == family]
        last = 0.0
        for rank, index in enumerate(np.argsort([r["p_t"] for r in members])):
            last = max(last, min(1.0, (len(members) - rank) * members[index]["p_t"]))
            np.testing.assert_allclose(last, members[index]["p_holm"], rtol=1e-10)
    sovc = json.loads((ROOT / "reference/shared_ovc_final.json").read_text())
    for regions in sovc["endpoints"].values():
        for result in regions.values():
            v = np.array(result["per_seed"])
            assert len(v) == result["n"] == len(sovc["seeds"])
            np.testing.assert_allclose(v.mean(), result["mean"], rtol=1e-12)
            np.testing.assert_allclose(v.std(ddof=1), result["sample_sd"], rtol=1e-12)
    print(
        f"Verified JSON/CSV equality for {len(metrics)} aggregates, "
        f"{aggregate_checks} endpoint-derived aggregates, and {len(stats)} "
        f"paired t-tests across {len(families)} separate Holm families."
    )


def read_run(path, seed, theta, steps, smoke):
    """Check identity, sample size and metrics against saved per-position arrays."""
    attrs = json.loads((path / "settings.json").read_text())
    run = json.loads((path / "complete.json").read_text())
    expected = dict(
        seed=seed,
        theta=theta,
        smoke=smoke,
        steps=steps,
        query_steps=2800,
        region_horizon=400000,
        backend="neural_dynamics",
        adaptation="retained",
        coefficient=0.53836008 if theta else 0.14859943,
    )
    if attrs != expected or not run["passed"] or run["steps"] != steps:
        raise ValueError(
            f"Unexpected protocol in {path}. Choose a fresh --runs directory."
        )
    records = run["records"]
    times = [r["step"] for r in records]
    if sorted(set(times)) != times or times[0] != 0 or times[-1] != steps:
        raise ValueError(f"Invalid evaluation schedule in {path}")
    for r in records:
        with np.load(path / f"errors_{r['step']:07d}.npz") as d:
            errors = d["relative_l2"]
            if (
                errors.shape != ((8 if smoke else 2601),)
                or not np.isfinite(errors).all()
            ):
                raise ValueError(f"Invalid error array in {path}")
            mask = d["distance"] <= 0.015
            for group, items in [
                ("all", errors),
                ("visited", errors[mask]),
                ("unvisited", errors[~mask]),
            ]:
                np.testing.assert_allclose(
                    items.mean(), r["metrics"][group], rtol=1.0e-6
                )
    if not smoke:
        with np.load(path / "checkpoint.npz") as checkpoint:
            if int(checkpoint["step"]) != steps:
                raise ValueError("Checkpoint step mismatch")
    return records


def validate():
    verify_metrics()
    for theta in (0, 1):
        path = Path("runs/smoke") / f"theta{theta}_seed42"
        print(path, read_run(path, 42, theta, 500, True)[-1])
    with np.load("outputs/traces.npz") as data:
        for area in ("mec", "hpc"):
            rms = []
            for theta in (0, 1):
                diff = data[f"{area}{theta}"] - data["animal"][:, None]
                rms.append(float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))) * 10))
            print(area, "RMS displacement (m), off / on", rms)
            if not 0 <= rms[0] < rms[1] < 1:
                raise ValueError(area)
