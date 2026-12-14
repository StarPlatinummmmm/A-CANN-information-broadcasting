"""Tests for the paired learning protocol, independent of large checkpoints."""

import json

import numpy as np
import pytest

from trajectories import trajectory
from verify import ROOT, read_run, verify_metrics


def test_reference():
    verify_metrics()


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_trajectory(seed):
    from scipy.spatial import cKDTree

    tr = trajectory(seed)
    for name, width in [
        ("position", 2),
        ("velocity", 2),
        ("heading", 1),
        ("angular_velocity", 1),
    ]:
        data = tr[name]
        assert data.shape == ((400000, width) if width == 2 else (400000,))
        assert np.isfinite(data).all()
    locations = np.vstack([tr["initial_position"], tr["position"]])
    np.testing.assert_allclose(tr["velocity"], np.diff(locations, axis=0), atol=1e-14)
    np.testing.assert_allclose(
        tr["angular_velocity"][1:], np.diff(np.unwrap(tr["heading"])), atol=1e-12
    )
    pos = np.load(ROOT / "data/test_grid.npz")["position"].astype("f4")
    assert np.unique(pos, axis=0).shape == (2601, 2)
    visited = cKDTree(locations).query(pos)[0] <= 0.015
    assert 0 < visited.sum() < len(pos)


def test_block_matches_sequential_updates():
    import jax.numpy as jnp

    from neural_navigation.learning import delta_block, delta_step

    rng = np.random.default_rng(19)
    w, x, y = [
        jnp.asarray(rng.normal(size=shape), dtype=jnp.float32)
        for shape in [(4, 7), (11, 7), (11, 4)]
    ]
    reference = w
    for feature, target in zip(x, y):
        reference = delta_step(reference, feature, target, 0.54, 0.016, 1.0e-8)
    np.testing.assert_allclose(
        delta_block(w, x, y, 0.54, 0.016, 1.0e-8), reference, atol=1.0e-6
    )


def test_feature_mass():
    import jax.numpy as jnp

    from neural_navigation.learning import joint_feature

    x = jnp.asarray([[1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 3.0, 1.0]])
    f = joint_feature(x, 2, 2, 8.0)
    np.testing.assert_allclose(f.reshape(2, 4).sum(1), [0.5, 0.5], atol=1e-6)


def test_short_run_cannot_stand_in_for_full(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({"smoke": True}))
    (tmp_path / "complete.json").write_text(json.dumps({"passed": True}))
    with pytest.raises(ValueError):
        read_run(tmp_path, 42, 1, 400000, False)


def test_trajectory_codec(tmp_path):
    from unittest.mock import patch

    import trajectories
    from trajectories import interpolate, pack

    # Include rounding differences in every time series, including the endpoint.
    path = interpolate(np.array([[0.3, 0.4], [0.33, 0.41], [0.32, 0.45], [0.30, 0.50]]))
    for key, values in path.items():
        if key != "initial_position":
            values[-1] = np.nextafter(values[-1], np.inf)
    source = tmp_path / "dense.npz"
    np.savez(source, **path)
    pack(source, tmp_path / "trajectory_seed42.npz")
    with patch.object(trajectories, "DATA", tmp_path):
        decoded = trajectory(42)
    for key, values in path.items():
        np.testing.assert_array_equal(decoded[key], values)


def test_control_schedule_and_rates():
    from protocols import protocol, ANNEAL, SCHEDULES, ABLATIONS, ON_RATE, OFF_RATE

    assert protocol("main", 0).coefficient == OFF_RATE
    assert protocol("main", 1).coefficient == ON_RATE
    for name in (*SCHEDULES, *ABLATIONS):
        spec = protocol(name)
        assert spec.coefficient == ON_RATE
        assert spec.duration == (4000000 if name in SCHEDULES else 400000)
    spec = protocol("annealed")
    assert [t for t, _ in ANNEAL] == [0, 600000, 1000000, 1400000, 1800000]
    for (t, _), (next_t, value) in zip(ANNEAL, ANNEAL[1:]):
        assert spec.theta_at(t) == spec.theta_at(next_t - 1)
        assert spec.theta_at(next_t) == value
    assert spec.theta_at(3999999) == 0.2
    assert [protocol(n).theta_at(0) for n in ABLATIONS[2:]] == [0, 0.25, 0.5, 0.75, 1]


def test_circuit_controls():
    from neural_navigation.production import circuit_config

    full = circuit_config("full")
    same = circuit_config("same-scale")
    zero = circuit_config("no-recurrence")
    assert same.mec_spacings == [full.mec_spacings[2]] * 5
    assert same.mec_angles == full.mec_angles
    assert (
        same.hpc_projection_strength_modules
        == [full.hpc_projection_strength_modules[2]] * 5
    )
    assert zero.hpc_recurrent_strength_modules == [0.0] * 5
    assert zero.mec_spacings == full.mec_spacings
    assert same.hpc_recurrent_strength_modules == full.hpc_recurrent_strength_modules


def test_long_path_generator_reproduces_packaged_prefix():
    from trajectories import exploration_knots

    with np.load(ROOT / "data/trajectory_seed42.npz") as data:
        np.testing.assert_allclose(
            exploration_knots(42, 20000), data["knots"][:2001], atol=1e-12
        )


def test_learning_curve_rejects_missing_pair():
    from verify import check_curves

    with pytest.raises(ValueError):
        check_curves([])


def test_learning_curve_rejects_changed_endpoint():
    import csv
    from verify import check_curves

    with (ROOT / "validation/learning.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    check_curves(rows, check_endpoints=True)
    rows[-1]["unvisited"] = "0"
    with pytest.raises(AssertionError):
        check_curves(rows, check_endpoints=True)
