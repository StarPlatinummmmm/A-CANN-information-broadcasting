"""Compact 400 s trajectories with 10 ms knots and sparse float64 residuals."""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

DATA = Path(__file__).resolve().parent / "data"
STRIDE = 10


def interpolate(knots):
    """Recover positions and tangent angles at the 1 ms simulation step."""
    times = np.arange(len(knots)) * STRIDE
    curve = CubicSpline(times, knots)
    samples = np.arange(times[-1] + 1)
    position = curve(samples)
    tangent = curve(samples, 1)
    angle = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    return dict(
        position=position[1:],
        velocity=np.diff(position, axis=0),
        heading=(angle[1:] + np.pi) % (2 * np.pi) - np.pi,
        angular_velocity=np.diff(angle),
        initial_position=knots[0],
    )


def pack(source, target):
    """Encode a dense trajectory, preserving all samples that differ at float64."""
    with np.load(source, allow_pickle=False) as dense:
        full = np.vstack((dense["initial_position"], dense["position"]))
        knots = full[::STRIDE]
        archive = {"knots": knots}
        for key, values in interpolate(knots).items():
            original = dense[key]
            indices = np.flatnonzero(values != original)
            archive[key + "_indices"] = indices.astype(np.int32)
            archive[key + "_values"] = original.flat[indices]
    np.savez_compressed(target, **archive)


def trajectory(seed):
    """Decode the packaged input in memory without a writable data directory."""
    with np.load(DATA / f"trajectory_seed{seed}.npz", allow_pickle=False) as data:
        arrays = interpolate(data["knots"])
        for key, values in arrays.items():
            values.flat[data[key + "_indices"]] = data[key + "_values"]
    return arrays
