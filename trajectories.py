"""Compact 400 s trajectories with 10 ms knots and sparse float64 residuals."""

from pathlib import Path

import math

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


def exploration_knots(seed, steps):
    """Generate 10 ms waypoints using coverage-biased goals, soft walls and inertial steering."""
    if steps < 2 * STRIDE or steps % STRIDE:
        raise ValueError("Expected a multiple of 10 ms")
    rng = np.random.default_rng(seed)
    axis = np.linspace(0.08, 0.92, 12)
    gx, gy = np.meshgrid(axis, axis)
    goals = np.c_[gx.ravel(), gy.ravel()]
    visits = np.zeros(len(goals))
    p = rng.uniform(0.3, 0.7, 2)
    heading = rng.uniform(-np.pi, np.pi)
    omega = 0.0
    speed = 2.8e-5
    target = rng.uniform(0.15, 0.85, 2)
    desired_filtered = 0.0
    phases = rng.uniform(0, 2 * np.pi, 4)
    periods = np.array([17000.0, 29000.0, 47000.0, 71000.0])
    positions = [p.copy()]
    last_change = 0.0
    for step in range(int(steps // STRIDE)):
        t = step * STRIDE
        distance = np.linalg.norm(goals - p, axis=1)
        visits += np.exp(-0.5 * (distance / 0.045) ** 2) * STRIDE
        if np.linalg.norm(target - p) < 0.045 or t - last_change > 18000:
            eligible = (distance > 0.13) & (distance < 0.43)
            score = -visits / 1800 + rng.gumbel(size=len(goals)) * 0.38 - distance * 0.5
            score[~eligible] = -np.inf
            target = goals[int(np.argmax(score))].copy()
            last_change = t
        direction = target - p
        direction /= max(np.linalg.norm(direction), 1e-12)
        # Anticipatory wall steering, not reflection or position clipping.
        dl = np.maximum(p - 0.03, 0.005)
        dr = np.maximum(0.97 - p, 0.005)
        wall = 0.30 * ((0.07 / dl) ** 3 - (0.07 / dr) ** 3)
        direction += wall
        desired_heading = math.atan2(direction[1], direction[0])
        error = math.atan2(
            math.sin(desired_heading - heading), math.cos(desired_heading - heading)
        )
        desired_omega = 0.00084 * math.tanh(error / 1.05)
        desired_filtered += (desired_omega - desired_filtered) * STRIDE / 500.0
        omega += (desired_filtered - omega) * STRIDE / 450.0
        modulation = 0.66 + sum(
            a * math.sin(2 * math.pi * t / per + ph)
            for a, per, ph in zip([0.12, 0.08, 0.05, 0.03], periods, phases)
        )
        curvature_slowdown = (1 + (omega / 0.00062) ** 4) ** (-0.25)
        wall_slowdown = min(1.0, max(0.22, float(np.min(np.r_[dl, dr])) / 0.048))
        wanted_speed = 4.8e-5 * modulation * curvature_slowdown * wall_slowdown
        speed += (wanted_speed - speed) * STRIDE / 600.0
        midpoint_heading = heading + omega * STRIDE * 0.5
        p = p + speed * STRIDE * np.array(
            [math.cos(midpoint_heading), math.sin(midpoint_heading)]
        )
        heading += omega * STRIDE
        positions.append(p.copy())
    return np.asarray(positions)


def exploration(seed, steps):
    """A single continuous exploration, including the late portion of the 4,000 s runs."""
    if steps == 400_000 and seed in (42, 43, 44):
        return trajectory(seed)
    tr = interpolate(exploration_knots(seed, steps))
    if (
        not np.isfinite(tr["position"]).all()
        or tr["position"].min() < 0
        or tr["position"].max() > 1
        or np.linalg.norm(tr["velocity"], axis=1).max() > 5e-5
        or np.abs(tr["angular_velocity"]).max() > 1e-3
    ):
        raise ValueError("Exploration exceeds arena or kinematic bounds")
    return tr
