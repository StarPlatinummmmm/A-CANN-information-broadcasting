"""Decode paired MEC and hippocampal trajectories from the training circuit."""

import argparse
from pathlib import Path

import numpy as np
from trajectories import trajectory

from run import brainstate, build_model, jnp, offset, warmup


def simulate(theta, trajectory, steps=1200, *, match_recurrence=False):
    model = build_model(theta, 42)
    if match_recurrence:
        model.HPC_model_list[4].recurrent_strength = model.HPC_model_list[
            0
        ].recurrent_strength
    warmup(model, trajectory)

    @brainstate.transform.jit
    def scan(xs):
        def step(carry, row):
            p, h, v, a = row
            model.update(
                velocity=v, angular_velocity=a, loc=p, head_direction=h + offset(model)
            )
            return carry, (
                model.decoded_loc_grid_modules.value,
                model.decoded_loc_hpc_modules.value,
            )

        return brainstate.transform.scan(step, 0, xs)[1]

    arrays = tuple(
        jnp.asarray(trajectory[k][:steps], dtype=jnp.float32)
        for k in ("position", "heading", "velocity", "angular_velocity")
    )
    mec, hpc = scan(arrays)
    return np.asarray(mec), np.asarray(hpc)


def main():
    tr = trajectory(42)
    records = {"animal": tr["position"][:1200]}
    for theta in (0, 1):
        for name, points in zip(("mec", "hpc"), simulate(theta, tr)):
            if points.shape != (1200, 5, 2) or not np.isfinite(points).all():
                raise ValueError((name, points.shape))
            print(
                theta,
                name,
                np.std(points - records["animal"][:, None], axis=0),
                flush=True,
            )
            records[f"{name}{theta}"] = points
    Path("outputs").mkdir(exist_ok=True)
    np.savez_compressed("outputs/traces.npz", **records)


def module5_control():
    """Isolate the larger CA3 gain of module 5 in the theta-off response."""
    tr = trajectory(42)
    mec, hpc = simulate(0, tr)
    control_mec, control = simulate(0, tr, match_recurrence=True)
    np.testing.assert_allclose(control_mec, mec, atol=1e-6)
    np.testing.assert_allclose(control[:, :4], hpc[:, :4], atol=1e-6)
    for label, centers in (("Default", hpc), ("Matched recurrence", control)):
        delta = centers - tr["position"][: len(centers), None]
        print(
            label, "RMS offsets (cm)", np.sqrt(np.square(delta).sum(-1).mean(0)) * 1000
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module5-control", action="store_true")
    if parser.parse_args().module5_control:
        module5_control()
    else:
        main()
