"""Decode paired MEC and hippocampal trajectories from the training circuit."""

from pathlib import Path

import numpy as np
from trajectories import trajectory

from run import brainstate, build_model, jnp, offset, warmup


def simulate(theta, trajectory, steps=1200):
    model = build_model(theta, 42)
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


if __name__ == "__main__":
    main()
