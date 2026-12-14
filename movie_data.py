"""Five seconds of learning, evaluated after every five 1 ms updates."""

import argparse
from pathlib import Path

import numpy as np

from neural_navigation.learning import delta_block_with_error, joint_feature
from run import (
    EPS,
    C,
    brainstate,
    build_model,
    jax,
    jnp,
    offset,
    query_cache,
    warmup,
)

from trajectories import trajectory

STEP, STOP = 5, 5000
# Query the first bend at 5 cm spacing, in fractions of the 10 m arena.
GRID = np.mgrid[36:61:0.5, 44:69:0.5][::-1].reshape(2, -1).T.astype("f4") / 100


def recording_scan(model):
    """Use the training updates in run.make_scan, retaining each MEC module's position."""

    @brainstate.transform.jit
    def scan(*xs):
        def step(carry, row):
            p, h, v, a = row
            model.update(velocity=v, angular_velocity=a, loc=p, head_direction=h + offset(model))
            return carry, (
                jnp.concatenate([h.r.value for h in model.HPC_model_list]),
                model.I_lvc.value,
                model.decoded_loc_grid_modules.value,
            )

        return brainstate.transform.scan(step, 0, xs)[1]

    return scan


def query_features(query, beta):
    """Reweight cached beta-8 stationary features, preserving each module's mass."""
    if beta == 8:
        return query
    # Squaring a softmax and normalizing again doubles its inverse temperature.
    x = np.asarray(query, dtype=np.float64).reshape(-1, 5, 6400)
    sharp = x**2
    sharp *= x.sum(-1, keepdims=True) / np.maximum(sharp.sum(-1, keepdims=True), 1e-40)
    return jnp.asarray(sharp.reshape(query.shape), dtype=jnp.float32)


def record(theta, dest, query, target, beta):
    tr = trajectory(42)
    inputs = tuple(
        jnp.asarray(tr[k][:STOP], dtype=jnp.float32)
        for k in ("position", "heading", "velocity", "angular_velocity")
    )
    model = build_model(theta, 42)
    warmup(model, tr)
    scan = recording_scan(model)
    coeff = 0.53836008 if theta else 0.14859943

    @jax.jit
    def learn(w, raw, y, q, truth):
        x = joint_feature(raw, 5, 80, beta)
        updated, residuals = delta_block_with_error(w, x, y, coeff, C, EPS)
        eta = coeff * C / (EPS + jnp.sum(x * x, axis=1))
        # For each query, the exact contribution of a rank-one update is
        # (q @ x) * eta * residual. Decoded positions never enter the error map.
        overlaps = (x @ q.T).reshape(-1, STEP, len(q))
        changes = (eta[:, None] * residuals).reshape(-1, STEP, y.shape[1])
        norm = jnp.linalg.norm(truth, axis=1)

        def frame(pred, data):
            dots, delta = data
            pred = pred + dots.T @ delta
            return pred, jnp.linalg.norm(pred - truth, axis=1) / norm

        pred, errors = jax.lax.scan(frame, q @ w.T, (overlaps, changes))
        check = jnp.max(jnp.linalg.norm(pred - q @ updated.T, axis=1) / norm)
        return updated, errors, check

    w = jnp.zeros((2304, 32000), dtype=jnp.float32)
    errors = [np.ones((1, len(query)), dtype="f4")]
    mec = []
    for lo in range(0, STOP, 500):
        raw, y, g = scan(*(a[lo : lo + 500] for a in inputs))
        w, frames, check = learn(w, raw, y, query, target)
        assert float(check) < 1e-4, check
        errors.append(np.asarray(frames))
        mec.append(np.asarray(g))
        print(theta, lo + 500, "max relative prediction discrepancy", float(check), flush=True)
    error = np.vstack(errors)
    assert np.isfinite(error).all()
    np.savez_compressed(
        dest / f"detail{theta}.npz",
        error=error.reshape(-1, 50, 50),
        mec=np.vstack(mec),
        time_ms=np.arange(0, STOP + 1, STEP),
        xy=GRID,
        beta=beta,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--beta",
        type=int,
        choices=[8, 16],
        default=16,
        help="Hippocampal readout sharpness for both conditions",
    )
    args = parser.parse_args()
    q, y, _ = query_cache(args.folder / "cache", GRID)
    q = query_features(q, args.beta)
    for theta in (0, 1):
        record(theta, args.folder, q, jnp.asarray(y), args.beta)
