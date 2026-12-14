"""Main learning task: native neural band -> DC/MEC/HPC -> online LEC readout."""

from pathlib import Path
import argparse, json, os, time, hashlib

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
from trajectories import exploration
from protocols import protocol, ABLATIONS, SCHEDULES, STOPS
import brainpy.math as bm
import brainstate
import jax
import jax.numpy as jnp
from scipy.spatial import cKDTree
from neural_navigation import build_model
from neural_navigation.learning import joint_feature, delta_block
from query_dynamics import ThetaZeroDynamics

ROOT = Path(__file__).resolve().parent
C = 0.015803739428520203
EPS = 1e-8


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def state(model):
    return {
        k: np.asarray(v).copy()
        for k, v in model.vars(method="relative").unique().items()
    }


def code(raw):
    return joint_feature(raw, 5, 80, 8.0)


def offset(m):
    return np.deg2rad(0.5) * jnp.sin(
        jnp.pi * jnp.remainder(m.theta_step_count[0], 200) / 100
    )


def warmup(m, tr):
    def body(_):
        m.update(
            velocity=bm.zeros(2, dtype=bm.float32),
            angular_velocity=0.0,
            loc=bm.asarray(tr["position"][0], dtype=bm.float32),
            head_direction=float(tr["heading"][0]) + offset(m),
        )

    bm.for_loop(body, bm.arange(2000), progress_bar=False)

    initial = (
        bm.asarray(tr["position"][0], dtype=bm.float32)
        - bm.asarray(tr["velocity"][0], dtype=bm.float32) * bm.dt
    )
    m.initialize_path(bm.asarray(initial, dtype=bm.float64))


def make_scan(m):
    @brainstate.transform.jit
    def scan(*xs):
        def body(carry, row):
            p, h, v, a = row
            m.update(
                velocity=v, angular_velocity=a, loc=p, head_direction=h + offset(m)
            )
            return carry, (
                jnp.concatenate([h.r.value for h in m.HPC_model_list]),
                m.I_lvc.value,
                jnp.stack([x.phase_band.value for x in m.MEC_model_list]),
            )

        return brainstate.transform.scan(body, 0, xs)[1]

    return scan


def stationary(positions, seed=42, steps=2800, *, circuit="full"):
    m = build_model(0, seed, circuit=circuit)
    dyn = ThetaZeroDynamics(m)
    positions = jnp.asarray(positions, dtype=jnp.float32)
    n = len(positions)
    s = (
        tuple(jnp.zeros((n, 5, 400), dtype=jnp.float32) for _ in range(3)),
        tuple(jnp.zeros((n, 5, 6400), dtype=jnp.float32) for _ in range(3)),
        dyn.initial_bands(positions),
    )

    @jax.jit
    def advance(s):
        def body(_, s):
            mec, hpc, band = s
            anchor, band = dyn.stationary_band_step(band)
            mec = dyn.mec_step(mec, anchor)
            hpc = dyn.hpc_step(hpc, dyn.project(mec[2]))
            return mec, hpc, band

        return jax.lax.fori_loop(0, steps, body, s)

    result = advance(s)
    return np.asarray(result[1][2]).reshape(n, 32000), np.asarray(
        dyn.teacher(positions)
    )


def query_cache(folder, positions, *, circuit="full"):
    """Cache key includes all model sources, settings, positions and query duration."""

    sources = [
        ROOT / "circuit.json",
        ROOT / "query_dynamics.py",
        *sorted((ROOT / "neural_navigation").glob("*.py")),
    ]
    h = hashlib.sha256(positions.tobytes() + b"2800_native_neural_band")
    h.update(circuit.encode())
    for p in sources:
        h.update(p.read_bytes())
    folder = Path(folder) / h.hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    for lo in range(0, len(positions), 64):
        dest = folder / f"{lo:04d}.npz"
        if dest.exists():
            continue
        raw, target = stationary(positions[lo : lo + 64], circuit=circuit)
        assert np.isfinite(raw).all()
        temporary = dest.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(temporary, feature=np.asarray(code(jnp.asarray(raw))), target=target)
        temporary.replace(dest)
    parts = [np.load(folder / f"{lo:04d}.npz") for lo in range(0, len(positions), 64)]
    features = np.concatenate([x["feature"] for x in parts])
    target = np.concatenate([x["target"] for x in parts])
    return jnp.asarray(features), target, positions


def main(args):
    spec = protocol(args.condition, args.theta)
    n = args.steps if args.steps is not None else spec.duration
    if not 1 <= n <= spec.duration or (not args.smoke and n != spec.duration):
        raise ValueError("Partial training requires --smoke")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    coeff = spec.coefficient
    save(out / "settings.json", spec.settings(args.seed, n, args.smoke))
    save(out / "status.json", dict(stage="trajectory", pid=os.getpid(), step=0))
    tr = exploration(args.seed, spec.duration)
    save(out / "status.json", dict(stage="queries", pid=os.getpid(), step=0))
    pos = np.load(ROOT / "data/test_grid.npz")["position"].astype("f4")
    distance = cKDTree(np.vstack([tr["initial_position"], tr["position"]])).query(pos)[
        0
    ]
    if args.smoke:
        # Small paired diagnostic. Use the same query dynamics and region definition.
        index = np.concatenate(
            [np.flatnonzero(mask)[:4] for mask in (distance <= 0.015, distance > 0.015)]
        )
        pos, distance = pos[index], distance[index]
    query, target, pos = query_cache(ROOT / "cache/queries", pos, circuit=spec.circuit)
    masks = {
        "all": np.ones(len(pos), bool),
        "visited": distance <= 0.015,
        "unvisited": distance > 0.015,
    }
    strength = spec.theta_at(0)
    m = build_model(strength, args.seed, circuit=spec.circuit)
    warmup(m, tr)
    scan = make_scan(m)
    xs = tuple(
        jnp.asarray(tr[k][:n], dtype=jnp.float32)
        for k in ["position", "heading", "velocity", "angular_velocity"]
    )
    w = jnp.zeros((2304, 32000), dtype=jnp.float32)
    learn = jax.jit(delta_block)
    feature = jax.jit(code)
    records = []
    norm = np.maximum(np.linalg.norm(target, axis=1), 1e-12)
    start = time.time()

    def evaluate(step):
        pred = np.concatenate(
            [np.asarray(query[i : i + 128] @ w.T) for i in range(0, len(pos), 128)]
        )
        err = np.linalg.norm(pred - target, axis=1) / norm
        records.append(
            {
                "step": step,
                "seconds": step * 0.001,
                "metrics": {k: float(err[v].mean()) for k, v in masks.items()},
            }
        )
        save(out / "records.json", records)
        np.savez_compressed(
            out / f"errors_{step:07d}.npz",
            relative_l2=err,
            position=pos,
            distance=distance,
        )

    evaluate(0)
    stops = set(STOPS)
    if spec.duration > 400000:
        stops.update(range(600000, spec.duration + 1, 200000))
    for lo in range(0, n, 500):
        new_strength = spec.theta_at(lo)
        if new_strength != strength:
            # Gate strength is static inside each compiled scan. Retrace on the
            # existing network so neural state, theta phase and weights persist.
            strength = new_strength
            m.theta_strength_hd = m.theta_strength_gc = strength
            scan = make_scan(m)
        hi = min(lo + 500, n)
        raw, y, _ = scan(*(x[lo:hi] for x in xs))
        w = learn(w, feature(raw), y, coeff, C, EPS)
        jax.block_until_ready(w)
        if hi in stops or hi == n:
            evaluate(hi)
        save(
            out / "status.json",
            dict(
                stage="training",
                theta=strength,
                step=hi,
                pid=os.getpid(),
                elapsed=time.time() - start,
            ),
        )
        if not args.smoke and (hi % 100000 == 0 or hi == n):
            np.savez_compressed(
                out / "checkpoint.npz",
                weight=np.asarray(w),
                step=hi,
                **{"state::" + k: v for k, v in state(m).items()},
            )
    save(
        out / "complete.json",
        dict(
            passed=True,
            steps=n,
            records=records,
            elapsed=time.time() - start,
            backend="neural_dynamics",
        ),
    )
    save(out / "status.json", dict(stage="complete", step=n))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--theta", type=int, choices=[0, 1])
    p.add_argument(
        "--condition", default="main", choices=("main", *ABLATIONS, *SCHEDULES)
    )
    p.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    p.add_argument("--steps", type=int)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Train with eight evaluation locations and omit the weight checkpoint.",
    )
    main(p.parse_args())
