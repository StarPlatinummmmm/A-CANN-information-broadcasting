# Reproduction guide

Use [the quick start](README.md) for CPU checks. For full training, a CUDA GPU is recommended. The [core version pins](requirements-lock.txt) follow the submission environment on Python 3.11. In a fresh Linux environment with a compatible driver, install the GPU runtime with

```bash
python -m pip install -r requirements-lock.txt 'jax[cuda12]==0.10.2'
python -c 'import jax; print(jax.devices())'
```

## Trajectory inputs

Each [trajectory archive](data/) stores a position every 10 ms. [The loader](trajectories.py) interpolates the path on a 1 ms grid with a cubic spline. Its tangent gives the heading. Consecutive differences give velocity and angular velocity. Sparse entries preserve the original float64 samples wherever interpolation differs. The loader restores all 400,000 samples in memory and leaves the archive unchanged.

A fresh checkout needs only `python reproduce.py check` and `python reproduce.py validate` for the CPU checks. Validation runs missing short experiments automatically and checks existing results in place.

## Paired 400 s experiment

```bash
python reproduce.py train
python reproduce.py figures
```

The driver runs each seed and modulation level in a separate process. To run one combination, use `python reproduce.py train --seed 42 --theta 1`. The default output is `runs/full/theta1_seed42/`. Use the same `--runs` directory for training and plotting. Relative paths are resolved from the repository root.

The protocol builds a shared stationary query cache in `cache/queries/`. Each run records settings, step progress, per-position errors and a final checkpoint. Allow several GB for the cohort and query cache. A second invocation verifies completed jobs and skips them. A partially written job requires a fresh output directory. Checkpoints store the latest state for analysis.

The plotter checks all six completed runs and their saved errors before drawing the mean and sample standard deviation in `outputs/learning.pdf`. The [reference panels](COVERAGE.md) are generated separately. Use `python reproduce.py reference` to recalculate statistics directly from the archived data.

## Short runs and decoding

`python reproduce.py smoke` processes 500 samples with four visited and four unvisited queries. The region definition uses the full 400 s path. To repeat the longer diagnostic, run `python reproduce.py smoke --steps 5000 --runs runs/paired5`. Both use the full feature dimensions and the stationary evaluation circuit.

`python reproduce.py sweeps` simulates the first 1,200 samples of trajectory 42 after warm-up. It stores the native module decoders and animal path in `outputs/traces.npz`, plots offsets and renders a 72-frame GIF. The GIF highlights the current 100 ms cycle. `python reproduce.py validate` checks the default 500-step runs, the decoded displacements and the reference tables.
