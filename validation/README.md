# Reproduction checks

## Paired learning at 400 s

[Learning curves](../examples/learning.pdf) and [all 78 measurements](learning.csv) come from six training runs. Each used 400,000 successive 1 ms samples, β = 8 and 2,601 test locations. Each pair used one trajectory from seeds 42–44. The shaded bands show the sample standard deviation across trajectories.

The table compares the rerun with the three-seed means in [final_metrics.csv](../reference/final_metrics.csv). The last column compares individual trajectories with [their archived endpoints](../reference/selected_seed_endpoints.csv). Differences are in relative L2 error units. The validation command checks the distributed endpoints and means with an absolute tolerance of 0.0001.

| Region | Theta | Rerun mean ± SD | Archived mean | Mean difference | Largest absolute seed difference |
|---|---|---:|---:|---:|---:|
| All | Off | 0.611393 ± 0.013711 | 0.611405 | -1.182e-05 | 1.70005e-05 |
| All | On | 0.506045 ± 0.012213 | 0.506051 | -6.785e-06 | 1.09673e-05 |
| Visited | Off | 0.210575 ± 0.005869 | 0.210579 | -4.18018e-06 | 1.4911e-05 |
| Visited | On | 0.243996 ± 0.004082 | 0.244002 | -5.9257e-06 | 8.52346e-06 |
| Unvisited | Off | 0.783133 ± 0.011028 | 0.783148 | -1.50154e-05 | 1.79422e-05 |
| Unvisited | On | 0.618243 ± 0.012953 | 0.618250 | -7.17243e-06 | 1.43647e-05 |

At unvisited locations, theta sweeps reduced mean prediction error by 21.1%. At visited locations the mean error increased from 0.211 to 0.244.

## Validation environment

The 400 s runs, `python reproduce.py check`, `python reproduce.py validate`, `python reproduce.py sweeps`, `python reproduce.py reference` and pytest use Python 3.11.18 with [33 pinned packages](../requirements-lock.txt) and [15 CUDA 12 packages](../requirements-cuda12-lock.txt). Core versions are BrainPy 2.8.0, BrainState 0.5.2, JAX and jaxlib 0.10.2, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.0, Pillow 13.0.0 and pytest 9.2.0.

- All 13 tests passed. The reference checks cover 115 JSON/CSV aggregates, 74 endpoint-derived aggregates and 10 paired tests in two Holm families.
- The [short-run table](short-runs.csv) covers 500 and 5,000 samples at eight queries. The [control checks](controls-smoke.csv) cover 500 samples for each of the seven ablations and three long-run schedules on CPU. These checks exercise model construction, training and evaluation. The 4,000 s endpoints in [Figure 5](../examples/figure5-reference.pdf) come from the archived trajectories.
- A separate state-continuity check applied all five theta strengths for 100 consecutive steps each. The network retained the same state at each change and its theta clock progressed from 2,000 to 2,500 steps. The corresponding [full schedule](../PARAMETERS.md#controls) is specified in seconds.
- The 5 s movie uses seed 42 and β = 16. At the final sample, relative error was at most 0.8 over 0.5375 m² with theta off and 1.1725 m² with theta on.

## Module 5 control

The paired 1.2 s decoding run yielded RMS offsets of 0.0087 m and 0.2398 m in MEC, and 0.1417 m and 0.2844 m in HPC, with theta off and on respectively. Run `python traces.py --module5-control` to isolate the stronger recurrent gain in the fifth place population. With theta off, changing only this gain from 4 to 2 increased its RMS offset from 5.44 to 22.09 cm. The other four offsets and all grid trajectories were unchanged within numerical precision.
