# Figure guide

| Scientific question | Source | Reproduction |
|---|---|---|
| How far do the neural representations move? | [Paired circuit](traces.py) | [Fig. 2](examples/figure2.pdf) reports RMS offsets from the animal by module and the time series for module 5. |
| Where does learning improve? | [Training](run.py), [stationary queries](query_dynamics.py) | Train six networks and plot three regional curves. [Reference Fig. 3](examples/figure3-reference.pdf) shows paired endpoints, distance bins, sensory similarity and baseline errors. VH denotes Vector-HaSH with or without sweeps. ALP denotes ALPaCA. |
| What changes with scale and recurrence? | [Coverage](reference/coverage_curves.csv) and [ablation table](reference/final_metrics.csv) | [Reference Fig. 4](examples/figure4-reference.pdf) shows the seed 42 coverage trajectory, ten-seed circuit controls and three-seed fixed-modulation results. |
| How does annealing affect longer learning? | [Per-seed endpoints](reference/selected_seed_endpoints.csv) | [Reference Fig. 5](examples/figure5-reference.pdf) compares three schedules at 4,000 s for ten trajectories. |

The standalone trainer covers the two main 400 s conditions. The 4,000 s schedules, circuit ablations and competing models use their archived measurements here.

## Data provenance

[The circuit settings](circuit.json), [three paired trajectories and query grid](data/) define the simulation inputs. [The reference measurements](reference/) include per-seed endpoints, aggregate errors, paired comparisons and [coverage through time](reference/coverage_curves.csv). The [input manifest](inputs.json) lists SHA-256 checksums for the distributed files.
