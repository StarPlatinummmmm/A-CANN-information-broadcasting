# Figure guide

| Command | Recomputed output | Comparison |
|---|---|---|
| `python reproduce.py sweeps` | [Fig. 2](examples/figure2.pdf) shows grid and place offsets and the module 5 time series for seed 42. | [Paired circuit](traces.py) |
| `python reproduce.py train` and `python reproduce.py figures` | [Learning curves](examples/learning.pdf) show 400 s means and sample standard deviations across seeds 42–44. | [Fig. 3](examples/figure3-reference.pdf) includes the archived Vector-HaSH and ALPaCA comparisons. |
| `python reproduce.py ablation` | `outputs/ablation-seed42.pdf` compares equal spacing, removal of CA3 recurrence and five fixed theta strengths. | [Fig. 4](examples/figure4-reference.pdf) combines archived coverage, ten-seed circuit controls and a three-seed theta scan. |
| `python reproduce.py anneal` | `outputs/anneal-seed42.pdf` compares three schedules on the same 4,000 s trajectory. | [Fig. 5](examples/figure5-reference.pdf) shows archived endpoints for ten trajectories. |
| `python reproduce.py reference` | Replot the three reference panels from [archived tables](reference/). | [Numerical checks](validation/README.md) |

In **Fig. 2b**, the firing-rate centroid of a recurrent, adapting place population driven by multiple grid modules remains offset from the animal even with theta off, and the stronger CA3 recurrence in module 5 reduces its RMS offset from 22.09 cm at gain 2 to 5.44 cm at gain 4 ([matched-gain test](validation/README.md#module-5-control)).

The [control settings](PARAMETERS.md#controls) specify the geometry and modulation schedule for new runs. The fixed-strength scan holds the learning coefficient constant, whereas the archived 400 s theta-zero endpoint in [Fig. 4](reference/final_metrics.csv) equals the separately tuned main control.

## Data provenance

[The circuit settings](circuit.json), [three paired trajectories and query grid](data/) define the simulation inputs. [The reference measurements](reference/) include per-seed endpoints, aggregate errors, paired comparisons and [coverage through time](reference/coverage_curves.csv). The [input manifest](inputs.json) lists SHA-256 checksums for the distributed files.
