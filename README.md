# Theta sweeps accelerate cognitive map learning by broadcasting information to unvisited regions

[![bioRxiv 2026](https://img.shields.io/badge/bioRxiv-2026-334155)](https://doi.org/10.64898/2026.09.26.754738)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-008177)](LICENSE)
[![BrainPy](https://img.shields.io/badge/BrainPy-2.8%2B-1466a0)](https://pypi.org/project/brainpy/)

**Tianhao Chu<sup>1,†</sup>, Jinfan He<sup>1,†</sup>, Zilong Ji<sup>2</sup>, Fang Fang<sup>1</sup> and Si Wu<sup>1,∗</sup>**

<sup>1</sup> Peking University<br>
<sup>2</sup> University College London<br>
<sup>†</sup> Tianhao Chu and Jinfan He contributed equally and share first authorship.<br>
<sup>∗</sup> Correspondence to [Si Wu](mailto:siwu@pku.edu.cn)

![Learning across a bend with theta off and on. Five grid modules trace alternating sweeps over the prediction error maps.](examples/broadcast.gif)

*The opening frame shows the 5 s endpoint at β = 16. Playback then follows the same trajectory in both conditions. With theta on, five grid modules sweep to either side of the path. Lighter colors mark lower prediction error. The white contour follows the drop in error over the last 25 ms.*

At 5 s, relative error has fallen by at least 20% over **0.54 m² with theta off** and **1.17 m² with theta on**. This close-up uses a sharper hippocampal readout in both conditions (β = 16). [View the same run at the reference width (β = 8)](examples/broadcast-baseline.gif).

## Overview

Grid modules along the dorsoventral axis of the medial entorhinal cortex represent space at different scales. Across successive theta cycles, their activity sweeps alternately to the left and right, sampling a fan of locations ahead of the animal. Hebbian plasticity associates the corresponding hippocampal place patterns with the current sensory input. This broadcasts observations to nearby locations that the animal has yet to visit.

As the environment becomes familiar, theta annealing progressively shortens the sweeps. Early broad generalization gives way to local refinement of the cognitive map. The independent [BrainPy and BrainState implementation](neural_navigation/) connects the head-direction, grid and place circuits to an online sensory readout. Across three paired trajectories, the [400 s runs](examples/learning.pdf) show a [21.1% reduction in mean prediction error at unvisited locations](validation/README.md) with theta on. At visited locations, mean error rose from 0.211 to 0.244.

## Quick start

Use Python 3.11 in a fresh environment. The paired short runs and reference plots run on a CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python reproduce.py check
python reproduce.py validate
python reproduce.py reference
```

On first use, `validate` runs the paired 500-step learning test and the 1.2 s decoding experiment. All inputs are included. For full training, see the [GPU setup and run options](REPRODUCIBILITY.md).

### Recreate the opening movie

The movie follows seed 42 for 5 s. Every 5 ms the model predicts sensory activity at 2,500 stationary locations in a 2.5 × 2.5 m window. The curves below the maps show the mean relative error in that window. The same β sets the sharpness of the hippocampal features during learning and evaluation. The circuit and five MEC trajectories stay fixed when β changes.

Use a GPU for the stationary queries. Rendering requires Matplotlib 3.10 or later and FFmpeg with H.264 support on the system path or via `imageio-ffmpeg`.

```bash
python movie_data.py runs/closeup --beta 16
python movie.py runs/closeup --out outputs/closeup
```

Use `--beta 8` with a separate output directory for the reference width. The 400 s experiments below use β = 8.

## Experiments

| Command | Experiment and output |
|---|---|
| `python reproduce.py sweeps` | Decode five grid and place modules and render [Figure 2](examples/figure2.pdf). |
| `python reproduce.py smoke` | Train both conditions for 500 steps on seed 42 and evaluate eight positions. |
| `python reproduce.py train` | Train both conditions for 400 s each on seeds 42, 43 and 44. Evaluate all 2,601 positions. |
| `python reproduce.py figures` | Verify all six runs and write [learning curves](examples/learning.pdf) and [per-seed measurements](validation/learning.csv) to `outputs/`. |
| `python reproduce.py ablation` | Compare five equal grid scales, removal of CA3 recurrence and five fixed theta strengths over 400 s. Output is `outputs/ablation-seed42.pdf`. |
| `python reproduce.py anneal` | Compare zero, full and decreasing theta modulation on a continuous 4,000 s trajectory. Output is `outputs/anneal-seed42.pdf`. |
| `python reproduce.py reference` | Rebuild [Figure 3](examples/figure3-reference.pdf), [Figure 4](examples/figure4-reference.pdf) and [Figure 5](examples/figure5-reference.pdf) from the included measurements. |
| `python reproduce.py check` | Test trajectory reconstruction, input integrity, feature normalisation and learning updates. |
| `python reproduce.py validate` | Verify archived statistics, paired prediction errors and decoded displacements. |

See the [reproduction guide](REPRODUCIBILITY.md), [parameters](PARAMETERS.md), [figure guide](COVERAGE.md) and [numerical checks](validation/README.md).

## Citation

```bibtex
@article{chu2026theta,
  title = {Theta sweeps accelerate cognitive map learning by broadcasting information to unvisited regions},
  author = {Chu, Tianhao and He, Jinfan and Ji, Zilong and Fang, Fang and Wu, Si},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.09.26.754738},
  url = {https://doi.org/10.64898/2026.09.26.754738}
}
```

## License

The reproduction code is available under the [MIT License](LICENSE).

## Related A-CANN repositories

- [Lévy flights in attractor networks](https://github.com/StarPlatinummmmm/A-CANN-levy-flights) · NeurIPS 2021
- [Forward and reverse theta sequences](https://github.com/StarPlatinummmmm/A-CANN-place-cell-theta-sweeps) · eLife 2024
- [Alternating theta sweeps](https://github.com/StarPlatinummmmm/A-CANN-alternating-theta-sweeps) · Current Biology 2025
- [Hippocampal replay](https://github.com/StarPlatinummmmm/A-CANN-hippocampal-replay) · Nature Communications 2026
