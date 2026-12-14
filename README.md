# Theta sweeps accelerate cognitive map learning by broadcasting information to unvisited regions

[![bioRxiv 2026](https://img.shields.io/badge/bioRxiv-2026-334155)](https://doi.org/10.64898/2026.09.26.754738)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-008177)](LICENSE)
[![BrainPy](https://img.shields.io/badge/BrainPy-2.8%2B-1466a0)](https://pypi.org/project/brainpy/)

**Tianhao Chu<sup>1,†</sup>, Jinfan He<sup>1,†</sup>, Zilong Ji<sup>2</sup>, Fang Fang<sup>1</sup> and Si Wu<sup>1,3,∗</sup>**

<sup>1</sup> Peking University<br>
<sup>2</sup> University College London<br>
<sup>†</sup> Tianhao Chu and Jinfan He contributed equally and share first authorship.<br>
<sup>3,∗</sup> Correspondence to [Si Wu](mailto:siwu@pku.edu.cn)

![Learning across a bend with theta off and on. Five grid modules trace alternating sweeps over the prediction error maps.](examples/broadcast.gif)

*The animal follows the same path in both simulations. With theta on, five grid modules sweep to either side of the path. Lighter colors mark lower prediction error. The white contour follows the drop in error over the last 25 ms.*

At 5 s, relative error has fallen by at least 20% over **0.54 m² with theta off** and **1.17 m² with theta on**. This close-up uses a sharper hippocampal readout in both conditions (β = 16). [View the same run at the reference width (β = 8)](examples/broadcast-baseline.gif).

## Overview

How does an animal learn about places it has yet to visit? In this model, head-direction, grid and place cells generate theta sweeps that move the represented location away from the animal. An online readout associates these hippocampal patterns with sensory activity from the current location. Stationary queries then measure how well the learned map predicts sensory inputs across the arena.

In the [400 s reference experiment](reference/final_metrics.csv), mean relative prediction error at unvisited locations falls from **0.783 without sweeps to 0.618 with sweeps** across three paired trajectories. At visited locations the corresponding errors are 0.211 and 0.244. Both conditions retain adaptation.

![Decoded positions in the medial entorhinal cortex and hippocampus with and without theta sweeps](examples/sweeps.gif)

*The same trajectory drives both conditions. The animation highlights the current 100 ms theta cycle.*

## Quick start

Use Python 3.11–3.13 in a fresh environment. The paired short runs and reference plots run on a CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py validate
python reproduce.py reference
```

On first use, `validate` runs the paired 500-step learning test and the 1.2 s decoding experiment. All inputs are included. Full training uses the same model with longer trajectories and a denser evaluation grid.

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
| `python reproduce.py sweeps` | Decode five grid and place modules and render [Figure 2](examples/figure2.pdf) and the [animation](examples/sweeps.gif). |
| `python reproduce.py smoke` | Train both conditions for 500 steps on seed 42 and evaluate eight positions. |
| `python reproduce.py train` | Train both conditions for 400 s each on seeds 42, 43 and 44. Evaluate all 2,601 positions. |
| `python reproduce.py figures` | Plot the six completed training runs in `outputs/learning.pdf`. |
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
