"""A4-width plates with a separate band for panel letters."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BLUE, RED, INK, GREEN = "#1466a0", "#ca512c", "#243447", "#008177"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "pdf.fonttype": 42,
        "savefig.bbox": None,
    }
)

OUT = Path("outputs")


def plate(cols=3, rows=1):
    OUT.mkdir(exist_ok=True)
    height = 210 / cols + 14
    fig, axes = plt.subplots(
        rows, cols, figsize=(210 / 25.4, rows * height / 25.4), squeeze=False, dpi=135
    )
    for i, ax in enumerate(axes.flat):
        row, col = divmod(i, cols)
        x = col / cols
        top = 1 - row / rows
        ax.set_position(
            [
                x + 14 / 210,
                top - (height - 13) / (height * rows),
                1 / cols - 19 / 210,
                (height - 30) / (height * rows),
            ]
        )
        fig.text(
            x + 3 / 210,
            top - 3 / (height * rows),
            chr(ord("a") + i),
            weight="bold",
            va="top",
            size=11,
        )
    return fig, axes.ravel()


def finish(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def movie(fig, draw, name):
    frames = []
    for i in range(72):
        draw(i)
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
        frames.append(img.quantize(96, dither=Image.Dither.NONE))
    frames[0].save(
        OUT / f"{name}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )
    plt.close(fig)
