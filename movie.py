"""Render the paired five-second movie from movie_data.py output."""

import argparse
import shutil
import subprocess
from pathlib import Path

import contourpy
import matplotlib as mpl
import matplotlib.patheffects as effects
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D
from PIL import Image

from trajectories import trajectory

FPS = 30
DETAIL_STEP, DETAIL_END = 5, 5000
TAIL = 20  # ms of native decode history, independent of frame stride
WIDTH, HEIGHT = 210, 182  # mm
INK, MUTED = "#142a38", "#476070"
OFF, ON = "#5a6e86", "#007d76"
MODULES = ["#ffe8a1", "#ffc24e", "#ff862e", "#fa4951", "#ed2271"]
# A fixed, low-error-light color scale shared by both model conditions.
mpl.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": INK,
    }
)


# Place more lightness contrast near the untrained error of 1. Both
# conditions use the same fixed scale throughout the close-up.
DETAIL_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "local_error",
    [
        (0.0, "#f3fff4"),
        (0.36, "#a8f5d4"),
        (0.63, "#55d4bc"),
        (0.8, "#21a4a5"),
        (0.92, "#216381"),
        (0.98, "#183452"),
        (1.0, "#0c192b"),
    ],
    N=1024,
)
LOCAL_EXTENT = (0.4375, 0.6875, 0.3575, 0.6075)


def sweep_contrast(tr, xy, error, mec):
    """Compare mirrored patches at the M5 peak of each consecutive theta cycle."""
    changes = []
    for start in range(0, DETAIL_END, 100):
        cycle = slice(start, start + 100)
        offsets = mec[cycle, -1] - tr["position"][cycle]
        k = np.linalg.norm(offsets, axis=1).argmax()
        heading = tr["heading"][start + k]
        forward = np.array([np.cos(heading), np.sin(heading)])
        left = np.array([-forward[1], forward[0]])
        relative = 10 * (xy - tr["position"][start + k])
        along = relative @ forward
        across = (relative @ left) * np.sign(offsets[k] @ left)
        patch = (along >= 0) & (along <= 0.55) & (abs(across) > 0.15) & (abs(across) < 0.65)
        drop = (error[start // DETAIL_STEP] - error[(start + 100) // DETAIL_STEP]).ravel()
        changes.append([drop[patch & (across > 0)].mean(), drop[patch & (across < 0)].mean()])
    swept, opposite = np.asarray(changes).T
    print(
        "Mean decrease on swept and opposite sides",
        swept.mean(),
        opposite.mean(),
        "cycles with larger swept-side decrease",
        (swept > opposite).sum(),
        "/",
        len(swept),
    )


def read_detail(folder):
    tr = trajectory(42)
    path = np.vstack((tr["initial_position"], tr["position"][:DETAIL_END]))
    runs = []
    gains = []
    for theta in range(2):
        with np.load(folder / f"detail{theta}.npz") as data:
            np.testing.assert_array_equal(
                data["time_ms"], np.arange(0, DETAIL_END + 1, DETAIL_STEP)
            )
            gains.append(int(data["beta"]))
            xy = data["xy"]
            np.testing.assert_allclose(
                xy, np.mgrid[36:61:0.5, 44:69:0.5][::-1].reshape(2, -1).T / 100
            )
            err, mec = data["error"], data["mec"]
        assert err.shape == (1001, 50, 50) and mec.shape == (DETAIL_END, 5, 2)
        assert np.isfinite(err).all() and np.isfinite(mec).all()
        np.testing.assert_allclose(err[0], 1)
        if theta:
            sweep_contrast(tr, xy, err, mec)
        print(
            theta,
            "local mean error, area at error ≤ 0.8 (m²)",
            err[-1].mean(),
            np.sum(err[-1] <= 0.8) * 0.05**2,
            flush=True,
        )
        runs.append((err, mec))
    if gains[0]!=gains[1] or gains[0] not in (8,16):
        raise ValueError("The two movie conditions need the same readout gain")
    return path, tr["heading"], runs, gains[0]


def timeline():
    # Lead with a labelled endpoint, then play the complete learning sequence.
    yield from [DETAIL_END] * round(0.6 * FPS)
    yield from range(0, DETAIL_END, DETAIL_STEP)
    yield from [DETAIL_END] * round(1.8 * FPS)


def scene(path, heading, runs, beta):
    # Agg truncates fractional pixels. Round up subpixel noise before streaming RGBA.
    dpi = 6 * 25.4
    fig = Figure(figsize=np.nextafter(np.array([WIDTH, HEIGHT]) * 6 / dpi, np.inf), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    assert canvas.get_width_height() == (WIDTH * 6, HEIGHT * 6)

    def axes(x, y, w, h):
        return fig.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT])

    def text(x, y, content, **kw):
        return fig.text(x / WIDTH, 1 - y / HEIGHT, content, va="center", **kw)

    def key(x, y, color, title, edge=False):
        line = Line2D(
            [x / WIDTH, (x + 7) / WIDTH],
            [1 - y / HEIGHT] * 2,
            color=color,
            lw=1.7,
            solid_capstyle="round",
            transform=fig.transFigure,
        )
        if edge:
            line.set_path_effects([effects.withStroke(linewidth=2.6, foreground=INK)])
        fig.add_artist(line)
        text(x + 9, y, title, color=INK)

    def letter(x, y, name):
        text(x, y, name, size=10, weight="bold")

    # The same scalar field drives both the map colors and the curve at each sample.
    means = np.stack([err.mean((1, 2)) for err, _ in runs])
    cmap = DETAIL_CMAP
    extent = LOCAL_EXTENT
    grid_x = np.arange(50) * 0.005 + 0.44
    grid_y = np.arange(50) * 0.005 + 0.36
    maps = []
    for i, (name, color, x) in enumerate([("Theta off", OFF, 10), ("Theta on", ON, 111)]):
        letter(x - 7, 5.4, "ab"[i])
        label = "β = 16 (closeup)" if beta == 16 else "β = 8"
        text(x, 5.4, f"{name}  ·  {label}", weight="bold", color=color)
        score = text(x + 89, 5.4, "", ha="right", color=color, weight="bold")
        ax = axes(x, 10, 89, 89)
        ax.set_axis_off()
        ax.add_patch(
            mpl.patches.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#263b4a", zorder=-1)
        )
        heat = ax.imshow(
            runs[i][0][0],
            origin="lower",
            interpolation="bilinear",
            interpolation_stage="data",
            cmap=cmap,
            vmin=0,
            vmax=1,
            extent=extent,
        )
        ring = LineCollection([], colors="#f6ffff", linewidths=0.75, zorder=1.9)
        ax.set(xlim=extent[:2], ylim=extent[2:])
        ring.set_path_effects([effects.withStroke(linewidth=1.35, foreground="#10264077")])
        ax.add_collection(ring)
        ax.plot([0.45, 0.5], [0.371, 0.371], color="white", lw=1.45)
        ax.text(0.475, 0.376, "0.5 m", color="white", ha="center")
        (history,) = ax.plot([], [], color="white", lw=0.68, alpha=0.48)
        (trail,) = ax.plot([], [], color="white", lw=1.03)
        trail.set_path_effects([effects.withStroke(linewidth=1.68, foreground="#0b2637a8")])
        (guide,) = ax.plot([], [], color="white", lw=1.05, ls=(0, (2, 2)), markevery=[-1],
                           ms=6.5, mec=INK, mew=0.6, zorder=3)
        guide.set_path_effects([effects.withStroke(linewidth=1.6, foreground="#102635aa")])
        decodes = []
        for c in MODULES:
            (line,) = ax.plot([], [], color=c, lw=1.7, solid_capstyle="round", zorder=4)
            line.set_path_effects([effects.withStroke(linewidth=2.5, foreground="#152733a0")])
            (point,) = ax.plot([], [], "o", color=c, ms=5.7, mec="#192937", mew=0.65, zorder=5)
            decodes.append((line, point))
        (animal,) = ax.plot([], [], "o", color="white", ms=5.5, mec=INK, mew=0.75, zorder=7)
        maps.append((score, heat, history, trail, guide, decodes, animal, ring))

    key(10, 105, "white", "Animal path", edge=True)
    mode = text(99, 105, "", color=MUTED, ha="right")
    text(111, 105, "Relative error")
    text(142, 105, "0", ha="right")
    bar = axes(144, 103.3, 46, 3.4)
    bar.set_axis_off()
    bar.imshow(np.linspace(0, 1, 256)[None], cmap=cmap, aspect="auto")
    text(192, 105, "≥1")
    text(10, 115, "MEC grid modules", weight="bold")
    text(
        99,
        115,
        "5 ms sampling",
        ha="right",
        color=MUTED,
    )
    for j, color in enumerate(MODULES):
        key(111 + 18.4 * j, 115, color, f"M{j + 1}", edge=True)
    letter(3, 126, "c")
    text(
        10,
        126,
        "Mean local prediction error",
        weight="bold",
    )
    key(111, 126, OFF, "Theta off")
    key(144, 126, ON, "Theta on")
    time_label = text(200, 126, "", weight="bold", ha="right")
    ax = axes(17, 132, 181, 34)
    ax.set_xlabel("Exploration time (s)")
    ax.set(xlim=(0, 5), ylim=(0.775, 1.01), xticks=np.arange(6), yticks=[0.8, 0.85, 0.9, 0.95, 1.0])
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    mode.set_text("White contour · recent error drop")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.grid(color="#dce5e8", lw=0.56)
    marker = ax.axvline(0, color="#768994", lw=0.8, zorder=1.8)
    curves = [
        ax.plot([], [], color=c, lw=1.55, marker="o", markevery=[-1], ms=4, clip_on=False)[0]
        for c in (OFF, ON)
    ]
    seconds = np.arange(0, DETAIL_END + 1, DETAIL_STEP) / 1000
    gap = ax.fill_between(seconds[:1], *means[:, :1], color="#d0efeb", lw=0)

    def frame(end):
        t = end / 1000
        time_label.set_text(f"{t:.3f} s")
        marker.set_xdata([t, t])
        index = end // DETAIL_STEP
        times = seconds[: index + 1]
        values = means[:, : index + 1]
        gap.set_data(times, *values)
        # Apply the identical camera to both maps. The white arrow indicates
        # actual heading, so the two sides of a sweep follow every turn.
        angle = heading[max(0, end - 1)]
        direction = np.array([np.cos(angle), np.sin(angle)])
        position = path[end]
        tip = MarkerStyle("^", transform=Affine2D().rotate(angle - np.pi / 2))
        recent = max(0, end - 6000)
        for i, (score, heat, history, trail, guide, decodes, animal, ring) in enumerate(maps):
            errors, mec = runs[i]
            field = errors[index]
            heat.set_data(field)
            # Contour a measured reduction, never a disk around the MEC marker.
            drop = errors[max(index - 5, 0)] - field
            lines = contourpy.contour_generator(x=grid_x, y=grid_y, z=drop).lines(0.02)
            ring.set_segments(lines)
            area = np.count_nonzero(field <= 0.8) * 0.05**2
            score.set_text(f"Error ≤ 0.8    {area:.2f} m²")
            history.set_data(*path[recent::-50].T)
            trail.set_data(*path[recent : end + 1 : DETAIL_STEP].T)
            animal.set_data(*position[:, None])
            animal.set_marker(tip)
            animal.set_markersize(7)
            # The arena spans 10 m. A 32 cm arrow indicates heading, independent of speed.
            guide.set_data(*np.stack([position, position + 0.032 * direction]).T)
            guide.set_marker(tip)
            # Never draw a line across skipped cycles or across the 100 ms boundary.
            begin = max(0, end - TAIL, ((end - 1) // 100) * 100)
            xy = mec[begin:end]
            for j, (line, point) in enumerate(decodes):
                trace = xy[:, j]
                line.set_data(*trace.T)
                point.set_data(*trace[-1:].T)
            curves[i].set_data(times, values[i])
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())

    return frame


def ffmpeg(*args):
    exe = shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
    return [exe, "-v", "error", "-y", *args]


def render(folder, out):
    frame = scene(*read_detail(folder))
    name = "broadcast"
    cmd = ffmpeg(
        "-f",
        "rawvideo",
        "-s",
        f"{WIDTH * 6}x{HEIGHT * 6}",
        "-pix_fmt",
        "rgba",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(out / f"{name}.mp4"),
    )
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        previous = None
        for end in timeline():
            if end != previous:
                pixels = frame(end)
            previous = end
            pipe.stdin.write(pixels)
            if end == 3240:
                Image.fromarray(pixels[:, :, :3]).save(out / "broadcast.png")
    if pipe.returncode:
        raise subprocess.CalledProcessError(pipe.returncode, cmd)

    filters = (
        "fps=12,scale=525:455:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=80[p];[b][p]paletteuse=dither=none"
    )
    subprocess.run(
        ffmpeg(
            "-i", str(out / "broadcast.mp4"), "-filter_complex", filters, str(out / "broadcast.gif")
        ),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.folder, args.out)
