"""Figures from local model runs and the archived manuscript measurements."""

import csv
import json
from pathlib import Path

import numpy as np

from layout import BLUE, GREEN, INK, OUT, RED, finish, movie, plate
from verify import read_run, check_curves

REF = Path("reference")
REGIONS = ("all", "visited", "unvisited")
LABELS = ("All locations", "Visited", "Unvisited")


def sweep_panels():
    with np.load(OUT / "traces.npz") as f:
        data = {
            k: 1000 * v for k, v in f.items()
        }  # 10 m arena, expressed in centimetres
    x = data["animal"]
    shift = x[0].copy()
    fig, axes = plate(2)
    artists = []
    for theta, ax in enumerate(axes):
        ax.set(
            title=("Theta off", "Theta on")[theta],
            xlabel="x from start (cm)",
            ylabel="y from start (cm)",
            xlim=(-100, 50),
            ylim=(-25, 125),
            aspect="equal",
        )
        ax.plot(*(x - shift).T, "--", color=INK, lw=0.9)
        for name, color, label in [
            ("mec", BLUE, "MEC"),
            ("hpc", RED, "HPC"),
            ("animal", INK, "Animal"),
        ]:
            points = x if name == "animal" else data[name + str(theta)][:, 4]
            (past,) = ax.plot([], [], color=color, lw=0.7, alpha=0.28)
            (line,) = ax.plot([], [], color=color, lw=1.5, label=label)
            (head,) = ax.plot([], [], "o", color=color)
            artists.append((past, line, head, points - shift))
        ax.legend(loc="upper right", handlelength=1.2)

    def update(frame):
        t = round((frame + 1) * len(x) / 72)
        start = (t - 1) // 100 * 100
        for past, line, head, points in artists:
            past.set_data(*points[:t].T)
            line.set_data(*points[start:t].T)
            head.set_data(*points[t - 1 : t].T)

    movie(fig, update, "sweeps")
    fig, axes = plate()
    for ax, area, title in zip(
        axes[:2], ("mec", "hpc"), ("Grid modules", "Place modules")
    ):
        for theta, color in enumerate((INK, BLUE)):
            diff = data[area + str(theta)] - x[:, None]
            ax.plot(
                range(1, 6),
                np.sqrt((diff**2).sum(-1).mean(0)),
                "o-",
                color=color,
                label=("Off", "On")[theta],
            )
        ax.set(
            title=title,
            xlabel="Module",
            ylabel="RMS offset (cm)",
            xticks=range(1, 6),
            ylim=(0, 36),
        )
        ax.legend()
    for area, color in [("mec", BLUE), ("hpc", RED)]:
        diff = data[area + "1"][:, 4] - x
        axes[2].plot(
            np.arange(len(x)) / 1000,
            np.linalg.norm(diff, axis=1),
            color=color,
            label=area.upper(),
        )
    axes[2].set(title="Module 5 with theta", xlabel="Time (s)", ylabel="Offset (cm)")
    axes[2].legend(ncols=2, loc="upper left", bbox_to_anchor=(0, 1), handlelength=1.2)
    axes[2].set_ylim(0, 110)
    finish(fig, "figure2")


def read_csv(name):
    with (REF / name).open() as f:
        return list(csv.DictReader(f))


def reference_panels():
    metrics = read_csv("final_metrics.csv")
    fig, axes = plate(rows=2)
    points = read_csv("selected_seed_endpoints.csv")
    for i, (region, label) in enumerate(zip(REGIONS, LABELS)):
        ax = axes[i]
        pair = np.array(
            [
                [
                    float(
                        next(
                            row[region]
                            for row in points
                            if row["group"] == g and int(row["seed"]) == s
                        )
                    )
                    for s in (42, 43, 44)
                ]
                for g in ("paper_without", "paper_with")
            ]
        )
        ax.plot([0, 1], pair, color="#a8bac9", lw=0.85)
        for x, color in enumerate((INK, BLUE)):
            ax.plot([x] * 3, pair[x], "o", color=color)
        ax.set(
            title=label + " at 400 s",
            xticks=[0, 1],
            xticklabels=["Off", "On"],
            xlabel="Theta modulation",
            ylabel="Mean relative L2 error",
            xlim=(-0.4, 1.4),
        )
    d = json.loads((REF / "distance_binned_final.json").read_text())
    for key, col, name in [("without_error", INK, "Off"), ("with_error", BLUE, "On")]:
        bins = sorted(set((row["low_m"], row["high_m"]) for row in d if row["n"] > 0))
        values = [
            [r[key] for r in d if r["low_m"] == lo and r["n"] > 0] for lo, hi in bins
        ]
        axes[3].plot(
            np.mean(bins, axis=1),
            list(map(np.mean, values)),
            "o-",
            color=col,
            label=name,
        )
    axes[3].set(
        title="Beyond the visited region",
        xlabel="Distance bin centre (m)",
        ylabel="Mean relative L2 error",
    )
    axes[3].legend()
    spatial = read_csv("gaussian_similarity.csv")
    axes[4].plot(
        [float(r["distance_m"]) for r in spatial],
        [float(r["centered_cosine_mean"]) for r in spatial],
        color=GREEN,
    )
    axes[4].set(
        title="Sensory similarity",
        xlabel="Separation (m)",
        ylabel="Centred cosine similarity",
    )
    main = [
        r
        for r in metrics
        if r["experiment"] == "main_learning" and r["region"] == "all"
    ]
    # Leave room for full model names without changing the row's y alignment.
    box = axes[5].get_position()
    axes[5].set_position([box.x0 + 0.055, box.y0, box.width - 0.055, box.height])
    axes[5].barh(
        range(5),
        [float(r["mean"]) for r in main],
        xerr=[float(r["sample_sd"]) for r in main],
        color=[BLUE, INK, GREEN, "#67857c", "#ad866c"],
        error_kw={"lw": 1},
    )
    axes[5].set(
        yticks=range(5),
        yticklabels=["On", "Off", "Vector-HaSH (+)", "Vector-HaSH (−)", "ALPaCA"],
        xlabel="Mean relative L2 error",
        title="Model comparison at 400 s",
    )
    axes[5].invert_yaxis()
    finish(fig, "figure3-reference")
    fig, axes = plate()
    d = np.genfromtxt(REF / "coverage_curves.csv", delimiter=",", names=True)
    for key, color, label in [
        ("union", BLUE, "All five"),
        ("M1", GREEN, "Module 1"),
        ("physical", INK, "Animal"),
    ]:
        axes[0].plot(d["step"] / 1000, d[key + "_percent"], color=color, label=label)
    axes[0].set(
        title="Spatial coverage",
        xlabel="Exploration time (s)",
        ylabel="Coverage (%)",
        ylim=(0, 100),
    )
    axes[0].legend(loc="upper left", handlelength=1.2, labelspacing=0.25)
    rows = [r for r in metrics if r["experiment"] == "ablations_10seed"][:3]
    axes[1].bar(
        range(3),
        [float(r["mean"]) for r in rows],
        yerr=[float(r["sample_sd"]) for r in rows],
        color=[BLUE, INK, GREEN],
    )
    axes[1].set(
        title="Circuit controls at 400 s",
        ylabel="Mean relative L2 error",
        xticks=range(3),
        xticklabels=["Full", "Same\nscale", "No\nrecurrence"],
    )
    rows = [r for r in metrics if r["experiment"] == "fixed_theta_3seed"]
    axes[2].errorbar(
        [float(r["condition"].split("=")[1]) for r in rows],
        [float(r["mean"]) for r in rows],
        yerr=[float(r["sample_sd"]) for r in rows],
        fmt="o-",
        color=BLUE,
    )
    axes[2].set(
        title="Fixed modulation at 400 s",
        xlabel="Theta strength",
        ylabel="Mean relative L2 error",
    )
    finish(fig, "figure4-reference")
    fig, axes = plate()
    for ax, region, label in zip(axes, REGIONS, LABELS):
        rows = [
            r
            for r in metrics
            if r["experiment"] == "long4m_10seed" and r["region"] == region
        ]
        ax.bar(
            range(3),
            [float(r["mean"]) for r in rows],
            yerr=[float(r["sample_sd"]) for r in rows],
            color=[INK, BLUE, GREEN],
        )
        ax.set(
            title=label + " at 4,000 s",
            ylabel="Mean relative L2 error",
            xticks=range(3),
            xticklabels=["Off", "On", "Annealed"],
        )
    finish(fig, "figure5-reference")


def learning(root):
    rows = []
    fig, axes = plate()
    for theta, color in enumerate((INK, BLUE)):
        runs = [
            read_run(root / f"theta{theta}_seed{s}", s, theta, 400000, False)
            for s in (42, 43, 44)
        ]
        for seed, run in zip((42, 43, 44), runs):
            rows.extend(
                dict(theta=theta, seed=seed, step=r["step"], **r["metrics"])
                for r in run
            )
        t = [r["seconds"] for r in runs[0]]
        for run in runs:
            np.testing.assert_array_equal(t, [r["seconds"] for r in run])
        for ax, k, title in zip(axes, REGIONS, LABELS):
            values = np.array([[r["metrics"][k] for r in run] for run in runs])
            avg = values.mean(0)
            sd = values.std(0, ddof=1)
            ax.fill_between(t, avg - sd, avg + sd, color=color, alpha=0.15)
            ax.plot(t, avg, color=color, label=("Theta off", "Theta on")[theta])
            ax.set(
                title=title, xlabel="Training time (s)", ylabel="Mean relative L2 error"
            )
            ax.legend()
            print(k, theta, avg[-1], sd[-1])
    check_curves(rows)
    with (OUT / "learning.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    finish(fig, "learning")


def control_panels(task, series, seed):
    """Plot complete runs of one paired control experiment."""
    from protocols import ANNEAL, FIXED

    fig, axes = plate()
    if task == "ablation":
        for key, label, color in (
            ("fixed-1", "Full", BLUE),
            ("same-scale", "Same scale", INK),
            ("no-recurrence", "No recurrence", GREEN),
        ):
            r = series[key]
            axes[0].plot(
                [v["seconds"] for v in r],
                [v["metrics"]["all"] for v in r],
                color=color,
                label=label,
            )
        axes[0].set(
            title="Circuit controls",
            xlabel="Exploration time (s)",
            ylabel="Mean relative L2 error",
        )
        axes[0].legend()
        for ax, region, label in zip(
            axes[1:], ("all", "unvisited"), ("All locations", "Unvisited")
        ):
            ax.plot(
                list(FIXED.values()),
                [series[k][-1]["metrics"][region] for k in FIXED],
                "o-",
                color=BLUE,
            )
            ax.set(
                title=label + " at 400 s",
                xlabel="Theta strength",
                ylabel="Mean relative L2 error",
            )
    else:
        for ax, region, label in zip(axes, REGIONS, LABELS):
            for k, c in zip(("off", "on", "annealed"), (INK, BLUE, GREEN)):
                r = series[k]
                ax.plot(
                    [v["seconds"] for v in r],
                    [v["metrics"][region] for v in r],
                    label=k.capitalize(),
                    color=c,
                )
            for time, _ in ANNEAL[1:]:
                ax.axvline(time / 1000, ls=":", lw=0.6, color="#a8bac9", zorder=0)
            ax.set(
                title=label,
                xlabel="Exploration time (s)",
                ylabel="Mean relative L2 error",
            )
            ax.legend()
    finish(fig, f"{task}-seed{seed}")
