from __future__ import annotations
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt

from pathlib import Path
import matplotlib

matplotlib.use("Agg")


class VisualizationError(Exception):
    """Raised when chart or animation generation fails."""


def generate_all_visualizations(
    cleaned_rows: list[dict],
    static_dir: str | Path = "outputs/static",
    animations_dir: str | Path = "outputs/animations",
    metric_x: str = "acc_max",
    metric_y: str = "lin_max",
    group_col: str = "label",
) -> dict[str, list[str]]:
    """Generate 3 static figures and 2 animations from cleaned BIO-04 rows."""
    if not cleaned_rows:
        raise VisualizationError(
            "Cleaned data is empty; cannot generate visuals.")

    required = {metric_x, metric_y, group_col, "fall"}
    first_keys = set(cleaned_rows[0].keys())
    missing = [c for c in required if c not in first_keys]
    if missing:
        raise VisualizationError(
            f"Missing required columns for visualization: {missing}")

    out_static = Path(static_dir)
    out_anim = Path(animations_dir)
    out_static.mkdir(parents=True, exist_ok=True)
    out_anim.mkdir(parents=True, exist_ok=True)

    steps = np.array(
        [float(r.get("window_step", idx + 1))
         for idx, r in enumerate(cleaned_rows)],
        dtype=float,
    )
    vals_x = np.array([float(r[metric_x]) for r in cleaned_rows], dtype=float)
    vals_y = np.array([float(r[metric_y]) for r in cleaned_rows], dtype=float)
    falls = np.array([float(r["fall"]) for r in cleaned_rows], dtype=float)
    groups_all = np.array([str(r[group_col]) for r in cleaned_rows], dtype=str)
    outliers = np.array([bool(r.get("any_iqr_outlier", False))
                        for r in cleaned_rows], dtype=bool)

    groups = sorted(set(groups_all.tolist()))
    static_files: list[str] = []
    anim_files: list[str] = []

    # 1. Static Chart 1: Comparison across groups (boxplot + jittered points)
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    data_by_group = [vals_x[groups_all == g] for g in groups]

    ax1.boxplot(data_by_group, tick_labels=groups, patch_artist=True)
    for idx, vals in enumerate(data_by_group, start=1):
        jitter = np.linspace(-0.12, 0.12, len(vals)
                             ) if len(vals) > 1 else np.array([0.0])
        ax1.scatter(np.full(len(vals), idx) + jitter, vals, alpha=0.65, s=22)

    ax1.set_title(f"BIO-04: {metric_x} Across {group_col} Groups")
    ax1.set_xlabel(group_col)
    ax1.set_ylabel(metric_x)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    fig1.tight_layout()
    p1 = out_static / "bio04_group_comparison.png"
    fig1.savefig(p1, dpi=150)
    plt.close(fig1)
    static_files.append(str(p1))

    # 2. Static Chart 2: Distribution histogram by fall status
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for fall_val, label_txt in [(0.0, "Non-Fall (fall=0)"), (1.0, "Fall (fall=1)")]:
        sub = vals_x[falls == fall_val]
        if len(sub) > 0:
            ax2.hist(sub, bins=15, alpha=0.6,
                     label=f"{label_txt} (n={len(sub)})")

    ax2.set_title(f"BIO-04: {metric_x} Distribution by Fall Indicator")
    ax2.set_xlabel(metric_x)
    ax2.set_ylabel("Observation Count")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    fig2.tight_layout()
    p2 = out_static / "bio04_distribution_by_fall.png"
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)
    static_files.append(str(p2))

    # 3. Static Chart 3: Relationship & outlier highlighting
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    normal_mask = ~outliers
    ax3.scatter(
        vals_x[normal_mask],
        vals_y[normal_mask],
        alpha=0.75,
        s=30,
        label="Within IQR Fence",
    )
    if outliers.any():
        ax3.scatter(
            vals_x[outliers],
            vals_y[outliers],
            marker="x",
            s=60,
            linewidths=2,
            label="IQR Outlier Flag",
        )

    ax3.set_title(f"BIO-04: {metric_x} vs. {metric_y}")
    ax3.set_xlabel(metric_x)
    ax3.set_ylabel(metric_y)
    ax3.legend()
    ax3.grid(True, linestyle="--", alpha=0.4)
    fig3.tight_layout()
    p3 = out_static / "bio04_relationship_scatter.png"
    fig3.savefig(p3, dpi=150)
    plt.close(fig3)
    static_files.append(str(p3))

    # 4. Animation 1: Progressive window trajectory across filtered observations
    fig4, ax4 = plt.subplots(figsize=(8, 4.5))
    ax4.set_xlim(float(np.min(steps)), float(np.max(steps))
                 if len(steps) > 1 else float(steps[0]) + 1.0)
    pad = max(1.0, 0.1 * float(np.ptp(vals_x)))
    ax4.set_ylim(float(np.min(vals_x)) - pad, float(np.max(vals_x)) + pad)
    ax4.set_title(f"BIO-04 Window Progression: {metric_x}")
    ax4.set_xlabel("Filtered Window Step (Non-Timestamp Sequence)")
    ax4.set_ylabel(metric_x)
    ax4.grid(True, linestyle="--", alpha=0.4)

    (line4,) = ax4.plot([], [], lw=2)
    (pt4,) = ax4.plot([], [], marker="o", markersize=6)

    def _init_anim1():
        line4.set_data([], [])
        pt4.set_data([], [])
        return line4, pt4

    def _update_anim1(frame_idx: int):
        idx = min(frame_idx + 1, len(steps))
        line4.set_data(steps[:idx], vals_x[:idx])
        pt4.set_data([steps[idx - 1]], [vals_x[idx - 1]])
        return line4, pt4

    anim1 = FuncAnimation(
        fig4,
        _update_anim1,
        init_func=_init_anim1,
        frames=min(len(steps), 60),
        interval=100,
        blit=True,
    )
    p4 = out_anim / "bio04_window_progression.gif"
    anim1.save(p4, writer=PillowWriter(fps=10))
    plt.close(fig4)
    anim_files.append(str(p4))

    # 5. Animation 2: Running mean comparison by group
    fig5, ax5 = plt.subplots(figsize=(8, 4.5))
    running_means: dict[str, np.ndarray] = {}
    max_len = 0
    for g in groups:
        g_vals = vals_x[groups_all == g]
        if len(g_vals) > 0:
            rm = np.cumsum(g_vals) / np.arange(1, len(g_vals) + 1)
            running_means[g] = rm
            max_len = max(max_len, len(rm))
            ax5.plot([], [], lw=2, label=f"{g} Running Mean")

    ax5.set_xlim(1, max(2, max_len))
    all_rm = np.concatenate(list(running_means.values())
                            ) if running_means else np.array([0.0, 1.0])
    rm_pad = max(0.5, 0.1 * float(np.ptp(all_rm)))
    ax5.set_ylim(float(np.min(all_rm)) - rm_pad,
                 float(np.max(all_rm)) + rm_pad)
    ax5.set_title(f"BIO-04 Running Mean Convergence ({metric_x})")
    ax5.set_xlabel("Group Sample Index")
    ax5.set_ylabel(f"Cumulative Mean {metric_x}")
    ax5.legend()
    ax5.grid(True, linestyle="--", alpha=0.4)

    lines5 = ax5.get_lines()
    group_list = list(running_means.keys())

    def _init_anim2():
        for ln in lines5:
            ln.set_data([], [])
        return lines5

    def _update_anim2(frame_idx: int):
        step_k = frame_idx + 1
        for ln, g in zip(lines5, group_list):
            arr = running_means[g]
            end = min(step_k, len(arr))
            ln.set_data(np.arange(1, end + 1), arr[:end])
        return lines5

    anim2 = FuncAnimation(
        fig5,
        _update_anim2,
        init_func=_init_anim2,
        frames=min(max_len, 60),
        interval=100,
        blit=True,
    )
    p5 = out_anim / "bio04_running_mean.gif"
    anim2.save(p5, writer=PillowWriter(fps=10))
    plt.close(fig5)
    anim_files.append(str(p5))

    return {"static": static_files, "animations": anim_files}
