"""Glucose and infusion plots for GluCoEnv simulations.

Times label the end of each observation interval. Infusion and meal events
belong to the interval starting one sample earlier. No plotting or device
copies occur until the caller requests a trajectory.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Trajectory:
    """A contiguous simulation from minute zero through its last valid sample."""

    label: str
    cgm: np.ndarray
    insulin: np.ndarray
    meal: np.ndarray
    minutes: float = 5.0
    failed: bool = False

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Provide a trajectory label")
        if not np.isfinite(self.minutes) or self.minutes <= 0:
            raise ValueError("Sample interval must be positive and finite")
        for name in ("cgm", "insulin", "meal"):
            column = np.array(getattr(self, name), dtype=float, copy=True)
            if column.ndim != 1 or not column.size or not np.isfinite(column).all():
                raise ValueError(f"Expected a finite nonempty vector for {name}")
            column.setflags(write=False)
            object.__setattr__(self, name, column)
        if len({len(self.cgm), len(self.meal), len(self.insulin)}) != 1:
            raise ValueError("CGM, meal and infusion lengths must agree")

    @classmethod
    def from_memory(cls, memory, lane=0, *, label=None, steps=None):
        """Read one lane of a filled GluCoEnv Memory. Specify steps for a partial buffer."""
        _, cgm, _, meal, insulin, _ = memory.get_simu_data()
        if not 0 <= lane < cgm.shape[1]:
            raise IndexError("Lane outside memory")
        if steps is not None and not 0 < steps <= len(cgm):
            raise ValueError("Invalid number of recorded steps")

        def column(tensor):
            return tensor[:steps, lane].detach().cpu().numpy()

        return cls(label or f"Lane {lane}", column(cgm), column(insulin), column(meal),
                   float(memory.sample_time.item()))

    @classmethod
    def from_validation(cls, path, lane=0, *, label=None):
        """Load one 5-minute trajectory from a 19-field personalised PPO validation NPY."""
        path = Path(path)
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.ndim != 3 or data.shape[2] != 19:
            raise ValueError("Expected a (steps, lanes, 19) validation array")
        if not 0 <= lane < data.shape[1]:
            raise IndexError("Lane outside validation array")
        row = data[:, lane]
        failed = np.flatnonzero(row[:, 1])
        if failed.size:
            row = row[:failed[0] + 1]
        return cls(label or path.parent.name, row[:, 3], row[:, 5], row[:, 6],
                   failed=bool(failed.size))

    @property
    def tir(self):
        """Percentage of observed CGM samples within 70–180 mg/dL inclusive."""
        return 100 * np.mean((self.cgm >= 70) & (self.cgm <= 180))


def _chart(traces, title, figsize):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    traces = tuple(traces)
    colors = ("#1761A4", "#B04B17", "#007F65", "#853D85")
    if not 1 <= len(traces) <= len(colors):
        raise ValueError("Plot one to four trajectories together")
    if len({t.minutes for t in traces}) != 1:
        raise ValueError("Use the same sample interval for every trajectory")
    longest = max(traces, key=lambda t: len(t.cgm))
    for t in traces:
        if not np.array_equal(t.meal, longest.meal[:len(t.meal)]):
            raise ValueError("Overlay requires matched meal schedules")

    n = len(longest.cgm)
    dt = longest.minutes / 60
    hours = np.arange(n + 1) * dt
    ink = "#18314A"
    muted = "#52677B"
    fig, (glucose, pump) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, height_ratios=[2.4, 1],
        gridspec_kw={"hspace": .16}, facecolor="white")
    fig.subplots_adjust(left=.10, right=.965, top=.76, bottom=.15)
    fig.text(.04, .925, title, color=ink, fontsize=16, weight="bold")
    fig.text(.04, .875, "Simulated trajectories    /    Shading marks 70–180 mg/dL",
             color=muted, fontsize=10)
    clock = fig.text(.965, .925, "", ha="right", weight="bold", color=ink, fontsize=13)
    for ax in (glucose, pump):
        ax.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6ED", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=muted, length=0, pad=6)
    glucose.set_ylabel("CGM (mg/dL)", color=ink)
    pump.set_ylabel("Insulin (U/min)", color=ink)
    pump.set_xlabel("Elapsed time (hours)", color=muted, labelpad=8)
    pump.set_xlim(0, hours[-1])
    pump.xaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 3, 4, 5, 6, 10]))
    glucose.set_ylim(0, max(230., max(t.cgm.max() for t in traces) * 1.18))
    pump.set_ylim(0, max(1e-4, max(t.insulin.max() for t in traces) * 1.12))
    pump.yaxis.set_major_locator(MaxNLocator(nbins=4))
    glucose.axhspan(70, 180, fc="#DEF2E9", zorder=0)
    for y in (70, 180):
        glucose.axhline(y, color="#79AD98", lw=.75)
    for i in np.flatnonzero(longest.meal > 0):
        for ax in (glucose, pump):
            ax.axvline(hours[i], color="#9FAABA", lw=1, ls="--")
        glucose.annotate(f"{longest.meal[i]:g} g", xy=(hours[i], .97),
                         xycoords=("data", "axes fraction"), va="top", ha="center",
                         fontsize=9, color=ink, bbox=dict(fc="white", ec="none", pad=1))
    lines = []
    for i, t in enumerate(traces):
        color = colors[i]
        curve, = glucose.plot([], [], lw=2, color=color, label=t.label)
        rate, = pump.step([], [], where="post", lw=1.5, color=color)
        marker, = glucose.plot([], [], color=color, marker="X" if t.failed else "o", ms=6)
        lines.append((curve, rate, marker))
    legend = fig.legend([line[0] for line in lines], [t.label for t in traces],
                        loc="center left", bbox_to_anchor=(.083, .813), frameon=False,
                        ncol=min(len(traces), 2), fontsize=9.5, labelcolor=ink)

    def draw(index):
        elapsed = index * longest.minutes
        clock.set_text(f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}")
        for t, (curve, rate, marker), caption in zip(traces, lines, legend.get_texts()):
            k = min(index, len(t.cgm))
            curve.set_data(hours[1:k+1], t.cgm[:k])
            rate.set_data(hours[:k+1], np.r_[t.insulin[:k], t.insulin[k-1]])
            failed = t.failed and k == len(t.cgm)
            marker.set_marker("X" if failed else "o")
            marker.set_data([hours[k]], [t.cgm[k-1]])
            tir = 100 * np.mean((t.cgm[:k] >= 70) & (t.cgm[:k] <= 180))
            status = " · failure" if failed else ""
            caption.set_text(f"{t.label}   {tir:.1f}% TIR{status}")
        return [clock, legend, *(artist for group in lines for artist in group)]

    return fig, draw, n


def plot_trajectories(traces, *, title="Glucose and insulin", figsize=(11, 6)):
    """Return a Matplotlib figure for one to four matched simulated days."""
    fig, draw, n = _chart(traces, title, figsize)
    draw(n)
    return fig


def plot_insulin_scales(trace, *, title=None, log_limits=(1e-3, 1.), figsize=(11, 7)):
    """Compare linear and logarithmic views of the same simulated infusions.

    The log panel defaults to the limits in G2P2C Figure 1. Triangles mark
    out-of-window observations, including zero, without adding a pseudocount.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    low, high = log_limits
    if not (0 < low < high and np.isfinite(high)):
        raise ValueError("Log limits must be finite, positive and increasing")
    if np.any(trace.insulin < 0):
        raise ValueError("Simulated infusion rates must be nonnegative")
    dt = trace.minutes / 60
    start = np.arange(len(trace.cgm)) * dt
    rate = trace.insulin
    below, above = rate < low, rate > high
    ink, muted, green = "#18314A", "#52677B", "#18865D"
    fig, (glucose, linear, log) = plt.subplots(
        3, 1, sharex=True, figsize=figsize, height_ratios=[2, 1, 1],
        gridspec_kw={"hspace": .23}, facecolor="white")
    fig.subplots_adjust(left=.108, right=.965, top=.83, bottom=.16)
    fig.text(.045, .928, title or trace.label, fontsize=16, weight="bold", color=ink)
    suffix = "   ·   Ended at first failure" if trace.failed else ""
    fig.text(.045, .876, f"Simulated CGM   /   {trace.tir:.1f}% of observed time in 70–180 mg/dL"
             f"   ·   Identical actions on both scales{suffix}", color=muted)
    for ax in (glucose, linear, log):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6ED", lw=.7)
        ax.tick_params(axis="both", colors=muted, length=0, pad=6)
        ax.set_facecolor("white")
        for i in np.flatnonzero(trace.meal > 0):
            ax.axvline(start[i], ls="--", lw=.9, color="#C37261")
    for i in np.flatnonzero(trace.meal > 0):
        glucose.annotate(f"{trace.meal[i]:g} g", (start[i], .95),
                         xycoords=("data", "axes fraction"), ha="center", va="top",
                         fontsize=9, color="#A53C29", bbox=dict(fc="white", ec="none", pad=1))
    glucose.axhspan(70, 180, fc="#DEF2E9", zorder=0)
    glucose.plot(start + dt, trace.cgm, color="#1761A4", lw=1.9)
    if trace.failed or len(start) == 1:
        glucose.plot(start[-1] + dt, trace.cgm[-1], marker="X" if trace.failed else "o",
                     color="#1761A4", clip_on=False)
    glucose.set_ylim(0, max(235., trace.cgm.max() * 1.22))
    glucose.set_ylabel("CGM (mg/dL)", color=ink)
    linear.bar(start, rate, width=dt, align="edge", color=green, linewidth=0)
    linear.set_ylim(0, max(1e-5, rate.max() * 1.12))
    linear.yaxis.set_major_locator(MaxNLocator(nbins=4))
    linear.set_ylabel("Linear\n(U/min)", color=ink)
    log.set_yscale("log")
    visible = rate >= low
    log.bar(start[visible], rate[visible] - low, bottom=low,
            width=dt, align="edge", color=green, linewidth=0)
    for mask, edge, glyph in [(below, low, "v"), (above, high, "^")]:
        if mask.any():
            log.plot(start[mask] + dt / 2, np.full(mask.sum(), edge), marker=glyph,
                     ms=4, color="#A53C29", ls="none", clip_on=False)
    log.set_ylim(low, high)
    log.set_xlim(0, start[-1] + dt)
    log.xaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 3, 4, 5, 6, 10]))
    log.set_ylabel("Log scale\n(U/min)", color=ink)
    log.set_xlabel("Elapsed time (hours)", color=muted, labelpad=7)
    note = (f"Log window {low:g}–{high:g} U/min    ·    {below.sum()} below "
            f"({(rate == 0).sum()} zero)    ·    {above.sum()} above")
    if below.any() or above.any():
        note += "    ·    Triangles mark out-of-window samples"
    fig.text(.045, .027, note, color=muted, fontsize=9)
    return fig


def animate_trajectories(traces, *, title="Glucose and insulin", figsize=(11, 6),
                         stride=2, fps=12):
    """Return (figure, FuncAnimation) for interactive playback or GIF export."""
    from matplotlib.animation import FuncAnimation

    if not isinstance(stride, int) or stride < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Use a positive integer stride and a positive frame rate")
    fig, draw, n = _chart(traces, title, figsize)
    frames = [*range(1, n, stride), n]
    animation = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps, repeat=False)
    return fig, animation
