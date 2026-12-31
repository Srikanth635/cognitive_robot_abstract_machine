"""
Draws how each thing was handled with and without the coordinator, side by side.

python compare.py results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes


def handled(*, path: Path) -> dict[str, dict]:
    """
    :param path: What a run has written.
    :return: How each thing was handled the last time that it was carried, by its name.
    """
    return {each["thing"]: each for each in json.loads(path.read_text())["handling"]}


def draw_measure(
    *,
    axes: Axes,
    without_advice: dict[str, dict],
    with_advice: dict[str, dict],
    measure: str,
    factor: float,
) -> None:
    """
    Draw two dots for each thing, joined by a line.

    :param measure: What to draw.
    :param factor: What the measure is multiplied by, to have it in the unit of the
        axis.
    """
    names = [name for name in without_advice if name in with_advice][::-1]
    before = [factor * without_advice[name][measure] for name in names]
    after = [factor * with_advice[name][measure] for name in names]
    rows = range(len(names))
    axes.hlines(rows, before, after, color="#c9c9c9", linewidth=2, zorder=1)
    axes.scatter(
        before, rows, s=70, color="#f47230", label="without the coordinator", zorder=2
    )
    axes.scatter(
        after, rows, s=70, color="#257de0", label="with the coordinator", zorder=3
    )
    axes.set_yticks(rows, [name.replace(" for all", "") for name in names])
    axes.set_xlim(left=-0.02 * max(before + after))
    axes.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0, colors="#666666")
    axes.spines[:].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="holds the results of both ways")
    folder = parser.parse_args().folder
    runs = {
        "Breakfast table, from empty": "breakfast_empty.json",
        "Set the table (dinner), half set": "dinner_half_set.json",
    }
    measures = {
        "How far it tilts on the way, in degrees": ("most tilted, degrees", 1),
        "How fast it is set down, in cm/s": ("set down at, m/s", 100),
    }
    figure, grid = plt.subplots(
        len(runs), len(measures), figsize=(11, 7.5), height_ratios=[11, 5]
    )
    figure.set_facecolor("#ffffff")
    for row, (title, file_name) in zip(grid, runs.items()):
        for axes, (words, (measure, factor)) in zip(row, measures.items()):
            axes.set_facecolor("#ffffff")
            draw_measure(
                axes=axes,
                without_advice=handled(path=folder / "without_coordinator" / file_name),
                with_advice=handled(path=folder / "with_coordinator" / file_name),
                measure=measure,
                factor=factor,
            )
            axes.set_title(f"{title}\n{words}", loc="left", fontsize=10.5)
    handles, labels = grid[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", ncols=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(folder / "comparison.png", dpi=130)


if __name__ == "__main__":
    main()
