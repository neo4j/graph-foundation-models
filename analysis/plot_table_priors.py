import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from priors.generate_table import TableGenerator, load_data_config


CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, MUTED_INK = "#fcfcfb", "#0b0b0b", "#52514e"


def sample_2d_table(
    generator: TableGenerator,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """A table with exactly 2 features, and its SCM settings. Tables that lost a constant feature are sampled again."""
    while True:
        x, y, _, _, settings = generator.generate()
        if x.shape[1] == 2:
            return x, y, settings


def settings_title(settings: dict[str, object], num_classes: int) -> str:
    """Two lines that name the main SCM settings of a table."""
    sparsity = (
        "block-wise"
        if settings["block_wise"]
        else f"dropout {settings['dropout_prob']:.2f}"
    )
    return (
        f"{settings['activation']}, {'+'.join(d['dag_type'] for d in settings['dags'])} DAG, {len(settings['parents'])} variables, {settings['cause_modes']} causes\n"
        f"w std {settings['init_std']:.2g}, {sparsity}, {num_classes} classes"
    )


def style_panel(ax: plt.Axes) -> None:
    """Give a panel a square box, no ticks and light spines."""
    ax.set_facecolor(SURFACE)
    ax.set_box_aspect(1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#d9d8d4")


def plot_tables(num_grid_rows: int, num_grid_columns: int, path: Path) -> None:
    """Plot a grid of 2-feature classification tables: one point per row, colored by class."""
    data_config = load_data_config()
    table_config = data_config["table"] | {
        "min_features": 2,
        "max_features": 2,
        "max_classes": len(CLASS_COLORS),
    }
    generator = TableGenerator(**table_config, scm_config=data_config["scm"])
    figure, axes = plt.subplots(
        num_grid_rows,
        num_grid_columns,
        figsize=(2.2 * num_grid_columns, 2.5 * num_grid_rows + 0.9),
    )
    figure.patch.set_facecolor(SURFACE)
    for ax in axes.flat:
        x, y, settings = sample_2d_table(generator)
        colors = [CLASS_COLORS[label] for label in y.tolist()]
        ax.scatter(x[:, 0], x[:, 1], c=colors, s=3, linewidths=0, alpha=0.8)
        ax.set_title(
            settings_title(settings, y.unique().numel()), fontsize=7.5, color=MUTED_INK
        )
        style_panel(ax)
    figure.suptitle(
        "Synthetic 2-feature classification tables from the MLP SCM prior",
        color=INK,
        x=0.02,
        y=0.985,
        ha="left",
    )
    figure.text(
        0.02,
        0.945,
        "Each panel is one table from a new SCM: 1024 rows, feature 1 against feature 2 after clipping and "
        "standardizing. Color separates the classes within a panel only. Title: activation, layers x hidden "
        "size, causes mode; weight std, sparsity (block-wise or weight dropout rate), number of classes.",
        fontsize=8.5,
        color=MUTED_INK,
        wrap=True,
    )
    figure.subplots_adjust(
        left=0.02, right=0.98, bottom=0.01, top=0.88, wspace=0.08, hspace=0.32
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    plot_tables(
        5, 5, Path(__file__).parents[1] / "outputs" / "priors" / "tables_2d.png"
    )
