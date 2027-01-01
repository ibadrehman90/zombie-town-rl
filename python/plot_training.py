"""Draws how a training run went. train_dqn.py and train_ppo.py call this at the end."""

import matplotlib

matplotlib.use("Agg")  # draw to a file, without opening a window
import matplotlib.pyplot as plt

VALIDATION_COLOR = "#257de0"
TRAINING_COLOR = "#f47230"
TEXT = "#191919"
QUIET = "#666666"
GRID = "#e6e6e6"

# The two lower panels: (column, title). PPO has its own, in train_ppo.py.
DQN_PANELS = [("loss", "Loss: how surprised it is by what happens"),
              ("q_value", "Average Q-value: how much reward it expects")]


def plot_training(rows, scripts, path, title, panels=DQN_PANELS):
    """rows: one dictionary per check. scripts: {name: (reward, share survived)}."""
    steps = [row["step"] for row in rows]
    figure, ((reward, survival), lower) = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    figure.suptitle(title, x=0.06, ha="left", color=TEXT, fontsize=14, fontweight="bold")

    def line(axes, column, color=VALIDATION_COLOR, label=None):
        axes.plot(steps, [row[column] for row in rows], color=color, linewidth=2, label=label)

    line(reward, "training_reward", TRAINING_COLOR, "while exploring (training towns)")
    line(reward, "validation_reward", label="playing its best (validation towns)")
    line(survival, "validation_survived")
    for name, (script_reward, script_survived) in scripts.items():
        for axes, value in [(reward, script_reward), (survival, script_survived)]:
            axes.axhline(value, color=QUIET, linewidth=1, linestyle="--")
            axes.annotate(f"{name} script", (0.99, value), xycoords=("axes fraction", "data"),
                          xytext=(0, 3), textcoords="offset points", ha="right", color=QUIET, fontsize=9)
    for axes, (column, panel_title) in zip(lower, panels):
        line(axes, column)
        axes.set_title(panel_title)
        axes.set_xlabel("steps played", color=QUIET)
    lower[0].set_ylim(bottom=0)

    reward.set_title("Total reward per night")
    reward.margins(y=0.12)
    reward.legend(loc="upper left", bbox_to_anchor=(0, 0.9), frameon=False, fontsize=9, labelcolor=TEXT)
    survival.set_title("Share of nights survived (validation towns)")
    survival.set_ylim(0, 1.08)
    survival.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")

    for axes in (reward, survival, *lower):
        axes.title.set(color=TEXT, fontsize=11)
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.tick_params(colors=QUIET, length=0)
        axes.spines[:].set_visible(False)
        axes.xaxis.set_major_formatter(lambda value, _: f"{value / 1000:.0f}k")

    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
