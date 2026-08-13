import logging

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.getLogger("matplotlib").setLevel(logging.ERROR)


def per_episode_in_context(eval_res, name, ylim=None, max_return=None):
    returns = np.vstack(list(eval_res.values()))
    means = returns.mean(axis=0)
    stds = returns.std(axis=0)
    episodes = np.arange(1, returns.shape[1] + 1)

    figure, axis = plt.subplots(dpi=100)
    axis.grid(visible=True)
    if ylim is not None:
        axis.set_ylim(*ylim)
    axis.plot(episodes, means)
    axis.fill_between(episodes, means - stds, means + stds, alpha=0.2)
    axis.set_ylabel("Return")
    axis.set_xlabel("Episodes In-Context")
    axis.set_title(name)

    if max_return is not None:
        axis.axhline(
            max_return,
            linestyle="--",
            color="goldenrod",
            linewidth=2,
            label=f"optimal_return: {max_return:.2f}",
        )
        axis.legend()

    output_path = f"rets_vs_eps_{name}.png"
    figure.savefig(output_path)
    plt.close(figure)
    return output_path
