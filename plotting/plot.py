import argparse
import os
import pickle

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.patches import Patch

from rliable import library as rly
from rliable import metrics
from rliable import plot_utils


os.makedirs("out", exist_ok=True)
os.makedirs("bin", exist_ok=True)
os.makedirs("tables", exist_ok=True)

plt.rcParams['figure.dpi'] = 300
sns.set(style="ticks", font_scale=0.75)

plt.rcParams.update({
    'font.serif': 'Geologica'
})

dunno_colors = ['#2F3677', '#D56131', '#659157', '#650D1B']

def extract_metric(data, split, metric, dataset_filter="", prefix='eval'):
    result = {}
    for algo in data:
        result[algo] = {}
        for dataset in data[algo]:
            add_data = True
            if dataset_filter != "":
                if dataset_filter == 'full':
                    add_data = 'early' not in dataset and 'mid' not in dataset and 'late' not in dataset
                else:
                    add_data = dataset_filter in dataset
            if add_data:
                result[algo][dataset] = data[algo][dataset][f'{prefix}/{split}_{metric}']
    return result


def flatten(data):
    flat = []
    for env in data:
        env_list = []

        env_list += data[env]
        flat.append(env_list)
    return np.array(flat)

def plot_metrics(profiles_data, algorithms, split, metric, metric_name, dataset_filter="", div_trials=1, profiles=True, min_val=0, max_val=1, suffix=""):
    colors_map = {alg: clr for (alg, clr) in zip(algorithms, dunno_colors)}

    orig_suffix = suffix
    sns.set(style="ticks", font_scale=0.5)

    algorithms = list(algorithms)
    extracted_metric = extract_metric(profiles_data, split, metric, dataset_filter=dataset_filter)
    suffix = f"{split}_{metric}"
    if dataset_filter != "":
        suffix += "_" + dataset_filter
    if len(orig_suffix) > 0:
        suffix += "_" + orig_suffix

    flat_profiles_data = {algo: flatten(extracted_metric[algo]) for algo in extracted_metric}

    normalized_score_dict = {
        k: flat_profiles_data[k].T for k in algorithms
    }
    aggregate_func = lambda x: np.array([
      metrics.aggregate_median(x),
      metrics.aggregate_iqm(x),
      metrics.aggregate_mean(x),

    ])
    aggregate_scores, aggregate_score_cis = rly.get_interval_estimates(
      normalized_score_dict, aggregate_func, reps=10000 // div_trials)
    plot_utils.plot_interval_estimates(
      aggregate_scores, aggregate_score_cis,
      metric_names=['Median', 'IQM', 'Mean'],
      algorithms=algorithms, xlabel=metric_name, colors=colors_map)
    plt.tight_layout()
    plt.savefig(f"out/metrics_{suffix}.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    if profiles:
        sns.set(style="ticks", font_scale=0.95)

        thresholds = np.linspace(min_val, max_val, 50)
        score_distributions, score_distributions_cis = rly.create_performance_profile(
            normalized_score_dict, thresholds)
        # Plot score distributions
        _, ax = plt.subplots(ncols=1, figsize=(7, 5))

        plot_utils.plot_performance_profiles(
            score_distributions, thresholds,
            performance_profile_cis=score_distributions_cis,
            colors=colors_map,
            xlabel=metric_name + r' $(\tau)$',
            ax=ax,
            legend=True,
        )
        ax.set_xlabel(ax.get_xlabel(), fontsize=12)
        plt.savefig(f"out/perf_profiles_{suffix}.pdf", dpi=300, bbox_inches='tight')
        plt.close()

def get_table(profiles_data, algorithms, split, metric, dataset_filter="", save_suffix="", prefix="eval"):
    algorithms = list(algorithms)
    extracted_metric = extract_metric(profiles_data, split, metric, dataset_filter=dataset_filter, prefix=prefix)
    datasets = [k for k in extracted_metric[algorithms[0]]]
    table_text = r"""\begin{table}[ht]
    \\label{tab:}
    \\begin{center}
    \\caption{}
    \\begin{small}
    \\begin{adjustbox}{max width=\columnwidth}
		\\begin{tabular}{l|rrrr}
		\\toprule
	"""
    table_text += "\\textbf{Dataset} & " + " & ".join(map(lambda x: "\\textbf{" + x + "}", algorithms)) + "\\\\\n" + "\\midrule\n"
    sum_perf = {a: 0.0 for a in algorithms}
    for ds in datasets:
        table_row = f"{ds.replace('goals_', '').replace('data_', '').replace('_histories', '').replace('_', '-').replace('k2d', 'K2D9').replace('DR-', 'DR9-')}"
        for alg in algorithms:
            table_row += f" & {np.mean(extracted_metric[alg][ds]):1.2f} $\\pm$ {np.std(extracted_metric[alg][ds]):1.2f}"
            sum_perf[alg] += np.mean(extracted_metric[alg][ds])
        table_row += "\\\\\n"
        table_text += table_row
    table_text += "\\midrule\n"
    table_text += "Average"
    for alg in algorithms:
        table_text += f" & {sum_perf[alg] / len(datasets):1.2f}"
    table_text += "\\\\\n"
    table_text += r"""\end{tabular}
        \\end{adjustbox}
    \\end{small}
    \\end{center}
    \\vskip -0.1in
\end{table}
    """
    with open(f"tables/{split}_{metric}_{dataset_filter}_{save_suffix}_{prefix}.tex", "w") as f:
        f.write(table_text)


def plot_quadrangle(data, algorithms, split, plot_name, dataset_filter="", save_suffix="", metrics=['NAUC', 'Return after 100 episodes', 'Return after 50 episodes', 'Return after 25 episodes',]):
    sns.set(style="whitegrid", font_scale=1.5)
    suffix = save_suffix + f"{split}"
    if dataset_filter != "":
        suffix += "_" + dataset_filter

    auc = extract_metric(data, split, "auc", dataset_filter=dataset_filter)
    ep25 = extract_metric(data, split, "mean_return_quarter", dataset_filter=dataset_filter)
    ep50 = extract_metric(data, split, "mean_return_half", dataset_filter=dataset_filter)
    ep100 = extract_metric(data, split, "mean_return", dataset_filter=dataset_filter)

    auc = {alg: np.mean([auc[alg][ds] for ds in auc[alg]]) for alg in algorithms}
    ep25 = {alg: np.mean([ep25[alg][ds] for ds in ep25[alg]]) for alg in algorithms}
    ep50 = {alg: np.mean([ep50[alg][ds] for ds in ep50[alg]]) for alg in algorithms}
    ep100 = {alg: np.mean([ep100[alg][ds] for ds in ep100[alg]]) for alg in algorithms}

    performance = {
        alg: [auc[alg], ep100[alg], ep50[alg], ep25[alg]]
        for alg in algorithms
    }

    # Normalize data to range [0, 1]
    normalized_performance = {
        algo: np.array(values) / max(max(performance[algo]), 1)
        for algo, values in performance.items()
    }

    # Coordinates for quadrangle vertices (in polar coordinates)
    angles = np.linspace(np.pi / 4, 2 * np.pi + np.pi / 4, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Ensure closed loop for polygons

    # Create plot
    _, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal')

    # Plot each algorithm's quadrangle with different colors
    colors = dunno_colors
    for algo, edge_color, values in zip(algorithms, colors, normalized_performance.values()):
        values = np.append(values, values[0])  # Ensure closed loop
        x = values * np.cos(angles)
        y = values * np.sin(angles)

        # Create and add the polygon with edge color only
        points = np.c_[x, y]
        polygon = Polygon(
            points, closed=True, fill=False, edgecolor=edge_color, linewidth=2, label=algo
        )
        ax.add_patch(polygon)
        ax.plot(x, y, color=edge_color, linewidth=2, alpha=0.6)  # Outline with edge color

    # Add radial axis lines, numerical ticks, and labels
    tick_values = np.linspace(0.2, 1., 5)  # Tick levels
    for i, metric in enumerate(metrics):
        angle = angles[i]
        x_end = np.cos(angle)
        y_end = np.sin(angle)

        # Draw radial line
        ax.plot([0, x_end], [0, y_end], color='gray', linewidth=1, linestyle='dotted')

        # Add ticks and numerical labels along the axis
        for tick in tick_values:
            x_tick = tick * x_end
            y_tick = tick * y_end
            ax.scatter(x_tick, y_tick, color='gray', s=10)  # Mark the tick
            ax.text(
                x_tick * 1.02, y_tick * 1.02, f'{tick:.1f}',
                ha='center', va='center', fontsize=12, color='black'
            )

    # Add metric labels at the outer edges
    for i, metric in enumerate(metrics):
        angle = angles[i]
        x_label = 1.1 * np.cos(angle)
        y_label = 1.1 * np.sin(angle)
        ax.text(x_label, y_label, metric, ha='center', va='center', fontsize=14, weight='bold')

    # Add concentric circles for reference levels
    for tick in tick_values:
        circle = plt.Circle((0, 0), radius=tick, color='gray', fill=False, linestyle='dotted', alpha=0.7)
        ax.add_artist(circle)

    plt.legend(loc='center left', bbox_to_anchor=(0.85, 0.5))
    ax.set_title(plot_name, fontsize=14)

    ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"out/quad_{suffix}.pdf", dpi=300, bbox_inches='tight')
    plt.close()

def plot_janus(data, algorithms, split, plot_name, dataset_filter="", save_suffix=""):
    sns.set(style="whitegrid", font_scale=1.5)

    metrics = ['Dynamic 2 NAUC, isolated', 'Dynamic 1 NAUC, isolated', 'Dynamic 1 NAUC', 'Dynamic 2 NAUC',]

    suffix = save_suffix + f"{split}"
    if dataset_filter != "":
        suffix += "_" + dataset_filter

    ep100 = extract_metric(data, split, "auc", dataset_filter=dataset_filter, prefix='inverted')
    auc = extract_metric(data, split, "auc", dataset_filter=dataset_filter, prefix='default')
    ep50 = extract_metric(data, split, "auc_janus", dataset_filter=dataset_filter, prefix='inverted')
    ep25 = extract_metric(data, split, "auc_janus", dataset_filter=dataset_filter, prefix='default')

    auc = {alg: np.mean([auc[alg][ds] for ds in auc[alg]]) for alg in algorithms}
    ep25 = {alg: np.mean([ep25[alg][ds] for ds in ep25[alg]]) for alg in algorithms}
    ep50 = {alg: np.mean([ep50[alg][ds] for ds in ep50[alg]]) for alg in algorithms}
    ep100 = {alg: np.mean([ep100[alg][ds] for ds in ep100[alg]]) for alg in algorithms}

    performance = {
        alg: [auc[alg], ep100[alg], ep50[alg], ep25[alg]]
        for alg in algorithms
    }

    # Normalize data to range [0, 1]
    normalized_performance = {
        algo: np.array(values) / max(max(performance[algo]), 1)
        for algo, values in performance.items()
    }

    # Coordinates for quadrangle vertices (in polar coordinates)
    angles = np.linspace(np.pi / 4, 2 * np.pi + np.pi / 4, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Ensure closed loop for polygons

    # Create plot
    _, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal')

    # Plot each algorithm's quadrangle with different colors
    colors = dunno_colors
    for algo, edge_color, values in zip(algorithms, colors, normalized_performance.values()):
        values = np.append(values, values[0])  # Ensure closed loop
        x = values * np.cos(angles)
        y = values * np.sin(angles)

        # Create and add the polygon with edge color only
        points = np.c_[x, y]
        polygon = Polygon(
            points, closed=True, fill=False, edgecolor=edge_color, linewidth=2, label=algo
        )
        ax.add_patch(polygon)
        ax.plot(x, y, color=edge_color, linewidth=2, alpha=0.6)  # Outline with edge color

    # Add radial axis lines, numerical ticks, and labels
    tick_values = np.linspace(0.05, 0.5, 5)  # Tick levels
    for i, metric in enumerate(metrics):
        angle = angles[i]
        x_end = np.cos(angle)
        y_end = np.sin(angle)

        # Draw radial line
        ax.plot([0, x_end * 0.55], [0, y_end * 0.55], color='gray', linewidth=1, linestyle='dotted')

        # Add ticks and numerical labels along the axis
        for tick in tick_values:
            x_tick = tick * x_end
            y_tick = tick * y_end
            ax.scatter(x_tick, y_tick, color='gray', s=10)  # Mark the tick
            ax.text(
                x_tick * 1.02, y_tick * 1.02, f'{tick:.1f}',
                ha='center', va='center', fontsize=12, color='black'
            )

    # Add metric labels at the outer edges
    for i, metric in enumerate(metrics):
        angle = angles[i]
        x_label = 0.55 * np.cos(angle)
        y_label = 0.55 * np.sin(angle)
        ax.text(x_label, y_label, metric, ha='center', va='center', fontsize=14, weight='bold')

    # Add concentric circles for reference levels
    for tick in tick_values:
        circle = plt.Circle((0, 0), radius=tick, color='gray', fill=False, linestyle='dotted', alpha=0.7)
        ax.add_artist(circle)

    plt.legend(loc='center left', bbox_to_anchor=(0.85, 0.5))
    ax.set_title(plot_name, fontsize=14)

    ax.axis('off')
    plt.tight_layout()
    plt.savefig(f"out/janus_{suffix}.pdf", dpi=300, bbox_inches='tight')
    plt.close()

def coverage_plots(profiles_data, algorithms, split, metric, env, title, metric_name, legend=True):
    sns.set(style="whitegrid", font_scale=1.75)

    algorithms = list(algorithms)
    extracted_metric = extract_metric(profiles_data, split, metric, dataset_filter="full")
    filtered_metric = {}
    for alg in algorithms:
        filtered_metric[alg] = {}
        for ds in extracted_metric[alg]:
            if ds.split('_')[0] != env:
                continue
            eddited_name = ds.replace('goals_', '').replace('data_', '').replace('_histories', '').replace('_',
                                                                                                           '-').replace(
                'k2d', 'K2D9').replace('DR-', 'DR9-')
            filtered_metric[alg][eddited_name] = extracted_metric[alg][ds]

    env = env.replace('k2d', 'K2D9')
    if env == "DR":
        env = "DR9"
    sizes = None
    if 'K2D' in env:
        sizes = ['250', '500', '1000']
    elif env == 'DR9':
        sizes = ['20', '40', '70']
    elif env == 'DR19':
        sizes = ['75', '150', '300']

    # Prepare data storage
    alg_data = {}
    for alg in algorithms:
        alg_data[alg] = {
            '5': {'means': [], 'stds': []},
            '1': {'means': [], 'stds': []}
        }
        for sz in sizes:
            # Get data for 5 coverage
            key5 = f"{env}-{sz}-5"
            values5 = filtered_metric[alg][key5]
            alg_data[alg]['5']['means'].append(np.mean(values5))
            alg_data[alg]['5']['stds'].append(np.std(values5))

            # Get data for 1 coverage
            key1 = f"{env}-{sz}-1"
            values1 = filtered_metric[alg][key1]
            alg_data[alg]['1']['means'].append(np.mean(values1))
            alg_data[alg]['1']['stds'].append(np.std(values1))

    # Plot parameters
    bar_width = 0.08
    n_algorithms = len(algorithms)
    x_base = np.arange(len(sizes))  # Main x positions for size groups
    colors = dunno_colors
    hatches = ['//', '\\\\']

    plt.figure(figsize=(12, 6))

    # Plot bars for each size group
    for size_idx in range(len(sizes)):
        # Calculate x positions for this group
        group_center = x_base[size_idx]
        start_pos = group_center - (n_algorithms * bar_width) + bar_width / 2

        for alg_idx, alg in enumerate(algorithms):
            color = colors[alg_idx]

            # Calculate x positions for this algorithm within the group
            alg_pos = start_pos + alg_idx * bar_width * 2

            # Plot 5 coverage bar
            plt.bar(alg_pos,
                    alg_data[alg]['5']['means'][size_idx],
                    width=bar_width,
                    color=color,
                    edgecolor='black',

                    alpha=0.8,
                    yerr=alg_data[alg]['5']['stds'][size_idx],
                    error_kw={'capsize': 3})

            # Plot 1 coverage bar
            plt.bar(alg_pos + bar_width,
                    alg_data[alg]['1']['means'][size_idx],
                    width=bar_width,
                    color=color,
                    edgecolor='black',
                    hatch=hatches[1],
                    alpha=0.8,
                    yerr=alg_data[alg]['1']['stds'][size_idx],
                    error_kw={'capsize': 3})

    # Create custom x-axis labels
    plt.xticks(x_base, sizes)
    plt.xlabel("Number of train targets")
    plt.ylabel(metric_name)
    plt.title(title)
    plt.grid(True, axis='y')

    # Create custom legend
    legend_elements = [
        *[Patch(facecolor=colors[i], edgecolor='black', label=alg) for i, alg in enumerate(algorithms)],
        Patch(facecolor='white', edgecolor='black', label='5 histories/target'),
        Patch(facecolor='white', edgecolor='black', hatch=hatches[1], label='1 histories/target')
    ]
    if legend:
        plt.legend(handles=legend_elements, loc='upper left')

    plt.tight_layout()
    plt.savefig(f"out/coverage_{env}_{metric}_{split}.pdf", dpi=300, bbox_inches='tight')
    plt.close()


def orders_plot(profiles_data, algorithms, split, metric, env, title, metric_name, legend=True):
    sns.set(style="whitegrid", font_scale=1.75)

    algorithms = list(algorithms)
    extracted_metric = extract_metric(profiles_data, split, metric, dataset_filter="full")

    filtered_metric = {}
    for alg in algorithms:
        filtered_metric[alg] = {}
        for ds in extracted_metric[alg]:
            if ds.split('_')[0] != env:
                continue
            eddited_name = ds.replace('goals_', '').replace('data_', '').replace('_histories', '').replace('_',
                                                                                                           '-').replace(
                'k2d', 'K2D9').replace('DR-', 'DR9-')
            filtered_metric[alg][eddited_name] = extracted_metric[alg][ds]

    sizes = None
    if 'K2D' in env:
        sizes = ['250', '500', '1000']
    elif env == 'DR9':
        sizes = ['20', '40', '70']
    elif env == 'DR19':
        sizes = ['75', '150', '300']

    # Prepare data storage
    alg_data = {}

    for alg in algorithms:
        alg_data[alg] = {
            'Random': {'means': [], 'stds': []},
            'Sorted Sample': {'means': [], 'stds': []},
        }
        for sz in sizes:

            values = filtered_metric[alg][f"{env}-{sz}-1-random"]
            alg_data[alg]['Random']['means'].append(np.mean(values))
            alg_data[alg]['Random']['stds'].append(np.std(values))

            values = filtered_metric[alg][f"{env}-{sz}-1-sample"]
            alg_data[alg]['Sorted Sample']['means'].append(np.mean(values))
            alg_data[alg]['Sorted Sample']['stds'].append(np.std(values))

    # Plot parameters
    bar_width = 0.08
    n_algorithms = len(algorithms)
    x_base = np.arange(len(sizes))  # Main x positions for size groups
    colors = dunno_colors
    hatches = ['-', '//']

    plt.figure(figsize=(12, 6))

    for size_idx in range(len(sizes)):
        # Calculate x positions for this group
        group_center = x_base[size_idx]

        start_pos = group_center - (n_algorithms * 2 * bar_width) / 2

        for alg_idx, alg in enumerate(algorithms):
            color = colors[alg_idx]

            alg_pos = start_pos + alg_idx * 2 * bar_width

            categories = ['Random', 'Sorted Sample']
            for cat_idx, category in enumerate(categories):
                plt.bar(
                    alg_pos + cat_idx * bar_width,
                    alg_data[alg][category]['means'][size_idx],
                    width=bar_width,
                    color=color,
                    edgecolor='black',
                    hatch=hatches[cat_idx],
                    alpha=0.8,
                    yerr=alg_data[alg][category]['stds'][size_idx],
                    error_kw={'capsize': 3}
                )

    # Create custom x-axis labels
    plt.xticks(x_base, sizes)
    plt.xlabel("Number of train targets")
    plt.ylabel(metric_name)
    plt.title(title)
    plt.grid(True, axis='y')

    ax = plt.gca()
    from matplotlib.ticker import MultipleLocator
    ax.yaxis.set_major_locator(MultipleLocator(0.05))

    legend_elements = [
        *[Patch(facecolor=colors[i], edgecolor='black', label=alg)
          for i, alg in enumerate(algorithms)],

        Patch(facecolor='white', edgecolor='black',
              hatch=hatches[0], label='Random'),
        Patch(facecolor='white', edgecolor='black',
              hatch=hatches[1], label='Sorted Sample')
    ]
    if legend:
        plt.legend(handles=legend_elements, loc='upper left')

    plt.tight_layout()
    plt.savefig(f"out/order_{env}_{metric}_{split}.pdf", dpi=300, bbox_inches='tight')
    plt.close()

def load_pickle(filename):
    with open(os.path.join("bin", filename), "rb") as handle:
        return pickle.load(handle)


def normalize_discrete_names(data):
    return {
        algorithm if algorithm == "AD" else "IC-" + algorithm: scores
        for algorithm, scores in data.items()
    }


def average_env(data, env):
    scores = {algorithm: [] for algorithm in data}
    for algorithm, datasets in data.items():
        for dataset, values in datasets.items():
            normalized_name = (
                dataset.replace("goals_", "")
                .replace("data_", "")
                .replace("_histories", "")
                .replace("_", "-")
                .replace("k2d", "K2D9")
                .replace("DR-", "DR9-")
            )
            if env in normalized_name:
                scores[algorithm].extend(values)
    return {algorithm: np.mean(values) for algorithm, values in scores.items()}


def plot_avg_perfs(data, methods, title, save_path, legend_font_size=20):
    sns.set(style="whitegrid", font_scale=2.0)
    environments = list(data)
    bar_width = 0.15
    spacing = 0.02
    x = np.arange(len(environments))

    plt.figure(figsize=(15, 7))
    for index, method in enumerate(methods):
        offset = (index - (len(methods) - 1) / 2) * (bar_width + spacing)
        values = [data[environment][method] for environment in environments]
        plt.bar(x + offset, values, bar_width, label=method, color=dunno_colors[index])

    plt.ylabel("Average test NAUC over all datasets", fontsize=20)
    plt.title(title, fontsize=30)
    plt.xticks(x, environments, fontsize=20)
    for tick in plt.gca().get_xticklabels():
        if tick.get_text() == "Overall":
            tick.set_fontweight("bold")
    plt.legend(fontsize=legend_font_size, loc="upper left")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"out/{save_path}.pdf", dpi=300, bbox_inches="tight")
    plt.close()


def add_overall(scores, algorithms):
    scores["Overall"] = {
        algorithm: np.mean([environment[algorithm] for environment in scores.values()])
        for algorithm in algorithms
    }


def reproduce_overview(discrete_data, janus_data, continuous_data):
    discrete_algorithms = ["AD", "IC-DQN", "IC-CQL", "IC-IQL"]
    discrete_auc = extract_metric(discrete_data, "test", "auc")
    discrete_scores = {
        environment: average_env(discrete_auc, environment)
        for environment in ("DR9", "DR19", "K2D9", "K2D13")
    }
    discrete_scores["Janus"] = average_env(extract_metric(janus_data, "test", "auc"), "")
    discrete_scores["XLand-Minigrid"] = {
        "AD": 0.22,
        "IC-DQN": 0.42,
        "IC-CQL": 0.40,
        "IC-IQL": 0.46,
    }
    add_overall(discrete_scores, discrete_algorithms)
    plot_avg_perfs(
        discrete_scores,
        discrete_algorithms,
        "Discrete environments performance",
        "overall_discrete",
    )

    continuous_algorithms = ["AD", "IC-TD3", "IC-TD3+BC", "IC-IQL"]
    continuous_auc = extract_metric(continuous_data, "test", "auc")
    continuous_scores = {
        environment: average_env(continuous_auc, environment)
        for environment in ("HCV", "ANT", "HPP", "WLP")
    }
    add_overall(continuous_scores, continuous_algorithms)
    plot_avg_perfs(
        continuous_scores,
        continuous_algorithms,
        "Continuous environments performance",
        "overall_cont",
        legend_font_size=17,
    )


def reproduce_janus(janus_data):
    algorithms = ["AD", "IC-DQN", "IC-CQL", "IC-IQL"]
    plot_janus(
        janus_data,
        algorithms,
        "test",
        "Janus complete datasets test performance",
        "full",
        save_suffix="janus_",
    )


def reproduce_discrete(data):
    algorithms = ["AD", "IC-DQN", "IC-CQL", "IC-IQL"]
    plot_metrics(data, algorithms, "test", "auc", "Test NAUC")
    plot_metrics(data, algorithms, "train", "auc", "Train NAUC")
    plot_metrics(data, algorithms, "test", "mean_return", "Test final mean return", max_val=2)
    plot_metrics(data, algorithms, "train", "mean_return", "Train final mean return", max_val=2)
    for dataset_filter in ("early", "mid", "late", "full"):
        plot_metrics(
            data,
            algorithms,
            "test",
            "auc",
            f"Test NAUC, {dataset_filter} datasets",
            dataset_filter=dataset_filter,
        )
        get_table(data, algorithms, "test", "auc", dataset_filter=dataset_filter)
    plot_quadrangle(data, algorithms, "test", "All datasets test performance")
    plot_quadrangle(data, algorithms, "train", "All datasets train performance")
    coverage_plots(data, algorithms, "test", "auc", "k2d", "K2D9 coverage", "NAUC", legend=False)
    coverage_plots(data, algorithms, "test", "auc", "K2D13", "K2D13 coverage", "NAUC", legend=False)
    coverage_plots(data, algorithms, "test", "auc", "DR", "DR9 coverage", "NAUC")
    coverage_plots(data, algorithms, "test", "auc", "DR19", "DR19 coverage", "NAUC", legend=False)


def reproduce_continuous(data):
    algorithms = ["AD", "IC-TD3", "IC-TD3+BC", "IC-IQL"]
    for dataset_filter in ("early", "mid", "late", "full"):
        plot_metrics(
            data,
            algorithms,
            "test",
            "auc",
            f"Test NAUC, continuous {dataset_filter} datasets",
            dataset_filter=dataset_filter,
            suffix="cont",
            max_val=1.2,
        )
        get_table(
            data,
            algorithms,
            "test",
            "auc",
            dataset_filter=dataset_filter,
            save_suffix="cont",
        )
    plot_quadrangle(
        data,
        algorithms,
        "test",
        "All continuous datasets test performance",
        save_suffix="cont",
        metrics=["NAUC", "Return after 4 episodes", "Return after 2 episodes", "Return after 1 episode"],
    )


def reproduce_order(discrete_data, order_data):
    algorithms = ["AD", "IC-DQN", "IC-CQL", "IC-IQL"]
    orders_plot(order_data, algorithms, "test", "auc", "DR19", "DR19 data ordering", "NAUC")
    orders_plot(
        order_data,
        algorithms,
        "test",
        "auc",
        "K2D13",
        "K2D13 data ordering",
        "NAUC",
        legend=False,
    )
    get_table(order_data, algorithms, "test", "auc", save_suffix="order")


def main():
    parser = argparse.ArgumentParser(description="Reproduce paper plots and tables.")
    parser.add_argument(
        "--suite",
        choices=("overview", "janus", "discrete", "continuous", "order", "all"),
        default="overview",
    )
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    discrete_data = normalize_discrete_names(load_pickle("scores.pickle"))
    janus_data = load_pickle("janus_scores.pickle")
    continuous_data = load_pickle("cont_scores.pickle")

    if args.suite in ("overview", "all"):
        reproduce_overview(discrete_data, janus_data, continuous_data)
    if args.suite in ("janus", "all"):
        reproduce_janus(janus_data)
    if args.suite in ("discrete", "all"):
        reproduce_discrete(discrete_data)
    if args.suite in ("continuous", "all"):
        reproduce_continuous(continuous_data)
    if args.suite in ("order", "all"):
        reproduce_order(discrete_data, load_pickle("order_scores.pickle"))


if __name__ == "__main__":
    main()
