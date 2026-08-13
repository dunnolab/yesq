import glob
import random
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from torch.utils.data import Dataset


def load_learning_histories(path: str) -> List[Dict[str, Any]]:
    histories = []
    for filename in sorted(glob.glob(f"{path}/*.npz")):
        with np.load(filename, allow_pickle=True) as data:
            histories.append(
                {
                    "states": data["states"],
                    "actions": data["actions"],
                    "rewards": data["rewards"],
                    "dones": data["dones"],
                    "goal": data["goal"],
                    "returns": data["returns"],
                }
            )
    if not histories:
        raise FileNotFoundError(f"No .npz learning histories found in {path}")
    return histories


def split_to_episodes(learning_history):
    trajectories = []
    trajectory = defaultdict(list)
    episode_step = 0
    global_step = 0
    discounted_return = 0.0
    discount = 1.0

    for step in range(len(learning_history["dones"])):
        trajectory["states"].append(learning_history["states"][step])
        trajectory["actions"].append(learning_history["actions"][step])
        trajectory["rewards"].append(learning_history["rewards"][step])
        trajectory["dones"].append(learning_history["dones"][step])
        trajectory["steps"].append(episode_step)
        trajectory["global_steps"].append(global_step)
        discounted_return += learning_history["rewards"][step] * discount
        episode_step += 1
        global_step += 1
        discount *= 0.99

        if learning_history["dones"][step]:
            trajectory["return"] = discounted_return
            trajectories.append({key: np.array(value) for key, value in trajectory.items()})
            trajectory = defaultdict(list)
            episode_step = 0
            discounted_return = 0.0
            discount = 1.0

    return trajectories


def subsample_history(
    learning_history,
    subsample,
    random_order=False,
    sorted_order=False,
    keep_split=False,
):
    if subsample < 1:
        raise ValueError(f"subsample must be positive, got {subsample}")
    trajectories = split_to_episodes(learning_history)
    if not trajectories:
        raise ValueError("Learning history contains no complete episodes")
    order = list(range(len(trajectories)))
    if random_order:
        random.shuffle(order)
    if sorted_order:
        returns = np.array([trajectory["return"] for trajectory in trajectories]).reshape(-1)
        order = np.argsort(returns).tolist()
    selected = np.array(trajectories, dtype=object)[order][::subsample]

    history = {
        "states": np.concatenate([trajectory["states"] for trajectory in selected]),
        "actions": np.concatenate([trajectory["actions"] for trajectory in selected]),
        "rewards": np.concatenate([trajectory["rewards"] for trajectory in selected]),
        "dones": np.concatenate([trajectory["dones"] for trajectory in selected]),
        "steps": np.concatenate([trajectory["steps"] for trajectory in selected]),
        "global_steps": np.concatenate([trajectory["global_steps"] for trajectory in selected]),
        "goal": learning_history["goal"],
        "returns": np.concatenate([trajectory["return"] for trajectory in selected]),
    }
    if not keep_split:
        return history

    split_history = {
        key: [trajectory[key] for trajectory in selected]
        for key in (
            "states",
            "actions",
            "rewards",
            "dones",
            "steps",
            "global_steps",
            "return",
        )
    }
    split_history["returns"] = split_history.pop("return")
    return history, split_history


def flatten_except_first(array):
    flattened = array.reshape(array.shape[0], -1)
    return flattened.ravel() if flattened.shape[1] == 1 else flattened


class TuplesMapDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        seq_len: int = 60,
        subsample: int = 1,
        goal_dim: int = 4,
        uniform_sample: bool = False,
        random_order: bool = False,
        sorted_order: bool = False,
        sample_ordered: bool = False,
    ):
        self.seq_len = seq_len
        self.uniform_sample = uniform_sample
        self.sample_ordered = sample_ordered
        histories = load_learning_histories(data_path)
        print(f"Loaded {len(histories)} learning histories")

        if goal_dim is not None:
            goals = np.vstack([trajectory["goal"] for trajectory in histories])
            self.unique_goals = np.unique(goals.reshape(-1, goal_dim), axis=0)

        self.histories = []
        self.histories_split = []
        for history in histories:
            if sample_ordered:
                subsampled, split = subsample_history(
                    history,
                    subsample,
                    random_order=random_order,
                    sorted_order=sorted_order,
                    keep_split=True,
                )
                self.histories_split.append(split)
            else:
                subsampled = subsample_history(
                    history,
                    subsample,
                    random_order=random_order,
                    sorted_order=sorted_order,
                )
            self.histories.append(subsampled)

        self.slices = [
            (history_index, start_index)
            for history_index, history in enumerate(self.histories)
            for start_index in range(1, len(history["states"]) - self.seq_len)
        ]
        if not self.slices:
            raise ValueError(
                f"No sequences of length {self.seq_len} can be sampled from {data_path}"
            )

    def __len__(self):
        return len(self.slices)

    def _build_ordered_sample(self, history, num_episodes=20):
        sample_size = min(num_episodes, len(history["states"]))
        indices = np.random.choice(len(history["states"]), size=sample_size, replace=False)
        selected = {key: [history[key][index] for index in indices] for key in history}
        order = np.argsort(np.asarray(selected["returns"]).reshape(-1))
        selected = {
            key: np.concatenate([selected[key][index] for index in order])
            for key in selected
        }
        if selected["states"].shape[0] <= self.seq_len:
            return None, None
        start = np.random.randint(1, selected["states"].shape[0] - self.seq_len + 1)
        return selected, start

    def __getitem__(self, index):
        if self.uniform_sample:
            index = random.randint(0, len(self.slices) - 1)
        history_index, start = self.slices[index]
        history = self.histories[history_index]

        if self.sample_ordered:
            for _ in range(len(self.histories)):
                history, start = self._build_ordered_sample(self.histories_split[history_index])
                if history is not None:
                    break
                history_index = (history_index + 1) % len(self.histories)
            else:
                raise ValueError("No ordered history is long enough for the requested sequence")

        stop = start + self.seq_len
        states = flatten_except_first(history["states"][start:stop])
        steps = history["steps"][start:stop].flatten()
        prev_actions = flatten_except_first(history["actions"][start - 1 : stop - 1])
        prev_rewards = history["rewards"][start - 1 : stop - 1].flatten()
        prev_dones = history["dones"][start - 1 : stop - 1].flatten()
        target_actions = flatten_except_first(history["actions"][start:stop])
        rewards = history["rewards"][start:stop].flatten()
        dones = history["dones"][start:stop].flatten()

        assert states.shape[0] == prev_actions.shape[0] == prev_rewards.shape[0] == self.seq_len
        assert target_actions.shape[0] == self.seq_len
        return states, prev_actions, prev_rewards, prev_dones, target_actions, rewards, dones, steps
