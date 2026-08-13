import glob
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pyrallis


@dataclass
class Config:
    full_dataset: str = "trajectories"


def load_learning_histories_with_name(path: str):
    files = sorted(glob.glob(f"{path}/*.npz"))

    learning_histories = []
    for filename in files:
        with np.load(filename, allow_pickle=True) as f:
            learning_histories.append(({
                "states": f["states"],
                "actions": f["actions"],
                "rewards": f["rewards"],
                "dones": f["dones"],
                "goal": f["goal"],
                "returns": f["returns"],
            }, filename))

    return learning_histories


def split_to_episodes(learning_history):
    trajectories = []

    traj_data = defaultdict(list)
    n_episode = 0
    for step in range(len(learning_history["dones"])):
        # append data
        traj_data["states"].append(learning_history["states"][step])
        traj_data["actions"].append(learning_history["actions"][step])
        traj_data["dones"].append(learning_history["dones"][step])
        traj_data["rewards"].append(learning_history["rewards"][step])

        if learning_history["dones"][step]:
            trajectories.append({k: np.array(v) for k, v in traj_data.items()} |
                                {"returns": learning_history["returns"][n_episode]})
            traj_data = defaultdict(list)
            n_episode += 1

    return trajectories, learning_history["goal"]


def flatten(trajectories, goal):
    return {
        "states": np.concatenate([traj["states"] for traj in trajectories]),
        "actions": np.concatenate([traj["actions"] for traj in trajectories]),
        "rewards": np.concatenate([traj["rewards"] for traj in trajectories]),
        "returns": np.concatenate([traj["returns"] for traj in trajectories]),
        "dones": np.concatenate([traj["dones"] for traj in trajectories]),
        "goal":  goal
    }


def dump_trajectories(savedir: str, name: str, trajectories, states_dim=1, actions_dim=1):
    np.savez(
        os.path.join(savedir, name),
        states=np.array(trajectories["states"], dtype=float).reshape(-1, states_dim),
        actions=np.array(trajectories["actions"]).reshape(-1, actions_dim),
        rewards=np.array(trajectories["rewards"], dtype=float).reshape(-1, 1),
        dones=np.int32(trajectories["dones"]).reshape(-1, 1),
        goal=np.array(trajectories['goal']),
        returns=np.array(trajectories["returns"], dtype=float).reshape(-1, 1),
    )


@pyrallis.wrap()
def build_datasets(config: Config):
    histories = load_learning_histories_with_name(config.full_dataset)
    if not histories:
        raise FileNotFoundError(f"No .npz learning histories found in {config.full_dataset}")

    early_dir = config.full_dataset + "_early"
    mid_dir = config.full_dataset + "_mid"
    late_dir = config.full_dataset + "_late"
    for directory in (early_dir, mid_dir, late_dir):
        os.makedirs(directory, exist_ok=True)

    for learning_history, path in histories:
        name = os.path.basename(path)

        trajectories, goal = split_to_episodes(learning_history)
        if len(trajectories) < 3:
            raise ValueError(f"Expected at least three complete episodes in {path}")
        num_episodes = len(trajectories)
        num_episodes_div3 = num_episodes // 3

        early = flatten(trajectories[:num_episodes_div3], goal)

        states_dim = 1
        actions_dim = 1
        if len(trajectories[0]['states'].shape) > 1:
            states_dim = trajectories[0]['states'].shape[-1]
        if len(trajectories[0]['actions'].shape) > 1:
            actions_dim = trajectories[0]['actions'].shape[-1]

        mid = flatten(trajectories[num_episodes_div3 : 2 * num_episodes_div3], goal)
        late = flatten(trajectories[-num_episodes_div3:], goal)
        dump_trajectories(early_dir, name, early, states_dim, actions_dim)
        dump_trajectories(mid_dir, name, mid, states_dim, actions_dim)
        dump_trajectories(late_dir, name, late, states_dim, actions_dim)

if __name__ == "__main__":
    build_datasets()
