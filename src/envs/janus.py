import random
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.utils.misc import set_seed

class QJanus(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(
        self, size=9, goal_pos=None, render_mode=None, terminate_on_goal=False,
    ):
        self.size = size
        self.observation_space = spaces.Tuple(
            (spaces.Discrete(2), spaces.Discrete(self.size**2))
        )
        self.action_space = spaces.Discrete(5)
        if random.randint(0, 1) == 0:

            self.action_to_direction = {
                0: np.array((0, 0), dtype=np.float32),  # noop
                1: np.array((-1, 0), dtype=np.float32),  # up
                2: np.array((0, 1), dtype=np.float32),  # right
                3: np.array((1, 0), dtype=np.float32),  # down
                4: np.array((0, -1), dtype=np.float32),  # left
            }
        else:

            self.action_to_direction = {
                0: np.array((0, 0), dtype=np.float32),  # noop
                1: np.array((1, 0), dtype=np.float32),  # down
                2: np.array((0, -1), dtype=np.float32),  # left
                3: np.array((-1, 0), dtype=np.float32),  # up
                4: np.array((0, 1), dtype=np.float32),  # right
            }

        self.center_pos = (self.size // 2, self.size // 2)
        if goal_pos is not None:
            self.goal_pos = np.asarray(goal_pos)
            assert self.goal_pos.ndim == 1
        else:
            self.goal_pos = self.generate_goal_pos()

        self.terminate_on_goal = terminate_on_goal
        self.render_mode = render_mode

    def generate_goal_pos(self):
        return self.np_random.integers(0, self.size, size=2)

    def pos_to_state(self, pos):
        return int(pos[0] * self.size + pos[1])

    def state_to_pos(self, state):
        return np.array(divmod(state, self.size))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.agent_pos = np.array(self.center_pos, dtype=np.float32)

        return (0, self.pos_to_state(self.agent_pos)), {}

    def step(self, action):
        self.agent_pos = np.clip(
            self.agent_pos + self.action_to_direction[action], 0, self.size - 1
        )

        reward = 1.0 if np.array_equal(self.agent_pos, self.goal_pos) else 0.0
        terminated = True if reward and self.terminate_on_goal else False

        return (0, self.pos_to_state(self.agent_pos)), reward, terminated, False, {}

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            # Create a grid representing the dark room
            grid = np.full(
                (self.size, self.size, 3), fill_value=(255, 255, 255), dtype=np.uint8
            )
            grid[self.goal_pos[0], self.goal_pos[1]] = (255, 0, 0)
            grid[int(self.agent_pos[0]), int(self.agent_pos[1])] = (0, 255, 0)
            return grid

class QJanusDual(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 1}

    def __init__(
        self, size=9, goal_pos=None, render_mode=None, terminate_on_goal=False,
    ):
        self.size = size
        self.observation_space = spaces.Tuple(
            (spaces.Discrete(2), spaces.Discrete(self.size**2))
        )
        self.action_space = spaces.Discrete(5)
        self.action_to_direction_default = {
            0: np.array((0, 0), dtype=np.float32),  # noop
            1: np.array((-1, 0), dtype=np.float32),  # up
            2: np.array((0, 1), dtype=np.float32),  # right
            3: np.array((1, 0), dtype=np.float32),  # down
            4: np.array((0, -1), dtype=np.float32),  # left
        }
        self.action_to_direction_inverted = {
            0: np.array((0, 0), dtype=np.float32),  # noop
            1: np.array((1, 0), dtype=np.float32),  # down
            2: np.array((0, -1), dtype=np.float32),  # left
            3: np.array((-1, 0), dtype=np.float32),  # up
            4: np.array((0, 1), dtype=np.float32),  # right
        }

        self.center_pos = (self.size // 2, self.size // 2)
        if goal_pos is not None:
            self.goal_pos = np.asarray(goal_pos)
            assert self.goal_pos.ndim == 1
        else:
            self.goal_pos = self.generate_goal_pos()

        self.terminate_on_goal = terminate_on_goal
        self.render_mode = render_mode

    def generate_goal_pos(self):
        return self.np_random.integers(0, self.size, size=2)

    def pos_to_state(self, pos):
        return int(pos[0] * self.size + pos[1])

    def state_to_pos(self, state):
        return np.array(divmod(state, self.size))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.agent_pos = np.array(self.center_pos, dtype=np.float32)

        return (0, self.pos_to_state(self.agent_pos)), {}

    def step(self, action):
        if self.pos_to_state(self.agent_pos) <= self.pos_to_state(self.center_pos):
            action_mapping = self.action_to_direction_default
        else:
            action_mapping = self.action_to_direction_inverted

        self.agent_pos = np.clip(
            self.agent_pos + action_mapping[action], 0, self.size - 1
        )

        reward = 1.0 if np.array_equal(self.agent_pos, self.goal_pos) else 0.0
        terminated = True if reward and self.terminate_on_goal else False

        return (0, self.pos_to_state(self.agent_pos)), reward, terminated, False, {}

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            # Create a grid representing the dark room
            grid = np.full(
                (self.size, self.size, 3), fill_value=(255, 255, 255), dtype=np.uint8
            )
            grid[self.goal_pos[0], self.goal_pos[1]] = (255, 0, 0)
            grid[int(self.agent_pos[0]), int(self.agent_pos[1])] = (0, 255, 0)
            return grid


class Janus(QJanus):
    def __init__(
        self, size=9, goal_pos=None, render_mode=None, terminate_on_goal=False, dynamic_type=None,
    ):
        super().__init__(size, goal_pos, render_mode, terminate_on_goal)
        self.observation_space = spaces.Discrete(self.size**2)
        self.action_to_direction_default = {
            0: np.array((0, 0), dtype=np.float32),  # noop
            1: np.array((-1, 0), dtype=np.float32),  # up
            2: np.array((0, 1), dtype=np.float32),  # right
            3: np.array((1, 0), dtype=np.float32),  # down
            4: np.array((0, -1), dtype=np.float32),  # left
        }
        self.action_to_direction_inverted = {
            0: np.array((0, 0), dtype=np.float32),  # noop
            1: np.array((1, 0), dtype=np.float32),  # down
            2: np.array((0, -1), dtype=np.float32),  # left
            3: np.array((-1, 0), dtype=np.float32),  # up
            4: np.array((0, 1), dtype=np.float32),  # right
        }
        self.dynamic_type = dynamic_type
        if dynamic_type is not None:
            if dynamic_type == "default":
                self.action_to_direction_inverted = self.action_to_direction_default
            else:
                self.action_to_direction_default = self.action_to_direction_inverted

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.agent_pos = np.array(self.center_pos, dtype=np.float32)

        return self.pos_to_state(self.agent_pos), {}

    def step(self, action):
        if self.pos_to_state(self.agent_pos) <= self.pos_to_state(self.center_pos):
            action_mapping = self.action_to_direction_default
        else:
            action_mapping = self.action_to_direction_inverted
        self.agent_pos = np.clip(
            self.agent_pos + action_mapping[action], 0, self.size - 1
        )

        reward = 1.0 if np.array_equal(self.agent_pos, self.goal_pos) else 0.0
        terminated = True if reward and self.terminate_on_goal else False

        return self.pos_to_state(self.agent_pos), reward, terminated, False, {}

    def is_first_dynamic(self, state: str):
        state = tuple(map(int, state[1:-1].split(',')))
        state = self.pos_to_state(state)

        return state <= self.pos_to_state(self.center_pos)

def train_test_goals_dr(grid_size, num_train_goals, seed):
    set_seed(seed)
    assert num_train_goals <= (grid_size**2 - 1)

    goals = np.mgrid[0:grid_size, 0:grid_size].reshape(2, -1).T

    goals = np.random.permutation(goals)

    train_goals = goals[:num_train_goals]
    test_goals = goals[num_train_goals:]
    return train_goals, test_goals
