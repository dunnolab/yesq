import random
import numpy as np

from gymnasium import Env
from gymnasium import spaces

from src.utils.misc import set_seed

def semi_circle_goal_sampler():
    r = 1.0
    angle = random.uniform(0, np.pi)

    goal = r * np.array((np.cos(angle), np.sin(angle)))
    return goal


class PointEnv(Env):
    """
    point robot on a 2-D plane with position control
    tasks (aka goals) are positions on the plane

     - tasks sampled from unit square
     - reward is L2 distance
    """

    def __init__(self, goal_pos=None):
        self.goal_sampler = semi_circle_goal_sampler

        self.reset_task(goal_pos)
        self.task_dim = 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(2,))
        # we convert the actions from [-1, 1] to [-0.1, 0.1] in the step() function
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,))

    def sample_task(self):
        goal = self.goal_sampler()
        return goal

    def set_task(self, task):
        self.goal = task

    def get_task(self):
        return self.goal

    def reset_task(self, task=None):
        if task is None:
            task = self.sample_task()
        self.set_task(task)
        return task

    def reset_model(self):
        self._state = np.zeros(2)
        return self._get_obs()

    def reset(self, seed=0, options=None):
        super().reset(seed=seed, options=options)
        return self.reset_model(), {}

    def pos_to_state(self, goal):
        return tuple(goal.tolist())

    def _get_obs(self):
        return np.copy(self._state)

    def step(self, action):

        action = np.clip(action, self.action_space.low, self.action_space.high)

        self._state = self._state + 0.1 * action
        reward = - np.linalg.norm(self._state - self.goal, ord=2)
        done = False
        ob = self._get_obs()
        info = {'task': self.get_task()}
        return ob, reward, done, done, info

class SparsePointEnv(PointEnv):
    """ Reward is L2 distance given only within goal radius """

    def __init__(self, goal_radius=0.2, goal_pos=None):
        super().__init__(goal_pos=goal_pos)
        self.goal_radius = goal_radius
        self.reset_task(goal_pos)

    def sparsify_rewards(self, r):
        ''' zero out rewards when outside the goal radius '''
        mask = (r >= -self.goal_radius).astype(np.float32)
        r = r * mask
        return r

    def reset_model(self):
        self._state = np.array([0, 0])
        return self._get_obs()

    def step(self, action):
        ob, reward, terminate, trunc, d = super().step(action)
        sparse_reward = self.sparsify_rewards(reward)
        # make sparse rewards positive
        if reward >= -self.goal_radius:
            sparse_reward += 1

        d.update({'sparse_reward': sparse_reward})
        d.update({'dense_reward': reward})
        return ob, sparse_reward, terminate, trunc, d


def train_test_goals_sc(num_test_goals, seed):
    num_train_goals = 1000
    set_seed(seed)
    train_goals = np.array([semi_circle_goal_sampler() for _ in range(num_train_goals)])
    set_seed(seed + 1)
    test_goals = np.array([semi_circle_goal_sampler() for _ in range(num_test_goals)])
    return train_goals, test_goals
