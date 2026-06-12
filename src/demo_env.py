import gymnasium as gym
import numpy as np
from gymnasium import spaces


class GridNavigationEnv(gym.Env):
    """Small public demo environment for continuous-control PPO experiments.

    The original course-specific MuJoCo navigation level files are intentionally
    not included in this repository. This lightweight environment keeps the same
    observation shape used by the PPO agent: a local map and a robot pose vector.
    """

    metadata = {"render_modes": []}

    def __init__(self, map_size=24, max_steps=200):
        super().__init__()
        self.map_size = map_size
        self.max_steps = max_steps

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "robot_pose": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
                "map": spaces.Box(low=0, high=255, shape=(map_size, map_size), dtype=np.uint8),
            }
        )

        self.np_random = None
        self.position = np.zeros(2, dtype=np.float32)
        self.heading = 0.0
        self.goal = np.array([8.0, 0.0], dtype=np.float32)
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.position = np.array([0.0, self.np_random.uniform(-1.0, 1.0)], dtype=np.float32)
        self.heading = float(self.np_random.uniform(-0.2, 0.2))
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        speed = float(action[0]) * 0.15
        turn = float(action[1]) * 0.15

        old_distance = np.linalg.norm(self.goal - self.position)
        self.heading += turn
        direction = np.array([np.cos(self.heading), np.sin(self.heading)], dtype=np.float32)
        self.position += direction * speed
        self.steps += 1

        new_distance = np.linalg.norm(self.goal - self.position)
        progress_reward = old_distance - new_distance
        lane_penalty = -0.02 * abs(float(self.position[1]))
        action_penalty = -0.001 * float(np.square(action).sum())
        reward = 10.0 * progress_reward + lane_penalty + action_penalty

        reached_goal = new_distance < 0.35
        out_of_bounds = abs(float(self.position[1])) > 3.0
        truncated = self.steps >= self.max_steps
        terminated = reached_goal or out_of_bounds

        if reached_goal:
            reward += 10.0
        if out_of_bounds:
            reward -= 10.0

        return self._get_obs(), float(reward), terminated, truncated, {}

    def _get_obs(self):
        local_map = np.zeros((self.map_size, self.map_size), dtype=np.uint8)
        center = self.map_size // 2

        lane_half_width = 4
        local_map[:, : center - lane_half_width] = 2
        local_map[:, center + lane_half_width :] = 2

        goal_delta = self.goal - self.position
        goal_x = int(np.clip(center + goal_delta[0], 0, self.map_size - 1))
        goal_y = int(np.clip(center + goal_delta[1], 0, self.map_size - 1))
        local_map[goal_x, goal_y] = 1

        pose = np.array([self.position[0], self.position[1], self.heading], dtype=np.float32)
        return {"robot_pose": pose, "map": local_map}

    def render(self):
        return None

    def close(self):
        return None
