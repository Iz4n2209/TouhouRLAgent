import numpy as np
import gymnasium as gym
from gymnasium import spaces
from game import Game, WIDTH, HEIGHT

N_OBSERVED_BULLETS = 10  # Number of closest bullets observed by the agent
MAX_STEPS = 3600  # 60 seconds at 60 FPS


class TouhouEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        self.game = Game()
        self.render_mode = render_mode

        # Set the actions available to the agent (0-8).
        # These correspond to the neural network outputs (9 neurons).
        self.action_space = spaces.Discrete(9)

        # Define the agent's observation space.
        # The shape is the number of observations available to the agent:
        # 2 for the player's x and y position
        # N_OBSERVED_BULLETS * 4 for each bullet's dx, dy, vx, and vy
        # These correspond to the neural network inputs (2 + N_OBSERVED_BULLETS * 4 neurons).
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2 + N_OBSERVED_BULLETS * 4,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset()
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        terminated = self.game.step(action)
        self.steps += 1

        reward = 0.01  # Reward for surviving one step
        # TODO: subtract 0.005 if within 30 px of any wall
        #       (hint: compare self.game.player_position[0] and [1] with 0, WIDTH, and HEIGHT)

        if terminated:
            reward = -1.0
        truncated = self.steps >= MAX_STEPS

        return self._obs(), reward, terminated, truncated, {}

    def _obs(self):
        observation = np.zeros(
            2 + N_OBSERVED_BULLETS * 4, dtype=np.float32
        )  # All zeros by default

        observation[0] = self.game.player_position[0] / WIDTH * 2 - 1  # Normalized player X
        observation[1] = self.game.player_position[1] / HEIGHT * 2 - 1  # Normalized player Y

        if len(self.game.bullet_positions) > 0:
            relative_positions = self.game.bullet_positions - self.game.player_position
            distances = np.linalg.norm(relative_positions, axis=1)
            indices = np.argsort(distances)[:N_OBSERVED_BULLETS]
            for i, j in enumerate(indices):
                base = 2 + i * 4
                observation[base:base + 2] = np.clip(
                    relative_positions[j] / np.array([WIDTH, HEIGHT]), -1, 1
                )  # normalized dx, dy of bullet j
                observation[base + 2:base + 4] = (
                    self.game.bullet_velocities[j] / 5
                )  # Velocity divided by 5
        return observation

    def render(self):
        self.game.render()

if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env
    environment = TouhouEnv()
    check_env(environment)
    print("Entorno válido")

    # Run an episode with random actions.
    observation, _ = environment.reset()
    total = 0
    terminated = truncated = False
    while not (terminated or truncated):
        observation, reward, terminated, truncated, _ = environment.step(
            environment.action_space.sample()
        )
        total += reward
    print("Pasos:", environment.steps, "| Recompensa total:", round(total, 2))