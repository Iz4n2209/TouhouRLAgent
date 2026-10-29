import numpy as np
import gymnasium as gym
from gymnasium import spaces
from game import Game, WIDTH, HEIGHT

N_BALAS_OBS = 10      # nº de balas más cercanas que "ve" el agente
MAX_PASOS = 3600      # 60 segundos a 60 FPS


class TouhouEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        self.game = Game()
        self.render_mode = render_mode

        # Establece cuantas acciones puede tomar el agente (0-8)
        # Se corresponde con las salidas de la red neuronal (9 neuronas)
        self.action_space = spaces.Discrete(9)

        # Este metodo define el espacio de observación del agente 
        # shape es igual al numero de observaciones que tendrá nuestro agente
        # 2: la posicion en x e y de la jugadora
        # N_BALAS_OBS * 4: para cada bala, dx, dy, vx, vy
        # Se corresponde con las entradas de la red neuronal (2 + N_BALAS_OBS * 4 neuronas)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2 + N_BALAS_OBS * 4,), dtype=np.float32 
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset()
        self.pasos = 0
        return self._obs(), {}

    def step(self, accion):
        terminated = self.game.step(accion)
        self.pasos += 1

        recompensa = 0.01                  # por sobrevivir un paso
        # TODO: si está a menos de 30 px de cualquier pared, resta 0.005
        #       (hint: compare self.game.player_position[0] and [1] with 0, WIDTH, and HEIGHT)

        if terminated:
            recompensa = -1.0
        truncated = self.pasos >= MAX_PASOS

        return self._obs(), recompensa, terminated, truncated, {}

    def _obs(self):
        obs = np.zeros(2 + N_BALAS_OBS * 4, dtype=np.float32)   # todo a cero por defecto

        obs[0] = self.game.player_position[0] / WIDTH * 2 - 1  # normalized player X
        obs[1] = self.game.player_position[1] / HEIGHT * 2 - 1  # normalized player Y

        if len(self.game.bullet_positions) > 0:
            relative_positions = self.game.bullet_positions - self.game.player_position
            distances = np.linalg.norm(relative_positions, axis=1)
            indices = np.argsort(distances)[:N_BALAS_OBS]
            for i, j in enumerate(indices):
                base = 2 + i * 4
                obs[base:base + 2] = np.clip(
                    relative_positions[j] / np.array([WIDTH, HEIGHT]), -1, 1
                )  # normalized dx, dy of bullet j
                obs[base + 2:base + 4] = self.game.bullet_velocities[j] / 5  # velocity divided by 5
        return obs

    def render(self):
        self.game.render()

if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env
    env = TouhouEnv()
    check_env(env)
    print("Entorno válido")

    # Una partida con acciones aleatorias
    obs, _ = env.reset()
    total = 0
    terminated = truncated = False
    while not (terminated or truncated):
        obs, rec, terminated, truncated, _ = env.step(env.action_space.sample())
        total += rec
    print("Pasos:", env.pasos, "| Recompensa total:", round(total, 2))