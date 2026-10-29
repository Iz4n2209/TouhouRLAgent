import os
from stable_baselines3 import PPO
from environment import TouhouEnv

VERSION = "v2_20_Bullets_s1"  # change for every evaluation run
RUN_DIRECTORY = os.path.join("history", VERSION)

environment = TouhouEnv()
model = PPO.load(os.path.join(RUN_DIRECTORY, "model"), device="cpu")

observation, _ = environment.reset()
while True:
    environment.render()
    action, _ = model.predict(observation, deterministic=True)
    observation, reward, terminated, truncated, _ = environment.step(int(action))
    if terminated or truncated:
        observation, _ = environment.reset()