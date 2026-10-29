import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from environment import TouhouEnv

VERSION = "v2_20_Bullets"                  # change for every training run
RUN_DIRECTORY = os.path.join("history", VERSION)

if os.path.exists(RUN_DIRECTORY):
    raise SystemExit(f"'{RUN_DIRECTORY}' already exists. Change VERSION to avoid overwriting.")
os.makedirs(RUN_DIRECTORY)

SEED = 42
environment = TouhouEnv()
model = PPO("MlpPolicy", environment, ent_coef=0.01, device="cpu", seed=SEED, verbose=1)

checkpoint = CheckpointCallback(
    save_freq=50_000,
    save_path=os.path.join(RUN_DIRECTORY, "checkpoints"),
    name_prefix="step",
)

model.learn(total_timesteps=500_000, callback=checkpoint)
model.save(os.path.join(RUN_DIRECTORY, "model"))
print(f"Saved in {RUN_DIRECTORY}")