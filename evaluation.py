import csv
import os
from datetime import datetime

import numpy as np
from stable_baselines3 import PPO
from environment import TouhouEnv

VERSION = "v2_20_Bullets_s1"  # change for every evaluation run
NOTE = "Observe 20 Bullets"                        # what changed in this version
N_EPISODES = 300

RUN_DIRECTORY = os.path.join("history", VERSION)
MODEL_PATH = os.path.join(RUN_DIRECTORY, "model")
# To evaluate a checkpoint instead, use for example:
# MODEL_PATH = os.path.join(RUN_DIRECTORY, "checkpoints", "step_300000_steps")

environment = TouhouEnv()
model = PPO.load(MODEL_PATH, device="cpu")

episode_lengths = []
for _ in range(N_EPISODES):
    observation, _ = environment.reset()
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, _ = environment.step(int(action))
    episode_lengths.append(environment.steps)

episode_lengths = np.array(episode_lengths)

print(f"Episodes played:   {N_EPISODES}")
print(f"Mean survival:     {episode_lengths.mean():.1f} steps ({episode_lengths.mean() / 60:.1f} s)")
print(f"Median:            {np.median(episode_lengths):.0f} steps")
print(f"Minimum:           {episode_lengths.min()} steps")
print(f"Maximum:           {episode_lengths.max()} steps")
print(f"Reach the end:     {(episode_lengths >= 3600).sum()} of {N_EPISODES}")

# --- Save results ---
RESULTS_FILE = os.path.join(RUN_DIRECTORY, "results.csv")

row = {
    "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "model": os.path.basename(MODEL_PATH),
    "note": NOTE,
    "episodes": N_EPISODES,
    "mean": round(float(episode_lengths.mean()), 1),
    "median": int(np.median(episode_lengths)),
    "min": int(episode_lengths.min()),
    "max": int(episode_lengths.max()),
    "reached_end": int((episode_lengths >= 3600).sum()),
}

file_exists = os.path.exists(RESULTS_FILE)
with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as results_file:
    writer = csv.DictWriter(results_file, fieldnames=row.keys())
    if not file_exists:
        writer.writeheader()
    writer.writerow(row)

print(f"Results saved in {RESULTS_FILE}")