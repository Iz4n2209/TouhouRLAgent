# Touhou RL Agent

A **reinforcement learning** agent that learns to dodge bullets in a *bullet hell* minigame (inspired by the Touhou series), implemented from scratch with `pygame`, `Gymnasium` and `Stable-Baselines3` (PPO).

> ## ⚠️ Project status: on hold
> This project has **barely started** and is on **hiatus due to lack of time**. What exists is a first working foundation (simulator, environment, training and evaluation) and a few initial experiments, not a finished agent. I may pick it back up in the future, but it is not under active development right now.

## What exists right now

- **Custom simulator** ([`game.py`](game.py)): a 400×500 px field where a fixed enemy fires a bullet every 8 steps toward the player's current position, with a random speed between 2 and 4 px/step. The player has a hitbox of radius 3 and the bullets have a radius of 5. If a bullet hits the player, the episode ends.
- **Gymnasium environment** ([`environment.py`](environment.py)): `TouhouEnv`, compatible with `Stable-Baselines3` (validated with `check_env`).
  - **Actions (9, discrete):** stay still, 4 directions and 4 diagonals (normalized).
  - **Observation:** the player's normalized position (2 values) and, for the `N` nearest bullets, their relative position and velocity (4 values per bullet). With `N = 20` that is 82 inputs.
  - **Reward:** +0.01 for each step survived and −1 when hit.
  - **Maximum duration:** 3600 steps (60 s at 60 FPS).
- **Training** ([`train.py`](train.py)): PPO with `MlpPolicy`, 500,000 steps, `ent_coef=0.01`, on CPU. It saves a *checkpoint* every 50,000 steps and refuses to overwrite an existing `history/` folder.
- **Evaluation** ([`evaluation.py`](evaluation.py)): plays 300 episodes with a deterministic policy and records the results in `history/<version>/results.csv`.
- **Visualization** ([`play.py`](play.py)): opens a `pygame` window and lets the trained agent play.
- **Experiment history** (`history/`): the trained models and their results.

## Preliminary results

Two agent configurations were tested, each with 3 seeds (500,000 training steps and 300 evaluation episodes per model). The metric is mean survival in steps (60 steps = 1 second).

| Version | Bullets observed | Seed 42 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| `v1_base` | 10 *(inferred from the size of the saved observation, 42 values)* | 546.6 | 761.9 | 674.1 | ≈ 661 |
| `v2_20_Bullets` | 20 | 370.6 | 857.8 | 854.4 | ≈ 694 |

What can (and cannot) be concluded:

- **No model reaches the end of the episode** (3600 steps): the best one averages about 860 steps (≈ 14 s) and the maximum observed in a single episode is 1219 steps.
- **Variance across seeds is very high** (e.g. `v2` with seed 42 gets 371 versus ≈ 855 with the other two), so with only 3 seeds it **cannot be claimed** that observing 20 bullets improves on observing 10. Repeating with more seeds would be needed.
- The results are a first contact, not a benchmark.

The results for each model are in `history/<version>/results.csv`.

## Structure

```
.
├── game.py          # Simulator (pygame + numpy)
├── environment.py   # Gymnasium environment (TouhouEnv)
├── train.py         # Training with PPO
├── evaluation.py    # Evaluation and results logging
├── play.py          # Agent visualization
├── requirements.txt
└── history/         # Trained models and results per version
    ├── v1_base/  v1_base_s1/  v1_base_s2/
    └── v2_20_Bullets/  v2_20_Bullets_s1/  v2_20_Bullets_s2/
```

## How to run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> `requirements.txt` pins `torch==2.12.1+cu130` (a CUDA build). If you don't have that build, install PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) or adjust that line. Training and evaluation use `device="cpu"`, so a GPU is not required.

```bash
python game.py          # game demo with a random agent
python environment.py   # checks the environment and plays a random episode
python train.py         # trains a new model
python evaluation.py    # evaluates a saved model
python play.py          # watch a saved model play
```

The `train.py`, `evaluation.py` and `play.py` scripts have a `VERSION` constant at the top that you need to change to choose which `history/` folder to use or create. In `train.py` it also serves to avoid overwriting previous training runs.

The models were trained on Windows 11 with Python 3.12, Stable-Baselines3 2.9.2 and PyTorch 2.12.

## To do / ideas

Things left undone:

- Implement the penalty for being close to the walls (there is a `TODO` in `environment.py`).
- Repeat the experiments with more seeds to draw reliable conclusions.
- Try other reward functions, larger networks or longer training runs.
- More varied bullet patterns (multiple enemies, bursts, bullets that don't aim at the player).
- An agent that uses the game image as input, instead of the hand-crafted observation.

## Notes

- This is a custom simulator **inspired by** Touhou. It uses no code or assets from the series and does not interact with the original games.
- `.gitignore` excludes `checkpoints/`, `envs/` and `juego.py`.
