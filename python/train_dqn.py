"""Trains a DQN agent. Run the game in Godot first and leave it open, then:

    python python/train_dqn.py --show                       on stage_1, and watch it improve
    python python/train_dqn.py                              the same, without stopping to show you
    python python/train_dqn.py --config rations --steps 600000
    python python/train_dqn.py --config rations --ration-reward 0.3     food is worth more
    python python/train_dqn.py --config hunger_no_zombies --steps 400000   eat or starve
    python python/train_dqn.py --config rations_smell --epsilon-start 0.3 \
        --start-from python/runs/food_only_150k/model.pt    go on from an earlier agent
    python python/train_dqn.py --n-steps 5                  pass rewards back faster
    python python/train_dqn.py --seed 1                     another training run

Everything is saved in python/runs/<name>/:

    settings.json    exactly what was run
    log.csv          the numbers behind the plot
    plot.png         how training went
    model.pt         the best network so far

Then test it:  python python/evaluate.py hide python/runs/<name>/model.pt

All commands and common errors: README.md
"""

import argparse
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dqn import DQNAgent, Settings, best_action
from my_agents import Flee, Forage
from plot_training import plot_training
from town_gym import VALIDATION_TOWNS, TownGym

RUNS = Path(__file__).parent / "runs"
VALIDATION_NIGHTS = 100
CHECKS_PER_SHOW = 4  # with --show, play a night slowly after this many checks


def validate(env, choose_action):
    """Plays the validation towns without exploring or learning.

    Returns (average reward, share of nights survived, average rations collected).
    """
    total_reward, survived, rations = 0.0, 0, 0
    for number in VALIDATION_TOWNS[:VALIDATION_NIGHTS]:
        observation, _ = env.reset(options={"town": number})
        done = False
        while not done:
            observation, reward, done, _, _ = env.step(choose_action(observation))
            total_reward += reward
        survived += env.town.survivors[0].is_alive
        rations += env.town.survivors[0].rations
    return tuple(total / VALIDATION_NIGHTS for total in (total_reward, survived, rations))


def show_night(env, choose_action):
    """Plays one night slowly in the game window. Always the same town, so you can
    compare how the agent handles it now with how it did before."""
    print("          watch the game window: this is how it plays now", flush=True)
    env.set_watch(True)
    observation, _ = env.reset(options={"town": VALIDATION_TOWNS[0]})
    done = False
    while not done:
        observation, _, done, _, _ = env.step(choose_action(observation))
    env.set_watch(False)


def measure_script(env, script):
    """Scores a scripted agent in the same way. Scripts look at the town itself."""
    return validate(env, lambda _: script.act(env.town, env.town.survivors[0]))


def train(env, agent, total_steps, steps_per_check, seed, folder, show):
    """THE TRAINING LOOP. Returns one row of numbers per check."""
    rows, updates, nights = [], [], []
    best_reward = -float("inf")
    started = time.time()

    def choose_best(observation):
        return best_action(agent.network, observation)

    if show:
        show_night(env, choose_best)
    observation, _ = env.reset(seed=seed)
    night_reward = 0.0
    next_check = steps_per_check
    while agent.steps < total_steps:
        action = agent.act(observation)
        next_observation, reward, terminated, _, _ = env.step(action)
        update = agent.learn(observation, action, reward, next_observation, terminated)
        observation = next_observation
        night_reward += reward
        if update:
            updates.append(update)
        if not terminated:
            continue

        # The night is over.
        nights.append(night_reward)
        night_reward = 0.0
        if agent.steps >= next_check:
            next_check += steps_per_check
            reward, survived, rations = validate(env, choose_best)
            rows.append({
                "step": agent.steps,
                "epsilon": agent.epsilon(),
                "training_reward": np.mean(nights),
                "validation_reward": reward,
                "validation_survived": survived,
                "validation_rations": rations,
                "loss": np.mean([u["loss"] for u in updates]),
                "q_value": np.mean([u["q_value"] for u in updates]),
            })
            nights, updates = [], []
            is_best = reward > best_reward
            if is_best:
                best_reward = reward
                torch.save(agent.network.state_dict(), folder / "model.pt")
            print(f"{agent.steps:8}   {agent.epsilon():7.2f}   {reward:6.2f}   {survived:8.0%}   {rations:7.2f}"
                  f"   {time.time() - started:6.0f}s{'   saved' if is_best else ''}", flush=True)
            if show and len(rows) % CHECKS_PER_SHOW == 0:
                show_night(env, choose_best)
        observation, _ = env.reset()
    return rows


def save_log(rows, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage_1", help="a file name from configs/")
    parser.add_argument("--steps", type=int, default=200_000, help="steps to train for")
    parser.add_argument("--checks", type=int, default=30, help="how often to measure progress")
    parser.add_argument("--seed", type=int, default=0, help="makes this run differ from others")
    parser.add_argument("--show", action="store_true", help="now and then, play a night slowly")
    parser.add_argument("--ration-reward", type=float,
                        help="what one ration is worth, instead of the value in the config")
    parser.add_argument("--day-hiding-penalty", type=float,
                        help="points lost per day step in a hole, instead of the value in the config")
    parser.add_argument("--n-steps", type=int, default=Settings.n_steps,
                        help="how many real rewards go into each target; 1 is plain DQN")
    parser.add_argument("--start-from", type=Path, metavar="MODEL",
                        help="continue from the model.pt of another run, instead of from zero")
    parser.add_argument("--epsilon-start", type=float, default=Settings.epsilon_start,
                        help="chance of a random action at the start; lower it with --start-from")
    parser.add_argument("--gamma", type=float, default=Settings.gamma,
                        help="how much a reward one step later is worth; closer to 1 looks further ahead")
    parser.add_argument("--learning-rate", type=float, default=Settings.learning_rate,
                        help="how far each update moves the network")
    parser.add_argument("--name", help="folder name in runs/")
    args = parser.parse_args()

    if args.n_steps < 1:
        parser.error("--n-steps must be 1 or more")
    if args.start_from and not args.start_from.exists():
        parser.error(f"there is no file {args.start_from}")
    folder = RUNS / (args.name or f"dqn_{args.config}_seed{args.seed}")
    if folder.exists():
        parser.error(f"{folder} already exists. Choose another --name, or delete it.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    changes = {name: value for name in ("ration_reward", "day_hiding_penalty")
               if (value := getattr(args, name)) is not None}
    env = TownGym(args.config, changes=changes)
    folder.mkdir(parents=True)
    settings = Settings(gamma=args.gamma, n_steps=args.n_steps, epsilon_start=args.epsilon_start,
                        learning_rate=args.learning_rate)
    (folder / "settings.json").write_text(json.dumps({**vars(args), **asdict(settings)}, indent=2, default=str))

    scripts = {name: measure_script(env, script)[:2]
               for name, script in [("Flee", Flee()), ("Forage", Forage())]}
    for name, (reward, survived) in scripts.items():
        print(f"{name} script: reward {reward:.2f}, survived {survived:.0%}")

    print("\n    step   epsilon   reward   survived   rations     time")
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, settings, args.steps)
    if args.start_from:
        agent.load(args.start_from)
    rows = train(env, agent, args.steps, args.steps // args.checks, args.seed, folder, args.show)
    env.close()

    save_log(rows, folder / "log.csv")
    plot_training(rows, scripts, folder / "plot.png", title=folder.name)
    print(f"\nSaved in {folder}")
    print(f"Watch it in 5 random towns:\n    python python/evaluate.py python/runs/{folder.name}/model.pt"
          f" --config {args.config} --random 5 --watch")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. The best network so far is saved, if there was one.")
