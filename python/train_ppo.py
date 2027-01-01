"""Trains a PPO agent. Run the game in Godot first and leave it open, then:

    python python/train_ppo.py --show                       on stage_1, and watch it improve
    python python/train_ppo.py --config poor_days --steps 2000000 --checks 20 --gamma 0.997
    python python/train_ppo.py --config poor_days --start-from python/runs/<name>/model.pt
    python python/train_ppo.py --teacher hide               first copy an agent that can already play
    python python/train_ppo.py --config long_nights --practice-share 0.5    practise nights; see docs/experiments.md
    python python/train_ppo.py --seed 1                     another training run

It saves the same files as train_dqn.py, in python/runs/<name>/.
All commands and common errors: README.md
"""

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dqn import best_action
from evaluate import AGENTS, make_agent
from imitation import copy_actions, warm_up_value
from my_agents import Flee, Forage
from plot_training import plot_training
from ppo import PPOAgent, Settings
from town_gym import TownGym
from train_dqn import CHECKS_PER_SHOW, RUNS, measure_script, save_log, show_night, validate

PPO_PANELS = [("entropy", "Entropy: how unsure it is (1.79 is pure chance)"),
              ("value", "Average value: how much reward it expects")]


def play_batch(env, agent, teacher=None, practice_share=0.0):
    """Plays whole episodes until there is enough to learn from. Returns their rewards,
    without those of practice nights, which are shorter."""
    totals = []
    while not (agent.batch.rewards and agent.is_ready_to_learn()):
        is_practice = random.random() < practice_share
        observation, _ = env.reset(options={"practice": is_practice})
        done, total = False, 0.0
        while not done:
            action = agent.act(observation)
            # Ask before the step, while the teacher can still see the same town.
            advice = int(teacher.act(env.town, env.town.survivors[0])) if teacher else 0
            observation, reward, done, _, _ = env.step(action)
            agent.remember(reward, done, advice)
            total += reward
        if not is_practice:
            totals.append(total)
    return totals


def train(env, agent, total_steps, steps_per_check, folder, show, teacher=None,
          practice_share=0.0):
    """THE TRAINING LOOP: play a batch, learn from it, repeat. Returns one row per check."""
    rows, updates, totals = [], [], []
    started = time.time()

    def choose_best(observation):
        return best_action(agent.networks.policy, observation)

    # How good is it before any training? After copying a teacher, this is the score to keep.
    best_reward, survived, rations = validate(env, choose_best)
    torch.save(agent.networks.state_dict(), folder / "model.pt")
    print(f"{0:8}   {'':7}   {'':8}   {best_reward:6.2f}   {survived:8.0%}   {rations:7.2f}   {0:6}s   saved", flush=True)
    if show:
        show_night(env, choose_best)
    next_check = steps_per_check
    while agent.steps < total_steps:
        totals += play_batch(env, agent, teacher if agent.teacher_pull() > 0 else None,
                             practice_share)
        updates.append(agent.learn())
        if agent.steps < min(next_check, total_steps):
            continue

        while next_check <= agent.steps:
            next_check += steps_per_check
        reward, survived, rations = validate(env, choose_best)
        rows.append({
            "step": agent.steps,
            "training_reward": np.mean(totals) if totals else float("nan"),
            "validation_reward": reward,
            "validation_survived": survived,
            "validation_rations": rations,
            **{name: np.mean([u[name] for u in updates]) for name in updates[0]},
        })
        totals, updates = [], []
        is_best = reward > best_reward
        if is_best:
            best_reward = reward
            torch.save(agent.networks.state_dict(), folder / "model.pt")
        print(f"{agent.steps:8}   {rows[-1]['entropy']:7.2f}   {rows[-1]['training_reward']:8.2f}   {reward:6.2f}"
              f"   {survived:8.0%}   {rations:7.2f}   {time.time() - started:6.0f}s"
              f"{'   saved' if is_best else ''}", flush=True)
        if show and len(rows) % CHECKS_PER_SHOW == 0:
            show_night(env, choose_best)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage_1", help="a file name from configs/")
    parser.add_argument("--steps", type=int, default=200_000, help="steps to train for")
    parser.add_argument("--checks", type=int, default=20, help="how often to measure progress")
    parser.add_argument("--seed", type=int, default=0, help="makes this run differ from others")
    parser.add_argument("--show", action="store_true", help="now and then, play a night slowly")
    parser.add_argument("--start-from", type=Path, metavar="MODEL",
                        help="continue from the model.pt of another PPO run")
    parser.add_argument("--gamma", type=float, default=Settings.gamma,
                        help="how much a reward one step later is worth; closer to 1 looks further ahead")
    parser.add_argument("--learning-rate", type=float, default=Settings.learning_rate,
                        help="how far each update moves the networks, at the start")
    parser.add_argument("--entropy-bonus", type=float, default=Settings.entropy_bonus,
                        help="how much staying unsure is worth; higher explores more")
    parser.add_argument("--practice-share", type=float, default=0.0,
                        help="share of training episodes that start at a random nightfall, in or near "
                             "the hole, with random energy. Checks always play normal episodes")
    parser.add_argument("--teacher", metavar="AGENT",
                        help="copy this agent before training: a script such as hide, or a model.pt")
    parser.add_argument("--teacher-nights", type=int, default=300, help="how many episodes to copy")
    parser.add_argument("--value-warmup", type=int, default=5,
                        help="with --teacher or --start-from, first train only the value network for this many batches")
    parser.add_argument("--teacher-pull", type=float, default=0.0,
                        help="how strongly the teacher still pulls when training starts; it fades to 0. "
                             "Protects what was copied, but also holds back exploring")
    parser.add_argument("--name", help="folder name in runs/")
    args = parser.parse_args()

    if args.teacher and not args.teacher.endswith(".pt") and args.teacher not in AGENTS:
        parser.error(f"unknown teacher '{args.teacher}', choose from: {', '.join(AGENTS)}, or a model.pt")
    if args.teacher and args.teacher.endswith(".pt") and not Path(args.teacher).exists():
        parser.error(f"there is no file {args.teacher}")
    if not 0 <= args.practice_share <= 1:
        parser.error("--practice-share must be from 0 to 1")
    if args.teacher and args.start_from:
        parser.error("choose --teacher or --start-from, not both")
    if args.start_from:
        if not args.start_from.exists():
            parser.error(f"there is no file {args.start_from}")
        if "policy.0.weight" not in torch.load(args.start_from, weights_only=True):
            parser.error("--start-from needs a PPO agent. This one was trained with DQN, which "
                         "stores Q-values and not chances.")
    folder = RUNS / (args.name or f"ppo_{args.config}_seed{args.seed}")
    if folder.exists():
        parser.error(f"{folder} already exists. Choose another --name, or delete it.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = TownGym(args.config)
    folder.mkdir(parents=True)
    settings = Settings(gamma=args.gamma, learning_rate=args.learning_rate,
                        entropy_bonus=args.entropy_bonus,
                        teacher_pull=args.teacher_pull if args.teacher else 0.0)
    (folder / "settings.json").write_text(json.dumps(
        {"algorithm": "ppo", **vars(args), **asdict(settings)}, indent=2, default=str))

    scripts = {name: measure_script(env, script)[:2]
               for name, script in [("Flee", Flee()), ("Forage", Forage())]}
    for name, (reward, survived) in scripts.items():
        print(f"{name} script: reward {reward:.2f}, survived {survived:.0%}")

    agent = PPOAgent(env.observation_space.shape[0], env.action_space.n, settings, args.steps)
    if args.start_from:
        agent.load(args.start_from)
    env.reset(seed=args.seed)  # from here on, random training towns
    teacher = make_agent(args.teacher) if args.teacher else None
    if teacher:
        steps, agreement = copy_actions(env, agent, teacher, args.teacher_nights)
        print(f"\nCopied {args.teacher} from {steps} steps. The policy now agrees with it {agreement:.0%} of the time.")
    if teacher or args.start_from:  # the world may pay differently from what it is used to
        warm_up_value(lambda: play_batch(env, agent, practice_share=args.practice_share), agent, args.value_warmup)

    print("\n    step   entropy   training   reward   survived   rations     time")
    rows = train(env, agent, args.steps, args.steps // args.checks, folder, args.show, teacher,
                 args.practice_share)
    env.close()

    save_log(rows, folder / "log.csv")
    plot_training(rows, scripts, folder / "plot.png", title=folder.name, panels=PPO_PANELS)
    print(f"\nSaved in {folder}")
    print(f"Watch it in 5 random towns:\n    python python/evaluate.py python/runs/{folder.name}/model.pt"
          f" --config {args.config} --random 5 --watch")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. The best network so far is saved, if there was one.")
