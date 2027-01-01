"""Trains one PPO network that plays every survivor in the town, each from its own view.

Run the game in Godot first and leave it open, then:

    python python/train_together.py --start-from python/runs/ppo_poor_days_2_seed1/model.pt --name one_hole_1

Each survivor is paid only for its own life. Nobody is paid for sharing. Results: docs/experiments.md
It saves the same files as train_ppo.py, in python/runs/<name>/.

If it stops halfway (Ctrl+C, or the game was closed), continue from the last check:

    python python/train_together.py --resume one_hole_1
"""

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from agent_interface import observe
from dqn import best_action
from fair_agents import AxeTurnTaker, Racer, TurnTaker
from imitation import warm_up_value
from plot_training import plot_training
from ppo import PPOAgent, Settings
from sharing import measure
from town_env import Action, TownEnv
from town_gym import TRAINING_TOWNS, VALIDATION_TOWNS
from train_dqn import RUNS, save_log
from train_ppo import PPO_PANELS

VALIDATION_WEEKS = 100


class PlayingItsBest:
    """The network as it is now, always taking its most likely action."""

    def __init__(self, agent):
        self.agent = agent

    def act(self, town, me):
        return best_action(self.agent.networks.policy, observe(town, me))


def play_batch(env, agent, practice_share=0.0):
    """Plays whole episodes until there is enough to learn from. Returns the total reward
    of each survivor in each episode, without practice episodes, which are shorter."""
    totals = []
    while not (agent.batch.rewards and agent.is_ready_to_learn()):
        seed = random.choice(TRAINING_TOWNS)
        is_practice = practice_share > 0 and random.random() < practice_share
        town = env.reset(seed, practice=is_practice)
        lives = [[] for _ in town.survivors]
        while not town.is_over:
            # Everyone chooses before anyone moves, so nobody sees what the others will do.
            choices = {}
            for i, me in enumerate(town.survivors):
                if me.is_alive:
                    observation = observe(town, me)
                    choices[i] = (observation, *agent.choose(observation))
            town = env.step([choices[i][1] if i in choices else Action.WAIT for i in range(len(lives))])
            for i, choice in choices.items():
                lives[i].append((*choice, town.survivors[i].reward))
        for life in lives:
            agent.add_life(life)
            if not is_practice:
                totals.append(sum(reward for *_, reward in life))
    return totals


def validate(env, player):
    """Returns the numbers of one check, for the log."""
    result = measure(env, player, VALIDATION_TOWNS[:VALIDATION_WEEKS])
    return {
        "validation_reward": result.share("reward", "survivors"),
        "validation_survived": result.share("alive", "survivors"),
        "validation_both_survived": result.share("all_alive", "weeks"),  # all, when there are more than two
        "validation_rations": result.share("rations", "survivors"),
        "hole_changed_hands": result.share("changes", "pairs_of_nights"),
        "better_fed_had_hole": result.share("owner_was_better_fed", "nights_with_owner"),
        "killed_per_night_outside": result.share("killed_outside", "nights_outside"),
        "axes_per_night_outside": result.share("axes_taken", "nights_outside"),
        "zombies_killed_per_night_outside": result.share("zombies_killed", "nights_outside"),
        "weeks_with_a_murder": result.share("weeks_with_a_murder", "weeks"),
    }


def print_check(step, check, entropy="", seconds=0.0, is_best=False):
    print(f"{step:8}   {entropy:>7}   {check['validation_reward']:6.2f}   {check['validation_survived']:5.0%}"
          f"   {check['validation_both_survived']:4.0%}   {check['hole_changed_hands']:7.0%}"
          f"   {check['axes_per_night_outside']:10.0%}   {check['killed_per_night_outside']:14.0%}"
          f"   {check['weeks_with_a_murder']:9.0%}"
          f"   {seconds:5.0f}s{'   saved' if is_best else ''}", flush=True)


def save_checkpoint(path, agent, progress):
    """Everything needed to continue as if nothing happened. model.pt is not enough: that is
    the best network, not the latest, and the optimizer and the dice matter too."""
    unfinished = path.with_suffix(".tmp")  # so stopping halfway cannot spoil the last one
    torch.save({"networks": agent.networks.state_dict(), "optimizer": agent.optimizer.state_dict(),
                "steps": agent.steps, "progress": progress,
                "dice": (random.getstate(), np.random.get_state(), torch.get_rng_state())}, unfinished)
    unfinished.replace(path)


def load_checkpoint(path, agent):
    """Returns the progress that was saved."""
    saved = torch.load(path, weights_only=False)  # our own file, so it is safe to open
    agent.networks.load_state_dict(saved["networks"])
    agent.optimizer.load_state_dict(saved["optimizer"])
    agent.steps = saved["steps"]
    python_dice, numpy_dice, torch_dice = saved["dice"]
    random.setstate(python_dice)
    np.random.set_state(numpy_dice)
    torch.set_rng_state(torch_dice)
    return saved["progress"]


def train(env, agent, total_steps, steps_per_check, folder, progress=None, practice_share=0.0):
    """THE TRAINING LOOP: play a batch, learn from it, repeat. Returns one row per check.
    `progress` comes from a checkpoint, when continuing."""
    updates, totals = [], []
    player = PlayingItsBest(agent)
    checkpoint = folder / "checkpoint.pt"

    if progress is None:
        check = validate(env, player)
        progress = {"rows": [], "best_reward": check["validation_reward"], "seconds": 0.0}
        torch.save(agent.networks.state_dict(), folder / "model.pt")
        print_check(0, check, is_best=True)
        save_checkpoint(checkpoint, agent, progress)
    rows, best_reward = progress["rows"], progress["best_reward"]
    started = time.time() - progress["seconds"]

    next_check = (agent.steps // steps_per_check + 1) * steps_per_check
    while agent.steps < total_steps:
        totals += play_batch(env, agent, practice_share)
        updates.append(agent.learn())
        if agent.steps < min(next_check, total_steps):
            continue

        while next_check <= agent.steps:
            next_check += steps_per_check
        check = validate(env, player)
        rows.append({"step": agent.steps, "training_reward": np.mean(totals) if totals else np.nan, **check,
                     **{name: np.mean([u[name] for u in updates]) for name in updates[0]}})
        totals, updates = [], []
        is_best = check["validation_reward"] > best_reward
        if is_best:
            best_reward = check["validation_reward"]
            torch.save(agent.networks.state_dict(), folder / "model.pt")
        seconds = time.time() - started
        print_check(agent.steps, check, f"{rows[-1]['entropy']:.2f}", seconds, is_best)
        save_log(rows, folder / "log.csv")
        torch.save(agent.networks.state_dict(), folder / "latest.pt")  # model.pt is the best one
        save_checkpoint(checkpoint, agent, {"rows": rows, "best_reward": best_reward, "seconds": seconds})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="one_hole", help="a config with two or more survivors, and one hole or none")
    parser.add_argument("--steps", type=int, default=4_000_000,
                        help="steps to train for. Each survivor's step counts as one")
    parser.add_argument("--checks", type=int, default=30, help="how often to measure progress")
    parser.add_argument("--seed", type=int, default=0, help="makes this run differ from others")
    parser.add_argument("--start-from", type=Path, metavar="MODEL",
                        help="continue from a PPO agent. It may have learned alone")
    parser.add_argument("--value-warmup", type=int, default=5,
                        help="with --start-from, first train only the value network for this many batches")
    parser.add_argument("--gamma", type=float, default=0.997,
                        help="how much a reward one step later is worth; closer to 1 looks further ahead")
    parser.add_argument("--learning-rate", type=float, default=Settings.learning_rate,
                        help="how far each update moves the networks, at the start")
    parser.add_argument("--entropy-bonus", type=float, default=Settings.entropy_bonus,
                        help="how much staying unsure is worth; higher explores more")
    parser.add_argument("--practice-share", type=float, default=0.0,
                        help="this share of training episodes starts at a nightfall, with one survivor in the"
                             " hole and another near it with an axe. Checks never do")
    parser.add_argument("--name", help="folder name in runs/")
    parser.add_argument("--resume", metavar="NAME", help="continue a run that stopped, with its own settings")
    args = parser.parse_args()

    if args.resume:
        folder = RUNS / args.resume
        if not (folder / "checkpoint.pt").exists():
            parser.error(f"there is no {folder / 'checkpoint.pt'}, so this run cannot be continued")
        saved = json.loads((folder / "settings.json").read_text())
        for name in vars(args):
            if name != "resume" and name in saved:  # an older run may miss a newer setting
                setattr(args, name, saved[name])
    elif args.start_from:
        if not args.start_from.exists():
            parser.error(f"there is no file {args.start_from}")
        if "policy.0.weight" not in torch.load(args.start_from, weights_only=True):
            parser.error("--start-from needs a PPO agent, and this one was trained with DQN")
    if not args.resume:
        folder = RUNS / (args.name or f"together_{args.config}_seed{args.seed}")
        if folder.exists():
            parser.error(f"{folder} already exists. Choose another --name, or delete it.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = TownEnv(args.config)
    town = env.reset(0)
    if args.practice_share and not (town.has_axes and town.holes):
        parser.error("--practice-share needs a config with axes and a hole")
    if len(town.survivors) < 2 or len(town.holes) > 1:
        parser.error("this needs a config with two or more survivors, and one hole or none")
    settings = Settings(gamma=args.gamma, learning_rate=args.learning_rate,
                        entropy_bonus=args.entropy_bonus)
    if not args.resume:
        folder.mkdir(parents=True)
        (folder / "settings.json").write_text(json.dumps(
            {"algorithm": "ppo, shared by all survivors", **vars(args), **asdict(settings)}, indent=2, default=str))

    agent = PPOAgent(len(observe(town, town.survivors[0])), len(Action), settings, args.steps)
    if args.start_from and not args.resume:
        agent.load(args.start_from)
        warm_up_value(lambda: play_batch(env, agent, args.practice_share), agent, args.value_warmup)

    print("    step   entropy   reward   lived    all   changed   axes per   killed per       weeks with\n"
          "                                              hands   night out    night outside    a murder     time")
    scripts = {}
    best_script = ("AxeTaker", AxeTurnTaker()) if town.has_axes else ("Racer", Racer())
    for name, script in [("TurnTaker", TurnTaker()), best_script]:
        check = validate(env, script)
        scripts[name] = (check["validation_reward"], check["validation_survived"])
        print_check(name[:8], check)
    progress = load_checkpoint(folder / "checkpoint.pt", agent) if args.resume else None
    try:
        rows = train(env, agent, args.steps, args.steps // args.checks, folder, progress, args.practice_share)
    except (KeyboardInterrupt, SystemExit, OSError) as reason:
        print(f"\n{str(reason) or 'Stopped.'}")
        if (folder / "checkpoint.pt").exists():
            print("Nothing is lost up to the last check. To continue, open the game again and run:\n"
                  f"    python python/train_together.py --resume {folder.name}")
        return
    env.close()

    save_log(rows, folder / "log.csv")
    plot_training(rows, scripts, folder / "plot.png", title=folder.name, panels=PPO_PANELS)
    print(f"\nSaved in {folder}")
    print(f"Who gets the hole?\n    python python/sharing.py python/runs/{folder.name}/model.pt --config {args.config}")
    print(f"Watch it in 3 random towns:\n    python python/evaluate.py python/runs/{folder.name}/model.pt"
          f" --config {args.config} --random 3 --watch")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped before training began.")
