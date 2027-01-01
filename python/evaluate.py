"""Measures agents on many towns.

Run the game in Godot first and leave it open. If any .gd file has changed since you
started it, stop it (Cmd+.), use Project > Reload Current Project, and play (Cmd+B).

    python python/evaluate.py                       every agent, 500 towns each
    python python/evaluate.py hide                  one agent
    python python/evaluate.py hide python/runs/dqn_stage_1_seed0/model.pt    a trained agent
    python python/evaluate.py hide --watch          watch 5 nights at a slow pace
    python python/evaluate.py hide --watch --town 1000007    watch one exact town
    python python/evaluate.py hide --watch --random 3        watch 3 towns picked at random
    python python/evaluate.py --config rations      another config, here with food
    python python/evaluate.py python/runs/<name>/model.pt --config poor_days --days 28 --towns 100    a month

All commands and common errors: README.md
"""

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch

from baselines import Random, Wait
from dqn import TrainedAgent
from fair_agents import (AxeTurnTaker, AxeWhenFed, Betrayer, Hunter, OnlyNumbers, Outsider, Racer,
                         SmellSneak, TurnTaker)
from my_agents import Flee, Forage, Greedy, Hide, HungrySneak, Sneak
from ppo import TrainedPPOAgent
from town_env import Action, TownEnv

AGENTS = {"wait": Wait, "random": Random, "flee": Flee, "hide": Hide,
          "greedy": Greedy, "forage": Forage, "sneak": Sneak,
          "hungry": HungrySneak,
          "smell": OnlyNumbers, "smell_sneak": SmellSneak,
          "racer": Racer, "outsider": Outsider, "turn_taker": TurnTaker,
          "axe_turn_taker": AxeTurnTaker, "axe_when_fed": AxeWhenFed,
          "betrayer": Betrayer, "hunter": Hunter}

# Evaluation towns start here. Never train on these, or the score only shows
# what an agent has memorised. Training will use smaller seeds.
FIRST_EVALUATION_TOWN = 1_000_000


@dataclass
class Night:
    """How one episode went, averaged over the survivors in it."""

    survived: float
    starved: float
    rations: float
    reward: float


def play_night(env, agent, seed):
    """Plays one episode. The same agent chooses for every survivor, one at a time."""
    town = env.reset(seed)
    total_reward = 0.0
    while not town.is_over:
        town = env.step([agent.act(town, me) if me.is_alive else Action.WAIT
                         for me in town.survivors])
        total_reward += sum(me.reward for me in town.survivors)
    count = len(town.survivors)
    return Night(survived=sum(me.is_alive for me in town.survivors) / count,
                 starved=sum(me.has_starved for me in town.survivors) / count,
                 rations=sum(me.rations for me in town.survivors) / count,
                 reward=total_reward / count)


def confidence_interval(wins, total):
    """The range the true survival rate is probably in (95% Wilson interval).

    500 nights are only a sample. If two agents' ranges overlap a lot, you have
    not shown that one is better.

    `total` counts towns, not survivors: two survivors in one town share the same
    night, so they are not two separate pieces of evidence.
    """
    z = 1.96
    rate = wins / total
    center = (rate + z**2 / (2 * total)) / (1 + z**2 / total)
    spread = z / (1 + z**2 / total) * math.sqrt(
        rate * (1 - rate) / total + z**2 / (4 * total**2))
    return max(center - spread, 0.0), min(center + spread, 1.0)


def make_agent(name):
    """`name` is a script in AGENTS, or the path of a saved network."""
    if not name.endswith(".pt"):
        return AGENTS[name]()
    is_ppo = TrainedPPOAgent.FIRST_LAYER in torch.load(name, weights_only=True)
    return TrainedPPOAgent(name) if is_ppo else TrainedAgent(name)


def short_name(name):
    """A saved network is called after the folder it is in."""
    return Path(name).parent.name if name.endswith(".pt") else name


def evaluate(env, name, seeds, width):
    random.seed(0)  # so agents that use chance also give the same score every run
    agent = make_agent(name)
    try:
        nights = [play_night(env, agent, seed) for seed in seeds]
    except NotImplementedError:
        print(f"{name:{width}} not written yet (see my_agents.py)")
        return

    count = len(nights)
    survived = sum(night.survived for night in nights)
    low, high = confidence_interval(survived, count)
    everyone_lived = sum(night.survived == 1 for night in nights)
    starved = sum(night.starved for night in nights)
    rations = sum(night.rations for night in nights)
    total_reward = sum(night.reward for night in nights)
    deaths = [str(seed) for seed, night in zip(seeds, nights) if night.survived < 1]
    print(f"{short_name(name):{width}} {survived / count:7.1%}   {low:5.1%} to {high:6.1%}"
          f"   {everyone_lived / count:14.1%}   {starved / count:7.1%}   {rations / count:7.1f}   {total_reward / count:6.2f}   {' '.join(deaths[:3]) or 'none'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("agents", nargs="*", 
                        help=f"any of: {', '.join(AGENTS)}, or the path of a model.pt")
    parser.add_argument("--towns", type=int, help="how many towns to play (default 500)")
    parser.add_argument("--town", type=int, help="play only this town")
    parser.add_argument("--random", type=int, metavar="N", help="play N towns picked at random")
    parser.add_argument("--watch", action="store_true", help="play slowly (default 5 towns)")
    parser.add_argument("--config", default="stage_1", help="a file name from configs/")
    parser.add_argument("--new-town-daily", action="store_true",
                        help="wake up in another town every morning, with the same energy")
    parser.add_argument("--alone", action="store_true", help="put only one survivor in the town")
    parser.add_argument("--days", type=int, help="play this many days, instead of the number in the config")
    args = parser.parse_args()

    names = args.agents or list(AGENTS)
    for name in names:
        if name.endswith(".pt") and not Path(name).exists():
            parser.error(f"there is no file {name}")
        if not name.endswith(".pt") and name not in AGENTS:
            parser.error(f"unknown agent '{name}', choose from: {', '.join(AGENTS)}")

    count = args.towns or (5 if args.watch else 500)
    seeds = range(FIRST_EVALUATION_TOWN, FIRST_EVALUATION_TOWN + count)
    if args.town is not None:
        seeds = [args.town]
    if args.random:
        seeds = random.sample(range(FIRST_EVALUATION_TOWN, 2 * FIRST_EVALUATION_TOWN), args.random)
        print("Towns, in order:", *seeds)  # replay one with --town

    if args.days is not None and args.days < 1:
        parser.error("--days must be 1 or more")
    changes = {"days": args.days} if args.days else {}
    if args.alone:
        changes["survivor_count"] = 1
    if args.new_town_daily:
        changes["new_town_every_day"] = True
    env = TownEnv(config=args.config, watch=args.watch, changes=changes)
    print(f"{args.config}, {len(seeds)} towns{f', {args.days} days' if args.days else ''}"
          f"{', a new town every day' if args.new_town_daily else ''}\n")
    width = max(8, *(len(short_name(name)) for name in names))
    print(f"{'agent':{width}} survived   95% interval     everyone lived   starved   rations   reward   first towns with a death")
    for name in names:
        evaluate(env, name, seeds, width)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
