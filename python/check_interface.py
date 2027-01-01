"""Checks your design in agent_interface.py before you spend hours training on it.

Run the game first, then:

    python python/check_interface.py
    python python/check_interface.py --config rations

All commands and common errors: README.md
"""

import argparse
import random

from gymnasium.utils.env_checker import check_env

from agent_interface import see
from baselines import Random, Wait
from evaluate import FIRST_EVALUATION_TOWN
from fair_agents import OnlyNumbers
from my_agents import Flee, Forage, Greedy, Hide
from town_env import Action
from town_gym import TownGym

NIGHTS = 300


def play_night(env, agent, town_number):
    """Returns (total reward, survived). Stops if an observation is out of range."""
    env.reset(options={"town": town_number})
    total, done = 0.0, False
    while not done:
        town = env.town  # scripts may look at the real town; learners may not
        numbers, reward, done, _, _ = env.step(agent.act(town, town.survivors[0]))
        if not env.observation_space.contains(numbers):
            raise SystemExit(f"Out of range: {see(env.town, env.town.survivors[0])}")
        total += reward
    return total, env.town.survivors[0].is_alive


def show_example(env, town_number):
    """Prints what the agent sees at the start and when the zombies arrive, or at the end if it does
    not live that long by waiting."""
    env.reset(options={"town": town_number})
    day = night = see(env.town, env.town.survivors[0])
    while not night["zombie 1 exists"] and not env.town.is_over:
        env.step(Action.WAIT)
        night = see(env.town, env.town.survivors[0])
    print(f"\nWhat the agent sees in town {town_number}\n")
    print(f"{'':18}{'at the start':>14}{'later':>16}")
    for name in day:
        print(f"{name:18}{day[name]:14.2f}{night[name]:16.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage_1", help="a file name from configs/")
    args = parser.parse_args()

    random.seed(0)
    env = TownGym(args.config)
    check_env(env, skip_render_check=True)
    print("ok: follows the Gymnasium rules")

    show_example(env, town_number=42)

    print(f"\nTotal reward per night, over {NIGHTS} towns\n")
    print("agent               reward   survived")
    agents = [Random(), Wait(), Flee(), Greedy(), Hide(), Forage(), OnlyNumbers()]
    for agent in agents:
        nights = [play_night(env, agent, FIRST_EVALUATION_TOWN + i) for i in range(NIGHTS)]
        rewards, survivals = zip(*nights)
        print(f"{type(agent).__name__:16}{sum(rewards) / NIGHTS:10.2f}"
              f"{sum(survivals) / NIGHTS:11.1%}")
    print("\nTwo things to look for:")
    print("- The agents you admire should earn the most. If not, fix the reward (rules/town.gd).")
    print("- OnlyNumbers should come close to the best. If not, fix the observation.")
    env.close()


if __name__ == "__main__":
    main()
