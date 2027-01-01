"""Does an agent take risks at night, and are they needed and safe?

Run the game in Godot first and leave it open. Then:

    python python/trips.py python/runs/<name>/model.pt --config feast_famine
    python python/trips.py smell_sneak --config feast_famine      a script, to compare

A trip begins when the agent climbs out of the hole at night. It ends when it is hidden again,
dies, or the sun comes up. Survival alone cannot show this: an agent can survive by luck,
or by never taking a risk at all.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from evaluate import FIRST_EVALUATION_TOWN, make_agent, short_name
from town_env import TownEnv, distance

CONFIGS = Path(__file__).parent.parent / "configs"
SHORTEST_TRIP = 3  # climbing out and straight back in is not a trip


@dataclass
class Night:
    """One night that began in the hole, or on top of it."""

    energy: float
    went_out: bool = False
    survived: bool = True


@dataclass
class Trip:
    energy: float
    closest_zombie: int  # the closest it came during the trip
    steps: int = 0
    ate: int = 0
    ending: str = "killed"  # or "home", "starved", "dawn"


def play_week(env, agent, seed):
    """Returns the nights and the trips of one episode, and whether it was survived."""
    nights, trips = [], []
    night = trip = None
    town = env.reset(seed)
    while not town.is_over:
        me = town.survivors[0]
        was_night, was_hidden, energy, rations = town.is_night, me.is_hidden, me.energy, me.rations
        is_nightfall = was_night and town.steps_left_in_phase == town.phase_length
        at_hole = me.is_hidden or me.cell == town.holes[0].cell

        town = env.step([agent.act(town, me)])
        me = town.survivors[0]
        if is_nightfall:
            night = Night(energy) if at_hole else None
            if night:
                nights.append(night)
        if not was_night:
            continue

        zombie = min((distance(me.cell, zombie.cell) for zombie in town.zombies), default=99)
        if trip is None and was_hidden and not me.is_hidden and not me.has_starved:
            trip = Trip(energy, zombie)
        if trip:
            trip.steps += 1
            trip.ate += me.rations - rations
            trip.closest_zombie = min(trip.closest_zombie, zombie)
            has_ended = me.is_hidden or not me.is_alive or not town.is_night
            if has_ended:
                trip.ending = ("starved" if me.has_starved else "killed" if not me.is_alive
                               else "home" if me.is_hidden else "dawn")
                if trip.steps >= SHORTEST_TRIP:
                    trips.append(trip)
                    if night:
                        night.went_out = True
                trip = None
        if night and not me.is_alive:
            night.survived = False
    return nights, trips, town.survivors[0].is_alive


def share(items, condition):
    return f"{sum(map(condition, items)) / len(items):.0%}" if items else "-"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("agent", help="a script from evaluate.py, or the path of a model.pt")
    parser.add_argument("--config", default="feast_famine", help="a file name from configs/")
    parser.add_argument("--weeks", type=int, default=100)
    args = parser.parse_args()

    config = json.loads((CONFIGS / f"{args.config}.json").read_text())
    if config["starting_energy"] == 0:
        parser.error("there is no hunger in this config, so no trip is ever needed")
    night_cost = config["night_steps"] * config["energy_per_step_in_hole"]
    agent = make_agent(args.agent)
    env = TownEnv(args.config)
    nights, trips, survived = [], [], 0
    for seed in range(FIRST_EVALUATION_TOWN, FIRST_EVALUATION_TOWN + args.weeks):
        week_nights, week_trips, is_alive = play_week(env, agent, seed)
        nights += week_nights
        trips += week_trips
        survived += is_alive
    env.close()

    print(f"{short_name(args.agent)} on {args.config}: survived {survived} of {args.weeks} weeks\n")
    print(f"IS THE RISK NEEDED? A night in the hole costs {night_cost:.0f} energy, a day of rest the same again.")
    print(f"{'nights that began at the hole':42} {'nights':>7} {'went out':>9} {'survived':>9}")
    groups = [("must eat tonight", 0, night_cost),
              ("must eat tonight or tomorrow", night_cost, 2 * night_cost),
              ("enough for tomorrow too", 2 * night_cost, float("inf"))]
    for name, low, high in groups:
        group = [n for n in nights if low < n.energy <= high]
        print(f"{name:42} {len(group):7} {share(group, lambda n: n.went_out):>9}"
              f" {share(group, lambda n: n.survived):>9}")

    print(f"\nIS THE RISK SAFE? {len(trips)} trips of {SHORTEST_TRIP} steps or more")
    if trips:
        middle = sorted(trip.closest_zombie for trip in trips)[len(trips) // 2]
        print(f"ate {share(trips, lambda t: t.ate > 0)}, got home {share(trips, lambda t: t.ending == 'home')}, "
              f"killed {share(trips, lambda t: t.ending == 'killed')}, starved {share(trips, lambda t: t.ending == 'starved')}, "
              f"still out at dawn {share(trips, lambda t: t.ending == 'dawn')}")
        print(f"a zombie came within 2 steps in {share(trips, lambda t: t.closest_zombie <= 2)} of trips; "
              f"the closest was {middle} steps away in a typical one")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
