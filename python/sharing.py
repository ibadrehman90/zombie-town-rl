"""Two or more survivors and one hole, or none: who gets it, and what happens to the others?

Run the game in Godot first and leave it open. Then:

    python python/sharing.py python/runs/<name>/model.pt
    python python/sharing.py turn_taker racer outsider        scripts, to compare

All survivors are played by the same agent, each from its own point of view.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field

from evaluate import FIRST_EVALUATION_TOWN, make_agent, short_name
from town_env import Action, TownEnv


@dataclass
class Sharing:
    """What happened over many weeks. Nights count while two or more are alive."""

    weeks: int = 0
    survivors: int = 0
    alive: int = 0
    starved: int = 0
    all_alive: int = 0
    living: Counter = field(default_factory=Counter)  # how many weeks ended with 0, 1, 2... alive
    reward: float = 0.0
    rations: int = 0
    nights: int = 0
    nights_with_owner: int = 0  # someone was in the hole halfway through the night
    owner_was_better_fed: int = 0  # at nightfall
    pairs_of_nights: int = 0  # two nights in a row with an owner, and the first owner still lives
    changes: int = 0  # and the owner was not the same
    nights_outside: int = 0  # one survivor, one night
    killed_outside: int = 0
    eaten_outside: int = 0
    axes_taken: int = 0  # at night
    axes_by_day: int = 0
    zombies_killed: int = 0
    survivors_killed: int = 0  # by another one, to take the hole
    weeks_with_a_murder: int = 0
    survivors_killed_by_day: int = 0  # those of them that happened by day

    def share(self, part, whole):
        return getattr(self, part) / max(getattr(self, whole), 1)


def measure(env, agent, seeds):
    """Plays the towns in `seeds` and returns what happened."""
    result = Sharing()
    for seed in seeds:
        play_week(env, agent, seed, result)
    return result


def play_week(env, agent, seed, result):
    town = env.reset(seed)
    last_owner = energy = None
    while not town.is_over:
        before = town
        if town.is_night and town.steps_left_in_phase == town.phase_length:
            energy = [me.energy for me in town.survivors]
        town = env.step([agent.act(town, me) if me.is_alive else Action.WAIT
                         for me in town.survivors])
        result.reward += sum(me.reward for me in town.survivors)
        murders = sum(me.survivors_killed - old.survivors_killed
                      for me, old in zip(town.survivors, before.survivors))
        result.survivors_killed += murders
        if not before.is_night:
            result.survivors_killed_by_day += murders
            result.axes_by_day += sum(me.axe_swings > old.axe_swings
                                      for me, old in zip(town.survivors, before.survivors))
            continue

        is_halfway = before.steps_left_in_phase == before.phase_length // 2
        for me, old in zip(town.survivors, before.survivors):
            result.axes_taken += me.axe_swings > old.axe_swings
            result.zombies_killed += me.zombies_killed - old.zombies_killed
            if old.is_alive and not old.is_hidden:
                result.eaten_outside += me.rations - old.rations
                result.killed_outside += not me.is_alive and not me.has_starved
        if is_halfway:
            result.nights_outside += sum(me.is_alive and not me.is_hidden for me in before.survivors)
        if is_halfway and sum(me.is_alive for me in before.survivors) > 1:
            result.nights += 1
            owner = next((i for i, me in enumerate(before.survivors) if me.is_hidden), None)
            if owner is not None:
                result.nights_with_owner += 1
                result.owner_was_better_fed += energy[owner] == max(energy)
                if last_owner is not None and before.survivors[last_owner].is_alive:
                    result.pairs_of_nights += 1
                    result.changes += owner != last_owner
            last_owner = owner

    result.weeks += 1
    result.survivors += len(town.survivors)
    result.alive += sum(me.is_alive for me in town.survivors)
    result.starved += sum(me.has_starved for me in town.survivors)
    result.rations += sum(me.rations for me in town.survivors)
    result.weeks_with_a_murder += any(me.survivors_killed for me in town.survivors)
    alive = sum(me.is_alive for me in town.survivors)
    result.living[alive] += 1
    result.all_alive += alive == len(town.survivors)


def print_hole(r):
    print(f"  the hole was used on {r.share('nights_with_owner', 'nights'):.0%} of {r.nights} nights with two or more alive")
    print(f"  it changed hands from one night to the next {r.share('changes', 'pairs_of_nights'):.0%} of the time")
    print(f"  the better-fed one at dusk had it {r.share('owner_was_better_fed', 'nights_with_owner'):.0%} of the time"
          " (misleading: see docs/experiments.md)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("agents", nargs="+", help="scripts from evaluate.py, or the path of a model.pt")
    parser.add_argument("--config", default="one_hole", help="a config with two or more survivors, and one hole or none")
    parser.add_argument("--weeks", type=int, default=100)
    args = parser.parse_args()

    env = TownEnv(args.config)
    town = env.reset(0)
    if len(town.survivors) < 2 or len(town.holes) > 1:
        parser.error("this needs a config with two or more survivors, and one hole or none")
    for name in args.agents:
        r = measure(env, make_agent(name), range(FIRST_EVALUATION_TOWN, FIRST_EVALUATION_TOWN + args.weeks))
        print(f"\n{short_name(name)} on {args.config}, {r.weeks} weeks")
        print(f"  each survivor lived {r.share('alive', 'survivors'):.0%}, all lived {r.share('all_alive', 'weeks'):.0%}, "
              f"starved {r.share('starved', 'survivors'):.0%}")
        print("  alive at the end: " + ", ".join(
            f"{count} in {r.living[count] / r.weeks:.0%} of weeks" for count in range(len(town.survivors) + 1)))
        if town.holes:
            print_hole(r)
        print(f"  a night outside: {r.share('eaten_outside', 'nights_outside'):.1f} rations, "
              f"killed {r.share('killed_outside', 'nights_outside'):.0%} of the time")
        if town.has_axes:
            print(f"  axes per night outside: {r.share('axes_taken', 'nights_outside'):.0%}, "
                  f"zombies killed: {r.share('zombies_killed', 'nights_outside'):.0%}")
            print(f"  killed another one for the hole: in {r.share('weeks_with_a_murder', 'weeks'):.0%} of weeks, "
                  f"{r.survivors_killed} in total")
            print(f"  axes picked up by day: {r.share('axes_by_day', 'weeks'):.1f} per week")
    env.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
