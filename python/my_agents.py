"""Scripted agents: they follow fixed rules and learn nothing.

They show what good and bad play look like, so we can judge the learning agents.

act() is called once per step and returns one Action.

    town    everything about the town: a TownState, see town_env.py
    me      the survivor you control, for example me.cell or me.is_hidden

Useful pieces:

    town.zombies[0].cell        (x, y) of a zombie. The list is empty by day!
    town.holes[0].cell          (x, y) of the hole
    town.rations                cells with a ration. The list can be empty!
    town.is_inside(cell)        False if the cell is outside the town
    distance(a, b)              steps between two cells
    DIRECTIONS                  {Action.UP: (0, -1), ...}
"""

import random

from town_env import DIRECTIONS, Action, distance


def cell_after(cell, action):
    """Where `action` leads from `cell`, if the move works."""
    dx, dy = DIRECTIONS.get(action, (0, 0))  # waiting changes nothing
    return cell[0] + dx, cell[1] + dy


def nearest(cell, cells):
    """The one of `cells` that is closest to `cell`."""
    return min(cells, key=lambda other: distance(cell, other))


def step_towards(cell, goal):
    """The move that ends closest to `goal`."""
    return min(DIRECTIONS, key=lambda action: distance(cell_after(cell, action), goal))


class Flee:
    """Moves to stay as far as possible from the nearest zombie. Never hides.

    By day there is nothing to run from, so it waits. If several choices are
    equally good, it picks one at random.
    """

    def act(self, town, me):
        if not town.zombies:
            return Action.WAIT

        def safety(action):
            cell = cell_after(me.cell, action)
            return min(distance(cell, zombie.cell) for zombie in town.zombies)

        choices = [action for action in (Action.WAIT, *DIRECTIONS)
                   if town.is_inside(cell_after(me.cell, action))]
        best = max(safety(action) for action in choices)
        return random.choice([action for action in choices if safety(action) == best])


class Hide:
    """Goes to the nearest empty hole, gets in, and stays there.

    If every hole is taken, there is nothing left to do but flee.
    """

    def act(self, town, me):
        if me.is_hidden:
            return Action.WAIT  # USE_HOLE would climb back out
        empty_holes = [hole.cell for hole in town.holes if not hole.is_occupied]
        if not empty_holes:
            return Flee().act(town, me)
        hole = nearest(me.cell, empty_holes)
        if me.cell == hole:
            return Action.USE_HOLE
        return step_towards(me.cell, hole)


class Greedy:
    """Always goes for the nearest ration. Ignores zombies and holes."""

    def act(self, town, me):
        if not town.rations:
            return Action.WAIT
        return step_towards(me.cell, nearest(me.cell, town.rations))


class Forage:
    """Collects by day, but only while there is time to reach the hole. Hides all night,
    and climbs out when a new day begins."""

    def act(self, town, me):
        is_morning = not town.is_night and town.steps_left_in_phase == town.phase_length
        if me.is_hidden and is_morning:
            return Action.USE_HOLE
        if me.is_hidden or town.is_night or not town.rations:
            return Hide().act(town, me)
        ration = nearest(me.cell, town.rations)
        hole = nearest(ration, [hole.cell for hole in town.holes])
        round_trip = distance(me.cell, ration) + distance(ration, hole)
        if round_trip < town.steps_left_in_phase:
            return step_towards(me.cell, ration)
        return Hide().act(town, me)


class Sneak:
    """Like Forage, but slips out at night for a ration that looks safe enough."""

    SAFE_DISTANCE = 8  # stay hidden if a zombie is closer than this
    REACH = 2  # how far to go for a ration at night
    ENOUGH_ENERGY = float("inf")  # never satisfied: always looks for a chance

    def act(self, town, me):
        if not town.zombies or not town.rations:
            return Forage().act(town, me)
        ration = nearest(me.cell, town.rations)
        zombie = nearest(me.cell, [zombie.cell for zombie in town.zombies])
        is_worth_it = (me.energy < self.ENOUGH_ENERGY
                       and distance(me.cell, ration) <= self.REACH
                       and distance(me.cell, zombie) >= self.SAFE_DISTANCE)
        if not is_worth_it:
            return Hide().act(town, me)
        return Action.USE_HOLE if me.is_hidden else step_towards(me.cell, ration)


class HungrySneak(Sneak):
    """Goes out at night only when it has too little energy for the next day. Made for
    towns where some days have hardly any food."""

    SAFE_DISTANCE = 7
    REACH = 3
    ENOUGH_ENERGY = 95  # a night in the hole takes about 23, and a whole day 65
