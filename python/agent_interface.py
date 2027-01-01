"""The design: what a learning agent sees.

The numbers returned here are all a learning agent knows. Change them and you have
changed the problem, so run check_interface.py after every edit.

The other two parts of the design live elsewhere:
    actions    the Action list in town_env.py
    rewards    the rules in rules/town.gd, because they belong to the world
"""

import numpy as np

from town_env import distance

# The agent sees this many zombies, nearest first. The number is fixed because a
# neural network needs an input that never changes size.
ZOMBIES_SEEN = 2

# And this many rations, nearest first, in stages without smell.
RATIONS_SEEN = 3

# In stages with smell, it remembers this many of its own moves. town.gd keeps as many.
MOVES_REMEMBERED = 4


def observe(town, me):
    """What survivor `me` sees, as a list of numbers from -1 to 1."""
    return np.array(list(see(town, me).values()), dtype=np.float32)


# These come last, and are only there in the stages that need them.
NUMBERS_ABOUT_OTHERS = 5  # when there is more than one survivor
NUMBERS_ABOUT_AXES = 4  # when there are axes
NUMBERS_ABOUT_PRICE = 1  # when killing another survivor has a price


def see(town, me):
    """The same numbers with their names, as a dictionary.

    Similar sizes matter: a network pays more attention to large numbers, so a raw
    "40 steps left" would drown out a "1" that means "hidden".
    """
    farthest = town.grid_size - 1
    numbers = {}

    def add_position(name, cell):
        """exists, dx, dy from me: -1 is a full town width left or up, 1 is right or
        down. "Exists" tells "nothing there" apart from "right here", which would
        otherwise both be (0, 0)."""
        numbers[f"{name} exists"] = cell is not None
        numbers[f"{name} dx"] = (cell[0] - me.cell[0]) / farthest if cell else 0
        numbers[f"{name} dy"] = (cell[1] - me.cell[1]) / farthest if cell else 0

    def add_nearest(name, cells, how_many):
        found = sorted(cells, key=lambda cell: distance(me.cell, cell))[:how_many]
        found += [None] * (how_many - len(found))
        for i, cell in enumerate(found, start=1):
            add_position(f"{name} {i}", cell)

    # Where am I? Shows how close the edges are, which matters when fleeing.
    numbers["my x"] = 2 * me.cell[0] / farthest - 1
    numbers["my y"] = 2 * me.cell[1] / farthest - 1

    # Where can I hide? The nearest hole that is empty, or the one I am in.
    holes = [hole.cell for hole in town.holes
             if not hole.is_occupied or (me.is_hidden and hole.cell == me.cell)]
    if len(town.survivors) > 1 and not holes:
        holes = [hole.cell for hole in town.holes]  # all taken, but one may become free
    nearest_hole = min(holes, key=lambda cell: distance(me.cell, cell), default=None)
    add_position("hole", nearest_hole)
    numbers["on the hole"] = nearest_hole == me.cell
    numbers["hidden"] = me.is_hidden

    # How urgent is it? Time left runs from 1 (day or night just began) towards 0.
    numbers["is night"] = town.is_night
    numbers["time left"] = town.steps_left_in_phase / town.phase_length

    # Where is the danger?
    add_nearest("zombie", [zombie.cell for zombie in town.zombies], ZOMBIES_SEEN)

    # Where is food? Either it is told, or it has to search by smell.
    if town.has_smell:
        add_smell(numbers, me)
    else:
        add_nearest("ration", town.rations, RATIONS_SEEN)

    if town.has_hunger:
        # 1 is enough to last a whole day and night.
        numbers["energy"] = min(me.energy / town.day_and_night_length, 1)

    # Who else is here? Last in the list, so an agent that learned alone can be given
    # these inputs later: see PPOAgent.load().
    if len(town.survivors) > 1:
        numbers["hole taken"] = any(hole.cell == nearest_hole and hole.is_occupied and not me.is_hidden
                                    for hole in town.holes)
        others = [other for other in town.survivors if other is not me and other.is_alive]
        other = min(others, key=lambda other: distance(me.cell, other.cell), default=None)
        add_position("other", other.cell if other else None)
        numbers["other hidden"] = other is not None and other.is_hidden

    # Is there a weapon? Last again, for the same reason.
    if town.has_axes:
        add_nearest("axe box", town.axe_boxes, 1)
        numbers["has axe"] = min(me.axe_swings, 1)

    # Am I paying for a murder? 1 is for a whole day and night or longer, 0 is no longer.
    if town.has_murder_price:
        numbers["paying"] = min(me.price_steps_left / town.day_and_night_length, 1)
    return numbers


def add_smell(numbers, me):
    """How strong the smell is, and which of its latest moves made it stronger.

    The smell never says where the food is. One reading is not enough to work it out,
    but a few moves with "warmer" or "colder" are. That is why it needs a memory.
    "Worked" is -1 for a move that failed, and 0 where there is no move to remember.
    """
    numbers["smell"] = me.smell
    nothing = [0, 0, 0, None]
    trail = me.trail + [nothing] * (MOVES_REMEMBERED - len(me.trail))
    for i, (dx, dy, warmer, worked) in enumerate(trail, start=1):
        numbers[f"move {i} dx"] = dx
        numbers[f"move {i} dy"] = dy
        numbers[f"move {i} warmer"] = warmer
        numbers[f"move {i} worked"] = {None: 0, True: 1, False: -1}[worked]
