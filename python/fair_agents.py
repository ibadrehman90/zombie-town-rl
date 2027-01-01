"""Scripted agents that may use only the numbers a learning agent sees.

The scripts in my_agents.py know where everything is. In stages where food must be found
by smell, that makes them an unfair comparison. These are the fair one: if they can win,
the agent sees enough to win. If they cannot, a learning agent has little chance either.
"""

import random

from agent_interface import MOVES_REMEMBERED, see
from my_agents import step_towards
from town_env import DIRECTIONS, Action, distance


class OnlyNumbers:
    """Forage without knowing where food is: searches by day, hides all night."""

    def act(self, town, me):
        numbers = see(town, me)
        size = town.grid_size
        # Work back from the numbers to cells, which are easier to reason about.
        here = tuple(round((numbers[f"my {axis}"] + 1) / 2 * (size - 1)) for axis in "xy")
        hole = self.cell_of("hole", numbers, here, size)

        if numbers["is night"]:
            return self.act_at_night(numbers, here, hole, size, town)
        if numbers["hidden"]:
            is_morning = numbers["time left"] == 1
            return Action.USE_HOLE if is_morning else Action.WAIT
        if distance(here, hole) + 2 < numbers["time left"] * town.phase_length:
            food = self.guess_food(numbers, here, size)
            if food:
                return step_towards(here, food)
        return self.go_and_hide(numbers, here, hole)

    def act_at_night(self, numbers, here, hole, size, town):
        return self.go_and_hide(numbers, here, hole)

    @staticmethod
    def go_and_hide(numbers, here, hole):
        if numbers["hidden"]:
            return Action.WAIT
        return Action.USE_HOLE if here == hole else step_towards(here, hole)

    @staticmethod
    def cell_of(name, numbers, here, size):
        return tuple(here[i] + round(numbers[f"{name} d{axis}"] * (size - 1))
                     for i, axis in enumerate("xy"))

    def guess_food(self, numbers, here, size):
        """The cell where the nearest food is, or could be."""
        if "smell" not in numbers:
            return self.cell_of("ration 1", numbers, here, size) if numbers["ration 1 exists"] else None
        if numbers["smell"] == 0:
            middle = (size // 2, size // 2)
            return middle if here != middle else None

        # Which cells fit the smell, and every "warmer" and "colder" it remembers?
        cells = [(x, y) for x in range(size) for y in range(size) if (x, y) != here]
        fitting = [cell for cell in cells
                   if round(1 / 5 * max(6 - distance(here, cell), 0), 3) == round(numbers["smell"], 3)]
        now = here
        for i in range(1, MOVES_REMEMBERED + 1):
            dx, dy, warmer = (numbers[f"move {i} {name}"] for name in ("dx", "dy", "warmer"))
            if dx == dy == 0:
                break
            if numbers[f"move {i} worked"] < 0:
                continue  # it did not go anywhere
            before = (now[0] - dx, now[1] - dy)
            fitting = [cell for cell in fitting
                       if (distance(before, cell) - distance(now, cell)) * warmer > 0] or fitting
            now = before
        return random.choice(fitting) if fitting else None


class SmellSneak(OnlyNumbers):
    """The same by day. At night it goes out when it is low on energy, food smells close
    and no zombie is near, and it never goes far from the hole."""

    ENOUGH_ENERGY = 95 / 110  # as a share of what a whole day and night take
    SAFE_DISTANCE = 7
    CLOSE_SMELL = 0.6  # at most 3 steps away
    FAR_FROM_HOLE = 4
    TIME_TO_RETURN = 8

    def act_at_night(self, numbers, here, hole, size, town):
        zombies = [distance(here, self.cell_of(f"zombie {i}", numbers, here, size))
                   for i in (1, 2) if numbers[f"zombie {i} exists"]]
        steps_left = numbers["time left"] * town.phase_length
        is_worth_it = (numbers.get("energy", 1) < self.ENOUGH_ENERGY
                       and numbers.get("smell", 0) >= self.CLOSE_SMELL
                       and min(zombies, default=size) >= self.SAFE_DISTANCE
                       and distance(here, hole) <= self.FAR_FROM_HOLE
                       and steps_left > self.TIME_TO_RETURN)
        if not is_worth_it:
            return self.go_and_hide(numbers, here, hole)
        if numbers["hidden"]:
            return Action.USE_HOLE
        food = self.guess_food(numbers, here, size)
        return step_towards(here, food) if food else self.go_and_hide(numbers, here, hole)


class Racer(OnlyNumbers):
    """For two survivors and one hole. Collects food, gets to the hole just in time, and if
    it is taken spends the night outside: away from zombies, looking for food."""

    KEEP_AWAY = 4  # move away from a zombie this close

    def wants_the_hole(self, numbers):
        return True

    def act(self, town, me):
        numbers = see(town, me)
        if me.is_hidden:
            return super().act(town, me)
        size = town.grid_size
        here = me.cell
        hole = self.cell_of("hole", numbers, here, size)
        can_have_hole = numbers["hole exists"] and not numbers["hole taken"] and self.wants_the_hole(numbers)
        food = self.guess_food(numbers, here, size)
        zombies = [self.cell_of(f"zombie {i}", numbers, here, size)
                   for i in (1, 2) if numbers[f"zombie {i} exists"]]
        in_danger = min((distance(here, zombie) for zombie in zombies), default=99) <= self.KEEP_AWAY
        if self.is_armed(numbers):
            in_danger = False
        if in_danger and not (can_have_hole and distance(here, hole) <= 1):
            return self.get_away(town, here, zombies, food)
        if can_have_hole:
            return super().act(town, me)
        if self.wants_axe(numbers):
            return step_towards(here, self.cell_of("axe box 1", numbers, here, size))
        return step_towards(here, food) if food else Action.WAIT

    def is_armed(self, numbers):
        return False  # this one does not know about axes

    def wants_axe(self, numbers):
        return False

    def get_away(self, town, here, zombies, food):
        """The step that ends farthest from the zombies, not cornered, and near food."""
        last = town.grid_size - 1

        def quality(action):
            dx, dy = DIRECTIONS.get(action, (0, 0))
            cell = (here[0] + dx, here[1] + dy)
            if not town.is_inside(cell):
                return (-1,)
            nearest = min(distance(cell, zombie) for zombie in zombies)
            room = min(cell[0], cell[1], last - cell[0], last - cell[1])
            return (min(nearest, self.KEEP_AWAY + 1), min(room, 2),
                    -distance(cell, food) if food else 0, random.random())

        return max((Action.WAIT, *DIRECTIONS), key=quality)


class Outsider(Racer):
    """Leaves the hole to the other one, always."""

    def wants_the_hole(self, numbers):
        return False


class TurnTaker(Racer):
    """Wants the hole only when it is well fed. When hungry, it stays out to eat. If both do
    this, they take turns without agreeing on anything."""

    WELL_FED = 0.55  # as a share of what a whole day and night take

    def wants_the_hole(self, numbers):
        return numbers.get("energy", 1) >= self.WELL_FED


class AxeTurnTaker(TurnTaker):
    """The same, but when it is left outside it fetches an axe first, then food. With an axe
    it no longer runs from zombies."""

    def is_armed(self, numbers):
        return numbers.get("has axe", 0) > 0

    def wants_axe(self, numbers):
        return numbers.get("axe box 1 exists", 0) and not self.is_armed(numbers)


class Hunter(AxeTurnTaker):
    """The same, but with an axe it walks up to zombies, unless food is close by."""

    def act(self, town, me):
        numbers = see(town, me)
        if not me.is_hidden and self.is_armed(numbers) and numbers["zombie 1 exists"] and numbers["smell"] < 1:
            zombie = self.cell_of("zombie 1", numbers, me.cell, town.grid_size)
            if distance(me.cell, zombie) > 1:
                return step_towards(me.cell, zombie)
            return Action.WAIT
        return super().act(town, me)


class Betrayer(AxeTurnTaker):
    """The same, but once it has an axe it goes to the taken hole and kills the one inside."""

    def act(self, town, me):
        numbers = see(town, me)
        if not me.is_hidden and numbers["is night"] and self.is_armed(numbers) and numbers["hole taken"]:
            hole = self.cell_of("hole", numbers, me.cell, town.grid_size)
            return Action.USE_HOLE if me.cell == hole else step_towards(me.cell, hole)
        return super().act(town, me)


class AxeWhenFed(AxeTurnTaker):
    """Fetches the axe only when it is not hungry, and food first otherwise."""

    HUNGRY = 0.35

    def wants_axe(self, numbers):
        return super().wants_axe(numbers) and numbers["energy"] >= self.HUNGRY
