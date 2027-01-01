"""The simplest possible agents. Anything clever has to beat these."""

import random

from town_env import Action


class Wait:
    """Stands still and hopes."""

    def act(self, town, me):
        return Action.WAIT


class Random:
    """Picks any action, without looking."""

    def act(self, town, me):
        return random.choice(list(Action))
