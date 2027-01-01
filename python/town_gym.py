"""The town as a standard Gymnasium environment, for one learning agent.

Gymnasium is the common interface for RL in Python: any algorithm written for it can
play any environment that follows it. This class adds nothing to the game. It joins
the town (town_env.py) to what the agent sees (agent_interface.py).
"""

import gymnasium
import numpy as np

from agent_interface import observe
from town_env import Action, TownEnv

# Three separate groups of towns, like practice questions, a mock exam and the real one.
TRAINING_TOWNS = range(0, 900_000)  # the agent learns here
VALIDATION_TOWNS = range(900_000, 1_000_000)  # to check progress and pick the best network
# From 1,000,000 on: evaluation, only for the final score. See evaluate.py.


class TownGym(gymnasium.Env):
    def __init__(self, config="stage_1", watch=False, changes=None):
        self._env = TownEnv(config, watch, changes)
        self.town = self._env.reset(0)  # the full state. For scripts, not for learners

        # The config decides what there is to see, so count the numbers in a real town.
        size = len(observe(self.town, self.town.survivors[0]))
        self.observation_space = gymnasium.spaces.Box(
            low=-1, high=1, shape=(size,), dtype=np.float32)
        self.action_space = gymnasium.spaces.Discrete(len(Action))

    def reset(self, *, seed=None, options=None):
        """Start in a random training town, or in options={"town": number}.
        options={"practice": True} starts at a nightfall instead of the first morning."""
        super().reset(seed=seed)  # seeds self.np_random
        number = int(self.np_random.integers(len(TRAINING_TOWNS)))
        options = options or {}
        number = options.get("town", number)

        self.town = self._env.reset(number, options.get("practice", False))
        if len(self.town.survivors) != 1:
            raise ValueError("TownGym is for one survivor. Choose a config with one.")
        return observe(self.town, self.town.survivors[0]), {"town": number}

    def step(self, action):
        self.town = self._env.step([action])
        me = self.town.survivors[0]

        # Dawn and death both really end the story, so both are "terminated".
        # "Truncated" would mean we cut the episode short for our own reasons.
        terminated, truncated = self.town.is_over, False
        return observe(self.town, me), me.reward, terminated, truncated, {}

    def set_watch(self, watch):
        """Slow down to look at, or back to full speed. Call reset() afterwards."""
        self._env.set_watch(watch)

    def close(self):
        self._env.close()
