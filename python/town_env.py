"""The town, as seen from Python.

The rules live in Godot (rules/town.gd). TownEnv sends it actions and turns each
reply into a TownState. Run the game first; it can be in the editor or headless.
"""

import json
import socket
from dataclasses import dataclass
from enum import IntEnum

ADDRESS = ("127.0.0.1", 11010)  # must match bridge/python_bridge.gd


class Action(IntEnum):
    WAIT = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4
    USE_HOLE = 5


# How each move changes a cell (x, y). As in Godot, y grows downwards.
DIRECTIONS = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}


def distance(a, b):
    """Steps between two cells. Nobody moves diagonally."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class Survivor:
    cell: tuple
    is_alive: bool
    is_hidden: bool
    has_stumbled: bool
    rations: int  # collected so far
    energy: float  # at 0 they starve. Always 0 in a stage without hunger
    has_starved: bool
    axe_swings: int  # how many zombies its axe can still kill. 0 is no axe
    zombies_killed: int
    survivors_killed: int  # to take their hole
    price_steps_left: int  # how much longer it pays for that with faster hunger
    smell: float  # of the nearest food: 0 is nothing, 1 is one step away
    trail: list  # moves tried since eating, newest first: [dx, dy, 1 warmer / -1 colder, worked]
    reward: float  # what the last step was worth, decided by the rules in town.gd


@dataclass
class Zombie:
    cell: tuple


@dataclass
class Hole:
    cell: tuple
    is_occupied: bool


@dataclass
class TownState:
    grid_size: int
    has_hunger: bool
    has_smell: bool
    has_axes: bool  # can boxes with an axe appear in this stage?
    has_murder_price: bool  # does killing another survivor cost energy?
    steps_taken: int
    steps_left_in_phase: int  # until dusk by day, until dawn by night
    phase_length: int  # how long this day or night lasts in total
    day_and_night_length: int
    day: int  # counting from 1
    is_night: bool
    is_over: bool
    survivors: list
    zombies: list  # empty by day
    holes: list
    rations: list  # cells that have a ration on them
    axe_boxes: list  # cells that have a box with an axe on them

    def is_inside(self, cell):
        return 0 <= cell[0] < self.grid_size and 0 <= cell[1] < self.grid_size


class TownEnv:
    def __init__(self, config="stage_1", watch=False, changes=None):
        """config names a file in configs/. watch slows the game down to look at.
        changes replaces settings of the config, for example {"ration_reward": 0.3}."""
        try:
            self._socket = socket.create_connection(ADDRESS)
        except ConnectionRefusedError:
            raise SystemExit("Could not reach the game. Run it in Godot first, then try again.")
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._replies = self._socket.makefile("r", encoding="utf-8")

        self._config = config
        self._changes = changes or {}
        self.set_watch(watch)

    def set_watch(self, watch):
        """Slow down to look at, or back to full speed. Call reset() afterwards."""
        reply = self._ask({"type": "start", "config": self._config,
                           "changes": self._changes, "watch": watch})
        if reply["action_names"] != [action.name for action in Action]:
            raise RuntimeError("The actions in town_env.py and town.gd are different.")

    def reset(self, seed, practice=False):
        """Start a new episode. The same seed always gives the same town.
        practice jumps to a random nightfall in it: see start_practice_night() in town.gd."""
        return self._to_state(self._ask({"type": "reset", "seed": seed, "practice": practice}))

    def step(self, actions):
        """Play one step. `actions` has one Action per survivor."""
        actions = [int(Action(action)) for action in actions]  # rejects invalid ones
        return self._to_state(self._ask({"type": "step", "actions": actions}))

    def close(self):
        self._replies.close()
        self._socket.close()

    def _ask(self, message):
        """Send one line of JSON and wait for the one-line reply."""
        try:
            self._socket.sendall((json.dumps(message) + "\n").encode())
            line = self._replies.readline()
        except (BrokenPipeError, ConnectionResetError):
            line = ""
        if not line:
            raise SystemExit("The game closed the connection.")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    @staticmethod
    def _to_state(reply):
        def build(kind):
            return lambda item: kind(**{**item, "cell": tuple(item["cell"])})

        reply["survivors"] = list(map(build(Survivor), reply["survivors"]))
        reply["zombies"] = list(map(build(Zombie), reply["zombies"]))
        reply["holes"] = list(map(build(Hole), reply["holes"]))
        for name in ("rations", "axe_boxes"):
            reply[name] = [tuple(cell) for cell in reply[name]]
        return TownState(**reply)
