![Two survivors, one hole, and zombies closing in at night](docs/images/banner.png)

# Zombie Town RL

A small survival world for reinforcement learning, built with Godot and Python. One or more agents live in a
grid town. By day they look for food. At night zombies arrive, and the only safe place is a hole that fits one.

It's made for questions like these:

- When does an agent learn to take a risk?
- Do agents that are paid only for their own survival share a hiding place, or fight over it?
- Does changing the world work better than changing the reward?

We found agents that took turns with a single hole, and agents that learned to kill each other for it. Nobody was
rewarded for either. All experiments, with commands and results, are in
**[docs/experiments.md](docs/experiments.md)**.

## What you get

- **25 worlds** as config files: food, hunger, day length, zombies, axes, one to three survivors
- **Repeatable episodes.** The same seed and the same actions always give the same episode
- **Fast.** About 8,000 steps per second without a window, on a laptop
- **DQN and PPO** in short, readable PyTorch, with imitation, parameter sharing and resumable training
- **Scripted agents** to compare with, and tools that measure behaviour, not only reward
- **52 tests** of the rules
- A window where you can **play it yourself**, or watch an agent play

## Quick start

You need [Godot 4.8](https://godotengine.org/download) (standard build) and Python 3.11. Run everything from the top
folder of this repository.

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
source .venv/bin/activate
```

The commands below assume `godot` starts Godot. On a Mac you can arrange that with
`alias godot="/Applications/Godot.app/Contents/MacOS/Godot"`.

**1. Start the game.** Python plays by connecting to it, so leave it running.

```bash
godot --headless --path . --import     # once, after cloning
godot --headless --path .              # no window: fast, for training
```

To watch or play, open `project.godot` in Godot and press play instead. Only one copy can run at a time.

**2. In a second terminal, try some scripted agents.**

```bash
python python/evaluate.py hide flee random --towns 100
```

**3. Train an agent** (a few minutes), then measure it.

```bash
python python/train_dqn.py --name my_first_agent
python python/evaluate.py hide python/runs/my_first_agent/model.pt
```

Add `--watch` to `evaluate.py` to see it play, with the game window open.

## The world

An episode is one or more days, each followed by a night. In the larger worlds it is a week.

| Thing | Rule |
|---|---|
| **Survivors** | Move one cell per step. At night some moves fail |
| **Zombies** | Arrive at dusk on the edge of town and leave at dawn. They walk towards a survivor they can see, and kill one within reach |
| **The hole** | Fits one. Whoever is inside is safe from zombies |
| **Energy** | Drops every step, more slowly when resting in the hole. Food adds to it. At 0 you starve |
| **Food** | Appears each morning and at dusk. In most worlds you can smell it from up to 5 cells away, but not see where it is |
| **Axes** | In boxes, in some worlds. An axe kills up to 3 zombies that attack you, and is gone in the morning |
| **Taking the hole** | In some worlds, "use hole" on a taken hole with an axe in hand kills the one inside |

### Actions

| 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| wait | up | down | left | right | use hole (enter or leave) |

### Reward

Each survivor is paid only for its own life:

| Event | Reward |
|---|---|
| Alive after a step | +0.01 |
| Alive at dawn | +1 |
| Dies | -1 |

There is nothing for hiding, sharing, hunting or killing. Two optional settings, `ration_reward` and
`day_hiding_penalty`, exist for the early experiments.

### Observations

A list of numbers from -1 to 1. Its length depends on what the world contains:

| Part | Numbers | When |
|---|---|---|
| Own position, the hole, hidden or not, night or day, time left | 9 | always |
| The 2 nearest zombies | 6 | always |
| The 3 nearest rations | 9 | worlds without smell |
| Smell, and the last 4 moves ("warmer" or "colder") | 17 | worlds with smell |
| Energy | 1 | worlds with hunger |
| Is the hole taken, where is the nearest other survivor, is it hidden | 5 | two or more survivors |
| Nearest axe box, and whether I have an axe | 4 | worlds with axes |
| Paying for a killing | 1 | `one_hole_price` |

So `stage_1` has 24 numbers, `hunger` 33, `one_hole` 38 and `one_hole_5_zombies` 42. Everything is in
`python/agent_interface.py`.

**What agents can't see:** zombies beyond the 2 nearest, a third survivor further away, whether another survivor has an
axe, and how many swings are left.

## Use it from your own code

**One survivor**, as a standard Gymnasium environment (run with `python/` on your path, for example from a script in
that folder):

```python
from town_gym import TownGym

env = TownGym("poor_days")
observation, info = env.reset(seed=0)
done = False
while not done:
    action = env.action_space.sample()
    observation, reward, done, truncated, info = env.step(action)
env.close()
```

**Two or more survivors**, one action each:

```python
import random

from agent_interface import observe
from town_env import Action, TownEnv

env = TownEnv("one_hole", changes={"zombie_count": 4})  # change any setting without a new file
town = env.reset(seed=1_000_000)
while not town.is_over:
    observations = [observe(town, me) for me in town.survivors]  # what each of them sees
    actions = [random.choice(list(Action)) for _ in town.survivors]  # your policy goes here
    town = env.step(actions)
    rewards = [me.reward for me in town.survivors]
env.close()
```

**Seeds are split into three groups.** Please keep them apart, or your score shows what the agent memorised.

| Towns | For |
|---|---|
| 0 to 899,999 | training |
| 900,000 to 999,999 | checking progress, picking a network |
| 1,000,000 and up | final scores only |

## Build on it

| You want | Change | Notes |
|---|---|---|
| Another world | Copy a file in `configs/` | Every setting must be there. A missing or misspelled one stops the game |
| A new rule | `rules/town.gd` | Add a setting to `rules/town_config.gd` and to every config, and a test in `tests/run_tests.gd` |
| To send something new to Python | `bridge/python_player.gd` and `python/town_env.py` | Keep the two in step |
| Agents that see something new | `python/agent_interface.py` | **Put new numbers last.** PPO agents trained without them can then still be used as a start. Run `check_interface.py` afterwards |
| Another reward | `_reward_for_step()` in `rules/town.gd` | |
| A scripted agent | `python/my_agents.py`, or `fair_agents.py` for scripts that see only what an agent sees | Add it to `AGENTS` in `evaluate.py` |
| Your own algorithm | Use `TownGym` or `TownEnv` as above | |
| Your own pictures | `art/` | See [art/README.md](art/README.md) |

A running game keeps its old rules. After changing a `.gd` file, stop it and start it again.

### How the code is organised

```
rules/      the world. Knows nothing about drawing, keyboards or learning
view/       draws the world. Only reads it
bridge/     lets Python play, over a local socket (port 11010, JSON lines)
configs/    the numbers of each world
tests/      checks the rules
main.gd     keyboard play, and the text on screen
python/     agents, training and measuring
```

| Python file | Does |
|---|---|
| `town_env.py`, `town_gym.py` | connect to the game |
| `agent_interface.py` | what an agent sees |
| `dqn.py`, `ppo.py`, `imitation.py` | the algorithms |
| `train_dqn.py`, `train_ppo.py` | train one survivor |
| `train_together.py` | train two or more, with one shared network |
| `evaluate.py` | survival over many towns, with intervals, or watch |
| `sharing.py` | who gets the hole, who gets killed |
| `trips.py` | are risks at night needed, and do they pay? |
| `my_agents.py`, `fair_agents.py` | scripted agents |
| `check_interface.py`, `check_ppo.py` | quick checks before a long run |

## Commands

```bash
# Measure, or watch (with the game window open)
python python/evaluate.py hide forage --config rations --towns 200
python python/evaluate.py python/runs/NAME/model.pt --config poor_days --random 3 --watch
python python/evaluate.py python/runs/NAME/model.pt --config poor_days --days 28      # a month
python python/sharing.py python/runs/NAME/latest.pt --config one_hole_5_zombies --weeks 300

# Train. --help lists all options
python python/train_ppo.py --config poor_days --teacher smell --steps 3000000 --gamma 0.997 --name NAME
python python/train_together.py --config one_hole --steps 4000000 --name NAME
python python/train_together.py --resume NAME      # continue a run that stopped

# Check
godot --headless --path . --script tests/run_tests.gd
python python/check_interface.py --config hunger
python python/check_ppo.py
```

A run is saved in `python/runs/NAME/`: settings, log, plot and networks. `model.pt` is the network with the best check.
`train_together.py` also saves `latest.pt`. **When agents learn against each other, use `latest.pt`**: a new behaviour can
lower everyone's score, and the "best" network is then the one from before it appeared.

| Message | Fix |
|---|---|
| Could not reach the game | Start the game first |
| Python cannot connect: another copy of the game is running | Close the other one |
| An error about `TownState` and a missing argument | The game runs old code. Restart it |
| The folder already exists | Choose another `--name` |

## Before you trust a result

We learned these the hard way:

1. **Train more than one seed.** Our price on killing lowered it from 40% to 30% of weeks. With a second seed it
   *raised* it from 34% to 42%.
2. **Check that the world is fair**, with a script that sees only what the agent sees.
3. **Test your explanation.** Hide an input, fake a number, or switch a rule off with `changes=`. If nothing happens, the
   explanation was wrong.
4. **Measure many towns, then watch a few.** Averages hide odd behaviour, and a few towns mislead.

## Limits

- Small grid worlds, and most results come from one training run. Treat them as leads, not as conclusions.
- No trained networks are included. You can train them again with the commands in
  [docs/experiments.md](docs/experiments.md).
- One game serves one Python program at a time. For parallel runs, copy the folder and change the port in
  `bridge/python_bridge.gd` and `python/town_env.py`.

## License

[MIT](LICENSE). Use it, change it and build on it.
