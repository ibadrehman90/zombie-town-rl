"""DQN: Q-learning with a neural network instead of a table.

Read from top to bottom. It has three parts:

    QNetwork        replaces the Q-table
    ReplayMemory    remembers past steps, to learn from them more than once
    DQNAgent        act() and learn(), as in Frozen Lake

Compare learn() with the Frozen Lake agent. The target is the same:

    target = reward + gamma * (best Q-value in the next state)

With n_steps above 1, the target uses several real rewards before it starts guessing.
"""

import copy
import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from agent_interface import NUMBERS_ABOUT_AXES, NUMBERS_ABOUT_OTHERS, NUMBERS_ABOUT_PRICE, observe
from town_env import Action


@dataclass
class Settings:
    """Every number that affects learning. Saved with each run, so it can be repeated."""

    gamma: float = 0.99  # how much a reward one step later is worth
    n_steps: int = 1  # how many real rewards go into each target; 1 is plain DQN
    learning_rate: float = 2e-4  # how far each update moves the network
    batch_size: int = 128  # how many remembered steps each update learns from
    memory_size: int = 100_000  # how many steps to remember
    steps_before_learning: int = 2_000  # collect some experience first
    steps_per_update: int = 4  # play this many steps for each update
    steps_per_target_copy: int = 1_000  # how often to refresh the target network

    # Exploration: the chance of a random action falls from start to end.
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_fall_share: float = 0.8  # reaches the end after this share of training


class QNetwork(nn.Module):
    """Takes an observation and returns one Q-value per action.

    A Q-value estimates the total reward still to come if the agent takes that action
    now and plays well afterwards. The table stored one row per state. The network
    computes the row instead, so states that look alike get similar values, even
    states it has never met.
    """

    def __init__(self, observation_size, action_count):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_count),
        )

    def forward(self, observations):
        return self.layers(observations)


class ReplayMemory:
    """The most recent steps the agent has played.

    Learning from the latest step alone goes badly: neighbouring steps are almost
    identical, so the network over-adjusts to wherever it happens to be and forgets
    the rest. A random mix of old and new steps avoids that.
    """

    def __init__(self, size, observation_size):
        self.size = size
        self.count = 0  # steps ever added; the oldest get overwritten
        self.observations = np.zeros((size, observation_size), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.next_observations = np.zeros((size, observation_size), dtype=np.float32)
        self.terminated = np.zeros(size, dtype=np.float32)

    def add(self, observation, action, reward, next_observation, terminated):
        i = self.count % self.size
        self.observations[i] = observation
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_observations[i] = next_observation
        self.terminated[i] = terminated
        self.count += 1

    def sample(self, how_many):
        """Random remembered steps, as five tensors."""
        chosen = np.random.randint(min(self.count, self.size), size=how_many)
        columns = (self.observations, self.actions, self.rewards,
                   self.next_observations, self.terminated)
        return [torch.from_numpy(column[chosen]) for column in columns]


class DQNAgent:
    def __init__(self, observation_size, action_count, settings, total_steps):
        self.settings = settings
        self.action_count = action_count
        self.total_steps = total_steps
        self.steps = 0

        self.network = QNetwork(observation_size, action_count)
        # A frozen copy, used only to compute targets. Without it, every update would
        # also move the target it is aiming for, like a dog chasing its own tail.
        self.target_network = copy.deepcopy(self.network)

        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=settings.learning_rate)
        self.memory = ReplayMemory(settings.memory_size, observation_size)
        self.recent = deque()  # the latest steps, still waiting for the rewards that follow

    def load(self, path):
        """Start with what an earlier agent learned. Its memories are not saved, so only
        the networks carry over."""
        self.network.load_state_dict(torch.load(path, weights_only=True))
        self.target_network.load_state_dict(self.network.state_dict())

    def epsilon(self):
        """The current chance of a random action."""
        s = self.settings
        progress = min(self.steps / (s.epsilon_fall_share * self.total_steps), 1.0)
        return s.epsilon_start + progress * (s.epsilon_end - s.epsilon_start)

    def act(self, observation):
        """Explore sometimes. Otherwise take the action with the highest Q-value."""
        if random.random() < self.epsilon():
            return random.randrange(self.action_count)
        return best_action(self.network, observation)

    def learn(self, observation, action, reward, next_observation, terminated):
        """Remember this step, and now and then improve the network.

        Returns what the update looked like, for the log, or None if there was none.
        """
        self.recent.append((observation, action, reward))
        if len(self.recent) == self.settings.n_steps:
            self._remember_oldest(next_observation, terminated)
        if terminated:  # no more rewards will come, so stop waiting
            while self.recent:
                self._remember_oldest(next_observation, terminated)

        self.steps += 1
        if self.steps < self.settings.steps_before_learning:
            return None
        if self.steps % self.settings.steps_per_target_copy == 0:
            self.target_network.load_state_dict(self.network.state_dict())
        if self.steps % self.settings.steps_per_update == 0:
            return self._update()
        return None

    def _remember_oldest(self, observation_now, terminated):
        """Stores the oldest waiting step with all the reward collected since then.

        With n_steps = 3 the reward is r1 + gamma * r2 + gamma^2 * r3, and the "next"
        observation is the one three steps later.
        """
        total = sum(self.settings.gamma ** k * reward
                    for k, (_, _, reward) in enumerate(self.recent))
        observation, action, _ = self.recent.popleft()
        self.memory.add(observation, action, total, observation_now, terminated)

    def _update(self):
        observations, actions, rewards, next_observations, terminated = (
            self.memory.sample(self.settings.batch_size))

        # What we believe now: the Q-value of the action that was actually taken.
        q_values = self.network(observations).gather(1, actions.unsqueeze(1)).squeeze(1)

        # What the experience suggests. After the episode ends there is no future.
        # The guess about the future starts n steps later, so gamma counts n times.
        discount = self.settings.gamma ** self.settings.n_steps
        with torch.no_grad():
            best_next = self.target_network(next_observations).max(dim=1).values
            targets = rewards + discount * best_next * (1 - terminated)

        # Move the belief a little towards the target. The table did this with
        # Q += alpha * (target - Q). Here the optimizer adjusts all the weights.
        # Huber loss is like squared error, but calmer about a few very wrong guesses.
        loss = nn.functional.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=10)
        self.optimizer.step()
        return {"loss": loss.item(), "q_value": q_values.mean().item()}


def best_action(network, observation):
    with torch.no_grad():
        return int(network(torch.from_numpy(observation)).argmax())


class TrainedAgent:
    """A saved network that plays its best. Has the same act() as the scripted agents."""

    FIRST_LAYER = "layers.0.weight"  # its shape tells how many numbers the agent sees

    def __init__(self, path):
        weights = torch.load(path, weights_only=True)
        self.observation_size = weights[self.FIRST_LAYER].shape[1]
        self.network = self._load_network(weights)

    def _load_network(self, weights):
        network = QNetwork(self.observation_size, len(Action))
        network.load_state_dict(weights)
        return network

    def act(self, town, me):
        observation = observe(town, me)
        if len(town.survivors) == 1 and self.observation_size == len(observation) + NUMBERS_ABOUT_OTHERS:
            # It learned with company and is now alone. Zeros mean: nobody else, hole not taken.
            observation = np.pad(observation, (0, NUMBERS_ABOUT_OTHERS))
        new_numbers = NUMBERS_ABOUT_PRICE * town.has_murder_price
        if len(observation) == self.observation_size + new_numbers:
            observation = observation[:self.observation_size]  # it learned without a price, and does not see it
        new_numbers += NUMBERS_ABOUT_AXES * town.has_axes
        if len(observation) == self.observation_size + new_numbers:
            observation = observation[:self.observation_size]  # it learned without axes
        if len(observation) != self.observation_size:
            raise SystemExit(f"This agent was trained to see {self.observation_size} numbers, but "
                             f"this config shows {len(observation)}. Use the --config it trained on. "
                             "If you did, what agents see has changed since: train a new one.")
        return best_action(self.network, observation)
