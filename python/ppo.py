"""PPO: learn what to do directly, instead of learning what each action is worth.

Read from top to bottom. It has three parts:

    ActorCritic    two networks: the policy chooses, the value network predicts
    Batch          whole episodes played with the current policy
    PPOAgent       act(), remember() and learn()

DQN learns Q-values and takes the highest. PPO learns the chance of taking each action:

    it went better than predicted   ->  make those actions more likely
    it went worse than predicted    ->  make them less likely
    either way                      ->  only a small change at a time

"Better than predicted" is called the advantage. "Only a small change" is the P in PPO.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from dqn import TrainedAgent


@dataclass
class Settings:
    """Every number that affects learning. Saved with each run, so it can be repeated."""

    gamma: float = 0.99  # how much a reward one step later is worth
    gae_lambda: float = 0.95  # 0 trusts the value network, 1 trusts only real rewards
    learning_rate: float = 3e-4  # how far each update moves the networks; falls to 0
    steps_per_batch: int = 4_096  # play at least this many steps before learning
    epochs: int = 6  # how many times to go through each batch
    minibatch_size: int = 256  # how many steps each update learns from
    clip: float = 0.2  # a chance may change by about 20% per batch
    entropy_bonus: float = 0.01  # rewards staying unsure, which keeps it exploring

    # Only with a teacher: how strongly to pull the policy towards what it would do.
    teacher_pull: float = 0.0
    teacher_fade_share: float = 0.5  # the pull is gone after this share of training


def make_network(inputs, outputs, output_scale):
    """The same size as the DQN's network, so a comparison is about the algorithm."""
    network = nn.Sequential(
        nn.Linear(inputs, 128), nn.Tanh(),
        nn.Linear(128, 128), nn.Tanh(),
        nn.Linear(128, outputs),
    )
    for layer in network:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, 2 ** 0.5)
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(network[-1].weight, output_scale)
    return network


class ActorCritic(nn.Module):
    def __init__(self, observation_size, action_count):
        super().__init__()
        # The actor: one score per action. A higher score means a higher chance. It starts
        # with scores near 0, so at first every action is about equally likely.
        self.policy = make_network(observation_size, action_count, output_scale=0.01)
        # The critic: one number, the total reward it expects from here on.
        self.value = make_network(observation_size, 1, output_scale=1.0)


@dataclass
class Batch:
    """What happened since the last update. PPO throws it away after learning from it,
    because it describes how the old policy played. DQN keeps its memories much longer."""

    observations: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    log_chances: list = field(default_factory=list)  # log of the chance each action had
    rewards: list = field(default_factory=list)
    terminated: list = field(default_factory=list)
    teacher_actions: list = field(default_factory=list)  # what the teacher would have done


class PPOAgent:
    def __init__(self, observation_size, action_count, settings, total_steps):
        self.settings = settings
        self.total_steps = total_steps
        self.steps = 0
        self.networks = ActorCritic(observation_size, action_count)
        self.optimizer = torch.optim.Adam(self.networks.parameters(),
                                          lr=settings.learning_rate, eps=1e-5)
        self.batch = Batch()

    def load(self, path):
        """Start with what an earlier PPO agent learned.

        If this agent sees more numbers than that one did, the new ones come last and start
        with a weight of 0. So it plays exactly as before, and can learn to use them.
        """
        weights = torch.load(path, weights_only=True)
        for name in ("policy.0.weight", "value.0.weight"):
            new_inputs = self.networks.state_dict()[name].shape[1] - weights[name].shape[1]
            weights[name] = nn.functional.pad(weights[name], (0, new_inputs))
        self.networks.load_state_dict(weights)

    def teacher_pull(self):
        """How strongly the teacher pulls now. Falls to 0 during training."""
        s = self.settings
        progress = min(self.steps / (s.teacher_fade_share * self.total_steps), 1.0)
        return s.teacher_pull * (1 - progress)

    def choose(self, observation):
        """Draw an action by its chance. There is no epsilon: an unsure policy explores
        by itself, and explores less as it becomes sure. Returns (action, log of its chance)."""
        with torch.no_grad():
            choice = Categorical(logits=self.networks.policy(torch.from_numpy(observation)))
            action = choice.sample()
        return action.item(), choice.log_prob(action).item()

    def act(self, observation):
        """Choose an action, and add it to the batch."""
        action, log_chance = self.choose(observation)
        self._add(observation, action, log_chance)
        return action

    def _add(self, observation, action, log_chance):
        self.batch.observations.append(observation)
        self.batch.actions.append(action)
        self.batch.log_chances.append(log_chance)

    def remember(self, reward, terminated, teacher_action=0):
        """Add what came of the last act()."""
        self.batch.teacher_actions.append(teacher_action)
        self.batch.rewards.append(reward)
        self.batch.terminated.append(terminated)
        self.steps += 1

    def add_life(self, life):
        """Add everything one survivor did in an episode: a list of (observation, action,
        log_chance, reward). With several survivors each life goes in whole, one after the
        other, because the advantage of a step depends on what the same survivor did next."""
        for i, (observation, action, log_chance, reward) in enumerate(life):
            self._add(observation, action, log_chance)
            self.remember(reward, terminated=i == len(life) - 1)

    def is_ready_to_learn(self):
        """Enough steps, and the last episode is over, so every result is known."""
        return len(self.batch.rewards) >= self.settings.steps_per_batch and self.batch.terminated[-1]

    def learn(self, value_only=False):
        """Improve both networks with the batch, then empty it.

        Returns what the update looked like, for the log.
        """
        s = self.settings
        observations = torch.from_numpy(np.array(self.batch.observations, dtype=np.float32))
        actions = torch.tensor(self.batch.actions)
        teacher_actions = torch.tensor(self.batch.teacher_actions)
        pull = self.teacher_pull()
        old_log_chances = torch.tensor(self.batch.log_chances)
        with torch.no_grad():
            values = self.networks.value(observations).squeeze(1).numpy()
        advantages = advantages_of(self.batch.rewards, values, self.batch.terminated,
                                   s.gamma, s.gae_lambda)
        # What the value network should have predicted.
        returns = torch.from_numpy(advantages + values)
        advantages = torch.from_numpy(advantages)

        # Smaller steps towards the end of training, to settle down.
        # Measured from when this batch began.
        progress = min((self.steps - len(actions)) / self.total_steps, 1.0)
        for group in self.optimizer.param_groups:
            group["lr"] = s.learning_rate * (1 - progress)

        updates = []
        for _ in range(s.epochs):
            for chosen in torch.randperm(len(actions)).split(s.minibatch_size):
                if len(chosen) > 1:
                    updates.append(self._update(
                        observations[chosen], actions[chosen], old_log_chances[chosen],
                        advantages[chosen], returns[chosen], teacher_actions[chosen],
                        pull, value_only))
        self.batch = Batch()
        return {name: float(np.mean([u[name] for u in updates])) for name in updates[0]}

    def _update(self, observations, actions, old_log_chances, advantages, returns,
                teacher_actions, pull, value_only):
        s = self.settings
        # Only the comparison between steps matters, so give them a common scale.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # How much more likely is each action now than when it was played? 1 is unchanged.
        choice = Categorical(logits=self.networks.policy(observations))
        log_ratio = choice.log_prob(actions) - old_log_chances
        ratio = log_ratio.exp()

        # Make good actions more likely and bad ones less, but stop gaining from it once
        # the chance has moved by `clip`. The batch says little about a very different policy.
        clipped_ratio = ratio.clamp(1 - s.clip, 1 + s.clip)
        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        predicted = self.networks.value(observations).squeeze(1)
        value_loss = nn.functional.mse_loss(predicted, returns)

        # Entropy says how unsure the policy is. A small bonus stops it from settling on
        # one habit too early.
        entropy = choice.entropy().mean()

        loss = 0.5 * value_loss
        if not value_only:
            loss = loss + policy_loss - s.entropy_bonus * entropy
        if pull > 0 and not value_only:
            # Low when the policy gives the teacher's action a high chance.
            loss = loss + pull * nn.functional.cross_entropy(choice.logits, teacher_actions)
        self.optimizer.zero_grad()
        loss.backward()
        # Each network gets its own limit, so a large value error cannot shrink the
        # policy's step.
        for network in [self.networks.value] if value_only else [self.networks.policy, self.networks.value]:
            nn.utils.clip_grad_norm_(network.parameters(), max_norm=0.5)
        self.optimizer.step()
        return {
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "value": predicted.mean().item(),
            "policy_change": ((ratio - 1) - log_ratio).mean().item(),  # approximate KL
        }


def advantages_of(rewards, values, terminated, gamma, gae_lambda):
    """How much better each step went than the value network predicted (GAE).

    The surprise of one step is: reward + gamma * next value - value. An action also
    deserves credit for later surprises, but less and less: gamma * gae_lambda per step.
    Working backwards, each step adds its own surprise to what follows it.
    """
    advantages = np.zeros(len(rewards), dtype=np.float32)
    next_value = next_advantage = 0.0
    for i in reversed(range(len(rewards))):
        if terminated[i]:  # nothing comes after the end of an episode
            next_value = next_advantage = 0.0
        surprise = rewards[i] + gamma * next_value - values[i]
        advantages[i] = surprise + gamma * gae_lambda * next_advantage
        next_value, next_advantage = values[i], advantages[i]
    return advantages


class TrainedPPOAgent(TrainedAgent):
    """A saved policy that always takes its most likely action."""

    FIRST_LAYER = "policy.0.weight"

    def _load_network(self, weights):
        networks = ActorCritic(self.observation_size, weights["policy.4.weight"].shape[0])
        networks.load_state_dict(weights)
        return networks.policy
