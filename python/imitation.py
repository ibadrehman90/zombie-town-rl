"""Starting PPO from a teacher: an agent that already plays well.

    copy_actions      the policy learns to do what the teacher does (behaviour cloning)
    warm_up_value     the value network learns how well that policy scores

A third part is in ppo.py: during training, a pull towards the teacher that fades to zero
(kickstarting). It protects what was copied at first. Later the agent is free to find
something better.
"""

import random

import numpy as np
import torch
from torch import nn

SLIP_CHANCE = 0.1
EPOCHS = 20
MINIBATCH_SIZE = 256


def copy_actions(env, agent, teacher, episodes):
    """Watch the teacher play, then train the policy to choose the same actions.

    Now and then a random action is played instead. The teacher still says what it would
    have done, so the policy also learns how to recover from places the teacher would never
    get into by itself. Returns (steps watched, share of actions the policy gets right).
    """
    observations, actions = [], []
    for _ in range(episodes):
        observation, _ = env.reset()
        done = False
        while not done:
            action = int(teacher.act(env.town, env.town.survivors[0]))
            observations.append(observation)
            actions.append(action)
            if random.random() < SLIP_CHANCE:
                action = random.randrange(env.action_space.n)
            observation, _, done, _, _ = env.step(action)

    observations = torch.from_numpy(np.array(observations, dtype=np.float32))
    actions = torch.tensor(actions)
    policy = agent.networks.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for _ in range(EPOCHS):
        for chosen in torch.randperm(len(actions)).split(MINIBATCH_SIZE):
            # Low when the policy gives the teacher's action a high chance.
            loss = nn.functional.cross_entropy(policy(observations[chosen]), actions[chosen])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        agreement = (policy(observations).argmax(dim=1) == actions).float().mean().item()
    return len(actions), agreement


def warm_up_value(play_batch, agent, batches):
    """Play with the copied policy and train only the value network.

    A fresh value network predicts nonsense. PPO would then praise and blame actions at
    random, and quickly ruin the policy it just copied.
    """
    for _ in range(batches):
        play_batch()
        agent.learn(value_only=True)
    agent.steps = 0  # training starts now
