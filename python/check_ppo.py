"""Does the PPO code learn at all? Tests it on CartPole, without the game.

    python python/check_ppo.py

CartPole is a tiny, well-known problem: keep a pole upright for up to 500 steps. Random
play lasts about 20. If PPO fails here, the bug is in the algorithm. If it works here but
not in the town, look at the town, the reward or the settings. Testing a new algorithm on
something easy first can save days.
"""

import gymnasium
import numpy as np
import torch

from dqn import best_action
from ppo import PPOAgent, Settings, advantages_of

STEPS = 60_000
GOOD_SCORE = 400


def check_advantages():
    """Two short episodes, worked out by hand."""
    result = advantages_of(rewards=[1, 1, 5], values=[0.5, 2.0, 3.0],
                           terminated=[False, True, True], gamma=0.5, gae_lambda=0.5)
    # Step 3 ends its episode: 5 - 3 = 2.
    # Step 2 also ends one:    1 - 2 = -1, with nothing from step 3.
    # Step 1:                  1 + 0.5 * 2 - 0.5 = 1.5, plus 0.25 * -1 = 1.25.
    assert np.allclose(result, [1.25, -1, 2]), result
    print("ok: advantages match the ones worked out by hand")


def average_score(env, agent, episodes=20):
    total = 0
    for i in range(episodes):
        observation, _ = env.reset(seed=10_000 + i)
        done = False
        while not done:
            observation, reward, terminated, truncated, _ = env.step(
                best_action(agent.networks.policy, observation))
            done = terminated or truncated
            total += reward
    return total / episodes


def check_learning(seed):
    torch.manual_seed(seed)
    env = gymnasium.make("CartPole-v1")
    agent = PPOAgent(4, 2, Settings(steps_per_batch=2_048), STEPS)
    before = average_score(env, agent)
    observation, _ = env.reset(seed=seed)
    while agent.steps < STEPS:
        observation, reward, terminated, truncated, _ = env.step(agent.act(observation))
        done = terminated or truncated
        agent.remember(reward, done)
        if done:
            observation, _ = env.reset()
        if agent.is_ready_to_learn():
            agent.learn()
    after = average_score(env, agent)
    print(f"{'ok' if after >= GOOD_SCORE else 'FAILED'}: seed {seed}, CartPole score"
          f" {before:.0f} before, {after:.0f} after (the most is 500)", flush=True)


if __name__ == "__main__":
    check_advantages()
    for seed in range(3):
        check_learning(seed)
