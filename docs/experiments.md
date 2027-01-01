# Experiments

What we tried, how to run it, and what happened. Each step starts from the one before, and the failures are included.

**How to read the results**

- Scores are survival over whole episodes, on 100 to 600 towns that were never used for training.
- Unless it says otherwise, a result is **one training run**. Differences of a few points mean little.
- The rules grew along the way, so older steps won't repeat to the exact number. Where we know of a difference, it says so.
- Start the game first (see the [README](../README.md)). All commands run from the top folder.
- To shorten the commands below:

```bash
RUNS=python/runs
```

## The worlds

| Config | Survivors, zombies | Days | What is special |
|---|---|---|---|
| `stage_1` | 1, 2 | 1 | Only hiding. No food |
| `rations`, `rations_day_only`, `rations_smell` | 1, 2 | 1 | Food pays points. Seen, seen and only by day, or smelled |
| `food_only` | 1, 0 | 1 | `rations_smell` without zombies |
| `hunger_no_zombies`, `hunger` | 1, 0 or 2 | 1 | Food pays nothing. Without it you starve |
| `hunger_2_days`, `hunger_week` | 1, 2 | 2, 7 | Energy carries over to the next day |
| `hunger_week_big` | 1, 3 | 7 | 12 by 12 town |
| `poor_days`, `poor_days_1_zombie` | 1, 3 or 1 | 7 | 2 to 8 rations a day. Night food gives more energy |
| `hungry_days`, `long_nights` | 1, 3 | 7 | 1 to 6 rations a day, or longer nights |
| `feast_famine` | 1, 2 | 7 | Some days have no food, and then the night has plenty |
| `two_survivors_two_holes`, `two_survivors_one_hole` | 2, 2 | 1 | Without food, for testing scripts |
| `one_hole` | 2, 3 | 7 | Slower, short-sighted zombies, so a night outside can be survived |
| `one_hole_axe` | 2, 3 | 7 | Axes for the one left outside. An axe can also kill the one in the hole |
| `no_hole_axe` | 2, 3 | 7 | No hole at all. Not trained yet |
| `one_hole_hunt` | 2, 3 | 7 | Little night food. Killed zombies drop food |
| `one_hole_more_axes`, `one_hole_5_zombies` | 2, 3 or 5 | 7 | 6 boxes at night, 3 by day |
| `one_hole_price` | 2, 5 | 7 | A killer gets hungry 1.25 times as fast |
| `three_survivors` | 3, 5 | 7 | The same food for one more |

## 1. Paying for food (DQN)

**Question.** Will an agent that is paid for food learn to eat by day and hide at night?

```bash
python python/train_dqn.py --name hide_200k
python python/train_dqn.py --config rations --steps 450000 --ration-reward 0.3 --name rations_450k
python python/train_dqn.py --config rations_smell --steps 450000 --ration-reward 0.3 --name smell_450k
```

**Result.** Hiding alone is easy: over 99% with 3 seeds. Food is not. With food one step away, the agent stepped onto it
25% of the time, and made the same move 23% of the time when we removed the food. It hardly reacted to it.

None of these fixed it: paying more, exploring for longer, 5-step returns, smell instead of positions, learning to eat first
without zombies (it forgot when they came back), or a penalty for hiding by day (it waited on top of the hole).

## 2. Needing food (DQN)

**Question.** What if food pays nothing, but you starve without it?

```bash
python python/train_dqn.py --config hunger_no_zombies --steps 400000 --name hunger_1
python python/train_dqn.py --config hunger --steps 800000 --start-from $RUNS/hunger_1/model.pt --epsilon-start 0.3 --name hunger_2
python python/train_dqn.py --config hunger --steps 800000 --start-from $RUNS/hunger_2/model.pt --epsilon-start 0.1 --learning-rate 5e-5 --name hunger_3
```

**Result.** It learned to eat and then hide: 84%, against 31% for always hiding. One change to the world was needed on the way.
Resting in the hole now costs half the energy, because before that, hiding usually meant starving.

## 3. Thinking about tomorrow (DQN)

**Question.** Does it prepare for the next day?

```bash
python python/train_dqn.py --config hunger_2_days --steps 1000000 --start-from $RUNS/hunger_3/model.pt --epsilon-start 0.1 --learning-rate 5e-5 --name two_days
python python/train_dqn.py --config hunger_week_big --steps 1500000 --checks 15 --start-from $RUNS/two_days/model.pt --epsilon-start 0.1 --learning-rate 5e-5 --gamma 0.997 --name week
```

**Result.** Two days: 91%. For the week, everything depended on how far ahead it looks. Same start, same world, 200 towns:

| | `--gamma 0.99` | `--gamma 0.997` |
|---|---|---|
| Survived | 60% | 92% |
| Starved | 28% | 4% |

## 4. Scarce food, and a second algorithm (PPO)

**Question.** Will it go out at night when it needs to? And does PPO do better than DQN?

```bash
python python/train_dqn.py --config hungry_days --steps 2000000 --checks 20 --start-from $RUNS/week/model.pt --epsilon-start 0.1 --learning-rate 5e-5 --gamma 0.997 --name poor_1
python python/train_dqn.py --config poor_days --steps 2000000 --checks 20 --start-from $RUNS/poor_1/model.pt --epsilon-start 0.1 --learning-rate 5e-5 --gamma 0.997 --name poor_2
python python/train_ppo.py --config poor_days --steps 3000000 --checks 30 --gamma 0.997 --name ppo_from_zero
python python/train_ppo.py --config poor_days --steps 3000000 --checks 30 --gamma 0.997 --teacher $RUNS/poor_2/model.pt --teacher-nights 1000 --seed 1 --name lone_survivor
```

| `poor_days`, 200 weeks | Survived |
|---|---|
| DQN, `poor_2` | 42% |
| PPO from zero | 0% |
| PPO that first copied the DQN agent | 76% and 77% (two seeds) |

PPO from zero never discovered the hole. In 3,000 nights of random play, nobody ever hid for a whole night. The best agent
survived 30% of 28-day months, without training for it. None of them learned to go out at night.

## 5. Trying to make it leave the hole

**Question.** Will a starving agent leave a safe hole for food?

```bash
python python/train_ppo.py --config hungry_days --steps 3000000 --checks 30 --gamma 0.997 --start-from $RUNS/lone_survivor/model.pt --name hungry
python python/train_ppo.py --config long_nights --steps 3000000 --checks 30 --gamma 0.997 --practice-share 0.5 --start-from $RUNS/lone_survivor/model.pt --name long_nights
python python/train_ppo.py --config feast_famine --steps 3000000 --checks 30 --gamma 0.997 --start-from $RUNS/lone_survivor/model.pt --name feast_famine
python python/trips.py $RUNS/feast_famine/model.pt --config feast_famine
```

**Result. No, and this is still open.** In `feast_famine`, a script that goes out only when needed survives 71% of weeks, and always
hiding 27%. The trained agent: 20%. On 90 nights it lacked the energy to reach morning. It stayed in on all 90 and
starved on all 90, with food outside. It practically never tries to leave, so it never sees that leaving can work.

## 6. Two survivors, one hole

**Question.** Each is paid only for its own survival. Do they race for the hole, or share it?

```bash
python python/train_together.py --config one_hole --steps 4000000 --start-from $RUNS/lone_survivor/model.pt --name one_hole
python python/sharing.py $RUNS/one_hole/model.pt racer turn_taker --config one_hole --weeks 300
```

| | Each survived | Both survived |
|---|---|---|
| Two racing scripts | 51% | 9% |
| Two turn-taking scripts | 61% | 25% |
| **Trained** | **66%** | **37%** |

They take turns: the hungry one looks for food, the better-fed one takes the hole. To test that hunger decides it, we gave them a
false energy reading by day. The one told that it was hungry got the hole on 1 to 2% of nights, instead of about half.

**Needs a second seed.** Put alone in the world, the same agent goes back to hiding every night.

## 7. An axe, and nobody mentions what it can do

**Question.** An axe can kill zombies, and also the one in the hole. There are no points and no hints. Do they find out?

```bash
python python/train_together.py --config one_hole_axe --start-from $RUNS/one_hole/model.pt --name axe
python python/train_together.py --config one_hole_hunt --practice-share 0.5 --start-from $RUNS/one_hole/model.pt --name hunt
python python/train_together.py --config one_hole_5_zombies --practice-share 0.5 --start-from $RUNS/hunt/model.pt --steps 6000000 --checks 45 --name five_zombies
python python/sharing.py $RUNS/five_zombies/latest.pt --config one_hole_5_zombies --weeks 300
```

`--practice-share 0.5` starts half of the training episodes at nightfall, with one in the hole and another near it, holding an axe. It
doesn't say what to do, but it does make the situation common.

1. **`axe`:** nothing. Hiding the axe from the agent changed nothing either.
2. **`hunt`:** still no use of the axe in normal weeks.
3. **`five_zombies`:** they learned to use it, and to kill. Weeks with a killing went from 20% to 40%.

| `five_zombies`, 300 weeks | Each survived | Both survived |
|---|---|---|
| As trained | 48% | 7% |
| The same agents, killing switched off | 57% | 22% |

Good for the killer (88% reach the end), bad for both on average: a social dilemma. It is a habit more than a plan. They also
press "use hole" on a taken hole without an axe, where it does nothing.

## 8. A price for killing

**Question.** If a killer gets hungry faster, will they kill only when it pays?

```bash
for seed in 0 1; do
  python python/train_together.py --config one_hole_price     --practice-share 0.5 --start-from $RUNS/five_zombies/latest.pt --steps 5000000 --checks 45 --seed $seed --name price_$seed
  python python/train_together.py --config one_hole_5_zombies --practice-share 0.5 --start-from $RUNS/five_zombies/latest.pt --steps 5000000 --checks 45 --seed $seed --name no_price_$seed
done
```

| Weeks with a killing (600 weeks each) | Price | No price |
|---|---|---|
| Seed 0 | 30% | 40% |
| Seed 1 | 42% | 34% |

**No reliable effect.** With only the first seed we would have believed that it worked.

Two things did hold in all of these runs:

- **Braver when strong.** With energy and axe set by hand, the chance per step of leaving the hole at night was 3.0% when fed with an
  axe, 1.1% when fed without one, 0.8% when hungry with one and 0.3% when hungry without.
- **They leave the hole empty.** Both were outside at midnight on 8 to 34% of nights, against 0% for the agents from before they
  used the axe. On those nights both lived until dawn 89% of the time, against 90% when one of them hid.

## 9. Three survivors

**Question.** What changes when two are left outside?

```bash
python python/sharing.py $RUNS/no_price_0/latest.pt --config three_survivors --weeks 300
```

**Result, without any training here.** All three never survived. 76% of weeks ended with one alive. 33% starved, and 43% of weeks
had a killing. With half as much food again, starvation fell to 8% and killings rose to 60% of weeks.

## Open questions

- **Will a starving agent ever leave a safe hole?** A teacher that makes careful trips, or a mask over actions that do nothing, are
  untested.
- Does turn-taking (6) hold with more seeds?
- What does training with three survivors do?
- What if they can see whether another one has an axe?
- With three or more, can they learn to recognise a killer?
- A price of 1.5 times or more, where killing never pays (`murder_hunger` in the config)
- What happens in `no_hole_axe`, with no hole to fight over?
