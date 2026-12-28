# GPU training for myGym: measurements

Measured on 28 Dec 2026: RTX 5060 Ti 16 GB, i5-12400F (6 cores, 12 threads), Bullet 4 4.0.0-alpha, PyTorch 2.10.
Branch `gpu`, entry point `myGym/train_gpu.py`. The simulator's own gates are in `gpu_backend_spike.md`.

The trainings were run before the branch was rebased onto the `develop` commit that repairs the chain reward at a subgoal
switch (finding 1). They used `--switch_penalty 0`, which gives that repaired reward and is the default since the rebase.
The PyBullet trainings with `train.py` quoted for comparison are from before that commit, with the old reward and rollout buffer.

Task everywhere: `configs/AGM.json` (robot g1, action `joints_gripper` with 33 values, observation with 42 values, apple and tuna can).
"Reach" is the same config with `task_type` A. Success is always counted over whole episodes started from random object positions,
with actions sampled from the policy unless said otherwise (as `train.py` and `test.py` evaluate).

## Results in short

| | PyBullet, `train.py` | GPU, `train_gpu.py` |
|---|---|---|
| Training speed of one AGM training | 143 to 180 steps/s with nine trainings at once (one alone was not measured) | 207,000 steps/s (MultiPPO) and 287,000 steps/s (MultiACKTR) alone with 4,096 worlds, mean of 40 M steps |
| Reach, PPO | see "Runner against Stable-Baselines3" | 98 to 100 % after 150 updates, 30 to 50 s |
| AGM, MultiPPO | 2.0 % after 1 M steps (1.9 h); 13.7 % with the repaired buffer | 94.9 % after 40 M steps (3 seeds; 90 % reached after about 2 minutes) |
| AGM, MultiACKTR | 0.0 % after 1 M steps (1.6 h) | 95.7 % after 40 M steps (3 seeds) |
| The GPU-trained networks in PyBullet | | reach 97 %; AGM 92 % (MultiPPO) and 86 % (MultiACKTR), means of 3 seeds (see "Sim to sim") |

With the chain reward as it was before the repair (`--switch_penalty 1`) AGM does not train on the GPU either (below 6 %); the reason is the first finding below.

## Findings

### 1. The chain reward punished the start of `move`

In `envs/rewards.py` the reward of a step is the previous distance minus the current one. Until `Rewarder._start_stage` came
(`develop`, 28 Dec 2026), the previous distance stayed that of the old subgoal when a subgoal was solved and the next network took over. From `grasp` (end-effector to object, about 3 cm) to `move`
(object to goal, 30 to 60 cm) the first reward of `move` was therefore minus the object-goal distance. Recorded in PyBullet with a
scripted controller, before the repair:

| Episode | Reward of the first `move` step | Rewards of the steps around it | Return of the whole `move` stage |
|---|---:|---|---:|
| 0 | -0.398 | 0.008, 0.008, **-0.398**, 0.014 | 0.117 |
| 1 | -0.546 | 0.008, 0.008, **-0.546**, 0.013 | 0.121 |
| 2 | -0.276 | 0.008, 0.008, **-0.276**, 0.013 | 0.118 |

A perfect `move` earned the penalty back and 0.12 more (from closing the gripper further), and with discounting it was a loss.
A `grasp` network that looks ahead (its value target includes the value of the state after the switch) therefore learns not to
finish. That is what the networks trained on the GPU with that reward do: in 1,700 of 2,048 worlds the gripper stopped at
a "closed" measure of 0.158 to 0.175, where 0.15 would end the subgoal.

The PyBullet runs of 1 M steps (the comparison of MultiACKTR and MultiPPO from 27 Dec 2026) do not get that far, so the penalty is not what limits
them: played with mean actions (12 episodes each of two runs), 19 of 24 episodes end in `approach` and 5 in `grasp` with the
gripper half open and the arm away from the object. They are short of training. The penalty would stop them later.

The repaired reward starts a new subgoal from its own distance. Effect on the GPU, MultiPPO, 60 M steps, 4,096 evaluation episodes:

| Reward | Success | Subgoals finished |
|---|---:|---:|
| before the repair (`--switch_penalty 1`) | 0.8 % | 36 % |
| repaired (default) | 100 % | 100 % |

The GPU task follows `envs/rewards.py`: `unittest/test_gpu_task.py` compares the two step by step, and checks that
`--switch_penalty 1` differs from it by exactly that one term.

### 2. ACKTR needs momentum 0 with thousands of worlds

With 98,000 transitions per update, consecutive natural gradients point the same way. Momentum 0.9 then adds them up to ten times the
step that the KL limit allows for one update, and the policy falls apart after 100 to 150 updates. Reach, 4,096 worlds:

| ACKTR setting | Success |
|---|---:|
| momentum 0.9 (as in `train.py`), learning rate 0.25, KL limit 0.001 | 0 % after 20 M steps |
| momentum 0.9, other learning rates, KL limits, damping, value weight, GAE lambda (7 settings) | 0 to 8 % |
| **momentum 0**, learning rate 0.25, KL limit 0.001 | 98.3 % after 30 M steps |
| momentum 0, learning rate 0.1, KL limit 0.003, constant | 94.4 % |
| momentum 0, learning rate 0.25, KL limit 0.01 | 87.0 % |

The `parallel` preset of the runner uses momentum 0; the `sb3` preset keeps 0.9.

### 3. Action noise: no entropy bonus, normalised actions

- The rewards of a step are of the order of 0.001. An entropy bonus of 0.01 (rsl_rl's default) outweighs them, and because the
  actions are clipped nothing holds the noise back: the standard deviation grew from 1 to 170 in 60 M steps and training collapsed.
  Default for `--env bullet4`: entropy coefficient 0.
- The action holds angles (±2.6 rad), speed limits (0 to 1 rad/s) and force limits (0 to 300 N·m). With `--normalize_actions 1`
  (default for `--env bullet4`) the network's outputs -1 to 1 are stretched to each element's range, and the noise starts at 0.5.
  The export to `train.py`'s format folds the stretch into the last layer, so the exported network gives the action itself.

### 4. One network for the whole chain does not learn AGM

PPO with one network: 0 % success in all 3 seeds, a third of the subgoals. The observation does not say which subgoal is active.

### 5. Two properties of the PyBullet environment

- The motor's `force` limit acts in each of the 20 sub-steps, so the torque limit is 20 times the action's value (`gpu_backend_spike.md`).
- `getLinkState` returns the link pose from one sub-step before the joint angles of the same observation: the end-effector position
  in the observation lags by up to 0.3 mm at full speed.

## Speed

### Reach

PPO, 24 steps per world and update, 150 updates. Six PyBullet trainings were running on the CPU at the same time.

| Worlds | Training steps/s | Steps in 150 updates | Time | Success after it |
|---:|---:|---:|---:|---:|
| 256 | 31,000 | 0.9 M | 30 s | 96.5 % |
| 1,024 | 115,000 | 3.7 M | 32 s | 100 % |
| 4,096 | 392,000 | 14.7 M | 38 s | 98.2 % |
| 8,192 | 590,000 | 29.5 M | 50 s | 99.9 % |

Where a step of 4,096 worlds goes (ms):

| Part | Random commands | Trained AGM networks |
|---|---:|---:|
| Simulator | 1.2 | 4.5 to 8.6 |
| Rest of the environment: state copies 0.9, observation with link poses 0.9, servo commands 0.4, reward 0.3, resets up to 1.5 | 3.1 | 2.9 to 3.9 |
| **Environment step** | **4.3** | **7.4 to 12.5** |
| Networks (3, routed by subgoal) | 0.5 | 0.5 |

The learner takes 0.04 s (PPO, one network) to 0.11 s (three networks) per update of 98,000 transitions; a rollout takes 0.1 to 0.3 s.
With trained networks the simulator's contact solver is the largest part: the arms rest on the table and the held object sits inside the hand's collision shape.

### AGM, one training alone

MultiPPO and MultiACKTR with three networks. Three PyBullet trainings were running on the CPU at the same time.

| Algorithm | Worlds | Updates | Training steps/s | Success after it |
|---|---:|---:|---:|---:|
| MultiPPO | 1,024 | 100 | 65,000 | 2 % |
| MultiPPO | 4,096 | 407 (40 M steps, 193 s) | 207,000 | 98.2 % |
| MultiPPO | 8,192 | 100 | 395,000 | 41 % |
| MultiPPO | 16,384 | 50 | 591,000 | 0 % |
| MultiACKTR | 4,096 | 407 (40 M steps, 140 s) | 287,000 | 96.3 % |

Steps get more expensive as the networks learn: the MultiPPO run with 4,096 worlds starts at 350,000 steps/s and ends at 207,000.
The short runs with other world counts are therefore not comparable with the whole training in the second row.

### Several trainings at once on the one card

AGM, MultiPPO, 4,096 worlds each; speed during updates 10 to 40, the cheap start of a training.

| Trainings at once | Steps/s each | Steps/s in total | Utilisation of the card |
|---:|---:|---:|---:|
| 1 | 434,000 | 434,000 | 38 % |
| 2 | 284,000 | 567,000 | 76 % |
| 3 | 224,000 | 671,000 | 88 % |
| 4 | 164,000 | 658,000 | 89 % |

- The card is full from three trainings on; more trainings share the same total.
- Over whole trainings the same holds: three at once ran at 127,000 to 158,000 steps/s each (431,000 in total), against 207,000 and 287,000 alone.
- These four rows were measured with three PyBullet trainings on the CPU. With the CPU free, one training alone reached 492,000 steps/s in the same window: one training keeps one CPU thread busy, and that thread limits it.
- 6, 8 and 12 at once were not measured. Twelve would need about 21 GB of host RAM (see below) on a machine with 15.8 GB.

## Memory

One AGM training, memory of its process on the card (`nvidia-smi`) and in host RAM (proportional set size), short runs of 12 to 60 updates:

| Worlds | MultiPPO, card | MultiPPO, host RAM | MultiACKTR, card |
|---:|---:|---:|---:|
| 256 | 0.33 GB | 1.73 GB | |
| 1,024 | 0.42 GB | 1.74 GB | 0.52 GB |
| 2,048 | 0.61 GB | 1.75 GB | |
| 4,096 | 0.84 GB | 1.78 GB | 1.22 GB |
| 8,192 | 1.35 GB | 1.80 GB | |
| 16,384 | 2.51 GB | 1.91 GB | 3.82 GB |
| 32,768 | 4.70 GB | 2.12 GB | |
| 65,536 | 8.24 GB | 2.54 GB | |

- On the card: about 0.3 GB fixed and 0.13 GB per 1,000 worlds for MultiPPO, 0.21 GB per 1,000 worlds for MultiACKTR. PPO with one network: 0.77 GB at 4,096 worlds.
- Over a whole training of 40 M steps the peak is a little higher: 0.90 GB (MultiPPO) and 1.28 GB (MultiACKTR) at 4,096 worlds.
- Host RAM is about 1.7 GB per training process whatever the number of worlds. On this machine (15.8 GB) it limits the number of trainings at once before the card does.
- Reading `/proc/<pid>/smaps_rollup` of a training every second slowed it down by a fifth or more, so the speeds of these runs are not used.

## Learning AGM on the GPU

Three seeds each of `train_gpu.py --env bullet4 -cfg configs/AGM.json -a <algo> -n 4096 -s 40000000 -sd <seed>`:
4,096 worlds, 40 M steps, default settings, three runs at a time on the one GPU.

![Learning curves of MultiPPO, MultiACKTR and PPO on AGM](gpu_agm_learning_curves.png)

| | MultiPPO | MultiACKTR | PPO, one network |
|---|---|---|---|
| Success %, 4,096 episodes (seed 1 / 2 / 3) | 94.9 (86.5 / 98.7 / 99.6) | 95.7 (95.0 / 97.1 / 94.9) | 0.0 (0.0 / 0.0 / 0.0) |
| Subgoals finished % | 98.2 (95.3 / 99.5 / 99.8) | 98.5 (98.3 / 99.0 / 98.3) | 30.1 (33.3 / 33.3 / 23.7) |
| Mean episode length, steps | 460 | 515 | 1,024 |
| Steps until 90 % success in training, millions | 19.7 / 13.8 / 14.7 | 35.4 / 26.5 / 25.6 | not reached |
| Minutes until then | 2.1 / 2.0 / 1.9 | 3.8 / 3.3 / 2.7 | |
| Run time for 40 M steps, minutes | 5.3 | 4.6 | 4.3 |

One more MultiPPO run (seed 0, 60 M steps): 100 % success with sampled actions, 98.2 % with mean actions.

## Sim to sim: the GPU-trained networks in PyBullet

`python test_gpu.py -l <run> --env pybullet` runs the same networks in the PyBullet environment (worker processes).

| Networks | In Bullet 4 | In PyBullet |
|---|---:|---:|
| Reach, PPO, 20 M steps | 100 % (1,024 episodes) | 96.9 % (96 episodes) |
| AGM, MultiPPO, seed 0, 60 M steps | 100 % (4,096 episodes) | 100 % (102 episodes) |
| The same, exported with `python -m myGym.gpu.export` and run with `test.py` | | 20 of 20 episodes |
| AGM, MultiPPO, 40 M steps, seeds 1 / 2 / 3 | 86.5 / 98.7 / 99.6 % (4,096 episodes) | 80.4 / 98.0 / 98.0 % (102 episodes) |
| AGM, MultiACKTR, 40 M steps, seeds 1 / 2 / 3 | 95.0 / 97.1 / 94.9 % (4,096 episodes) | 95.1 / 79.4 / 82.4 % (102 episodes) |

MultiPPO loses 3 points on average in PyBullet (94.9 to 92.1 %), MultiACKTR 10 points (95.7 to 85.6 %): two of its three runs
drop by 12 to 18 points. With 102 episodes one result is uncertain by about 3 to 4 points, so those two drops are real.
Why MultiACKTR's networks carry over worse was not looked into.

How close the two simulators are (`unittest/test_gpu_task.py`): the actions of scripted PyBullet episodes, replayed in Bullet 4 from the
same start, move the end-effector along the same path within 1 mm on average (5 mm at most), the subgoals switch within one step of
PyBullet's, and the episodes end within one step of PyBullet's 250 to 350. The reward code gives PyBullet's rewards to 1e-7 for the
recorded observations.

## Runner against Stable-Baselines3

The same task in PyBullet, trained once with `train.py` (Stable-Baselines3 PPO) and once with the new runner through its PyBullet
adapter (`train_gpu.py --env pybullet --preset sb3`, the same PPO settings): reach, 512-step episodes, 1 M steps, 3 seeds, six runs at once.

| | Stable-Baselines3 | Runner |
|---|---|---|
| Return of training episodes at the end (seed 1 / 2 / 3) | 0.29 / 0.30 / 0.26 | 0.26 to 0.34 / 0.06 to 0.29 / 0.26 to 0.29 |
| Mean length of training episodes at the end, steps | 391 / 401 / 391 | 270 to 365 / 305 to 392 / 274 to 366 |
| Success in the last three evaluations, 20 episodes each | 40 / 42 / 33 % | 63 / 55 / 70 % |
| Training steps/s | 213 to 222 | 181 to 201 |

The runner learns the task at least as well. The success rows are not like for like: `train.py` evaluates with sampled actions,
the runner evaluated with mean actions in these runs. The return and length rows compare the same thing, with the runner's numbers
taken from the last five log lines (few episodes each, hence the ranges). An evaluation of the six final networks in one way was not made.

## What differs from the PyBullet environment

- A new episode starts with the object at rest on the table at a random place of its sampling area. PyBullet drops it from the sampled height and waits 100 steps.
- Only the seven right-arm links of g1 collide.
- A held object is put to the end-effector position before and after the simulation step; PyBullet pins it with a constraint. Both report it where the end-effector was before the step.
- Not ported: predicates, rotation rewards (R, T), several objects, distractors, cameras, other robots and action modes.
