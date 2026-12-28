# ProtoAction experiment: classical PPO against MultiPPO with ProtoActions

This folder runs the experiment described in `ProtoAction_training_strategy.md`: does MultiPPO with
ProtoActions (curriculum and pretrained submodules) beat classical PPO when both get the same number
of environment steps? Three methods are trained on three tasks with seven seeds each:

| Method | Networks | Reward | Training |
|---|---|---|---|
| `ppo`: PPO classical | one per task | written by hand (`HandcraftedReward` in `envs/rewards.py`) | each task from scratch |
| `scratch`: MultiPPO from scratch | one per ProtoAction of the task | protorewards | each task from scratch |
| `protoaction`: MultiPPO ProtoAction | one per ProtoAction, kept in a library | protorewards | curriculum A → AG → AGM → AGR, then AGMR assembled and fine-tuned |

Tasks: **AGM** grasp the object and carry it to the target position, **AGR** grasp it and turn it to
the target pose, **AGMR** carry it to the position, then turn it. AGMR is the composition; the
curriculum never trains it before it is assembled.

## Running it

From `myGym/myGym`, with the `mygym` conda environment:

```
python -m myGym.protoaction.experiment prepare --out trained_models/protoaction/<name>   # freeze setup, build curriculum, store scenes
python -m myGym.protoaction.experiment launch  --out trained_models/protoaction/<name>   # all 49 trainings, several at a time
python -m myGym.protoaction.experiment status  --out trained_models/protoaction/<name>   # progress and evaluations so far
python -m myGym.protoaction.experiment final   --out trained_models/protoaction/<name>   # 100-scene evaluation and exchange test
python -m myGym.protoaction.experiment report  --out trained_models/protoaction/<name>   # tables, statistics, figures
```

`prepare` copies the setup (`configs/protoaction_experiment.json`, changed with `--set key=value`) into
the folder as `setup.json`, with the commit and the uncommitted changes of the code (`code.diff`).
Nothing reads the config file after that, and a prepared folder is never prepared again.

`launch` starts one process per training (`python -m myGym.protoaction.run ...`), each with one
math thread, `--jobs` at a time (default: all logical CPUs), the long curriculum runs first. It can
be stopped and started again at any time: every run stores its networks and its place at each
evaluation step and goes on from there, a run is never trained by two processes at once (lock file),
and finished runs are skipped. `--only ppo:AGR --seeds 101,102` restricts what is run.

The simulator keeps 20 to 260 KB of memory at every episode reset (it loads the object anew), which
adds up to gigabytes once episodes get short. Give the launcher `--restart-above-mb N` (1250 for 12
trainings on 16 GB): a run whose process has grown beyond N MB stores its state and is started
again. It can do so every 16,384 steps (`restart_every`); at these places a new episode is started
in any case, so a run gives the same result however often it is started again (tested).

On this machine (12 logical CPUs, 16 GB) the 49 trainings run 12 at a time. The main runs took
52 h 10 min for the 315 M steps with their evaluations (about 1,680 steps per second in all), and
`final` took two hours more with seven processes.

Tests: `python unittest/test_protoaction.py` (thirteen groups in parallel, 10 GB of memory; 61 tests; `--serial` runs one group after another in about 13 minutes and 1.5 GB).

## What every method shares

Everything in `setup.json` is the same for the three methods:

- Robot `g1` (one arm, actuated gripper) under joint control (`joints_gripper`): 10 joint targets
  with their velocities and forces and 3 gripper joints, 33 numbers per action.
- Objects `apple`, `cube_holes`, `spatula`; the object starts at a random place on the table,
  the target is a see-through copy of the object at a random place and orientation above the table.
- Observation: object pose, target pose, gripper pose, joint angles, gripper joints, start pose.
- Episodes of at most 1024 steps; default `MlpPolicy` and PPO settings of Stable-Baselines3 with a
  rollout of 1024 steps; one environment per training.
- Seeds 1–7. Budget 4,997,120 steps per task (5 M rounded down to whole rollouts and evaluation
  intervals), 14,991,360 per seed.

## The five rules, and where the code keeps them

1. **Every step counts.** A run trains in chunks of whole rollouts and adds every one to
   `total_steps`. The curriculum has one budget of three task budgets; stages A and AG are paid from it.
2. **One goal test, apart from the reward** (`TaskModule.goal_test_passed`, `GymEnv.step`): the object
   within 5 cm of the target and, in chains with Rotate, turned to within 12° of its orientation. It
   ends the episode with success for every method. The reward never decides success in the tasks.
3. **One stored list of scenes per task** (`scenes/scenes_<chain>.json`, 100 scenes, the first 50 at
   each evaluation point). A scene is a seed of the scene generator; each evaluation episode checks
   that object, start pose and target pose come out as stored. Evaluation samples its actions from
   the policy with a generator seeded by the scene (see *Choices*), so a network and a scene always
   give the same episode, and it leaves the random generators of training untouched.
4. **Fixed checkpoints.** Networks are stored and evaluated every 499,712 steps; no "best" model is
   chosen. `final/best_model.zip` is only the file name myGym's loaders read; it holds the last networks.
5. **All seeds are reported**, and the setup, tolerances and expectations (below) were written down
   before the main runs.

## The curriculum (`curriculum.py`, `run.py`)

All chains over A, G, M, R up to length 3 are generated (84). Kept are those where the state each
primitive leaves satisfies what the next one needs (A, AG, AGM, AGR) and that the scripted controller
solves in simulation in at least 80 % of 20 random scenes. They are ordered so that each stage adds
one primitive; AGMR is withheld as the test chain.

A stage trains its chain with the networks of the library: the new primitive starts random, the
others arrive trained. In the AGR stage `approach` and `grasp` are frozen. Every 124,928 steps the
stage's chain is checked on its 50 stored scenes; the stage is left after 80 % on two checks in a
row, or when its share of the budget is used (A 1 M, AG 1.5 M, AGM 2.5 M, AGR 5 M; unused steps move
on). AGMR is then assembled, evaluated before any training, and fine-tuned with all steps that are
left. All three tasks are evaluated with the current networks at every evaluation point, at the
start and at the end of every stage, also tasks whose primitives are not trained yet. At the end of
the stages A and AG their own chain is evaluated on all its scenes as well (the stage checks stop
as soon as 80 % is out of reach).

## Step axes in tables and figures

For `ppo` and `scratch` a task is plotted against the steps of its own training. For `protoaction`
AGM is plotted against all steps of the curriculum (A and AG included), AGR and AGMR against the
steps of their own stage, where they start from networks trained earlier; a task whose stage was
left early keeps the result it left with. The battery puts all methods on one axis of all steps
spent, with the tasks learned in the order AGM, AGR, AGMR.

## Choices where the document left room

- **Rotate brings the held object to the target pose** (position and orientation), as the `rotate`
  protoreward of myGym does. AGR and AGMR therefore have the same goal test and scenes and differ
  in the chain.
- **The target has a random orientation in every chain** (up to ±30°, ±30°, ±60° about x, y, z), not
  only in chains with Rotate, so that a network sees the same kind of observation in every chain it
  is used in. Only chains with Rotate have to reach the orientation.
- **Evaluation samples its actions from the policy** (`"actions": "sampled"` under `evaluation` in
  the setup), as myGym's own evaluation and `test.py` do and as the policy acts in training. The
  sampling is seeded by the scene, so the result of a network on a scene is still fixed. The setup
  was first written with the mean action (`"mean"`, also what a setup without the entry gets), and
  the pilot was run that way. Its curves swung from one checkpoint to the next in a way the training
  episodes of the same runs did not. One cause seen in replays: a network that acts with its mean
  can come to rest just outside a distance that sampled actions cross. The same stored networks on
  the same 50 scenes,
  mean against sampled: classical PPO on AGM after 3.5 M steps 8 % against 36 % (34 % of its
  training episodes succeeded at that time); the curriculum's AGM chain after 3.4 M steps 26 %
  against 36 % for one seed (Approach passed in 35 against 46 of the 50 scenes) and 58 % against
  50 % for the other. The final evaluation runs both ways and the report shows both.
- **The stage chains A and AG end the old way**, by the reward's own success test with predicates;
  the goal test needs a carried object, which these chains do not have.
- **Switching between networks** is decided by the reward as before: the protoreward's own mark
  (85 % progress) and the predicates of myGym's configs (`GripperAt` after Approach, `GripperAt` and
  `IsHolding` after Grasp). The goal test is an absolute tolerance.
- **`GripperAt` holds within 10 cm** between gripper and object (`gripper_at_distance` in the setup):
  the distance within which a closed gripper takes the object in this simulator
  (`Robot.magnetize_object`), for every method. The simulator's own value is 2 cm from the centre of
  the object (`predicates.CLOSE`). That is tighter than the goal test, where the document expects
  the switching tolerances to be the looser ones, and it asks of the ProtoAction chains five times
  the precision classical PPO needs for the same grasp. With 2 cm the pilot's Approach passed in
  24 % of the scenes after its whole share of 1 M steps, while it reached the protoreward's mark in
  15 of 16 replayed episodes (see the pilot below). Leave the value out of the setup to get the
  simulator's 2 cm back.
- **The curriculum's shares of the budget** are not given in the document; the shares above sum to
  the budget of the first task for A + AG + AGM, so panel (a) charges the whole library to AGM.
- **Hand-crafted rewards** follow the legacy pick-and-place and pick-and-rotate rewards of the
  `mygym-3.7` branch (reward = how much a distance got shorter, object-to-goal weighted ten times),
  with a grasp bonus and a success bonus added because the gripper is actuated here.
- **Statistics**: Mann–Whitney U, two-sided, ProtoAction against classical PPO on each task, with
  Holm–Bonferroni over the three tasks.
- **Objects**: `mugycb` was dropped (it falls out of the gripper while turning) and `bus` too (its
  concave collision mesh halves the speed of the simulation: 133 against 280 steps per second).

## What was changed in the simulator

- `envs/task.py`: the goal test; the rotation distance no longer depends on the sign of the quaternions.
- `envs/gym_env.py`: `goal_test`, `reward_mode="handcrafted"`, `set_task_chain` (one environment
  serves all chains of a run), object and target models drawn as a pair, limited random orientation,
  `gripper_at_distance`.
- `envs/predicates.py`: `GripperAt` takes the distance of the environment when one is set (2 cm as
  before when not).
- `envs/rewards.py`: a Rotate stage that is not the first stage now measures the turn from where it
  starts (before, it counted the turn as done); `HandcraftedReward`.
- `envs/robot.py`: a held object now keeps its orientation relative to the gripper. Before, the
  holding constraint pulled it back towards its untilted orientation (it followed about 40 % of a
  turn of the gripper), and an object that was not upright jumped when grasped.
- `stable_baselines_mygym/multi_ppo_SB3.py`: `frozen_models`.

Added on 27 Dec 2026, after the main runs (see "Rotate after the main runs" below; the main runs
did not have these):

- `envs/rewards.py`: every protoaction now starts from the state it takes over (`_start_stage`).
  Before, the first step of Move or Rotate was compared with the last distance of the stage before
  it, which measures something else (gripper to object), and got a one-off reward of about minus
  the whole way to the target. A protoreward may name a `tolerance`, an `error_cost` and a
  `goal_bonus` (described at `UniversalReward.calculate`).
- `envs/relative.json`, `relative_right.json`, `relative_top.json`, `protorewards.json`: `rotate`
  and `transform` have `"tolerance": {"position": 0.05, "orientation_deg": 12}, "error_cost": 0.01,
  "goal_bonus": 5`. The other protorewards and the other files (`absolute.json`, `all.json`,
  `temporal.json`, `protorewards_absolute.json`) are as they were.
- `oraculum.py`: in a turning protoaction the oraculum commands the orientation of the target, not
  only its position.
- `configs/AGR_predicates.json`, `configs/AGMR_predicates.json`: the first shipped configs with
  Rotate, for `test.py -ct oraculum` and `unittest/test_oraculum_configs.py`.

## The pilot (P1) and how it is read

Before the main runs, seeds 101 and 102 (not used in the main runs) train classical PPO on AGR with
the full budget, in variants of the hand-crafted reward. A curriculum run, a PPO run on AGM and a
MultiPPO-from-scratch run on AGR go along to show how the other methods behave. Written down before
any result was in:

- **Reward variant**: the one with the highest success on AGR, as the mean of both seeds over the
  last two evaluations. If the variants are equal there (all at 0 %, say), the one with more
  ProtoActions finished, then the one with the smaller distance to the target. If nothing separates
  them, the first one listed stays.
- **Budget**: the curve counts as still rising when the mean success of the chosen variant at the
  last evaluation is more than 10 points above the one 1 M steps earlier and below 90 %. Then the
  budget is raised for all methods, as the document says. A curve that lies flat, also at 0 %, is
  not rising.
- **Shares of the curriculum**: stay as planned unless a stage that feeds the later ones (A, AG) is
  nowhere near learned when its share ends; a change is listed under *Choices* with its reason.
- The setup is frozen after that; nothing is tuned on the main runs.

**First round** (23 Dec, 21:00 to 23:10; folders `pilot_a`, `pilot_b`, `pilot_c`, `pilot_fast`). Three
variants: (a) the gripper is rewarded for closing near the object only, (b) for closing anywhere,
(c) not at all; in all three the orientation was shaped from the first step of the episode. All six
PPO runs on AGR stood at 0 % after 1.0 to 1.5 M steps, with the object as far from the target as at
the start, and were stopped, because the cause lay in the reward and not in PPO: a gripper that
touches the lying object turns it, mostly away from the target orientation, and the orientation
term then took more than a grasp earns (in 12 episodes of the (a) policy after 1 M steps it paid
-0.12 on average and -1.46 at worst; a grasp pays 1). The policy had learned to keep away from the
object: no grasp in 12 episodes, where the PPO run on AGM, whose reward has no such term, grasped
in 5 of 12.

**Second round** (from 23 Dec, 23:18; `pilot_d`, `pilot_e`). Both variants shape the orientation
only while the object is held (`turn_while_held`): (d) rewards closing near the object, (e) closing
anywhere. The scripted controller earns 14 to 16 per episode under both. The rules above are
applied to these two as they were written.

**Result of the second round** (24 Dec, 07:08; all four runs trained their 5 M steps; evaluations
with the mean action on 50 stored scenes). Variant (d) stayed at 0 % at every evaluation, for both
seeds. Variant (e) stood at 0 % up to 4.5 M steps and at 2 % (1 of 50) at 5 M, for both seeds, with
the object 11 and 15 cm from the target at the end, where it starts 24 cm away. Under (e) the policy
grasps (in 9 and 8 of 12 episodes after 1 M steps); under (d) it did not (0 of 12, seed 101).

- **Reward variant: (e)**, closing rewarded anywhere, orientation shaped while the object is held
  (`{"close_anywhere": true, "turn_while_held": true}`): 1.0 % against 0.0 % as the mean of both
  seeds over the last two evaluations. With sampled actions the final networks of (e) reach 0 and
  4 %, which gives the same reading.
- **Budget: stays at 5 M steps per task.** The mean success at the last evaluation is 2 %, the one
  1 M steps earlier 0 %: not more than 10 points higher, so the curve does not count as rising.
- **Shares of the curriculum: unchanged.** With `GripperAt` at 10 cm (`pilot_g`) the stages A and AG
  were left as learned after 0.50 and 0.25 M steps (seed 101) and 0.62 and 0.25 M steps (seed 102).

**What the pilot says about the main runs**, noted before they start. At this budget classical PPO
has only begun to learn AGR, and it never succeeded on AGMR in 4 M steps (one seed). MultiPPO from
scratch on AGR ended at 0 % too (one seed): Approach passed in 19 of the 50 scenes with the mean
action and in 28 with sampled actions, Rotate in none. On AGM classical PPO ended at 24 % with the reward of the first round (one seed,
mean action) and stood at 36 % after 3.5 M steps with (e) (sampled actions), and the curriculum's
AGM chain stood at 36 and 50 % after 2.5 to 2.6 M steps of its AGM stage (sampled actions; about
55 % of its training episodes). The pilot's curriculum had not reached its AGR stage when the setup was
frozen. So expectation 1 below (AGM solved by all methods) will probably be missed by every method
at 5 M steps per task; myGym's own configs train 15 M steps on one task. The budget was not raised
on that account, because the rule written before the pilot does not ask for it.

**The frozen setup of the main runs**: `configs/protoaction_experiment.json` as it is, with
`--set 'handcrafted={"close_anywhere": true, "turn_while_held": true}'`: seeds 1 to 7, 4,997,120
steps per task, `gripper_at_distance` 0.1, evaluation with sampled actions.

**Time spent on the three hand-crafted rewards (P2).** Writing them with their tests: about 30
minutes. Finding the flaw of the first AGR reward from the stored policies: about 25 minutes.
Correcting and testing it: about 15 minutes. In all about 1 h 10 min of work (of the AI coding
assistant that wrote them), and 28 M environment steps of pilot training on AGR: 8 M in the first
round and 20 M in the second, about 10 hours on this machine next to the other pilot runs. The
rewards for AGM and AGMR were written once and not tuned; the pilot's rule concerns AGR only. The
protorewards of the two MultiPPO methods were used as they are in myGym.

**The ProtoAction chains in the first round.** The curriculum run used its whole share of 1 M steps
on stage A and ended it with Approach at 24 % of 50 scenes; MultiPPO from scratch on AGR stood at
0 % after 1.5 M steps with 5 % of its ProtoActions finished. Replaying the stored Approach network
showed why: it brought the gripper to the protoreward's mark (85 % of the way, about 7 cm from the
object) in 15 of 16 episodes, but the chain goes on only when `GripperAt` holds, which the
simulator puts at 2 cm from the centre of the object. With `GripperAt` at 10 cm the same stored
networks pass 33, 50, 67, 75 and 96 % of 24 scenes after 0.125, 0.25, 0.375, 0.5 and 1 M steps (with
5 cm: 25, 25, 46, 54, 88 %). The setup was therefore given `gripper_at_distance` 0.1 (see *Choices*)
before any main run; `pilot_g` runs the curriculum (two seeds) and MultiPPO from scratch on AGR
with it, and the 2 cm runs of `pilot_a` are kept as the record of the simulator's own distance.

## Expectations, written before the main runs

1. AGM is solved by all three methods; the ProtoAction method has no advantage yet (Fig. 1a).
2. On AGR classical PPO stays clearly below both MultiPPO methods (Fig. 1b, Table 1).
3. On AGR and AGMR the ProtoAction method reaches 80 % in fewer steps than MultiPPO from scratch,
   because A and G arrive trained (Fig. 1b, 1c).
4. AGMR works to some degree before any training, and exchanged networks perform close to native
   ones (marker in Fig. 1c, Table 2).
5. Over the battery the ProtoAction method ends highest and stays ahead once the first task is
   learned (Fig. 1d, Table 1).

A miss is read as the document says: if MultiPPO from scratch matches the ProtoAction method, the
curriculum adds nothing; if classical PPO matches MultiPPO on AGR, the argument about mixing
translation and rotation does not hold in this setup; if exchanged networks fail, the networks are
tied to the chain they were trained in.

## The main runs: what came out (24 to 26 Dec 2026)

Folder `trained_models/protoaction/main_20261224`: 49 trainings, 314,818,560 steps, 199 restarts
to free memory, no failed run. All numbers, every seed and the figures are in its
`report/report.md`.

| Networks | AGM | AGR | AGMR | Mean |
|---|---|---|---|---|
| PPO classical | 26.6 ± 12.0 | 0.1 ± 0.4 | 0.6 ± 0.8 | 9.1 ± 4.0 |
| MultiPPO from scratch | 64.6 ± 14.0 | 1.4 ± 1.3 | 1.3 ± 1.1 | 22.4 ± 5.1 |
| MultiPPO ProtoAction, end of the curriculum | 42.6 ± 15.8 | 1.3 ± 1.4 | 2.6 ± 3.5 | 15.5 ± 5.9 |
| MultiPPO ProtoAction before its AGMR stage (9.99 M steps; 50 scenes) | 77.7 ± 11.4 | 6.0 ± 5.3 | 8.0 ± 9.4 | 30.6 ± 6.4 |

Success in %, mean ± SD over the seven seeds on the 100 stored scenes after 14.99 M steps per seed
(Table 1 of the report). The last row is not part of the planned comparison: it is the checkpoint
evaluation of the curriculum's networks at the end of the AGR stage, on 50 scenes.

The planned test (ProtoAction method against classical PPO, Mann–Whitney U, Holm–Bonferroni over the
three tasks) finds no significant difference: p = 0.19 on each task after the correction. Not
planned and not corrected: MultiPPO from scratch is above classical PPO on AGM (p = 0.0006) and
above the end of the curriculum on AGM (p = 0.018).

Against the expectations:

1. Not met. No method solves AGM at this budget. The curriculum's AGM stage ended at 78 % (four of
   seven seeds left it at 80 % on two checks in a row), MultiPPO from scratch at 65 %, classical
   PPO at 27 %.
2. Not decided. AGR stays at the floor for every method (classical PPO and MultiPPO from scratch
   have means of 0 to 3 % at every evaluation). Only the curriculum's AGR stage rose above it:
   13 ± 10 % at its best evaluation, 6 ± 5 % at its end.
3. Not met. No method reaches 80 % on AGR or AGMR, so there are no steps to compare.
4. In part. AGMR assembled from the curriculum's networks passes 8.0 ± 9.4 % of 50 scenes before any
   training on it (0 to 26 % per seed), where the other two methods have means of 0 to 2 % through
   all their training. Exchanged networks are not close to native ones on AGM (34.1 ± 20.4 % against
   64.6 ± 14.0 %; the Approach and Grasp networks of the AGR runs are also the slower ones, so this
   does not separate "tied to their chain" from "trained worse"); on AGR and AGMR both are at the
   floor.
5. Not met at the end, met before the last stage. The curriculum is ahead over the battery from
   3 M to 10 M steps and reaches 33 ± 8 % at 9.5 M steps, then falls during its AGMR stage to
   15 ± 7 %, below MultiPPO from scratch (22 ± 5 %).

**The last stage undid part of the curriculum.** Training all four networks on AGMR for 5 M steps
took AGM from 77.7 to 42.6 % and AGMR itself from 8.0 to 2.0 % (50 scenes). The loss shows in the
two networks that the AGR stage had kept frozen and the AGMR stage trained again: an AGM episode
spent 80 steps in Approach and 34 in Grasp before the stage, 249 and 109 after it. Why they got
worse was not examined. One thing that differs from the AGM stage: AGMR episodes nearly always run
the full 1024 steps, so each rollout holds about one episode and Approach and Grasp get about a
tenth of its steps to learn from, where the AGM stage gave them about three tenths. Keeping
Approach and Grasp frozen in the AGMR stage too (as P4 does for AGR) is the obvious thing to try;
it is a change of the document's plan and was not run.

**What limits the reading.** AGR and AGMR were learned by no method within 5 M steps per task with
the goal test of 5 cm and 12°, so expectations 2 and 3 cannot be judged from these runs. The
pilot's rule looked only at classical PPO on AGR and kept the budget because that curve was flat.

## Rotate after the main runs (27 Dec 2026)

**Why Rotate stayed at the floor.** From the stored evaluation episodes of the main runs and from
replays of their networks:

- The chains do get to Rotate (91 % of the AGR episodes at the end of the curriculum's AGR stage)
  and the object stays in the gripper. Then the network wanders. It takes over at 23 cm and 38°
  from the target and ends at 13 cm and 28°; within 5 cm in 11 % of the episodes, within 12° in
  17 %, both in 7 %. It passes through the tolerances without staying (5 cm touched in 34 % of
  replayed episodes, 12° in 50 %) and is at the same place after 100 steps as after 800. The
  plateau was there after 0.5 M steps of the stage and did not move in 5 M.
- The reward of Rotate was the bare change of two distances, metres plus radians of the half
  angle. Summed over an episode that is "error at the start minus error at the end", whatever
  happens in between: wandering costs nothing, staying at the target earns nothing, and 1 cm
  counts as much as 1.15°, where the goal test allows 5 cm and 12°.
- Rotate counted as done at "85 % of the way" on a scale that was not its own (the reach of
  Approach for the position), not at the tolerances of the goal test.
- The first step of Move and of Rotate got a one-off reward of -0.1 to -0.2 (see "What was changed
  in the simulator").
- The oraculum could not turn anything: it commanded the target position only. 0 of 20 scenes of
  AGR and of AGMR, the object ending 43° and 57° off, so no check with the oraculum could say
  whether a chain with Rotate is feasible. The scripted controller of this package, which commands
  the orientation, solves 18 and 19 of 20.

**What was changed.** The list is in "What was changed in the simulator". In the new reward of
Rotate (and Transform) the two errors are counted in tolerances (5 cm of position is worth as much
as 12° of turn), every step costs 0.01 per tolerance that is left, coming within both tolerances
pays 5 once, and the protoaction is done exactly when the object is within both tolerances; with
a goal test in the task, its numbers are the tolerances. The position is still measured to the
target, not to the place where Rotate starts: in AGR Rotate also has to carry the object there.
With the changed oraculum both new configs pass (`AGR_predicates.json` 19 of 20 and
`AGMR_predicates.json` 20 of 20 with `test.py -ct oraculum`, 5 of 5 each with
`unittest/test_oraculum_configs.py`). For the thirteen shipped configs the oraculum can run, seeded
episodes are the same step for step before and after the change (same motion, stages and outcome);
only the reward of the first step of each stage differs.

One caution for training all networks at once: the cost makes the steps of an unlearned Rotate
worth about -0.08 each, and the network before it sees that through the value of the state it
hands over. While Rotate is being learned, keep the networks before it frozen, as the AGR stage
does.

**A fault in MultiPPO's rollout buffer (found by a second session, confirmed here; repaired on 28 Dec, see the next section).**
`stable_baselines_mygym/buffersSB3.py`, `RolloutBuffer.get()`, is called once per PPO epoch. Each
call sorts the samples by the network that owned the step, but the list of owners itself is never
sorted, so from the second epoch on the same reordering is applied to samples that are already
sorted. When a rollout holds one episode from its start, nothing happens. When it holds the end of
one episode and the start of the next, which is every rollout after the first success, samples go
to the wrong network in nine of ten epochs. Measured with the real class on a 1024-step rollout:
0 / 228 / 226 / 227 samples in epochs 1 to 4 for "end of one episode, then the next from its
start"; 0 / 512 / 490 / 643 for four short episodes. In the AGR stage that means: Rotate is trained
on the steps of Approach and Grasp and loses as many of its own. All MultiPPO numbers of the main
runs were obtained with this fault; classical PPO has one network and is not touched by it. The
more often a chain succeeds, the more episodes a rollout holds and the larger the mix-up. Whether
this is what made the last stage undo part of the curriculum was not tested.

## Rotate: where the fault was (27 to 28 Dec 2026)

**The new reward alone did not help.** Rotate was trained for 1 M steps behind the frozen Approach
and Grasp of two curriculum runs (seeds 1 and 4), with the old and the new reward and with the
rollout buffer as it was and repaired. Success on the 50 stored scenes of AGR: old reward 8 %
(buffer as it was) and 4 % (repaired), new reward 7 % and 10 %; AGMR 6 % (old reward) and 4 %
(new). Position and rotation errors at the end stayed at 10 to 14 cm and 21 to 33°. Results:
`trained_models/protoaction/rotate_test_20261227/`.

**The search, one gate after another.** Scripts and results:
`trained_models/protoaction/rotate_plan_20261227/` (`code/`, `checks/`, `gate5_batch1/`).

- *How the learners command the robot.* The policy's numbers are used as they come out of the
  network: `GymEnv._rescale_action` (`envs/gym_env.py`) is never called, the numbers are only
  clipped at the bounds of the action space (`stable_baselines_mygym/on_policy_algorithm.py`). An
  action is 10 joint targets in radians, 10 velocity limits (0.2 to 10) and 10 force limits (20 to
  150), then the gripper joints. A network that starts at zero with a noise of 1 therefore asks for
  the lowest force in every step (100 % of the steps of the stored networks, in all three
  ProtoActions), the lowest velocity in 35 to 49 % of them, and joint targets beyond the upper
  joint limit in 19 to 42 % (the lower one in 6 to 15 %); its noise on the joint targets is 0.9 rad. The observation has no jumps of the
  quaternion sign.
- *Can the robot reach the poses?* Yes. The oraculum solves 196 of 200 new scenes of AGR and 196
  of 200 of AGMR (AGM 200 of 200). All failures have the target at the far edge of the target area
  (y below -0.33: 26 of 30 solved, elsewhere 170 of 170), with three joints at their limits. The
  size of the turn does not matter up to 90°. With the same scenes `tiago_dual` solves 80 of 100,
  `tiago_dual_rotslide` 99 and `g1_rotslide` 100: another robot is not needed.
- *Can the learners' action do it?* Yes. The joint targets of the oraculum, sent through the
  33-number action, solve 97 of 100 scenes of AGR and of AGMR; also with the lowest force and with
  velocity limits drawn the way the stored networks draw them (then in about 90 steps of Rotate
  instead of 13). With a noise of 0.9 rad on the targets 87 to 88 are still solved, and with noise,
  lowest force and drawn velocity limits together 72 (AGR) and 78 (AGMR). The stored networks
  solve 4 to 12: what they have learned is the fault, not what the action allows.
- *Tolerances.* With the stored networks the object is within 10 cm and 30° at some step of Rotate
  in 56 % of the AGR episodes (main runs) and 77 % (the test runs above), against 8 and 10 % for
  5 cm and 12°. A looser goal test would report much more; it does not make Rotate precise.
- *Which change makes Rotate learnable?* Rotate alone, plain PPO of Stable-Baselines3 behind the
  frozen Approach and Grasp, 1 M steps of Rotate, seeds 1 and 4, 50 stored scenes of AGR. See the
  table in the next section.

**The rollout buffer is repaired** (`stable_baselines_mygym/buffersSB3.py`, decided by the user on
27 Dec): `RolloutBuffer.get()` now orders the owners together with the data, once per rollout, so
every epoch hands every step to the network that owned it (test group `Buffer`). The MultiPPO
numbers of the main runs were obtained before the repair.

## Rotate with pose steps (`rotate_pose.py`, `rotate_report.py`)

**Which change makes Rotate learnable** (the last gate of the search above). Success in % on the 50
stored scenes of AGR with sampled actions, goal test 5 cm and 12°, by the steps Rotate was trained:

| What the Rotate network commands | Seed | 0.25 M | 0.5 M | 0.75 M | 1 M | 1 M, mean actions |
|---|---|---|---|---|---|---|
| all 33 numbers, as in the main runs | 1 | 6 | 6 | 4 | 12 | 10 |
| the same, and it sees the way to the goal | 1 | 20 | 38 | 46 | 66 | 58 |
| 10 joint targets, velocity and force limits at their largest | 1 | 0 | stopped | | | |
| steps of the joint targets (at most 0.03 rad), limits at their largest | 1 | 20 | 22 | 24 | 28 | 12 |
| | 4 | 38 | stopped | | | |
| steps of the gripper's pose (at most 1 cm and 0.05 rad) | 1 | 34 | 36 | 40 | 46 | 26 |
| | 4 | 26 | 38 | 26 | 36 | 22 |
| **steps of the gripper's pose, and it sees the way to the goal** | 1 | 92 | 96 | 96 | 94 | 94 |
| | 4 | 88 | 90 | 92 | 92 | 92 |

"The way to the goal" is 12 numbers added to the observation: where the object has to go and how it
has to turn (goal minus actual position, and the turn as a rotation vector), in the frame of the
world and in the frame of the gripper. Each change helps on its own (66 % after 1 M steps and still
rising, and 36 to 46 %); together they give 88 to 92 % after 0.25 M steps. A likely reason, not
tested further: without them the network has to work out from two poses what the difference between
them is, and from 33 unscaled numbers which joint moves the object where. Two runs were stopped
early to free the machine for the better variants. Results: `trained_models/protoaction/rotate_plan_20261227/gate5_batch1/`.

**The module.** `rotate_pose.py` trains the last ProtoAction of a chain behind stored networks, with
PPO of Stable-Baselines3. The network gives 6 numbers and the gripper joints, all between -1 and 1:
a shift of the gripper of at most 1 cm and a turn of at most 0.05 rad per step. Inverse kinematics
turns the new pose into joint targets; velocity and force limits are the largest the simulator
allows. With `--errors` it sees the way to the goal. The stored networks act as they are (joint
targets, as trained) and are not trained. Only Rotate was changed, as decided by the user on 27 Dec:
Approach, Grasp and Move of the curriculum runs are kept.

```
python -m myGym.protoaction.rotate_pose --experiment trained_models/protoaction/<name> --seed 1 --errors              # Rotate of AGR alone
python -m myGym.protoaction.rotate_pose --experiment trained_models/protoaction/<name> --seed 1 --errors --curriculum # the curriculum run from its AGR stage on
python -m myGym.protoaction.rotate_report loose --out trained_models/protoaction/<name>                               # the other runs at the looser goal test
python -m myGym.protoaction.experiment report --out trained_models/protoaction/<name>                                 # the report, with these runs
python -m myGym.protoaction.rotate_report graphs --out trained_models/protoaction/<name>                              # the report's graphs for AGR and AGMR of these runs only
```

With `--curriculum` the module takes up the curriculum run of the seed where it left its AGM stage
(networks, steps spent, left-over budget) and runs the stages AGR and AGMR by the rules of `run.py`:
the same budget of the stages and of the whole run, a check of the stage every 124,928 steps,
leaving at 80 % on two checks in a row with the unused steps moving on, all three tasks evaluated on
their stored scenes at the same steps, records in the same files and form. The run is written to
`runs/protoaction_pose/seed_<n>`; the curriculum runs in `runs/protoaction` are not changed. What
differs from a curriculum run of `run.py`:

- Rotate commands pose steps, sees the way to the goal and is trained by PPO alone.
- All other networks stay as they were after the AGM stage, in both stages. The curriculum of
  `run.py` trains all four networks in its last stage.
- Steps are counted in the simulator, the steps of the stored networks included. A check is made
  when the count passes its step, at most one rollout and its hand-overs later.
- AGM has no network that changes, so it is evaluated once and keeps that result.
- Every second evaluation of the whole run (every 999,424 steps), and every start and end of a
  stage, is also read with the looser goal test of 10 cm and 30° (`evaluations_loose.jsonl`).
- A run that was started again does not give exactly the numbers of one that was not: the inverse
  kinematics of the simulator depends on what the process did before.

`rotate_report graphs` draws the graphs of the report (learning curves, steps per ProtoAction, the
pictures of `visualize_results.py`) for some tasks and methods only, with their numbers in
`graphs.md`, into `report/<name>/`: without options the runs with pose steps alone on AGR and AGMR
(`report/agr_agmr/`), with `--methods ppo,scratch,protoaction` the other methods beside them
(`report/agr_agmr_with_ppo_scratch/`). `--tasks` chooses the tasks. The numbers are those of the
goal test of the setup; `--both-goals` adds the looser one.

With `--new-training [STEPS]` the step axis is the steps since the new training started, which is
the start of each seed's AGR stage (`report/agr_agmr_first_5M/`; STEPS is the length shown, the
budget of a task without it). This is the axis to use for runs that were stopped before the end of
their curriculum. The axis has a point every 499,712 steps. A run evaluates at the fixed steps of the
whole run and of its stages, and counted from the start of the new training these are not the same
steps for every seed. Where a run has no evaluation of its own at a point, the report takes one made
afterwards from the network the run stored at that step (`evaluations_later.jsonl` in the folder of
the run, records in the form of the run's own, marked `"later": true`); where there is none either,
the value is interpolated linearly between the evaluations around the point. `graphs.md` names the
seeds for which either was done. A file `final_new_training_<STEPS>.json` in the folder of a run (the
network stored after STEPS on the final scenes) gives the table of the final scenes.

`experiment report` takes these runs as the ProtoAction method when the folder has them. The
curriculum runs they go on from are then shown as "the runs before" (a row of Table 1, Table 3 and
Figure 3). Table 3 has the final networks of every method at both goal tests; for the methods of
`run.py` the looser reading comes from `rotate_report loose`, which runs the experiment's own final
evaluation in `loose_goal/` (links to the same runs and scenes, the other goal test in its setup).

**A first start, Rotate of AGR alone** (no stage rules, 28 Dec 00:25 to 01:27, stopped at 0.25 M
steps to run the comparable protocol instead): AGR on 50 stored scenes went from 0.3 % to
78.6 % (seeds 1 to 7: 94, 82, 62, 86, 80, 58, 88) at 5 cm and 12°, and from 14.0 % to 89.4 % at 10 cm
and 30°. Kept in `trained_models/protoaction/rotate_plan_20261227/first_start_AGR_only/`.

**The comparable runs (28 Dec 2026).** Seven seeds, started 01:29 from the frozen copy of the code in
`trained_models/protoaction/rotate_plan_20261227/code_snapshot/` (the copy of 01:27; what was
changed in the repository after it does not touch a run whose stored networks hand over: the
handling of stored networks that never do, the layout of the report).

**They were not run to the end of the curriculum.** All seven were stopped on 28 Dec at 09:31 to
09:34, between 4.37 M and 5.25 M steps after the start of their AGR stage. Seeds 3, 5 and 6 were
taken up again at 09:47 and stopped at 10:08 to 10:34, when each had stored its Rotate network of
4,997,120 steps after that start (5.0 M, the budget of one task in the main experiment). What is
reported is these first 5.0 M steps of the new training, at the goal test of 5 cm and 12° only. No
run has a `final.json`; each can be taken up again from its `checkpoint.zip` and `state.json`
(`rotate_plan_20261227/code/launch_curriculum.sh <seed> --errors`; `stop_at_5m.py` beside it is
what stopped them).

Success in %, seeds 1 to 7, then mean ± SD:

| Task | Before the new training, 50 scenes | After 5.0 M steps, 50 scenes | After 5.0 M steps, 100 final scenes | The same with mean actions |
|---|---|---|---|---|
| AGR | 0.3 ± 0.8 | 92, 88, 66, 92, 86, 76, 88: **84.0 ± 9.6** | 95, 87, 73, 93, 91, 80, 90: **87.0 ± 7.9** | 81.1 ± 6.8 |
| AGMR | 2.0 ± 2.3 | 90, 92, 68, 92, 90, 60, 80: **81.7 ± 13.0** | 89, 86, 66, 90, 89, 70, 79: **81.3 ± 9.9** | 69.9 ± 11.4 |

- Rotate is learned within the first 0.5 M steps (AGR 83 %, AGMR 79 % at the first point of the
  axis) and stays there: the curves are flat from 0.5 M to 5.0 M.
- The curriculum runs these go on from ended at AGR 1.3 % and AGMR 2.6 % (their own final
  evaluation, 100 scenes, after all 15 M steps).
- Seeds 3 and 6 are the low ones. Their stored Approach, Grasp and Move networks are the limit, not
  Rotate: AGM alone succeeds in 63 % and 64 % of the 100 final scenes in these seeds, and in 81 % to
  89 % in the others.
- Sampled actions do better than mean actions, most on AGMR.
- Stages in these steps: AGR was left for AGMR after 0.25 M steps (seed 1), 0.37 M (seeds 2, 4, 5,
  7) and 1.75 M (seed 6); seed 3 never reached 80 % twice in a row and stayed in AGR for all 5.0 M.
  Only Rotate is trained in either stage, so the stage changes only the task Rotate sees in training.
- Classical PPO and MultiPPO from scratch of the main experiment were trained with the old Rotate
  (33 joint numbers, no way to the goal in the observation). They are not a like-for-like comparison
  to these runs and are not drawn in these graphs.

Graphs and numbers: `trained_models/protoaction/main_20261224/report/agr_agmr_first_5M/`
(`graphs.md`; made with `rotate_report graphs --out trained_models/protoaction/main_20261224
--new-training`). Evaluations made after the runs, with
`rotate_plan_20261227/code/evaluate_stored.py` run on the frozen copy of the code (logs in
`rotate_plan_20261227/later_evaluations/`):

- AGR and AGMR on the 50 scenes at every 499,712 steps for seeds 1, 2, 5 and 7, whose own
  evaluations lie between these steps. With them every seed has a measured value at every point of
  the axis; nothing is interpolated.
- AGM, AGR and AGMR on the 100 final scenes with the network of 5.0 M steps, all seven seeds
  (`final_new_training_4997120.json` in the folder of each run).

An evaluation made in a new process is not bit for bit the one the run would have made at that
step (see above); seeds 3, 4 and 6 have the run's own evaluations at the points of the axis.

The report of 26 Dec in `main_20261224/report/` (`report.md` and its figures) was made before these
runs and is not redrawn. `experiment report` on that folder would now take the runs with pose
steps, which were stopped early, as the ProtoAction method and write over it: copy it first.


## Files of an experiment folder

```
setup.json, code.diff, curriculum.json, scenes/scenes_<chain>.json
runs/<method>/<task>/seed_<n>/        ppo and scratch
runs/protoaction/seed_<n>/            the curriculum, with stage_<k>_<chain>/ and initial/
runs/protoaction_pose/seed_<n>/       the curriculum from its AGR stage on with pose steps (rotate_pose.py --curriculum);
                                      also evaluations_loose.jsonl, episodes_loose.jsonl, fixed_evaluations.json, final.json;
                                      made after a run from its stored networks: evaluations_later.jsonl, episodes_later.jsonl,
                                      final_new_training_<steps>.json
    state.json          where the run is; "status": "done" when finished
    evaluations.jsonl   one line per evaluation: steps, stage, chain, success, steps per ProtoAction, errors
    episodes.jsonl      the episodes behind each line
    progress.log, monitor.csv (training episodes), <network>/steps_<n>.zip, final/ (for test.py -ptm)
    restart/            networks stored when the run stopped between evaluations to free memory
final/seed_<n>.json     final evaluation and exchange test
loose_goal/             the same final evaluation with the looser goal test (rotate_report.py loose)
report/                 report.md, figures, the evaluations in myGym's format with visualize_results.py pictures
                        (and the pictures side by side: visualize_results_goals_overview.png, ..._train_overview.png)
report/<name>/          the same graphs for some tasks and methods only (rotate_report.py graphs), with graphs.md
status.md, launcher.log
```
