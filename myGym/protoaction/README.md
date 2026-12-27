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

Tests: `python unittest/test_protoaction.py` (eleven groups in parallel, about a minute and a half, 10 GB of memory; 50 tests).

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

## Files of an experiment folder

```
setup.json, code.diff, curriculum.json, scenes/scenes_<chain>.json
runs/<method>/<task>/seed_<n>/        ppo and scratch
runs/protoaction/seed_<n>/            the curriculum, with stage_<k>_<chain>/ and initial/
    state.json          where the run is; "status": "done" when finished
    evaluations.jsonl   one line per evaluation: steps, stage, chain, success, steps per ProtoAction, errors
    episodes.jsonl      the episodes behind each line
    progress.log, monitor.csv (training episodes), <network>/steps_<n>.zip, final/ (for test.py -ptm)
    restart/            networks stored when the run stopped between evaluations to free memory
final/seed_<n>.json     final evaluation and exchange test
report/                 report.md, figures, the evaluations in myGym's format with visualize_results.py pictures
                        (and the pictures side by side: visualize_results_goals_overview.png, ..._train_overview.png)
status.md, launcher.log
```
