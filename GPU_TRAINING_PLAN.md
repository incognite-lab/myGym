# GPU training for myGym: implementation plan

Written 27 Dec 2026, before the implementation, for branch `gpu`. The first section gives the state of the work;
the rest is the plan as it was made.

## State of the work (28 Dec 2026, afternoon)

Phases 0 to 4 are done except for the points under "Open"; the numbers are in `docs/gpu_backend_spike.md`
(simulator gates) and `docs/gpu_benchmarks.md` (speed, learning, comparison with PyBullet).

Done:
- **Driver and env.** NVIDIA driver 595.112.07 (RTX 5060 Ti 16 GB). Conda env `mygym-gpu`: Python 3.12, torch 2.10.0+cu128,
  numpy 1.26.4, CUDA toolkit **13.2** from conda-forge (Bullet 4 does not compile with 12.8), Metamorphysics CUDA build
  installed editable in the env. The commands are in `docs/gpu_backend_spike.md`, section Setup.
- **Runner and algorithms** (`myGym/gpu/`): `env.py`, `networks.py`, `storage.py`, `kfac.py`, `algos/` (PPO, ACKTR, multi-network
  routing), `runner.py`, `checkpoint.py`, `evaluate.py`, `export.py`, `envs/toy.py`, `envs/pybullet_vec.py`.
  Entry points `myGym/train_gpu.py`, `myGym/test_gpu.py`, `python -m myGym.gpu.export`.
- **Simulator backend**: `gpu/sim/backend.py` (interface), `gpu/sim/bullet4.py`, `gpu/sim/kinematics.py` (link poses in torch),
  `gpu/sim/bullet4_gates.py` (gates G1 to G7, all pass on the GPU).
- **Batched task**: `gpu/envs/chain_task.py` (observation, actions, magnet, resets) and `gpu/envs/chain_reward.py` (protorewards and
  network switching), for g1 with `joints_gripper` and chains of approach, grasp, move, drop, withdraw, follow.
- **Tests**: `unittest/test_gpu_algos.py` (24 tests, CPU and GPU) and `unittest/test_gpu_task.py` (8 tests against PyBullet:
  rewards equal to 1e-7, observations element by element, replay of PyBullet actions within about 1 mm, magnet, step limit).
- **Results**: reach with PPO 100 % (20 M steps in 52 s), the same network 97 % in PyBullet; AGM with MultiPPO and MultiACKTR
  about 95 % (3 seeds, 40 M steps), the same networks 92 % (MultiPPO) and 86 % (MultiACKTR) in PyBullet
  (`test_gpu.py --env pybullet`; one exported run also with `test.py`: 20 of 20 episodes).
  One training holds 0.9 GB of the card with 4,096 worlds and runs at 207,000 (MultiPPO) to 287,000 (MultiACKTR) steps/s.

Found on the way (details in `docs/gpu_benchmarks.md`):
- The chain reward punished the first step of `move` with the whole object-goal distance, because the "previous
  distance" was carried over from `grasp`. Networks then learn to stop just short of a complete grasp. `develop` repairs
  it (`Rewarder._start_stage`) and the GPU task follows; `--switch_penalty 1` brings the old reward back for comparison.
- ACKTR's momentum 0.9 breaks training with thousands of worlds; the `parallel` preset uses 0.
- An entropy bonus outweighs myGym's small rewards and blows up the action noise; default 0 for `--env bullet4`.
- Networks' outputs are stretched to the action range (`--normalize_actions`, default for `--env bullet4`); the export folds
  that into the last layer.
- PyBullet's motor force limit acts in each of the 20 sub-steps: the effective torque limit is 20 times the action's value.
- `configs/A.json` and `configs/AG.json` do not run on this branch's base (KeyError 'endeff_6D'); reach is
  `configs/AGM.json` with `--override task_type=A`.

Open:
- Zero-copy state access (device pointers instead of host copies), `torch.compile`, stacking the networks: phase 5 speed work.
  The simulator's contact solver is the largest part of a step once the arms touch things.
- Other robots, other `robot_action` modes, tasks with rotation (R, T), predicates, several objects per world.
- `show.py` and the taskbuilder do not know the GPU runs.
- Config keys for the number of worlds and the backend (now command-line options of `train_gpu.py`).

## Context

myGym trains with Stable-Baselines3 on the CPU and simulates in PyBullet, one world per process.
On this machine that is about 380 env steps/s for one training and about 2,500 steps/s in total
with 12 processes; an AGM training of 1 M steps takes more than an hour. Current robot-learning
stacks (rsl_rl on Isaac Lab or MuJoCo Warp) keep simulation, rollout storage and learner on one
GPU and run thousands of worlds at once.

Goal: the same way of training in myGym. First single-network PPO and ACKTR, then MultiPPO and
MultiACKTR.

Decisions:

| Question | Decision |
|---|---|
| Algorithm code | Own runner inside myGym, modelled on rsl_rl, no new RL dependency |
| GPU simulator | Bullet 4 (Python bindings: Metamorphysics); MuJoCo Warp as fallback behind one backend interface |
| Branch | `gpu` starts from `acktr` after the MultiACKTR work is committed there (local commit, no push) |

## What the survey found

### RL implementations

| Library (state Dec 2026) | What it does | Use for myGym |
|---|---|---|
| rsl_rl 6.1.0 | PPO, SAC, distillation. Env returns tensors, storage on the device, same-step reset, `extras["time_outs"]`, adaptive learning rate by KL. Optional `torch.compile`, CUDA graphs, bf16; its notes report no gain from compile for MLP policies | Model for runner, storage, env interface and PPO defaults |
| rl_games, skrl 2.1.2 | Same speed class as rsl_rl in Isaac Lab's benchmark (198–201 s against 287 s for SB3, same task, 4,096 envs) | Nothing extra to copy |
| LeanRL (archived Oct 2026) | `torch.compile` + CUDA graphs + no `.item()`: 2.7× for continuous PPO | Later optimisation, only if the learner dominates |
| PufferLib 5.0 | Environments in C, learner in CUDA C | Not applicable |
| Metamorphysics PPO | Native CUDA PPO. Authors' numbers (Go2, 4,096 envs, RTX 5090): 89 s with MuJoCo Warp + rsl_rl, 30 s with their simulator + rsl_rl, 5.9 s with their PPO | A PyTorch learner is enough at first; native PPO is a later option |
| ACKTR / K-FAC | None of these libraries ships it | Port our own `stable_baselines_mygym/kfac.py` |

### Simulators

- **PyBullet**: newest release 3.2.7 (30 Jan 2025, the one installed). CPU only. Bullet 3's OpenCL
  pipeline was never reachable from `pybullet`.
- **Bullet 4**, 4.0.0-alpha (`bulletphysics/bullet4` + `bulletphysics/metamorphysics`, public since
  Dec 2026, paper arXiv 2612.29337):
  - CUDA or multithreaded CPU; many worlds in one `World` through world IDs
  - `robots.load_urdf`, `add_robots(num_copies=…)`, PD targets, batched IK, fixed constraints
  - Source build: Python 3.12, CMake ≥ 3.24, C++17, CUDA toolkit, plus a
    tiny-differentiable-simulator clone for the CUDA build
  - Not API-compatible with PyBullet. A migration guide exists; the `pybullet_emu` layer named in
    the paper is not in the public repositories
  - Python `World` is a subset: no body removal, mass and friction only at creation, state getters
    return host NumPy copies
  - Authors' number for a Piper pick grid: 10.75 ms per step for 4,096 arms on an RTX 5090
- **MuJoCo Warp** 4.2.0 (16 Dec 2026): `pip install mujoco-warp`, loads URDF/MJCF with STL meshes;
  mjlab trains manipulation and locomotion on it with rsl_rl.

### The development machine

- GPU: RTX 5060 Ti 16 GB. At the time of the survey its driver was not loaded (the running kernel had no NVIDIA
  modules); driver 595 with the open kernel modules, which RTX 50 cards need, fixed that.
- 15.8 GB RAM, 6 cores / 12 threads, cmake 3.28, gcc 13.3.
- `mygym` env: Python 3.11, torch 2.10.0+cu128, SB3 2.7.1. Bullet 4 needs Python 3.12, so a second env.

### myGym today

- `train.py` fixes `"device": "cpu"`; rollouts go through numpy every step
  (`stable_baselines_mygym/on_policy_algorithm.py::collect_rollouts`); MultiPPO fetches every
  worker's whole reward object each step (`multi_ppo_SB3.py::approved`).
- PyBullet runs with dt 1/240 s, 20 sub-steps, 150 solver iterations (`envs/base_env.py`).
- Task logic is per-world Python: `envs/gym_env.py::step`, `envs/robot.py`, `envs/rewards.py::Rewarder`,
  `envs/task.py`, `envs/predicates.py`.
- Grasping is a "magnet": with a closed gripper within 0.1 m the object's pose is written to the
  end-effector pose every step (`robot.py::magnetize_object`, `apply_action`). In a batched
  simulator this is a masked pose write; no run-time constraints are needed.
- AGM with g1 / `joints_gripper`: observation 42, action 33, MLP 64-64 with separate actor and critic.

## Target design

```
myGym/gpu/
  env.py              VecEnv protocol (rsl_rl names)
  storage.py          RolloutStorage on the device
  networks.py         ActorCritic (Gaussian MLP), EmpiricalNormalization
  runner.py           OnPolicyRunner: collect, update, log, save, evaluate
  algos/ppo.py        PPO
  algos/acktr.py      ACKTR
  algos/multi.py      MultiPPO, MultiACKTR
  kfac.py             K-FAC optimizer
  checkpoint.py       own format + conversion from and to SB3 policies
  evaluate.py         evaluation in the current result format
  envs/toy.py         pure-torch test tasks
  envs/pybullet_vec.py   N PyBullet workers behind the VecEnv protocol
  envs/chain_task.py  myGym chain tasks in tensors
  sim/backend.py      SimBackend protocol
  sim/bullet4.py      Metamorphysics backend
  sim/mjwarp.py       MuJoCo Warp backend (only if the Bullet 4 gates fail)
myGym/train_gpu.py    entry point, same config files as train.py
myGym/unittest/test_gpu_*.py
```

**Env interface** (`env.py`), same names as rsl_rl so its stock PPO can serve as a reference:
`num_envs`, `num_actions`, `max_episode_length`, `episode_length_buf`, `device`;
`get_observations()` returns a dict of tensors `{"policy": (N, obs), "owner": (N,)}`;
`step(actions)` returns `(obs, rewards, dones, extras)` with `extras["time_outs"]`; finished worlds
reset inside `step`. `owner` is the index of the network that acts in each world.

**Runner and storage**: everything stays on the device, storage is preallocated as `(T, N, …)`,
no numpy and no `.item()` in the loop, GAE with bootstrap on time-outs.

**PPO**: clipped surrogate, value loss, entropy bonus, advantage normalisation, gradient clipping,
fixed or KL-adaptive learning rate. Two presets:
- `sb3`: 1,024 steps, 10 epochs, batch 64, lr 3e-4 (parity runs with few worlds)
- `parallel`: 24 steps per world, 5 epochs, 4 mini-batches, lr 1e-3 adaptive with target KL 0.01,
  value coefficient 1.0, gradient norm 1.0 (rsl_rl defaults, for thousands of worlds)

**ACKTR**: one natural-gradient step per rollout on the whole batch. `gpu/kfac.py` starts from
`stable_baselines_mygym/kfac.py::KFACOptimizer` (statistics from forward hooks, eigendecomposition
in float64, KL clip, momentum, Fisher 2 for `log_std`) and adds: factors accumulated on the
device, a refresh interval for the eigendecomposition, optional subsampling of the Fisher batch.
Loss and Fisher loss as in `multi_acktr_SB3.py::train`.

**MultiPPO / MultiACKTR**: K actor-critics with K optimizers. `obs["owner"]` routes each world to
its network; the storage keeps the owner of every transition; each network is updated on its own
transitions, selected by index (no sorting, so the mix-up of `buffersSB3.RolloutBuffer.get` cannot
occur). GAE runs along time over the values of whichever network owned each step, as today.
Frozen networks, networks without samples are skipped, one checkpoint folder per network
(`<run>/<network name>/`) as today.

**Checkpoints**: own file per network (weights, optimizer, normaliser, settings) and a converter
from and to the SB3 `policy.pth` layout, with observation normalisation folded into the first
layer on export. GPU-trained networks then load in the existing `test.py`, and SB3-trained
networks load into the GPU runner.

**Batched task** (`envs/chain_task.py`) on top of `SimBackend`:
- reset of selected worlds: object and goal poses sampled in the config's `sampling_area`, robot at its init pose
- action `joints_gripper`: joint targets clipped to limits, gripper targets, magnet as a masked pose write
- observation vector in the same layout as `task.get_observation()` for the config's `observation` entry
- protorewards: tensor port of `UniversalReward.calculate` and `Rewarder.compute` with the
  parameters of `envs/protorewards.json`; first approach, grasp, move
- network switching by the reward rule (`arm_solved and gripper_solved`); predicates later
- end of episode: success, failure, `max_episode_steps` as time-out

**SimBackend** (`sim/backend.py`), tensors in and out: create N worlds from a robot URDF and
object list; reset selected worlds; set joint targets; step; joint state; link pose; body pose;
set body pose for selected worlds; IK (later, for `absolute` and `step` actions).

## Phases

Durations are rough estimates.

### 0. Preparation (half a day)

1. Branch `gpu` from `acktr` (the MultiACKTR work), this plan as `GPU_TRAINING_PLAN.md`.
2. NVIDIA driver that matches the running kernel; check with `nvidia-smi` and `torch.cuda.is_available()`.
3. New conda env `mygym-gpu`: Python 3.12, torch with CUDA 12.8 or newer, CUDA toolkit from conda, myGym installed
   editable. The `mygym` env is not changed.
4. Baselines with SB3 + PyBullet: steps/s for reach (`A`) and AGM with 1 and 12 processes, and a
   profile of one env step (simulation, reward, policy).

### 1. Runner, PPO, ACKTR (3–4 days, needs no simulator)

- Write `env.py`, `storage.py`, `networks.py`, `runner.py`, `algos/ppo.py`, `algos/acktr.py`,
  `kfac.py`, `checkpoint.py`, `evaluate.py`, `envs/toy.py`, `train_gpu.py`
  (config parsing from `train.py::get_parser` and `get_arguments`).
- `envs/pybullet_vec.py`: N worker processes with the existing `GymEnv`; each sends observation,
  reward, done and the owner index, not the reward object.
- Done when:
  - unit tests pass on CPU and GPU (see Verification)
  - PPO and ACKTR solve the toy reach task with 4,096 worlds
  - reach (`A`) in PyBullet through the adapter matches SB3 PPO's success rate within seed noise (3 seeds, same budget)

### 2. Bullet 4 spike with gates (2–3 days, can run beside phase 1 once the driver works)

Build `bullet4` and `metamorphysics` at pinned commits next to the clone, CPU build first, then CUDA.

| Gate | Passes when |
|---|---|
| G1 build | CUDA build runs on this card: `tests/smoke.py` and the `piper_pick.py` example |
| G2 robot | `envs/robots/unitree/g1_mygym.urdf` loads as a fixed-base articulation; joint names and limits match PyBullet; PD targets follow a joint trajectory close to PyBullet's |
| G3 worlds | N robot copies in separate worlds, each with one free object and one static goal object |
| G4 magnet and reset | Masked pose writes hold the object at the end-effector while the arm moves, releasing drops it; selected worlds reset (joint state and object pose) while the others continue |
| G5 state access | Joint state, end-effector pose and object pose of all worlds every step; cost of the host copies measured |
| G6 speed and memory | Steps/s and GPU memory at 256, 1,024 and 4,096 worlds; at least 10× the PyBullet total (≥ 25,000 steps/s) |
| G7 stability | 1 M random-action steps without NaN or exploding bodies |

If G1–G4 or G6 fail: write `sim/mjwarp.py` and run the same gates on MuJoCo Warp.
Result: one backend file and `docs/gpu_backend_spike.md` with the measurements and the decision.

### 3. Batched myGym tasks, single network (4–5 days)

- `envs/chain_task.py` for reach (`A`): PPO and ACKTR with thousands of worlds.
- Then AG and AGM with one network (`-a ppo` on the whole chain).
- Parity tests of observation and reward against PyBullet (see Verification).
- Sim-to-sim: export the networks to SB3 format, 50 episodes with `test.py` in PyBullet.
- Done when: reach success ≥ 90 % in the GPU simulator, and the PyBullet result of the same
  networks is reported (target within 15 points; otherwise time step, gains and friction are
  tuned and the remaining differences listed).

### 4. MultiPPO and MultiACKTR (3–4 days)

- `algos/multi.py`, owner column in the storage, per-network checkpoints, frozen networks,
  loading networks from other runs.
- Batched two-stage toy chain (port of `TwoStageEnv` from `unittest/test_multiacktr.py`).
- AGM on the GPU simulator: MultiPPO, MultiACKTR and single PPO, at least 3 seeds; success,
  subgoals finished and wall-clock time, next to the PyBullet numbers in
  the MultiACKTR comparison of 27 Dec 2026.

### 5. Integration and speed (2–3 days)

- Config keys `num_envs`, `sim_backend`, `device`, PPO preset; README section.
- Evaluation writes `evaluation_results.json` in today's format.
- Speed work only where the profile points: K networks stacked with `torch.func.vmap` and masked
  losses, `torch.compile` / CUDA graphs for the update, bf16, Metamorphysics' native PPO as a
  second learner.

Not in this plan: camera observations, SAC/TD3 on the GPU, multi-GPU, predicates-based switching,
robots other than g1 and actions other than `joints_gripper` (added later as needed).

## Verification

- **Unit tests** `python unittest/test_gpu_*.py`, on CPU and on GPU:
  - GAE against a reference loop, including time-outs
  - PPO loss equal to SB3's on the same batch
  - K-FAC statistics and natural gradient against an explicit Fisher solve (cases of `unittest/test_multiacktr.py`)
  - routing: every transition trains only its owner's network
  - K = 1 multi-network classes equal the single-network ones
  - checkpoint round trip SB3 → GPU → SB3 gives the same actions for the same observations
- **Parity**: recorded PyBullet trajectories fed to `Rewarder` and to the tensor port give the
  same reward and owner (tolerance 1e-5); observation vectors agree element by element.
- **Learning**: toy tasks; reach through the PyBullet adapter against SB3 PPO; reach and AGM in the GPU simulator.
- **Speed** table in `docs/gpu_benchmarks.md`: SB3 + PyBullet (1 and 12 processes), runner +
  PyBullet adapter, runner + GPU simulator at 256 / 1,024 / 4,096 worlds, and time to a fixed success rate.
- **Regression**: `unittest/test_multiacktr.py`, `unittest/test_rddl_pipeline.py` and `test_taskbuilder.py` still pass.

## Risks

- **Bullet 4 is an alpha a few days old**: API may change (commits are pinned), the Python API is
  a subset, all published numbers are from an RTX 5090. Covered by the gates and the MuJoCo Warp fallback.
- **Physics differs from PyBullet** (which runs 20 sub-steps and 150 iterations): the sim-to-sim
  check in phase 3 measures it.
- **Action semantics**: `joints_gripper` on g1 has 33 values (positions, velocities, forces,
  gripper). The port keeps the layout; what the velocity and force parts do in the GPU simulator
  is decided in G2 and documented.
- **Memory**: 15.8 GB RAM and unknown GPU memory until the driver loads; world counts come from G6.
- **ACKTR settings**: learning rate 0.25 and KL clip 0.001 come from the one-world setting and
  probably need retuning for batches of 100,000 transitions.

## Sources

- rsl_rl: https://github.com/leggedrobotics/rsl_rl , https://leggedrobotics.github.io/rsl_rl/guide/overview.html , paper https://arxiv.org/abs/2509.10771
- Isaac Lab's comparison of RL libraries: https://isaac-sim.github.io/IsaacLab/develop/source/overview/reinforcement-learning/rl_frameworks.html
- LeanRL: https://github.com/pytorch-labs/LeanRL · PufferLib: https://github.com/PufferAI/PufferLib · skrl: https://skrl.readthedocs.io/en/latest/ · rl_games: https://github.com/Denys88/rl_games
- PyBullet: https://pypi.org/project/pybullet/ , https://github.com/bulletphysics/bullet3
- Bullet 4: https://github.com/bulletphysics/bullet4 , Python bindings https://github.com/bulletphysics/metamorphysics ,
  migration guide https://github.com/bulletphysics/metamorphysics/blob/main/docs/pybullet_metamorphysics_migration_guide.md ,
  paper https://arxiv.org/abs/2612.29337
- MuJoCo Warp: https://github.com/google-deepmind/mujoco_warp · mjlab: https://github.com/mujocolab/mjlab , https://arxiv.org/abs/2601.22074 · Newton: https://github.com/newton-physics/newton
- ACKTR: https://arxiv.org/abs/1708.05144 , PyTorch reference https://github.com/avivt/pytorch-a2c-ppo-acktr-gail
