
[![Generic badge](https://img.shields.io/badge/OS-Linux,Win-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Computation-CPU,GPU-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Language-Python:3.10,3.12-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Physics-PyBullet,Bullet_4-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Env-Gymnasium-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Learning-Torch-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Maintained-Yes-green.svg)](https://shields.io/)


![myGym 5.0](myGym/images/mygym50.png "myGym 5.0")

myGym is a toolkit for fast prototyping of neural networks in robotic manipulation and navigation. You pick a robot, name the objects and write the task as a sequence of ProtoActions (approach, grasp, move, drop, withdraw, rotate, follow, transform); myGym builds the task and pairs every ProtoAction with its reward, so no reward has to be written by hand.

**myGym 5.0 trains on the GPU.** Thousands of worlds are simulated at once in [Bullet 4](https://github.com/bulletphysics/bullet4), and the rollouts and the learner stay on the same device. A chain of ProtoActions that needed hours on the CPU now trains in minutes on one consumer graphics card.

We provide pretrained baselines for the G1, Tiago, Nico and Pepper humanoids and for Kuka, Panda, UR and other robotic arms.

## What is new in myGym 5.0

- **Physics on the GPU.** A second simulator next to PyBullet: Bullet 4 with 4,096 or more worlds on one card. The GPU task reads the same config files and gives the same observations, actions and rewards as the PyBullet one, so networks trained on the GPU also run in PyBullet (`test_gpu.py --env pybullet`) and can be exported for `test.py`.
- **GPU algorithms.** Our own runner in `myGym/gpu`, modelled on [rsl_rl](https://github.com/leggedrobotics/rsl_rl) and with no new dependency: PPO and ACKTR with one network, **MultiPPO** and **MultiACKTR** with one network per ProtoAction. The worlds are routed to the network of their active ProtoAction and every network learns only from its own steps.
- **MultiPPO and MultiACKTR, new implementations.** MultiACKTR (natural-gradient training with K-FAC) is back, for Stable-Baselines3 on the CPU (`train.py -a multiacktr`) and on the GPU. Networks can be frozen, stored one per ProtoAction and loaded into another chain.
- **PRAG generator.** `prag_train.py` creates tasks in the [PRAG](https://arxiv.org/abs/2507.09167) fashion: it combines ProtoActions into sequences, checks each one symbolically and with the oraculum in the simulator, trains those that pass and prints their success rates.
- **ProtoActions.** A library of ProtoAction networks that grows with a curriculum: a new chain trains only the ProtoAction it adds and reuses the rest. New are the Rotate ProtoAction with pose steps, Drop and Withdraw on the GPU, chains with repeated ProtoActions, and two experiment drivers that compare the library with classical PPO and with training from scratch (`myGym/gpu/experiment.py`, `myGym/gpu/compositionality.py`).
- **Videos of evaluations.** Every experiment can store one solved and one unsolved episode per method as mp4 or gif.

![Four methods on the task approach, grasp, move, rotate](myGym/images/v5/agmr_four_methods.gif "AGMR: classical PPO, classical PPO with pose steps, MultiPPO from scratch, MultiPPO with the ProtoAction library")

*Approach, grasp, move and rotate (AGMR) on the Unitree G1, the same scene for four methods trained on the GPU with the same number of steps. Top: PPO with one network and a hand-written reward, with joint targets (left) and with pose steps (right). Bottom: MultiPPO with one network per ProtoAction, trained from scratch (left) and put together from the ProtoAction library (right).*

| A chain of eight ProtoActions | A new chain without training |
|---|---|
| ![AGMDWAGR](myGym/images/v5/chain_of_eight_protoactions.gif "Approach, grasp, move, drop, withdraw, approach, grasp, rotate") | ![AGRDW](myGym/images/v5/new_chain_without_training.gif "Approach, grasp, rotate, drop, withdraw") |
| Approach, grasp, move, drop, withdraw, approach, grasp, rotate: six networks, the second approach and grasp reuse the first ones. | Approach, grasp, rotate, drop, withdraw: an order the library was never trained on, solved by networks it already had. |

### The best result: a ProtoAction library needs about nine times fewer steps

![Training steps until 90 % success while the chain grows](myGym/images/v5/protoaction_library_steps.png "Steps until 90 % success, per stage and summed")

A curriculum grows the chain from one ProtoAction to eight (A, AG, AGM, AGMD, AGMDW, AGMDWA, AGMDWAG, AGMDWAGR). Three methods train side by side, seven seeds each:

| Method | Steps until 90 % success, summed over the eight stages | Success on the full chain at the end |
|---|---:|---:|
| MultiPPO with a ProtoAction library (trains only the new network) | **27.5 M** | 93.8 ± 2.8 % |
| MultiPPO, every chain from scratch | at least 241.8 M | 86.1 ± 8.0 % |
| PPO, one network, hand-written reward | at least 251.7 M | 71.5 ± 10.0 % |

- On the short chains (A, AG, AGM) the three methods do not differ. From the fourth stage on the library is the fastest in every stage.
- Repeated ProtoActions cost the library nothing: the second approach and the second grasp worked without training in 6 and 7 of 7 seeds.
- A chain in a new order (AGRDW) was solved by the finished library in 93.7 % of the episodes without any training, in all seven seeds.
- What the result does not say: the final success of the library and of training from scratch does not differ significantly, the gain is in the training cost. The two other methods start every stage with new networks; keeping their networks between stages was not tested. Everything is simulation.

The whole comparison (21 curricula, 4.85 billion steps) took 11.2 hours on one RTX 5060 Ti.

## Speed on an RTX 5060 Ti

One training on an RTX 5060 Ti (16 GB) with an i5-12400F, robot G1 with joint control (33 numbers per action), measured over whole trainings:

| Task | Algorithm | Worlds | Steps per second | What it means |
|---|---|---:|---:|---|
| Reach (A) | PPO | 256 | 31,000 | |
| Reach (A) | PPO | 1,024 | 115,000 | |
| Reach (A) | PPO | 4,096 | 392,000 | 98 % success after 38 s |
| Reach (A) | PPO | 8,192 | 590,000 | 99.9 % success after 50 s |
| Approach, grasp, move (AGM) | MultiPPO, 3 networks | 4,096 | 207,000 | 40 M steps in 3.2 min, 90 % success after about 2 min |
| Approach, grasp, move (AGM) | MultiACKTR, 3 networks | 4,096 | 287,000 | 40 M steps in 2.3 min |
| AGM, three trainings at once | MultiPPO | 3 × 4,096 | 671,000 in total | the card is full from three trainings on |
| For comparison: PyBullet on the CPU, `train.py` | PPO | 1 process | 380 | |
| For comparison: PyBullet on the CPU, `train.py` | PPO | 12 processes | 2,500 in total | |

- Memory on the card for one training with 4,096 worlds: 0.84 GB (MultiPPO), 1.22 GB (MultiACKTR); about 0.13 GB more per 1,000 worlds. Host RAM: about 1.7 GB per training.
- Steps get more expensive as the networks learn (the arm rests on the table, the object sits in the hand): the AGM training starts at 350,000 steps per second and ends at 207,000.
- After 40 M steps MultiPPO solves AGM in 94.9 % and MultiACKTR in 95.7 % of the episodes (three seeds each); the same networks in PyBullet: 92 % and 86 %.

All measurements, the comparison with PyBullet and what was found on the way: [docs/gpu_benchmarks.md](docs/gpu_benchmarks.md) and [docs/gpu_backend_spike.md](docs/gpu_backend_spike.md).

## Install myGym 5.0

Clone the repository:

```bash
git clone https://github.com/incognite-lab/mygym.git
cd mygym
```

### CPU version (PyBullet, Stable-Baselines3)

Everything except the training on the GPU simulator runs with it.

```bash
conda create -n mygym python=3.10
conda activate mygym
pip install -e .
```

If you face troubles with the mpi4py dependency, install the library: `sudo apt install libopenmpi-dev`

### GPU version (Bullet 4)

Needs Linux, an NVIDIA card with a driver that supports CUDA 13 (driver 595 or newer; an RTX 50 card needs the open kernel modules) and a second conda environment, because the Python module of Bullet 4 (Metamorphysics) needs Python 3.12 and is built from source. The build takes about five minutes.

```bash
# 1. The environment
conda create -y -n mygym-gpu -c conda-forge --override-channels python=3.12 pip
conda activate mygym-gpu
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 gymnasium==1.1.0 stable_baselines3==2.7.1 opencv-python==4.9.0.80 pybullet==3.2.7
pip install -e .
pip install numpy==1.26.4

# 2. The CUDA 13 compiler in the environment (PyTorch keeps its own CUDA 12.8 libraries)
conda install -y -n mygym-gpu -c conda-forge --override-channels cuda-version=13.2 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-driver-dev libcublas-dev cuda-nvtx-dev

# 3. Bullet 4 and Metamorphysics, cloned next to each other outside the myGym folder
git clone https://github.com/bulletphysics/bullet4 && git -C bullet4 checkout 837b91d
git clone https://github.com/bulletphysics/metamorphysics && git -C metamorphysics checkout 5bde24e
cd metamorphysics
pip install -r requirements.txt
export CUDA_HOME=$CONDA_PREFIX CUDA_PATH=$CONDA_PREFIX
CMAKE_ARGS="-DB4_DIR=$PWD/../bullet4 -DB4_CPU=OFF -DMMP_BUILD_TDS=OFF -DMMP_BUILD_BROWSER=OFF -DCMAKE_CUDA_COMPILER=$CONDA_PREFIX/bin/nvcc -DCUDAToolkit_ROOT=$CONDA_PREFIX" pip install --no-build-isolation -e . -C build-dir=build/quick-cuda
python tests/smoke.py
```

- The second `pip install numpy==1.26.4` is there because the editable install of myGym can pull numpy 2.
- Bullet 4 is an alpha release, so the two commits are pinned. Its CUDA build needs the CUDA 13 toolkit; with 12.8 it does not compile.
- Without an NVIDIA card: build with `-DB4_CPU=ON -DB4_CROSS_PLATFORM_DETERMINISTIC=ON` instead of `-DB4_CPU=OFF` and the two CUDA options. That is enough for `train_gpu.py --device cpu` and for the unit tests.

Older versions: myGym 3.7 with Stable Baselines 1 and Gym is on the branch `mygym-3.7`.

## Quickstart: train on the GPU

All commands of this README from here on are run from the folder `myGym` inside the repository.

```bash
cd myGym
conda activate mygym-gpu

# Does the runner work? A pure-torch task with two networks in a chain, no simulator needed (seconds)
python train_gpu.py --env toy -a multippo --toy_stages 2 -n 1024 -s 2000000 -l trained_models/gpu/toy

# Reach with PPO, 4,096 worlds: 20 M steps in about a minute
python train_gpu.py --env bullet4 -cfg configs/AGM.json --override task_type=A -a ppo -n 4096 -s 20000000 -l trained_models/gpu/reach

# Approach, grasp, move with one network per ProtoAction: 40 M steps in a few minutes
python train_gpu.py --env bullet4 -cfg configs/AGM.json -a multippo -n 4096 -s 40000000 -l trained_models/gpu/agm
python train_gpu.py --env bullet4 -cfg configs/AGM.json -a multiacktr -n 4096 -s 40000000 -l trained_models/gpu/agm_acktr

# Test the trained networks: on the GPU, and the same networks in PyBullet
python test_gpu.py -l trained_models/gpu/agm -e 1000
python test_gpu.py -l trained_models/gpu/agm --env pybullet -n 12 -e 100

# Export for test.py and watch them in the PyBullet GUI
python -m myGym.gpu.export -l trained_models/gpu/agm
python test.py -cfg trained_models/gpu/agm/pybullet/train.json -g 1
```

- Algorithms (`-a`): `ppo`, `acktr` (one network), `multippo`, `multiacktr` (one network per ProtoAction).
- `train_gpu.py` reads the same config files as `train.py`; `--override key=value` replaces entries of the config, `--set key=value` changes settings of the algorithm (for example `--set learning_rate=3e-4`).
- A run folder holds `progress.jsonl`, `evaluation_results.json`, `task.json` and one folder with `model.pt` per network.
- `train_gpu.py` covers the robot `g1` with `joints_gripper` actions and chains of approach, grasp, move, drop, withdraw and follow; rotate with pose steps is part of the experiment tasks below. Other robots and action types train with `train.py`.
- `--switch_penalty 1` brings back the chain reward as it was before myGym 5.0, where the first step of a new ProtoAction was charged the jump between the two distances. With it the networks learn to stop just before the grasp is complete; it is kept for comparison.

### The ProtoAction experiments

```bash
# Eight methods (PPO, ACKTR, both with pose steps, MultiPPO, MultiACKTR, the two ProtoAction curricula) on AGM, AGR and AGMR
python -m myGym.gpu.experiment prepare --out trained_models/protoaction_gpu/first
python -m myGym.gpu.experiment launch --out trained_models/protoaction_gpu/first --jobs 3
python -m myGym.gpu.experiment exchange --out trained_models/protoaction_gpu/first
python -m myGym.gpu.experiment_report --out trained_models/protoaction_gpu/first

# The growing chain A, AG, ... AGMDWAGR and the new chain AGRDW: three methods side by side
python -m myGym.gpu.compositionality prepare --out trained_models/protoaction_gpu/chain --seeds 1
python -m myGym.gpu.compositionality launch --out trained_models/protoaction_gpu/chain
python -m myGym.gpu.compositionality_report --out trained_models/protoaction_gpu/chain
python -m myGym.gpu.compositionality_video --out trained_models/protoaction_gpu/chain
```

`prepare` writes the whole setup with all step counts before any run, `launch` can be stopped and started again, and the reports hold every table and figure. One seed of the growing chain takes about an hour and a half. The same kind of experiment for PyBullet on the CPU is described in [myGym/protoaction/README.md](myGym/protoaction/README.md).

## How to train new robots and tasks

### visualize_robot

Load a robot model and move every joint with its own slider.

```bash
python visualize_robot.py
```

### visualize_robot_ik

Test inverse kinematics by giving target positions and orientations.

```bash
python visualize_robot_ik.py
```

### taskchecker

Check that a configured task can be solved before it is trained.

```bash
python taskchecker.py
```

![The oraculum solves a task to check that it is feasible](myGym/images/workspaces/oraculum.gif "Oraculum")

### train

Train the selected robot on the selected task in PyBullet with Stable-Baselines3.

```bash
# Default training (configs/AGM.json)
python train.py

# Train with a specific config
python train.py --config configs/AGMD.json

# Train with the GUI
python train.py --config configs/AGM.json -g 1

# One network per ProtoAction
python train.py --config configs/AGM.json -a multippo
python train.py --config configs/AGM.json -a multiacktr

# Train for a given number of steps
python train.py --config configs/AGM.json -s 100000
```

### prag_train

Automatic task trainer in the [PRAG](https://arxiv.org/abs/2507.09167) fashion. Name a robot, a few objects, the predicates to check and the ProtoActions to combine. The script creates ProtoAction sequences from them, checks each one symbolically and with the oraculum in the simulator, trains every scenario that passes and prints the success rates.

```bash
# The simple example: G1 humanoid, three objects, sequences of 5 ProtoActions,
# 10000 training steps and 10 evaluation episodes per scenario
python prag_train.py

# Your own setup (copy rddl/prag_simple.json and edit it)
python prag_train.py -cfg my_setup.json

# Create and check the scenarios only, do not train
python prag_train.py --check-only

# Number of simulator runs and trainings done at the same time
python prag_train.py --jobs 2
```

The whole config of the simple example (`myGym/rddl/prag_simple.json`):

```json
{
    "robot": "g1",
    "objects": ["apple", "tuna_can", "banana"],
    "predicates": ["GripperAt", "IsHolding", "Near"],
    "protoactions": ["approach", "grasp", "move", "rotate", "drop", "withdraw"],

    "sequence_length": 5,
    "scenarios": 10,

    "oraculum_episodes": 10,
    "oraculum_min_success_rate": 0.6,

    "train_steps": 10000,
    "eval_episodes": 10
}
```

The run prints how many scenarios were created, how many passed the symbolic checker (no going in circles, and possible to set up as a myGym task) and how many passed the oraculum checker in the simulator, then the success rate of every trained scenario. The same config gives the same scenarios in every run. Any other training setting (`algo`, `seed`, `max_episode_steps`, ...) can be added to the config; the rest comes from `myGym/rddl/rddl_config.json`. Results, configs, logs and trained models of a run are kept in `myGym/trained_models/prag/<config name>_<date>_<time>/`.

Sequences with `rotate` are created but do not pass the symbolic checker yet: a task made by this generator has no target orientation, so they cannot be run.

### show

Interactive launcher for viewing training results and testing trained models.

```bash
python show.py
```

## Unit Tests

Tests of version 5.0 (from the folder `myGym`; the GPU tests run on the CPU and, if there is one, on the GPU):

| Test | What it checks |
|---|---|
| `python unittest/test_v5_release.py` | the commands of this README: all four algorithms from the command line, the GPU quickstart with evaluation and export, the experiment drivers |
| `python unittest/test_gpu_algos.py` | the runner: PPO against Stable-Baselines3, K-FAC, routing of worlds to networks, checkpoints, learning of toy tasks |
| `python unittest/test_gpu_task.py` | the GPU task against PyBullet: observations, rewards, switching of ProtoActions |
| `python unittest/test_gpu_protoaction.py` | the tasks AGM, AGR and AGMR of the first experiment, pose steps, the ProtoAction library |
| `python unittest/test_gpu_composition.py` | chains with drop, withdraw and repeated ProtoActions, the stage rule of the growing chain |
| `python unittest/test_multiacktr.py` | MultiACKTR for Stable-Baselines3 |
| `python unittest/test_universal_reward.py` | the reward of a chain of ProtoActions, without a simulator |
| `python unittest/test_prag_train.py`, `python unittest/test_rddl_pipeline.py` | the PRAG trainer and the task generator |
| `python unittest/test_protoaction.py` | the ProtoAction experiment in PyBullet (61 tests in parallel with 10 GB of memory; `--serial` needs 1.5 GB and about 13 minutes) |

Tests of robots and tasks:

```bash
# Joint limits of all robots
python unittest/test_robots.py

# Reachable volume of a robot with inverse kinematics, with a 3D plot
python unittest/test_robot_reachability.py

# train.py with every config file in the folder configs
python unittest/test_train_configs.py

# The oraculum (automatic solver) with every config file
python unittest/test_oraculum_configs.py
```

For more details, see `myGym/unittest/README.md`.

## Robots

| Robot  |Type| Gripper  | DOF  | Parameter value |
|---|---|---|---|---|
| UR-3  | arm  | no gripper  |  6 | ur3  |
| UR-5  | arm  | no gripper  |  6 | ur5  |
| UR-10  | arm  | no gripper  |  6 | ur10  |
| Kuka IIWA | arm  | magnetic, gripper  |  6 |  kuka |
| Reachy  | arm  | passive palm  |  7 | reachy  |
| Leachy  | arm  | passive palm  |  7 | leachy  |
|  Franka-Emica | arm  | gripper  | 7  |  panda |
| Jaco arm  | arm  |  two finger |  13 | jaco  |
| Gummiarm  | arm  | passive palm  |  13 | gummi  |
| Human Support Robot (HSR) | arm | gripper | 7 | hsr |
| ABB Yumi  | dualarm  | two finger  |  12 | yumi  |
| ReachyLeachy  | dualarm  | passive palms  |  14 | reachy_and_leachy |
| Pepper  | humanoid | 5 fingers  |  20 | pepper  |
| Tiago | humanoid  | 2 fingers  |  19 | tiago  |
| Nico  | humanoid  | 4 fingers  |  14 | nico  |
| G1  | humanoid  | 3 fingers  |  42 | g1  |

## Changelog

**5.0** (December 2026)
- Training on the GPU with Bullet 4: `train_gpu.py`, `test_gpu.py`, export to PyBullet
- GPU runner with PPO, ACKTR, MultiPPO and MultiACKTR
- MultiACKTR for Stable-Baselines3
- PRAG trainer `prag_train.py`; the task generator gives runnable, checked tasks and the same tasks for the same seed
- ProtoAction library and curriculum, Rotate with pose steps, two experiment drivers with reports and videos
- Repaired: the chain reward at the switch between two ProtoActions, the rollout buffer of MultiPPO, success counted in every episode after the first solved one

**4.0** (January 2026)
- Tasks without coding: a sequence of atomic actions in the config, rewards paired automatically
- Unitree G1 humanoid
- Scripts to check robots and tasks (`visualize_robot`, `visualize_robot_ik`, `taskchecker`), new unit tests
- All robots in one coordinate system; updated URDFs, IK solver and robot control; oraculum updates

**3.10** (April 2025)
- Stable-Baselines3 and Gymnasium
- New MultiPPO, training on any number of CPU processes
- Protorewards and atomic actions; the oraculum to test new tasks
- Nico robot and its environments; visualisation of training with subgoals and of network weights

**3.7** (February 2024)
- Robots Nico, Tiago and HSR; workspaces for human collaboration and for Tiago and Nico
- Algorithms for multi-step training, compositional rewards
- Several trainings in one graph; sim2real for Nico

**2.2** (March 2023)
- MultiACKTR; Tiago humanoid; language module (work in progress)
- Repairs of inverse kinematics and of the observation space

**2.1** (May 2022 to January 2023)
- Pick and place tasks; a pick and rotate task with different subgoals
- MultiPPO2, the first algorithm with several networks; multi-step rewards
- Training progress of several runs with their variability

**2.0** (January 2022)
- New train and test scripts; Bullet as the only physics engine (MuJoCo dropped)

**1.0 and 1.5** (2021)
- The basic version: one modular gym with workspaces (table, collaborative table, maze, drawer, fridge and others), 9 robotic arms, 2 dual arms and a humanoid, 54 objects
- Tasks reach, press, switch, turn, push, pick, place and poke with ready rewards
- Vision modules (YOLACT, VAE), randomisation of light, texture, size and camera
- Baselines trained with Stable Baselines

## Authors


![Incognite lab](myGym/images/incognitelogo.png "Incognite lab")


[Incognite lab - CIIRC CTU](https://incognite-lab.github.io) 

Core team:

[Michal Vavrecka](https://kognice.wixsite.com/vavrecka)

[Gabriela Sejnova](https://www.linkedin.com/in/gabriela-sejnova/)

[Megi Mejdrechova](https://www.linkedin.com/in/megi-mejdrechova)

[Nikita Sokovnin](https://www.linkedin.com/in/nikita-sokovnin-250939198/)

[Frederik Albl](https://incognite-lab.github.io)

[Sofia Ostapenko](https://incognite-lab.github.io)

[Radoslav Skoviera](https://incognite-lab.github.io)

Contributors:

Peter Basar, Michael Tesar, Vojtech Pospisil, Jiri Kulisek, Anastasia Ostapenko, Sara Thu Nguyen

## Citation

```bibtex
@INPROCEEDINGS{9643210,
  author={Vavrecka, Michal and Sokovnin, Nikita and Mejdrechova, Megi and Sejnova, Gabriela},
  booktitle={2021 IEEE 33rd International Conference on Tools with Artificial Intelligence (ICTAI)},
  title={MyGym: Modular Toolkit for Visuomotor Robotic Tasks},
  year={2021},
  pages={279-283},
  doi={10.1109/ICTAI52525.2021.00046}}
```

## Paper

[myGym: Modular Toolkit for Visuomotor Robotic Tasks](https://arxiv.org/abs/2012.11643)

[PRAG: Procedural Action Generator](https://arxiv.org/abs/2507.09167)
