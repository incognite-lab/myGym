
[![Generic badge](https://img.shields.io/badge/OS-Linux,Win-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Computation-CPU,GPU-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Language-Python:3.10,3.12-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Physics-PyBullet,Bullet_4-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Env-Gymnasium-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Learning-Torch-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Maintained-Yes-green.svg)](https://shields.io/)


![myGym 5.0](myGym/images/mygym50.png "myGym 5.0")

myGym is a toolkit for training robots in simulation. Pick a robot, name the objects and write the task as a sequence of ProtoActions (approach, grasp, move, drop, withdraw, rotate, follow, transform). myGym builds the task and its rewards; no reward is written by hand.

**myGym 5.0 trains on the GPU**: thousands of worlds at once in [Bullet 4](https://github.com/bulletphysics/bullet4), with the learner on the same card. A task that took hours on the CPU trains in minutes.

## What is new in 5.0

- **GPU physics**: Bullet 4 next to PyBullet, same config files, observations, actions and rewards. Networks trained on the GPU also run in PyBullet.
- **GPU algorithms**: PPO, ACKTR, and MultiPPO and MultiACKTR with one network per ProtoAction.
- **MultiACKTR** also for training on the CPU (`train.py -a multiacktr`).
- **PRAG generator**: `prag_train.py` creates tasks from ProtoActions, checks them and trains them ([PRAG](https://arxiv.org/abs/2507.09167)).
- **ProtoAction library**: a new task trains only the ProtoAction it adds and reuses the trained ones. In a curriculum from one ProtoAction to eight this needed about nine times fewer steps than training every task from scratch.

![Four methods on approach, grasp, move, rotate](myGym/images/v5/agmr_four_methods.gif "Approach, grasp, move, rotate with four methods")

*Unitree G1: approach, grasp, move and rotate. Top: PPO with one network. Bottom: MultiPPO with one network per ProtoAction, from scratch (left) and from the ProtoAction library (right).*

| Eight ProtoActions in a row | A new task without training |
|---|---|
| ![AGMDWAGR](myGym/images/v5/chain_of_eight_protoactions.gif "Approach, grasp, move, drop, withdraw, approach, grasp, rotate") | ![AGRDW](myGym/images/v5/new_chain_without_training.gif "Approach, grasp, rotate, drop, withdraw") |
| Approach, grasp, move, drop, withdraw, approach, grasp, rotate | Approach, grasp, rotate, drop, withdraw, put together from trained networks |

## Speed on an RTX 5060 Ti

| Task | Algorithm | Worlds | Steps per second |
|---|---|---:|---:|
| Reach | PPO | 4,096 | 392,000 |
| Reach | PPO | 8,192 | 590,000 |
| Approach, grasp, move | MultiPPO | 4,096 | 207,000 |
| Approach, grasp, move | MultiACKTR | 4,096 | 287,000 |
| For comparison: PyBullet on the CPU, 12 processes | PPO | | 2,500 |

Reach is solved in under a minute, approach, grasp, move reaches 90 % success in about two minutes. One training with 4,096 worlds takes about 1 GB on the card. Details: [docs/gpu_benchmarks.md](docs/gpu_benchmarks.md).

## Install

One conda environment runs everything, on the CPU and on the GPU:

```bash
git clone https://github.com/incognite-lab/mygym.git
cd mygym
conda create -y -n mygym -c conda-forge --override-channels python=3.12 pip
conda activate mygym
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install numpy==1.26.4
```

That is enough for PyBullet training (`train.py`) and all tools. For training on the GPU add Bullet 4, built from source (about five minutes; needs an NVIDIA driver with CUDA 13 support, 595 or newer):

```bash
conda install -y -n mygym -c conda-forge --override-channels cuda-version=13.2 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-driver-dev libcublas-dev cuda-nvtx-dev
git clone https://github.com/bulletphysics/bullet4 && git -C bullet4 checkout 837b91d
git clone https://github.com/bulletphysics/metamorphysics && git -C metamorphysics checkout 5bde24e
cd metamorphysics
pip install -r requirements.txt
export CUDA_HOME=$CONDA_PREFIX CUDA_PATH=$CONDA_PREFIX
CMAKE_ARGS="-DB4_DIR=$PWD/../bullet4 -DB4_CPU=OFF -DMMP_BUILD_TDS=OFF -DMMP_BUILD_BROWSER=OFF -DCMAKE_CUDA_COMPILER=$CONDA_PREFIX/bin/nvcc -DCUDAToolkit_ROOT=$CONDA_PREFIX" pip install --no-build-isolation -e . -C build-dir=build/quick-cuda
python tests/smoke.py
```

Clone the two Bullet 4 repositories outside the myGym folder. Bullet 4 is an alpha release, so the commits are pinned. If mpi4py makes trouble: `sudo apt install libopenmpi-dev`. More in [docs/gpu_backend_spike.md](docs/gpu_backend_spike.md).

## Quickstart

Run all commands from the folder `myGym` inside the repository.

### Train on the GPU

```bash
cd myGym

# Reach with PPO: 20 M steps in about a minute
python train_gpu.py --env bullet4 -cfg configs/AGM.json --override task_type=A -a ppo -n 4096 -s 20000000 -l trained_models/gpu/reach

# Approach, grasp, move with one network per ProtoAction: a few minutes
python train_gpu.py --env bullet4 -cfg configs/AGM.json -a multippo -n 4096 -s 40000000 -l trained_models/gpu/agm
python train_gpu.py --env bullet4 -cfg configs/AGM.json -a multiacktr -n 4096 -s 40000000 -l trained_models/gpu/agm_acktr

# Test the networks on the GPU and in PyBullet
python test_gpu.py -l trained_models/gpu/agm -e 1000
python test_gpu.py -l trained_models/gpu/agm --env pybullet -n 12 -e 100

# Watch them in the PyBullet GUI
python -m myGym.gpu.export -l trained_models/gpu/agm
python test.py -cfg trained_models/gpu/agm/pybullet/train.json -g 1
```

Algorithms (`-a`): `ppo`, `acktr`, `multippo`, `multiacktr`. GPU training covers the robot `g1` with joint control; other robots train with `train.py`.

### Train on the CPU

```bash
python train.py --config configs/AGM.json
python train.py --config configs/AGM.json -a multippo
python train.py --config configs/AGM.json -a multiacktr -g 1
```

### Generate and train tasks with PRAG

```bash
python prag_train.py
python prag_train.py --check-only
python prag_train.py -cfg my_setup.json
```

The example setup is `myGym/rddl/prag_simple.json`: a robot, objects, predicates and the ProtoActions to combine.

### Tools

```bash
python visualize_robot.py        # move every joint of a robot with sliders
python visualize_robot_ik.py     # test inverse kinematics
python taskchecker.py            # check that a task can be solved
python show.py                   # view results and test trained models
```

### ProtoAction experiments

```bash
python -m myGym.gpu.experiment --help          # AGM, AGR, AGMR with four methods
python -m myGym.gpu.compositionality --help    # one chain that grows from one ProtoAction to eight
python -m myGym.gpu.prag_family --help         # all sixteen tasks the PRAG generator gives for six ProtoActions
```

They compare the ProtoAction library with classical PPO and with training from scratch, and write reports and videos. The PyBullet version is described in [myGym/protoaction/README.md](myGym/protoaction/README.md).

## Unit tests

```bash
python unittest/test_v5_release.py        # the commands of this README
python unittest/test_gpu_algos.py         # GPU algorithms
python unittest/test_gpu_task.py          # GPU task against PyBullet
python unittest/test_multiacktr.py        # MultiACKTR on the CPU
python unittest/test_universal_reward.py  # rewards of ProtoActions
python unittest/test_prag_train.py        # PRAG trainer
python unittest/test_robots.py            # joint limits of all robots
```

All tests are described in `myGym/unittest/README.md`.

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

- **5.0** (December 2026): GPU training with Bullet 4; GPU PPO, ACKTR, MultiPPO and MultiACKTR; MultiACKTR on the CPU; PRAG trainer; ProtoAction library; repaired chain reward.
- **4.0** (January 2026): tasks without coding from sequences of atomic actions; Unitree G1; tools to check robots and tasks; all robots in one coordinate system.
- **3.10** (April 2025): Stable-Baselines3 and Gymnasium; new MultiPPO; protorewards; oraculum; Nico robot.
- **3.7** (February 2024): Nico, Tiago and HSR robots; multi-step training; compositional rewards; sim2real for Nico. Kept on the branch `mygym-3.7` (Stable Baselines 1, Gym).
- **2.2** (March 2023): MultiACKTR; Tiago humanoid.
- **2.1** (2022): pick and place and pick and rotate tasks; MultiPPO2, the first algorithm with several networks.
- **2.0** (January 2022): new train and test scripts; Bullet as the only physics engine.
- **1.0** (2021): the basic version: modular gym with workspaces, 12 robots, 54 objects, vision modules and basic tasks (reach, push, pick, place and others).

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
