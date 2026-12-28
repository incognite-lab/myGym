
[![Generic badge](https://img.shields.io/badge/OS-Linux,Win-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Computation-CPU,GPU-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Language-Python:3.10-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Physics-Bullet-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Env-Gymnasium-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Learning-Torch-green.svg)](https://shields.io/)
[![Generic badge](https://img.shields.io/badge/Maintained-Yes-green.svg)](https://shields.io/)


![alt text](myGym/images/mygym40.png "myGym")

We introduce myGym, a toolkit suitable for fast prototyping of neural networks in the area of robotic manipulation and navigation. 

From version 4.0 you can easily create new training task without coding. You will just specify target objects in config, create long horizon task as sequence of atomic actions vocabulary (approach,withdraw,grasp,drop,move,rotate,follow,trasform) and select robot. Your task will be automatically build with the rewards paired for each stag.  It is possible to train multiple networks (multippo) within one task.

There are also novel functions to automatize workflow. Load new objects and robots, check their physical functionality (test_robot, test_robot_ik), configure task and test its  feasibility via taskchecker, and let it train on CPU,GPU you specify. After training visualize and benchmark via show command. 

We provide pretrained baselines for G1,Tiago, Nico and Pepper humanoids and also Kuka, Panda, UR and other robotic arms.

The next release will include [PRAG](https://arxiv.org/abs/2507.09167)  - procedural action generator 



## Install myGym 4.0

From myGym 3.10 there is Stable Baseline 3 and Gymnasium. 
If you want to use old myGym 3.7. with Stable Baselines1 and Gym, switch to branch mygym-3.7


Clone the repository:

`git clone https://github.com/incognite-lab/mygym.git`

`cd mygym`

Create Python 3.10 conda env:

`conda create -n mygym Python=3.10`

`conda activate mygym`

Install myGym:

`pip install -e .`

If you face troubles with mpi4py dependency install the lib:

`sudo apt install libopenmpi-dev`


## How to train new robot and tasks

### visualize_robot

It allows you to load and manipulate robot models in a 3D environment with joint sliders to control each joint independently.

```bash
python myGym/visualize_robot.py
```

### visualize_robot_ik

It allows you to test IK solutions by specifying target positions and orientations.

```bash
python myGym/visualize_robot_ik.py
```

### taskchecker


```bash
python myGym/taskchecker.py
```


### train

Train selected robot with preselcted task.

```bash
# Default training
python myGym/train.py

# Train with specific config
python myGym/train.py --config ./configs/train_A.json

# Train with GUI enabled
python myGym/train.py --config ./configs/train_A.json -g 1

# Train with multiprocessing
python myGym/train.py --config ./configs/train_A.json -i 4

# Train for specific number of steps
python myGym/train.py --config ./configs/train_A.json -s 100000
```

### prag_train

Automatic task trainer in the [PRAG](https://arxiv.org/abs/2507.09167) fashion. Name a robot, a few objects, the predicates to check and the protoactions to combine. The script creates protoaction sequences from them, checks each one symbolically and with the oraculum in the simulator, trains every scenario that passes and prints the success rates.

```bash
# The simple example: G1 humanoid, three objects, sequences of 5 protoactions,
# 10000 training steps and 10 evaluation episodes per scenario
python myGym/prag_train.py

# Your own setup (copy myGym/rddl/prag_simple.json and edit it)
python myGym/prag_train.py -cfg my_setup.json

# Create and check the scenarios only, do not train
python myGym/prag_train.py --check-only

# Number of simulator runs and trainings done at the same time
python myGym/prag_train.py --jobs 2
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

Sequences with `rotate` are created but do not pass the symbolic checker yet: a myGym task has no target orientation, so they cannot be run.

### train_gpu

Training on the GPU: thousands of worlds simulated at once in [Bullet 4](https://github.com/bulletphysics/bullet4), rollouts and learner on the same device. It reads the same config files as `train.py` and gives the same observations, actions, rewards and network switching, so the trained networks also run in PyBullet. Algorithms: `ppo`, `acktr`, `multippo`, `multiacktr`. So far for the robot `g1` with `joints_gripper` actions and chains of approach, grasp, move, drop, withdraw, follow.

```bash
cd myGym

# Reach (task type A) with PPO, 4,096 worlds: about a minute for 20 M steps
python train_gpu.py --env bullet4 -cfg configs/AGM.json --override task_type=A -a ppo -s 20000000 -l trained_models/gpu/reach

# Approach, grasp, move with one network per subgoal
python train_gpu.py --env bullet4 -cfg configs/AGM.json -a multippo -s 40000000 --switch_penalty 0 -l trained_models/gpu/agm

# Test the trained networks: on the GPU, and the same networks in PyBullet
python test_gpu.py -l trained_models/gpu/agm -e 1000
python test_gpu.py -l trained_models/gpu/agm --env pybullet -n 12 -e 100

# Export for test.py (to watch them in the GUI) and train.py
python -m myGym.gpu.export -l trained_models/gpu/agm
python test.py -cfg trained_models/gpu/agm/pybullet/train.json -g 1
```

`--switch_penalty 0` leaves out one term of the original chain reward: there the first step of a new subgoal is rewarded with the old subgoal's last distance minus the new one's first distance, which from grasp to move is a penalty of the whole object-goal distance. With it (the default, exactly as in PyBullet) the networks learn to stop just before the grasp is complete; without it MultiPPO and MultiACKTR reach about 95 % success on AGM in 40 M steps, which takes a few minutes.

Needs an NVIDIA GPU, the conda env `mygym-gpu` (Python 3.12) and a CUDA build of Bullet 4's Python module Metamorphysics (CUDA toolkit 13). Measurements, the comparison with PyBullet and the open points are in [docs/gpu_benchmarks.md](docs/gpu_benchmarks.md) and [docs/gpu_backend_spike.md](docs/gpu_backend_spike.md); tests: `python unittest/test_gpu_algos.py` and `python unittest/test_gpu_task.py`.

### show

The `interactive launcher for viewing training results and testing trained models.

```bash

python myGym/show.py

```

![alt text](myGym/images/workspaces/mygym310a.gif "Multireward")

## Unit Tests


#### test_robots.py
Tests robot URDF joint limit reachability for all robots in the robot dictionary.

```bash
python3 myGym/unittest/test_robots.py

```

#### test_robot_reachability.py
Tests robot IK reachability across a 3D volume. Generates a 3D plot of reachable points and bounding box.

```bash
python3 myGym/unittest/test_robot_reachability.py
```

#### test_train_configs.py
Tests train.py with all configuration files in the `./configs` folder. Reports which configs train successfully.

```bash
python3 myGym/unittest/test_train_configs.py

```

#### test_oraculum_configs.py
Tests the oraculum (automatic solver) with all configuration files. Verifies task feasibility.

```bash
python3 myGym/unittest/test_oraculum_configs.py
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

## Authors


![alt text](myGym/images/incognitelogo.png "test_work")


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

'@INPROCEEDINGS{9643210,
  author={Vavrecka, Michal and Sokovnin, Nikita and Mejdrechova, Megi and Sejnova, Gabriela},
  
  
  booktitle={2021 IEEE 33rd International Conference on Tools with Artificial Intelligence (ICTAI)}, 
  
  
  title={MyGym: Modular Toolkit for Visuomotor Robotic Tasks}, 
  
  
  year={2021},
  volume={},
  number={},
  pages={279-283},
  
  
  doi={10.1109/ICTAI52525.2021.00046}}'

## Paper

[myGym: Modular Toolkit for Visuomotor Robotic Tasks](https://arxiv.org/abs/2012.11643)
