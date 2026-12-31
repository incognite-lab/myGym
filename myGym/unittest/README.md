# myGym Unit Tests

This directory contains unit tests for the myGym project.

## Available Tests

### test_robots.py
Tests robot URDF joint limit reachability for all robots in the robot dictionary.

**Usage:**
```bash
python3 myGym/unittest/test_robots.py [--gui]
```

Options:
- `--gui`: Visualize the tests in PyBullet GUI

### test_robot_reachability.py
Tests robot IK reachability across a 3D volume. This test spawns an IK target in a grid volume and checks whether the robot can reach each point. It outputs a 3D plot of reachable points and the bounding box of the reachable volume.

**Usage:**
```bash
# Run with interactive robot selection and default volume parameters ([-1,-1,-1] to [1,1,1], step 0.1)
python3 myGym/unittest/test_robot_reachability.py

# Test specific robot
python3 myGym/unittest/test_robot_reachability.py --robot kuka

# Test with GUI visualization
python3 myGym/unittest/test_robot_reachability.py --robot panda --gui

# Test with custom volume and step size
python3 myGym/unittest/test_robot_reachability.py --robot ur3 --min 0.2 0.2 0.2 --max 0.8 0.8 0.8 --step 0.1

# Test with orientation constraint (default: position-only IK)
python3 myGym/unittest/test_robot_reachability.py --robot kuka --with-orientation --euler 0 0 1.57

# Test with custom threshold
python3 myGym/unittest/test_robot_reachability.py --robot jaco --threshold 0.03
```

Options:
- `--robot ROBOT`: Robot key from r_dict (if not provided, interactive selection)
- `--gui`: Run with PyBullet GUI (default: no GUI)
- `--with-orientation`: Use orientation constraint in IK (default: position only)
- `--euler ROLL PITCH YAW`: Euler angles for orientation in radians (default: 0 0 0)
- `--min X Y Z`: Minimum coordinates for test volume (default: -1 -1 -1)
- `--max X Y Z`: Maximum coordinates for test volume (default: 1 1 1)
- `--step STEP`: Grid step size (default: 0.1)
- `--threshold THRESHOLD`: Distance threshold for reachability in meters (default: 0.05)

**Output:**
The test will:
1. Display progress during testing
2. Show reachability statistics (total points, reachable percentage)
3. Output the 3D bounding box lower and upper bounds of reachable volume
4. Generate a 3D plot saved to `/tmp/reachability_<robotname>.png` (Unix/Linux)

### test_train_configs.py
Tests train.py with all configuration files in the `./configs` folder. This test runs the training script with a specified number of steps (default: 10000) for each config file and reports which configs trained successfully.

**Usage:**
```bash
# Test all configs with default settings (10000 steps, 1200s timeout)
python3 myGym/unittest/test_train_configs.py

# Test all configs with custom step count
python3 myGym/unittest/test_train_configs.py --steps 5000

# Test a specific config file
python3 myGym/unittest/test_train_configs.py --config train_A_nico.json

# Custom timeout per config (in seconds)
python3 myGym/unittest/test_train_configs.py --timeout 600
```

Options:
- `--steps STEPS`: Number of training steps to run (default: 10000)
- `--timeout TIMEOUT`: Timeout in seconds for each config test (default: 1200)
- `--config CONFIG`: Test only a specific config file (provide filename or path)

**Output:**
The test will:
1. Print each config name with a ✔ OK mark if training succeeds without errors
2. Print a summary table at the end showing:
   - Total configs tested
   - Number of successful configs
   - Number of failed configs
3. Display a detailed list of successfully trained configs
4. Display failed configs with error messages (if any)

**Requirements:**
All dependencies from `pyproject.toml` must be installed:
```bash
pip install -e .
```

### test_rddl_pipeline.py
Tests the RDDL/PRAG task pipeline in `myGym/rddl`: that the bundled generator starts, that generated tasks are translated to myGym configs correctly (and that tasks a config cannot express are rejected with a clear error), that sequences going in circles and repeated tasks are filtered out, that the feasibility verdict is a success rate, and that `Rewarder.reset()` clears the goal flag between episodes. No simulator is started; the whole file runs in a few seconds.

**Usage:**
```bash
python3 myGym/unittest/test_rddl_pipeline.py
```

### test_prag_train.py
Tests the automatic PRAG trainer (`myGym/prag_train.py`): that mistakes in its config are explained, that scenarios are created with the real generator, come out the same in every run and pass the symbolic check only if they can run in myGym, that the oraculum verdict and the training results are read correctly, that a whole run prints the funnel and the success rates, and that an interrupted run stops its simulator processes. The simulator is replaced by a stand-in; the file runs in about half a minute.

**Usage:**
```bash
python3 myGym/unittest/test_prag_train.py
```

### test_oraculum_configs.py
Tests the oraculum method with all configuration files in the `./configs` folder. This test runs test.py with oraculum control (`-ct oraculum`) for each config file and checks if the tasks can be successfully completed. The test runs a specified number of trials (default: 5) for each config and marks it as successful if at least a minimum number of trials succeed (default: 5).

**Usage:**
```bash
# Test all configs with oraculum method (5 trials per config, requires 5 successes)
python3 myGym/unittest/test_oraculum_configs.py

# Test with custom number of trials
python3 myGym/unittest/test_oraculum_configs.py --trials 10

# Test a specific config file
python3 myGym/unittest/test_oraculum_configs.py --config train_A.json

# Custom timeout per config (in seconds)
python3 myGym/unittest/test_oraculum_configs.py --timeout 300

# Custom minimum successful trials required
python3 myGym/unittest/test_oraculum_configs.py --min-success 3
```

Options:
- `--trials TRIALS`: Number of trials (eval_episodes) to run per config (default: 5)
- `--timeout TIMEOUT`: Timeout in seconds for each config test (default: 300)
- `--config CONFIG`: Test only a specific config file (provide filename or path)
- `--min-success MIN_SUCCESS`: Minimum number of successful trials required (default: 5)

**Output:**
The test will:
1. Print each config name with a ✔ OK mark if it passes the minimum success criteria
2. Print a summary table at the end showing:
   - Total configs tested
   - Number of successful configs
   - Number of failed configs
3. Display a detailed list of successfully tested configs with success counts
4. Display failed configs with success counts and error messages (if any)

**Requirements:**
All dependencies from `pyproject.toml` must be installed:
```bash
pip install -e .
```

### Tests of myGym 5.0 (GPU training, MultiACKTR, ProtoActions)

Run them from the folder `myGym`. The GPU tests run on the CPU and, when there is one, on the GPU (`--device cpu` or `--device cuda` picks one; `--only <text>` runs the tests whose name contains the text).

| Test | What it checks | Needs |
|---|---|---|
| `test_v5_release.py` | What the README of version 5.0 promises, from the command line: its commands, config files and pictures exist; `train_gpu.py` trains `ppo`, `acktr`, `multippo` and `multiacktr` and `test_gpu.py` evaluates the run folders; the quickstart on the GPU simulator with evaluation and export for `test.py`; the experiment drivers start. | PyTorch; Bullet 4 for two of its nine tests (skipped with a note without it) |
| `test_predicate_layers.py` | The predicates are the same in the simulator, the task generator, the translation of generated tasks and as tensors for the GPU tasks: same names, same verdicts on random scenes; `ObjectAtPose`, `Lifted`, `AtRest`, `GripperAway`; tasks with a Rotate become myGym tasks; a generated task's predicates gate the stages of a GPU task. | PyTorch; Bullet 4 for one of its eight tests (skipped with a note without it) |
| `test_gpu_algos.py` | The runner of `myGym/gpu`: storage and GAE, PPO against Stable-Baselines3, K-FAC against the CPU implementation, routing of worlds and transitions to several networks, checkpoints and their conversion, learning of the toy tasks. | PyTorch, Stable-Baselines3 |
| `test_gpu_task.py` | The GPU task against the PyBullet environment: observations, rewards step by step, switching of ProtoActions, replay of recorded PyBullet episodes. | Bullet 4, PyBullet |
| `test_gpu_protoaction.py` | The tasks AGM, AGR and AGMR of the ProtoAction experiment on the GPU, pose steps, the hand-written reward, the library of networks. | Bullet 4 |
| `test_gpu_composition.py` | Chains with drop, withdraw and repeated ProtoActions, the milestones of the growing chain and its stage rule. | Bullet 4 |
| `test_gpu_prag_family.py` | The task family of the PRAG generator on the GPU: the generator gives the same sixteen chains, their order and targets, drop and withdraw where nothing was carried, the code of the ProtoAction for a single network, the driver and its report from the command line. | Bullet 4 for five of its eleven tests |
| `test_multiacktr.py` | MultiACKTR for Stable-Baselines3: K-FAC statistics and natural gradient, routing, a two-stage task. | Stable-Baselines3 |
| `test_universal_reward.py` | The reward of a chain of ProtoActions (`envs/rewards.py`): the settings of the eight ProtoActions, the terms of one step, tolerance with error cost and goal bonus, the start of the next ProtoAction. No simulator. | NumPy |
| `test_protoaction.py` | The ProtoAction experiment in PyBullet (61 tests in parallel groups, 10 GB of memory; `--serial` runs them one after another). | PyBullet |

```bash
cd myGym
python unittest/test_v5_release.py
python unittest/test_predicate_layers.py
python unittest/test_gpu_algos.py
python unittest/test_gpu_task.py
python unittest/test_gpu_protoaction.py
python unittest/test_gpu_composition.py
python unittest/test_gpu_prag_family.py
python unittest/test_multiacktr.py
python unittest/test_universal_reward.py
```

## Running All Tests

To run all tests in this directory:
```bash
cd myGym/unittest
python3 test_robots.py
python3 test_robot_reachability.py --robot kuka
python3 test_train_configs.py
python3 test_oraculum_configs.py
```

## Notes

- Tests require all project dependencies to be installed
- Training tests can take significant time depending on the number of steps and configs
- Oraculum tests can take significant time depending on the number of trials and configs
- Failed tests will show error messages to help with debugging
- Tests return appropriate exit codes (0 for success, 1 for failures)
