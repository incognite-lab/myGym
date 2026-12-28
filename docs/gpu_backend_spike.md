# GPU simulator for myGym: Bullet 4 spike

Measured on 28 Dec 2026 on the development machine: RTX 5060 Ti 16 GB, driver 595.112.07, i5-12400F.
Simulator: Bullet 4 4.0.0-alpha (`bullet4` 837b91d) through its Python bindings Metamorphysics (5bde24e).
All numbers come from `myGym/gpu/sim/bullet4_gates.py`; run it again with

    cd /tmp && python <repository>/myGym/gpu/sim/bullet4_gates.py --device cuda -n 1024

**Decision: Bullet 4 is the GPU backend.** All seven gates pass; the MuJoCo Warp fallback is not needed.

## Gates

| Gate | Result |
|---|---|
| G1 build | Pass. The CUDA build needs the **CUDA 13** toolkit (it uses the CUDA-graph calls of 13); with 12.8 it does not compile. Toolkit 13.2 from conda-forge in the `mygym-gpu` env, build in about 5 minutes, `tests/smoke.py` passes. PyTorch keeps its own CUDA 12.8 runtime in the same env. |
| G2 robot | Pass. `g1_mygym.urdf` loads with a fixed base, 13 movable joints, same joint order and limits as in PyBullet. End-effector at the default pose equal to PyBullet's to 1e-4 m. Joint servo against PyBullet: see below. |
| G3 worlds | Pass. 1,024 robots, each with a free apple and a static goal object, built in 0.8 s. Objects of one world do not touch those of another; a pose write moves a static object. |
| G4 magnet and reset | Pass. A held object follows the end-effector (0.2 mm), a released one falls to the table; 256 of 1,024 worlds reset while the others go on unchanged. |
| G5 state access | Pass. Per call for 1,024 worlds: read all states 0.22 ms, write servo commands 0.15 ms, end-effector poses 0.7 ms (own kinematics in torch), write object poses 0.11 ms, write joint states 0.09 ms. |
| G6 speed and memory | Pass, see the table. Gate was 25,000 world steps/s. |
| G7 stability | Pass. 1,000,000 world steps with a new random command every step: all numbers finite, joints at most 0.001 rad past their limits. |

### Speed of the bare simulator (G6)

One robot with 7 colliding arm links, one free and one static object per world, random joint commands, state read and command write every step.

| Worlds | ms per step | World steps/s | GPU memory in use |
|---:|---:|---:|---:|
| 16 | 0.62 | 25,900 | 0.6 GB |
| 256 | 0.72 | 357,000 | 0.7 GB |
| 1,024 | 0.97 | 1,060,000 | 0.7 GB |
| 4,096 | 1.93 | 2,124,000 | 0.9 GB |
| 8,192 | 3.22 | 2,547,000 | 1.2 GB |

PyBullet on this machine: about 380 steps/s for one process, about 2,500 steps/s for 12 processes.

With trained networks the simulator is slower than with random commands, because the arms then touch the table and the objects all the time: 4.5 to 8.6 ms per step for 4,096 worlds (see `gpu_benchmarks.md`).

## How myGym's motor commands are reproduced

myGym's action `joints_gripper` gives, for every arm joint, a target angle, a speed limit and a force limit, and PyBullet's `POSITION_CONTROL` turns them into a velocity constraint. Bullet 4 has a PD controller with an effort limit per joint that cannot change per step. The backend (`Bullet4Backend.set_servo`) therefore sends every step

- target velocity = (target − angle) / time step, clipped to the action's speed limit,
- velocity gain = min(1000, force limit / (|target velocity − velocity| + 0.01)), position gain 0,

so the joint torque never exceeds the action's force limit.

**PyBullet's force limit counts 20 times.** myGym runs PyBullet with 20 sub-steps, and the motor's limit applies in each of them. Measured: the arm's shoulder needs 4.4 N·m to hold the default pose, and PyBullet holds it with `force` 0.3 and lets it sink with 0.2. The task therefore multiplies the action's force by 20 (`PYBULLET_FORCE_SCALE` in `chain_task.py`).

Joint angles against PyBullet for the same commands over 480 steps (2 s):

| Command | Mean difference | Largest |
|---|---:|---:|
| step to a new pose, force 300, speed 1.0 rad/s | 0.0000 rad | 0.001 rad |
| same, speed 0.3 rad/s | 0.0003 rad | 0.004 rad |
| force 0.5 | 0.0024 rad | 0.060 rad |
| force 0.3 (just enough to carry the arm) | 0.0033 rad | 0.064 rad |
| force 0.15 (the arm sinks) | 0.057 rad | 0.82 rad |
| no force, first 60 steps of the fall | 0.030 rad | 0.40 rad |
| new random command every step | 0.128 rad | 0.75 rad |

Other settings: one sub-step of 1/240 s, `pd_clamp_implicit=True` (without it the arm diverges), no rotor inertia (`armature` 0; with 0.01 a falling arm is slower than in PyBullet).

## Limits of the Python API that shaped the backend

- State is read and written through host copies (NumPy). That costs about 1 ms per step for 4,096 worlds, next to 1.2 ms for the simulation itself. Device pointers exist (`robot_array_ptr`, `bodies_ptr`); zero-copy access is a later speed step.
- Links without a collision shape have no body, so the simulator gives no pose for myGym's `endeffector` link. The backend computes link poses itself (`gpu/sim/kinematics.py`, equal to PyBullet's `getLinkState` to 3e-7 m).
- Bodies cannot be removed and mass and friction are fixed at creation: every world holds the same objects for the whole training.
- Collision shapes of the robot's links are one convex hull per mesh. Only the seven right-arm links collide; the torso and the legs do not reach the workspace.

## Setup

What was installed for these measurements (Ubuntu 24.04, NVIDIA driver 595, which supports CUDA up to 13.2):

```bash
# 1. conda env: Bullet 4's Python module needs Python 3.12
conda create -y -n mygym-gpu -c conda-forge --override-channels python=3.12 pip
conda activate mygym-gpu
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 gymnasium==1.1.0 stable_baselines3==2.7.1 opencv-python==4.9.0.80 pybullet==3.2.7
pip install -e .                     # in the myGym repository
pip install numpy==1.26.4            # the editable install can pull numpy 2

# 2. CUDA 13 compiler in the env (PyTorch keeps its own CUDA 12.8 libraries)
conda install -y -n mygym-gpu -c conda-forge --override-channels cuda-version=13.2 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-driver-dev libcublas-dev cuda-nvtx-dev

# 3. Bullet 4 and its Python module Metamorphysics, cloned next to each other
git clone https://github.com/bulletphysics/bullet4 && git -C bullet4 checkout 837b91d
git clone https://github.com/bulletphysics/metamorphysics && git -C metamorphysics checkout 5bde24e
cd metamorphysics
pip install -r requirements.txt
export CUDA_HOME=$CONDA_PREFIX CUDA_PATH=$CONDA_PREFIX
CMAKE_ARGS="-DB4_DIR=$PWD/../bullet4 -DB4_CPU=OFF -DMMP_BUILD_TDS=OFF -DMMP_BUILD_BROWSER=OFF -DCMAKE_CUDA_COMPILER=$CONDA_PREFIX/bin/nvcc -DCUDAToolkit_ROOT=$CONDA_PREFIX" \
  pip install --no-build-isolation -e . -C build-dir=build/quick-cuda
python tests/smoke.py
```

A CPU build (`-DB4_CPU=ON -DB4_CROSS_PLATFORM_DETERMINISTIC=ON`, without the two CUDA options) is enough for `--device cpu` and the unit tests.
