"""
GPU training for myGym: many worlds simulated at once, rollouts and learner on one device.

    env.py         interface of a batched environment (tensors in, tensors out)
    networks.py    Gaussian actor-critic MLP, running observation normaliser
    storage.py     rollout storage on the device, GAE
    kfac.py        K-FAC optimizer
    algos/         PPO, ACKTR and the routing of worlds to several networks (MultiPPO, MultiACKTR)
    runner.py      collect, update, log, save, evaluate
    checkpoint.py  own checkpoint format, conversion from and to Stable-Baselines3 policies
    evaluate.py    evaluation in the result format of train.py
    export.py      a run folder in train.py's format, for test.py
    envs/          environments: pure-torch toy tasks, PyBullet workers, batched myGym chain tasks
    sim/           simulator backends of the batched tasks (Bullet 4) and link kinematics in torch

Entry points: train_gpu.py, test_gpu.py, python -m myGym.gpu.export. Plan and state of the work:
GPU_TRAINING_PLAN.md in the repository root; measurements: docs/gpu_benchmarks.md, docs/gpu_backend_spike.md.
"""
