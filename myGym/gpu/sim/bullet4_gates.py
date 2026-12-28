#!/usr/bin/env python3
"""
Gates of the Bullet 4 backend (GPU_TRAINING_PLAN.md, phase 2): can Bullet 4 (Python module
metamorphysics) simulate what myGym's chain tasks need? Each gate prints what it measured and
PASS or FAIL; docs/gpu_backend_spike.md records the results.

    python gpu/sim/bullet4_gates.py                       all gates on the GPU if there is one
    python gpu/sim/bullet4_gates.py --device cpu -n 64    on the CPU backend
    python gpu/sim/bullet4_gates.py --gates G2 G6         some gates only

    G2  robot      g1_mygym.urdf as a fixed-base articulation; joints as in PyBullet; the joint
                   servo follows PyBullet's position control at several speed and force limits
    G3  worlds     N robots in separate worlds, each with a free object and a static goal object
    G4  magnet     pose writes hold the object at the end-effector, releasing drops it; selected
                   worlds are reset while the others go on
    G5  state      joint state and object poses of all worlds every step, cost of the access
    G6  speed      steps per second and memory for several numbers of worlds
    G7  stability  random actions for many steps without non-finite numbers or flying bodies

Run it with an interpreter that has metamorphysics (conda env mygym-gpu). The comparison of G2
needs pybullet as well.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

MYGYM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(MYGYM))
from myGym.gpu.sim.backend import ObjectSpec, RobotSpec  # noqa: E402
from myGym.gpu.sim.bullet4 import Bullet4Backend, hull_points, obj_vertices  # noqa: E402

URDF = os.path.join(MYGYM, "envs", "robots", "unitree", "g1_mygym.urdf")
OBJECTS = os.path.join(MYGYM, "envs", "objects", "household", "obj")
# myGym's g1 and the AGM scene (utils/helpers.py, configs/AGM.json, envs/env_object.py)
BASE_POSITION = (-0.3, 0.0, 0.07)
DEFAULT_JOINTS = [0.33, -0.11, -0.16, 0.69, -1.42, -0.89, -0.17, -0.01, 0.19, 0.39, 0.72, 0.0, 0.0]
ARM_JOINTS, GRIPPER_JOINTS = 10, 3
STEP = 1.0 / 240.0
MAX_VELOCITY, MAX_FORCE, GRIPPER_VELOCITY = 1.0, 300.0, 2.0
# PyBullet turns the motor's `force` into an impulse limit of force x time step and applies it in each
# of myGym's 20 sub-steps, so a joint gets up to 20 x force (measured: the g1 arm, whose shoulder
# carries 4.4 N m, holds its pose with force 0.3 and sags with 0.2).
FORCE_SCALE = 20.0
ARM_LINKS = ["right_shoulder_.*", "right_elbow_link", "right_wrist_.*"]
OBJECT_START, GOAL_START = (0.15, -0.2, 0.0006), (0.15, 0.2, 0.02)
RESULTS = []


def report(gate: str, passed: bool, text: str) -> None:
    RESULTS.append((gate, passed))
    print(f"[{gate}] {'PASS' if passed else 'FAIL'}  {text}", flush=True)


def scene(num: int, args, objects: bool = True) -> Bullet4Backend:
    robot = RobotSpec(URDF, BASE_POSITION, init_joints=DEFAULT_JOINTS, max_force=MAX_FORCE * FORCE_SCALE,
                      collision_links="all" if args.collision == "all" else ARM_LINKS)
    specs = []
    if objects:
        specs = [ObjectSpec("apple", "hull", points=hull_points(obj_vertices(os.path.join(OBJECTS, "apple_vhacd.obj"))),
                            mass=10.0, friction=1.0, position=OBJECT_START),
                 ObjectSpec("tuna_can", "hull", points=hull_points(obj_vertices(os.path.join(OBJECTS, "tuna_can_vhacd.obj"))),
                            mass=0.0, friction=1.0, position=GOAL_START)]
    return Bullet4Backend(num, robot, specs, device=args.torch_device, sim_device=args.device, dt=STEP,
                          substeps=args.substeps, servo_kd=args.servo_kd, armature=args.armature)


def limits(sim: Bullet4Backend, velocity, force):
    """
    Speed and force limits (N, joints) of the servo: the given ones for the arm, myGym's fixed ones for
    the gripper. velocity and force are what myGym passes to PyBullet (maxVelocity, force).
    """
    max_velocity = torch.full((sim.num_envs, sim.num_joints), GRIPPER_VELOCITY, device=sim.device)
    max_force = torch.full((sim.num_envs, sim.num_joints), MAX_FORCE, device=sim.device)
    max_velocity[:, :ARM_JOINTS] = torch.as_tensor(velocity, dtype=torch.float32, device=sim.device)
    max_force[:, :ARM_JOINTS] = torch.as_tensor(force, dtype=torch.float32, device=sim.device)
    return max_velocity, max_force * FORCE_SCALE


def pybullet_run(targets, velocities, forces) -> np.ndarray:
    """
    Joint angles (steps, 13) of the robot in PyBullet, set up and commanded as myGym does
    (envs/base_env.py::_set_physics, envs/robot.py::_run_motors and _move_gripper).
    targets (steps, 13); velocities, forces (steps, 10) of the arm joints.
    """
    import pybullet as p
    client = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81)
    p.setPhysicsEngineParameter(solverResidualThreshold=0.001, numSolverIterations=150, numSubSteps=20, useSplitImpulse=1,
                                collisionFilterMode=1, constraintSolverType=p.CONSTRAINT_SOLVER_LCP_DANTZIG,
                                globalCFM=0.000001, contactBreakingThreshold=0.001)
    p.setTimeStep(STEP)
    uid = p.loadURDF(URDF, BASE_POSITION, [0, 0, 0, 1], useFixedBase=True, flags=p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS)
    joints = [i for i in range(p.getNumJoints(uid)) if p.getJointInfo(uid, i)[3] > -1]
    for joint, angle in zip(joints, DEFAULT_JOINTS):
        p.resetJointState(uid, joint, angle)
    trajectory = []
    for target, velocity, force in zip(targets, velocities, forces):
        for index, joint in enumerate(joints):
            arm = index < ARM_JOINTS
            p.setJointMotorControl2(uid, joint, p.POSITION_CONTROL, targetPosition=float(target[index]),
                                    force=float(force[index]) if arm else MAX_FORCE,
                                    maxVelocity=float(velocity[index]) if arm else GRIPPER_VELOCITY,
                                    positionGain=0.7, velocityGain=0.3)
        p.stepSimulation()
        trajectory.append([p.getJointState(uid, joint)[0] for joint in joints])
    p.disconnect(client)
    return np.array(trajectory)


def backend_run(args, targets, velocities, forces) -> np.ndarray:
    sim = scene(1, args, objects=False)
    trajectory = []
    for target, velocity, force in zip(targets, velocities, forces):
        max_velocity, max_force = limits(sim, velocity, force)
        sim.set_servo(torch.as_tensor(target, dtype=torch.float32, device=sim.device).unsqueeze(0), max_velocity, max_force)
        sim.step()
        trajectory.append(sim.q[0].cpu().numpy().copy())
    return np.array(trajectory)


def gate_g2(args) -> None:
    sim = scene(1, args, objects=False)
    ok = sim.num_joints == 13 and "endeffector" in sim.kinematics.link_names and "gripper" in sim.kinematics.link_names
    report("G2", ok, f"g1_mygym.urdf: {sim.num_joints} movable joints, fixed base, links 'endeffector' and 'gripper' found; "
           f"{len(sim.collision_link_names)} links collide ({args.collision})")
    report("G2", bool(torch.allclose(sim.q[0].cpu(), torch.tensor(DEFAULT_JOINTS), atol=1e-5)), "initial joint angles are myGym's default pose")
    end_effector = sim.link_pose("endeffector")[0].cpu().numpy()
    report("G2", bool(np.abs(end_effector[:3] - [0.0007, -0.2725, 0.3962]).max() < 2e-3),
           f"end-effector at the default pose: {np.round(end_effector[:3], 4).tolist()} (PyBullet: [0.0007, -0.2725, 0.3962])")
    del sim
    try:
        import pybullet  # noqa: F401
    except ImportError:
        print("[G2] pybullet is not installed here: the comparison of the joint servo is skipped")
        return
    lower = np.array([-2.618, -0.52, -0.52, -3.0892, -2.2515, -2.618, -1.0472, -1.9722, -1.6144, -1.6144, -1.0472, 0.0, 0.0])
    upper = np.array([2.618, 0.52, 0.52, 2.6704, 1.5882, 2.618, 2.0944, 1.9722, 1.6144, 1.6144, 0.7243, 1.5708, 1.5708])
    rng = np.random.default_rng(0)
    steps = 480
    goal = np.clip(np.array(DEFAULT_JOINTS) + rng.uniform(-0.4, 0.4, 13), lower, upper)
    constant = lambda value: np.full((steps, ARM_JOINTS), float(value))
    cases = [("speed 1.0 rad/s, force 300", np.tile(goal, (steps, 1)), constant(1.0), constant(300.0), 0.03),
             ("speed 0.3 rad/s, force 300", np.tile(goal, (steps, 1)), constant(0.3), constant(300.0), 0.03),
             ("speed 1.0 rad/s, force 0.5", np.tile(goal, (steps, 1)), constant(1.0), constant(0.5), 0.03),
             ("speed 1.0 rad/s, force 0.3 (just enough to carry the arm)", np.tile(goal, (steps, 1)), constant(1.0), constant(0.3), 0.10),
             ("speed 1.0 rad/s, force 0.15 (the arm sags)", np.tile(goal, (steps, 1)), constant(1.0), constant(0.15), 0.30),
             # a falling arm swings freely and the two simulators drift apart: the first quarter second is compared
             ("no force (the arm falls), first 60 steps", np.tile(goal, (60, 1)), constant(1.0)[:60], constant(0.0)[:60], 0.10),
             # what an untrained policy sends: new random targets and limits at every step
             ("random commands every step", np.clip(rng.normal(0, 1, (steps, 13)), lower, upper),
              np.clip(rng.normal(0, 1, (steps, ARM_JOINTS)), 0, 1), np.clip(rng.normal(0, 1, (steps, ARM_JOINTS)), 0, 300), 0.30)]
    for name, targets, velocities, forces, tolerance in cases:
        reference = pybullet_run(targets, velocities, forces)
        own = backend_run(args, targets, velocities, forces)
        if not np.isfinite(own).all():
            report("G2", False, f"servo, {name}: non-finite joint angles")
            continue
        difference = np.abs(own - reference)
        moved = np.abs(reference - np.array(DEFAULT_JOINTS)).max()
        report("G2", float(difference.mean()) < tolerance,
               f"servo against PyBullet, {name}: mean joint difference {difference.mean():.4f} rad, largest {difference.max():.3f} rad "
               f"over {len(targets)} steps (PyBullet's joints move up to {moved:.2f} rad; tolerance on the mean {tolerance})")


def gate_g3_g4_g5(args) -> None:
    num = min(args.num, 64) if args.device == "cpu" else min(args.num, 1024)
    started = time.perf_counter()
    sim = scene(num, args)
    build_time = time.perf_counter() - started
    hold = torch.as_tensor(DEFAULT_JOINTS, device=sim.device).expand(num, 13)
    max_velocity, max_force = limits(sim, MAX_VELOCITY, MAX_FORCE)

    def run(steps, target=hold, held=None):
        for _ in range(steps):
            if held is not None:
                pose = sim.object_pose("apple").clone()
                pose[:, :3] = sim.link_pose("endeffector")[:, :3]
                sim.set_object_poses("apple", pose, held)
            sim.set_servo(target, max_velocity, max_force)
            sim.step()

    run(120)
    apple, can = sim.object_pose("apple").clone(), sim.object_pose("tuna_can").clone()
    drift = (apple[:, :2].cpu() - torch.tensor(OBJECT_START[:2])).abs().max().item()
    report("G3", bool(apple[:, 2].abs().max() < 0.01 and drift < 0.01 and (can[:, :3].cpu() - torch.tensor(GOAL_START)).abs().max() < 1e-4),
           f"{num} worlds built in {build_time:.1f} s ({sim.num_bodies} bodies); after 0.5 s every apple rests on the table "
           f"(height of its origin {apple[:, 2].min().item():.4f} to {apple[:, 2].max().item():.4f} m, PyBullet 0.0006; "
           f"drift {drift:.4f} m) and every goal object stays in place")

    # separation of the worlds: move the apple of world 0 only
    first = torch.zeros(num, dtype=torch.bool, device=sim.device)
    first[0] = True
    pushed = apple.clone()
    pushed[:, 0] += 0.05
    sim.set_object_poses("apple", pushed, first)
    run(30)
    moved = (sim.object_pose("apple")[:, 0] - apple[:, 0]).abs()
    others = moved[1:].max().item() if num > 1 else 0.0
    report("G3", bool(moved[0] > 0.04 and others < 1e-3),
           f"moving the apple of world 0 by 0.05 m leaves it there ({moved[0].item():.3f} m) and moves no other apple (largest {others:.6f} m)")

    # a static object can be moved by a pose write (the goal object of a reset world)
    moved_can = can.clone()
    moved_can[:, 1] += 0.05
    sim.set_object_poses("tuna_can", moved_can, first)
    run(10)
    can_now = sim.object_pose("tuna_can")
    report("G3", bool((can_now[0, 1] - can[0, 1]).abs() > 0.049 and (num == 1 or (can_now[1:, :3] - can[1:, :3]).abs().max() < 1e-5)),
           "a pose write moves the static goal object of one world; it stays there and the others stay where they were")

    # G4 magnet: hold the apple at the end-effector while the arm moves, then release
    held = torch.zeros(num, dtype=torch.bool, device=sim.device)
    held[::2] = True
    generator = torch.Generator().manual_seed(1)
    target = (hold.cpu() + (torch.rand(num, 13, generator=generator) - 0.5) * 0.6).to(sim.device)
    run(240, target, held)
    effector, apple_now = sim.link_pose("endeffector"), sim.object_pose("apple")
    # the pose is written before the step, so the apple is where the end-effector was one step ago
    offset = (apple_now[held, :3] - effector[held, :3]).norm(dim=1).max().item()
    free = apple_now[~held, 2].abs().max().item() if (~held).any() else 0.0
    finite = bool(torch.isfinite(sim.q).all())
    report("G4", bool(finite and offset < 0.01 and free < 0.01),
           f"held apples follow the end-effector (largest distance {offset:.4f} m while the arm moves, end-effector height "
           f"{effector[held, 2].mean().item():.3f} m); apples that are not held stay on the table; joint angles finite: {finite}")
    run(240, target)
    dropped = sim.object_pose("apple")
    report("G4", bool(dropped[held, 2].abs().max() < 0.02),
           f"released apples fall back to the table (height of their origin at most {dropped[held, 2].abs().max().item():.4f} m after 1 s)")

    # G4 reset of selected worlds
    reset = torch.zeros(num, dtype=torch.bool, device=sim.device)
    reset[: max(1, num // 4)] = True
    before = sim.q.clone()
    start = torch.tensor([*OBJECT_START, 0.0, 0.0, 0.0, 1.0], device=sim.device).expand(num, 7)
    sim.set_joint_state(hold, reset)
    sim.set_object_poses("apple", start, reset)
    target = torch.where(reset.unsqueeze(-1), hold, target)
    run(1, target)
    kept = (sim.q[~reset] - before[~reset]).abs().max().item() if (~reset).any() else 0.0
    run(60, target)
    report("G4", bool((sim.q[reset] - hold[reset]).abs().max() < 0.02 and kept < 0.02
                      and (sim.object_pose("apple")[reset, :3] - start[reset, :3]).abs().max() < 0.01),
           f"{int(reset.sum())} of {num} worlds reset to the initial joint angles and object pose and stay there "
           f"(largest joint error {(sim.q[reset] - hold[reset]).abs().max().item():.4f} rad); the other worlds go on "
           f"(their joints changed by at most {kept:.4f} rad in that step)")

    # G5 cost of the state access
    def clock(call, repeats=30):
        if sim.sim_device != "cpu":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            call()
        if sim.sim_device != "cpu":
            torch.cuda.synchronize()
        return (time.perf_counter() - started) / repeats * 1e3

    def write_objects():
        sim.set_object_poses("apple", sim.object_pose("apple").clone(), held)
        sim._write()

    def write_joints():
        sim.set_joint_state(sim.q.clone(), reset)
        sim._write()

    timings = {"read state": clock(sim._read), "servo commands": clock(lambda: sim.set_servo(target, max_velocity, max_force)),
               "end-effector poses": clock(lambda: sim.kinematics.link_poses(sim.q, ["endeffector"])),
               "write object poses": clock(write_objects), "write joint states (reset)": clock(write_joints),
               "simulation step": clock(lambda: sim.sim.step(1))}
    report("G5", True, f"{num} worlds on {sim.sim_device}, ms per call: " + ", ".join(f"{name} {value:.2f}" for name, value in timings.items()))


def gate_g6(args) -> None:
    counts = [n for n in (16, 64, 256, 1024, 4096, 8192) if n <= args.num]
    best = 0.0
    for num in counts:
        try:
            sim = scene(num, args)
            generator = torch.Generator().manual_seed(0)
            sample = lambda: (sim.joint_lower + torch.rand(num, 13, generator=generator).to(sim.device) * (sim.joint_upper - sim.joint_lower))
            max_velocity, max_force = limits(sim, MAX_VELOCITY, MAX_FORCE)
            target = sample()
            for _ in range(20):
                sim.set_servo(target, max_velocity, max_force)
                sim.step()
            steps = 100 if num <= 1024 else 50
            if sim.sim_device != "cpu":
                torch.cuda.synchronize()
            started = time.perf_counter()
            for i in range(steps):
                if i % 25 == 0:
                    target = sample()
                sim.set_servo(target, max_velocity, max_force)
                sim.step()
            if sim.sim_device != "cpu":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            rate = num * steps / elapsed
            best = max(best, rate)
            memory = sim.memory()
            used = f", GPU memory in use {memory['gpu_used_mb']:,.0f} of {memory['gpu_total_mb']:,.0f} MB" if memory else ""
            print(f"[G6] {num:5d} worlds: {elapsed / steps * 1e3:8.2f} ms per step, {rate:10,.0f} world steps/s{used}", flush=True)
            del sim
        except Exception as error:
            print(f"[G6] {num:5d} worlds: failed with {type(error).__name__}: {str(error)[:300]}", flush=True)
            break
    report("G6", best >= 25_000, f"best rate {best:,.0f} world steps/s on {args.device} with {args.collision} collision links "
           "(gate: 25,000, ten times PyBullet's 12 processes)")


def gate_g7(args) -> None:
    num = min(args.num, 64) if args.device == "cpu" else min(args.num, 1024)
    sim = scene(num, args)
    generator = torch.Generator().manual_seed(0)
    steps = max(1, args.stability_steps // num)
    lower, upper = sim.joint_lower, sim.joint_upper
    worst_joint = worst_object = 0.0
    finite = True
    for i in range(steps):
        # the commands of an untrained policy: clipped standard normal numbers, new at every step
        noise = torch.randn(num, 33, generator=generator).to(sim.device)
        target = torch.minimum(torch.maximum(torch.cat((noise[:, :10], noise[:, 30:]), dim=1), lower), upper)
        max_velocity, max_force = limits(sim, noise[:, 10:20].clamp(0, MAX_VELOCITY), noise[:, 20:30].clamp(0, MAX_FORCE))
        sim.set_servo(target, max_velocity, max_force)
        sim.step()
        if i % 50 == 0 or i == steps - 1:
            finite = finite and bool(torch.isfinite(sim.q).all() and torch.isfinite(sim.object_pose("apple")).all())
            worst_joint = max(worst_joint, torch.maximum(lower - sim.q, sim.q - upper).max().item())
            worst_object = max(worst_object, sim.object_pose("apple")[:, :3].abs().max().item())
    report("G7", finite and worst_joint < 0.1 and worst_object < 5.0,
           f"{steps * num:,d} world steps with random commands: all numbers finite {finite}, joints at most "
           f"{max(worst_joint, 0):.3f} rad past their limits, apples at most {worst_object:.2f} m from their world's origin")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="where Bullet 4 simulates")
    parser.add_argument("--torch_device", default=None, help="device of the tensors (default: as --device)")
    parser.add_argument("-n", "--num", type=int, default=4096, help="largest number of worlds")
    parser.add_argument("--gates", nargs="*", default=["G2", "G3", "G6", "G7"], help="G2, G3 (with G4 and G5), G6, G7")
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--servo_kd", type=float, default=1000.0)
    parser.add_argument("--armature", type=float, default=0.0)
    parser.add_argument("--collision", default="arm", choices=["arm", "all"], help="links of the robot that collide")
    parser.add_argument("--stability_steps", type=int, default=1_000_000, help="world steps of G7")
    args = parser.parse_args()
    args.torch_device = args.torch_device or args.device
    import metamorphysics as mmp
    print(f"metamorphysics from {mmp.__file__}, simulation on {args.device}, tensors on {args.torch_device}, "
          f"step {STEP:.5f} s, {args.substeps} sub-step(s)")
    gates = {"G2": gate_g2, "G3": gate_g3_g4_g5, "G6": gate_g6, "G7": gate_g7}
    for name in args.gates:
        gates[name](args)
    failed = [gate for gate, passed in RESULTS if not passed]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed" + (f"; failed: {sorted(set(failed))}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
