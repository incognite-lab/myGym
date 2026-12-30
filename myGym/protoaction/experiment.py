"""
The ProtoAction experiment: classical PPO against MultiPPO with ProtoActions.

    python -m myGym.protoaction.experiment prepare --out <folder>    # freeze the setup, build curriculum and scenes
    python -m myGym.protoaction.experiment launch  --out <folder>    # run all trainings, several at a time
    python -m myGym.protoaction.experiment status  --out <folder>    # progress table with the evaluations so far
    python -m myGym.protoaction.experiment final   --out <folder>    # final evaluation and exchange test
    python -m myGym.protoaction.experiment report  --out <folder>    # figure, tables, statistics

Run it from the myGym/myGym folder with the mygym conda environment. See README.md in this folder.
"""
import argparse
import json
import os
import subprocess
import sys
import time


from myGym.protoaction.common import DEFAULT_SETUP, PROJECT_ROOT, TASKS, SetupError, load_setup
from myGym.protoaction.report import ONE_THREAD, all_jobs, final, job_name, job_state, report, status
from myGym.protoaction.run import EXIT_LOCKED, EXIT_RESTART, is_locked, plan, run_folder


def set_value(setup, assignment):
    """Apply one --set key.subkey=value to the setup (value is JSON)."""
    key, _, value = assignment.partition("=")
    target = setup
    parts = key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    try:
        target[parts[-1]] = json.loads(value)
    except json.JSONDecodeError as error:
        raise SetupError(f"--set {assignment}: the value is not valid JSON ({error})") from error


# ----------------------------------------------------------------------------- prepare

def code_version(out):
    """The commit the code is at; changes that are not committed are stored next to the setup as code.diff."""
    def git(*arguments):
        done = subprocess.run(["git", "-C", PROJECT_ROOT] + list(arguments), capture_output=True, text=True)
        return done.stdout if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None}
    changes = (git("diff", "HEAD") or "") + "".join(
        f"\n--- new file {name}\n" + open(os.path.join(os.path.dirname(PROJECT_ROOT), name), errors="replace").read()
        for name in (git("ls-files", "--others", "--exclude-standard", "--full-name", PROJECT_ROOT) or "").split() if name.endswith((".py", ".json")))
    if changes.strip():
        with open(os.path.join(out, "code.diff"), "w") as f:
            f.write(changes)
    return {"commit": commit.strip(), "uncommitted_changes": "code.diff" if changes.strip() else None}


def prepare(args):
    from myGym.protoaction.curriculum import build_curriculum
    from myGym.protoaction.scenes import build_scene_list
    from myGym.protoaction.common import chain_arguments, make_env, quiet, set_chain

    out = os.path.abspath(args.out)
    if os.path.exists(os.path.join(out, "setup.json")):
        print(f"{out} is already prepared (it holds setup.json). Use a new folder; a prepared setup is not changed.")
        return 1
    setup = load_setup(args.setup)
    for assignment in args.set or []:
        set_value(setup, assignment)
    steps = plan(setup)
    os.makedirs(out, exist_ok=True)

    curriculum = build_curriculum(setup)
    if setup["curriculum"].get("stages") and setup["curriculum"]["stages"] != curriculum["stages"]:
        raise SetupError(f"The setup names the stages {setup['curriculum']['stages']}, the builder found {curriculum['stages']}.")
    missing = [chain for chain in curriculum["stages"] if chain not in steps["shares"]]
    if missing or sum(steps["shares"][chain] for chain in curriculum["stages"]) != steps["total"]:
        raise SetupError(f"The budget shares of the setup must cover the stages {curriculum['stages']} and add up to "
                         f"{steps['total']:,d} steps (3 tasks x {steps['budget']:,d}); they are {steps['shares']}.")

    chains = list(dict.fromkeys(curriculum["stages"] + list(TASKS)))
    count = max(setup["evaluation"]["episodes"], setup["evaluation"]["final_episodes"])
    env = make_env(chain_arguments(setup, chains[0], algo="multippo"))
    try:
        for index, chain in enumerate(chains):
            set_chain(env, setup, chain)
            record = build_scene_list(setup, chain, count, setup["evaluation"]["first_scene_seed"] + 1000 * index,
                                      os.path.join(out, "scenes"), env=env)
            objects = [scene["object"] for scene in record["scenes"]]
            print(f"Scenes: {chain:5s} {count} stored; objects: "
                  + ", ".join(f"{name} {objects.count(name)}" for name in sorted(set(objects))))
    finally:
        with quiet():
            env.close()

    setup["prepared"] = time.strftime("%Y-%m-%d %H:%M:%S")
    setup["steps"] = steps
    setup["code"] = code_version(out)
    setup.pop("path", None)
    with open(os.path.join(out, "curriculum.json"), "w") as f:
        json.dump(curriculum, f, indent=1)
    with open(os.path.join(out, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)
    print(f"Budget: {steps['budget']:,d} steps per task, {steps['total']:,d} per seed; evaluation every {steps['every']:,d} steps "
          f"on {setup['evaluation']['episodes']} stored scenes; seeds {setup['seeds']}")
    print(f"Prepared: {out}")
    return 0


# ----------------------------------------------------------------------------- launch

def launch(args):
    out = os.path.abspath(args.out)
    setup = load_setup(os.path.join(out, "setup.json"))
    seeds = [int(seed) for seed in args.seeds.split(",")] if args.seeds else None
    jobs = all_jobs(setup, seeds, args.only)
    log_path = os.path.join(out, "launcher.log")

    def log(message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def done(job):
        return (job_state(out, job) or {}).get("status") == "done"

    waiting = [job for job in jobs if not done(job)]
    log(f"Launcher (pid {os.getpid()}): {len(jobs)} runs, {len(jobs) - len(waiting)} already done, up to {args.jobs} at a time"
        + (f", a run is started again when it holds more than {args.restart_above_mb:.0f} MB" if args.restart_above_mb else ""))
    running, elsewhere, attempts, failed = {}, [], {}, []
    environment = dict(os.environ, **ONE_THREAD)   # one math thread per training: the fastest on a shared CPU
    while waiting or running or elsewhere:
        while waiting and len(running) + len(elsewhere) < args.jobs:
            job = waiting.pop(0)
            method, task, seed = job
            folder = run_folder(out, *job)
            if is_locked(folder):
                # started by an earlier launcher and still training: wait for it instead of starting it twice
                elsewhere.append(job)
                log(f"{job_name(job)} is already being trained by another process; waiting for it")
                continue
            os.makedirs(folder, exist_ok=True)
            command = [sys.executable, "-m", "myGym.protoaction.run", "--out", out, "--method", method, "--seed", str(seed)]
            if task:
                command += ["--task", task]
            if args.restart_above_mb:
                command += ["--restart-above-mb", str(args.restart_above_mb)]
            with open(os.path.join(folder, "process.log"), "a") as process_log:
                process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment,
                                           stdout=process_log, stderr=subprocess.STDOUT, start_new_session=True)
            running[job] = process
            attempts[job] = attempts.get(job, 0) + 1
            log(f"started {job_name(job)} (pid {process.pid}{', attempt ' + str(attempts[job]) if attempts[job] > 1 else ''})")
        time.sleep(args.poll)
        for job in list(elsewhere):
            if not is_locked(run_folder(out, *job)):
                elsewhere.remove(job)
                if done(job):
                    log(f"finished {job_name(job)} (trained by another process)")
                else:
                    waiting.insert(0, job)
        for job, process in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[job]
            if code == 0 and done(job):
                log(f"finished {job_name(job)}; {len(waiting)} waiting, {len(running)} running")
            elif code == EXIT_RESTART:
                attempts[job] -= 1          # a planned stop, not a failure
                log(f"{job_name(job)} stopped to free memory; starting it again from its stored step")
                waiting.insert(0, job)
            elif code == EXIT_LOCKED:
                attempts[job] -= 1
                elsewhere.append(job)
            elif attempts[job] <= args.retries:
                log(f"{job_name(job)} stopped with exit code {code}; it will go on from its last stored step")
                waiting.insert(0, job)
            else:
                log(f"{job_name(job)} FAILED {attempts[job]} times (exit code {code}); see {run_folder(out, *job)}/progress.log")
                failed.append(job)
    log(f"Launcher done: {len(jobs) - len(failed)} of {len(jobs)} runs finished" + (f", FAILED: {', '.join(map(job_name, failed))}" if failed else ""))
    return 1 if failed else 0


# ----------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, function, help_text):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--out", required=True, help="experiment folder")
        command.set_defaults(function=function)
        return command

    command = add("prepare", prepare, "freeze the setup, build the curriculum and the stored scenes")
    command.add_argument("--setup", default=DEFAULT_SETUP, help="setup file (default: configs/protoaction_experiment.json)")
    command.add_argument("--set", action="append", metavar="KEY=VALUE", help="change one value of the setup, e.g. --set budget_per_task=1000000")
    for name, function, help_text in (("launch", launch, "run the trainings, several at a time"),
                                      ("status", status, "progress table with the evaluations so far")):
        command = add(name, function, help_text)
        command.add_argument("--only", action="append", metavar="METHOD[:TASK]", help="only these runs, e.g. --only ppo:AGR (can be repeated)")
        command.add_argument("--seeds", help="seeds to use instead of those of the setup, e.g. 101,102")
        if name == "launch":
            command.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="trainings at a time (default: all logical CPUs)")
            command.add_argument("--retries", type=int, default=2, help="how often a stopped run is started again")
            command.add_argument("--poll", type=float, default=20.0, help="seconds between looks at the running trainings")
            command.add_argument("--restart-above-mb", type=float, default=None,
                                 help="start a run again from its stored step when its process holds more memory than this")
    command = add("final", final, "evaluate the final networks on the stored scenes, with the exchange test")
    command.add_argument("--seeds", help="seeds to use instead of those of the setup")
    command.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="seeds evaluated at a time")
    command.add_argument("--redo", action="store_true", help="evaluate again what is already evaluated")
    command = add("report", report, "tables, statistics and figures from what is recorded so far")
    command.add_argument("--seeds", help="seeds to use instead of those of the setup")
    command.add_argument("--no-mygym-plots", action="store_true", help="do not run visualize_results.py on the results")
    args = parser.parse_args(argv)
    try:
        return args.function(args)
    except SetupError as error:
        print(f"Setup error: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
