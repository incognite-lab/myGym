#!/usr/bin/env python3
"""
Tests of what myGym 5.0 promises in its README, from the command line as a user would run it:

- the commands, config files and pictures that the README names exist,
- train_gpu.py trains each of the four algorithms (ppo, acktr, multippo, multiacktr) and writes a run folder,
  test_gpu.py evaluates it,
- the quickstart on the GPU simulator: a short training on Bullet 4, its evaluation and the export of the
  networks for test.py (skipped with a note when Bullet 4's Python module is not installed),
- the eight ProtoActions are known to the reward, to the task of the GPU experiments and to the PRAG trainer.

The trainings are a few updates long: the test checks that the path works, not that it learns (learning is
tested in test_gpu_algos.py, the tasks in test_gpu_task.py, test_gpu_protoaction.py and test_gpu_composition.py).

Usage (from myGym/myGym, about a minute):
    python unittest/test_v5_release.py
    python unittest/test_v5_release.py --only readme
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)                 # myGym/myGym
ROOT = os.path.dirname(PACKAGE)                 # the repository
sys.path.insert(0, PACKAGE)
sys.path.insert(0, ROOT)

README = os.path.join(ROOT, "README.md")
ALGORITHMS = ["ppo", "acktr", "multippo", "multiacktr"]
PROTOACTIONS = ["approach", "withdraw", "grasp", "drop", "move", "rotate", "transform", "follow"]
SKIPPED = []


def run(*arguments, timeout=600):
    """Run a script of myGym/myGym with this interpreter; returns its output, fails with it when the script fails."""
    environment = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join([ROOT, PACKAGE, os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, *arguments], cwd=PACKAGE, env=environment, capture_output=True, text=True, timeout=timeout)
    assert done.returncode == 0, f"{' '.join(arguments)} ended with code {done.returncode}:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    return done.stdout + done.stderr


def readme_commands():
    """The command lines in the bash blocks of the README, comments and prompts removed."""
    text = open(README, encoding="utf-8").read()
    lines = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.S):
        for line in block.splitlines():
            line = line.split("#")[0].strip()
            if line:
                lines.append(line)
    return lines


def has_bullet4():
    return importlib.util.find_spec("metamorphysics") is not None


# ---------------------------------------------------------------------------------------------------------
# The README
# ---------------------------------------------------------------------------------------------------------

def test_readme_is_the_one_of_version_5():
    text = open(README, encoding="utf-8").read()
    assert "myGym 5.0" in text and "mygym50.png" in text
    for topic in ("train_gpu.py", "Bullet 4", "MultiPPO", "MultiACKTR", "PRAG", "ProtoAction", "Changelog", "RTX 5060 Ti"):
        assert topic in text, f"the README does not mention {topic}"
    others = [name for name in os.listdir(ROOT) if name.lower().startswith("readme") and name != "README.md"]
    assert not [name for name in others if name.lower() == "readme.md"], f"a second README hides README.md on GitHub: {others}"


def test_readme_pictures_exist():
    text = open(README, encoding="utf-8").read()
    pictures = re.findall(r"!\[[^\]]*\]\(([^)\s]+)", text) + re.findall(r'<img[^>]+src="([^"]+)"', text)
    local = [path for path in pictures if not path.startswith("http")]
    assert len(local) >= 5, f"expected the logo, the videos and the result figure, found {local}"
    missing = [path for path in local if not os.path.isfile(os.path.join(ROOT, path))]
    assert not missing, f"pictures named in the README that do not exist: {missing}"
    too_big = [path for path in local if os.path.getsize(os.path.join(ROOT, path)) > 5 * 1024 * 1024]
    assert not too_big, f"pictures over 5 MB slow the page down: {too_big}"


def test_readme_commands_name_files_that_exist():
    """Every script, module and config file in a README command is in the repository."""
    commands = readme_commands()
    assert len(commands) >= 15, "the README lost its commands"
    where = PACKAGE                                   # the README says "cd myGym" before the commands that need it
    checked = 0
    for command in commands:
        words = command.split()
        if words[0] in ("python", "python3"):
            if words[1] == "-m":
                module = words[2]
                path = os.path.join(ROOT, *module.split(".")) + ".py"
                assert os.path.isfile(path) or os.path.isdir(path[:-3]), f"{command}: no module {module}"
            else:
                script = words[1]
                if script.startswith("tests/"):
                    continue                              # the self-test of Bullet 4, run in its own folder during the install
                found = [base for base in (ROOT, PACKAGE) if os.path.isfile(os.path.join(base, script))]
                assert found, f"{command}: no script {script}"
            checked += 1
        for flag in ("-cfg", "--config"):
            if flag in words:
                config = words[words.index(flag) + 1]
                if "<" in config or config.startswith("trained_models") or config.startswith("my_"):
                    continue                              # a placeholder, or a file that a command before it writes
                assert os.path.isfile(os.path.join(where, config)) or os.path.isfile(os.path.join(ROOT, config)), f"{command}: no config {config}"
                checked += 1
    assert checked >= 15


def test_readme_options_exist_in_the_scripts():
    """The options that the README gives to train_gpu.py and test_gpu.py are options of these scripts."""
    for script in ("train_gpu.py", "test_gpu.py"):
        known = set(re.findall(r"(?<![\w-])(--?[a-zA-Z_][\w-]*)", run(script, "--help")))
        for command in readme_commands():
            words = command.split()
            if len(words) > 1 and words[1] == script:
                used = [word for word in words[2:] if re.fullmatch(r"--?[a-zA-Z_][\w-]*", word)]
                unknown = [flag for flag in used if flag not in known]
                assert not unknown, f"{command}: {script} has no option {unknown}"


# ---------------------------------------------------------------------------------------------------------
# Training from the command line
# ---------------------------------------------------------------------------------------------------------

def test_train_gpu_trains_all_four_algorithms_from_the_command_line():
    """A few updates on the pure-torch task: one network for ppo and acktr, one per stage for the multi algorithms."""
    with tempfile.TemporaryDirectory() as folder:
        for algo in ALGORITHMS:
            multi = algo.startswith("multi")
            logdir = os.path.join(folder, algo)
            output = run("train_gpu.py", "--env", "toy", "-a", algo, "--toy_stages", "2" if multi else "1", "-n", "128", "-s", "12288",
                         "--device", "cpu", "-e", "128", "-l", logdir)
            assert "steps per second" in output, output[-500:]
            results = json.load(open(os.path.join(logdir, "evaluation_results.json")))
            last = results[-1] if isinstance(results, list) else results
            text = json.dumps(last)
            assert "success_rate" in text, f"{algo}: no success rate in evaluation_results.json"
            networks = sorted(name for name in os.listdir(logdir) if os.path.isfile(os.path.join(logdir, name, "model.pt")))
            if multi:
                assert networks == ["stage0", "stage1"], f"{algo}: expected one network per stage, got {networks}"
            else:
                assert len(networks) == 1 or os.path.isfile(os.path.join(logdir, "model.pt")), f"{algo}: no network stored ({os.listdir(logdir)})"
            progress = [json.loads(line) for line in open(os.path.join(logdir, "progress.jsonl")) if line.strip()]
            assert len(progress) >= 2, f"{algo}: progress.jsonl has {len(progress)} lines"
            evaluated = run("test_gpu.py", "-l", logdir, "-e", "128", "--device", "cpu")
            assert "success_rate" in evaluated, evaluated[-500:]
            assert os.path.isfile(os.path.join(logdir, "test_toy.json"))


def test_quickstart_on_the_gpu_simulator():
    """The README's quickstart with a handful of worlds: train on Bullet 4, evaluate, export for test.py."""
    if not has_bullet4():
        SKIPPED.append("test_quickstart_on_the_gpu_simulator: Bullet 4's Python module (metamorphysics) is not installed")
        return
    with tempfile.TemporaryDirectory() as folder:
        logdir = os.path.join(folder, "agm")
        output = run("train_gpu.py", "--env", "bullet4", "-cfg", "configs/AGM.json", "-a", "multippo", "-n", "64", "-s", "6144",
                     "-e", "64", "-l", logdir)
        assert "steps per second" in output, output[-500:]
        for network in ("approach", "grasp", "move"):
            assert os.path.isfile(os.path.join(logdir, network, "model.pt")), f"no network for {network}"
        task = json.load(open(os.path.join(logdir, "task.json")))
        assert task, "task.json is empty"
        evaluated = run("test_gpu.py", "-l", logdir, "-e", "64")
        assert "in bullet4" in evaluated and "success_rate" in evaluated, evaluated[-500:]
        exported = run("-m", "myGym.gpu.export", "-l", logdir)
        assert "exported to" in exported, exported[-500:]
        config = json.load(open(os.path.join(logdir, "pybullet", "train.json")))
        assert config["robot"] == "g1" and config["task_type"] == "AGM", (config.get("robot"), config.get("task_type"))
        for network in ("approach", "grasp", "move"):
            assert os.path.isdir(os.path.join(logdir, "pybullet", network)), f"the export has no folder for {network}"


def test_reach_with_one_network_on_the_gpu_simulator():
    """The README's first command: the chain cut to Approach with --override, trained with PPO."""
    if not has_bullet4():
        SKIPPED.append("test_reach_with_one_network_on_the_gpu_simulator: Bullet 4's Python module (metamorphysics) is not installed")
        return
    with tempfile.TemporaryDirectory() as folder:
        for algo in ("ppo", "acktr"):
            logdir = os.path.join(folder, algo)
            run("train_gpu.py", "--env", "bullet4", "-cfg", "configs/AGM.json", "--override", "task_type=A", "-a", algo, "-n", "64",
                "-s", "4608", "-e", "64", "-l", logdir)
            assert os.path.isfile(os.path.join(logdir, "evaluation_results.json")), algo


# ---------------------------------------------------------------------------------------------------------
# ProtoActions
# ---------------------------------------------------------------------------------------------------------

def test_the_eight_protoactions_are_known_everywhere():
    """The reward file, the chain letters and the PRAG trainer name the same ProtoActions."""
    rewards = json.load(open(os.path.join(PACKAGE, "envs", "protorewards.json")))
    assert sorted(rewards) == sorted(PROTOACTIONS), sorted(rewards)
    simple = json.load(open(os.path.join(PACKAGE, "rddl", "prag_simple.json")))
    assert set(simple["protoactions"]) <= set(PROTOACTIONS), simple["protoactions"]
    assert simple["robot"] == "g1"
    chain_rewards = json.load(open(os.path.join(PACKAGE, "envs", "compositionality.json")))
    for name in ("approach", "grasp", "move", "drop", "withdraw", "rotate"):
        assert name in chain_rewards, f"the protorewards of the growing chain have no {name}"
    driver = open(os.path.join(PACKAGE, "gpu", "compositionality.py"), encoding="utf-8").read()
    for chain in ("AGMDWAGR", "AGRDW"):
        assert f'"{chain}"' in driver, f"the compositionality experiment has no chain {chain}"
    for config in ("AGM.json", "AGMD.json", "AGMDW.json"):
        found = re.search(r'"task_type"\s*:\s*"(\w+)"', open(os.path.join(PACKAGE, "configs", config)).read())   # the configs have comments
        assert found, f"{config}: no task_type"
        letters = found.group(1)
        assert set(letters) <= {name[0].upper() for name in PROTOACTIONS}, f"{config}: unknown ProtoAction in {letters}"


def test_experiment_drivers_explain_themselves():
    """The two GPU experiments and the PRAG trainer start and print their help."""
    for arguments, words in ((("-m", "myGym.gpu.experiment", "--help"), ("prepare", "launch", "exchange", "protoaction_multiacktr")),
                             (("-m", "myGym.gpu.compositionality", "--help"), ("prepare", "launch", "protoaction_multippo", "AGMDWAGR")),
                             (("prag_train.py", "--help"), ("--check-only", "--jobs"))):
        output = run(*arguments)
        for word in words:
            assert word in output, f"{' '.join(arguments)}: no '{word}' in the help"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="run only the tests whose name contains this text")
    args = parser.parse_args()
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)
             and (args.only is None or args.only in name)]
    failed = 0
    for name, fn in tests:
        before = len(SKIPPED)
        try:
            fn()
            print(f"{'SKIP' if len(SKIPPED) > before else 'PASS'}  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    for note in SKIPPED:
        print(f"skipped: {note}")
    if failed:
        print(f"\n{failed} of {len(tests)} tests failed.")
        sys.exit(1)
    print(f"\nAll tests passed! ({len(tests) - len(SKIPPED)} run, {len(SKIPPED)} skipped)")


if __name__ == "__main__":
    main()
