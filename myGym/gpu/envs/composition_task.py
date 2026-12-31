"""
Chains of any length, with Drop, Withdraw and repeated ProtoActions, for N worlds at once: the task of
the compositionality experiment (myGym/gpu/compositionality.py, ~/code/train_compositionality.md).
It is the scene of envs/protoaction_task.py with these differences:

    milestones  every ProtoAction of the chain ends at a milestone, a test on the state of the scene
                (MILESTONES below). Milestones are passed in order and are never taken back. They are
                apart from any reward and the same for every method: they choose the network that acts,
                they are the code a single network can read, and the last one is the success of the
                episode. (protoaction_task.py: a network hands over when its protoreward is at 85 % of
                the way and its predicates hold, and success is the goal test alone.)
    repeats     a ProtoAction that occurs twice in a chain (AGMDWA: approach) has one network, used at
                both places: `network_names` lists every ProtoAction once, obs["owner"] is the index of
                the network that acts and obs["stage"] the place in the chain
    targets     two per episode. The place target (move, drop, follow) lies on the table, "place_lift"
                above the height the object rests at, at least "place_min_distance" from where the object
                starts, turned about the vertical axis only. The final target floats as in
                protoaction_task.py; it is the target of a rotate or transform that ends the chain
                (AGMDWAGR) or that is followed by a move or follow, which then carries the object on to
                the place target (AGRMD). A rotate or transform that is followed by a drop (AGRDW) goes
                for the place target, in position and orientation, so that the object can be put down
                there. A drop or withdraw in a chain that has not carried the object anywhere (AGD, AW)
                has the place the object started at as its target: the object is put down where it was
                picked up, or left where it lies. The observation shows the target of the part of the
                chain that is active (target_kinds() gives the rule).
    drop        the gripper opens and lets the object go (the magnet of the parent class); the milestone
                asks for the object at rest at the place target. For an object on the table the distance
                to the place target is measured along the table: Move brings the held object within the
                tolerance of the target, which lies "place_lift" above the table, and an object that is
                let go there comes to rest within the same tolerance
    withdraw    the gripper goes back to where it started, open, and the object stays where it was put
    code        with `phase_input` = P the observation holds a one-hot code of the active part of the
                chain (P numbers) after the 42 numbers of the scene: what a single network needs to tell
                e.g. the second approach of AGMDWA from the first. With `phase_code` = "letter" the code
                names the ProtoAction of the active part instead of its place in the chain (the order of
                ORDER), so that it means the same in every chain: for one network that is trained on
                several chains one after another
    episodes    at most "steps_per_protoaction" steps for every ProtoAction of the chain
    rewards     protorewards (chain_reward.py; the reward of a step is that of the part it was made in),
                or the staged hand-written reward of a single network (handcrafted.StagedHandcrafted)
"""
import math
from typing import Dict, Optional, Union

import torch

from myGym.gpu.envs.chain_reward import LETTERS, ChainReward
from myGym.gpu.envs.handcrafted import StagedHandcrafted
from myGym.gpu.envs.protoaction_task import POSE_LETTERS, SHIFT, TURN, WAY_NUMBERS, ProtoActionEnv
from myGym.gpu.sim.kinematics import euler_to_quat, quat_conjugate, quat_mul, quat_to_rotvec

#: settings of setup["composition"] and their defaults
DEFAULTS = {
    "steps_per_protoaction": 256,
    "place_lift": 0.02,             # the place target above the height the object rests at (m)
    "place_min_distance": 0.10,     # least horizontal distance between the object's start and the place target (m)
    "place_area": None,             # [x from, x to, y from, y to]; default: the target area of the scene
    "withdraw_distance": 0.05,      # the gripper is "back" within this distance of its start position (m)
    "rest_speed": 0.05,             # a released object is at rest below this speed (m/s) ...
    "rest_steps": 12,               # ... for this many steps in a row
}
PLACE_TRIES = 6                     # place targets drawn per scene; the first that is far enough from the object is taken
ORDER = "AGMDWRTF"                  # the letters in the order of the rows of CompositionEnv._milestone
FINAL_LETTERS = "RT"                # ProtoActions that go for the final target when they end the chain or a move follows
CARRY_LETTERS = "MF"                # ProtoActions that carry the object to the place target
PLACE, FINAL, START = 0, 1, 2       # the target of a part of the chain (target_kinds)
MILESTONES = {
    "A": "gripper within the grasp distance of the object, gripper open",
    "G": "object held, gripper closed",
    "M": "held object within the position tolerance of the place target",
    "D": "object released and at rest on the table within the position tolerance of the place target (measured along the table), gripper open",
    "W": "gripper back at its start position and open, object on the table within the position tolerance of the place target",
    "R": "object within the position and orientation tolerances of its target: the final target when it ends the chain, else the place target",
    "T": "object within the position and orientation tolerances of its target: the final target when it ends the chain, else the place target",
    "F": "held object within the position tolerance of the place target",
}


def target_kinds(chain: str) -> list:
    """
    The target of every part of a chain: PLACE, FINAL or START.

        rotate, transform   FINAL when it ends the chain or a move or follow comes next, else PLACE
        move, follow        PLACE
        drop, withdraw      PLACE when the object was carried before (by any of the four above), else START
        approach, grasp     PLACE (no target of their own; the observation shows where the object will go)
    """
    kinds, carried = [], False
    for k, letter in enumerate(chain):
        if letter in FINAL_LETTERS:
            ends = k == len(chain) - 1 or chain[k + 1] in CARRY_LETTERS
            kinds.append(FINAL if ends else PLACE)
            carried = True
        elif letter in CARRY_LETTERS:
            kinds.append(PLACE)
            carried = True
        elif letter in "DW":
            kinds.append(PLACE if carried else START)
        else:
            kinds.append(PLACE)
    return kinds


class CompositionEnv(ProtoActionEnv):
    """
    :param setup: the setup of the experiment; its part "composition" may change DEFAULTS
    :param chain: the chain to start with, e.g. "AGMDW"
    :param phase_input: P > 0 puts a one-hot code of the active part of the chain into the observation
        (P numbers, chains of at most P ProtoActions); 0: no code
    :param phase_code: "index": the code is the place of the active part in the chain; "letter": the
        ProtoAction of the active part (needs P >= the number of ProtoActions, 8)
    Other parameters as ProtoActionEnv.
    """

    def __init__(self, setup: dict, chain: str = "A", num_envs: int = 4096, device="cuda", seed: int = 0,
                 reward_mode: str = "protorewards", interface: Union[None, str, dict] = None, phase_input: int = 0,
                 damping: float = 0.02, backend_options: Optional[dict] = None, phase_code: str = "index"):
        self.phase_input = int(phase_input)
        if phase_code not in ("index", "letter"):
            raise ValueError(f"phase_code must be 'index' or 'letter', got {phase_code!r}")
        if phase_code == "letter" and 0 < self.phase_input < len(ORDER):
            raise ValueError(f"a code of the ProtoAction needs {len(ORDER)} numbers, phase_input is {self.phase_input}")
        self.phase_code = phase_code
        self.options = dict(DEFAULTS, **setup.get("composition", {}))
        unknown = set(self.options) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown settings of \"composition\": {sorted(unknown)}")
        super().__init__(setup, chain, num_envs, device, seed, reward_mode, interface, damping, backend_options)

    # ---- the chain ---------------------------------------------------------------------------------
    def set_chain(self, chain: str, reward_mode: Optional[str] = None, interface: Union[None, str, dict] = "keep") -> Dict[str, torch.Tensor]:
        chain = chain.upper()
        unknown = [letter for letter in chain if letter not in ORDER]
        if unknown or not chain:
            raise ValueError(f"chain '{chain}': unknown ProtoActions {unknown}")
        if self.phase_input and len(chain) > self.phase_input:
            raise ValueError(f"chain '{chain}' has more parts than the code of {self.phase_input} numbers can tell apart")
        if reward_mode is not None:
            self.reward_mode = reward_mode
        if interface != "keep":
            self._interface = interface
        if self.reward_mode not in ("protorewards", "handcrafted"):
            raise ValueError(f"reward_mode must be 'protorewards' or 'handcrafted', got {self.reward_mode!r}")
        if not hasattr(self, "place_pose"):
            self._prepare_composition()
        device = self.device
        self.chain = chain
        self.stage_names = [LETTERS[letter] for letter in chain]
        self.network_names = list(dict.fromkeys(self.stage_names))
        self._stage_network = torch.tensor([self.network_names.index(name) for name in self.stage_names], device=device)
        self._letter = torch.tensor([ORDER.index(letter) for letter in chain], device=device)
        self._target_kind = torch.tensor(target_kinds(chain), device=device)
        self._final_stage = self._target_kind == FINAL
        self.goal_test = dict(self.setup["goal_test"])
        self._rotation_matters = any(letter in FINAL_LETTERS for letter in chain)
        self._orientation_held = self._rotation_matters or self.setup.get("held_object_turns") == "always"
        choice = self._interface
        kinds = [choice if isinstance(choice, str) else (choice or {}).get(letter, "pose" if letter in POSE_LETTERS and choice is None else "joints")
                 for letter in chain]
        if set(kinds) - {"joints", "pose"}:
            raise ValueError(f"interface must be 'joints' or 'pose', got {kinds}")
        self.interfaces = kinds                                                         # per part of the chain
        self.network_interfaces = [kinds[self.stage_names.index(name)] for name in self.network_names]
        self.network_shapes = [(self.num_obs, self.num_pose_actions) if kind == "pose" else (self.num_base_obs, self.num_actions)
                               for kind in self.network_interfaces]
        self._pose_stage = torch.tensor([kind == "pose" for kind in kinds], dtype=torch.bool, device=device)
        self._any_pose = bool(self._pose_stage.any())
        self.max_episode_length = int(self.options["steps_per_protoaction"]) * len(chain)
        self.predicates = None          # lists given with set_predicates() belong to the chain they were given for
        self.reward = ChainReward(self.stage_names, self.num_envs, device, protorewards=self._protorewards, goal_test=self.goal_test)
        self.handcrafted = None
        if self.reward_mode == "handcrafted":
            self.handcrafted = StagedHandcrafted(chain, self.num_envs, device, self.setup.get("staged_handcrafted"))
        return self.reset()

    def _prepare_composition(self) -> None:
        options, device = self.options, self.device
        area = options["place_area"]
        if area is None:
            self._place_area = self._target_area[:2].clone()
        else:
            self._place_area = torch.tensor(area, dtype=torch.float32, device=device).reshape(2, 2)
        self.place_pose = self.goal_pose.clone()
        self.final_pose = self.goal_pose.clone()
        self.start_pose = self.goal_pose.clone()                # where the object started, "place_lift" above the table
        self._rest = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self._rows = torch.arange(self.num_envs, device=device)

    # ---- scenes ------------------------------------------------------------------------------------
    def _sample_scene(self):
        """Object poses, place targets and final targets (N, 7) of new episodes."""
        n, tries = self.num_envs, PLACE_TRIES
        draws = torch.rand(n, 10 + 2 * tries, generator=self._generator, device=self.device)
        inside = lambda area, u: area[:, 0] + u * (area[:, 1] - area[:, 0])
        rest_height = self._rest_height[self.variant].unsqueeze(-1)
        rest_orientation = self._rest_orientation[self.variant]
        position = inside(self._object_area, draws[:, :3])[:, :2]
        actual = torch.cat((position, rest_height, rest_orientation), dim=1)
        turn = euler_to_quat((2.0 * draws[:, 6:9] - 1.0) * self._target_turn)
        final = torch.cat((inside(self._target_area, draws[:, 3:6]), turn), dim=1)
        # the place target: the first of the drawn candidates that is far enough from the object, else the farthest
        low, high = self._place_area[:, 0], self._place_area[:, 1]
        candidates = low + draws[:, 10:].reshape(n, tries, 2) * (high - low)
        distance = (candidates - position.unsqueeze(1)).norm(dim=-1)
        far = distance >= float(self.options["place_min_distance"])
        chosen = torch.where(far.any(dim=1), far.float().argmax(dim=1), distance.argmax(dim=1))
        yaw = (2.0 * draws[:, 9] - 1.0) * self._target_turn[2]
        about_vertical = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2.0), torch.cos(yaw / 2.0)), dim=1)
        place = torch.cat((candidates[self._rows, chosen], rest_height + float(self.options["place_lift"]),
                           quat_mul(about_vertical, rest_orientation)), dim=1)
        return actual, place, final

    # ---- observation -------------------------------------------------------------------------------
    def _observation(self, stage: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        As the parent's, with the distance of the gripper to its start position and, with `phase_input`, the
        code of the part of the chain after the numbers of the scene.

        :param stage: (N,) the part of the chain every world is in; default: where the reward says it is
        """
        seen = super()._observation()
        points = seen["points"]
        seen["gripper_to_start"] = (points[:, 2] - points[:, 3]).norm(dim=-1)
        seen["object_to_goal_on_table"] = (points[:, 0, :2] - points[:, 1, :2]).norm(dim=-1)
        if self.phase_input:
            if stage is None:
                stage = self.reward.owner if hasattr(self, "reward") else torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            # (the parent measures the observation before the first chain is set: any code will do there)
            number = self._letter[stage] if self.phase_code == "letter" and hasattr(self, "_letter") else stage
            code = torch.nn.functional.one_hot(number.clamp(max=self.phase_input - 1), self.phase_input).float()
            vector = seen["vector"]
            scene = vector.shape[1] - WAY_NUMBERS
            seen["vector"] = torch.cat((vector[:, :scene], code, vector[:, scene:]), dim=1)
        return seen

    def _handcrafted_state(self, seen: dict) -> tuple:
        return (seen["gripper_to_object"], seen["object_to_goal"], seen["gripper_to_start"], seen["rotation"], seen["metric"])

    def _publish(self, observation: torch.Tensor) -> Dict[str, torch.Tensor]:
        stage = self.reward.owner
        self._obs = {"policy": observation, "owner": self._stage_network[stage], "stage": stage.clone()}
        return self._obs

    # ---- episodes ----------------------------------------------------------------------------------
    def _reset_worlds(self, mask: torch.Tensor, joints: Optional[torch.Tensor] = None, actual: Optional[torch.Tensor] = None,
                      place: Optional[torch.Tensor] = None, final: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Start a new episode in the worlds of mask; returns the observation of all worlds after it."""
        self.sim.set_joint_state(self.sim.init_joints if joints is None else joints, mask)
        new_actual, new_place, new_final = self._sample_scene()
        given = lambda pose, new: new if pose is None else pose.to(self.device, torch.float32).expand(self.num_envs, 7)
        new_actual, new_place, new_final = given(actual, new_actual), given(place, new_place), given(final, new_final)
        self.sim.set_object_poses("actual", new_actual, mask)
        chosen = mask.unsqueeze(-1)
        self.place_pose = torch.where(chosen, new_place, self.place_pose)
        self.final_pose = torch.where(chosen, new_final, self.final_pose)
        new_start = new_actual.clone()
        new_start[:, 2] += float(self.options["place_lift"])
        self.start_pose = torch.where(chosen, new_start, self.start_pose)
        first = (new_place, new_final, new_start)[int(self._target_kind[0])]
        self.goal_pose = torch.where(chosen, first, self.goal_pose)
        self.held = self.held & ~mask
        self.offset = torch.where(chosen, self._identity, self.offset)
        self.episode_length_buf = torch.where(mask, torch.zeros_like(self.episode_length_buf), self.episode_length_buf)
        self._rest = torch.where(mask, torch.zeros_like(self._rest), self._rest)
        stage = torch.where(mask, torch.zeros_like(self.reward.owner), self.reward.owner)
        seen = self._observation(stage)
        metric = seen["metric"]
        first = ((metric.unsqueeze(-1) - self._grip_close) / (self._grip_open - self._grip_close)).clamp(0.0, 1.0).mean(dim=-1)
        self.reward.reset(mask, seen["points"], metric, first, seen["rotation"])
        if self.handcrafted is not None:
            self.handcrafted.start(mask, self.reward.owner, *self._handcrafted_state(seen))
        return seen["vector"]

    def reset(self) -> Dict[str, torch.Tensor]:
        return self._publish(self._reset_worlds(self._all))

    def reset_to(self, joints: Optional[torch.Tensor] = None, actual: Optional[torch.Tensor] = None,
                 place: Optional[torch.Tensor] = None, final: Optional[torch.Tensor] = None,
                 mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Start a new episode from a given state instead of a random one (tests).

        :param joints: (N, joints) or (joints,) joint angles; default: the robot's initial pose
        :param actual, place, final: (N, 7) or (7,) poses of the object and of the two targets; default: random
        :param mask: (N,) bool, the worlds to reset; default: all
        """
        return self._publish(self._reset_worlds(self._all if mask is None else mask, joints, actual, place, final))

    def _milestone(self, stage: torch.Tensor, seen: dict) -> torch.Tensor:
        """(N,) bool: the milestone of the part of the chain every world is in holds now (MILESTONES)."""
        options, test = self.options, self.goal_test
        metric = seen["metric"]
        open_, closed = metric >= 0.85, metric <= 0.15
        at = seen["gripper_to_object"] < self._gripper_at
        near = seen["object_to_goal"] <= test["position"]
        turned = torch.rad2deg(2.0 * seen["rotation"]) <= test["orientation_deg"]
        speed = self.sim.object_velocity("actual")[:, :3].norm(dim=-1)
        on_table = seen["object_to_goal_on_table"] <= test["position"]
        resting = ~self.held & open_ & on_table & (speed < float(options["rest_speed"]))
        self._rest = torch.where(resting, self._rest + 1, torch.zeros_like(self._rest))
        carried = self.held & near
        back = (seen["gripper_to_start"] <= float(options["withdraw_distance"])) & open_ & on_table & ~self.held
        tests = torch.stack((at & open_, self.held & closed, carried, self._rest >= int(options["rest_steps"]), back,
                             near & turned, near & turned, carried))                    # rows in the order of ORDER
        return tests[self._letter[stage], self._rows]

    def step(self, actions: torch.Tensor):
        self._simulate(actions)
        stage = self.reward.owner                       # the part of the chain this step was made in
        seen = self._observation(stage)
        passed = self._milestone(stage, seen) & self._predicates_allow(stage)     # set_predicates(): further checks
        last = stage >= len(self.chain) - 1
        success, switched = passed & last, passed & ~last
        rewards = self.reward.rewards(seen["points"], seen["metric"], seen["rotation"])
        if self.handcrafted is not None:
            rewards = self.handcrafted.compute(stage, *self._handcrafted_state(seen), passed=passed, success=success)
        position_error, rotation_error = seen["object_to_goal"].clone(), torch.rad2deg(2.0 * seen["rotation"])
        if bool(switched.any()):
            # the next part of the chain: its target, its distances, its potential
            new_stage = stage + switched.long()
            kind = self._target_kind[new_stage].unsqueeze(-1)
            target = torch.where(kind == FINAL, self.final_pose, torch.where(kind == START, self.start_pose, self.place_pose))
            self.goal_pose = torch.where(switched.unsqueeze(-1), target, self.goal_pose)
            seen = self._observation(new_stage)
            self.reward.advance(switched, seen["points"], seen["rotation"])
            self._rest = torch.where(switched, torch.zeros_like(self._rest), self._rest)
            if self.handcrafted is not None:
                self.handcrafted.start(switched, new_stage, *self._handcrafted_state(seen))
        time_outs = (self.episode_length_buf >= self.max_episode_length) & ~success
        dones = success | time_outs
        stage = self.reward.owner
        subgoals = torch.where(success, torch.full_like(stage, len(self.chain)), stage)
        observation = seen["vector"]
        extras = {"time_outs": time_outs,
                  "final_obs": {"policy": observation, "owner": self._stage_network[stage], "stage": stage.clone()},
                  "episode": {"success": success.float(), "subgoals": subgoals.float(),
                              "position_error": position_error, "rotation_error_deg": rotation_error}}
        if bool(dones.any()):
            observation = self._reset_worlds(dones)
        return self._publish(observation), rewards, dones, extras

    # ---- a controller without learning ----------------------------------------------------------------
    def scripted_actions(self, lift: float = 0.04) -> torch.Tensor:
        """
        Pose steps (N, 9 for g1) of a hand-written controller for the part of the chain every world is in:
        straight to the object (approach, grasp), to the target (move, rotate, with the turn that is still
        needed), stay (drop) or back to the start (withdraw), with the gripper open or closed as the
        ProtoAction asks. For chains whose every part commands pose steps (interface="pose"). It shows that
        a chain can be solved with the milestones and the scene as they are; nothing is trained with it.
        """
        if not bool(self._pose_stage.all()):
            raise ValueError("the scripted controller commands pose steps: build the environment with interface='pose'")
        seen = self._observation()
        letter = self._letter[self.reward.owner]
        is_ = lambda letters: torch.isin(letter, torch.tensor([ORDER.index(l) for l in letters], device=self.device))
        points = seen["points"]
        actual, goal, effector, start = points[:, 0], points[:, 1], points[:, 2], points[:, 3]
        above = actual + torch.tensor([0.0, 0.0, lift], device=self.device)
        to = torch.where(is_("AG").unsqueeze(-1), above, goal)
        to = torch.where(is_("D").unsqueeze(-1), effector, to)
        to = torch.where(is_("W").unsqueeze(-1), start, to)
        shift = ((to - effector) / SHIFT).clamp(-1.0, 1.0)
        pose_actual, pose_goal = self.sim.object_pose("actual"), self.goal_pose
        needed = quat_to_rotvec(quat_mul(pose_goal[:, 3:7], quat_conjugate(pose_actual[:, 3:7])))
        turn = torch.where(is_("RT").unsqueeze(-1), (needed / TURN).clamp(-1.0, 1.0), torch.zeros_like(needed))
        low, high = self._action_low[3 * self.num_arm:], self._action_high[3 * self.num_arm:]
        number = lambda angles: (2.0 * (angles - low) / (high - low) - 1.0).clamp(-1.0, 1.0)
        gripper = torch.where(is_("ADW").unsqueeze(-1), number(self._grip_open), number(self._grip_close))
        return torch.cat((shift, turn, gripper), dim=1)
