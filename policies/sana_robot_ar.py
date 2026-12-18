"""SANA's native episode policy behind the common LIBERO control interface."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import (
    Adapter, PolicyServer, action_spec, checked, deterministic_seed, flipped,
    libero_warm_up_request, state,
)
from roboarchitect.protocol import RobotProprioception, RobotStateSpec, RobotStateVector


ABSOLUTE_ACTION_SPEC = action_spec(
    ("x", "y", "z", "rx", "ry", "rz", "gripper"),
    ("absolute",) * 6 + ("binary",), frame="world", rotation="axis_angle",
    gripper="closed_positive", period_s=0.05,
)


def extra_state_specs() -> tuple[RobotStateSpec, ...]:
    return (
        RobotStateSpec("joint_position", "joint_position", "robot0", "none",
                       tuple(f"joint_{i}" for i in range(7)), ("radian",) * 7, "vector", "none"),
        RobotStateSpec("base_pose", "base_pose", "robot0_link0", "world",
                       ("x", "y", "z", "qx", "qy", "qz", "qw"),
                       ("meter",) * 3 + ("quaternion",) * 4, "xyz_quaternion", "xyzw"),
    )


def pose_matrix(pose: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


class LiberoAdapter(Adapter):
    action_spec = ABSOLUTE_ACTION_SPEC

    def start(self, observation):
        from sana_robot.data.utils.convert_libero import FRANKA_FLANGE, FRANKA_FLANGE_AXES, FRANKA_JOINTS
        from sana_robot.data.utils.kinematics import flange_poses

        self.world_from_base = pose_matrix(state(observation, "base_pose", 7, "xyzw"))
        joints = state(observation, "joint_position", 7)[None]
        flange = self.world_from_base @ flange_poses(FRANKA_JOINTS, joints, FRANKA_FLANGE, FRANKA_FLANGE_AXES)[0]
        self.flange_from_site = np.linalg.solve(flange, pose_matrix(state(observation, "eef_pose", 7, "xyzw")))


class SanaRobotAR(PolicyServer):
    ADAPTERS = {"libero": LiberoAdapter}

    def __init__(self, checkpoint: str, repository: Path | None):
        super().__init__()
        if repository is None:
            raise FileNotFoundError("SANA requires repositories.sana and its native inference environment")
        sys.path.insert(0, str(repository.resolve()))
        from eval.policy import EpisodePolicy
        from eval.libero.policy import controller_commands, state_row
        from sana_robot.deploy.runtime.deployment import DeployConfig, Deployment

        self.episode_policy = EpisodePolicy
        self.commands = controller_commands
        self.state_row = state_row
        config = json.loads(Path(checkpoint).read_text())
        if config.get("optimized") is not False:
            raise ValueError("The comparison requires SANA's released eager BF16 inference recipe")
        self.deployment = Deployment(DeployConfig(**config))

    def warm_up(self):
        request = libero_warm_up_request()
        specs = extra_state_specs()
        vectors = request.observation.proprioception.vectors
        # A valid synthetic Panda pose exercises the native model without a simulator.
        extra = (
            RobotStateVector(specs[0], np.array((0, -.16, 0, -2.44, 0, 2.23, .785), dtype=np.float32)),
            RobotStateVector(specs[1], np.array((0, 0, 0, 0, 0, 0, 1), dtype=np.float32)),
        )
        proprioception = RobotProprioception(tuple(sorted(vectors + extra, key=lambda vector: vector.spec.name)))
        request = replace(request, observation=replace(request.observation, proprioception=proprioception))
        self.reset({"policy_seed": 0, "adapter": "libero", "task": "warm_up"}, request.session_id, "warm-up-reset")
        self.act(request.to_mapping(), request.session_id, request.request_id)
        self.close_session({}, request.session_id, "warm-up-close")

    def start_session(self, session):
        if self.sessions:
            raise RuntimeError("SANA's native video stream requires one active episode per policy server")
        # A new native policy prevents KV/frame memory leaking between equal-instruction episodes.
        session.policy = self.episode_policy(self.deployment)
        session.observed_step = -1

    def observe(self, session, request):
        observation = request.observation
        step = observation.step_index
        if step == session.observed_step:
            return
        images = [flipped(observation, camera) for camera in ("main", "wrist")]
        if step == 0:
            session.policy.start(images, request.instruction)
        elif step % session.policy.frame_stride == 0:
            session.policy.observe(images)
        session.observed_step = step

    def infer(self, session, request):
        observation = request.observation
        row = self.state_row({
            "robot0_joint_pos": state(observation, "joint_position", 7),
            "robot0_gripper_qpos": state(observation, "gripper_position", 2),
        })
        actions = session.policy.plan(row, request.instruction, seed=deterministic_seed(session.policy_seed, session.call_index))
        commands = self.commands(actions, session.adapter.world_from_base, session.adapter.flange_from_site)
        commands = checked(commands, (session.policy.n_action_steps, 7))
        return commands, commands
