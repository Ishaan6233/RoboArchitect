from __future__ import annotations

import os
import re
from typing import Any

import numpy as np

from roboarchitect.inputs import Setup
from roboarchitect.protocol import StrictSchemaError
from roboarchitect.records import EpisodeKey

from .common import egl_device_index, use_libero_defaults
from .libero_pro import LiberoProSimulator


# A LIBERO-Plus variant is <base task>_<perturbation>; an episode names it as task <suite>::<base task>, scenario
# <perturbation>, and runs it once from starting state 0, as LIBERO-Plus does.
_SUITE = re.compile(r"libero_plus_(spatial|object|goal|10)")
_PERTURBATION = re.compile(r"[a-z]+[a-z0-9_]*")
STATE_INDEX = 0


def task_instruction(variant: str, language: str) -> str:
    """Remove filename metadata while retaining LIBERO-Plus language perturbations."""
    if "_language_" in variant:
        return language
    tag = re.search(r"_(?:(?:view|initstate|table|tb|light|noise|add)_[-+]?\d|(?:moved_)?level_?\d)", variant)
    suffix = variant[tag.start():].replace("_", " ") if tag else ""
    return language[:-len(suffix)].rstrip() if suffix and language.endswith(suffix) else language


def upstream_suite(value: str) -> str:
    match = _SUITE.fullmatch(value)
    if match is None:
        raise StrictSchemaError(f"unsupported LIBERO-Plus suite {value!r}")
    return f"libero_{match.group(1)}"


class LiberoPlusSimulator(LiberoProSimulator):
    def __init__(self, setup: Setup, episode: EpisodeKey, *, scenes: Any, render_gpu_id: int) -> None:
        suite, separator, task_slug = episode.task_id.partition("::")
        if not separator or not task_slug:
            raise StrictSchemaError("LIBERO-Plus task id must be <suite>::<task>")
        upstream_suite(suite)
        if suite != setup.environment.suite:
            raise StrictSchemaError("LIBERO-Plus episode task and setup suite differ")
        if _PERTURBATION.fullmatch(episode.scenario_id) is None:
            raise StrictSchemaError("LIBERO-Plus scenario_id must name a perturbation, e.g. light_9")
        self._use_delta = setup.policy.action_spec.channel_semantics[0] == "delta"
        if setup.policy.chunk_horizon != 1 or setup.policy.execution_count != 1:
            raise StrictSchemaError("LIBERO-Plus worker requires one-action policy responses")
        if type(render_gpu_id) is not int or render_gpu_id < 0:
            raise StrictSchemaError("render_gpu_id must be a nonnegative int")
        self._action_spec = setup.policy.action_spec
        self._setup = setup
        self._episode = episode
        self._task_slug = task_slug
        self._render_gpu_id = render_gpu_id
        self._wants_depth = any(item.has_depth for item in setup.environment.cameras)
        self._env: Any = None
        self._observation: dict[str, Any] | None = None
        self._instruction: str | None = None
        self._step = 0
        self._success = False
        self._closed = False

    def reset(self) -> None:
        if self._closed or self._env is not None:
            raise RuntimeError("LIBERO-Plus worker reset is single-use")
        egl_device = egl_device_index(self._render_gpu_id)
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device)
        use_libero_defaults()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()[upstream_suite(self._setup.environment.suite)]()
        task_names = suite.get_task_names()
        variant = f"{self._task_slug}_{self._episode.scenario_id}"
        if variant not in task_names:
            raise StrictSchemaError(f"LIBERO-Plus variant {variant!r} is absent from the suite")
        task_index = task_names.index(variant)
        task = suite.get_task(task_index)
        cameras = {item.name: item for item in self._setup.environment.cameras}
        if set(cameras) != {"main", "wrist"} or {(item.width, item.height) for item in cameras.values()} != {(256, 256)}:
            raise StrictSchemaError("LIBERO-Plus setup cameras must be main and wrist at 256x256")
        # The environment reads the perturbation from the variant's file name.
        bddl =os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=256,
            camera_widths=256,
            camera_depths=self._wants_depth,
            render_gpu_device_id=egl_device,
            horizon=self._episode.horizon + self.SETTLE_STEPS,
        )
        self._instruction = " ".join(task_instruction(task.name, task.language).split())
        if not self._instruction:
            raise StrictSchemaError("LIBERO-Plus instruction is empty")
        self._env.seed(self._episode.environment_seed)
        self._env.reset()
        states = suite.get_task_init_states(task_index)
        if len(states) <= STATE_INDEX:
            raise StrictSchemaError("LIBERO-Plus variant has no starting state")
        self._observation = self._env.set_init_state(states[STATE_INDEX])
        settle = np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0), dtype=np.float32)
        for _ in range(self.SETTLE_STEPS):
            self._observation, _, _, _ = self._env.step(settle)
        for robot in self._env.env.robots:
            robot.controller.use_delta = self._use_delta
        self._step = 0
        self._success = False
