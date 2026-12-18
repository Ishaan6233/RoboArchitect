import importlib.util
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from benchmarks.libero_pro import LiberoProSimulator
from benchmarks.libero_plus import LiberoPlusSimulator, task_instruction
from policies.common import libero_warm_up_request
from policies.fastwam import FastWAM
from policies.sana_robot_ar import SanaRobotAR
from roboarchitect.inputs import CODE_ROOT, load_setups
from roboarchitect.protocol import ActionChunk
from roboarchitect.records import EpisodeKey


class NativeAdapterTests(unittest.TestCase):
    def test_fastwam_inference_preserves_seed_and_rejects_invalid_action_chunks(self):
        policy = FastWAM.__new__(FastWAM)
        policy.torch = mock.MagicMock()
        policy.model = SimpleNamespace(policy_cfg=SimpleNamespace(seed=99), predict_action_batch=mock.Mock())
        session = SimpleNamespace(policy_seed=7, call_index=0)
        request = libero_warm_up_request()
        policy.model.predict_action_batch.return_value = (np.full((1, 10, 7), 2.0), None)
        actions, native = policy.infer(session, request)
        np.testing.assert_array_equal(actions, np.ones((10, 7)))
        self.assertIs(actions, native)
        self.assertEqual(policy.model.policy_cfg.seed, 99)
        inputs = policy.model.predict_action_batch.call_args.args[0]
        self.assertEqual(inputs['main_images'].shape, (1, 224, 224, 3))
        self.assertEqual(inputs['wrist_images'].shape, (1, 224, 224, 3))
        for invalid in (np.zeros((1, 32, 7)), np.full((1, 10, 7), np.nan)):
            policy.model.predict_action_batch.return_value = (invalid, None)
            with self.assertRaises(RuntimeError):
                policy.infer(session, request)
            self.assertEqual(policy.model.policy_cfg.seed, 99)

    def test_plus_language_keeps_semantic_changes_and_strips_only_actual_filename_suffix(self):
        self.assertEqual(task_instruction('task_light_9', 'pick bowl light 9'), 'pick bowl')
        self.assertEqual(task_instruction('task_view_48_0_initstate_0', 'pick bowl view 48 0 initstate 0'), 'pick bowl')
        self.assertEqual(task_instruction('task_language_2', 'lift the dark container'), 'lift the dark container')
        self.assertEqual(task_instruction('task_light_9', 'pick bowl under the light'), 'pick bowl under the light')

    def test_sana_observes_frames_once_and_uses_fresh_native_policy_for_each_episode(self):
        policy = SanaRobotAR.__new__(SanaRobotAR)
        policy.sessions = {}
        policy.deployment = object()
        policy.episode_policy = mock.Mock(side_effect=lambda _: mock.Mock(frame_stride=4))
        session = SimpleNamespace()
        policy.start_session(session)
        first = session.policy
        request = libero_warm_up_request()
        policy.observe(session, request)
        policy.observe(session, request)
        first.start.assert_called_once()
        for step in (1, 2, 3, 4, 4):
            policy.observe(session, replace(request, observation=replace(request.observation, step_index=step)))
        first.observe.assert_called_once()
        policy.start_session(session)
        self.assertIsNot(session.policy, first)
        policy.sessions['active'] = session
        with self.assertRaisesRegex(RuntimeError, 'one active episode'):
            policy.start_session(SimpleNamespace())

    @unittest.skipUnless(importlib.util.find_spec('sana_robot'), 'requires the separate native SANA environment')
    def test_sana_absolute_action_frame_round_trip_uses_observed_base_and_site(self):
        from scipy.spatial.transform import Rotation
        from eval.libero.policy import controller_commands, state_row
        from sana_robot.data.utils.convert_libero import FRANKA_JOINTS, FRANKA_FLANGE, FRANKA_FLANGE_AXES
        from sana_robot.data.utils.kinematics import flange_poses
        from policies.sana_robot_ar import LiberoAdapter, extra_state_specs
        from roboarchitect.protocol import RobotProprioception, RobotStateVector
        joints = np.array([0, -.16, 0, -2.44, 0, 2.23, .785], dtype=np.float32)
        base = np.eye(4); base[:3, 3] = [.2, -.3, .5]; base[:3, :3] = Rotation.from_euler('z', .4).as_matrix()
        offset = np.eye(4); offset[:3, 3] = [.02, .01, .1]; offset[:3, :3] = Rotation.from_euler('x', .7).as_matrix()
        site = base @ flange_poses(FRANKA_JOINTS, joints[None], FRANKA_FLANGE, FRANKA_FLANGE_AXES)[0] @ offset
        request = libero_warm_up_request()
        def vector(matrix):return np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()].astype(np.float32)
        vectors = [replace(v, values=vector(site)) if v.spec.name=='eef_pose' else v for v in request.observation.proprioception.vectors]
        specs = extra_state_specs()
        vectors += [RobotStateVector(specs[0], joints), RobotStateVector(specs[1], vector(base))]
        obs = replace(request.observation, proprioception=RobotProprioception(tuple(sorted(vectors, key=lambda v:v.spec.name))))
        adapter = LiberoAdapter('test'); adapter.start(obs)
        row = state_row({'robot0_joint_pos': joints, 'robot0_gripper_qpos': np.array([.04, -.04])})
        command = controller_commands(row[None], adapter.world_from_base, adapter.flange_from_site)[0]
        np.testing.assert_allclose(command[:3], site[:3, 3], atol=1e-6)
        np.testing.assert_allclose(Rotation.from_rotvec(command[3:6]).as_matrix(), site[:3, :3], atol=1e-6)
        self.assertEqual(command[6], -1)

    def test_native_policy_budget_excludes_settling_and_timeout_is_not_success(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root/'task.bddl').write_text('(:language pick bowl)\n')
        class NativeEnv:
            def __init__(self, horizon, **kwargs):
                self.horizon, self.steps = horizon, 0
                self.env = SimpleNamespace(robots=[])
            def seed(self, seed): pass
            def reset(self): pass
            def close(self): pass
            def set_init_state(self, state): return {}
            def check_success(self): return False
            def step(self, action):
                if self.steps >= self.horizon: raise ValueError('past native horizon')
                self.steps += 1
                return {}, 0, self.steps == self.horizon, {}
        for benchmark, adapter, upstream in [('pro', LiberoProSimulator, 'libero_10_swap'),
                                             ('plus', LiberoPlusSimulator, 'libero_10')]:
            setup_file = 'setups/libero_pro_10_swap/pi05.json' if benchmark == 'pro' else 'setups/libero_plus_10/pi05.json'
            setups, _ = load_setups(CODE_ROOT/setup_file)
            setup = next(iter(setups.values()))
            scenario = 'init_state_00' if benchmark == 'pro' else 'light_0'
            key = EpisodeKey(setup.environment.suite + '::test_task', scenario, 7, 7, 220)
            task = key.task_id.partition('::')[2]
            name = task if benchmark == 'pro' else task + '_' + key.scenario_id
            suite = SimpleNamespace(get_task_names=lambda: [name], get_task=lambda _: SimpleNamespace(
                name=name, language='pick bowl', problem_folder='', bddl_file='task.bddl'),
                get_task_init_states=lambda _: [None])
            native = SimpleNamespace(benchmark=SimpleNamespace(get_benchmark_dict=lambda: {upstream: lambda: suite}),
                                     get_libero_path=lambda _: str(self.root))
            with mock.patch.dict(sys.modules, {'libero': SimpleNamespace(libero=native), 'libero.libero': native,
                 'libero.libero.envs': SimpleNamespace(OffScreenRenderEnv=NativeEnv)}), \
                 mock.patch('benchmarks.libero_pro.egl_device_index', return_value=0), \
                 mock.patch('benchmarks.libero_plus.egl_device_index', return_value=0), \
                 mock.patch('benchmarks.libero_pro.use_libero_defaults'), \
                 mock.patch('benchmarks.libero_plus.use_libero_defaults'), mock.patch.dict('os.environ'):
                for horizon in [1, 220, 520]:
                    simulator = adapter(setup, replace(key, horizon=horizon), scenes=None, render_gpu_id=0)
                    try:
                        simulator.reset()
                        for step in range(horizon):
                            simulator.apply(ActionChunk(str(step), 'test', step, setup.policy.action_spec,
                                                        np.zeros((1, 7), dtype=np.float32), 1))
                        self.assertEqual(simulator._env.steps, horizon + adapter.SETTLE_STEPS)
                        self.assertFalse(simulator.succeeded())
                    finally:
                        simulator.close()
