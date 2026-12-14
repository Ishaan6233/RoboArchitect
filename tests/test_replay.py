"""Replay through the harness process, against a policy server whose answers are random on every inference, as
GPU inference is not bit-reproducible: a revision that makes the recorded calls and actions gets the recorded answers,
and one that leaves the recording continues with the policy session exactly as it was at that point."""
import hashlib
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from policies.common import LIBERO_DELTA_ACTION_SPEC, Adapter, PolicyServer
from roboarchitect.harness import HarnessMemory, HarnessProcess, HarnessProcessConfig, ToolEndpoint
from roboarchitect.harness.tools import Corruption
from roboarchitect.messages import ModelServer, ServerIdentity, encode_message, serialize_methods
from roboarchitect.protocol import CameraObservation, Observation, RobotProprioception, RobotStateSpec, RobotStateVector


HARNESS_PYTHON = Path("/spatial-storage/ishaan/micromamba/envs/harness/bin/python")
STEPS = 30

HARNESS = '''
from roboarchitect.harness import StepRequest, VLARequest
from dataclasses import replace

HARNESS_CONFIG = {"required_capabilities": ("vla",), "optional_capabilities": ()}
NUDGE_AT, REFRESH_AT = <<NUDGE>>, <<REFRESH>>


class Harness:
    def reset(self, session_id):
        pass

    def act(self, request, tools):
        step = request.observation.step_index
        action = tools.vla(VLARequest(request.request_id, request.session_id, request.observation,
                                      request.observation.instruction, (), step in (0, REFRESH_AT)))
        if step == NUDGE_AT:
            values = action.values.copy()
            values[0, 0] = 0.5 * values[0, 0]
            action = replace(action, values=values)
        return action


def create_harness():
    return Harness()
'''


class Libero(Adapter):
    action_spec = LIBERO_DELTA_ACTION_SPEC


class RandomPolicy(PolicyServer):
    """Each inference returns a fresh random chunk of ten actions, so only a served or restored answer can repeat."""

    ADAPTERS = {"libero": Libero}
    SESSION_STATE_COMPLETE = True

    def infer(self, session, request):
        values = np.random.default_rng().uniform(-1.0, 1.0, (10, 7)).astype(np.float32)
        return values, values


def observation(session: str, step: int, position: np.ndarray) -> Observation:
    """A toy world whose picture and pose follow from the actions applied so far, as physics does."""
    picture = np.full((4, 4, 3), int(abs(position.sum()) * 1000) % 255, dtype=np.uint8)
    pose = RobotStateSpec("eef_pose", "end_effector_pose", "eef", "world", ("x", "y", "z", "qx", "qy", "qz", "qw"),
                          ("meter",) * 3 + ("quaternion",) * 4, "xyz_quaternion", "xyzw")
    values = np.concatenate((position, (0.0, 0.0, 0.0, 1.0))).astype(np.float32)
    return Observation(session, step, step * 50_000_000, "do the task", {"main": CameraObservation("main", "opencv_rdf", picture, None, None, None, None)},
                       RobotProprioception((RobotStateVector(pose, values),)))


def play(process: HarnessProcess, session: str, recording=None, corruption=None):
    """The episode loop of EpisodeRollout, on the toy world: returns the tape, the actions and the branch step."""
    process.reset(session, {"policy_seed": 3, "adapter": "libero", "task": "toy"}, corruption)
    if recording is not None:
        process.replay()
    position, tape, actions, branch = np.zeros(3), [], [], None if recording is not None else 0
    for step in range(STEPS):
        seen = observation(session, step, position)
        digest = hashlib.sha256(encode_message(seen.to_mapping())).hexdigest()
        if process.replaying and digest != recording[step]["observation"]:
            process.diverge()
        result = process.act(seen, session, f"{session}#step{step:06d}", recording[step]["calls"] if process.replaying else None)
        if process.replaying and encode_message(result.action.to_mapping()) != encode_message(recording[step]["action"]):
            process.diverge()
        if branch is None and not process.replaying:
            branch = step
        tape.append({"observation": digest, "calls": process.step_calls, "action": result.action.to_mapping()})
        actions.append(np.array(result.action.values[0]))
        position = position + 0.01 * result.action.values[0, :3]
    process.end_session(session)
    return tape, np.array(actions), branch


@unittest.skipUnless(HARNESS_PYTHON.is_file(), "needs the harness Python")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        identity = ServerIdentity("random-policy", "policy", "random", True, "gpu0", (0,))
        policy = RandomPolicy()
        methods = {"act": policy.act, "reset": policy.reset, "close_session": policy.close_session,
                   "export_session": policy.export_session, "restore_session": policy.restore_session}
        server = ModelServer(identity, serialize_methods(methods), port_file=self.root / "port")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.close)
        port = int((self.root / "port").read_text().strip())
        self.endpoint = ToolEndpoint(f"http://127.0.0.1:{port}", identity, True)
        self.memory = HarnessMemory(self.root / "memory.json")

    def process(self, nudge=-1, refresh=-1) -> HarnessProcess:
        folder = self.root / f"harness_{nudge}_{refresh}"
        folder.mkdir()
        (folder / "harness.py").write_text(HARNESS.replace("<<NUDGE>>", str(nudge)).replace("<<REFRESH>>", str(refresh)))
        process = HarnessProcess(HarnessProcessConfig(folder / "harness.py", {"vla": self.endpoint}, HARNESS_PYTHON, self.root / f"iso_{nudge}_{refresh}",
                                                      LIBERO_DELTA_ACTION_SPEC, 1, 1, self.root / f"err_{nudge}_{refresh}.log", self.memory))
        process.start()
        self.addCleanup(process.close, True)
        return process

    def test_same_harness_replays_every_step_despite_random_policy(self):
        base = self.process()
        tape, actions, _ = play(base, "a")
        live_again, _, _ = play(base, "a")
        self.assertNotEqual(encode_message(tape[0]["action"]), encode_message(live_again[0]["action"]))  # the policy is random
        replayed, replayed_actions, branch = play(base, "a", tape)
        self.assertIsNone(branch)
        np.testing.assert_array_equal(actions, replayed_actions)

    def test_changed_action_continues_with_the_policy_state_it_had(self):
        tape, actions, _ = play(self.process(), "b")
        _, nudged, branch = play(self.process(nudge=12), "b", tape)
        self.assertEqual(branch, 12)
        np.testing.assert_array_equal(nudged[:12], actions[:12])
        self.assertNotEqual(nudged[12, 0], actions[12, 0])
        # steps 13-19 come from the chunk inferred at step 10: restored, so equal to the recording although live
        np.testing.assert_array_equal(nudged[13:20], actions[13:20])
        self.assertFalse(np.array_equal(nudged[20], actions[20]))  # step 20 is a new inference

    def test_changed_call_leaves_the_recording_at_that_call(self):
        tape, actions, _ = play(self.process(), "c")
        _, refreshed, branch = play(self.process(refresh=15), "c", tape)
        self.assertEqual(branch, 15)
        np.testing.assert_array_equal(refreshed[:15], actions[:15])
        self.assertFalse(np.array_equal(refreshed[15], actions[15]))

    def test_probe_fault_holds_across_the_branch(self):
        frozen = Corruption("frozen", 5, 10)
        tape, actions, _ = play(self.process(), "d", corruption=frozen)
        np.testing.assert_array_equal(actions[5:15], np.repeat(actions[5:6], 10, axis=0))
        self.assertFalse(np.array_equal(actions[15], actions[5]))
        _, nudged, branch = play(self.process(nudge=8), "d", tape, corruption=frozen)
        self.assertEqual(branch, 8)
        np.testing.assert_array_equal(nudged[9:15], np.repeat(actions[5:6], 6, axis=0))

    def test_faults(self):
        from roboarchitect.harness.tools import Toolbox
        from roboarchitect.protocol import ActionChunk

        chunk = ActionChunk("r", "s", 0, LIBERO_DELTA_ACTION_SPEC, np.array([[0.2, -0.4, 0.6, 0.1, 0.0, -0.1, 1.0]], np.float32), 1)
        box = Toolbox({}, self.memory)
        for mode, check in {
            "reversed": lambda v: np.testing.assert_allclose(v, [[-0.2, 0.4, -0.6, -0.1, 0.0, 0.1, 1.0]]),
            "dropout": lambda v: np.testing.assert_array_equal(v, [[0, 0, 0, 0, 0, 0, 1.0]]),
            "noise": lambda v: (self.assertEqual(v[0, 6], 1.0), self.assertTrue(np.all(np.abs(v) <= 1.0)), self.assertFalse(np.allclose(v[0, :6], chunk.values[0, :6]))),
        }.items():
            box.reset_policy("s", {"policy_seed": 1}, Corruption(mode, 0, 5))
            box.begin_step(2, "r", "s")
            check(box._corrupt(chunk).values)
        box.begin_step(5, "r", "s")
        self.assertIs(box._corrupt(chunk), chunk)  # after the window


if __name__ == "__main__":
    unittest.main()
