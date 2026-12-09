"""The coding agent's own simulator runs must not play held-out scenes."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchmarks import worker
from roboarchitect import optimizer
from roboarchitect.coding_model import CodingModel
from roboarchitect.protocol import StrictSchemaError
from roboarchitect.records import HELD_OUT_SCENES, EpisodeKey, held_out_scene_digests, scene_digests

ROOT = Path(__file__).resolve().parents[1]


def key(scenario, seed=11, task="libero_10::TASK_A", policy_seed=0, horizon=520):
    return EpisodeKey(task, scenario, seed, policy_seed, horizon)


TRAINING = [key("init_state_01"), key("init_state_03"), key("shared", seed=1)]
HELD_OUT = [key("init_state_02"), key("init_state_04", task="libero_10::TASK_B"), key("shared", seed=2), key("init_state_01")]


class DigestTests(unittest.TestCase):
    def test_lists_held_out_scenes_and_no_training_scene(self):
        listed = set(held_out_scene_digests(HELD_OUT, TRAINING))
        self.assertEqual(listed, {
            scene_digests(HELD_OUT[0])[0], scene_digests(HELD_OUT[1])[0],  # unused scenarios: by task and scenario
            scene_digests(HELD_OUT[2])[1],  # scenario training shares: with its seed
        })  # HELD_OUT[3] is played exactly in training, so it is not listed
        for training in TRAINING:
            self.assertFalse(set(scene_digests(training)) & listed)

    def test_digest_ignores_policy_seed_and_horizon(self):
        self.assertEqual(scene_digests(key("a")), scene_digests(key("a", policy_seed=7, horizon=3)))
        self.assertNotEqual(scene_digests(key("a"))[1], scene_digests(key("a", seed=12))[1])


class WorkerGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.listing = Path(temporary.name) / "held_out_scenes.txt"
        self.listing.write_text("".join(f"{d}\n" for d in held_out_scene_digests(HELD_OUT, TRAINING)))

    def create(self, episode, environment):
        payload = {"setup": {}, "episode": episode.to_mapping(), "scenes": None, "render_gpu_id": 0}
        with mock.patch.dict(os.environ, environment, clear=False), mock.patch.object(worker.Setup, "from_mapping", side_effect=RuntimeError("reached setup")):
            worker._create(payload)

    def test_agent_cannot_create_a_held_out_scene(self):
        for episode in (HELD_OUT[0], replace(HELD_OUT[0], environment_seed=99, policy_seed=5, horizon=10), HELD_OUT[1], HELD_OUT[2]):
            with self.subTest(episode=episode), self.assertRaisesRegex(StrictSchemaError, "held-out scene"):
                self.create(episode, {HELD_OUT_SCENES: str(self.listing)})

    def test_training_scenes_and_runs_without_the_variable_are_untouched(self):
        for episode in TRAINING + [HELD_OUT[3], replace(TRAINING[2], policy_seed=4)]:
            with self.subTest(episode=episode), self.assertRaisesRegex(RuntimeError, "reached setup"):
                self.create(episode, {HELD_OUT_SCENES: str(self.listing)})
        with mock.patch.dict(os.environ):
            os.environ.pop(HELD_OUT_SCENES, None)
            with self.assertRaisesRegex(RuntimeError, "reached setup"):
                self.create(HELD_OUT[0], {})


class AgentEnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_variable_reaches_processes_the_agent_starts(self):
        harness, agent = self.root / "harness", self.root / "agent"
        harness.mkdir()
        (harness / "harness.py").write_text("ANSWER = 0\n")
        listing = self.root / "held_out_scenes.txt"
        listing.write_text("".join(f"{d}\n" for d in held_out_scene_digests(HELD_OUT, TRAINING)))
        # the fake agent runs the real worker gate in a child process, as a replay or evaluate would
        child = (
            "import json, sys; sys.path.insert(0, %r)\n"
            "from benchmarks.worker import _refuse_held_out\n"
            "from roboarchitect.records import EpisodeKey\n"
            "for row in json.loads(sys.argv[1]):\n"
            "    try: _refuse_held_out(EpisodeKey.from_mapping(row)); print('ran')\n"
            "    except Exception as exc: print('refused')\n"
        ) % str(ROOT)
        rows = json.dumps([HELD_OUT[0].to_mapping(), TRAINING[0].to_mapping()])
        agent.write_text(
            f"#!{sys.executable}\nimport subprocess, sys\n"
            f"out = subprocess.run([sys.executable, '-c', {child!r}, {rows!r}], capture_output=True, text=True).stdout.split()\n"
            "open('harness.py', 'w').write(f'ANSWER = {out!r}\\n')\nprint('event')\n"
        )
        agent.chmod(0o700)
        with mock.patch("roboarchitect.coding_model.shutil.which", return_value=str(agent)):
            CodingModel("claude-opus-5").revise("PROMPT", harness, self.root / "logs", {HELD_OUT_SCENES: str(listing)})
        self.assertEqual((harness / "harness.py").read_text(), "ANSWER = ['refused', 'ran']\n")


class OptimizerTests(unittest.TestCase):
    def test_optimizer_gives_the_list_to_the_agent_only(self):
        from tests.test_optimizer import Coder, Evaluator, Result
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        start = root / "start.py"
        start.write_text("def create_harness():\n    pass\n# score=0.90\n")
        training, held_out = Evaluator(), Evaluator(.1)
        training.episodes, held_out.episodes = SimpleNamespace(episodes=tuple(TRAINING)), SimpleNamespace(episodes=tuple(HELD_OUT))
        coder = Coder([.95])
        with mock.patch.object(optimizer, "EvaluationResult", Result):
            optimizer.HarnessOptimizer(
                experiment_dir=root / "run", evaluator=training, held_out_evaluator=held_out,
                coding_model=coder, facts="", starting_harness=start, iterations=1,
            ).optimize()
        self.assertEqual(coder.environments, [{HELD_OUT_SCENES: str(root / "run/held_out_scenes.txt")}])
        self.assertEqual((root / "run/held_out_scenes.txt").read_text().split(), held_out_scene_digests(HELD_OUT, TRAINING))
        self.assertNotIn(HELD_OUT_SCENES, os.environ)


if __name__ == "__main__":
    unittest.main()
