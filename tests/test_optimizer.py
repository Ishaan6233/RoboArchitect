"""Regression coverage for the generalization stage restored from c6b7bf2."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import roboarchitect.optimizer as optimizer


class Result:
    def __init__(self, value):
        self.score = SimpleNamespace(value=value, metric="m")
        self.outcomes, self.errored_episodes = [0] * 500, 0

    def to_mapping(self):
        return {"value": self.score.value}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text())["value"])


class Evaluator:
    metric = "m"

    def __init__(self, offset=0.):
        self.offset, self.scores = offset, []
        self.episodes = SimpleNamespace(episodes=())

    def evaluate(self, harness, folder):
        value = float(re.findall(r"score=([\d.]+)", (Path(harness) / "harness.py").read_text())[-1])
        self.scores.append(value)
        return Result(value - self.offset)


class Coder:
    def __init__(self, scores):
        self.scores, self.generalize, self.parents, self.feedback, self.environments = list(scores), [], [], [], []

    def revise(self, prompt, harness, logs, environment=None):
        self.environments.append(environment)
        self.generalize.append("## What to aim at: generalize" in prompt)
        self.feedback.append(json.loads((harness.parent / "feedback.json").read_text()))
        path = harness / "harness.py"
        self.parents.append(float(re.findall(r"score=([\d.]+)", path.read_text())[-1]))
        path.write_text(path.read_text() + f"# score={self.scores.pop(0)}\n")


class GeneralizeStageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.start = self.root / "start.py"
        self.start.write_text("def create_harness():\n    pass\n# score=0.90\n")
        self.evaluator, self.held_out = Evaluator(), Evaluator(.1)
        patcher = mock.patch.object(optimizer, "EvaluationResult", Result)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_optimizer(self, scores, *, iterations=2, generalize_iterations=0):
        self.coder = Coder(scores)
        return optimizer.HarnessOptimizer(
            experiment_dir=self.root / "run", evaluator=self.evaluator,
            held_out_evaluator=self.held_out, coding_model=self.coder,
            facts="", starting_harness=self.start, iterations=iterations,
            generalize_iterations=generalize_iterations,
        )

    def test_original_decision_and_score_floor(self):
        self.assertTrue(optimizer.decision(.95, .94, .94)["accepted"])
        self.assertFalse(optimizer.decision(.95, .939, .94)["accepted"])
        self.assertFalse(optimizer.decision(.95, .95)["accepted"])
        result = SimpleNamespace(score=SimpleNamespace(value=.9), outcomes=[0] * 100)
        self.assertAlmostEqual(optimizer.score_to_keep(result), .9 - .03)
        result.score.value = 1.
        self.assertEqual(optimizer.score_to_keep(result), 1.)

    def test_original_two_stage_run(self):
        run = self.run_optimizer([.95, .93, .945, .90], generalize_iterations=2)
        result = run.optimize()
        self.assertEqual(self.coder.generalize, [False, False, True, True])
        self.assertEqual(self.coder.parents, [.90, .95, .95, .945])
        self.assertEqual(result["state"]["best"], "iterations/0003")
        stage1 = json.loads((self.root / "run/final/final.json").read_text())["stage1"]
        self.assertEqual(stage1["from"], "iterations/0001")
        self.assertEqual(self.coder.feedback[2]["stage"], "generalize")
        self.assertEqual(self.coder.feedback[2]["score_to_keep"], stage1["score_to_keep"])
        self.assertEqual(self.coder.feedback[3]["score_to_keep"], stage1["score_to_keep"])
        self.assertAlmostEqual(result["held_out"]["stage1_harness"], .85)
        self.assertAlmostEqual(result["held_out"]["final_harness"], .845)
        self.assertAlmostEqual(result["held_out"]["generalize_change"], -.005)

    def test_default_remains_strict_stage_one(self):
        result = self.run_optimizer([.95, .95]).optimize()
        self.assertEqual(self.coder.generalize, [False, False])
        self.assertEqual(result["state"]["best"], "iterations/0001")
        self.assertNotIn("stage1", result["state"])
        self.assertNotIn("stage1_harness", result["held_out"])

    def test_equal_score_generalize_revision_is_kept(self):
        result = self.run_optimizer([.95, .95], iterations=1, generalize_iterations=1).optimize()
        self.assertEqual(result["state"]["best"], "iterations/0002")
        decision = json.loads((self.root / "run/iterations/0002/decision.json").read_text())
        self.assertEqual(decision["stage"], "generalize")
        self.assertEqual(decision["change"], 0.)

    def test_rejected_generalization_preserves_stage_one(self):
        result = self.run_optimizer([.95, .90], iterations=1, generalize_iterations=1).optimize()
        self.assertEqual(result["state"]["best"], "iterations/0001")
        self.assertEqual(result["held_out"]["stage1_harness"], result["held_out"]["final_harness"])
        self.assertEqual(len(self.held_out.scores), 2)

    def test_resume_after_decision_preserves_stage_and_floor(self):
        run = self.run_optimizer([.95, .93, .945, .90], generalize_iterations=2)
        write_state = run._write_state

        def interrupt(state):
            if state["next_iteration"] == 4:
                raise KeyboardInterrupt
            write_state(state)

        with mock.patch.object(run, "_write_state", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                run.optimize()
        self.assertEqual(self.held_out.scores, [])
        result = run.optimize()
        self.assertEqual(self.coder.generalize, [False, False, True, True])
        self.assertEqual(self.coder.parents[-1], .945)
        self.assertEqual(result["state"]["stage1"]["from"], "iterations/0001")
        self.assertEqual(result["state"]["best"], "iterations/0003")
        self.assertAlmostEqual(result["held_out"]["final_harness"], .845)


    def test_finished_run_extends_with_larger_budget(self):
        first = self.run_optimizer([.95, .95], iterations=1, generalize_iterations=1).optimize()
        run = self.run_optimizer([.96], iterations=1, generalize_iterations=2)
        held_out = self.root / "run/held_out"
        revise = self.coder.revise
        self.coder.revise = lambda *a: (self.assertFalse(held_out.exists()), revise(*a))
        result = run.optimize()
        self.assertEqual(self.coder.generalize, [True])
        self.assertEqual(self.coder.parents, [.95])
        self.assertEqual(result["state"]["best"], "iterations/0003")
        self.assertEqual(result["state"]["stage1"], first["state"]["stage1"])
        archive = self.root / "run.after-0002"
        self.assertEqual(archive.stat().st_mode & 0o777, 0)
        archive.chmod(0o700)
        self.assertEqual(json.loads((archive / "final/final.json").read_text())["from"], "iterations/0002")
        self.assertTrue((archive / "held_out/comparison.json").is_file())
        self.assertAlmostEqual(result["held_out"]["final_harness"], .86)
        self.assertEqual(self.run_optimizer([], iterations=1, generalize_iterations=2).optimize()["state"]["best"], "iterations/0003")


if __name__ == "__main__":
    unittest.main()
