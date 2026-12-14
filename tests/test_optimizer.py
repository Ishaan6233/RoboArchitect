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


def harness_score(harness_file, pattern):
    found = re.findall(pattern + r"=([\d.]+)", Path(harness_file).read_text())
    return float(found[-1]) if found else .5


class Evaluator:
    """Episode i succeeds when i < 100 * score: a revision that differs from its reference plays exactly the
    episodes between the two scores differently, and wins or loses all of them."""
    metric = "m"

    def __init__(self, offset=0., pattern="score", corruption=None):
        self.offset, self.scores, self.pattern, self.corruption = offset, [], pattern, corruption
        self.episodes = SimpleNamespace(episodes=())

    def evaluate(self, harness, folder, reference=None):
        value = harness_score(Path(harness) / "harness.py", self.pattern)
        self.scores.append(value)
        if reference is not None:
            iteration = next(path for path in Path(reference).parents if (path / "harness").is_dir())
            before = harness_score(iteration / "harness" / "harness.py", self.pattern)
            episodes = {}
            for index in range(100):
                revision, recorded = index < round(100 * value), index < round(100 * before)
                episodes[f"e{index}"] = {"branch_step": None if revision == recorded else 3, "revision": [revision], "reference": [recorded]}
            Path(folder).mkdir(parents=True, exist_ok=True)
            (Path(folder) / "paired.json").write_text(json.dumps({"episodes": episodes}))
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
        clean, probe = (lambda value: value if isinstance(value, tuple) else (value, None))(self.scores.pop(0))
        path.write_text(path.read_text() + f"# score={clean}\n" + ("" if probe is None else f"# probe={probe}\n"))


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

    def run_optimizer(self, scores, *, iterations=2, generalize_iterations=0, probes=()):
        self.coder = Coder(scores)
        return optimizer.HarnessOptimizer(
            experiment_dir=self.root / "run", evaluator=self.evaluator,
            held_out_evaluator=self.held_out, coding_model=self.coder,
            facts="", starting_harness=self.start, iterations=iterations,
            generalize_iterations=generalize_iterations, probe_evaluators=probes,
        )

    def test_decision_rules(self):
        better = {"better": True, "worse": False}
        same = {"better": False, "worse": False}
        worse = {"better": False, "worse": True}
        self.assertTrue(optimizer.decision(False, better, same)["accepted"])
        self.assertTrue(optimizer.decision(False, same, better)["accepted"])
        self.assertFalse(optimizer.decision(False, better, worse)["accepted"])
        self.assertFalse(optimizer.decision(False, same, same)["accepted"])
        self.assertTrue(optimizer.decision(True, same, same, [same, same])["accepted"])
        self.assertFalse(optimizer.decision(True, same, same, [worse, same])["accepted"])
        self.assertFalse(optimizer.decision(True, same, worse)["accepted"])

    def test_paired_statistics(self):
        from roboarchitect import paired
        self.assertEqual(paired.sign_flip([1., 1., 1., 1., 1.]), (1 / 32, 1.))
        self.assertEqual(paired.sign_flip([0., 0.]), (1., 1.))
        self.assertAlmostEqual(paired.sign_flip([1., -1.])[0], .75)
        self.assertLess(paired.sign_flip([1.] * 30 + [-1.] * 5)[0], .001)  # sampled above the exact limit
        result = paired.compare({"a": 1., "b": 1., "c": 1., "d": 1.}, 100)
        self.assertEqual((result["better_on"], result["worse_on"], result["change"], result["better"]), (4, 0, .04, True))
        self.assertEqual(paired.summed({"a": 1., "b": -.5}, {"a": -1., "c": 1.}), {"a": 0., "b": -.5, "c": 1.})
        record = {"episodes": {"x": {"branch_step": None, "revision": [True], "reference": [True]},
                               "y": {"branch_step": 7, "revision": [True, False], "reference": [False, False, False]}}}
        self.assertEqual(paired.differences(record, "p/"), {"p/y": .5})

    def test_probe_gain_is_kept_when_clean_ties(self):
        probe = Evaluator(pattern="probe", corruption=SimpleNamespace(name="frozen-40"))
        result = self.run_optimizer([(.90, .80), (.90, .70)], probes=[probe]).optimize()
        self.assertEqual(result["state"]["best"], "iterations/0001")
        decision = json.loads((self.root / "run/iterations/0001/decision.json").read_text())
        self.assertEqual((decision["clean"]["played_differently"], decision["probes"]["better_on"]), (0, 30))
        self.assertTrue(json.loads((self.root / "run/iterations/0002/decision.json").read_text())["probes"]["worse"])

    def test_generalize_drift_is_bounded_since_stage_one(self):
        result = self.run_optimizer([.95, .94, .93, .92, .91], iterations=1, generalize_iterations=4).optimize()
        accepted = [json.loads((self.root / f"run/iterations/{i:04d}/decision.json").read_text())["accepted"] for i in range(1, 6)]
        self.assertEqual(accepted, [True, True, True, False, False])
        self.assertEqual(result["state"]["best"], "iterations/0003")

    def test_original_two_stage_run(self):
        run = self.run_optimizer([.95, .93, .945, .90], generalize_iterations=2)
        result = run.optimize()
        self.assertEqual(self.coder.generalize, [False, False, True, True])
        self.assertEqual(self.coder.parents, [.90, .95, .95, .945])
        self.assertEqual(result["state"]["best"], "iterations/0003")
        stage1 = json.loads((self.root / "run/final/final.json").read_text())["stage1"]
        self.assertEqual(stage1["from"], "iterations/0001")
        self.assertEqual(self.coder.feedback[2]["stage"], "generalize")
        self.assertEqual(self.coder.feedback[2]["rejected_revision_comparison"]["clean"]["worse_on"], 2)
        self.assertNotIn("clean_differences", self.coder.feedback[2]["rejected_revision_comparison"])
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
        self.assertEqual(decision["clean"]["change"], 0.)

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
