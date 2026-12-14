from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from roboarchitect.coding_model import CodingModel
from roboarchitect.evaluation import PAIRED, REPLAY, EvaluationResult, Evaluator, write_json
from roboarchitect.paired import compare, differences, summed
from roboarchitect.protocol import StrictSchemaError
from roboarchitect.records import HELD_OUT_SCENES, held_out_scene_digests
from roboarchitect.prompt import revision_prompt


HARNESS_FILE = "harness.py"
GENERATED = ("__pycache__",)
STARTING = "iterations/0000"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _harness_files(root: Path) -> dict[str, bytes]:
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise StrictSchemaError(f"a harness folder must not hold a symlink: {path}")
        relative = path.relative_to(root)
        if path.is_file() and not any(part in GENERATED for part in relative.parts) and path.suffix not in {".pyc", ".pyo"}:
            result[relative.as_posix()] = path.read_bytes()
    if set(result) != {HARNESS_FILE}:
        raise StrictSchemaError(f"a harness folder must hold harness.py and nothing else: {sorted(result)}")
    compile(result[HARNESS_FILE].decode("utf-8"), str(root / HARNESS_FILE), "exec")
    return result


def decision(generalize: bool, clean: Mapping[str, Any], probes: Mapping[str, Any], since_stage1: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Master keeps a revision that is better on the clean episodes and not worse on the corrupted-policy probes, or
    better on the probes and not worse on the clean episodes. Generalize keeps one that is worse on neither, against
    the harness it revises and, summed over the revisions kept since Stage 1, against the Stage-1 harness."""
    if generalize:
        accepted = not any(item["worse"] for item in (clean, probes, *since_stage1))
    else:
        accepted = (clean["better"] and not probes["worse"]) or (probes["better"] and not clean["worse"])
    return {"accepted": bool(accepted), "stage": "generalize" if generalize else "master"}


class HarnessOptimizer:
    def __init__(
        self,
        *,
        experiment_dir: Path,
        evaluator: Evaluator,
        held_out_evaluator: Evaluator,
        coding_model: CodingModel,
        facts: str,
        starting_harness: Path,
        iterations: int,
        generalize_iterations: int = 0,
        probe_evaluators: Sequence[Evaluator] = (),
    ) -> None:
        self.experiment_dir = Path(experiment_dir).resolve()
        self.evaluator = evaluator
        self.held_out_evaluator = held_out_evaluator
        self.coding_model = coding_model
        self.facts = facts
        self.starting_harness = Path(starting_harness).resolve()
        self.iterations = iterations
        self.generalize_iterations = generalize_iterations
        self.probe_evaluators = tuple(probe_evaluators)

    @property
    def state_path(self) -> Path:
        return self.experiment_dir / "state.json"

    def _progress(self, message: str) -> None:
        with open(self.experiment_dir / "progress.log", "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}\n")

    def _score_row(self, iteration: int, score: Any, best: Any, accepted: Any, errored: Any, seconds: Any) -> None:
        path = self.experiment_dir / "scores.csv"
        header = not path.exists()
        with open(path, "a", encoding="utf-8") as handle:
            if header:
                handle.write("iteration,score,best_score,accepted,errored_episodes,seconds\n")
            handle.write(f"{iteration},{score},{best},{accepted},{errored},{seconds}\n")

    def _warning(self, result: EvaluationResult) -> str:
        if not result.errored_episodes:
            return ""
        return f"  WARNING: {result.errored_episodes} of {len(result.outcomes)} episodes stopped with an error and count as failures; read evaluation/episodes/*/episode.json for the error text"

    def _write_state(self, state: Mapping[str, Any]) -> None:
        write_json(self.state_path, dict(state))

    def _archive(self, staging: Path, label: str, error: str) -> None:
        if not staging.exists():
            return
        failures = self.experiment_dir / "failures"
        failures.mkdir(exist_ok=True)
        index = 1
        while (failures / f"{label}-{index:04d}").exists():
            index += 1
        target = failures / f"{label}-{index:04d}"
        os.rename(staging, target)
        write_json(target / "failure.json", {"label": label, "error": error, "archived_ns": time.time_ns()})

    def _evaluate(self, evaluator: Evaluator, harness_dir: Path, folder: Path) -> tuple[EvaluationResult, float]:
        started = time.monotonic()
        result = evaluator.evaluate(harness_dir, folder / "evaluation")
        write_json(folder / "result.json", result.to_mapping())
        return result, time.monotonic() - started

    def _evaluations(self, folder: Path) -> list[tuple[Evaluator, Path]]:
        """The clean training evaluation, then one per corrupted-policy probe."""
        return [(self.evaluator, folder / "evaluation")] + [
            (probe, folder / "probes" / probe.corruption.name) for probe in self.probe_evaluators
        ]

    def _evaluate_training(self, harness_dir: Path, folder: Path, reference: Path | None) -> tuple[EvaluationResult, float]:
        """Clean episodes and probes; against `reference`, an earlier iteration's folder, by replaying its recordings."""
        started = time.monotonic()
        results = [
            evaluator.evaluate(harness_dir, output, None if reference is None else reference / output.relative_to(folder))
            for evaluator, output in self._evaluations(folder)
        ]
        write_json(folder / "result.json", results[0].to_mapping())
        return results[0], time.monotonic() - started

    def _comparisons(self, folder: Path) -> tuple[dict[str, float], dict[str, float]]:
        """Per-episode differences from the reference, clean and probes."""
        clean = differences(_load_json(folder / "evaluation" / PAIRED))
        probes: dict[str, float] = {}
        for probe in self.probe_evaluators:
            name = probe.corruption.name
            probes.update(differences(_load_json(folder / "probes" / name / PAIRED), f"{name}/"))
        return clean, probes

    def _drop_recordings(self, folder: Path) -> None:
        """Recordings are kept for the current best harness only: no later revision replays any other."""
        for _, output in self._evaluations(folder):
            shutil.rmtree(output / REPLAY, ignore_errors=True)

    def _decide(self, state: Mapping[str, Any], staging: Path) -> dict[str, Any]:
        clean, probes = self._comparisons(staging)
        counts = (len(self.evaluator.episodes.episodes), sum(len(probe.episodes.episodes) for probe in self.probe_evaluators))
        since_stage1 = []
        if "stage1" in state:
            kept = [
                _load_json(folder / "decision.json")
                for folder in sorted((self.experiment_dir / "iterations").glob("[0-9]*"))
                if int(folder.name) > self.iterations and _load_json(folder / "decision.json")["accepted"]
            ]
            since_stage1 = [
                compare(summed(*(item["clean_differences"] for item in kept), clean), counts[0]),
                compare(summed(*(item["probe_differences"] for item in kept), probes), counts[1]),
            ]
        outcome = decision("stage1" in state, compare(clean, counts[0]), compare(probes, counts[1]), since_stage1)
        return {
            **outcome,
            "clean": compare(clean, counts[0]),
            "probes": compare(probes, counts[1]),
            **({"since_stage1": {"clean": since_stage1[0], "probes": since_stage1[1]}} if since_stage1 else {}),
            "clean_differences": clean,
            "probe_differences": probes,
        }

    def _starting_harness(self) -> dict[str, Any]:
        staging = self.experiment_dir / "iterations" / ".0000-staging"
        if not (staging / "harness" / HARNESS_FILE).is_file():
            shutil.rmtree(staging, ignore_errors=True)
            (staging / "harness").mkdir(parents=True)
            shutil.copyfile(self.starting_harness, staging / "harness" / HARNESS_FILE)
        _harness_files(staging / "harness")
        self._progress("iteration 0000: evaluating the starting harness ...")
        try:
            result, seconds = self._evaluate_training(staging / "harness", staging, None)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            self._archive(staging, "iteration-0000-failed", f"{type(exc).__name__}: {exc}")
            raise
        os.replace(staging, self.experiment_dir / STARTING)
        state = {"next_iteration": 1, "best": STARTING, "finished": False}
        self._write_state(state)
        count = len(result.outcomes)
        self._progress(f"iteration 0000: {result.score.metric}={result.score.value:.4f} ({count} episode{'' if count == 1 else 's'}, {seconds:.0f}s)" + self._warning(result))
        self._score_row(0, f"{result.score.value:.6f}", "", "", result.errored_episodes, f"{seconds:.0f}")
        return state

    def _best_result(self, state: Mapping[str, Any]) -> EvaluationResult:
        return EvaluationResult.load(self.experiment_dir / state["best"] / "result.json")

    def _feedback(self, state: Mapping[str, Any], index: int, staging: Path) -> None:
        best = self.experiment_dir / state["best"]
        previous = self.experiment_dir / "iterations" / f"{index - 1:04d}"
        rejected = index > 1 and previous != best and (previous / "decision.json").is_file()
        best_memory = best / "evaluation" / "memory.json"
        rejected_memory = previous / "evaluation" / "memory.json"
        write_json(
            staging / "feedback.json",
            {
                "iteration": index,
                "stage": "generalize" if "stage1" in state else "master",
                "metric": self.evaluator.metric,
                "current_harness_score": self._best_result(state).score.value,
                "current_harness_recordings": str(best / "evaluation" / "episodes"),
                "current_harness_memory": str(best_memory) if best_memory.is_file() else None,
                "rejected_revision_score": EvaluationResult.load(previous / "result.json").score.value if rejected else None,
                "rejected_revision_recordings": str(previous / "evaluation" / "episodes") if rejected else None,
                "rejected_revision_comparison": {
                    key: value for key, value in _load_json(previous / "decision.json").items() if not key.endswith("_differences")
                } if rejected else None,
                "rejected_revision_memory": str(rejected_memory) if rejected and rejected_memory.is_file() else None,
            },
        )

    def _held_out_scenes(self) -> Path:
        """The list the simulator worker checks while the coding agent runs: digests only, no scene names."""
        path = self.experiment_dir / "held_out_scenes.txt"
        digests = held_out_scene_digests(self.held_out_evaluator.episodes.episodes, self.evaluator.episodes.episodes)
        path.write_text("".join(f"{digest}\n" for digest in digests), encoding="utf-8")
        return path

    def _keep_workspace(self, staging: Path) -> int:
        moved = 0
        for path in sorted((staging / "harness").iterdir()):
            if path.name == HARNESS_FILE:
                continue
            target = staging / "workspace" / path.name
            suffix = 1
            while target.exists():
                suffix += 1
                target = staging / "workspace" / f"{path.name}.{suffix}"
            target.parent.mkdir(exist_ok=True)
            os.rename(path, target)
            moved += 1
        return moved

    def _iteration(self, state: dict[str, Any]) -> dict[str, Any]:
        index = state["next_iteration"]
        staging = self.experiment_dir / "iterations" / f".{index:04d}-staging"
        best = self.experiment_dir / state["best"]
        resuming = (staging / "evaluation").is_dir() and (staging / "harness" / HARNESS_FILE).is_file()
        if staging.exists() and not resuming:
            self._archive(staging, f"iteration-{index:04d}-interrupted", "restarted before its evaluation began")
        try:
            if resuming:
                self._progress(f"iteration {index:04d}: resuming the evaluation of the revised harness ...")
            else:
                (staging / "workspace").mkdir(parents=True)
                shutil.copytree(best / "harness", staging / "harness")
                (staging / "harness" / HARNESS_FILE).chmod(0o600)
                self._feedback(state, index, staging)
                prompt = revision_prompt(self.facts, generalize="stage1" in state)
                (staging / "prompt.txt").write_text(prompt, encoding="utf-8")
                self._progress(f"iteration {index:04d}: the coding model is {'generalizing' if 'stage1' in state else 'revising'} {state['best']} ...")
                try:
                    self.coding_model.revise(prompt, staging / "harness", staging / "coding_model_logs", {HELD_OUT_SCENES: str(self._held_out_scenes())})
                finally:
                    kept = self._keep_workspace(staging)
                self._progress(f"iteration {index:04d}: revised; moved {kept} extra file(s) from the harness folder to workspace/; evaluating ...")
            if _harness_files(staging / "harness") == _harness_files(best / "harness"):
                raise StrictSchemaError("the revision did not change harness.py")
            result, seconds = self._evaluate_training(staging / "harness", staging, best)
            best_score = self._best_result(state).score.value
            outcome = self._decide(state, staging)
            outcome.update(best_score=best_score, revision_score=result.score.value)
            write_json(staging / "decision.json", outcome)
            summary = "; ".join(
                f"{label}: better on {item['better_on']}, worse on {item['worse_on']} of {item['played_differently']} played differently, change {item['change']:+.4f} (p better {item['p_better']:.3f}, p worse {item['p_worse']:.3f})"
                for label, item in (("clean", outcome["clean"]), ("probes", outcome["probes"]))
            )
            self._progress(f"iteration {index:04d}: {result.score.metric}={result.score.value:.4f} vs best {best_score:.4f}; {summary} -> {'accepted' if outcome['accepted'] else 'rejected'} ({seconds:.0f}s)" + self._warning(result))
            self._score_row(
                index, f"{result.score.value:.6f}", f"{best_score:.6f}",
                outcome["accepted"], result.errored_episodes, f"{seconds:.0f}",
            )
            os.replace(staging, self.experiment_dir / "iterations" / f"{index:04d}")
            state = dict(state, next_iteration=index + 1)
            if outcome["accepted"]:
                state["best"] = f"iterations/{index:04d}"
            self._write_state(state)
            self._drop_recordings(best if outcome["accepted"] else self.experiment_dir / "iterations" / f"{index:04d}")
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            self._archive(staging, f"iteration-{index:04d}-failed", f"{type(exc).__name__}: {exc}")
            self._progress(f"iteration {index:04d}: FAILED ({type(exc).__name__}: {exc}); the best harness so far is kept")
            self._score_row(index, "failed", "", "", "", "")
            state = dict(state, next_iteration=index + 1)
        self._write_state(state)
        return state

    def _stage(self, state: dict[str, Any]) -> dict[str, Any]:
        """At the first Stage-2 iteration, fix the Stage-1 best and the score to keep."""
        if state["next_iteration"] <= self.iterations or "stage1" in state:
            return state
        result = self._best_result(state)
        stage1 = {"from": state["best"], "score": result.score.value}
        self._progress(f"stage 2 (generalize): from {stage1['from']} ({result.score.value:.4f}); a revision is kept unless it is worse, on clean episodes or probes, than the harness it revises or than this one")
        return dict(state, stage1=stage1)

    def _resume_state(self) -> dict[str, Any] | None:
        if self.state_path.is_file():
            state = dict(_load_json(self.state_path))
        elif (self.experiment_dir / STARTING / "result.json").is_file():
            state = {"next_iteration": 1, "best": STARTING, "finished": False}
        else:
            return None
        while (self.experiment_dir / "iterations" / f"{state['next_iteration']:04d}" / "decision.json").is_file():
            state = self._stage(state)
            folder = self.experiment_dir / "iterations" / f"{state['next_iteration']:04d}"
            if _load_json(folder / "decision.json")["accepted"]:
                state["best"] = f"iterations/{state['next_iteration']:04d}"
            state["next_iteration"] += 1
        return state

    def _reopen(self, state: dict[str, Any]) -> dict[str, Any]:
        """A finished run given a larger budget continues. Its final and held-out
        results move beside the experiment folder, locked, so the coding agent
        does not come across held-out outcomes while it revises."""
        done = state["next_iteration"] - 1
        archive = self.experiment_dir.parent / f"{self.experiment_dir.name}.after-{done:04d}"
        archive.mkdir(exist_ok=True)
        archive.chmod(0o700)
        for name in ("final", "held_out"):
            if (self.experiment_dir / name).exists():
                os.rename(self.experiment_dir / name, archive / name)
        state = dict(state, finished=False)
        self._write_state(state)
        archive.chmod(0)
        self._progress(f"reopened after iteration {done:04d} for {self.iterations + self.generalize_iterations - done} more; the earlier final and held-out results are in {archive} (mode 000; chmod 700 to read)")
        return state

    def _finish(self, state: dict[str, Any]) -> dict[str, Any]:
        final = self.experiment_dir / "final"
        if not final.exists():
            staging = self.experiment_dir / ".final-staging"
            shutil.rmtree(staging, ignore_errors=True)
            shutil.copytree(self.experiment_dir / state["best"] / "harness", staging / "harness")
            write_json(staging / "final.json", {"from": state["best"], "stage1": state.get("stage1"), "finished_ns": time.time_ns()})
            os.replace(staging, final)
            self._progress(f"final harness: {state['best']}")
        state = dict(state, finished=True)
        self._write_state(state)
        return state

    def _held_out(self, state: Mapping[str, Any]) -> dict[str, Any]:
        root = self.experiment_dir / "held_out"
        if (root / "comparison.json").is_file():
            return _load_json(root / "comparison.json")
        stage1 = state.get("stage1")
        self._progress("held-out: evaluating the starting harness" + (", the Stage-1 harness" if stage1 else "") + " and the final harness ...")
        starting, _ = self._evaluate(self.held_out_evaluator, self.experiment_dir / STARTING / "harness", root / "starting")
        final, _ = self._evaluate(self.held_out_evaluator, self.experiment_dir / "final" / "harness", root / "final")
        comparison = {
            "metric": starting.score.metric,
            "starting_harness": starting.score.value,
            "final_harness": final.score.value,
            "change": final.score.value - starting.score.value,
        }
        message = f"held-out: starting harness {starting.score.value:.4f} vs final harness {final.score.value:.4f}"
        if stage1:
            same = stage1["from"] == state["best"]
            stage1_score = final.score.value if same else self._evaluate(self.held_out_evaluator, self.experiment_dir / stage1["from"] / "harness", root / "stage1")[0].score.value
            comparison.update(stage1_harness=stage1_score, generalize_change=final.score.value - stage1_score)
            message += f" (Stage-1 harness {stage1_score:.4f}{', the same harness' if same else ''})"
        write_json(root / "comparison.json", comparison)
        self._progress(message + self._warning(starting) + self._warning(final))
        return comparison

    def optimize(self) -> dict[str, Any]:
        (self.experiment_dir / "iterations").mkdir(parents=True, exist_ok=True)
        state = self._resume_state() or self._starting_harness()
        if state["finished"] and state["next_iteration"] <= self.iterations + self.generalize_iterations:
            state = self._reopen(state)
        while not state["finished"] and state["next_iteration"] <= self.iterations + self.generalize_iterations:
            state = self._iteration(self._stage(state))
        state = self._finish(state)
        return {"state": state, "held_out": self._held_out(state)}
