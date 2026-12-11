"""`python -m roboarchitect experiment <config>`: `evolve`, then `evaluate` the starting, the Stage-1 and the final
harness on each test's held-out episodes, then videos of the episodes the final harness won. Every step resumes
from disk. The config holds `evolve`'s and `evaluate`'s own command-line arguments; see experiments/."""
from __future__ import annotations

import json
from pathlib import Path

from roboarchitect.inputs import CODE_ROOT
from roboarchitect.optimizer import STARTING


def evaluate(parser, test: list[str], evolve, harness: Path, folder: Path) -> None:
    """`evaluate` on the held-out episodes with evolve's GPUs and paths; errored episodes run once more."""
    result = folder / "held_out" / "result.json"
    for attempt in (1, 2):
        if not result.is_file():
            args = parser.parse_args(["evaluate", *test, "--harness", str(harness), "--episodes", "held_out", "--out", str(folder),
                                      "--gpus", ",".join(map(str, evolve.gpus)), "--episodes-per-gpu", str(evolve.episodes_per_gpu),
                                      "--paths", str(evolve.paths)])
            args.handler(args)
        if attempt == 1 and json.loads(result.read_text())["errored_episodes"]:
            # evaluate keeps the complete episodes and replays the errored ones once result.json is gone
            for path in (result, folder / "held_out" / "evaluation" / "result.json"):
                path.replace(path.with_name("result.with_errors.json"))


def run(config: Path) -> None:
    from roboarchitect.__main__ import build_parser
    from roboarchitect.videos import render_wins

    c = json.loads(Path(config).read_text())
    out = Path(c["out"]).resolve()
    if CODE_ROOT in (out, *out.parents):
        raise SystemExit("out must be outside the repository: the coding model can read anything inside it")
    parser = build_parser()
    evolve = parser.parse_args(["evolve", *c["evolve"], "--out", str(out / "evolution")])
    evolve.handler(evolve)              # a finished run returns at once; a larger budget extends it
    final = json.loads((evolve.out / "final" / "final.json").read_text())
    # folders name the iteration, so an extended run never reuses an earlier harness's results
    harnesses = {"starting": evolve.out / STARTING}
    if (final.get("stage1") or {}).get("from", final["from"]) != final["from"]:
        harnesses[f"stage1_{Path(final['stage1']['from']).name}"] = evolve.out / final["stage1"]["from"]
    last = f"final_{Path(final['from']).name}"
    harnesses[last] = evolve.out / "final"
    for name, test in c["tests"].items():
        root = out / "tests" / name
        for label, folder in harnesses.items():
            evaluate(parser, test, evolve, folder / "harness" / "harness.py", root / label)
        videos = root / f"videos_{last}"
        if not videos.is_dir():
            partial = root / f"videos_{last}.partial"
            partial.mkdir(parents=True, exist_ok=True)
            render_wins(root / "starting" / "held_out", root / last / "held_out", partial)
            partial.replace(videos)
