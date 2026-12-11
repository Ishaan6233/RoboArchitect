"""Side-by-side videos of one episode: the policy alone (left) and the policy with a harness (right).

Read from two evaluation folders (`<out>/held_out`): each episode's camera video and trace.jsonl. A step is a
harness takeover when the executed action differs from the policy's proposal. `full` plays the whole episode;
`highlight` starts 40 steps before the first takeover and plays the takeover in slow motion.
"""
from __future__ import annotations

import io
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from roboarchitect.records import EpisodeKey

PW, TOP, BOT = 512, 120, 100               # panel size, header and footer heights
GREEN, RED, AMBER, WHITE, GREY = (40, 200, 90), (235, 60, 50), (255, 190, 40), (255, 255, 255), (170, 170, 170)


@lru_cache
def font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def read_frames(video: Path, flip: bool) -> list[np.ndarray]:
    run = lambda *args: subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), *args, "-"], capture_output=True, check=True).stdout
    width, height = Image.open(io.BytesIO(run("-frames:v", "1", "-f", "image2pipe", "-vcodec", "png"))).size
    frames = np.frombuffer(run("-f", "rawvideo", "-pix_fmt", "rgb24"), np.uint8).reshape(-1, height, width, 3)
    return [f[::-1] if flip else f for f in frames]   # LIBERO stores images bottom row first


def read_episode(folder: Path, key: EpisodeKey) -> dict:
    folder = Path(folder) / "evaluation" / "episodes" / key.folder_name()
    flip = key.task_id.startswith("libero")
    frames = read_frames(folder / "camera-main.mp4", flip)
    lines = (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()[1:]
    steps, points = [], []
    for line in lines:
        s = json.loads(line)
        proposal, decisions = None, []
        for e in s.get("events", []):
            r = e.get("result") if isinstance(e.get("result"), dict) else {}
            if e.get("capability") == "vla" and "values" in r:
                proposal = r["values"][0]
            if e.get("type") == "grounding" and "instances" in r:
                h = frames[0].shape[0]
                points = [(i["instance_id"], i["geometry"]["pixel_uv"][0] * PW / h,
                           ((h - 1 - i["geometry"]["pixel_uv"][1]) if flip else i["geometry"]["pixel_uv"][1]) * PW / h)
                          for i in r["instances"] if (i.get("geometry") or {}).get("pixel_uv")]
            if e.get("type") == "decision" and e.get("status") == "triggered" and e.get("detail"):
                decisions.append(e["detail"])
        over = proposal is not None and max(abs(a - b) for a, b in zip(proposal, s["action"]["values"][0])) > 1e-3
        steps.append({"over": over, "decisions": decisions, "points": points, "instruction": s.get("instruction", "")})
    success = json.loads((folder / "episode.json").read_text(encoding="utf-8"))["success"]
    outcome = f"SUCCESS at step {len(frames)}" if success else f"FAILED at step {len(frames)}"
    return {"frames": frames, "steps": steps, "outcome": outcome, "timeline": [s["over"] for s in steps]}


def panel(ep: dict, i: int, title: str, horizon: int, end: bool, log: list[str], target: str | None) -> Image.Image:
    i = min(i, len(ep["frames"]) - 1)
    over = i < len(ep["steps"]) and ep["steps"][i]["over"] and not end
    im = Image.new("RGB", (PW, PW + BOT), (18, 18, 22))
    im.paste(Image.fromarray(ep["frames"][i]).resize((PW, PW)), (0, 0))
    d = ImageDraw.Draw(im)
    for name, x, y in (ep["steps"][i]["points"] if over and target else []):
        if name in target:
            d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=AMBER, width=3)
            d.text((x + 12, y - 9), name, font=font(14), fill=AMBER, stroke_width=2, stroke_fill=(0, 0, 0))
    color, label = (RED, "HARNESS TAKEOVER") if over else (GREEN, "policy in control")
    d.rectangle([0, 0, PW - 1, PW - 1], outline=color, width=6 if over else 3)
    d.rectangle([8, 8, 20 + d.textlength(label, font=font(16, True)), 34], fill=color)
    d.text((14, 11), label, font=font(16, True), fill=WHITE)
    d.text((PW - 130, 11), f"step {i + 1}/{horizon}", font=font(16, True), fill=WHITE, stroke_width=2, stroke_fill=(0, 0, 0))
    for k, o in enumerate(ep["timeline"]):          # red where the harness had control, white tick = now
        d.rectangle([k * PW / horizon, PW - 10, (k + 1) * PW / horizon, PW - 4], fill=RED if o else (60, 60, 66))
    d.rectangle([i * PW / horizon - 1, PW - 14, i * PW / horizon + 1, PW], fill=WHITE)
    if end:
        w = d.textlength(ep["outcome"], font=font(30, True))
        d.rectangle([(PW - w) / 2 - 14, PW / 2 - 26, (PW + w) / 2 + 14, PW / 2 + 26], fill=GREEN if ep["outcome"][0] == "S" else RED)
        d.text(((PW - w) / 2, PW / 2 - 18), ep["outcome"], font=font(30, True), fill=WHITE)
    d.text((12, PW + 8), title, font=font(20, True), fill=WHITE)
    for n, line in enumerate(log[-2:]):
        d.text((12, PW + 38 + 22 * n), line[:60], font=font(15), fill=GREY)
    return im


def render(key: EpisodeKey, baseline: Path, harness: Path, out: Path, highlight: bool) -> Path:
    left, right = read_episode(baseline, key), read_episode(harness, key)
    if highlight and not any(right["timeline"]):
        raise ValueError(f"{key.folder_name()}: the harness never took over")
    n = len(right["frames"])
    t0 = right["timeline"].index(True) if any(right["timeline"]) else n
    t1 = next((i for i in range(t0, n) if not right["timeline"][i]), n)
    fps = 30 if highlight else 20
    # (step, frames written); 20 steps are 1 s, so at 30 fps the takeover +-15 steps plays at 0.5x, the rest at 1.5x
    plan = [(i, 3 if t0 - 15 <= i <= t1 + 15 else 1) for i in range(max(0, t0 - 40), n)] if highlight \
        else [(i, 1) for i in range(max(n, len(left["frames"])))]
    plan.append((n, fps * 3))                        # hold the outcomes
    W, H = 2 * PW + 12, TOP + PW + BOT
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                              stdin=subprocess.PIPE)
    log, action = [], None
    for i, times in plan:
        end = (i, times) == plan[-1]
        if i < n:
            for d in right["steps"][i]["decisions"]:
                log.append(f"[{i + 1}] {d}")
                action = d
        if end:
            caption, color = f"With the harness: {right['outcome'].lower()}. Policy alone: {left['outcome'].lower()}.", WHITE
        elif i < t0:
            caption, color = "The policy is in control; the harness checks each proposed action.", WHITE
        elif i < n and right["steps"][i]["over"]:
            caption, color = f"Harness takeover: {action}", RED
        else:
            caption, color = "The harness handed control back; the policy continues.", GREEN
        canvas = Image.new("RGB", (W, H), (10, 10, 12))
        d = ImageDraw.Draw(canvas)
        d.text((14, 8), f'{key.task_id.split("::")[0]}, {key.scenario_id}: "{right["steps"][0]["instruction"]}"'[:150], font=font(15), fill=GREY)
        words, lines = caption.split(), [""]
        for w in words:                              # wrap the caption to the canvas width
            if d.textlength(f"{lines[-1]} {w}", font=font(24, True)) > W - 28:
                lines.append("")
            lines[-1] = f"{lines[-1]} {w}".strip()
        for k, line in enumerate(lines[:3]):
            d.text((14, 32 + 29 * k), line, font=font(24, True), fill=color)
        canvas.paste(panel(left, i if not end else len(left["frames"]), "policy alone", key.horizon, end, [], None), (0, TOP))
        canvas.paste(panel(right, i, "policy + harness", key.horizon, end, log, action), (PW + 12, TOP))
        ffmpeg.stdin.write(np.asarray(canvas).tobytes() * times)
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError(f"ffmpeg failed writing {out}")
    return out


def wins(harness: Path, baseline: Path) -> list[EpisodeKey]:
    """Episodes the harness succeeded in and the baseline failed, from each folder's result.json."""
    def successes(folder):
        result = json.loads((Path(folder) / "result.json").read_text(encoding="utf-8"))
        return {EpisodeKey.from_mapping(o["key"]): o["metrics"]["success"] for o in result["outcomes"]}
    a, b = successes(harness), successes(baseline)
    return sorted(k for k in a if a[k] and not b.get(k, True))


def render_wins(baseline: Path, harness: Path, out: Path) -> list[Path]:
    """full/ and highlight/ videos of every episode the harness won and the baseline lost."""
    written = []
    for key in wins(harness, baseline):
        for style in ("full", "highlight"):
            try:
                written.append(render(key, baseline, harness, Path(out) / style / f"{key.folder_name()}.mp4", style == "highlight"))
            except ValueError as exc:
                print(f"skipped: {exc}")
    return written
