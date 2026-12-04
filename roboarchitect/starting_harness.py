"""Starting harness: the code finds the objects and moves the hand near the right
one; the policy only does the short grasp or place from there.

The framework this harness follows (and every revision must keep):

(a) Ground. The objects the instruction names, and their destinations, are found
    in 3D from the cameras and depth alone (pointing + segmentation + depth),
    never from where the policy goes, and found again before each move.
(b) Guide, then check. For each object, in the instruction's order:
      approach  -- the harness moves the open hand above the named object;
      grasp     -- the policy grasps from there. Its proposals are suggestions:
                   several whole plans are sampled (tools.vla_propose), rolled
                   forward to where the fingers would close, and judged
                   (state_checks.proposals_decision: pass / adopt / steer). If
                   every proposal heads elsewhere, the hand leaves the named
                   objects, or no grasp comes in time, the harness grasps by
                   script (descend, close, lift);
      transport -- once the grasp check says the object is held, the harness
                   carries it above its destination;
      place     -- the policy places it from there, on the same leash (else the
                   harness lowers and releases it by script).
    Things operated in place (a stove to turn on) are left to the policy.
(c) Check outcomes, and close the loop. The grasp check (touch + three looks)
    and the goal check (object on/in its destination) run on every grasp and
    release. A placement the goal check calls wrong (right object, wrong
    destination) is corrected: the object is approached, grasped and carried
    again. A verified placement marks the object done.

Anything this harness cannot measure answers UNKNOWN, and UNKNOWN never acts:
on a setup without depth, without a delta-position action layout, or when a
check fails, it passes the policy's action through unchanged.
"""

from __future__ import annotations

import json
import re
from collections import deque
from types import SimpleNamespace

import numpy as np
from PIL import Image

from roboarchitect.harness import StepRequest, Tools, VLARequest
from roboarchitect.harness.api import DetectionRequest, GraspRequest, ProposalRequest, SegmentationRequest, VisionRequest
from roboarchitect.harness.geometry import has_3d
from roboarchitect.harness.motion import make_controller
from roboarchitect.harness.state_checks import (MIN_GRIPPER_RISE, UNKNOWN, YES, DropDetector, MotionGain,
                                                finger_gap, fingers_on_object, gripper_mask, hybrid_grasp_check,
                                                identity_check, measure, proposal_check, proposals_decision,
                                                relation_check, rollout)
from roboarchitect.protocol import ActionChunk


HARNESS_CONFIG = {
    "required_capabilities": ("vla", "vision", "detection", "segmentation"),
    "optional_capabilities": ("grasp",),
}

# The reported end-effector rotation is the hand body's; the grip frame (fingers
# open along x, z towards the fingertips) is that rotated -90 degrees about z.
GRIP_FROM_EEF = np.array(((0., 1., 0.), (-1., 0., 0.), (0., 0., 1.)))

# --- guidance (b)
ABOVE = .08             # approach: hover this far above the object's top, then hand back
PLACE_ABOVE = .06       # transport: hover with the carried object's bottom this far above the destination's top
TRAVEL_CLEAR = .10      # ... and travel with it at least this far above
RELEASE_HEIGHT = .02    # scripted place: release with the object's bottom this far above the destination's top
TALL = .15              # a destination taller than this (a microwave, a cabinet) is not reached from above
LEASH = .05             # the policy may take the hand this far outside the named objects' (destination's) footprint
GRASP_BUDGET = 60       # steps the policy has to close on the object after the approach
PLACE_BUDGET = 60       # ... and to release over the destination after the transport
MAX_APPROACHES = 3      # per object instance, corrections included
MAX_CORRECTIONS = 1     # per object: carries again after a release on the wrong destination
FIXTURE_LIMIT = 200     # steps a thing operated in place waits for the policy's release before moving on
UNPLACED = .06          # an instance this far (xy) from every placement of its noun is still to move
HANG = .04              # carried object's bottom below the hand when it was not measured
SAMPLES = 4             # proposals sampled per check
CHECK_EVERY = 10        # steps between proposal checks while grasping
ADOPT_STEPS = 10        # steps of an adopted proposal run before the policy plans again

# --- scripted moves
REACHED = .015          # a scripted move has arrived within this distance
MOVE_STEP = .02         # metres per step for scripted moves
MOVE_LIMIT = 60         # steps a scripted move may take
CLOSE_STEPS = 15        # steps holding the close command
LIFT = .10              # lift after a scripted grasp
HAND_TO_TIPS = .1034    # Panda: hand base to the point between the fingertips, along the approach

# --- outcome checks (c)
SETTLE_GAP = .0005      # finger gap change per step under which the fingers have stopped
SETTLE_LIMIT = 20       # ... or this many steps after the close command
LOOK_BACK = 10          # the "before" look: this many steps before the close command
LIFT_CHECK = .08        # check the grasp once the hand has risen this far
LIFT_WINDOW = 80        # ... within this many steps of the fingers settling
GOAL_LOOKS = (27, 33)   # steps after the release command for the two goal looks
OPEN_GAP = .025         # fingers at least this far apart: open
UPSCALE = 3             # pointing image upscale
BUFFER = LIFT_WINDOW + SETTLE_LIMIT + LOOK_BACK + 10


def _parse_points(text: str, width: int, height: int) -> list:
    """Molmo2's normalized point protocol -> pixel points (upright image)."""
    result = []
    for coordinates in re.finditer(r'<(?:points|tracks).*? coords="([0-9\t:;, .]+)"/?>', text):
        for frame in re.finditer(r"(?:^|\t|:|,|;)([0-9.]+) ([0-9. ]+)", coordinates.group(1)):
            if float(frame.group(1)) != 1.0:
                continue
            for point in re.finditer(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})", frame.group(2)):
                x, y = float(point.group(2)) * width / 1000., float(point.group(3)) * height / 1000.
                if 0 <= x <= width and 0 <= y <= height:
                    result.append((x, y))
    return result


def _bottom_up(camera) -> bool:
    return getattr(camera, "optical_convention", None) == "opengl_rub"


def _upright(camera) -> np.ndarray:
    return np.ascontiguousarray(camera.rgb[::-1] if _bottom_up(camera) else camera.rgb)


def _to_raw(camera, mask: np.ndarray) -> np.ndarray:
    """An upright-image mask in the camera's own row order (the depth layout)."""
    return mask[::-1] if _bottom_up(camera) else mask


def _raw_row(camera, height: int, y: float) -> int:
    return int(np.clip(height - 1 - y if _bottom_up(camera) else y, 0, height - 1))


def _project(camera, points: np.ndarray) -> np.ndarray:
    """World points -> raw-layout pixels (u, v)."""
    T = np.linalg.inv(camera.camera_to_world)
    local = points @ T[:3, :3].T + T[:3, 3]
    d = -local[:, 2] if _bottom_up(camera) else local[:, 2]
    ok = d > 1e-6
    u = local[ok, 0] / d[ok] * camera.intrinsics[0, 0] + camera.intrinsics[0, 2]
    v = local[ok, 1] / d[ok] * camera.intrinsics[1, 1] + camera.intrinsics[1, 2]
    return np.c_[u, v]


class Snapshot:
    """One step's scene-camera RGB-D, grip pose and finger gap; masks the gripper lazily."""

    def __init__(self, step, camera, grip, gap, closed_cmd):
        self.step, self.grip, self.gap, self.closed_cmd = step, grip, gap, closed_cmd
        self._camera, self._view = camera, None

    @property
    def view(self):
        if self._view is None:
            c = self._camera
            self._view = SimpleNamespace(rgb=c.rgb, depth_m=np.asarray(c.depth_m, np.float64), depth_valid=c.depth_valid,
                                         intrinsics=c.intrinsics, camera_to_world=c.camera_to_world,
                                         optical_convention=c.optical_convention, frame_id=c.frame_id)
            self._view.robot_mask = gripper_mask(self._view, self.grip, self.gap)
        return self._view

    @property
    def hand(self) -> np.ndarray:
        return self.grip[:3, 3]


class GroundedPolicy:
    def __init__(self) -> None:
        self._clear()

    def _clear(self) -> None:
        self._last_step = None
        self._buffer: deque = deque(maxlen=BUFFER)
        self._controller = None
        self._camera = None             # the scene camera's name
        self._gain = MotionGain()
        self._objects = []              # [{"object", "destination", "relation", "count"}] to pick and move
        self._fixtures = []             # names of things operated in place
        self._order = []                # [("object" | "fixture", name)] in the instruction's order
        self._rest = {}                 # noun -> [ObjectState] at the episode start
        self._seen = {}                 # noun -> [ObjectState] where it was last released off its goal
        self._fixture_states = []       # [ObjectState]
        self._done = []                 # nouns verified at their goal (once per instance)
        self._finished = []             # nouns no longer moved: verified, unverified or given up (once per instance)
        self._placed = {}               # noun -> [hand position at each release that finished an instance]
        self._fixtures_done = []
        self._fixture_since = None
        self._approaches = {}           # noun -> approaches made
        self._corrections = {}          # noun -> carries again after a wrong release
        self._target = None             # {"noun", "state", "mask", "since", "scripted"}: the object being grasped
        self._next_check = 0
        self._adopt = None              # {"plan": [n, d], "index": int}
        self._script = None             # {"what", "noun", "phases": [...], "steps"}
        self._refresh = True
        self._watch = None              # a grasp being followed
        self._carry = None              # {"noun", "drop", "hang", "guided", "dest", "since", "scripted"}
        self._goal = None               # pending goal looks
        self._prev_closed = False
        self._disabled = None           # reason the framework is off, or None

    def reset(self, session_id: str) -> None:
        self._clear()

    # ------------------------------------------------------------ observation

    @staticmethod
    def _robot(observation):
        pose = gripper = None
        for item in observation.proprioception.vectors:
            if item.spec.quantity == "end_effector_pose":
                pose = np.asarray(item.values, np.float64)
            elif item.spec.quantity == "gripper_position":
                gripper = np.asarray(item.values, np.float64)
        if pose is None or gripper is None or pose.shape != (7,):
            raise ValueError("needs an xyz+quaternion end-effector pose and finger positions")
        grip = np.eye(4)
        x, y, z, w = pose[3:7] / np.linalg.norm(pose[3:7])
        R = np.array(((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
                      (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
                      (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))))
        grip[:3, :3] = R @ GRIP_FROM_EEF
        grip[:3, 3] = pose[:3]
        return grip, finger_gap(gripper)

    def _closed(self, values) -> bool:
        value = float(np.asarray(values).reshape(-1)[self._controller.gripper_index])
        if self._controller.spec.gripper_convention in ("closed_positive", "binary_closed_one"):
            return value > 0
        return value < 0

    # ------------------------------------------------------------- perception

    def _detect(self, tools, view, query, top=6):
        h, w = view.rgb.shape[:2]
        found = []
        for item in sorted(tools.detect(DetectionRequest(_upright(view), query)).detections, key=lambda d: -d.score)[:top]:
            x0, y0, x1, y1 = np.clip(item.box_xyxy, 0, [w, h, w, h])
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            result = tools.segment(SegmentationRequest(_upright(view), boxes_xyxy=((float(x0), float(y0), float(x1), float(y1)),)))
            if result.masks.shape != (1, h, w) or result.scores[0] < .5:
                continue
            mask = _to_raw(view, result.masks[0]) & ~view.robot_mask
            state = measure({"main": view}, {"main": mask}, {"main": view.robot_mask})
            if state is not None and np.ptp(state.points, axis=0).max() <= .4:
                found.append((state, mask))
        return found

    def _locate(self, tools, view, noun, instruction, phrase=None, with_masks=False):
        """The pointer points to `noun` (with the task as context); each point's object
        is the detector candidate whose mask holds it, else the segmenter segments the point."""
        h, w = view.rgb.shape[:2]
        prompt = phrase or (f"For the robot task: {instruction}. Point to the {noun}. "
                            f"Use the task context to distinguish it from similar-looking objects.")
        image = np.asarray(Image.fromarray(_upright(view)).resize((w * UPSCALE, h * UPSCALE), Image.LANCZOS))
        text = tools.vision(VisionRequest(prompt, {"main": image}, max_tokens=256)).text
        points = _parse_points(text, w, h)[:3]
        candidates, found, masks = None, [], []
        for x, y in points:
            rx, ry = int(np.clip(x, 0, w - 1)), _raw_row(view, h, y)
            if view.robot_mask[ry, rx]:
                continue
            if candidates is None:
                candidates = self._detect(tools, view, noun)
            hit = next((c for c in candidates if c[1][ry, rx]), None)
            state, mask = hit if hit is not None else (None, None)
            if state is None:
                result = tools.segment(SegmentationRequest(image=_upright(view), points_xy=((float(x), float(y)),), labels=(1,)))
                if result.masks.shape != (1, h, w) or result.scores[0] < .5:
                    continue
                mask = _to_raw(view, result.masks[0]) & ~view.robot_mask
                state = measure({"main": view}, {"main": mask}, {"main": view.robot_mask})
                if state is None or np.ptp(state.points, axis=0).max() > .4:
                    continue
            if not any(np.linalg.norm(state.center - f.center) < .03 for f in found):
                found.append(state)
                masks.append(mask)
        points = [(round(x), round(y)) for x, y in points]
        return (found, points, masks) if with_masks else (found, points)

    def _released_object(self, tools, view, point):
        """The object just below where the hand opened: the segmenter segments the projected point."""
        h, w = view.rgb.shape[:2]
        uv = _project(view, np.asarray(point, float)[None])
        if not len(uv):
            return None
        u, v = float(uv[0, 0]), float(uv[0, 1])
        rx, ry = int(round(u)), int(round(v))
        if not (0 <= rx < w and 0 <= ry < h) or view.robot_mask[ry, rx]:
            return None
        y = h - 1 - v if _bottom_up(view) else v
        result = tools.segment(SegmentationRequest(image=_upright(view), points_xy=((u, y),), labels=(1,)))
        if result.masks.shape != (1, h, w) or result.scores[0] < .5:
            return None
        mask = _to_raw(view, result.masks[0]) & ~view.robot_mask
        state = measure({"main": view}, {"main": mask}, {"main": view.robot_mask})
        return state if state is not None and np.ptp(state.points, axis=0).max() <= .3 else None

    # ------------------------------------------------------------------ (a) ground

    def _read_instruction(self, tools, instruction, image):
        prompt = (
            f'A robot arm must carry out this instruction: "{instruction}".\n'
            "List each object the instruction names that the robot must pick up, move, open, close or turn, "
            "in the order the instruction names them. For each give:\n"
            '  "object": its name exactly as written in the instruction, singular;\n'
            '  "destination": where it goes, as written in the instruction, or "" if it is not carried anywhere;\n'
            '  "relation": "in" or "on" if the object goes in or on the destination, otherwise "other".\n'
            "Answer with only a JSON list."
        )
        text = tools.vision(VisionRequest(prompt, {"main": image}, max_tokens=512)).text
        match = re.search(r"\[.*\]", text, re.S)
        try:
            items = json.loads(match.group(0)) if match else []
        except ValueError:
            items = []
        lowered = instruction.lower()
        objects, fixtures, order = [], [], []
        for item in (x for x in items if isinstance(x, dict)):
            name = str(item.get("object", "")).strip().lower()
            if not name or name not in lowered:
                continue
            destination = str(item.get("destination", "")).strip().lower()
            relation = str(item.get("relation", "other")).lower()
            if not destination or name in destination or destination in name:
                # Operated in place (a stove to turn on, a drawer to close): a fixture.
                if name not in fixtures:
                    fixtures.append(name)
                    order.append(("fixture", name))
                continue
            if any(name == o["object"] for o in objects):
                continue
            plural = re.search(rf"\b(both|two) (the )?{re.escape(name)}e?s\b", lowered)
            objects.append({"object": name, "destination": destination, "count": 2 if plural else 1,
                            "relation": relation if relation in ("in", "on") else "other"})
            order.append(("object", name))
        return objects, fixtures, order, text

    def _ground(self, tools, instruction, snap):
        objects, fixtures, self._order, raw = self._read_instruction(tools, instruction, _upright(snap.view))
        self._objects, self._fixtures = objects, fixtures
        for item in objects:
            noun = item["object"]
            self._rest[noun], _ = self._locate(tools, snap.view, noun, instruction)
        for noun in fixtures:
            found, _ = self._locate(tools, snap.view, noun, instruction)
            self._fixture_states += found
        self._log(tools, "ground", "named objects found in 3D", result={
            "objects": objects, "fixtures": fixtures, "raw": raw[:800],
            "found": {noun: [s.center.round(3).tolist() for s in states] for noun, states in self._rest.items()},
            "fixtures_found": len(self._fixture_states)})

    def _nouns(self):
        return [item["object"] for item in self._objects]

    def _remaining(self):
        return [n for n in self._nouns() if self._finished.count(n) < self._item(n)["count"]]

    def _item(self, noun):
        return next(item for item in self._objects if item["object"] == noun)

    def _current(self):
        """The first subgoal, in the instruction's order, that is not finished."""
        remaining = self._remaining()
        for kind, name in self._order:
            if (kind == "fixture" and name not in self._fixtures_done) or (kind == "object" and name in remaining):
                return kind, name
        return None

    def _finish(self, tools, noun, why, hand=None):
        self._finished.append(noun)
        if hand is not None:
            self._placed.setdefault(noun, []).append(np.asarray(hand, float).copy())
        self._target = None
        self._log(tools, "finished", f"{noun}: {why}")

    def _unplaced(self, noun, state) -> bool:
        return all(np.linalg.norm(state.center[:2] - p[:2]) > UNPLACED for p in self._placed.get(noun, []))

    def _destination(self, tools, view, instruction, noun):
        """The named object's destination, found again now."""
        item = self._item(noun)
        destination = item["destination"] or "destination"
        head = destination.split(" of ")[0].split()[-1]
        phrase = f"For the robot task: {instruction}. Point to the {destination} where the {noun} should be put."
        found, _ = self._locate(tools, view, head, instruction, phrase=phrase)
        return found[0] if found else None

    # ------------------------------------------------------------------ logging

    @staticmethod
    def _log(tools, kind, detail, result=None):
        """Record a check or action; a recording problem must never stop the checks."""
        status = {"adopt": "triggered", "steer": "triggered", "approach": "triggered", "transport": "triggered",
                  "place": "triggered", "correct": "triggered", "error": "optional_error"}.get(kind, "ok")
        try:
            tools.record("framework_" + kind, status, detail, result=result)
        except Exception as error:
            try:
                tools.record("framework_" + kind, status, f"{detail} (result not recorded: {error})")
            except Exception:
                pass

    # ------------------------------------------------------------------ step

    def act(self, request: StepRequest, tools: Tools) -> ActionChunk:
        observation = request.observation
        step = observation.step_index
        if self._last_step is None or step <= self._last_step:
            self._clear()
        self._last_step = step
        chunk = tools.vla(VLARequest(request_id=request.request_id, session_id=request.session_id,
                                     observation=observation, instruction=observation.instruction, context=(),
                                     refresh=self._refresh or step == 0))
        self._refresh = False
        if chunk.horizon != 1 or chunk.execution_count != 1:
            raise RuntimeError("the policy must return exactly one action per step")
        if step == 0:
            self._disabled = self._unsupported(request, tools)
            if self._disabled:
                self._log(tools, "off", self._disabled)
        if self._disabled:
            return chunk
        try:
            return self._step(request, tools, chunk)
        except Exception as error:  # a check must never end an episode
            self._disabled = f"{type(error).__name__}: {error}"
            self._script = self._adopt = None
            self._refresh = True
            self._log(tools, "error", f"framework off after {self._disabled}")
            return chunk

    def _unsupported(self, request, tools) -> str | None:
        controller = make_controller(request.action_spec)
        if controller is None or not controller.is_delta or controller.gripper_index is None:
            return "the action layout is not a delta end-effector layout with a gripper"
        cameras = request.observation.cameras
        name = "main" if "main" in cameras else next((n for n, c in cameras.items() if has_3d(c)), None)
        if name is None or not has_3d(cameras[name]):
            return "no calibrated depth camera"
        for capability in ("vision", "detection", "segmentation"):
            if not tools.has(capability):
                return f"{capability} is not available"
        self._controller, self._camera = controller, name
        return None

    def _wrap(self, request, values):
        return ActionChunk(request_id=request.request_id, session_id=request.session_id,
                           start_step=request.observation.step_index, spec=request.action_spec,
                           values=np.asarray(values, np.float32).reshape(1, -1), execution_count=1)

    def _step(self, request, tools, chunk):
        observation = request.observation
        step = observation.step_index
        grip, gap = self._robot(observation)
        snap = Snapshot(step, observation.cameras[self._camera], grip, gap, self._closed(chunk.values[0]))
        self._buffer.append(snap)
        if step == 0:
            self._ground(tools, observation.instruction, snap)

        values = None
        if self._script is None and self._adopt is None:
            self._guide(request, tools, snap)
        if self._script is not None:
            values = self._script_step(tools, observation, snap)
        if values is None and self._adopt is not None:
            values = self._adopt_step()
        executed = chunk.values[0] if values is None else np.asarray(values, np.float32)

        self._gain.update(snap.hand, executed)
        closed_cmd = self._closed(executed)
        self._follow(tools, observation, snap, closed_cmd)
        self._prev_closed = closed_cmd
        return chunk if values is None else self._wrap(request, executed)

    # ------------------------------------------------------------------ (b) guide

    def _guide(self, request, tools, snap):
        """Whether the harness moves the hand this step: it may start a script or adopt a plan."""
        if self._watch is not None or self._goal is not None:
            return                      # a grasp or a release is being judged
        if self._carry is not None:
            return self._guide_place(tools, request.observation, snap)
        if self._prev_closed or snap.gap < OPEN_GAP:
            return                      # closed on nothing it is known to hold: the policy opens it
        current = self._current()
        if current is None:
            return
        kind, name = current
        if kind == "fixture":           # operated in place: the policy's; done at its release (in _follow)
            self._fixture_since = snap.step if self._fixture_since is None else self._fixture_since
            if snap.step - self._fixture_since >= FIXTURE_LIMIT:
                self._fixtures_done.append(name)
                self._fixture_since = None
                self._log(tools, "finished", f"{name}: no release within {FIXTURE_LIMIT} steps, moving on")
            return
        target = self._target
        if target is None or target["noun"] != name:
            return self._approach(tools, request.observation, snap, name)
        if target["since"] is None:     # the approach has just handed back
            target["since"] = snap.step
            self._next_check = snap.step + CHECK_EVERY
        if target["closed"]:            # a grasp closed and opened again without holding the object
            if target["scripted"]:      # the script missed too: find it again and start over
                self._target = None
                return self._approach(tools, request.observation, snap, name)
            return self._scripted_grasp(tools, snap, "the policy's grasp missed")
        if target["scripted"]:
            return
        near = [target["state"]] + [s for n in self._remaining() for s in self._rest.get(n, [])]
        if not self._over(snap.hand, near):
            return self._scripted_grasp(tools, snap, "the hand left the named objects")
        if snap.step - target["since"] > GRASP_BUDGET:
            return self._scripted_grasp(tools, snap, f"no grasp within {GRASP_BUDGET} steps")
        if snap.step >= self._next_check:
            self._check_proposals(request, tools, snap)

    @staticmethod
    def _over(hand, states) -> bool:
        """The hand is over (within LEASH of the footprint of) one of `states`."""
        return any(np.all(hand[:2] >= s.low - LEASH) and np.all(hand[:2] <= s.high + LEASH) for s in states)

    @staticmethod
    def _centre(state) -> np.ndarray:
        return np.r_[(state.low + state.high) / 2, state.center[2]]

    def _approach(self, tools, observation, snap, noun):
        """Move the open hand above the named object, found again now."""
        item = self._item(noun)
        made = self._approaches.get(noun, 0)
        if made >= MAX_APPROACHES * item["count"]:
            return self._finish(tools, noun, f"given up after {made} approaches")
        self._approaches[noun] = made + 1
        found, _, masks = self._locate(tools, snap.view, noun, observation.instruction, with_masks=True)
        options = [(s, m) for s, m in zip(found, masks) if self._unplaced(noun, s)]
        options = options or [(s, None) for s in self._seen.get(noun, []) + self._rest.get(noun, [])
                               if self._unplaced(noun, s)]
        if not options:
            return self._finish(tools, noun, "not found")
        state, mask = options[0]
        if item["relation"] in ("in", "on"):
            # Already where it goes (the policy put it there unseen): nothing to move.
            dest = self._destination(tools, snap.view, observation.instruction, noun)
            if relation_check(state, dest, item["relation"]).yes:
                self._done.append(noun)
                return self._finish(tools, noun, "already at its destination", hand=self._centre(state))
        hover = np.r_[self._centre(state)[:2], state.top + ABOVE]
        travel = max(snap.hand[2], hover[2])
        self._script = {"what": "approach", "noun": noun, "steps": 0, "phases": [
            {"kind": "move", "target": np.r_[snap.hand[:2], travel], "closed": False},
            {"kind": "move", "target": np.r_[hover[:2], travel], "closed": False},
            {"kind": "move", "target": hover, "closed": False}]}
        self._target = {"noun": noun, "state": state, "mask": mask, "since": None, "scripted": False, "closed": False}
        self._log(tools, "approach", f"moving the hand above the {noun}; the policy grasps from there",
                  result={"noun": noun, "approach": made + 1, "relocated": bool(found),
                          "hover": np.round(hover, 3).tolist(), "hand": np.round(snap.hand, 3).tolist()})

    def _targets(self):
        return [s for noun in self._remaining() for s in self._rest.get(noun, [])]

    def _check_proposals(self, request, tools, snap):
        self._next_check = snap.step + CHECK_EVERY
        gain = self._gain.gain()
        if gain is None:
            return
        observation = request.observation
        plans = tools.vla_propose(ProposalRequest(request_id=request.request_id, session_id=request.session_id,
                                                  observation=observation, instruction=observation.instruction,
                                                  samples=SAMPLES)).plans
        closed_positive = self._controller.spec.gripper_convention in ("closed_positive", "binary_closed_one")
        targets = [self._target["state"]] + self._targets()
        verdicts = []
        for plan in plans:
            path, close = rollout(snap.hand, plan, gain, gripper_index=self._controller.gripper_index,
                                  closed_positive=closed_positive)
            verdicts.append(proposal_check(path, close, targets, self._fixture_states))
        decision, index = proposals_decision(verdicts)
        summary = {"decision": decision, "adopted": index, "gain": np.round(gain, 5).tolist(),
                   "remaining": self._remaining(),
                   "proposals": [{"answer": v.answer, "reason": v.reason, **v.values} for v in verdicts]}
        if decision == "adopt":
            self._adopt = {"plan": np.asarray(plans[index][:ADOPT_STEPS], np.float32), "index": 0}
            self._log(tools, "adopt", f"proposal {index} heads for a named object; others do not", result=summary)
        elif decision == "steer":
            self._scripted_grasp(tools, snap, "every proposal heads away from the named objects", summary)
        else:
            self._log(tools, "proposals", decision, result=summary)

    def _adopt_step(self):
        adopt = self._adopt
        values = adopt["plan"][adopt["index"]]
        adopt["index"] += 1
        if adopt["index"] >= len(adopt["plan"]):
            self._adopt = None
            self._refresh = True
        return values

    def _scripted_grasp(self, tools, snap, why, summary=None):
        """The harness grasps the target itself: above it, down, close, lift."""
        target = self._target
        target["scripted"] = True
        state, noun = target["state"], target["noun"]
        point, source = self._grasp_point(tools, snap, state, target["mask"])
        travel = max(snap.hand[2], state.top + ABOVE)
        self._script = {"what": "scripted grasp", "noun": noun, "steps": 0, "phases": [
            {"kind": "move", "target": np.r_[snap.hand[:2], travel], "closed": False},
            {"kind": "move", "target": np.r_[point[:2], travel], "closed": False},
            {"kind": "move", "target": point, "closed": False, "step_m": MOVE_STEP * .75},
            {"kind": "hold", "closed": True, "steps": CLOSE_STEPS},
            {"kind": "move", "target": point + np.array((0., 0., LIFT)), "closed": True}]}
        self._log(tools, "steer", f"{why}: grasping the {noun} by script",
                  result={**(summary or {}), "noun": noun, "grasp_point": np.round(point, 3).tolist(),
                          "grasp_source": source})

    def _guide_place(self, tools, observation, snap):
        """Carrying a named object: take it above its destination; the policy places it."""
        carry = self._carry
        noun = carry["noun"]
        item = self._item(noun)
        if not carry["guided"]:
            carry["guided"] = True
            if item["relation"] not in ("in", "on"):
                return self._log(tools, "transport", f"{noun}: no in/on destination; the policy places it")
            dest = self._destination(tools, snap.view, observation.instruction, noun)
            if dest is None or dest.top - dest.bottom > TALL:
                return self._log(tools, "transport", f"{noun}: destination {'not found' if dest is None else 'too tall'}; "
                                 "the policy places it")
            carry["dest"] = dest
            hover = np.r_[self._centre(dest)[:2], dest.top + carry["hang"] + PLACE_ABOVE]
            travel = max(snap.hand[2], dest.top + carry["hang"] + TRAVEL_CLEAR)
            self._script = {"what": "transport", "noun": noun, "steps": 0, "phases": [
                {"kind": "move", "target": np.r_[snap.hand[:2], travel], "closed": True},
                {"kind": "move", "target": np.r_[hover[:2], travel], "closed": True},
                {"kind": "move", "target": hover, "closed": True}]}
            return self._log(tools, "transport", f"carrying the {noun} above the {item['destination']}; "
                             "the policy places it", result={"noun": noun, "hover": np.round(hover, 3).tolist(),
                                                             "hang_m": round(carry["hang"], 3)})
        dest = carry["dest"]
        if dest is None or carry["scripted"]:
            return
        if carry["since"] is None:
            carry["since"] = snap.step
        away = not self._over(snap.hand, [dest])
        if not away and snap.step - carry["since"] <= PLACE_BUDGET:
            return
        carry["scripted"] = True
        release = np.r_[self._centre(dest)[:2], dest.top + carry["hang"] + RELEASE_HEIGHT]
        self._script = {"what": "scripted place", "noun": noun, "steps": 0, "phases": [
            {"kind": "move", "target": np.r_[snap.hand[:2], max(snap.hand[2], release[2] + PLACE_ABOVE)], "closed": True},
            {"kind": "move", "target": np.r_[release[:2], max(snap.hand[2], release[2] + PLACE_ABOVE)], "closed": True},
            {"kind": "move", "target": release, "closed": True, "step_m": MOVE_STEP * .75},
            {"kind": "hold", "closed": False, "steps": CLOSE_STEPS},
            {"kind": "move", "target": release + np.array((0., 0., LIFT)), "closed": False}]}
        why = "the hand left the destination" if away else f"no release within {PLACE_BUDGET} steps"
        self._log(tools, "place", f"{why}: placing the {noun} by script",
                  result={"noun": noun, "release": np.round(release, 3).tolist()})

    def _grasp_point(self, tools, snap, state, mask):
        """Where the hand closes: the grasp model's best top-down grasp, else the
        footprint centre at mid height (the reported hand position is the grip point)."""
        if mask is not None and tools.has("grasp"):
            view = snap.view
            try:
                result = tools.grasp(GraspRequest(rgb=np.ascontiguousarray(view.rgb), depth_m=view.depth_m.astype(np.float32),
                                                  intrinsics=np.asarray(view.intrinsics, np.float32),
                                                  camera_to_world=np.asarray(view.camera_to_world, np.float32),
                                                  optical_convention=view.optical_convention, mask=np.asarray(mask, bool)))
                # The steering commands keep the wrist as it is, so only grasps that
                # approach from above (along the hand's current fingertip direction) apply.
                # A grasp pose's origin is the hand base; the reported hand position is
                # the point between the fingertips, HAND_TO_TIPS further along the approach.
                down = snap.grip[:3, 2]
                usable = []
                for candidate in result.candidates:
                    approach = np.asarray(candidate.pose_world[:3, 2], float)
                    if float(approach @ down) <= .9:
                        continue
                    tips = np.asarray(candidate.pose_world[:3, 3], float) + HAND_TO_TIPS * approach
                    if float(np.linalg.norm(state.points - tips, axis=1).min()) <= .03:
                        usable.append((candidate.score, tips))
                if usable:
                    return max(usable, key=lambda item: item[0])[1], "grasp model"
            except Exception as error:
                self._log(tools, "error", f"grasp model: {type(error).__name__}: {error}")
        centre = np.r_[(state.low + state.high) / 2, state.center[2]]
        centre[2] = max(centre[2], state.bottom + .02)
        return centre, "footprint centre"

    def _script_step(self, tools, observation, snap):
        script = self._script
        c = self._controller
        closed = False
        while script["phases"]:
            phase = script["phases"][0]
            closed = phase["closed"]
            script["steps"] += 1
            if phase["kind"] == "move":
                if np.linalg.norm(snap.hand - phase["target"]) > REACHED and script["steps"] <= MOVE_LIMIT:
                    return self._move(observation, snap.hand, phase["target"], closed, phase.get("step_m", MOVE_STEP))
            elif phase["kind"] == "hold" and script["steps"] <= phase["steps"]:
                return c.hold(observation, closed=closed)
            script["phases"].pop(0)
            script["steps"] = 0
        self._log(tools, "handback", f"{script['what']} of the {script['noun']} done: the policy plans again")
        self._script = None
        self._refresh = True
        self._next_check = snap.step + CHECK_EVERY
        # This step's policy action is from before the hand-back (it could open a
        # hand that now holds the object): hold still until the policy has replanned.
        return c.hold(observation, closed=closed)

    def _move(self, observation, hand, target, closed, step_m):
        """One step towards `target`, sized by this episode's measured motion gain.

        A delta command does not move the hand by command x the controller's output
        scale in one step: the measured motion per unit is several times smaller. So
        the command is the offset over the measured gain, halved (the hand lags its
        command), with the predicted step capped at `step_m`."""
        gain = self._gain.gain()
        c = self._controller
        if gain is None:
            return c.move_to(observation, target, closed=closed, max_step_m=step_m)
        offset = np.asarray(target, float) - hand
        units = .5 * offset / gain
        predicted = float(np.linalg.norm(units * gain))
        if predicted > step_m:
            units *= step_m / predicted
        units = np.clip(units, -1., 1.)
        return c.nudge(observation, units * c.metres_per_unit, closed=closed, max_step_m=None)

    # ------------------------------------------------------------------ (c) outcomes

    def _follow(self, tools, observation, snap, closed_cmd):
        step = snap.step
        opened = self._prev_closed and not closed_cmd
        closing = closed_cmd and not self._prev_closed

        if self._carry is not None:
            if self._carry["drop"].update(snap.gap, step).no:
                self._log(tools, "drop", f"fingers snapped shut while carrying the {self._carry['noun']}")
                self._carry = None
            elif opened:
                self._goal = {"noun": self._carry["noun"], "open_step": step, "hand": snap.hand.copy(), "looks": []}
                self._carry = None
        elif opened and self._goal is None:
            current = self._current()
            if current is not None and current[0] == "fixture":   # the policy has operated it
                self._fixtures_done.append(current[1])
                self._fixture_since = None
                self._log(tools, "finished", f"{current[1]}: the policy operated it and let go")

        if self._goal is not None and step - self._goal["open_step"] in GOAL_LOOKS:
            self._goal_look(tools, observation, snap)

        if closing:
            self._watch = {"close": step, "settled": None}
            if self._target is not None:
                self._target["closed"] = True   # what follows depends on this grasp's check
        watch = self._watch
        if watch is None or not self._objects:
            return
        if watch["settled"] is None:
            if opened:
                self._watch = None
            elif step - 1 >= watch["close"] + 2 and abs(self._buffer[-1].gap - self._buffer[-2].gap) < SETTLE_GAP:
                watch["settled"] = self._buffer[-2]
            elif step >= watch["close"] + SETTLE_LIMIT:
                watch["settled"] = self._at(watch["close"] + 10)
            return
        settled = watch["settled"]
        rise = float(snap.hand[2] - settled.hand[2])
        if rise >= LIFT_CHECK:
            self._watch = None
            self._grasp_check(tools, observation, watch, settled, snap, rise)
        elif opened or step > settled.step + LIFT_WINDOW:
            self._watch = None
            top = max((s for s in self._buffer if s.step > settled.step), key=lambda s: s.hand[2], default=None)
            if top is not None and top.hand[2] - settled.hand[2] >= MIN_GRIPPER_RISE:
                self._grasp_check(tools, observation, watch, settled, top, float(top.hand[2] - settled.hand[2]),
                                  releasing=opened, now=snap)

    def _at(self, step):
        return min(self._buffer, key=lambda s: abs(s.step - step))

    def _grasp_check(self, tools, observation, watch, settled, lifted, rise, releasing=False, now=None):
        before = self._at(max(0, watch["close"] - LOOK_BACK))
        nouns = self._remaining() or self._nouns()
        pooled = {"rest": [], "before": [], "after": []}
        nearest = (np.inf, None, None)
        for noun in nouns:
            b, _ = self._locate(tools, before.view, noun, observation.instruction)
            a, _ = self._locate(tools, lifted.view, noun, observation.instruction)
            pooled["rest"] += self._seen.get(noun, []) + self._rest.get(noun, [])
            pooled["before"] += b
            pooled["after"] += a
            for x in b:
                d = float(np.linalg.norm(x.points - settled.hand, axis=1).min())
                if d < nearest[0]:
                    nearest = (d, noun, x)
        ident = identity_check(pooled["rest"], pooled["before"], pooled["after"], settled.hand, lifted.hand, rise)
        if now is None:
            gaps = [self._buffer[-2].gap, lifted.gap]
        else:
            gaps = [lifted.gap, (self._buffer[-2] if releasing else now).gap]
        verdict = hybrid_grasp_check(gaps, rise, ident)
        touch = fingers_on_object(gaps)
        held = nearest[1] if len(nouns) > 1 and nearest[1] else nouns[0]
        # Carried on: verified, or something is between the fingers after a lift and
        # nothing says it is not the named object (the hand was brought to it).
        # A thin rim (a bowl) leaves the fingers too nearly closed for touch to tell,
        # so the looks decide it there.
        holding = verdict.answer == YES or (rise >= MIN_GRIPPER_RISE and not touch.no and not ident.no
                                            and (touch.yes or ident.yes))
        hang = float(np.clip(settled.hand[2] - nearest[2].bottom, 0., TALL)) if nearest[2] is not None else HANG
        self._log(tools, "grasp_check", f"{verdict.answer}: {verdict.reason}",
                  result={"close_step": watch["close"], "nouns": nouns, "held_noun": held, "holding": holding,
                          "touch": touch.answer, "identity": ident.answer, "hang_m": hang,
                          "gaps_m": gaps, "rise_m": rise, "at_release": releasing})
        if holding and releasing:
            self._goal = {"noun": held, "open_step": now.step, "hand": now.hand.copy(), "looks": []}
        if holding:
            self._target = None
        if holding and not releasing:
            self._carry = {"noun": held, "drop": DropDetector(), "hang": hang, "guided": False, "dest": None,
                           "since": None, "scripted": False}

    def _goal_look(self, tools, observation, snap):
        goal = self._goal
        item = self._item(goal["noun"])
        if snap.gap < OPEN_GAP:
            goal["looks"].append(UNKNOWN)
        elif item["relation"] in ("in", "on"):
            dest = self._destination(tools, snap.view, observation.instruction, goal["noun"])
            below = self._released_object(tools, snap.view, goal["hand"] - np.array((0., 0., .03)))
            v = relation_check(below, dest, item["relation"])
            goal["looks"].append(v.answer)
            goal["below"] = below if below is not None else goal.get("below")
            self._log(tools, "goal_look", f"{v.answer}: {v.reason}", result={"noun": goal["noun"], "step": snap.step})
        else:
            goal["looks"].append(UNKNOWN)
        if len(goal["looks"]) < len(GOAL_LOOKS):
            return
        answers = set(goal["looks"])
        answer = answers.pop() if len(answers) == 1 else UNKNOWN
        noun = goal["noun"]
        self._goal = None
        self._log(tools, "goal_check", f"{noun}: {answer}")
        if answer == YES:
            self._done.append(noun)
            self._finish(tools, noun, "verified at its destination", hand=goal["hand"])
        elif answer == UNKNOWN:
            self._finish(tools, noun, "released; placement not verified", hand=goal["hand"])
        elif self._corrections.get(noun, 0) < MAX_CORRECTIONS:
            # Right object, wrong place: close the loop. It is approached where it
            # now lies, grasped and carried to its destination again.
            self._corrections[noun] = self._corrections.get(noun, 0) + 1
            if goal.get("below") is not None:
                self._seen[noun] = [goal["below"]]
            self._target = None
            self._log(tools, "correct", f"the {noun} was released off its destination: grasping it again")
        else:
            self._finish(tools, noun, "released off its destination; corrections spent", hand=goal["hand"])


def create_harness() -> GroundedPolicy:
    return GroundedPolicy()
