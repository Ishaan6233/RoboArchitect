"""Hybrid consistency checks: touch for holding, vision for identity and goal.

Touch (the finger joint positions every robot reports) decides whether the
hand holds something and when it drops it: a position-controlled gripper stops
on an object and snaps shut when the object leaves. Vision decides which object
is held and whether it ended where the instruction says:

* identity_check: three looks at the named object (at the episode start,
  just before the grasp, after the lift) must agree, else UNKNOWN;
* relation_check: the object's and destination's measured states, "on" / "in"
  by footprint share and height.

Before a grasp, proposal_check judges a policy's proposed plan (from
tools.vla_propose): MotionGain and rollout turn it into a predicted hand path,
and the check asks whether the fingers would close at a named object.
proposals_decision turns several judged proposals into pass / adopt / steer.

Everything here uses only what a harness observes (RGB-D with calibration, the
end-effector pose, finger joints) plus the model tools: the gripper is masked
geometrically (gripper_mask), not by simulator segmentation. Weighing by wrist
force was measured and rejected: LIBERO's 5-70 g objects are below the arm's
own dynamic force noise.

These checks predict nothing across an event: they measure the object's state
(mask + depth) and compare measurements with simple physical tests. (Predicting
where a held object should be and testing that against depth fails whenever the
prediction is wrong: an object pushed while the fingers close, or swinging.)

Every check answers YES, NO or UNKNOWN. UNKNOWN is never a pass: the caller
looks again or leaves the policy alone.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .geometry import point_cloud

YES, NO, UNKNOWN = "yes", "no", "unknown"

MIN_POINTS = 30           # fewer measured object points: the state is unknown
FINGER_GAP = (.003, .078) # metres, fingers settled under a close command: below = closed on
                          # nothing; above = not closed (a Panda hand opens to ~.080)
GAP_UNSURE = .004         # gaps in [FINGER_GAP[0], GAP_UNSURE) are too close to empty to call
MIN_GRIPPER_RISE = .025   # the hand must have lifted before a grasp can be judged
FOLLOW = .5               # the object must rise at least half as far as the hand
ID_REACH = .06            # named object surface within this of the closed hand: at the hand
ROSE_REACH = .10          # after the lift, the risen object must still be by the hand
STAYED = .3               # rose less than this share of the hand's rise: stayed down
STILL_THERE = .06         # ...and its centre within this of where it rested
DROP_SNAP = .010          # finger gap falling this much within DROP_WINDOW steps: the object left
DROP_WINDOW = 5
CLOSED_STEPS = 2          # consecutive fully closed readings that also mean a drop
REST_GAP = .025           # object bottom to support top, for "on" / "in"
FOOTPRINT_MARGIN = .01
OVER_YES, OVER_NO = .7, .3  # share of object points over the destination footprint
SAME_SURFACE = .005       # an object point this close to a destination point is the same surface
SAME_SHARE = .5           # ...for this share of the object's points: one blob, relation unknown


@dataclass(frozen=True)
class Verdict:
    answer: str
    reason: str
    values: dict = field(default_factory=dict)

    @property
    def yes(self) -> bool:
        return self.answer == YES

    @property
    def no(self) -> bool:
        return self.answer == NO


@dataclass(frozen=True)
class ObjectState:
    """Robust summary of an object's measured surface points (world frame)."""
    points: np.ndarray
    center: np.ndarray
    bottom: float
    top: float
    low: np.ndarray    # footprint, xy 5th percentile
    high: np.ndarray   # footprint, xy 95th percentile

    @property
    def count(self) -> int:
        return len(self.points)

    @classmethod
    def from_points(cls, points: np.ndarray) -> "ObjectState":
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        return cls(points, np.median(points, axis=0), float(np.quantile(points[:, 2], .05)),
                   float(np.quantile(points[:, 2], .95)), np.quantile(points[:, :2], .05, axis=0),
                   np.quantile(points[:, :2], .95, axis=0))


def erode(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Drop mask pixels within `pixels` of the mask edge (4-neighbourhood)."""
    mask = np.asarray(mask, dtype=bool)
    for _ in range(max(0, int(pixels))):
        inner = mask.copy()
        inner[1:] &= mask[:-1]; inner[:-1] &= mask[1:]
        inner[:, 1:] &= mask[:, :-1]; inner[:, :-1] &= mask[:, 1:]
        inner[0] = inner[-1] = False; inner[:, 0] = inner[:, -1] = False
        mask = inner
    return mask


def dilate(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    return ~erode(~np.asarray(mask, dtype=bool), pixels)


def depth_edges(depth: np.ndarray, jump: float = .01) -> np.ndarray:
    """Pixels next to a depth discontinuity (mixed foreground/background)."""
    depth = np.asarray(depth, dtype=float)
    edge = np.zeros(depth.shape, bool)
    vertical = np.abs(np.diff(depth, axis=0)) > jump
    horizontal = np.abs(np.diff(depth, axis=1)) > jump
    edge[1:] |= vertical; edge[:-1] |= vertical
    edge[:, 1:] |= horizontal; edge[:, :-1] |= horizontal
    return edge


def measure(cameras: Mapping[str, Any], masks: Mapping[str, np.ndarray | None],
            robot_masks: Mapping[str, np.ndarray] | None = None, *, erode_px: int = 1,
            min_points: int = MIN_POINTS) -> ObjectState | None:
    """Object state from per-camera masks (raw depth layout) and calibrated depth.

    Mask edges, depth discontinuities and robot pixels are excluded, so a mask
    that bleeds onto the background or the fingers cannot move the summary.
    Returns None when too few points remain: the state is unknown.
    """
    clouds = []
    for name, camera in cameras.items():
        mask = masks.get(name)
        if mask is None or getattr(camera, "depth_m", None) is None:
            continue
        keep = erode(mask, erode_px) & ~depth_edges(camera.depth_m)
        if robot_masks is not None and robot_masks.get(name) is not None:
            keep &= ~dilate(robot_masks[name], 2)
        cloud = point_cloud(camera, stride=1, mask=keep)
        if cloud is not None and len(cloud):
            clouds.append(cloud)
    if not clouds:
        return None
    points = np.concatenate(clouds)
    return ObjectState.from_points(points) if len(points) >= min_points else None


# Gripper volume in the grip-site frame (z towards the fingertips, fingers open
# along x), measured from simulator robot segmentation on the swap replays plus
# ~1 cm margin: (axis-aligned box in metres; finger half-width grows with the gap).
FINGER_BOX = ((-.065, .015), (-.025, .03), .04)    # z range, y range, x margin beyond gap/2
HAND_BOX = ((-.17, -.035), (-.05, .05), .115)      # z range, y range, |x| limit


def gripper_mask(camera: Any, grip_pose: np.ndarray, gap: float) -> np.ndarray:
    """Pixels whose depth point lies inside the gripper's own volume (raw layout).

    Built only from the camera calibration, the end-effector pose and the finger
    gap, all of which a harness observes: no robot segmentation is needed.
    """
    depth = np.asarray(camera.depth_m, dtype=float)
    h, w = depth.shape
    full = np.ones((h, w), bool)
    world = point_cloud(camera, stride=1, mask=full)
    keep = np.asarray(camera.depth_valid, bool) & np.isfinite(depth) & (depth > 0)
    out = np.zeros((h, w), bool)
    if world is None or not len(world):
        return out
    T = np.linalg.inv(np.asarray(grip_pose, dtype=float))
    x, y, z = (world @ T[:3, :3].T + T[:3, 3]).T
    (fz, fy, fx), (hz, hy, hx) = FINGER_BOX, HAND_BOX
    inside = ((fz[0] <= z) & (z <= fz[1]) & (fy[0] <= y) & (y <= fy[1]) & (np.abs(x) <= gap / 2 + fx)) | \
             ((hz[0] <= z) & (z <= hz[1]) & (hy[0] <= y) & (y <= hy[1]) & (np.abs(x) <= hx))
    out[keep] = inside
    return out


def _nearest_distance(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    out = np.empty(len(points))
    for start in range(0, len(points), 256):
        chunk = points[start:start+256]
        out[start:start+256] = np.linalg.norm(chunk[:, None] - reference[None], axis=-1).min(axis=1)
    return out


def finger_gap(gripper_position) -> float:
    """Distance between the two finger joints (metres)."""
    q = np.asarray(gripper_position, dtype=float).reshape(-1)
    return float(abs(q[0] - q[1]))


def fingers_on_object(gaps) -> Verdict:
    """Touch: the closed fingers are held apart by something on every reading."""
    gaps = [float(g) for g in gaps]
    if not gaps:
        return Verdict(UNKNOWN, "no finger readings", {})
    values = {"finger_gaps_m": gaps}
    if any(g < FINGER_GAP[0] for g in gaps):
        return Verdict(NO, "fingers closed on nothing", values)
    if all(GAP_UNSURE <= g <= FINGER_GAP[1] for g in gaps):
        return Verdict(YES, "fingers are stopped by an object", values)
    if any(g > FINGER_GAP[1] for g in gaps):
        return Verdict(UNKNOWN, "fingers are not closed", values)
    return Verdict(UNKNOWN, "fingers nearly closed: too thin to tell an object from none", values)


class DropDetector:
    """Touch, every step while carrying: a drop snaps the fingers shut.

    Holding: the fingers stay where the object stopped them; a rotating or
    squeezed object only creeps them a few millimetres. Dropped: the gap falls
    by at least DROP_SNAP within DROP_WINDOW steps, or reads fully closed for
    CLOSED_STEPS steps.
    """
    def __init__(self):
        self.gaps, self.closed, self.dropped_at = [], 0, None

    def update(self, gap: float, step: int | None = None) -> Verdict:
        gap = float(gap)
        recent = self.gaps[-DROP_WINDOW:]
        self.gaps.append(gap)
        self.closed = self.closed + 1 if gap < FINGER_GAP[0] else 0
        snapped = bool(recent) and max(recent) - gap >= DROP_SNAP
        if self.dropped_at is None and (snapped or self.closed >= CLOSED_STEPS):
            self.dropped_at = len(self.gaps) - 1 if step is None else step
        if self.dropped_at is not None:
            return Verdict(NO, "fingers snapped shut: the object left the hand",
                           {"gap_m": gap, "dropped_at": self.dropped_at})
        return Verdict(YES, "fingers still held apart", {"gap_m": gap})


def _reach(states, hand) -> float:
    return min(float(_nearest_distance(np.asarray(hand, float)[None], x.points)[0]) for x in states)


def _vote_at_hand(states, hand) -> str | None:
    states = [x for x in (states or ()) if x is not None]
    if not states:
        return None
    return "at" if _reach(states, hand) <= ID_REACH else "away"


def _vote_rose(rest, after, hand_closed, hand_lifted, rise, log=None) -> str | None:
    """Did the named object rise with the hand? Compares the median height of its
    points after the lift with that at rest: the median is robust to a mask that
    bleeds onto the support below and to fingers hiding part of the object."""
    rest = [x for x in (rest or ()) if x is not None]
    after = [x for x in (after or ()) if x is not None]
    if not rest or not after:
        return None
    lifted = min(after, key=lambda x: _reach([x], hand_lifted))
    resting = min(rest, key=lambda x: _reach([x], hand_closed))
    up = float(lifted.center[2] - resting.center[2])
    reach = _reach([lifted], hand_lifted)
    moved = float(np.linalg.norm(lifted.center - resting.center))
    if log is not None:
        log.update(rose_up_m=round(up, 4), rose_reach_m=round(reach, 4), rest_to_after_m=round(moved, 4),
                   hand_rise_m=round(float(rise), 4))
    if up >= FOLLOW * rise and reach <= ROSE_REACH:
        return "rose"
    # "stayed" needs the measured object to be still where it rested: a stray
    # mask elsewhere is no evidence either way.
    if up < STAYED * rise and moved <= STILL_THERE:
        return "stayed"
    return None


def identity_check(rest, before, after, hand_closed, hand_lifted, rise: float) -> Verdict:
    """Is the object between the fingers the named one? Three independent looks
    at the named object(s), each a list of measured states (one per point):

    rest:   at the episode start, before the robot reached the scene: where it
            rests (unoccluded, the most reliable look);
    before: just before the fingers close: where it is now;
    after:  once the hand has lifted: did it rise with the hand (its bottom vs
            its resting bottom)?

    YES only if all three say the named object is at the hand and rose; NO only
    if all three say it is elsewhere and stayed down; otherwise UNKNOWN (the
    looks disagree: an object pushed since the start, a mislabelled point).
    Vision models make correlated mistakes on one image; these are different
    images and different questions.
    """
    log = {}
    votes = {"rest": _vote_at_hand(rest, hand_closed), "before": _vote_at_hand(before, hand_closed),
             "after": _vote_rose(rest, after, hand_closed, hand_lifted, rise, log)}
    for name, states in (("rest", rest), ("before", before)):
        states = [x for x in (states or ()) if x is not None]
        if states:
            log[name + "_reach_m"] = round(_reach(states, hand_closed), 4)
    values = {"votes": votes, **log}
    if votes == {"rest": "at", "before": "at", "after": "rose"}:
        return Verdict(YES, "the named object was at the hand and rose with it", values)
    if votes == {"rest": "away", "before": "away", "after": "stayed"}:
        return Verdict(NO, "the named object is elsewhere and stayed down", values)
    return Verdict(UNKNOWN, "looks at the named object disagree", values)


def hybrid_grasp_check(gaps_after_lift, gripper_rise: float, identity: Verdict | None) -> Verdict:
    """Touch says whether something is held; vision (identity_check) says whether it is the named object."""
    values = {"gripper_rise_m": float(gripper_rise)}
    touch = fingers_on_object(gaps_after_lift)
    values.update(touch.values)
    if touch.no:
        return Verdict(NO, touch.reason, values)
    if touch.answer == UNKNOWN:
        return Verdict(UNKNOWN, touch.reason, values)
    if gripper_rise < MIN_GRIPPER_RISE:
        return Verdict(UNKNOWN, "hand has not lifted yet", values)
    if identity is None:
        return Verdict(UNKNOWN, "holding something, identity not checked", values)
    values["identity"] = identity.values
    if identity.no:
        return Verdict(NO, "holding something, but not the named object", values)
    if identity.answer == UNKNOWN:
        return Verdict(UNKNOWN, "holding something, identity uncertain: " + identity.reason, values)
    return Verdict(YES, "holding the named object", values)


def relation_check(obj: ObjectState | None, destination: ObjectState | None, relation: str = "on") -> Verdict:
    """Goal relation from two measured states.

    over: the share of the object's points whose xy lies inside the
        destination's footprint: at least OVER_YES is over it, at most OVER_NO
        is beside it, between is UNKNOWN (an object half on a plate).
    on: over, and its bottom sits at most REST_GAP above the destination's top.
    in: over, and the object's bottom is below the destination's rim (top) and
        not under its base.
    A plate is about as thick as the measurement noise, so "on a plate" vs "on
    the table next to it" is decided by the footprint share, not by height.
    """
    if relation not in ("on", "in"):
        raise ValueError(f"unknown relation {relation!r}")
    if obj is None or destination is None:
        return Verdict(UNKNOWN, "object or destination not measured", {})
    # A segmentation of the object resting on its destination often returns both
    # as one blob (mug + plate, can + basket): then the two "states" are the same
    # surface and their relation says nothing.
    shared = float(np.mean(_nearest_distance(obj.points[::max(1, obj.count // 512)],
                                             destination.points[::max(1, destination.count // 2048)]) <= SAME_SURFACE))
    if shared >= SAME_SHARE:
        return Verdict(UNKNOWN, "object and destination measured as one surface",
                       {"shared_surface": shared, "object_center": obj.center.round(3).tolist()})
    xy = obj.points[:, :2]
    over = float(np.mean(np.all((xy >= destination.low - FOOTPRINT_MARGIN) & (xy <= destination.high + FOOTPRINT_MARGIN), axis=1)))
    gap = obj.bottom - destination.top
    values = {"share_over_destination": over, "bottom_minus_destination_top_m": float(gap),
              "bottom_minus_destination_bottom_m": float(obj.bottom - destination.bottom),
              "object_center": obj.center.round(3).tolist(), "destination_low": destination.low.round(3).tolist(),
              "destination_high": destination.high.round(3).tolist(), "destination_points": destination.count}
    if over <= OVER_NO:
        return Verdict(NO, "object is not over the destination", values)
    if relation == "on":
        ok = -REST_GAP <= gap <= REST_GAP
    else:
        ok = obj.bottom <= destination.top + REST_GAP and obj.bottom >= destination.bottom - REST_GAP
    if not ok:
        return Verdict(NO, f"object is not {relation} the destination", values)
    if over < OVER_YES:
        return Verdict(UNKNOWN, "object is only partly over the destination", values)
    return Verdict(YES, f"object is {relation} the destination", values)


# ------------------------------------------------------------------ proposals
#
# A policy's proposal is checked before it runs, the way a code policy imagines
# each option before acting: roll the proposed hand motion forward and see which
# object the fingers would close on. Under a changed layout a policy can head for
# the spot where the named object used to be; this is how that is caught before
# the grasp rather than after it.

PLAN_REACH_YES = .05    # predicted closing point within this of a named object: heading for it
PLAN_REACH_NO = .10     # ...this far or more from every named object (and fixture): heading elsewhere
GAIN_WINDOW = 200       # executed steps used to estimate how far one action unit moves the hand
GAIN_MIN_SAMPLES = 15   # informative steps needed before plans can be rolled out
GAIN_MIN_COMMAND = .1   # an axis command at least this large (action units) is informative


class MotionGain:
    """Online estimate, per axis, of the metres the hand moves per action unit.

    Measured from this episode's own executed steps (command at t, hand motion
    from t to t+1), so no controller constant is assumed. Delta-position action
    layouts only: the first three channels must be translation changes.
    """
    def __init__(self, window: int = GAIN_WINDOW):
        self._pairs: deque = deque(maxlen=int(window))
        self._last: tuple[np.ndarray, np.ndarray] | None = None

    def update(self, position, executed_action) -> None:
        position = np.asarray(position, dtype=float).reshape(3)
        command = np.asarray(executed_action, dtype=float).reshape(-1)[:3]
        if self._last is not None:
            self._pairs.append((self._last[1], position - self._last[0]))
        self._last = (position, command)

    def gain(self) -> np.ndarray | None:
        if not self._pairs:
            return None
        commands = np.array([c for c, _ in self._pairs])
        moves = np.array([m for _, m in self._pairs])
        result = np.full(3, np.nan)
        for axis in range(3):
            informative = np.abs(commands[:, axis]) >= GAIN_MIN_COMMAND
            if informative.sum() >= GAIN_MIN_SAMPLES:
                c, m = commands[informative, axis], moves[informative, axis]
                result[axis] = float(c @ m / (c @ c))
        measured = np.isfinite(result)
        if not measured.any() or np.any(result[measured] <= 0):
            return None
        # An axis the hand has barely been commanded along yet borrows the others'
        # mean: one controller drives all three, so their gains are alike.
        result[~measured] = float(result[measured].mean())
        return result


def rollout(position, plan, gain, *, gripper_index: int = 6, closed_positive: bool = True):
    """Predicted hand path [horizon + 1, 3] of a delta-position plan, and the
    step at which the plan first commands the fingers closed (None if never)."""
    plan = np.asarray(plan, dtype=float)
    steps = plan[:, :3] * np.asarray(gain, dtype=float).reshape(1, 3)
    path = np.vstack([np.asarray(position, dtype=float).reshape(1, 3),
                      np.asarray(position, dtype=float).reshape(1, 3) + np.cumsum(steps, axis=0)])
    command = plan[:, gripper_index]
    closing = np.flatnonzero(command > 0 if closed_positive else command < 0)
    return path, (int(closing[0]) if len(closing) else None)


def proposal_check(path: np.ndarray, close_index: int | None, targets, fixtures=()) -> Verdict:
    """Is a proposed plan heading for a named object?

    targets: ObjectStates of the objects still to be picked (any of them is right).
    fixtures: ObjectStates of things the task operates in place (a stove, a
        drawer): closing on one is not judged wrong.
    YES: the predicted closing point is within PLAN_REACH_YES of a target.
    NO: it is at least PLAN_REACH_NO from every target and every fixture.
    UNKNOWN otherwise, and when the plan never closes the fingers or no target
    was measured: an UNKNOWN proposal is never acted on.
    """
    targets = [s for s in targets if s is not None and s.count]
    if not targets:
        return Verdict(UNKNOWN, "no named object measured", {})
    if close_index is None:
        return Verdict(UNKNOWN, "the plan does not close the fingers within its horizon",
                       {"end": np.round(path[-1], 3).tolist()})
    point = path[close_index + 1]
    to_target = _reach(targets, point)
    fixtures = [s for s in fixtures if s is not None and s.count]
    to_fixture = _reach(fixtures, point) if fixtures else float("inf")
    values = {"close_step": close_index, "close_point": np.round(point, 3).tolist(),
              "to_target_m": round(to_target, 4), "to_fixture_m": None if not np.isfinite(to_fixture) else round(to_fixture, 4)}
    if to_target <= PLAN_REACH_YES:
        return Verdict(YES, "the plan closes the fingers at a named object", values)
    if to_target >= PLAN_REACH_NO and to_fixture >= PLAN_REACH_NO:
        return Verdict(NO, "the plan closes the fingers away from every named object", values)
    return Verdict(UNKNOWN, "the plan closes the fingers near, but not at, a named object", values)


def proposals_decision(verdicts) -> tuple[str, int | None]:
    """What to do with a set of judged proposals.

    ("pass", None): no proposal heads elsewhere: leave the policy alone.
    ("adopt", k): some proposals head elsewhere but proposal k heads for a named
        object: the policy can do it, so run proposal k.
    ("steer", None): every proposal heads elsewhere: the policy will not find the
        object from here; the harness has to move the hand itself.
    Proposals that head elsewhere mixed only with UNKNOWN ones leave the policy alone.
    """
    verdicts = list(verdicts)
    if not verdicts or not any(v.no for v in verdicts):
        return "pass", None
    for index, verdict in enumerate(verdicts):
        if verdict.yes:
            return "adopt", index
    if all(v.no for v in verdicts):
        return "steer", None
    return "pass", None
