"""Measure-and-compare checks (state, grasp, carry, goal, proposals) and the starting harness acting on them."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from policies.common import LIBERO_DELTA_ACTION_SPEC, Adapter, PolicyServer, deterministic_seed, libero_warm_up_request
from roboarchitect.harness import StepRequest
from roboarchitect.harness.api import ProposalRequest, ProposalResult
from roboarchitect.harness.state_checks import (YES, NO, UNKNOWN, ObjectState, Verdict, measure,
                                                relation_check, erode, finger_gap,
                                                fingers_on_object, DropDetector, hybrid_grasp_check, gripper_mask, identity_check,
                                                MotionGain, proposal_check, proposals_decision, rollout,
                                                between_fingers, closing_line, footprint_axes, grip_frame,
                                                material_grasps)
from roboarchitect.protocol import ActionChunk, CameraObservation, RobotProprioception, StrictSchemaError
import roboarchitect.starting_harness as starting


def camera(depth):
    depth = np.asarray(depth, np.float32)
    return CameraObservation('cam', 'opencv_rdf', np.zeros((*depth.shape, 3), np.uint8), depth,
                             np.ones(depth.shape, bool), np.array([[300, 0, 64], [0, 300, 64], [0, 0, 1]], np.float32),
                             np.eye(4, dtype=np.float32))


def box(center, size, n=400, seed=0):
    rng = np.random.default_rng(seed)
    return ObjectState.from_points(np.asarray(center) + (rng.random((n, 3)) - .5) * size)


def grip(x=0., y=0., z=0.):
    pose = np.eye(4); pose[:3, 3] = x, y, z
    return pose


class MeasureTests(unittest.TestCase):
    def setUp(self):
        depth = np.ones((128, 128)); depth[40:80, 40:80] = .6
        self.cam = camera(depth)
        self.mask = np.zeros((128, 128), bool); self.mask[40:80, 40:80] = True

    def test_mask_bleeding_onto_background_does_not_move_the_state(self):
        bleed = self.mask.copy(); bleed[38:82, 38:82] = True
        clean = measure({'c': self.cam}, {'c': self.mask})
        dirty = measure({'c': self.cam}, {'c': bleed})
        np.testing.assert_allclose(dirty.center, clean.center, atol=1e-6)
        self.assertLess(abs(dirty.top - clean.top), 1e-6)

    def test_robot_pixels_are_excluded(self):
        robot = np.zeros_like(self.mask); robot[40:80, 40:70] = True
        state = measure({'c': self.cam}, {'c': self.mask}, {'c': robot})
        self.assertGreater(state.points[:, 0].min(), 0)

    def test_too_few_points_is_unknown(self):
        tiny = np.zeros_like(self.mask); tiny[50:54, 50:54] = True
        self.assertIsNone(measure({'c': self.cam}, {'c': tiny}))
        self.assertIsNone(measure({'c': self.cam}, {'c': None}))

    def test_erode_shrinks_by_one_pixel(self):
        self.assertEqual(int(erode(self.mask).sum()), 38*38)


class GripperMaskTests(unittest.TestCase):
    def test_masks_points_between_and_above_the_fingers_only(self):
        # A wall 0.5 m in front of an opencv camera; the grip site on the wall, axes
        # aligned with the camera's.
        depth = np.full((128, 128), .5)
        cam = camera(depth)
        grip = np.eye(4); grip[:3, 3] = 0, 0, .5
        mask = gripper_mask(cam, grip, .04)
        self.assertTrue(mask[64, 64])                    # on the grip site
        self.assertFalse(mask[64, 64 + 60])              # 10 cm along the opening axis: outside
        far = gripper_mask(cam, grip @ grip_offset(.3), .04)
        self.assertFalse(far.any())


def grip_offset(dx):
    pose = np.eye(4); pose[0, 3] = dx
    return pose


class TouchTests(unittest.TestCase):
    def test_finger_gap_and_object_between_fingers(self):
        self.assertAlmostEqual(finger_gap([.0115, -.0115]), .023)
        self.assertEqual(fingers_on_object([.023, .023]).answer, YES)
        self.assertEqual(fingers_on_object([.023, .001]).answer, NO)
        self.assertEqual(fingers_on_object([.0769]).answer, YES)    # a 77 mm can still counts
        self.assertEqual(fingers_on_object([.079]).answer, UNKNOWN)  # never closed: not a reading
        self.assertEqual(fingers_on_object([.0036]).answer, UNKNOWN) # too thin to tell
        self.assertEqual(fingers_on_object([]).answer, UNKNOWN)

    def test_drop_snaps_fingers_but_slow_creep_does_not(self):
        creep = DropDetector()
        for gap in np.linspace(.0416, .0375, 40):   # object turning in the hand
            self.assertEqual(creep.update(gap).answer, YES)
        drop = DropDetector()
        answers = [drop.update(g, step).answer for step, g in enumerate([.0408, .0408, .0245, .0147, .0091, .0060])]
        self.assertEqual(answers[:2], [YES, YES])
        self.assertEqual(answers[2:], [NO] * 4)
        self.assertEqual(drop.dropped_at, 2)

    def test_fully_closed_for_two_steps_is_a_drop(self):
        detector = DropDetector()
        self.assertEqual(detector.update(.0025).answer, YES)
        self.assertEqual(detector.update(.0024).answer, NO)


class HybridGraspTests(unittest.TestCase):
    hand_closed, hand_lifted, rise = np.array([0, 0, .05]), np.array([0, 0, .13]), .08
    resting = box([0, 0, .05], [.06, .06, .1])                 # named object under the hand at the start
    neighbour = box([.25, 0, .05], [.06, .06, .1])             # named object elsewhere
    risen = box([0, 0, .13], [.06, .06, .1])

    def ident(self, rest, before, after):
        return identity_check([rest], [before], [after], self.hand_closed, self.hand_lifted, self.rise)

    def test_three_agreeing_looks_decide(self):
        self.assertEqual(self.ident(self.resting, self.resting, self.risen).answer, YES)
        self.assertEqual(self.ident(self.neighbour, self.neighbour, self.neighbour).answer, NO)

    def test_disagreeing_looks_are_unknown(self):
        # Before the grasp a mislabelled point lands on the object at the hand, but
        # the named object rests elsewhere and never rose: not a YES.
        self.assertEqual(self.ident(self.neighbour, self.resting, self.neighbour).answer, UNKNOWN)
        # Pushed since the start: the resting look disagrees, not a NO.
        self.assertEqual(self.ident(self.neighbour, self.resting, self.risen).answer, UNKNOWN)
        self.assertEqual(identity_check([], [self.resting], [self.risen], self.hand_closed, self.hand_lifted,
                                        self.rise).answer, UNKNOWN)

    def test_stray_measurement_far_away_is_not_stayed(self):
        stray = box([1.2, .5, .05], [.06, .06, .1])
        verdict = self.ident(self.neighbour, self.neighbour, stray)
        self.assertEqual(verdict.answer, UNKNOWN)
        self.assertIsNone(verdict.values["votes"]["after"])

    def test_any_instance_of_a_plural_noun(self):
        # "both moka pots": one instance at the hand is enough.
        verdict = identity_check([self.neighbour, self.resting], [self.resting, self.neighbour],
                                 [self.neighbour, self.risen], self.hand_closed, self.hand_lifted, self.rise)
        self.assertEqual(verdict.answer, YES)

    def test_touch_decides_empty_and_not_lifted(self):
        yes = self.ident(self.resting, self.resting, self.risen)
        self.assertEqual(hybrid_grasp_check([.02, .02], .09, yes).answer, YES)
        self.assertEqual(hybrid_grasp_check([.001, .001], .09, yes).answer, NO)
        self.assertEqual(hybrid_grasp_check([.02, .02], .01, yes).answer, UNKNOWN)
        self.assertEqual(hybrid_grasp_check([.0035, .0035], .09, yes).answer, UNKNOWN)
        no = self.ident(self.neighbour, self.neighbour, self.neighbour)
        self.assertEqual(hybrid_grasp_check([.02, .02], .09, no).answer, NO)
        self.assertEqual(hybrid_grasp_check([.02, .02], .09, None).answer, UNKNOWN)


class RelationTests(unittest.TestCase):
    def test_on_and_in(self):
        plate = box([0, 0, .01], [.2, .2, .02])
        mug_on = box([.02, 0, .07], [.08, .08, .1])
        mug_off = box([.2, 0, .07], [.08, .08, .1])
        mug_held = box([0, 0, .2], [.08, .08, .1])
        self.assertEqual(relation_check(mug_on, plate, 'on').answer, YES)
        self.assertEqual(relation_check(mug_off, plate, 'on').answer, NO)
        self.assertEqual(relation_check(mug_held, plate, 'on').answer, NO)
        basket = box([0, 0, .06], [.25, .2, .12])
        can_in = box([0, 0, .05], [.06, .06, .08])
        can_out = box([.3, 0, .05], [.06, .06, .08])
        self.assertEqual(relation_check(can_in, basket, 'in').answer, YES)
        self.assertEqual(relation_check(can_out, basket, 'in').answer, NO)
        self.assertEqual(relation_check(None, basket, 'in').answer, UNKNOWN)

    def test_beside_a_thin_plate_is_not_on_it(self):
        plate = box([0, 0, .0075], [.18, .18, .015])
        # On the table, its edge overlapping the plate's rim: the height is within noise of "on".
        beside = box([.12, 0, .05], [.08, .08, .09])
        self.assertNotEqual(relation_check(beside, plate, 'on').answer, YES)
        half = box([.09, 0, .06], [.08, .08, .09])
        self.assertEqual(relation_check(half, plate, 'on').answer, UNKNOWN)

    def test_object_and_destination_segmented_as_one_blob_is_unknown(self):
        # Seen live: the mug and its plate segmented together for both the object
        # and the destination; the height test then read a mug on a plate as "not on".
        plate = box([0, 0, .0075], [.18, .18, .015])
        mug = box([0, 0, .06], [.08, .08, .09])
        blob = ObjectState.from_points(np.concatenate([plate.points, mug.points]))
        self.assertEqual(relation_check(blob, blob, 'on').answer, UNKNOWN)
        self.assertEqual(relation_check(mug, plate, 'on').answer, YES)


def cube(center, size=.04, n=300, seed=0):
    rng = np.random.default_rng(seed)
    return ObjectState.from_points(np.asarray(center, float) + (rng.random((n, 3)) - .5) * size)


def closing_plan(steps, horizon=50, close_at=None, gripper_open=-1.):
    """A plan of constant per-step commands that closes the fingers at `close_at`."""
    plan = np.zeros((horizon, 7), np.float32)
    plan[:, :3] = steps
    plan[:, 6] = gripper_open
    if close_at is not None:
        plan[close_at:, 6] = 1.
    return plan


# ----------------------------------------------------------------- arithmetic


# ----------------------------------------------------------------- grasp geometry

def ring(center, radius=.045, height=.09, wall=.004, n=4000, seed=0):
    """A mug-like hollow cylinder (wall + bottom), as surface points."""
    rng = np.random.default_rng(seed)
    angle = rng.random(n) * 2 * np.pi
    r = radius - rng.random(n) * wall
    z = rng.random(n) * height
    side = np.c_[r * np.cos(angle), r * np.sin(angle), z]
    floor = rng.random((n // 4, 2)) * 2 - 1
    floor = floor[np.linalg.norm(floor, axis=1) < 1] * (radius - wall)
    return ObjectState.from_points(np.r_[side, np.c_[floor, np.zeros(len(floor))]] + np.asarray(center))


def slab(center, length=.12, width=.03, height=.05, angle=np.pi / 4, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    local = (rng.random((n, 3)) - .5) * (length, width, height)
    c, s = np.cos(angle), np.sin(angle)
    return ObjectState.from_points(local @ np.array(((c, s, 0), (-s, c, 0), (0, 0, 1))) + np.asarray(center))


class GraspGeometryTests(unittest.TestCase):
    OPEN = .078

    def test_a_small_solid_closes_at_its_centre(self):
        can = cube((0, 0, .03), size=.05, n=3000)
        z = can.top - .02
        self.assertTrue(closing_line(can.points, (0, 0), (1, 0), z, self.OPEN).yes)

    def test_the_empty_middle_of_a_mug_is_not_a_grasp_but_its_wall_is(self):
        mug = ring((0, 0, 0))
        z = mug.top - .03
        middle = closing_line(mug.points, (0, 0), (1, 0), z, self.OPEN)
        self.assertTrue(middle.no)
        self.assertTrue(closing_line(mug.points, (.043, 0), (1, 0), z, self.OPEN).yes)    # radial, on the wall
        point, axis = material_grasps(mug, self.OPEN)[0]
        r = np.linalg.norm(point[:2])
        self.assertGreater(r, .015)                                         # not the empty middle
        self.assertGreater(r + self.OPEN / 2, .045)                         # the fingers straddle the wall
        radial = point[:2] / np.linalg.norm(point[:2])
        self.assertGreater(abs(float(axis @ radial)), .85)                  # closing across the wall

    def test_a_long_box_turned_45_degrees_is_closed_across_its_short_side(self):
        box_ = slab((0, 0, .025))
        _, long_axis, short_axis = footprint_axes(box_.points)
        self.assertGreater(abs(short_axis @ np.array((-1, 1)) / np.sqrt(2)), .95)
        point, axis = material_grasps(box_, self.OPEN)[0]
        self.assertLess(np.linalg.norm(point[:2]), .02)
        self.assertGreater(abs(float(axis @ short_axis)), .95)
        z = box_.top - .02
        self.assertTrue(closing_line(box_.points, (0, 0), long_axis, z, self.OPEN).no)

    def look(self, depth_at_centre, background):
        """A camera at the origin looking down +z; fingers open along x, tips at z = .5."""
        depth = np.full((128, 128), background, np.float32)
        depth[60:68, 60:68] = depth_at_centre
        grip_pose = np.eye(4); grip_pose[2, 3] = .5
        return between_fingers({"c": camera(depth)}, grip_pose, .07, floor_z=-1.)

    def test_look_before_closing(self):
        self.assertTrue(self.look(.495, 1.0).yes)        # something between the fingertips
        self.assertTrue(self.look(1.0, 1.0).no)          # the camera sees past the gap
        self.assertEqual(self.look(.3, .3).answer, UNKNOWN)   # something in front hides the gap

    def test_the_grip_frame_is_measured_in_any_hand_frame(self):
        rng = np.random.default_rng(0)
        gap = .078

        def gripper(world_grip):
            """Two fingers either side of the fingertip point and a wider hand behind them."""
            local = np.r_[np.c_[rng.uniform(-.01, .01, (300, 1)) + gap / 2, rng.uniform(-.01, .01, (300, 1)),
                                rng.uniform(-.05, 0., (300, 1))],
                          np.c_[rng.uniform(-.01, .01, (300, 1)) - gap / 2, rng.uniform(-.01, .01, (300, 1)),
                                rng.uniform(-.05, 0., (300, 1))],
                          np.c_[rng.uniform(-.1, .1, (900, 1)), rng.uniform(-.03, .03, (900, 1)),
                                rng.uniform(-.13, -.06, (900, 1))]]
            return local @ world_grip.T + (.1, .2, .5)

        world_grip = np.array(((0., 1., 0.), (1., 0., 0.), (0., 0., -1.)))      # pointing down
        c, s_ = np.cos(.7), np.sin(.7)
        for grip_in_hand in (PANDA, np.array(((0., 0., 1.), (1., 0., 0.), (0., 1., 0.))),
                             np.array(((c, -s_, 0.), (s_, c, 0.), (0., 0., 1.)))):   # unlike Panda's; a 40-degree mount
            hand = world_grip @ grip_in_hand.T
            frame, _ = grip_frame(gripper(world_grip), hand, (.1, .2, .5), gap)
            self.assertIsNotNone(frame)
            np.testing.assert_allclose(frame[:, 2], grip_in_hand[:, 2], atol=1e-6)
            self.assertGreater(abs(frame[:, 0] @ grip_in_hand[:, 0]), .99)
        self.assertIsNone(grip_frame(np.zeros((0, 3)), np.eye(3), (0, 0, 0), gap)[0])

    def test_a_spot_covered_from_above_is_entered_from_the_robot_side(self):
        """A camera 2 m up looking down; a roof at 0.3 m over x < 0.2 (a microwave's top)."""
        def view(roof):
            depth = np.full((128, 128), 2., np.float32)
            if roof:
                depth[:, :64 + 30] = 1.7          # world x < 0.2 under the camera's 300 px focal length
            to_world = np.array(((1., 0, 0, 0), (0, -1., 0, 0), (0, 0, -1., 2.), (0, 0, 0, 1.)), np.float32)
            cam = CameraObservation('c', 'opencv_rdf', np.zeros((128, 128, 3), np.uint8), depth, np.ones((128, 128), bool),
                                    np.array([[300, 0, 64], [0, 300, 64], [0, 0, 1]], np.float32), to_world)
            v = SimpleNamespace(**{f: getattr(cam, f) for f in ("rgb", "depth_m", "depth_valid", "intrinsics",
                                                                "camera_to_world", "optical_convention")})
            v.robot_mask = np.zeros((128, 128), bool)
            return v
        harness = starting.create_harness()
        harness._home = np.array((.6, 0., .9))
        spot = np.array((0., 0., .05))
        for roof, side in ((False, False), (True, True)):
            snap = starting.Snapshot(0, None, np.eye(4) + np.diag((0, 0, 0, 0)), .078, False)
            snap.grip[:3, 3] = (.6, 0., .9)
            snap._view = view(roof)
            entry, from_side = harness._entry(snap, spot, .04, starting.PLACE_ABOVE)
            self.assertEqual(from_side, side)
            if side:       # out towards where the hand started, at the spot's height
                np.testing.assert_allclose(entry, (starting.FRONT, 0., .05 + .04 + starting.RELEASE_HEIGHT), atol=1e-6)
            else:
                np.testing.assert_allclose(entry, (0., 0., .05 + .04 + starting.PLACE_ABOVE), atol=1e-6)


class MotionGainTests(unittest.TestCase):
    def test_learns_the_episode_gain(self):
        gain, position = MotionGain(), np.zeros(3)
        rng = np.random.default_rng(1)
        for _ in range(60):
            action = rng.uniform(-1, 1, 7)
            gain.update(position, action)
            position = position + action[:3] * np.array((.011, .012, .013))
        np.testing.assert_allclose(gain.gain(), (.011, .012, .013), atol=1e-6)

    def test_unknown_until_enough_motion(self):
        gain, position = MotionGain(), np.zeros(3)
        for _ in range(5):
            gain.update(position, np.r_[.5, .5, .5, 0, 0, 0, -1])
            position = position + .006
        self.assertIsNone(gain.gain())

    def test_unmoved_axis_borrows_the_others(self):
        gain, position = MotionGain(), np.zeros(3)
        for _ in range(40):
            gain.update(position, np.r_[.5, .5, 0, 0, 0, 0, -1])
            position = position + np.array((.006, .006, 0.))
        np.testing.assert_allclose(gain.gain(), (.012, .012, .012), atol=1e-9)


class RolloutTests(unittest.TestCase):
    def test_path_and_close_step(self):
        path, close = rollout(np.zeros(3), closing_plan((1., 0., 0.), horizon=10, close_at=4), np.full(3, .01))
        self.assertEqual(close, 4)
        np.testing.assert_allclose(path[close + 1], (.05, 0., 0.))
        self.assertEqual(path.shape, (11, 3))

    def test_never_closes(self):
        _, close = rollout(np.zeros(3), closing_plan((1., 0., 0.), horizon=10), np.full(3, .01))
        self.assertIsNone(close)

    def test_closed_negative_convention(self):
        plan = closing_plan((0., 0., 0.), horizon=6, close_at=2, gripper_open=1.)
        plan[2:, 6] = -1.
        _, close = rollout(np.zeros(3), plan, np.full(3, .01), closed_positive=False)
        self.assertEqual(close, 2)


class ProposalCheckTests(unittest.TestCase):
    target = cube((.30, 0., .05))

    def judge(self, end, fixtures=()):
        plan = closing_plan(np.asarray(end) / 20 / .01, horizon=30, close_at=19)
        path, close = rollout(np.zeros(3), plan, np.full(3, .01))
        return proposal_check(path, close, [self.target], fixtures)

    def test_heading_for_the_named_object(self):
        self.assertEqual(self.judge((.30, 0., .05)).answer, YES)

    def test_heading_elsewhere(self):
        verdict = self.judge((.30, .25, .05))
        self.assertEqual(verdict.answer, NO)
        self.assertGreater(verdict.values["to_target_m"], .2)

    def test_between_is_unknown(self):
        self.assertEqual(self.judge((.30, .07, .05)).answer, UNKNOWN)

    def test_closing_on_a_fixture_is_not_wrong(self):
        self.assertEqual(self.judge((.30, .25, .05), fixtures=[cube((.30, .25, .05))]).answer, UNKNOWN)

    def test_no_close_or_no_target_is_unknown(self):
        path, close = rollout(np.zeros(3), closing_plan((1., 0., 0.), horizon=10), np.full(3, .01))
        self.assertEqual(proposal_check(path, close, [self.target]).answer, UNKNOWN)
        self.assertEqual(proposal_check(path, 3, []).answer, UNKNOWN)


class DecisionTests(unittest.TestCase):
    def test_decisions(self):
        y, n, u = Verdict(YES, ""), Verdict(NO, ""), Verdict(UNKNOWN, "")
        self.assertEqual(proposals_decision([y, u, y]), ("pass", None))
        self.assertEqual(proposals_decision([u, u]), ("pass", None))
        self.assertEqual(proposals_decision([n, u, y, n]), ("adopt", 2))
        self.assertEqual(proposals_decision([n, n, n]), ("steer", None))
        self.assertEqual(proposals_decision([n, u, n]), ("pass", None))
        self.assertEqual(proposals_decision([]), ("pass", None))


# ----------------------------------------------------------------- API and server

class ProposalTypeTests(unittest.TestCase):
    def test_round_trip_and_limits(self):
        observation = libero_warm_up_request().observation
        request = ProposalRequest("r", "s", observation, "do it", samples=3)
        self.assertEqual(ProposalRequest.from_mapping(request.to_mapping()).samples, 3)
        with self.assertRaises(StrictSchemaError):
            ProposalRequest("r", "s", observation, "do it", samples=0)
        result = ProposalResult(np.zeros((2, 5, 7), np.float32))
        self.assertEqual(ProposalResult.from_mapping(result.to_mapping()).plans.shape, (2, 5, 7))
        with self.assertRaises(StrictSchemaError):
            ProposalResult(np.zeros((2, 5, 7)))


class FakeAdapter(Adapter):
    action_spec = LIBERO_DELTA_ACTION_SPEC


class FakePolicy(PolicyServer):
    """Chunks whose values encode the seed they were drawn with."""
    ADAPTERS = {"libero": FakeAdapter}

    @staticmethod
    def _chunk(seed, horizon):
        return np.random.default_rng(seed).uniform(-1, 1, (horizon, 7)).astype(np.float32)

    def infer(self, session, request):
        chunk = self._chunk(deterministic_seed(session.policy_seed, session.call_index), 3)
        return chunk, chunk

    def plan(self, session, request, proposal_index):
        return self._chunk(deterministic_seed(session.policy_seed, session.call_index, proposal_index), 8)


class ServerProposalTests(unittest.TestCase):
    def run_episode(self, propose):
        server = FakePolicy()
        server.reset({"policy_seed": 7, "adapter": "libero", "task": "t"}, "s", "reset")
        base = libero_warm_up_request()
        actions, plans = [], []
        for step in range(7):
            observation = replace(base.observation, episode_id="e", step_index=step)
            request = replace(base, request_id=f"act-{step}", session_id="s", observation=observation, refresh=step == 0)
            if propose:
                proposal = ProposalRequest(f"act-{step}", "s", observation, "task", samples=2)
                plans.append(server.propose(proposal.to_mapping(), "s", f"act-{step}")["plans"])
            actions.append(ActionChunk.from_mapping(server.act(request.to_mapping(), "s", f"act-{step}")).values)
        return np.concatenate(actions), plans

    def test_proposals_do_not_touch_the_episode_stream(self):
        alone, _ = self.run_episode(False)
        asked, plans = self.run_episode(True)
        np.testing.assert_array_equal(alone, asked)
        self.assertEqual(plans[0].shape, (2, 8, 7))
        flat = np.concatenate(plans).reshape(-1, 8 * 7)
        self.assertEqual(len(np.unique(flat, axis=0)), len(flat))   # every proposal has its own noise

    def test_proposal_identity_must_match(self):
        server = FakePolicy()
        server.reset({"policy_seed": 7, "adapter": "libero", "task": "t"}, "s", "reset")
        proposal = ProposalRequest("a", "s", libero_warm_up_request().observation, "task")
        with self.assertRaises(StrictSchemaError):
            server.propose(proposal.to_mapping(), "s", "b")


# ----------------------------------------------------------------- the starting harness

TARGET = np.array((.40, .20, .05))
DOWN = (1., 0., 0., 0.)   # xyzw: fingertips pointing down
MOVE = np.array((.012, .012, .012))  # simulated metres per action unit


TURN = .1   # simulated radians per unit of the turn command
PANDA = np.array(((0., 1., 0.), (-1., 0., 0.), (0., 0., 1.)))   # LIBERO's grip frame in its hand frame, as measured


def observation(step, hand, gap=.078, depth=True, yaw=0.):
    base = libero_warm_up_request().observation
    image = np.zeros((64, 64, 3), np.uint8)
    if depth:
        camera = CameraObservation("main", "opencv_rdf", image, np.ones((64, 64), np.float32), np.ones((64, 64), bool),
                                   np.array([[60, 0, 32], [0, 60, 32], [0, 0, 1]], np.float32), np.eye(4, dtype=np.float32))
    else:
        camera = CameraObservation("main", "opencv_rdf", image, None, None, None, None)
    pose, fingers = base.proprioception.vectors
    pose = replace(pose, values=np.r_[hand, np.cos(yaw / 2), np.sin(yaw / 2), 0., 0.].astype(np.float32))
    fingers = replace(fingers, values=np.array((gap / 2, -gap / 2), np.float32))
    return replace(base, episode_id="e", step_index=step, cameras={"main": camera},
                   proprioception=RobotProprioception((pose, fingers)))


class FakeTools:
    def __init__(self, plans, policy_action, vision_text=""):
        self.plans, self.policy_action, self.vision_text = plans, policy_action, vision_text
        self.events, self.refreshes, self.proposals = [], [], 0

    def has(self, capability):
        return capability in ("vla", "vision", "detection", "segmentation")

    def record(self, event_type, status, detail, capability=None, result=None):
        self.events.append((event_type, detail, result))

    def vision(self, request):
        return SimpleNamespace(text=self.vision_text)

    def vla(self, request):
        self.refreshes.append(request.refresh)
        step = request.observation.step_index
        action = self.policy_action(step) if callable(self.policy_action) else self.policy_action
        return ActionChunk(request.request_id, request.session_id, step,
                           LIBERO_DELTA_ACTION_SPEC, np.asarray(action, np.float32).reshape(1, 7), 1)

    def vla_propose(self, request):
        self.proposals += 1
        return ProposalResult(np.asarray(self.plans(request.observation), np.float32))


def heading(observation_, end, close_at=30, horizon=50):
    """A plan from the current hand that closes the fingers at `end`."""
    pose = next(v for v in observation_.proprioception.vectors if v.spec.quantity == "end_effector_pose")
    hand = np.asarray(pose.values[:3], float)
    step = (np.asarray(end) - hand) / (close_at + 1) / MOVE
    return closing_plan(np.clip(step, -1, 1), horizon=horizon, close_at=close_at)


PLATE = cube((.60, -.10, .02), size=.12, seed=1)
WRONG = np.array((.20, -.30, .05))
STILL_OPEN = (0, 0, 0, 0, 0, 0, -1)


def make_harness(world=None, order=(("object", "mug"),), carry=None):
    """A harness whose perception is a lookup: `world` maps a noun to where it is now."""
    harness = starting.create_harness()
    world = world if world is not None else {"mug": cube(TARGET)}

    def ground(tools, instruction, snap):
        harness._objects = [{"object": "mug", "destination": "plate", "relation": "on", "count": 1}]
        harness._order = list(order)
        harness._rest = {"mug": [cube(TARGET)]}
        if carry is not None:
            harness._carry = {"noun": "mug", "drop": DropDetector(), "hang": carry, "guided": False, "dest": None,
                              "since": None, "scripted": False}
    harness._ground = ground

    def locate(tools, view, noun, instruction, phrase=None, with_masks=False):
        found = [PLATE] if phrase else [world[noun]]
        return (found, [], [None]) if with_masks else (found, [])
    harness._locate = locate
    harness._released_object = lambda tools, view, point: world["mug"]
    harness._look = lambda tools, observation_, snap, script: "close"     # tested on its own below
    harness._grip_frame = lambda cameras, hand, gap: (PANDA, {})           # the fake scene shows no gripper
    return harness


def drive(harness, tools, steps, hand=(0., 0., .30), start=0, yaws=None):
    hand, sent, hands, yaw = np.asarray(hand, float), [], [], 0.
    for step in range(start, start + steps):
        obs = observation(step, hand, yaw=yaw)
        result = harness.act(StepRequest(f"r{step}", "s", obs, LIBERO_DELTA_ACTION_SPEC), tools)
        values = np.asarray(result.values[0], float)
        sent.append(values)
        hands.append(hand)
        if yaws is not None:
            hand_pose = harness._robot(obs)[0]
            hand_pose[:3, :3] = hand_pose[:3, :3] @ harness._grip_from_hand
            yaws.append(harness._finger_yaw(hand_pose))
        hand = hand + values[:3] * MOVE
        yaw = yaw + values[5] * TURN
    return np.array(sent), np.array(hands)


def hover_over(state):
    return np.r_[(state.low + state.high) / 2, state.top + starting.ABOVE]


class GroundedHarnessTests(unittest.TestCase):
    def kinds(self, tools):
        return [kind for kind, _, _ in tools.events]

    def results(self, tools, kind):
        return [(detail, result) for k, detail, result in tools.events if k == "framework_" + kind]

    def handback(self, tools):
        return next(i for i, (k, d, _) in enumerate(tools.events) if k == "framework_handback")

    def test_approaches_the_named_object_then_the_policy_grasps(self):
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, STILL_OPEN)
        sent, hands = drive(make_harness(), tools, 110)
        self.assertEqual(self.kinds(tools)[:2], ["framework_parts", "framework_approach"])
        self.assertIn("framework_handback", self.kinds(tools))
        moved = np.flatnonzero(np.abs(sent - STILL_OPEN).max(axis=1) > 1e-6)
        # The harness moved the hand above the mug; from there the policy's own actions run.
        self.assertLess(np.linalg.norm(hands[moved[-1] + 1] - hover_over(cube(TARGET))), .03)
        np.testing.assert_allclose(sent[moved[-1] + 1:], np.tile(STILL_OPEN, (110 - moved[-1] - 1, 1)))
        self.assertGreater(tools.proposals, 0)
        self.assertNotIn("framework_steer", self.kinds(tools))

    def test_policy_leaving_the_object_is_taken_over_by_a_scripted_grasp(self):
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, (.5, -.5, 0, 0, 0, 0, -1))
        harness = make_harness()
        sent, hands = drive(harness, tools, 260)
        steers = self.results(tools, "steer")
        self.assertIn("the hand left the named objects", steers[0][0])
        self.assertEqual(steers[0][1]["grasp_source"], "object shape")
        closed = np.flatnonzero(sent[:, 6] > 0)
        first = closed[:np.argmax(np.diff(np.r_[closed, 10 ** 6]) > 1) + 1]   # the first closed run
        expected = np.asarray(steers[0][1]["grasp_point"])
        self.assertLess(np.linalg.norm(hands[first[0]] - expected), .02)
        # Each scripted attempt on the mug used a grasp not tried before.
        points = [tuple(r["grasp_point"]) + (r["closing_axis_deg"],) for _, r in steers if r and "grasp_point" in r]
        self.assertEqual(len(points), len(set(points)))
        self.assertGreater(hands[first[-1]][2] - hands[first[0]][2], .05)
        # The fake fingers never hold anything, so the harness tries again, a bounded number of times.
        self.assertEqual(len(self.results(tools, "approach")), starting.MAX_APPROACHES)

    def test_a_missed_policy_grasp_is_followed_by_a_scripted_grasp_not_a_new_approach(self):
        policy = lambda step: (0, 0, 0, 0, 0, 0, 1 if 90 <= step < 100 else -1)   # closes on nothing, reopens
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, policy)
        drive(make_harness(), tools, 130)
        kinds = [k for k in self.kinds(tools) if k in ("framework_approach", "framework_steer")]
        self.assertEqual(kinds[:2], ["framework_approach", "framework_steer"])
        self.assertIn("the policy's grasp missed", self.results(tools, "steer")[0][0])

    def test_the_wrist_turns_to_the_chosen_closing_axis_before_the_grasp(self):
        long_box = slab(TARGET, length=.12, width=.03, height=.04, angle=np.radians(60))
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, (.5, -.5, 0, 0, 0, 0, -1))
        harness = make_harness({"mug": long_box})
        harness._ground_original = harness._ground
        def ground(tools_, instruction, snap):
            harness._ground_original(tools_, instruction, snap)
            harness._rest = {"mug": [long_box]}
        harness._ground = ground
        yaws = []
        sent, _ = drive(harness, tools, 200, yaws=yaws)
        steer = next(r for _, r in self.results(tools, "steer") if r and "grasp_point" in r)
        _, _, short = footprint_axes(long_box.points)
        wanted = np.arctan2(short[1], short[0])
        self.assertLess(abs(np.degrees(starting._wrap_half(np.radians(steer["closing_axis_deg"]) - wanted))), 1.)
        close = int(np.flatnonzero(sent[:, 6] > 0)[0])
        self.assertLess(abs(np.degrees(starting._wrap_half(yaws[close] - wanted))), 6.)

    def test_look_before_closing_adjusts_once_then_leaves_the_grasp_to_the_policy(self):
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, (.5, -.5, 0, 0, 0, 0, -1))
        harness = make_harness()
        del harness._look                                     # the real look, with an empty gap
        looks = []
        original = starting.between_fingers
        starting.between_fingers = lambda *a: looks.append(1) or Verdict(NO, "nothing between the fingertips", {})
        try:
            sent, _ = drive(harness, tools, 200)
        finally:
            starting.between_fingers = original
        self.assertGreaterEqual(len(looks), 2)
        kinds = self.kinds(tools)
        self.assertIn("framework_look", kinds)
        details = [d for k, d, _ in tools.events if k == "framework_steer"]
        self.assertTrue(any("moving to another grasp" in d for d in details))
        self.assertTrue(any("not closed" in d for k, d, _ in tools.events if k == "framework_handback"))
        # The script never closed the fingers: the policy's own (open) actions follow.
        self.assertFalse(np.any(sent[:, 6] > 0))

    def test_a_policy_without_proposals_switches_off_only_the_plan_check(self):
        tools = FakeTools(lambda o: [], STILL_OPEN)
        def refuse(request):
            raise RuntimeError("policy_propose is not supported by this policy")
        tools.vla_propose = refuse
        harness = make_harness()
        drive(harness, tools, 110)
        kinds = self.kinds(tools)
        self.assertIn("framework_approach", kinds)
        self.assertIn("framework_part_off", kinds)
        self.assertNotIn("framework_error", kinds)
        self.assertTrue(harness._parts["proposals"].startswith("off"))

    def test_the_parts_that_run_are_reported_at_the_start(self):
        tools = FakeTools(lambda o: [], STILL_OPEN)
        drive(make_harness(), tools, 1)
        (_, parts), = self.results(tools, "parts")
        self.assertEqual(parts["wrist turn"], "on")
        self.assertTrue(parts["pointing"].startswith("off: no pointing tool"))
        self.assertTrue(parts["grasp model"].startswith("off"))

    def test_objects_not_found_are_reported(self):
        tools = FakeTools(lambda o: [], STILL_OPEN, vision_text='[{"object": "mug", "destination": "plate", "relation": "on"}]')
        tools.detect = lambda request: SimpleNamespace(detections=())
        harness = starting.create_harness()
        harness.act(StepRequest("r0", "s", observation(0, np.zeros(3) + (0, 0, .3)), LIBERO_DELTA_ACTION_SPEC), tools)
        self.assertIn("framework_not_found", self.kinds(tools))

    def test_every_proposal_heading_elsewhere_is_taken_over(self):
        wrong = TARGET + (0., .30, 0.)
        tools = FakeTools(lambda o: [heading(o, wrong)] * 4, STILL_OPEN)
        drive(make_harness(), tools, 120)
        steers = self.results(tools, "steer")
        self.assertIn("every proposal heads away", steers[0][0])

    def test_adopts_the_proposal_that_heads_right(self):
        wrong = TARGET + (0., .30, 0.)
        tools = FakeTools(lambda o: [heading(o, wrong), heading(o, TARGET), heading(o, wrong), heading(o, wrong)],
                          STILL_OPEN)
        drive(make_harness(), tools, 100)
        adopted = self.results(tools, "adopt")
        self.assertTrue(adopted)
        self.assertEqual(adopted[0][1]["adopted"], 1)
        self.assertIn(True, tools.refreshes[1:])

    def test_carries_above_the_destination_and_places_by_script_when_the_policy_wanders(self):
        hang = .03
        tools = FakeTools(lambda o: [], (.5, .5, 0, 0, 0, 0, 1))      # the policy carries it elsewhere, closed
        harness = make_harness(carry=hang)
        sent, hands = drive(harness, tools, 200, hand=(.30, .10, .25))
        (_, transport), = [r for r in self.results(tools, "transport")]
        centre = (PLATE.low + PLATE.high) / 2
        np.testing.assert_allclose(transport["hover"], np.r_[centre, PLATE.top + hang + starting.PLACE_ABOVE], atol=1e-3)
        self.assertEqual(len(self.results(tools, "place")), 1)
        opened = next(i for i in range(1, len(sent)) if sent[i - 1, 6] > 0 and sent[i, 6] < 0)
        # Released over the plate's footprint, the carried object's bottom just above the plate.
        self.assertLess(np.linalg.norm(hands[opened][:2] - centre), .02)
        self.assertLess(abs(hands[opened][2] - (PLATE.top + hang + starting.RELEASE_HEIGHT)), .02)

    def test_a_covered_spot_is_placed_into_from_the_side_and_left_the_same_way(self):
        hang = .03
        tools = FakeTools(lambda o: [], (-.5, .5, 0, 0, 0, 0, 1))     # the policy carries it elsewhere, closed
        harness = make_harness(carry=hang)
        oven = box((.60, -.10, .15), (.25, .25, .30), n=2000)             # taller than TALL
        inside = np.array((.60, -.10, .05))
        harness._destination = lambda tools_, view, instruction, noun: oven
        harness._spot = lambda tools_, view, prompt, within=None: inside
        harness._entry = lambda snap, spot, hang_, clear: (spot + (-starting.FRONT, 0., hang_ + starting.RELEASE_HEIGHT), True)
        sent, hands = drive(harness, tools, 260, hand=(.30, .10, .45))
        (_, transport), = self.results(tools, "transport")
        self.assertTrue(transport["from_side"])
        entry = np.asarray(transport["hover"])
        opened = next(i for i in range(1, len(sent)) if sent[i - 1, 6] > 0 and sent[i, 6] < 0)
        self.assertLess(np.linalg.norm(hands[opened] - (inside + (0., 0., hang + starting.RELEASE_HEIGHT))), .02)
        # In and out level, the way it came: never lifted inside.
        last = int(np.flatnonzero(np.abs(sent - tools.policy_action).max(axis=1) > 1e-6)[-1])
        self.assertLess(np.abs(hands[opened:last + 1, 2] - entry[2]).max(), .03)
        self.assertLess(np.linalg.norm(hands[last] - entry), .03)

    def test_the_hand_is_brought_near_a_fixture_then_the_policy_operates_it(self):
        knob = np.array((.50, .20, .10))
        policy = lambda step: (0, 0, 0, 0, 0, 0, -1)
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, policy)
        harness = make_harness(order=(("fixture", "stove"), ("object", "mug")))
        harness._spot = lambda tools_, view, prompt, within=None: knob
        harness._entry = lambda snap, spot, hang_, clear: (spot + (0., 0., clear), False)
        sent, hands = drive(harness, tools, 80, hand=(.3, 0., .4))
        approach, = [r for _, r in self.results(tools, "approach") if r.get("fixture") == "stove"]
        np.testing.assert_allclose(approach["hover"], knob + (0., 0., starting.ABOVE), atol=1e-6)
        handback = self.handback(tools)
        moved = np.flatnonzero(np.abs(sent - policy(0)).max(axis=1) > 1e-6)
        self.assertLess(np.linalg.norm(hands[moved[-1] + 1] - (knob + (0., 0., starting.ABOVE))), .03)
        self.assertGreater(handback, 0)

    def test_a_release_off_the_destination_is_corrected(self):
        world = {"mug": cube(WRONG)}                                 # it lies beside the plate
        tools = FakeTools(lambda o: [], STILL_OPEN)
        harness = make_harness(world)
        harness._controller = starting.make_controller(LIBERO_DELTA_ACTION_SPEC)
        harness._ground(tools, "", None)
        snap = starting.Snapshot(40, None, np.eye(4), .078, False)
        snap._view = SimpleNamespace()
        for attempt in (1, 2):
            harness._goal = {"noun": "mug", "open_step": 0, "hand": WRONG + (0, 0, .05), "looks": [NO]}
            harness._goal_look(tools, SimpleNamespace(instruction=""), snap)
            if attempt == 1:
                self.assertIn("framework_correct", self.kinds(tools))
                self.assertEqual(harness._current(), ("object", "mug"))   # still to do: approached again
                self.assertEqual(len(harness._seen["mug"]), 1)
        self.assertEqual(harness._finished, ["mug"])                     # corrections spent
        self.assertFalse(any("verified at its destination" in d for k, d, _ in tools.events if k == "framework_finished"))

    def test_the_correction_approaches_where_the_object_now_lies(self):
        world = {"mug": cube(TARGET)}
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, STILL_OPEN)
        harness = make_harness(world)
        drive(harness, tools, 3)
        world["mug"] = cube(WRONG)          # released beside the plate; the goal check asked for a correction
        harness._target = harness._script = None
        drive(harness, tools, 1, start=3)
        approaches = self.results(tools, "approach")
        self.assertTrue(np.allclose(approaches[-1][1]["hover"], hover_over(cube(WRONG)), atol=1e-3))

    def test_a_fixture_named_first_is_left_to_the_policy_until_it_lets_go(self):
        policy = lambda step: (0, 0, 0, 0, 0, 0, 1 if 10 <= step < 20 else -1)
        tools = FakeTools(lambda o: [heading(o, TARGET)] * 4, policy)
        harness = make_harness(order=(("fixture", "stove"), ("object", "mug")))
        sent, _ = drive(harness, tools, 30)
        np.testing.assert_allclose(sent[:20], [policy(s) for s in range(20)])
        self.assertEqual(harness._fixtures_done, ["stove"])
        self.assertIn("framework_approach", self.kinds(tools))

    def test_reads_the_order_and_both_of_a_noun(self):
        harness = starting.create_harness()
        text = ('[{"object": "stove", "destination": "", "relation": "other"},'
                ' {"object": "moka pot", "destination": "stove", "relation": "on"}]')
        objects, fixtures, order, _ = harness._read_instruction(
            FakeTools(None, None, text), "turn on the stove and put the moka pot on it", np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(order, [("fixture", "stove"), ("object", "moka pot")])
        self.assertEqual(objects[0]["count"], 1)
        text = '[{"object": "moka pot", "destination": "stove", "relation": "on"}]'
        objects, _, _, _ = harness._read_instruction(FakeTools(None, None, text), "put both moka pots on the stove", np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(objects[0]["count"], 2)

    def test_scripted_moves_end_holding_not_on_the_stale_policy_action(self):
        harness = make_harness()
        harness._controller = starting.make_controller(LIBERO_DELTA_ACTION_SPEC)
        harness._script = {"what": "scripted grasp", "noun": "mug", "steps": 0,
                           "phases": [{"kind": "hold", "closed": True, "steps": 0}]}
        tools = FakeTools(lambda o: [], STILL_OPEN)
        snap = starting.Snapshot(5, None, np.eye(4), .03, True)
        values = harness._script_step(tools, observation(5, np.zeros(3)), snap)
        self.assertGreater(values[6], 0)          # still closed
        self.assertTrue(harness._refresh)
        self.assertIsNone(harness._script)

    def test_without_depth_the_policy_passes_through(self):
        tools = FakeTools(lambda o: [], (.5, 0, 0, 0, 0, 0, -1))
        harness = starting.create_harness()
        obs = observation(0, np.zeros(3), depth=False)
        result = harness.act(StepRequest("r0", "s", obs, LIBERO_DELTA_ACTION_SPEC), tools)
        np.testing.assert_array_equal(result.values[0], tools.policy_action)
        self.assertEqual(self.kinds(tools), ["framework_off"])



if __name__ == '__main__':
    unittest.main()
