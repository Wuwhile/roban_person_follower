import unittest
from dataclasses import replace
from threading import RLock
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from roban_person_follower.bodyhub import OWNER, BodyHub, HeadFeedbackRejected
from roban_person_follower.motion_policy import Corridor, CorridorCheck, FollowMotion, MotionSettings, Perception
from roban_person_follower.motion_session import MotionSession


class CorridorTest(unittest.TestCase):
    def setUp(self):
        cfg = MotionSettings(camera_pitch_deg=22)
        self.check = CorridorCheck(cfg, [600,0,320,0,0,600,240,0,0,0,1,0], 640, 480)

    def test_body_front_stop_with_clear_distinct_from_invalid(self):
        far = np.full((480,640), 2100, dtype=np.uint16)
        self.assertEqual(self.check.measure(far), Corridor(True, False))
        blocked = far.copy()
        blocked[170:290, 260:380] = 740
        self.assertEqual(self.check.measure(blocked), Corridor(True, True))
        far[:, :320] = 0
        self.assertEqual(self.check.measure(far), Corridor(False, False))

    def test_corridor_geometry_outside_image_disables_forward(self):
        cfg = MotionSettings(camera_pitch_deg=-10)
        check = CorridorCheck(cfg, [600,0,320,0,0,600,240,0,0,0,1,0], 640, 480)
        self.assertEqual(check.measure(np.full((480,640), 2500, dtype=np.uint16)),
                         Corridor(False, False))

    def test_lateral_camera_offset_places_obstacle_relative_to_torso(self):
        frame = np.full((480,640), 2100, dtype=np.uint16)
        frame[196:248, 488:512] = 740
        projection = [600,0,320,0,0,600,240,0,0,0,1,0]
        cfg = MotionSettings(camera_pitch_deg=22, camera_lateral_m=.06)
        check = CorridorCheck(cfg, projection, 640, 480)
        self.assertEqual(self.check.measure(frame), Corridor(True, True))
        self.assertEqual(check.measure(frame), Corridor(True, False))


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.policy = FollowMotion(MotionSettings(), 1.3, 1.7)

    def sample(self, now, bearing=0, distance=2, visible=True, blocked=False):
        return Perception(now, True, distance, bearing, Corridor(visible, blocked))

    def test_turn_head_first_then_recenter_and_turn(self):
        self.assertEqual(self.policy.decide(10, self.sample(10,14), 0).action, "head")
        recent = self.policy.decide(10.4, self.sample(10.4,9), 5)
        self.assertEqual(recent.action, "head")
        center = self.policy.decide(11, self.sample(11,9), 5)
        self.assertEqual((center.action, center.value), ("head", 3))
        turn = self.policy.decide(11.6, self.sample(11.6,14), 0)
        self.assertEqual((turn.action, turn.value), ("turn", 4))

    def test_visibility_and_range(self):
        self.assertEqual(self.policy.decide(10, self.sample(10, distance=1.7), 0).action, "hold")
        self.assertEqual(self.policy.decide(10, self.sample(10), 0).action, "forward")
        self.assertEqual(self.policy.decide(10, self.sample(10, visible=False), 0).reason,
                         "forward_coverage_lost")
        self.assertEqual(self.policy.decide(10, self.sample(10, blocked=True), 0).reason, "obstacle")
        self.assertEqual(self.policy.decide(10, self.sample(10, distance=1.29), 0).reason, "too_close")
        self.assertEqual(self.policy.decide(11, self.sample(10), 0).reason, "perception_timeout")

    def test_body_steering_holds_distance_even_with_offset_target(self):
        cfg = MotionSettings(head_tracking=False, yaw_tolerance_deg=6.0, turn_delay_s=.46)
        policy = FollowMotion(cfg, .95, 1.08)
        self.assertEqual(policy.decide(10.0, self.sample(10.0, bearing=10), 0).reason, "turn_pending")
        turn = policy.decide(10.5, self.sample(10.5, bearing=10), 0)
        self.assertEqual((turn.action, turn.value), ("turn", 4))
        hold = policy.decide(11.0, self.sample(11.0, bearing=10, distance=1.05), 0)
        self.assertEqual((hold.action, hold.reason), ("hold", "distance_band"))

    def test_turn_hysteresis_distinguishes_entering_and_leaving_the_turn(self):
        cfg = MotionSettings(head_tracking=False, yaw_tolerance_deg=6, yaw_hysteresis_deg=1.5)
        policy = FollowMotion(cfg, 1.3, 1.7)
        self.assertEqual(policy.decide(10, self.sample(10, bearing=7), 0).action, "forward")
        self.assertEqual(policy.decide(10.2, self.sample(10.2, bearing=8), 0).reason, "turn_pending")
        self.assertEqual(policy.decide(10.3, self.sample(10.3, bearing=5), 0).reason, "turn_pending")
        self.assertEqual(policy.decide(10.5, self.sample(10.5, bearing=4), 0).action, "forward")


class MockDevice:
    def __init__(self, clock):
        self.clock = clock
        self.trace = []
        self.done = False
        self.started = True
        self.request = True
        self.before_walking = lambda: None
        self.before_gait = lambda: None
        self.stop_error = False
        self.stand_error = False
        self.current_owner = OWNER
        self.head_error = False
        self.feedback_timeouts = []

    def claim(self, permit):
        if not permit():
            raise RuntimeError("permit")
        self.trace.append("claim")

    def check_exclusive(self):
        pass

    def owner(self):
        return self.current_owner

    def head(self, angle, authorize, lock):
        with lock:
            if authorize():
                self.trace.append(("head", angle))
                return True
        return False

    def start_walking(self, tolerance, permit):
        self.before_walking()
        if not permit():
            raise RuntimeError("permit")
        self.trace.append("walking_ready")
        return self.clock()

    def confirm_head(self, yaw, tolerance):
        if self.head_error:
            raise RuntimeError("head feedback unavailable")
        self.trace.append("head_confirmed")

    def gait(self, forward, turn, max_age, authorize, lock):
        self.before_gait()
        with lock:
            if self.request and authorize():
                self.trace.append(("gait", forward, turn))
                return self.clock()
        return None

    def gait_started(self, start):
        return self.started

    def gait_finished(self, start, *, after=None):
        return self.done

    def log_gait_feedback_timeout(self, since, last_command, now):
        self.feedback_timeouts.append((since, last_command, now))

    def stand(self):
        self.trace.append("stand")
        if self.stand_error:
            raise RuntimeError("stand unconfirmed")

    def close(self):
        self.trace.append("stop")
        if self.stop_error:
            raise RuntimeError("unconfirmed")


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.revoked = ""
        self.cfg = MotionSettings()
        self.sample = Perception(self.now, True, 2.0, 0.0, Corridor(True, False), track_id=7)
        self.device = MockDevice(lambda: self.now)
        self.history = []
        self.session = MotionSession(self.device, self.cfg, 1.3, 1.7,
                                     lambda: (self.sample,self.revoked),
                                     lambda *data: self.history.append(data), RLock(), lambda: self.now)

    def tick(self, increment, **changes):
        self.now += increment
        self.sample = replace(self.sample, received=self.now, **changes)
        self.session.tick()

    def entered_walking(self, once=False):
        self.session.arm(once)
        self.tick(.5)
        self.assertIn("walking_ready", self.device.trace)

    def gears(self):
        return [event for event in self.device.trace if isinstance(event, tuple) and event[0]=="gait"]

    def test_one_step_blocks_additional_request_then_releases(self):
        self.entered_walking(once=True)
        self.tick(.5)
        self.tick(.3)
        self.assertEqual(self.gears(), [("gait", .02, 0)])
        self.device.done = True
        self.tick(.2)
        self.assertEqual(self.history[-1], ("standby","none","single_step_complete",1))

    def test_arm_waits_without_claiming_until_same_target_has_safe_depth(self):
        self.sample = replace(self.sample, distance_m=None)
        self.session.arm(once=False)
        self.assertEqual(self.history[-1], ("waiting_for_depth", "hold", "waiting_for_target_depth", 0))
        self.tick(.10)
        self.tick(.10, distance_m=1.0)
        self.assertEqual(self.history[-1], ("waiting_for_depth", "hold", "too_close", 0))
        self.assertEqual(self.device.trace, [])
        self.tick(.10, distance_m=2.0)
        self.assertEqual(self.device.trace, ["claim"])
        self.tick(.5)
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_arm_once_still_requires_depth_to_start(self):
        self.sample = replace(self.sample, distance_m=None)
        self.session.arm(once=True)
        self.assertEqual(self.history[-1], ("standby", "none", "target_or_depth_lost", 0))
        self.assertEqual(self.device.trace, [])

    def test_continuous_arm_can_wait_when_target_starts_too_close(self):
        self.sample = replace(self.sample, distance_m=1.0, corridor=Corridor(False, True))
        self.session.arm(once=False)
        self.tick(.10)
        self.assertEqual(self.history[-1], ("waiting_for_depth", "hold", "too_close", 0))
        self.assertEqual(self.device.trace, [])

        self.tick(.10, distance_m=2.0, corridor=Corridor(True, False))
        self.assertEqual(self.device.trace, ["claim"])
        self.tick(.5)
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_arm_once_remains_blocked_by_too_close(self):
        self.sample = replace(self.sample, distance_m=1.0)
        self.session.arm(once=True)
        self.assertEqual(self.history[-1], ("standby", "none", "too_close", 0))
        self.assertEqual(self.device.trace, [])

    def test_waiting_depth_does_not_transfer_motion_permission_to_new_target(self):
        self.sample = replace(self.sample, distance_m=None)
        self.session.arm(once=False)
        self.tick(.10, track_id=8, distance_m=2.0)
        self.assertEqual(self.history[-1], ("standby", "none", "target_changed", 0))
        self.assertEqual(self.device.trace, [])

    def test_waiting_depth_cancels_on_stop(self):
        self.sample = replace(self.sample, distance_m=None)
        self.session.arm(once=False)
        self.revoked = "operator_stop"
        self.tick(.10, distance_m=2.0)
        self.assertEqual(self.history[-1], ("standby", "none", "operator_stop", 0))
        self.assertEqual(self.device.trace, [])

    def test_continuous_wait_has_no_single_step_trial_deadline(self):
        self.sample = replace(self.sample, distance_m=None)
        self.session.arm(once=False)
        self.tick(self.cfg.trial_timeout_s + .10)
        self.assertEqual(self.history[-1], ("waiting_for_depth", "hold", "waiting_for_target_depth", 0))
        self.assertEqual(self.device.trace, [])
        self.tick(.10, distance_m=2.0)
        self.assertEqual(self.device.trace, ["claim"])

    def test_single_step_still_has_trial_deadline(self):
        self.sample = replace(self.sample, distance_m=1.5)
        self.session.arm(once=True)
        self.tick(self.cfg.trial_timeout_s + .10)
        self.assertEqual(self.history[-1], ("standby", "none", "trial_timeout", 0))
        self.assertEqual(self.gears(), [])

    def test_continuous_session_holds_when_too_close_then_restarts_without_rearming(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.10, distance_m=1.0)
        self.assertEqual(self.history[-1], ("armed", "hold", "too_close", 1))
        self.assertEqual(self.device.trace[-1], "stand")
        self.assertTrue(self.session.active)

        self.tick(self.cfg.trial_timeout_s + .10)
        self.tick(.10, distance_m=None)
        self.tick(self.cfg.perception_timeout_s + .10)
        self.assertEqual(self.history[-1], ("armed", "hold", "waiting_for_target_depth", 1))
        self.assertEqual(self.gears(), [("gait", .02, 0)])

        self.tick(.10, distance_m=2.0)
        self.tick(.50, distance_m=2.0)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)
        self.assertEqual(self.device.trace.count("claim"), 1)
        self.assertNotIn("stop", self.device.trace)

    def test_depth_during_pose_settle_cannot_authorize_walking_or_step(self):
        self.session.arm(once=True)
        self.tick(.1)
        self.now += .36
        self.session.tick()
        self.assertNotIn("walking_ready", self.device.trace)
        self.assertFalse(self.session.permit_neutral())
        self.tick(.05)
        self.assertIn("walking_ready", self.device.trace)

        self.tick(.1)
        self.now += .36
        self.session.tick()
        self.assertEqual(self.gears(), [])
        self.tick(.05)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_older_frame_after_hardware_check_cannot_authorize_step(self):
        self.entered_walking()

        def receive_old_frame():
            self.sample = replace(self.sample, received=self.session.pose_since + .1)

        self.device.before_gait = receive_old_frame
        self.tick(.5)
        self.assertEqual(self.gears(), [])

    def test_nonzero_pitch_requires_feedback_and_new_clear_depth(self):
        self.session.cfg = replace(self.cfg, walk_head_pitch_deg=13)
        self.sample = replace(self.sample, corridor=Corridor(False, False))
        self.session.arm(once=True)
        self.assertEqual(self.device.trace, ["claim", ("head", 0.0)])
        self.tick(.5)
        self.assertIn("head_confirmed", self.device.trace)
        self.now += .1
        self.session.tick()
        self.assertNotIn("walking_ready", self.device.trace)
        self.tick(.05, corridor=Corridor(True, False))
        self.assertIn("walking_ready", self.device.trace)
        self.assertEqual(self.gears(), [])
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_unconfirmed_pitch_stops_before_entering_walking(self):
        self.session.cfg = replace(self.cfg, walk_head_pitch_deg=13)
        self.device.head_error = True
        self.session.arm(once=True)
        self.tick(.5)
        self.assertEqual(self.device.trace, ["claim", ("head", 0.0), "stop"])
        self.assertIn("head feedback unavailable", self.history[-1][2])

    def test_pitch_transition_waits_for_valid_target_before_walking(self):
        self.session.cfg = replace(self.cfg, walk_head_pitch_deg=13)
        self.session.arm(once=True)
        self.tick(.20, distance_m=None)
        self.assertTrue(self.session.active)
        self.tick(.31)
        self.assertIn("head_confirmed", self.device.trace)
        self.tick(.10)
        self.assertNotIn("walking_ready", self.device.trace)
        self.tick(.15, distance_m=2.)
        self.assertIn("walking_ready", self.device.trace)
        self.assertEqual(self.gears(), [])

    def test_pitch_transition_stops_when_target_remains_invalid(self):
        self.session.cfg = replace(self.cfg, walk_head_pitch_deg=13)
        self.session.arm(once=True)
        self.tick(.50, distance_m=None)
        self.tick(.51)
        self.assertEqual(self.history[-1][2], "target_or_depth_lost")
        self.assertNotIn("walking_ready", self.device.trace)
        self.assertEqual(self.gears(), [])

    def test_timeout_sends_no_gait(self):
        self.device.request = False
        self.entered_walking()
        self.tick(.5)
        self.tick(1.6)
        self.assertEqual(self.gears(), [])
        self.assertEqual(self.history[-1][2], "gait_request_timeout")

    def test_stale_or_obstacle_stops_inflight(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.1, corridor=Corridor(False, False))
        self.assertEqual(self.history[-1][2], "forward_coverage_lost")
        self.assertEqual(len(self.gears()), 1)

    def test_revoke_while_waiting_for_hardware_prevents_publication(self):
        self.entered_walking()
        self.device.before_gait = lambda: setattr(self, "revoked", "estop")
        self.tick(.5)
        self.assertEqual(self.gears(), [])
        self.tick(.05)
        self.assertEqual(self.history[-1][0], "estop")

    def test_bodyhub_stop_unconfirmed_blocks_rearming(self):
        self.entered_walking()
        self.device.stop_error = True
        self.tick(.5, enabled=False)
        self.assertEqual(self.history[-1][0], "stop_unconfirmed")
        before = self.device.trace.copy()
        self.session.arm(False)
        self.assertEqual(before, self.device.trace)

    def test_request_consumption_and_failed_cycle(self):
        self.device.started = False
        self.entered_walking()
        self.tick(.5)
        self.tick(4.6)
        self.assertEqual(self.history[-1][2], "walking_feedback_timeout")
        self.assertEqual(len(self.gears()), 1)

    def test_forward_feedback_timeout_recovers_once_before_turning(self):
        self.session.cfg = replace(self.cfg, head_tracking=False, yaw_tolerance_deg=6, yaw_hysteresis_deg=1.5)
        self.entered_walking()
        self.tick(.5)
        self.tick(.5)
        self.tick(.1, bearing_deg=11)
        self.tick(.5)
        self.tick(4.0)
        self.assertEqual(self.history[-1], ("armed", "hold", "walking_feedback_recovered", 2))
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)
        self.assertEqual(self.device.trace[-1], "stand")
        self.assertEqual(len(self.device.feedback_timeouts), 1)
        self.assertTrue(self.session.active)

        self.tick(.20)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)
        self.tick(.30)
        self.tick(.50)
        self.assertEqual(self.gears()[-1], ("gait", 0, 4))
        self.tick(4.6)
        self.assertEqual(self.history[-1], ("standby", "none", "walking_feedback_timeout", 3))
        self.assertEqual(self.device.trace.count("stand"), 1)

    def test_unconfirmed_feedback_recovery_exits_and_does_not_send_another_step(self):
        self.entered_walking()
        self.tick(.5)
        self.device.stand_error = self.device.stop_error = True
        self.tick(4.6)
        self.assertEqual(self.history[-1][0], "stop_unconfirmed")
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_single_step_still_exits_on_missing_end_feedback(self):
        self.entered_walking(once=True)
        self.tick(.5)
        self.tick(4.6)
        self.assertEqual(self.history[-1], ("standby", "none", "walking_feedback_timeout", 1))
        self.assertNotIn("stand", self.device.trace)

    def test_continuous_forward_replenishes_and_drains_before_standing(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)
        self.tick(.5, distance_m=1.72)
        self.tick(.5, distance_m=2.0)
        self.assertEqual(len(self.gears()), 2)
        self.assertNotIn("stand", self.device.trace)
        self.device.done = True
        self.tick(.5, distance_m=1.68)
        self.tick(.1)
        self.assertIn("stand", self.device.trace)

    def test_continuous_follow_resumes_after_standing_in_distance_band(self):
        self.entered_walking()
        self.tick(.5)
        self.device.done = True
        self.tick(.1, distance_m=1.68)
        self.tick(.1)
        self.assertIn("stand", self.device.trace)
        self.assertTrue(self.session.active)

        self.device.done = False
        self.tick(.5, distance_m=2.0)
        self.assertEqual(self.device.trace.count("walking_ready"), 2)
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)

    def test_departure_prediction_prepares_walking_before_first_step(self):
        self.session.cfg = replace(self.cfg, start_lookahead_s=.6, walking_ready_hold_s=.7)
        self.sample = replace(self.sample, distance_m=1.57)
        self.session.arm(once=False)
        self.tick(.46, distance_m=1.6)
        self.tick(.12, distance_m=1.63)
        self.tick(.12, distance_m=1.66)
        self.assertNotIn("walking_ready", self.device.trace)
        self.tick(.10, distance_m=1.68)
        self.assertEqual(self.history[-1], ("armed", "walking_ready", "prepared_for_departure", 0))
        self.tick(.46, distance_m=1.69)
        self.assertEqual(self.gears(), [])
        self.tick(.12, distance_m=1.75)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def change_before_walking(self, **changes):
        def update_frame():
            self.now += .04
            self.sample = replace(self.sample, received=self.now, **changes)
            self.device.before_walking = lambda: None
        self.device.before_walking = update_frame

    def test_departure_prediction_withdrawn_during_recheck_keeps_session(self):
        self.session.cfg = replace(self.cfg, start_lookahead_s=.6, head_tracking=False,
                                   yaw_tolerance_deg=6, yaw_hysteresis_deg=1.5)
        self.session.near_m, self.session.far_m = .95, 1.08
        self.sample = replace(self.sample, distance_m=1.05)
        self.session.arm(once=False)
        self.tick(.46)
        self.tick(.06, distance_m=1.051)
        self.tick(.06, distance_m=1.052)
        self.change_before_walking(bearing_deg=6.5)
        self.tick(.14, distance_m=1.063, bearing_deg=5.9)
        self.assertEqual(self.sample.bearing_deg, 6.5)
        self.assertEqual(self.history[-1], ("armed", "hold", "distance_band", 0))
        self.assertEqual(self.device.trace, ["claim"])
        self.assertFalse(self.session.walking)
        self.tick(.08, distance_m=1.2, bearing_deg=0)
        self.tick(.50)
        self.assertEqual(self.device.trace.count("claim"), 1)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_forward_recheck_can_defer_for_turn(self):
        self.session.cfg = replace(self.cfg, head_tracking=False)
        self.session.arm(once=False)
        self.change_before_walking(bearing_deg=12)
        self.tick(.5)
        self.assertEqual(self.history[-1], ("armed", "hold", "turn_pending", 0))
        self.assertEqual(self.device.trace, ["claim"])
        self.tick(.9)
        self.assertTrue(self.session.walking)

    def test_obstacle_on_walking_recheck_still_exits(self):
        self.session.arm(once=False)
        self.change_before_walking(distance_m=1.6, corridor=Corridor(True, True))
        self.tick(.5)
        self.assertFalse(self.session.engaged)
        self.assertEqual(self.device.trace, ["claim", "stop"])

    def test_revoked_walking_recheck_cannot_defer_as_hold(self):
        self.session.arm(once=False)
        self.device.before_walking = lambda: setattr(self, "revoked", "estop")
        self.tick(.5)
        self.assertFalse(self.session.engaged)
        self.assertEqual(self.device.trace, ["claim", "stop"])

    def test_changed_track_during_walking_recheck_exits(self):
        self.session.arm(once=False)
        self.change_before_walking(distance_m=1.6, track_id=8)
        self.tick(.5)
        self.assertFalse(self.session.engaged)
        self.assertEqual(self.device.trace, ["claim", "stop"])

    def test_single_step_recheck_cannot_resume_later(self):
        self.session.arm(once=True)
        self.change_before_walking(distance_m=1.6)
        self.tick(.5)
        self.tick(.5, distance_m=2.0)
        self.assertFalse(self.session.engaged)
        self.assertEqual(self.device.trace, ["claim", "stop"])

    def test_short_hold_reuses_confirmed_walking_pose(self):
        self.session.cfg = replace(self.cfg, walking_ready_hold_s=.70)
        self.entered_walking()
        self.tick(.5)
        self.device.done = True
        self.tick(.12, distance_m=1.64)
        self.device.done = False
        self.tick(.12)
        self.assertEqual(self.history[-1], ("armed", "hold", "walking_ready_hold", 1))
        self.tick(.30, distance_m=1.90)
        self.assertEqual(self.device.trace.count("walking_ready"), 1)
        self.assertNotIn("stand", self.device.trace)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)

    def test_walking_pose_is_released_after_hold_window(self):
        self.session.cfg = replace(self.cfg, walking_ready_hold_s=.70)
        self.entered_walking()
        self.tick(.5)
        self.device.done = True
        self.tick(.10, distance_m=1.64)
        self.tick(.10)
        self.tick(.71)
        self.assertIn("stand", self.device.trace)

    def test_ready_hold_reenters_walking_if_gait_requests_do_not_resume(self):
        self.session.cfg = replace(self.cfg, walking_ready_hold_s=.70)
        self.entered_walking()
        self.tick(.5)
        self.device.done = True
        self.tick(.10, distance_m=1.64)
        self.device.done = False
        self.tick(.10)
        self.device.request = False
        self.tick(.20, distance_m=1.90)
        self.tick(.66)
        self.assertEqual(self.history[-1], ("armed", "hold", "walking_resume_retry", 1))
        self.device.request = True
        self.tick(.50)
        self.tick(.50)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)

    def test_predicted_closing_interrupts_refill_before_distance_band(self):
        self.session.cfg = replace(self.cfg, stop_lookahead_s=.45)
        self.sample = replace(self.sample, distance_m=1.90)
        self.entered_walking()
        self.tick(.5)
        self.tick(.12, distance_m=1.89)
        self.tick(.12, distance_m=1.87)
        self.tick(.10, distance_m=1.82)
        self.assertEqual(len(self.gears()), 3)
        self.assertTrue(self.session.forward_draining)
        self.assertEqual(self.history[-1], ("armed", "hold", "approach_braking", 3))

    def complete_pivot(self, bearing=15):
        self.session.cfg = replace(self.cfg, head_tracking=False, yaw_tolerance_deg=6,
                                   yaw_hysteresis_deg=1.5, turn_delay_s=.46,
                                   repeat_turn_confirm_s=.20, forward_step_m=.03, approach_step_m=.02)
        self.session.arm(once=False)
        self.tick(.5, bearing_deg=bearing)
        self.tick(.3)
        self.assertFalse(self.session.walking)
        self.tick(.2)
        self.tick(.5)
        self.tick(1.8)
        self.assertEqual(len(self.gears()), 1)
        self.device.done = True
        self.tick(.12)
        self.device.done = False

    def test_repeat_pivot_uses_new_same_side_frames_after_completion(self):
        for bearing in (15, -15):
            with self.subTest(bearing=bearing):
                self.setUp()
                self.complete_pivot(bearing)
                turn = ("gait", 0, 4 if bearing > 0 else -4)
                self.tick(.04)
                self.tick(.08)
                self.tick(.08)
                self.assertEqual(self.gears(), [turn])
                self.tick(.08)
                self.assertEqual(self.gears(), [turn, turn])
                self.tick(.5)
                self.assertEqual(self.gears(), [turn, turn])

    def test_repeat_requires_new_frames_after_pivot_and_a_gait_request(self):
        self.complete_pivot()
        self.now += .11
        self.session.tick()
        self.tick(.05)
        self.tick(.08)
        self.tick(.08)
        self.assertEqual(len(self.gears()), 1)
        self.device.request = False
        self.tick(.08)
        self.assertEqual(len(self.gears()), 1)
        self.device.request = True
        self.tick(.04)
        self.assertEqual(self.gears(), [("gait", 0, 4)] * 2)

    def test_repeat_cancelled_by_target_loss(self):
        self.complete_pivot()
        self.tick(.04)
        self.tick(.08, track_id=None, bearing_deg=None, distance_m=None)
        for _ in range(4):
            self.tick(.08, track_id=7, bearing_deg=15, distance_m=2.)
        self.assertEqual(len(self.gears()), 1)

    def test_repeated_frame_or_sample_gap_cannot_confirm_repeat(self):
        self.complete_pivot()
        self.tick(.05)
        self.now += .22
        self.session.tick()
        self.tick(.04)
        self.assertEqual(len(self.gears()), 1)

    def test_repeat_cancelled_by_center_or_reversal(self):
        self.complete_pivot()
        self.tick(.04)
        self.tick(.08, bearing_deg=4)
        for _ in range(4):
            self.tick(.08, bearing_deg=-14)
        self.assertEqual(len(self.gears()), 1)
        self.tick(.08)
        self.assertEqual(len(self.gears()), 1)
        self.tick(.5)
        self.assertEqual(self.gears()[-1], ("gait", 0, -4))

    def test_forward_after_pivot_still_needs_settled_frame_and_has_no_yaw(self):
        self.complete_pivot()
        for _ in range(4):
            self.tick(.1, bearing_deg=5)
        self.assertEqual(len(self.gears()), 1)
        self.tick(.08)
        self.tick(.5, bearing_deg=-5)
        self.assertEqual(self.gears(), [("gait", 0, 4), ("gait", .03, 0), ("gait", .03, 0)])

    def test_repeat_pivot_requires_uninterrupted_depth(self):
        self.complete_pivot()
        self.tick(.04)
        self.tick(.08, distance_m=None)
        for _ in range(4):
            self.tick(.08, distance_m=2.)
        self.assertEqual(len(self.gears()), 1)

    def test_repeat_rechecks_latest_frame_and_stop_before_publication(self):
        for change in (dict(bearing_deg=-15), dict(distance_m=1.65), dict(distance_m=None),
                       dict(track_id=8), dict(corridor=Corridor(True, True)), dict(enabled=False), {}):
            with self.subTest(change=change):
                self.setUp()
                self.complete_pivot()
                self.tick(.04)
                self.tick(.08)
                self.tick(.08)
                def interrupt():
                    if change:
                        self.sample = replace(self.sample, **change)
                    else:
                        self.revoked = "operator_stop"
                self.device.before_gait = interrupt
                self.tick(.08)
                self.assertEqual(len(self.gears()), 1)
                if change == dict(bearing_deg=-15):
                    self.device.before_gait = lambda: None
                    self.tick(.04, bearing_deg=15)
                    self.assertEqual(len(self.gears()), 1)

    def begin_steering_stream(self):
        self.session.cfg = replace(self.cfg, head_tracking=False, yaw_tolerance_deg=6,
                                   yaw_hysteresis_deg=1.5, turn_delay_s=.46, forward_yaw_max_deg=1,
                                   arc_limit_deg=10.5, forward_step_m=.03, approach_step_m=.02)
        self.entered_walking()
        self.tick(.5)

    def test_moderate_offset_keeps_stream_and_shortens_stride(self):
        self.begin_steering_stream()
        for angle in (9, 8, 4, -9):
            self.tick(.5, bearing_deg=angle)
        self.assertEqual(self.gears(), [("gait", .03, 0), ("gait", .02, 1), ("gait", .02, 1),
                                        ("gait", .03, 1), ("gait", .02, -1)])
        self.assertFalse(self.session.forward_draining)

    def test_persistent_offset_drains_then_pivots(self):
        self.begin_steering_stream()
        for _ in range(4):
            self.tick(.5, bearing_deg=9)
        self.assertEqual(self.gears(), [("gait", .03, 0)] + [("gait", .02, 1)] * 3)
        self.assertTrue(self.session.forward_draining)
        self.device.done = True
        self.tick(.2)
        self.device.done = False
        self.tick(.1)
        self.assertEqual(self.gears()[-1], ("gait", 0, 4))
        self.device.done = True
        self.tick(.5, bearing_deg=6)
        self.device.done = False
        self.tick(.25, bearing_deg=11)
        self.tick(.25, bearing_deg=6)
        self.assertEqual(self.gears()[-1], ("gait", .03, 1))

    def test_arc_requires_room_and_started_feedback(self):
        self.begin_steering_stream()
        self.device.started = False
        self.tick(.10, bearing_deg=9)
        self.device.started = True
        self.tick(.10, distance_m=1.79)
        self.tick(.40)
        self.assertEqual(self.gears(), [("gait", .03, 0)])
        self.assertTrue(self.session.forward_draining)

    def test_large_offset_still_drains_without_arc(self):
        self.begin_steering_stream()
        self.tick(.1, bearing_deg=-11)
        self.tick(.5)
        self.assertTrue(self.session.forward_draining)
        self.assertEqual(self.gears(), [("gait", .03, 0)])

    def test_arc_recheck_rejects_closing_target_and_depth_loss(self):
        self.begin_steering_stream()
        for distance in (1.79, None):
            self.device.before_gait = lambda: setattr(self, "sample", replace(self.sample, distance_m=distance))
            self.tick(.2, distance_m=2, bearing_deg=9)
        self.assertEqual(self.gears(), [("gait", .03, 0)])
        self.assertEqual(self.session.arc_steps, 0)

    def test_arc_rejects_blocked_corridor_and_does_not_mask_stop(self):
        self.begin_steering_stream()
        self.tick(.1, bearing_deg=9, corridor=Corridor(True, True))
        self.assertEqual(self.history[-1], ("standby", "none", "obstacle", 1))
        self.assertEqual(self.gears(), [("gait", .03, 0)])

    def test_arc_not_used_to_start_from_standstill(self):
        self.session.cfg = replace(self.cfg, arc_limit_deg=10.5, head_tracking=False,
                                   forward_yaw_max_deg=1, yaw_tolerance_deg=6, turn_delay_s=.46)
        self.session.arm(once=False)
        self.tick(.5, bearing_deg=-9)
        self.tick(.5)
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", 0, -4)])

    def test_arc_rechecks_new_direction_before_sending(self):
        self.begin_steering_stream()
        for angle in (-9, 15):
            self.device.before_gait = lambda: setattr(self, "sample", replace(self.sample, bearing_deg=angle))
            self.tick(.5, bearing_deg=9)
        self.assertEqual(self.gears(), [("gait", .03, 0)])

    def slow_start(self, final_frame_missing=False, no_frames=False):
        start = self.device.start_walking
        def slow(tolerance, permit):
            start(tolerance, permit)
            self.now += 2
            if not no_frames:
                self.sample = replace(self.sample, received=self.now-.105)
                if final_frame_missing:
                    self.sample = replace(self.sample, received=self.now-.065, distance_m=None).with_history(self.sample)
            return self.now
        self.device.start_walking = slow
        self.entered_walking()

    def test_slow_start_counts_last_real_depth_not_pose_start(self):
        self.slow_start()
        self.tick(.04, distance_m=None)
        self.assertAlmostEqual(self.now-self.session.last_depth_at, .145)
        self.assertEqual(self.history[-1][2], "waiting_for_target_depth")
        self.tick(.04, distance_m=2.)
        self.assertEqual(self.gears(), [])
        self.tick(.4)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_missing_depth_at_pose_return_does_not_erase_last_valid_stamp(self):
        self.slow_start(final_frame_missing=True)
        self.tick(.04)
        self.assertEqual(self.history[-1][2], "waiting_for_target_depth")
        self.tick(.11)
        self.assertEqual(self.device.trace[-1], "stand")
        self.assertTrue(self.session.engaged)
        self.assertFalse(self.session.walking)
        self.assertEqual(self.gears(), [])
        self.tick(.5, distance_m=2.)
        self.tick(.1)
        self.tick(.1, distance_m=None)
        self.tick(.1, distance_m=2.)
        self.tick(.1)
        self.tick(.1)
        self.assertFalse(self.session.walking)
        self.tick(.1)
        self.assertTrue(self.session.walking)
        self.assertEqual(self.device.trace.count("claim"), 1)
        self.assertEqual(self.gears(), [])
        self.tick(.5, distance_m=2.)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_second_startup_depth_timeout_exits(self):
        self.slow_start(final_frame_missing=True)
        self.tick(.04)
        self.tick(.11)
        self.tick(.5, distance_m=2.)
        for _ in range(3):
            self.tick(.1)
        self.assertEqual(self.device.trace.count("walking_ready"), 2)
        self.tick(.04)
        self.tick(.11)
        self.assertEqual(self.history[-1], ("standby", "none", "target_depth_timeout", 0))
        self.assertEqual(self.device.trace.count("stand"), 1)
        self.assertEqual(self.gears(), [])

    def test_startup_depth_retry_cannot_use_repeated_frames_or_changed_target(self):
        self.slow_start(final_frame_missing=True)
        self.tick(.04)
        self.tick(.11)
        self.tick(.5, distance_m=2.)
        self.now += .3
        self.session.tick()
        self.tick(.04)
        self.assertFalse(self.session.walking)
        self.tick(.1, track_id=8)
        self.assertEqual(self.history[-1][2], "target_changed")
        self.assertEqual(self.gears(), [])

    def test_unconfirmed_stand_cannot_retry_after_depth_timeout(self):
        self.slow_start(final_frame_missing=True)
        self.tick(.04)
        self.device.stand_error = True
        self.tick(.11)
        self.assertFalse(self.session.engaged)
        self.assertIn("stand unconfirmed", self.history[-1][2])
        self.assertEqual(self.gears(), [])

    def test_no_frames_during_pose_cannot_create_grace(self):
        self.slow_start(no_frames=True)
        self.tick(.04, distance_m=None)
        self.assertEqual(self.history[-1][2], "target_depth_timeout")
        self.assertEqual(self.gears(), [])

    def test_depth_history_never_crosses_track_or_loss(self):
        missing = replace(self.sample, received=self.now+.04, distance_m=None)
        self.assertEqual(missing.with_history(self.sample).depth_stamp, self.now)
        for previous in (None, replace(self.sample, track_id=8), replace(self.sample, bearing_deg=None),
                         replace(self.sample, track_id=None), replace(self.sample, enabled=False)):
            self.assertIsNone(missing.with_history(previous).depth_stamp)

    def test_transient_turn_pending_does_not_force_the_end_of_a_forward_stream(self):
        self.session.cfg = replace(self.cfg, head_tracking=False, yaw_tolerance_deg=6, yaw_hysteresis_deg=1.5)
        self.entered_walking()
        self.tick(.5)
        self.tick(.10, bearing_deg=8)
        self.assertEqual(len(self.gears()), 1)
        self.assertFalse(self.session.forward_draining)
        self.tick(.10, bearing_deg=4)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)

    def test_continuous_follow_pauses_and_resumes_same_track_on_fresh_depth(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.07, distance_m=None)
        self.tick(.04)
        self.assertEqual(self.history[-1], ("armed", "hold", "waiting_for_target_depth", 1))
        self.assertEqual(len(self.gears()), 1)
        self.assertFalse(self.session.forward_draining)

        self.tick(.04, distance_m=2.0)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)
        self.assertNotIn("stop", self.device.trace)

    def test_fresh_missing_depth_frames_cannot_extend_recovery_deadline(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.07, distance_m=None)
        self.tick(.08)
        self.tick(.11)
        self.assertEqual(self.history[-1], ("standby", "none", "target_depth_timeout", 1))
        self.assertEqual(len(self.gears()), 1)

    def test_depth_recovers_after_deadline_without_authorizing_motion(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.07, distance_m=None)
        self.tick(.20, distance_m=2.0)
        self.assertEqual(self.history[-1], ("standby", "none", "target_depth_timeout", 1))
        self.assertEqual(len(self.gears()), 1)

    def test_obstacle_stops_even_within_depth_recovery_window(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.07, distance_m=None)
        self.tick(.04, corridor=Corridor(True, True))
        self.assertEqual(self.history[-1], ("standby", "none", "obstacle", 1))
        self.assertEqual(len(self.gears()), 1)

    def test_short_target_disappearance_pauses_refill_then_resumes_same_track(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.07, distance_m=None)
        self.tick(.04, track_id=None, bearing_deg=None)
        self.assertEqual(self.history[-1], ("waiting_for_target", "hold", "target_lost", 1))
        self.assertEqual(len(self.gears()), 1)
        self.tick(.04, track_id=7, bearing_deg=0, distance_m=2.0)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)
        self.assertNotIn("stand", self.device.trace)

    def test_continuous_motion_stands_after_target_loss_and_resumes_only_original_track(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.30, track_id=None, bearing_deg=None, distance_m=None)
        self.assertEqual(self.history[-1], ("waiting_for_target", "hold", "target_lost", 1))
        self.assertEqual(self.device.trace[-1], "stand")
        self.tick(1.0)
        self.assertEqual(len(self.gears()), 1)
        self.tick(.10, track_id=7, bearing_deg=0, distance_m=2.0)
        self.tick(.50)
        self.assertEqual(self.gears(), [("gait", .02, 0)] * 2)
        self.assertEqual(self.device.trace.count("claim"), 1)

    def test_return_at_loss_deadline_requires_stand_and_fresh_pose(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.125, track_id=None, bearing_deg=None, distance_m=None)
        self.tick(.125, track_id=7, bearing_deg=0, distance_m=2.0)
        self.assertEqual(self.device.trace[-1], "stand")
        self.assertEqual(len(self.gears()), 1)
        self.tick(.1)
        self.assertFalse(self.session.walking)
        self.tick(.4)
        self.assertTrue(self.session.walking)
        self.tick(.5)
        self.assertEqual(len(self.gears()), 2)
        self.assertEqual(self.device.trace.count("claim"), 1)

    def test_blocked_corridor_on_return_takes_priority_over_resume(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.1, track_id=None, bearing_deg=None, distance_m=None)
        self.tick(.2, track_id=7, bearing_deg=0, distance_m=2.0, corridor=Corridor(True, True))
        self.assertEqual(self.history[-1], ("standby", "none", "obstacle", 1))
        self.assertEqual(len(self.gears()), 1)

    def test_loss_interrupts_pending_turn_confirmation(self):
        self.session.cfg = replace(self.cfg, head_tracking=False)
        self.session.arm(once=False)
        self.tick(.5, bearing_deg=12)
        self.tick(.1, track_id=None, bearing_deg=None, distance_m=None)
        self.tick(1, track_id=7, bearing_deg=12, distance_m=2.0)
        self.assertEqual(self.history[-1][1:3], ("hold", "turn_pending"))
        self.assertFalse(self.session.walking)
        self.tick(.9)
        self.assertTrue(self.session.walking)

    def test_waiting_for_original_target_still_exits_on_camera_timeout(self):
        self.entered_walking()
        self.tick(.5)
        self.tick(.30, track_id=None, bearing_deg=None, distance_m=None)
        self.assertEqual(self.history[-1][0], "waiting_for_target")
        self.now += self.cfg.perception_timeout_s + .01
        self.session.tick()
        self.assertEqual(self.history[-1], ("standby", "none", "perception_timeout", 1))

    def test_loss_during_pitch_preparation_waits_for_target_before_preparing_again(self):
        self.session.cfg = replace(self.cfg, walk_head_pitch_deg=13)
        self.session.arm(once=False)
        self.tick(.10, track_id=None, bearing_deg=None, distance_m=None)
        self.tick(.50)
        self.assertEqual(self.history[-1], ("waiting_for_target", "hold", "target_lost", 0))
        self.assertNotIn("head_confirmed", self.device.trace)
        self.tick(.10, track_id=7, bearing_deg=0, distance_m=2.0)
        self.tick(.50)
        self.tick(.05)
        self.assertEqual(self.gears(), [])
        self.tick(.50)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_single_step_still_stops_on_lost_target(self):
        self.entered_walking(once=True)
        self.tick(.5)
        self.tick(.05, track_id=None, bearing_deg=None, distance_m=None)
        self.assertEqual(self.history[-1], ("standby", "none", "target_or_depth_lost", 1))

    def test_track_changed_during_gait_authorization_stops_session(self):
        self.entered_walking()
        self.tick(.5)
        self.device.before_gait = lambda: setattr(self, "sample", replace(self.sample, track_id=8))
        self.tick(.05)
        self.assertEqual(len(self.gears()), 1)
        self.tick(.05)
        self.assertEqual(self.history[-1], ("standby", "none", "target_changed", 1))

    def test_single_step_keeps_immediate_stop_on_missing_depth(self):
        self.entered_walking(once=True)
        self.tick(.5)
        self.tick(.07, distance_m=None)
        self.assertEqual(self.history[-1], ("standby", "none", "target_or_depth_lost", 1))

    def test_continuous_forward_limits_startup_without_walking_feedback(self):
        self.device.started = False
        self.entered_walking()
        self.tick(.5)
        self.tick(.1)
        self.tick(.1)
        self.assertEqual(len(self.gears()), 2)
        self.device.started = True
        self.tick(.1)
        self.assertEqual(len(self.gears()), 3)

    def test_continuous_forward_waits_for_turn_and_new_frame_before_resuming(self):
        self.session.cfg = replace(self.cfg, head_tracking=False, yaw_tolerance_deg=6.0, turn_delay_s=.46)
        self.entered_walking()
        self.tick(.5)
        self.tick(.1, bearing_deg=10)
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", .02, 0)])
        self.device.done = True
        self.tick(.1)
        self.device.done = False
        self.tick(.1)
        self.assertEqual(self.gears(), [("gait", .02, 0), ("gait", 0, 4)])
        self.device.done = True
        self.tick(.1, bearing_deg=4)
        self.device.done = False
        self.tick(.1)
        self.now += .4
        self.session.tick()
        self.assertEqual(len(self.gears()), 2)
        self.tick(.05)
        self.assertEqual(self.gears()[-1], ("gait", .02, 0))

    def test_near_target_keeps_a_single_pending_step(self):
        self.sample = replace(self.sample, distance_m=1.72)
        self.entered_walking()
        self.tick(.5)
        self.tick(.5)
        self.assertEqual(self.gears(), [("gait", .02, 0)])

    def test_continuous_forward_can_send_forward_and_bounded_yaw_together(self):
        self.session.cfg = replace(self.cfg, forward_yaw_max_deg=1.0)
        self.entered_walking()
        self.tick(.5, bearing_deg=5)
        self.tick(.1, bearing_deg=-4)
        self.tick(.1, bearing_deg=1)
        self.assertEqual(self.gears(), [("gait", .02, 1), ("gait", .02, -1), ("gait", .02, 0)])

    def test_arc_step_is_rejected_when_the_latest_bearing_changes_side(self):
        self.session.cfg = replace(self.cfg, forward_yaw_max_deg=1.0)
        self.entered_walking()
        self.device.before_gait = lambda: setattr(self, "sample", replace(self.sample, bearing_deg=-5))
        self.tick(.5, bearing_deg=5)
        self.assertEqual(self.gears(), [])

    def test_arc_steering_leads_growing_error_at_footstep_cadence(self):
        self.session.cfg = replace(self.cfg, forward_yaw_max_deg=2.0)
        self.entered_walking()
        self.tick(.5, bearing_deg=1.5)
        self.tick(.05, bearing_deg=1.6)
        self.tick(.45, bearing_deg=3.5)
        self.tick(.5, bearing_deg=-3.5)
        self.assertEqual(self.gears(), [
            ("gait", .02, 0), ("gait", .02, 0), ("gait", .02, 1.75), ("gait", .02, -.75),
        ])

    def test_continuous_forward_shortens_approach_before_draining(self):
        self.session.cfg = replace(self.cfg, approach_step_m=.01)
        self.entered_walking()
        self.tick(.5)
        self.tick(.5, distance_m=1.80)
        self.tick(.5, distance_m=1.85)
        self.tick(.5, distance_m=1.73)
        self.assertEqual(self.gears(), [("gait", .02, 0), ("gait", .01, 0), ("gait", .01, 0)])
        self.assertTrue(self.session.forward_draining)

    def test_transport_feedback_must_contain_ordered_motion_edges(self):
        hub = object.__new__(BodyHub)
        hub.walking = [(9.9,True), (10.01,False), (10.02,True)]
        self.assertFalse(hub.gait_finished(10))
        hub.walking.append((10.04,False))
        self.assertTrue(hub.gait_finished(10))
        self.assertTrue(hub.gait_started(10))
        self.assertFalse(hub.gait_finished(10, after=10.05))
        hub.walking.extend([(10.06,True), (10.07,False)])
        self.assertTrue(hub.gait_finished(10, after=10.05))

    def test_pitch_drift_in_hardware_feedback_blocks_gait(self):
        hub = object.__new__(BodyHub)
        hub.walk_head_pitch_deg = 13
        hub.walk_head_tolerance = 2
        hub.hub_state = 28
        hub.requests = [monotonic()]
        hub.last_request = 0
        hub.unexpected = []
        hub.check_exclusive = lambda: None
        messages = []
        hub.gait_pub = SimpleNamespace(publish=messages.append)
        hub.gait_type = lambda **fields: fields
        pitch = 0

        def read(name, *arguments, timeout):
            self.assertEqual((name, arguments), ("GetFollowHeadFeedback", ([21, 22], 2)))
            self.assertLess(timeout, .2)
            return SimpleNamespace(getData=[0, pitch])

        hub.service = read
        with self.assertRaisesRegex(RuntimeError, "outside the walking tolerance"):
            hub.gait(.02, 0, 1, lambda: True, RLock())
        self.assertEqual(messages, [])
        pitch = 13
        self.assertIsNotNone(hub.gait(.02, 0, 1, lambda: True, RLock()))
        self.assertEqual(messages, [{"data": [.02, 0., 0]}])

    def test_head_feedback_retries_rejected_read_with_remaining_budget(self):
        hub = object.__new__(BodyHub)
        hub.walk_head_pitch_deg = 13
        now = 10.0
        timeouts = []

        def read(name, yaw_and_pitch, count, timeout):
            nonlocal now
            timeouts.append(timeout)
            if len(timeouts) == 1:
                now += .05
                raise HeadFeedbackRejected("bus busy")
            return SimpleNamespace(getData=[0, 13])

        def pause(duration):
            nonlocal now
            now += duration

        hub.service = read
        with patch("roban_person_follower.bodyhub.monotonic", lambda: now), \
             patch("roban_person_follower.bodyhub.sleep", pause):
            hub.confirm_head(0, 2)
        self.assertEqual(len(timeouts), 2)
        self.assertAlmostEqual(timeouts[0], .18)
        self.assertAlmostEqual(timeouts[1], .11)


if __name__ == "__main__":
    unittest.main()
