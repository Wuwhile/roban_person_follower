from collections import deque
from dataclasses import replace
from math import copysign
from statistics import median
from time import monotonic

from .bodyhub import OWNER
from .motion_policy import Corridor, FollowMotion, Intent


FORWARD_BUFFER_STEPS = 2
MAX_ARC_STEPS = 3
REPEAT_FRAME_GAP_S = .12
ARC_CLEARANCE_M = 0.12
START_DEPTH_STABLE_S = 0.25
START_DEPTH_GAP_S = 0.15
FORWARD_STEERING_LOOKAHEAD_S = 0.5
RANGE_TREND_MIN_S = 0.18
RANGE_TREND_MAX_S = 0.45
MAX_PREDICTED_DISTANCE_M = 0.12
READY_RESUME_REQUEST_S = 0.65


class _WalkingDeferred(Exception):
    """A fresh frame calls for holding before BodyHub has entered walking."""


class MotionSession:
    """Serial motion worker; the ROS input thread can revoke permission at any time."""

    def __init__(self, device, settings, near_m, far_m, inputs, notify, command_lock, clock=monotonic):
        self.device = device
        self.cfg = settings
        self.near_m, self.far_m = near_m, far_m
        self.policy = FollowMotion(settings, near_m, far_m)
        self.inputs = inputs
        self.notify = notify
        self.clock = clock
        self.command_lock = command_lock
        self.active = False
        self.waiting_for_depth = False
        self.target_missing_since = None
        self.restore_pitch_after_loss = False
        self.fault = False
        self.head = 0.0
        self.walking = False
        self.track_id = None
        self.last_depth_at = None
        self.depth_paused = False
        self.steps = 0
        self.clear_gait()
        self.range_samples = deque(maxlen=24)
        self.ready_hold_until = None
        self.resuming_from_hold = False
        self.feedback_recovery_used = False
        self.pose_since = 0
        self.pitch_checked_at = 0
        self.preparing_pitch = False
        self.waiting_for_pitch_frame = False
        self.wait_since = None
        self.last_audit = 0

    def report(self, phase, action="none", reason=""):
        self.notify(phase, action, reason, self.steps)

    @property
    def engaged(self):
        return self.active or self.waiting_for_depth

    def arm(self, once):
        if self.engaged or self.fault:
            return
        now = self.clock()
        sample, revoked = self.inputs()
        intent = self.initial_intent(now, sample)
        if revoked:
            self.report("standby", reason=revoked)
            return
        wait_reason = "" if once else self.target_wait_reason(sample, intent)
        if intent.action == "stop" and not wait_reason:
            self.report("standby", reason=intent.reason)
            return
        if wait_reason != "too_close" and not self.corridor_allows_start(sample):
            self.report("standby", reason="initial_corridor_not_clear")
            return
        self.track_id = sample.track_id
        self.steps = 0
        self.until = now + self.cfg.trial_timeout_s if once else float("inf")
        if wait_reason:
            self.waiting_for_depth = True
            self.report("waiting_for_depth", "hold", wait_reason)
            return
        self.begin(sample, once)

    def begin(self, sample, once):
        self.waiting_for_depth = False
        self.target_missing_since = None
        self.restore_pitch_after_loss = False
        self.policy = FollowMotion(self.cfg, self.near_m, self.far_m)
        self.last_depth_at = sample.received
        self.depth_paused = False
        self.start_depth_retry_used = self.waiting_stable_depth = False
        self.range_samples.clear()
        self.ready_hold_until = None
        self.resuming_from_hold = False
        self.feedback_recovery_used = False
        self.report("arming")
        try:
            self.device.claim(self.permit)
        except Exception as error:
            self.stop(f"claim: {error}")
            return
        self.active = True
        self.once = once
        self.clear_gait()
        self.head = 0.0
        self.walking = False
        self.pose_since = self.last_audit = self.clock()
        self.pitch_checked_at = 0
        if self.cfg.walk_head_pitch_deg:
            try:
                self.prepare_pitch()
            except Exception as error:
                self.stop(f"head_pitch: {error}")
        else:
            self.report("armed")

    def corridor_allows_start(self, sample):
        return bool(self.cfg.walk_head_pitch_deg) or (sample.corridor.visible and not sample.corridor.blocked)

    @staticmethod
    def target_wait_reason(sample, intent):
        if sample is None or sample.track_id is None or sample.bearing_deg is None:
            return ""
        if intent.reason == "target_or_depth_lost":
            return "waiting_for_target_depth"
        return "too_close" if intent.reason == "too_close" else ""

    def initial_intent(self, now, sample):
        # Only the head can be commanded until the camera reaches its calibrated pose.
        if self.cfg.walk_head_pitch_deg and sample is not None:
            sample = replace(sample, corridor=Corridor(visible=True, blocked=False))
        return FollowMotion(self.cfg, self.near_m, self.far_m).decide(now, sample, 0.0)

    def prepare_pitch(self):
        def permit_head():
            return self.permit(allow_close=not self.once)

        if not self.device.head(0.0, permit_head, self.command_lock):
            self.stop("head_pitch_revoked")
            return
        self.pose_since = self.clock()
        self.preparing_pitch = True
        self.waiting_for_pitch_frame = False
        self.report("armed", "head", "setting_walk_pitch")

    def permit(self, *, allow_close=False):
        sample, revoked = self.inputs()
        now = self.clock()
        return (not revoked and sample is not None and sample.track_id == self.track_id
                and sample.enabled and sample.bearing_deg is not None and sample.distance_m is not None
                and (allow_close or sample.distance_m >= self.near_m - 1e-6)
                and 0 <= now-sample.received <= self.cfg.perception_timeout_s and now < self.until)

    def permit_neutral(self, preparing=False):
        sample, revoked = self.inputs()
        if (revoked or sample is None or sample.track_id != self.track_id
                or not sample.corridor.visible or sample.corridor.blocked):
            return False
        if not self.frame_after_settle(sample):
            return False
        now = self.clock()
        if now >= self.until:
            return False
        intent = self.policy.decide(now, sample, self.head)
        if intent.action in ("forward", "turn") or (preparing and self.can_prepare_walking(sample, intent)):
            return True
        # Only a normal hold can cancel this transition without ending the session.
        if not self.once and intent.action == "hold" and intent.reason in ("distance_band", "turn_pending"):
            raise _WalkingDeferred(intent.reason)
        return False

    def frame_after_settle(self, sample):
        return sample.received >= max(self.pose_since + self.cfg.head_settle_s, self.pitch_checked_at)

    def stop(self, reason):
        phase = "estop" if reason == "estop" else "standby"
        self.target_missing_since = None
        self.restore_pitch_after_loss = False
        if self.waiting_for_depth:
            self.waiting_for_depth = False
            self.report(phase, reason=reason)
            return
        self.active = False
        self.preparing_pitch = False
        self.waiting_for_pitch_frame = False
        self.report("stopping", reason=reason)
        try:
            self.device.close()
        except Exception as error:
            self.fault = True
            self.report("stop_unconfirmed", reason=f"{reason}: {error}")
            return
        self.fault = False
        self.walking = False
        self.clear_gait()
        self.report(phase, reason=reason)

    def clear_gait(self):
        self.step_since = self.wait_since = self.forward_since = None
        self.step_turn_deg = self.repeat_turn_deg = 0.0
        self.repeat_first = self.repeat_last = None
        self.recheck_turn = False
        self.forward_commands = self.arc_steps = 0
        self.forward_bearing = None
        self.forward_draining = False

    def record_range(self, sample):
        if sample.distance_m is None:
            self.range_samples.clear()
        elif not self.range_samples or sample.received > self.range_samples[-1][0]:
            if (self.waiting_stable_depth and self.range_samples
                    and sample.received - self.range_samples[-1][0] > START_DEPTH_GAP_S):
                self.range_samples.clear()
            self.range_samples.append((sample.received, sample.distance_m))

    def range_rate(self, sample):
        rates = [(sample.distance_m-distance) / (sample.received-stamp)
                 for stamp, distance in self.range_samples
                 if RANGE_TREND_MIN_S <= sample.received-stamp <= RANGE_TREND_MAX_S]
        return median(rates) if len(rates) >= 2 else 0.0

    def can_prepare_walking(self, sample, intent):
        if (self.once or not self.cfg.start_lookahead_s or intent.reason != "distance_band"
                or not sample.corridor.visible or sample.corridor.blocked
                or abs(sample.bearing_deg + self.head) > self.cfg.yaw_tolerance_deg):
            return False
        rate = self.range_rate(sample)
        prediction = min(MAX_PREDICTED_DISTANCE_M, max(0.0, rate) * self.cfg.start_lookahead_s)
        return rate >= 0.05 and sample.distance_m + prediction > self.far_m

    def predicted_stop_distance(self, sample):
        if self.once or not self.cfg.stop_lookahead_s:
            return sample.distance_m
        closing = max(0.0, -self.range_rate(sample))
        return sample.distance_m - min(MAX_PREDICTED_DISTANCE_M, closing * self.cfg.stop_lookahead_s)

    def start_walking(self, preparing=False):
        def permit():
            return self.permit_neutral(preparing)

        try:
            self.pose_since = self.device.start_walking(self.cfg.neutral_tolerance_deg, permit)
        except _WalkingDeferred as hold:
            self.report("armed", "hold", str(hold))
            return
        # The blocking transition may outlast the entire depth grace period.
        # Only carry a real sensor timestamp, never the pose completion time.
        latest, revoked = self.inputs()
        if (not revoked and latest is not None and latest.track_id == self.track_id
                and latest.depth_stamp is not None and self.last_depth_at is not None
                and self.last_depth_at < latest.depth_stamp <= latest.received <= self.clock()):
            self.last_depth_at = latest.depth_stamp
        self.walking = True
        self.wait_since = self.ready_hold_until = None
        self.range_samples.clear()
        self.report("armed", "walking_ready", "prepared_for_departure" if preparing else "")

    def stand(self, reason="standing", *, restore_pitch=True):
        self.device.stand()
        self.clear_gait()
        self.walking = self.resuming_from_hold = False
        self.head = 0.0
        self.pose_since = self.clock()
        self.wait_since = self.ready_hold_until = None
        self.range_samples.clear()
        if self.cfg.walk_head_pitch_deg and restore_pitch:
            self.prepare_pitch()
        else:
            self.report("armed", "hold", reason)

    def tick(self):
        if not self.engaged:
            return
        try:
            self.update()
        except Exception as error:
            self.stop(f"bodyhub_error: {error}")

    def audit_motion_authority(self, now):
        if now-self.last_audit >= .7:
            self.device.check_exclusive()
            if self.device.owner() != OWNER:
                raise RuntimeError("BodyHub owner changed")
            self.last_audit = now

    def handle_target_gap(self, now, sample, missing):
        if self.active:
            self.audit_motion_authority(now)
            if self.walking and (not sample.corridor.visible or sample.corridor.blocked):
                self.stop("obstacle" if sample.corridor.blocked else "forward_coverage_lost")
                return
            self.repeat_turn_deg = 0.0
            if self.target_missing_since is None:
                # A gap breaks the evidence for a turn or a change of stride.
                self.policy = FollowMotion(self.cfg, self.near_m, self.far_m)
                self.target_missing_since = self.last_depth_at if self.last_depth_at is not None else now
                self.depth_paused = False
                self.wait_since = self.forward_bearing = None
                self.range_samples.clear()
                if self.preparing_pitch or self.waiting_for_pitch_frame:
                    self.preparing_pitch = self.waiting_for_pitch_frame = False
                    self.restore_pitch_after_loss = bool(self.cfg.walk_head_pitch_deg)
            # The first tick past the deadline can already contain the original target.
            if self.walking and now-self.target_missing_since >= self.cfg.target_depth_grace_s:
                self.stand("target_lost", restore_pitch=False)
                self.restore_pitch_after_loss = bool(self.cfg.walk_head_pitch_deg)
        if missing:
            self.report("waiting_for_target", "hold", "target_lost")

    def motion_intent(self, now, sample):
        intent = self.policy.decide(now, sample, self.head)
        # Repeated frames with missing depth cannot move the recovery deadline.
        grace_open = (self.last_depth_at is not None
                      and now - self.last_depth_at < self.cfg.target_depth_grace_s)
        if intent.action != "stop":
            if self.depth_paused and self.walking and not grace_open:
                return Intent("stop", reason="target_depth_timeout")
            self.last_depth_at = sample.received
            self.depth_paused = False
        elif (intent.reason == "target_or_depth_lost"
              and not self.once
              and self.track_id is not None and sample.track_id == self.track_id
              and sample.bearing_deg is not None
              and abs(self.head) <= self.cfg.neutral_tolerance_deg):
            if sample.corridor.blocked:
                return Intent("stop", reason="obstacle")
            if not sample.corridor.visible:
                return Intent("stop", reason="forward_coverage_lost")
            if not self.walking:
                self.depth_paused = True
                return Intent("hold", reason="waiting_for_target_depth")
            if self.cfg.continuous_forward and self.cfg.target_depth_grace_s:
                if not grace_open:
                    return Intent("stop", reason="target_depth_timeout")
                self.depth_paused = True
                return Intent("hold", reason="waiting_for_target_depth")
        return intent

    def update(self):
        now = self.clock()
        sample, revoked = self.inputs()
        if revoked:
            self.stop(revoked)
            return
        if now >= self.until:
            self.stop("trial_timeout")
            return
        if sample is not None and sample.track_id is not None and sample.track_id != self.track_id:
            self.stop("target_changed")
            return

        continuous = self.waiting_for_depth or not self.once
        if (continuous and self.track_id is not None and sample is not None and sample.enabled
                and 0 <= now-sample.received <= self.cfg.perception_timeout_s):
            missing = sample.track_id is None or sample.bearing_deg is None
            if missing or self.target_missing_since is not None:
                self.handle_target_gap(now, sample, missing)
                if missing or not self.engaged:
                    return
        self.target_missing_since = None

        if self.waiting_for_depth:
            intent = self.initial_intent(now, sample)
            wait_reason = self.target_wait_reason(sample, intent)
            if intent.action == "stop" and not wait_reason:
                self.stop(intent.reason)
            elif wait_reason != "too_close" and not self.corridor_allows_start(sample):
                self.stop("initial_corridor_not_clear")
            elif wait_reason:
                self.report("waiting_for_depth", "hold", wait_reason)
            else:
                self.begin(sample, once=False)
            return

        if self.restore_pitch_after_loss:
            self.audit_motion_authority(now)
            intent = self.initial_intent(now, sample)
            if self.target_wait_reason(sample, intent) == "waiting_for_target_depth":
                self.report("armed", "hold", "waiting_for_target_depth")
            elif intent.action == "stop" and intent.reason != "too_close":
                self.stop(intent.reason)
            else:
                self.restore_pitch_after_loss = False
                self.prepare_pitch()
            return

        if self.preparing_pitch:
            if now >= self.pose_since + self.cfg.head_settle_s:
                self.device.confirm_head(0.0, self.cfg.neutral_tolerance_deg)
                self.pitch_checked_at = self.clock()
                self.preparing_pitch = False
                self.waiting_for_pitch_frame = True
                self.report("armed", "head", "walk_pitch_confirmed")
            return

        if self.waiting_for_pitch_frame:
            reason = "perception_timeout"
            if sample is not None and sample.received > self.pitch_checked_at:
                intent = self.initial_intent(now, sample)
                reason = intent.reason
                if intent.action != "stop" or (reason == "too_close" and not self.once):
                    self.waiting_for_pitch_frame = False
                elif reason == "too_close":
                    self.stop(reason)
                    return
            if self.waiting_for_pitch_frame:
                if now-self.pitch_checked_at >= self.cfg.perception_timeout_s:
                    self.stop(reason)
                return

        if self.recheck_turn and sample is not None and self.frame_after_settle(sample):
            # Ignore the old pivot direction and any head sway during settling.
            self.policy.reset_turn()
            self.recheck_turn = False
        intent = self.motion_intent(now, sample)
        # Before the first command only, return to confirmed standing instead of
        # retrying in the walking pose. A second timeout ends the session.
        if (intent.reason == "target_depth_timeout" and not self.once and self.steps == 0
                and self.depth_paused and not self.start_depth_retry_used
                and sample.corridor.visible and not sample.corridor.blocked):
            self.audit_motion_authority(now)
            self.stand("waiting_for_target_depth", restore_pitch=False)
            self.restore_pitch_after_loss = bool(self.cfg.walk_head_pitch_deg)
            self.start_depth_retry_used = self.waiting_stable_depth = True
            self.policy.reset_turn()
            return
        hold_too_close = intent.reason == "too_close" and not self.once
        if intent.action == "stop" and not hold_too_close:
            self.stop(intent.reason)
            return
        if not hold_too_close and (self.step_since is not None or self.frame_after_settle(sample)):
            self.record_range(sample)
        self.audit_motion_authority(now)

        if hold_too_close:
            self.last_depth_at = sample.received
            self.depth_paused = False
            self.range_samples.clear()
            self.report("armed", "hold", "too_close")
            if self.walking:
                self.stand("too_close")
            return

        if self.depth_paused:
            self.report("armed", "hold", intent.reason)

        if self.step_since is not None:
            if not sample.corridor.visible:
                self.stop("forward_coverage_lost")
                return
            if self.forward_since is not None:
                self.update_forward_stream(now, sample, intent)
                return
            if self.device.gait_finished(self.step_since):
                turned = self.step_turn_deg
                self.clear_gait()
                if turned:
                    self.pose_since = self.clock()
                    self.range_samples.clear()
                    if not self.cfg.head_tracking:
                        self.recheck_turn = bool(self.cfg.arc_limit_deg or self.cfg.repeat_turn_confirm_s)
                        if self.cfg.repeat_turn_confirm_s and not self.once and not self.depth_paused:
                            self.repeat_turn_deg = turned
                if not self.depth_paused:
                    self.report("armed", "step_complete")
                if self.once:
                    self.stop("single_step_complete")
                return
            if now-self.step_since > self.cfg.step_timeout_s:
                self.handle_feedback_timeout(now)
            return

        if self.repeat_turn_deg and self.confirm_repeat(now, sample):
            self.send_gait(now, sample, Intent("turn", self.repeat_turn_deg), stream=False, repeat=True)
            return
        if self.depth_paused or not self.frame_after_settle(sample):
            return
        if self.waiting_stable_depth:
            if not sample.corridor.visible or sample.corridor.blocked:
                self.stop("obstacle" if sample.corridor.blocked else "forward_coverage_lost")
                return
            if (now - sample.received >= self.cfg.target_depth_grace_s
                    or sample.received - self.range_samples[0][0] < START_DEPTH_STABLE_S):
                self.report("armed", "hold", "waiting_for_target_depth")
                return
            self.waiting_stable_depth = False
        if intent.action in ("head", "hold"):
            self.wait_since = None
            if intent.reason == "turn_pending":
                self.report("armed", "hold", intent.reason)
                return
            if self.walking:
                if (intent.reason == "distance_band" and not self.once and self.cfg.walking_ready_hold_s
                        and sample.corridor.visible and not sample.corridor.blocked):
                    if self.ready_hold_until is None:
                        self.ready_hold_until = now + self.cfg.walking_ready_hold_s
                    if now < self.ready_hold_until:
                        self.report("armed", "hold", "walking_ready_hold")
                        return
                self.stand()
                return
            if intent.action == "head":
                if not self.device.head(intent.value * self.cfg.head_yaw_sign, self.permit, self.command_lock):
                    return
                self.head = intent.value
                self.pose_since = self.clock()
                self.range_samples.clear()
            elif self.can_prepare_walking(sample, intent):
                self.start_walking(preparing=True)
                return
            self.report("armed", intent.action, intent.reason)
            return

        if self.ready_hold_until is not None:
            self.resuming_from_hold = True
            self.ready_hold_until = None
        if intent.action == "forward" and self.predicted_stop_distance(sample) <= self.far_m:
            self.wait_since = None
            self.report("armed", "hold", "approach_braking")
            return
        if not self.walking:
            self.start_walking()
            return

        stream = self.cfg.continuous_forward and not self.once and self.has_forward_room(sample, intent)
        self.send_gait(now, sample, intent, stream)

    def has_forward_room(self, sample, intent):
        # Leave room for footsteps already accepted by the controller near the hold band.
        return (intent.action == "forward"
                and self.predicted_stop_distance(sample) > self.far_m + FORWARD_BUFFER_STEPS * self.cfg.forward_step_m)

    def stream_intent(self, sample, intent):
        # Try a bounded arc only inside an already moving forward stream.
        cfg = self.cfg
        if (not cfg.arc_limit_deg or not cfg.forward_yaw_max_deg or cfg.head_tracking
                or self.forward_since is None or self.forward_draining or self.arc_steps >= MAX_ARC_STEPS
                or not (intent.action == "turn" or intent.reason == "turn_pending")
                or abs(sample.bearing_deg + self.head) > cfg.arc_limit_deg
                or not sample.corridor.visible or sample.corridor.blocked
                or self.predicted_stop_distance(sample) <= self.far_m + ARC_CLEARANCE_M
                or not self.device.gait_started(self.forward_since)):
            return intent
        stride = min(.02, cfg.approach_step_m or cfg.forward_step_m)
        return Intent("forward", stride, "arc_correction")

    def update_forward_stream(self, now, sample, intent):
        if self.device.gait_finished(self.forward_since, after=self.step_since):
            reason = "" if self.forward_draining else "bodyhub_cycle_ended"
            self.clear_gait()
            if not self.depth_paused:
                self.report("armed", "step_complete", reason)
            return
        if now - self.step_since > self.cfg.step_timeout_s:
            self.handle_feedback_timeout(now)
            return
        if self.depth_paused:
            return
        intent = self.stream_intent(sample, intent)
        if intent.reason == "turn_pending" and self.cfg.yaw_hysteresis_deg and not self.forward_draining:
            self.report("armed", "hold", "turn_pending")
            return
        if not self.forward_draining and not self.has_forward_room(sample, intent):
            self.forward_draining = True
            reason = intent.reason or ("turn_pending" if intent.action == "turn" else "approach_braking")
            self.report("armed", "hold", reason)
        if self.forward_draining:
            return
        if (self.forward_commands >= FORWARD_BUFFER_STEPS
                and not self.device.gait_started(self.forward_since)):
            return
        self.send_gait(now, sample, intent, stream=True)

    def handle_feedback_timeout(self, now):
        since = self.forward_since if self.forward_since is not None else self.step_since
        self.device.log_gait_feedback_timeout(since, self.step_since, now)
        if self.once or self.feedback_recovery_used or not self.device.gait_started(since):
            self.stop("walking_feedback_timeout")
            return
        sample, revoked = self.inputs()
        if revoked:
            self.stop(revoked)
            return
        intent = self.policy.decide(self.clock(), sample, self.head)
        if intent.action == "stop":
            self.stop(intent.reason)
            return
        if self.track_id is None or sample.track_id != self.track_id:
            self.stop("target_changed")
            return
        if not sample.corridor.visible:
            self.stop("forward_coverage_lost")
            return
        self.feedback_recovery_used = True
        self.report("recovering", "hold", "walking_feedback_timeout")
        # The driver's stop and ready feedback must complete before any new gait is considered.
        self.stand("walking_feedback_recovered")

    def forward_yaw(self, sample):
        bearing = sample.bearing_deg + self.head
        error = abs(bearing)
        previous = self.forward_bearing
        if self.cfg.forward_yaw_max_deg and error > 2 and previous is not None:
            stamp, previous_bearing = previous
            elapsed = sample.received - stamp
            if 0.25 <= elapsed <= 1.0 and bearing * previous_bearing > 0:
                # Respond to error growing over a step. Ignore a reversal from body sway.
                growth = max(0.0, error - abs(previous_bearing))
                error += min(4.0, FORWARD_STEERING_LOOKAHEAD_S * growth / elapsed)
        correction = min(self.cfg.forward_yaw_max_deg, max(0.0, error - 2.0) * 0.5)
        return round(copysign(correction, bearing) * self.cfg.gait_yaw_sign, 2)

    def matches_repeat(self, now, sample):
        # This exception to head settling is for fixed-head, in-place pivots only.
        cfg = self.cfg
        return (self.walking and not self.depth_paused and self.track_id is not None
                and sample.enabled and sample.track_id == self.track_id
                and self.pose_since < sample.received and 0 <= now-sample.received <= min(.25, cfg.perception_timeout_s)
                and sample.corridor.visible and not sample.corridor.blocked
                and sample.distance_m is not None and sample.distance_m > self.far_m + 1e-6
                and sample.bearing_deg is not None and sample.bearing_deg * self.repeat_turn_deg > 0
                and abs(sample.bearing_deg) > cfg.yaw_tolerance_deg + cfg.yaw_hysteresis_deg)

    def confirm_repeat(self, now, sample):
        # Only frames captured after the last gait finished can confirm a repeat.
        if self.repeat_first is None and sample.received <= self.pose_since and not self.depth_paused:
            return False
        if (not self.matches_repeat(now, sample)
                or (self.repeat_last is not None and not 0 <= sample.received-self.repeat_last <= REPEAT_FRAME_GAP_S)):
            self.repeat_turn_deg = 0.0
            self.wait_since = None
            return False
        if self.repeat_first is None:
            self.repeat_first = sample.received
        self.repeat_last = sample.received
        return self.repeat_last-self.repeat_first >= self.cfg.repeat_turn_confirm_s

    def send_gait(self, now, sample, intent, stream, *, repeat=False):
        if self.wait_since is None:
            self.wait_since = now
        elif (self.step_since is None and self.resuming_from_hold
              and now-self.wait_since > min(READY_RESUME_REQUEST_S, self.cfg.request_timeout_s)):
            # Some controllers stop sending gait requests while held in the walking pose.
            self.stand("walking_resume_retry")
            return
        elif self.step_since is None and now-self.wait_since > self.cfg.request_timeout_s:
            self.stop("gait_request_timeout")
            return
        forward = intent.value if intent.action == "forward" else 0.0
        turn = intent.value * self.cfg.gait_yaw_sign if intent.action == "turn" else 0.0
        if stream:
            turn = self.forward_yaw(sample)

        def authorize():
            latest, revoked_now = self.inputs()
            now = self.clock()
            if revoked_now or latest is None or latest.track_id != self.track_id or now >= self.until:
                return False
            if repeat:
                return (intent.action == "turn" and intent.value == self.repeat_turn_deg
                        and self.confirm_repeat(now, latest))
            if not self.frame_after_settle(latest):
                return False
            if not latest.corridor.visible or latest.corridor.blocked:
                return False
            checked = self.policy.decide(now, latest, self.head)
            if stream:
                checked = self.stream_intent(latest, checked)
            if checked != intent:
                return False
            if intent.action == "forward" and self.predicted_stop_distance(latest) <= self.far_m:
                return False
            if stream:
                latest_turn = self.forward_yaw(latest)
                if turn * latest_turn < 0 or abs(turn - latest_turn) > 0.5:
                    return False
                return self.has_forward_room(latest, intent) and (
                    self.forward_since is None
                    or not self.device.gait_finished(self.forward_since, after=self.step_since)
                )
            return True

        sent = self.device.gait(forward, turn, self.cfg.request_max_age_s, authorize, self.command_lock)
        if sent is not None:
            self.resuming_from_hold = False
            self.step_since = sent
            self.step_turn_deg = intent.value if intent.action == "turn" else 0.0
            self.repeat_turn_deg = 0.0
            if stream:
                if self.forward_since is None:
                    self.forward_since = sent
                self.forward_commands += 1
                self.arc_steps = self.arc_steps + 1 if intent.reason == "arc_correction" else 0
                if self.cfg.forward_yaw_max_deg and (self.forward_bearing is None or
                        sample.received - self.forward_bearing[0] >= 0.25):
                    self.forward_bearing = (sample.received, sample.bearing_deg + self.head)
            self.steps += 1
            detail = f"{forward} m, {turn:+.2f} deg" if stream and turn else str(intent.value)
            if intent.reason == "arc_correction":
                detail += " (arc)"
            self.report("armed", intent.action, detail)
