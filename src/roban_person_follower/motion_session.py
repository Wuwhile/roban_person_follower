from dataclasses import replace
from math import copysign
from time import monotonic

from .bodyhub import OWNER
from .motion_policy import Corridor, FollowMotion


FORWARD_BUFFER_STEPS = 2
FORWARD_STEERING_LOOKAHEAD_S = 0.5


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
        self.fault = False
        self.head = 0.0
        self.walking = False
        self.steps = 0
        self.step_since = None
        self.step_is_turn = False
        self.forward_since = None
        self.forward_commands = 0
        self.forward_bearing = None
        self.forward_draining = False
        self.pose_since = 0
        self.pitch_checked_at = 0
        self.preparing_pitch = False
        self.waiting_for_pitch_frame = False
        self.wait_since = None
        self.last_audit = 0

    def report(self, phase, action="none", reason=""):
        self.notify(phase, action, reason, self.steps)

    def arm(self, once):
        if self.active or self.fault:
            return
        now = self.clock()
        sample, revoked = self.inputs()
        needs_pitch = bool(self.cfg.walk_head_pitch_deg)
        intent = self.initial_intent(now, sample)
        if revoked or intent.action == "stop" or (
                not needs_pitch and (not sample.corridor.visible or sample.corridor.blocked)):
            self.report("standby", reason=intent.reason or "initial_corridor_not_clear")
            return
        self.policy = FollowMotion(self.cfg, self.near_m, self.far_m)
        self.steps = 0
        self.report("arming")
        try:
            self.device.claim(self.permit)
        except Exception as error:
            self.stop(f"claim: {error}")
            return
        self.active = True
        self.once = once
        self.until = now + self.cfg.trial_timeout_s
        self.clear_gait()
        self.head = 0.0
        self.walking = False
        self.pose_since = self.last_audit = self.clock()
        self.pitch_checked_at = 0
        if needs_pitch:
            try:
                self.prepare_pitch()
            except Exception as error:
                self.stop(f"head_pitch: {error}")
        else:
            self.report("armed")

    def initial_intent(self, now, sample):
        # Only the head can be commanded until the camera reaches its calibrated pose.
        if self.cfg.walk_head_pitch_deg and sample is not None:
            sample = replace(sample, corridor=Corridor(visible=True, blocked=False))
        return FollowMotion(self.cfg, self.near_m, self.far_m).decide(now, sample, 0.0)

    def prepare_pitch(self):
        if not self.device.head(0.0, self.permit, self.command_lock):
            self.stop("head_pitch_revoked")
            return
        self.pose_since = self.clock()
        self.preparing_pitch = True
        self.waiting_for_pitch_frame = False
        self.report("armed", "head", "setting_walk_pitch")

    def permit(self):
        sample, revoked = self.inputs()
        return not revoked and sample is not None and sample.enabled and (
            0 <= self.clock()-sample.received <= self.cfg.perception_timeout_s
        )

    def permit_neutral(self):
        sample, revoked = self.inputs()
        if revoked or sample is None or not sample.corridor.visible or sample.corridor.blocked:
            return False
        if not self.frame_after_settle(sample):
            return False
        return self.policy.decide(self.clock(), sample, self.head).action in ("forward", "turn")

    def frame_after_settle(self, sample):
        return sample.received >= max(self.pose_since + self.cfg.head_settle_s, self.pitch_checked_at)

    def stop(self, reason):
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
        self.report("estop" if reason == "estop" else "standby", reason=reason)

    def clear_gait(self):
        self.step_since = self.wait_since = self.forward_since = None
        self.step_is_turn = False
        self.forward_commands = 0
        self.forward_bearing = None
        self.forward_draining = False

    def tick(self):
        if not self.active:
            return
        try:
            self.update()
        except Exception as error:
            self.stop(f"bodyhub_error: {error}")

    def update(self):
        now = self.clock()
        sample, revoked = self.inputs()
        if revoked:
            self.stop(revoked)
            return
        if now >= self.until:
            self.stop("trial_timeout")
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
                if intent.action != "stop":
                    self.waiting_for_pitch_frame = False
                elif reason == "too_close":
                    self.stop(reason)
                    return
            if self.waiting_for_pitch_frame:
                if now-self.pitch_checked_at >= self.cfg.perception_timeout_s:
                    self.stop(reason)
                return

        intent = self.policy.decide(now, sample, self.head)
        if intent.action == "stop":
            self.stop(intent.reason)
            return
        if now-self.last_audit >= .7:
            self.device.check_exclusive()
            if self.device.owner() != OWNER:
                raise RuntimeError("BodyHub owner changed")
            self.last_audit = now

        if self.step_since is not None:
            if not sample.corridor.visible:
                self.stop("forward_coverage_lost")
                return
            if self.forward_since is not None:
                self.update_forward_stream(now, sample, intent)
                return
            if self.device.gait_finished(self.step_since):
                if self.step_is_turn:
                    self.pose_since = self.clock()
                self.clear_gait()
                self.report("armed", "step_complete")
                if self.once:
                    self.stop("single_step_complete")
                return
            if now-self.step_since > self.cfg.step_timeout_s:
                self.stop("walking_feedback_timeout")
            return

        if not self.frame_after_settle(sample):
            return
        if intent.action in ("head", "hold"):
            self.wait_since = None
            if intent.reason == "turn_pending":
                self.report("armed", "hold", intent.reason)
                return
            if self.walking:
                self.device.stand()
                self.walking = False
                self.head = 0.0
                self.pose_since = self.clock()
                if self.cfg.walk_head_pitch_deg:
                    self.prepare_pitch()
                else:
                    self.report("armed", "hold", "standing")
                return
            if intent.action == "head":
                if not self.device.head(intent.value * self.cfg.head_yaw_sign, self.permit, self.command_lock):
                    return
                self.head = intent.value
                self.pose_since = self.clock()
            self.report("armed", intent.action, intent.reason)
            return

        if not self.walking:
            self.pose_since = self.device.start_walking(self.cfg.neutral_tolerance_deg, self.permit_neutral)
            self.walking = True
            self.wait_since = None
            self.report("armed", "walking_ready")
            return

        stream = self.cfg.continuous_forward and not self.once and self.has_forward_room(sample, intent)
        self.send_gait(now, sample, intent, stream)

    def has_forward_room(self, sample, intent):
        # Leave room for footsteps already accepted by the controller near the hold band.
        return (intent.action == "forward"
                and sample.distance_m > self.far_m + FORWARD_BUFFER_STEPS * self.cfg.forward_step_m)

    def update_forward_stream(self, now, sample, intent):
        if self.device.gait_finished(self.forward_since, after=self.step_since):
            self.clear_gait()
            self.report("armed", "step_complete")
            return
        if now - self.step_since > self.cfg.step_timeout_s:
            self.stop("walking_feedback_timeout")
            return
        if not self.has_forward_room(sample, intent):
            self.forward_draining = True
        if self.forward_draining:
            return
        if (self.forward_commands >= FORWARD_BUFFER_STEPS
                and not self.device.gait_started(self.forward_since)):
            return
        self.send_gait(now, sample, intent, stream=True)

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

    def send_gait(self, now, sample, intent, stream):
        if self.wait_since is None:
            self.wait_since = now
        elif self.step_since is None and now-self.wait_since > self.cfg.request_timeout_s:
            self.stop("gait_request_timeout")
            return
        forward = intent.value if intent.action == "forward" else 0.0
        turn = intent.value * self.cfg.gait_yaw_sign if intent.action == "turn" else 0.0
        if stream:
            turn = self.forward_yaw(sample)

        def authorize():
            latest, revoked_now = self.inputs()
            if revoked_now or latest is None or not self.frame_after_settle(latest):
                return False
            if not latest.corridor.visible or latest.corridor.blocked:
                return False
            if self.policy.decide(self.clock(), latest, self.head) != intent:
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
            self.step_since = sent
            self.step_is_turn = intent.action == "turn"
            if stream:
                if self.forward_since is None:
                    self.forward_since = sent
                self.forward_commands += 1
                if self.cfg.forward_yaw_max_deg and (self.forward_bearing is None or
                        sample.received - self.forward_bearing[0] >= 0.25):
                    self.forward_bearing = (sample.received, sample.bearing_deg + self.head)
            self.steps += 1
            detail = f"{forward} m, {turn:+.2f} deg" if stream and turn else str(intent.value)
            self.report("armed", intent.action, detail)
