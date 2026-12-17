#!/usr/bin/env python3
import argparse
from collections import deque
import csv
from dataclasses import fields, replace
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import socket
import sys
from threading import Lock, RLock
from time import monotonic

import message_filters
import rospy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

from roban_person_follower.bodyhub import BodyHub
from roban_person_follower.core import Settings, usable_distance
from roban_person_follower.image import decode_image
from roban_person_follower.model import ros_data_dir
from roban_person_follower.motion_policy import (
    Corridor, CorridorCheck, FollowMotion, MotionSettings, Perception, image_bearing,
)
from roban_person_follower.motion_session import MotionSession
from roban_person_follower.msg import Status, Target
from roban_person_follower.srv import SetStride
from roban_person_follower.stride import valid_stride


class MotionNode:
    def __init__(self):
        self.field_test = rospy.get_param("~mode", "live") == "field_test"
        defaults = MotionSettings()
        profile = {field.name: rospy.get_param("~"+field.name, getattr(defaults, field.name))
                   for field in fields(defaults)}
        if self.field_test:
            profile.update(walk_head_pitch_deg=0.0, head_tracking=False)
        self.cfg = MotionSettings(**profile)
        self.near = float(rospy.get_param("~near_m", Settings().near_m))
        self.far = float(rospy.get_param("~far_m", Settings().far_m))
        if not 0 < self.near < self.far:
            raise ValueError("Invalid follow band")
        self.enable_motion = rospy.get_param("~enable_motion", False) is True
        self.calibrated = rospy.get_param("~field_calibrated", False) is True
        self.lock = RLock()
        # Serialize stride changes with the worker, without blocking stop callbacks.
        self.worker_lock = Lock()
        self.queue = deque()
        self.revoked = ""
        self.pending_band = None
        self.sample = None
        self.sample_stamp = None
        self.follower_enabled = False
        self.camera = None
        self.camera_key = None
        self.color_intrinsics = None
        self.depth_source = "operator" if self.field_test else rospy.get_param("~obstacle_depth_source", "registered")
        if not self.field_test and self.depth_source not in ("registered", "raw"):
            raise ValueError("obstacle_depth_source must be registered or raw")
        self.state_guard = None
        state_dir = Path(rospy.get_param("~state_dir", "") or ros_data_dir()).expanduser()
        self.latch_path = state_dir / "estop.latched"
        self.estop = self.latch_path.exists()
        self.status = {}
        self.last_published = 0.0
        self.pub = rospy.Publisher("motion_status", String, queue_size=2, latch=True)
        log_dir = Path(rospy.get_param("~log_dir", "") or ros_data_dir()/"logs").expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.log = (log_dir/f"motion-{stamp}.csv").open("x", newline="", encoding="utf-8")
        self.writer = csv.writer(self.log)
        self.writer.writerow(("ros_time_s", "monotonic_s", "phase", "action", "reason", "steps"))
        self.log.flush()
        self.device = self.session = None
        if self.enable_motion and (self.calibrated or self.field_test):
            import fcntl
            state_dir.mkdir(parents=True, exist_ok=True)
            self.state_guard = (state_dir/"motion.lock").open("a")
            fcntl.flock(self.state_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.device = BodyHub(rospy, state_dir/"motion-gait-journal.json",
                                  walk_head_pitch_deg=self.cfg.walk_head_pitch_deg)
            if not rospy.get_param("~defer_motion", False):
                self.session = self.new_session()

        self.preview = FollowMotion(self.cfg, self.near, self.far)
        self.status_sub = rospy.Subscriber("status", Status, self.receive_status, queue_size=5)
        self.command_sub = rospy.Subscriber("command", String, self.receive_follower_command, queue_size=5)
        self.motion_sub = rospy.Subscriber("motion_command", String, self.receive_motion_command, queue_size=5)
        if self.field_test:
            self.color_info_sub = rospy.Subscriber("obstacle_color_info", CameraInfo, self.receive_color_info,
                                                   queue_size=1)
            self.target_sub = rospy.Subscriber("target", Target, self.receive_target, queue_size=3)
        else:
            self.subscribe_to_obstacle_depth()
        self.notify("estop" if self.estop else "standby", "none", "startup", 0)

        self.stride_service = rospy.Service("set_stride", SetStride, self.set_stride)

        if self.device is not None and self.session is None:
            self.connect_service = rospy.Service("connect_motion", Trigger, self.connect_motion)

    def new_session(self):
        return MotionSession(self.device, self.cfg, self.near, self.far, self.inputs, self.notify, self.lock)

    def connect_motion(self, _request):
        # Serialize with the worker but keep stop/estop callbacks responsive during readback.
        if not self.worker_lock.acquire(blocking=False):
            return False, "motion_busy"
        try:
            with self.lock:
                if self.estop:
                    return False, "estop"
                if self.session is not None:
                    return True, ""
                if self.device is None:
                    return False, "hardware_disabled"
                if self.queue or self.pending_band is not None:
                    return False, "motion_busy"
            try:
                owner = self.device.service("GetMasterID", "status", timeout=.65).data
                state = self.device.service("GetStatus", "status", timeout=.65).data
            except Exception as error:
                rospy.logwarn("Cannot read BodyHub status: %s", error)
                return False, "bodyhub_unavailable"
            if (owner, state) != (0, "preReady"):
                return False, "bodyhub_busy"
            with self.lock:
                if self.estop or self.queue or self.pending_band is not None or rospy.is_shutdown():
                    return False, "estop" if self.estop else "motion_busy"
                self.session = self.new_session()
                self.notify("standby", "none", "startup", 0)
            return True, ""
        finally:
            self.worker_lock.release()

    def set_stride(self, req):
        forward, approach = req.forward_step_m, req.approach_step_m
        if not valid_stride(forward, approach):
            return False, "invalid_stride"
        if not self.worker_lock.acquire(blocking=False):
            return False, "motion_busy"
        try:
            with self.lock:
                if not self.session:
                    return False, "hardware_disabled"
                if (self.estop or self.queue or self.pending_band is not None or self.session.engaged
                        or self.session.fault or self.status.get("phase") != "standby"):
                    return False, "motion_busy"
                cfg = replace(self.cfg, forward_step_m=forward, approach_step_m=approach)
                # begin() builds the next walking policy from session.cfg.
                self.cfg = self.session.cfg = cfg
            self.publish_status()
            return True, ""
        finally:
            self.worker_lock.release()

    def subscribe_to_obstacle_depth(self):
        if self.depth_source == "raw":
            self.color_info_sub = rospy.Subscriber("obstacle_color_info", CameraInfo, self.receive_color_info,
                                                   queue_size=1)
            depth_info, depth_image = "obstacle_depth_info", "obstacle_depth_image"
        else:
            depth_info, depth_image = "depth_registered/camera_info", "depth_registered/image_rect"
        self.info_sub = rospy.Subscriber(depth_info, CameraInfo, self.receive_info, queue_size=1)
        self.target_sub = message_filters.Subscriber("target", Target, queue_size=3)
        self.depth_sub = message_filters.Subscriber(depth_image, Image, queue_size=3, buff_size=2**22)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.target_sub, self.depth_sub], queue_size=12, slop=Settings().sync_slop_s,
        )
        self.sync.registerCallback(self.receive_pair)

    def receive_status(self, msg):
        with self.lock:
            self.follower_enabled = msg.enabled and msg.stop_reason not in (
                "frame_timeout", "inference_error", "invalid_frame",
            )
            band = (msg.near_m, msg.far_m)
            if (all(isfinite(value) for value in band) and 0 < band[0] < band[1]
                    and band != (self.pending_band or (self.near, self.far))):
                self.pending_band = band
                self.revoked = self.revoked or "distance_band_changed"
                self.queue = deque(command for command in self.queue if command not in ("arm", "arm_once"))

    def apply_distance_band(self):
        with self.lock:
            if self.pending_band is None:
                return
            self.near, self.far = self.pending_band
            self.pending_band = None
        if self.session:
            if self.session.engaged:
                self.session.stop("distance_band_changed")
            self.session.near_m, self.session.far_m = self.near, self.far
        self.preview = FollowMotion(self.cfg, self.near, self.far)
        with self.lock:
            if self.pending_band is None and self.revoked == "distance_band_changed":
                self.revoked = ""

    def receive_follower_command(self, msg):
        value = msg.data.strip().lower()
        if value in ("stop", "end"):
            self.receive_motion_command(String(data="stop"))

    def receive_motion_command(self, msg):
        value = msg.data.strip().lower()
        if value not in ("arm", "arm_once", "stop", "estop", "reset_estop"):
            rospy.logwarn_throttle(5, "Expected arm, arm_once, stop, estop or reset_estop")
            return
        with self.lock:
            if value in ("stop", "estop"):
                self.queue.clear()
                if value == "estop":
                    self.estop = True
                    try:
                        self.latch_path.parent.mkdir(parents=True, exist_ok=True)
                        self.latch_path.touch()
                    except OSError as error:
                        rospy.logerr("Cannot persist emergency-stop latch: %s", error)
                self.revoked = "estop" if self.estop else "operator_stop"
            if value in ("arm", "arm_once") and self.device is not None and self.session is None:
                return  # Never replay a pre-connection command.
            self.queue.append(value)

    def receive_info(self, msg):
        key = (msg.header.frame_id, tuple(msg.P), msg.width, msg.height)
        if self.camera_key == key:
            return
        try:
            camera = CorridorCheck(self.cfg, msg.P, msg.width, msg.height)
        except (ValueError, OverflowError):
            camera = None
        with self.lock:
            self.camera_key, self.camera = key, camera
            if self.depth_source == "registered":
                self.receive_color_info(msg)

    def receive_color_info(self, msg):
        fx, cx = msg.P[0], msg.P[2]
        usable = msg.header.frame_id and isfinite(fx) and fx > 0 and 0 <= cx < msg.width
        with self.lock:
            self.color_intrinsics = (msg.header.frame_id, fx, cx) if usable else None

    def sample_time(self, *stamps):
        received = monotonic()
        now = rospy.Time.now()
        age = max((now-stamp).to_sec() for stamp in stamps)
        if min(stamp.to_sec() for stamp in stamps) > 0 and -Settings().sync_slop_s <= age <= self.cfg.perception_timeout_s:
            return received - max(0, age)
        return None

    def receive_target(self, target):
        received = self.sample_time(target.header.stamp)
        with self.lock:
            color = self.color_intrinsics
        if received is not None:
            # The on-site operator checks the path. Target depth still comes from the RGB-D follower.
            self.store_target(target, color, Corridor(visible=True, blocked=False), received)

    def receive_pair(self, target, depth):
        received = self.sample_time(target.header.stamp, depth.header.stamp)
        if received is None:
            return
        with self.lock:
            camera, key, color = self.camera, self.camera_key, self.color_intrinsics
        if camera is None or key[0] != depth.header.frame_id:
            return
        try:
            corridor = camera.measure(decode_image(depth))
        except (TypeError, ValueError):
            return
        self.store_target(target, color, corridor, received)

    def store_target(self, target, color, corridor, received):
        if color is None or target.header.frame_id != color[0]:
            return
        track_id = target.track_id if target.valid and target.track_id >= 0 else None
        bearing = image_bearing(target.bbox_xyxy, color[1], color[2]) if track_id is not None else None
        if bearing is not None and not -90 < bearing < 90:
            bearing = None
        distance = target.distance_m if target.distance_valid and usable_distance(target.distance_m) else None
        sample = Perception(received, True, distance, bearing, corridor, track_id)
        with self.lock:
            if self.sample_stamp is None or target.header.stamp > self.sample_stamp:
                self.sample = sample.with_history(self.sample)
                self.sample_stamp = target.header.stamp

    def inputs(self):
        with self.lock:
            sample = replace(self.sample, enabled=self.follower_enabled) if self.sample else None
            return sample, self.revoked or ("estop" if self.estop else "")

    def notify(self, phase, action, reason, steps):
        next_status = dict(phase=phase, action=action, reason=reason, steps=steps,
                           hardware_enabled=self.session is not None, field_calibrated=self.calibrated,
                           connection_pending=self.device is not None and self.session is None,
                           obstacle_depth_source=self.depth_source)
        if next_status != self.status:
            self.status = next_status
            self.writer.writerow((rospy.get_time(), monotonic(), phase, action, reason, steps))
            self.log.flush()
            self.publish_status()

    def publish_status(self):
        payload = dict(self.status, forward_step_m=self.cfg.forward_step_m,
                       approach_step_m=self.cfg.approach_step_m or self.cfg.forward_step_m)
        self.pub.publish(String(data=json.dumps(payload)))
        self.last_published = monotonic()

    def command(self, value):
        if value == "estop":
            if self.session:
                self.session.stop("estop")
            else:
                self.notify("estop", "none", "estop", 0)
        elif value == "stop":
            if self.session and (self.session.engaged or self.session.fault):
                self.session.stop("estop" if self.estop else "operator_stop")
            elif not self.estop:
                self.notify("standby", "none", "operator_stop", 0)
        elif value == "reset_estop":
            if self.session and (self.session.engaged or self.session.fault
                                 or not self.hub_idle()):
                return
            with self.lock:
                if "estop" in self.queue:
                    return
                self.latch_path.unlink(missing_ok=True)
                self.estop = False
                self.revoked = ""
            self.notify("standby", "none", "manual_reset", 0)
        elif not self.session:
            self.notify("standby", "none", "calibration_required" if not (self.calibrated or self.field_test)
                        else "hardware_disabled", 0)
        else:
            with self.lock:
                if self.estop or self.pending_band is not None or any(item in ("stop", "estop") for item in self.queue):
                    return
                self.revoked = ""
            self.session.arm(value == "arm_once")

    def hub_idle(self):
        try:
            return (self.device.owner(), self.device.state()) == (0, "preReady")
        except Exception as error:
            rospy.logerr("Cannot confirm BodyHub idle for reset: %s", error)
            return False

    def run(self):
        try:
            while not rospy.is_shutdown():
                with self.worker_lock:
                    self.apply_distance_band()
                    with self.lock:
                        value = self.queue.popleft() if self.queue else None
                    if value:
                        self.command(value)
                    if self.session:
                        self.session.tick()
                    elif self.device is None and not self.estop:
                        sample, revoked = self.inputs()
                        if not revoked and (self.status.get("phase") == "shadow" or (sample and sample.enabled)):
                            intent = self.preview.decide(monotonic(), sample, 0.0)
                            self.notify("shadow", intent.action, intent.reason, 0)
                    if monotonic()-self.last_published > .25:
                        self.publish_status()
                rospy.rostime.wallsleep(.04)
        finally:
            try:
                if self.session and (self.session.engaged or self.session.fault):
                    self.session.stop("shutdown")
            finally:
                self.log.close()
                if self.state_guard:
                    self.state_guard.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover-sources", action="store_true")
    parser.add_argument("--state-dir", type=Path, default=ros_data_dir())
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])
    rospy.init_node("motion_recovery" if args.recover_sources else "motion")
    socket.setdefaulttimeout(2)
    if args.recover_sources:
        import fcntl
        with (args.state_dir/"motion.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            BodyHub(rospy, args.state_dir/"motion-gait-journal.json").recover_idle()
        rospy.loginfo("BodyHub idle and prior publisher isolation cleared")
    else:
        MotionNode().run()


if __name__ == "__main__":
    main()
