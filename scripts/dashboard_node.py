#!/usr/bin/env python3
"""Serve the Roban dashboard on loopback and connect it to ROS topics."""

import json
from math import isfinite
from pathlib import Path
from threading import Condition
from time import monotonic

import cv2
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

from roban_person_follower.dashboard_http import DashboardServer
from roban_person_follower.image import decode_image
from roban_person_follower.msg import Status, Target
from roban_person_follower.srv import SetDistanceBand, SetStride


class RosDashboard:
    def __init__(self):
        self.changed = Condition()
        self.status = self.target = self.motion = None
        self.jpeg = b""
        self.seq = 0
        self.last_image_at = 0.0
        self.last_encode_at = 0.0
        self.motion_at = 0.0
        self.command = rospy.Publisher("command", String, queue_size=2)
        self.motion_command = rospy.Publisher("motion_command", String, queue_size=2)
        self.status_sub = rospy.Subscriber("status", Status, self.receive_status, queue_size=2)
        self.subscribers = (
            rospy.Subscriber("target", Target, self.receive_target, queue_size=2),
            rospy.Subscriber("motion_status", String, self.receive_motion, queue_size=2),
            rospy.Subscriber("debug_image", Image, self.receive_image, queue_size=1, buff_size=2**22),
        )

    def receive_status(self, msg):
        with self.changed:
            self.status = {
                "mode": msg.mode, "enabled": msg.enabled, "decision": msg.decision,
                "stop_reason": msg.stop_reason, "near_m": msg.near_m, "far_m": msg.far_m,
                "latency_ms": round(msg.latency_ms, 1) if isfinite(msg.latency_ms) else None,
            }

    def receive_target(self, msg):
        distance = msg.distance_m if msg.valid and msg.distance_valid and isfinite(msg.distance_m) else None
        with self.changed:
            self.target = {"track_id": msg.track_id if msg.valid else None, "distance_m": distance}

    def receive_motion(self, msg):
        try:
            raw = json.loads(msg.data)
            motion = {key: raw[key] for key in ("phase", "action", "reason", "steps", "hardware_enabled")}
            motion["connection_pending"] = raw.get("connection_pending") is True
            for key in ("forward_step_m", "approach_step_m"):
                value = raw.get(key)
                if type(value) in (float, int) and 0 <= value <= .05:
                    motion[key] = value
        except (TypeError, KeyError, ValueError):
            return
        with self.changed:
            self.motion, self.motion_at = motion, monotonic()

    def receive_image(self, msg):
        now = monotonic()
        age = (rospy.Time.now() - msg.header.stamp).to_sec()
        if msg.header.stamp.is_zero() or not -0.05 <= age <= 2 or now - self.last_encode_at < 0.10:
            return
        self.last_encode_at = now
        try:
            okay, encoded = cv2.imencode(".jpg", decode_image(msg), [cv2.IMWRITE_JPEG_QUALITY, 80])
        except (ValueError, cv2.error):
            return
        if okay:
            with self.changed:
                self.seq += 1
                self.jpeg, self.last_image_at = encoded.tobytes(), now
                self.changed.notify_all()

    def snapshot(self):
        with self.changed:
            now = monotonic()
            online = self.status is not None and self.status_sub.get_num_connections() > 0
            live_video = bool(self.jpeg) and now - self.last_image_at <= 2.0
            motion = self.motion if now - self.motion_at <= 2.0 else None
            motion_connected = self.motion_command.get_num_connections() > 0
            arm_error = self.motion_arm_error(online, motion) if motion_connected else "motion_unavailable"
            arm_once_error = arm_error or self.single_step_error()
            return {
                "online": online,
                "video": live_video,
                "status": self.status if online else None,
                "target": self.target if online else None,
                "motion": motion,
                "motion_arm_error": arm_error,
                "motion_arm_once_error": arm_once_error,
                "motion_stop_available": motion_connected,
            }

    def motion_arm_error(self, online, motion):
        if not online or motion is None:
            return "motion_unavailable"
        if motion["phase"] == "estop":
            return "estop"
        if motion["connection_pending"]:
            return "connection_required"
        if motion["hardware_enabled"] is not True:
            return motion["reason"] if motion["reason"] == "calibration_required" else "hardware_disabled"
        if motion["phase"] != "standby":
            return "motion_busy"
        if not self.status["enabled"]:
            return "tracking_required"
        if self.target is None or self.target["track_id"] is None:
            return "target_required"
        return ""

    def single_step_error(self):
        distance = self.target["distance_m"]
        if distance is None:
            return "target_depth_required"
        if distance < self.status["near_m"] - 1e-6:
            return "too_close"
        return ""

    def connect_motion(self):
        status = self.snapshot()
        motion = status["motion"]
        if not status["online"] or not motion or not status["motion_stop_available"]:
            return False, "motion_unavailable"
        if motion["phase"] != "standby":
            return False, "estop" if motion["phase"] == "estop" else "motion_busy"
        if motion["hardware_enabled"] is True:
            return True, ""
        if not motion["connection_pending"]:
            return False, "hardware_disabled"
        service = rospy.resolve_name("connect_motion")
        try:
            rospy.wait_for_service(service, timeout=0.6)
            result = rospy.ServiceProxy(service, Trigger)()
        except (rospy.ROSException, rospy.ServiceException):
            return False, "motion_unavailable"
        return result.success, result.message

    def arm_motion(self, command):
        status = self.snapshot()
        reason = status["motion_arm_once_error" if command == "arm_once" else "motion_arm_error"]
        if reason:
            return False, reason
        self.motion_command.publish(String(data=command))
        return True, ""

    def stop_motion(self):
        if self.motion_command.get_num_connections() == 0:
            return False, "motion_unavailable"
        self.motion_command.publish(String(data="stop"))
        return True, ""

    def next_image(self, last):
        with self.changed:
            ready = self.changed.wait_for(lambda: self.seq > last or rospy.is_shutdown(), timeout=5.0)
            return (self.seq, self.jpeg) if ready and not rospy.is_shutdown() else None

    def set_distance(self, near, far):
        service = rospy.resolve_name("set_distance_band")
        try:
            rospy.wait_for_service(service, timeout=0.6)
            result = rospy.ServiceProxy(service, SetDistanceBand)(near, far)
        except (rospy.ROSException, rospy.ServiceException):
            return False, "follower_unavailable"
        return result.success, result.message

    def set_stride(self, forward, approach):
        status = self.snapshot()
        motion = status["motion"]
        if not status["online"] or not motion or not status["motion_stop_available"]:
            return False, "motion_unavailable"
        if not motion["hardware_enabled"]:
            return False, "hardware_disabled"
        if motion["phase"] != "standby":
            return False, "motion_busy"
        service = rospy.resolve_name("set_stride")
        try:
            rospy.wait_for_service(service, timeout=0.6)
            result = rospy.ServiceProxy(service, SetStride)(forward, approach)
        except (rospy.ROSException, rospy.ServiceException):
            return False, "motion_unavailable"
        return result.success, result.message

    def tracking(self, command):
        if self.command.get_num_connections() == 0:
            return False, "follower_unavailable"
        self.command.publish(String(data=command))
        return True, ""


def main():
    rospy.init_node("dashboard")
    backend = RosDashboard()
    with DashboardServer(int(rospy.get_param("~port", 8090)), Path(rospy.get_param("~asset_dir")), backend) as server:
        rospy.loginfo("Roban dashboard at http://127.0.0.1:%d", server.server_port)
        server.timeout = 0.2
        while not rospy.is_shutdown():
            server.handle_request()


if __name__ == "__main__":
    main()
