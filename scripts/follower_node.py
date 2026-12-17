#!/usr/bin/env python3
from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import message_filters
import numpy as np
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import Header, String

from roban_person_follower.core import Decision, DepthCorrection, Follower, Settings, usable_distance
from roban_person_follower.detector import PersonDetector
from roban_person_follower.image import decode_image
from roban_person_follower.model import default_model_path, ros_data_dir
from roban_person_follower.msg import Status, Target
from roban_person_follower.srv import SetDistanceBand, SetDistanceBandResponse
from roban_person_follower.reid import PersonReID
from roban_person_follower.run_log import RunLog
from roban_person_follower.tracker import PersonTracker, TargetGuard
from roban_person_follower.watchdog import FrameWatchdog


@dataclass(frozen=True)
class FramePair:
    rgb: Image
    depth: Image
    received_at: float

    def fresh(self, settings):
        now = rospy.Time.now()
        if now.is_zero() or monotonic() - self.received_at > settings.frame_timeout_s:
            return False
        return all(
            not message.header.stamp.is_zero()
            and -settings.sync_slop_s <= (now - message.header.stamp).to_sec()
            <= settings.frame_timeout_s
            for message in (self.rgb, self.depth)
        )

    def decode(self):
        if not self.rgb.header.frame_id or self.rgb.header.frame_id != self.depth.header.frame_id:
            raise ValueError("Rectified RGB and registered depth have different optical frames")
        rgb, depth = decode_image(self.rgb), decode_image(self.depth)
        if rgb.ndim != 3 or depth.ndim != 2 or rgb.shape[:2] != depth.shape:
            raise ValueError("Rectified RGB and registered depth must have identical dimensions")
        return rgb, depth


class FollowerNode:
    def __init__(self):
        defaults = Settings()
        self.settings = Settings(**{
            field.name: rospy.get_param("~" + field.name, getattr(defaults, field.name))
            for field in fields(defaults)
        })
        self.mode = rospy.get_param("~mode", "observe")
        if self.mode not in ("observe", "live", "field_test"):
            raise ValueError("mode must be observe, live or field_test")
        model = Path(rospy.get_param("~model_path", "") or default_model_path()).expanduser()
        log_dir = Path(rospy.get_param("~log_dir", "") or ros_data_dir() / "logs").expanduser()

        cv2.setNumThreads(1)
        depth_correction = None
        if rospy.get_param("~depth_correction_enabled", False):
            depth_correction = DepthCorrection(**rospy.get_param("~depth_correction"))
        self.detector = PersonDetector(model, self.settings.inference_threads)
        self.reid = None
        if self.mode != "observe" and rospy.get_param("~enable_reid", True):
            try:
                self.reid = PersonReID()
                rospy.loginfo("OSNet person re-identification enabled")
            except Exception as error:
                rospy.logwarn("OSNet unavailable, same-ID recovery only: %s", error)
        self.tracker = PersonTracker(self.settings.min_depth_coverage, depth_correction,
                                     track_buffer=30 if self.mode == "observe" else 60)
        self.guard = TargetGuard()
        self.follower = Follower(self.settings, keep_lost_target=self.mode != "observe")
        self.target_pub = rospy.Publisher("target", Target, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher("status", Status, queue_size=1, latch=True)
        self.debug_pub = rospy.Publisher("debug_image", Image, queue_size=1, latch=True)

        self.lock = Lock()
        self.ready = Event()
        self.closed = Event()
        self.pending = None
        self.command_generation = 0
        self.motion = None
        self.last_image = np.zeros((240, 480, 3), dtype=np.uint8)
        self.last_header = Header()
        self.watchdog = FrameWatchdog(self.settings.frame_timeout_s, monotonic())
        self.worker_error = None
        self.worker = Thread(target=self.process_frames, name="rgbd-inference")
        self.log = RunLog(log_dir)
        try:
            with self.lock:
                self.publish("startup", Decision("stop", "idle"))
                self.rgb_sub = message_filters.Subscriber(
                    "rectified_color", Image, queue_size=1, buff_size=2 ** 22,
                )
                self.depth_sub = message_filters.Subscriber(
                    "depth_registered/image_rect", Image, queue_size=1, buff_size=2 ** 22,
                )
                self.sync = message_filters.ApproximateTimeSynchronizer(
                    [self.rgb_sub, self.depth_sub], queue_size=5, slop=self.settings.sync_slop_s,
                )
                self.sync.registerCallback(self.receive_pair)
                self.command_sub = rospy.Subscriber("command", String, self.receive_command, queue_size=10)
                self.distance_service = rospy.Service("set_distance_band", SetDistanceBand, self.set_distance_band)
                if self.mode != "observe":
                    self.motion_sub = rospy.Subscriber("motion_status", String, self.receive_motion, queue_size=2)
        except Exception:
            self.log.close()
            raise
        rospy.loginfo("Follower perception mode=%s. Run log: %s", self.mode, self.log.path)

    def set_distance_band(self, request):
        with self.lock:
            if self.closed.is_set():
                return SetDistanceBandResponse(False, "follower_unavailable")
            try:
                settings = replace(self.settings, near_m=request.near_m, far_m=request.far_m)
            except ValueError:
                return SetDistanceBandResponse(False, "invalid_distance_band")
            if settings != self.settings:
                self.settings = self.follower.settings = settings
                self.publish("distance_band", Decision("stop", "distance_band_changed"))
            return SetDistanceBandResponse(True, "")

    def receive_motion(self, message):
        try:
            data = json.loads(message.data)
            phase = str(data["phase"])
            action = str(data["action"])
            reason = str(data["reason"])
        except (KeyError, TypeError, ValueError):
            return
        with self.lock:
            self.motion = monotonic(), f"{phase} / {action} {reason}".strip()[:83]

    def receive_pair(self, rgb, depth):
        pair = FramePair(rgb, depth, monotonic())
        with self.lock:
            if self.closed.is_set() or not pair.fresh(self.settings):
                return
            if self.pending is None or rgb.header.stamp > self.pending.rgb.header.stamp:
                self.pending = pair
                self.ready.set()

    def receive_command(self, message):
        with self.lock:
            if self.closed.is_set():
                return
            try:
                decision = self.follower.command(message.data.strip().lower())
            except ValueError:
                rospy.logwarn_throttle(5, "Unknown follower command. Use start, stop or end.")
                return
            if decision is None:
                return
            if self.follower.track_id is None:
                self.guard = TargetGuard()
            self.command_generation += 1
            self.pending = None
            self.watchdog.reset(monotonic())
            self.publish("command", decision)

    def process_frames(self):
        try:
            while not self.closed.is_set():
                self.ready.wait()
                with self.lock:
                    pair, self.pending = self.pending, None
                    generation = self.command_generation
                    self.ready.clear()
                if pair is None or not pair.fresh(self.settings):
                    continue
                try:
                    bgr, depth = pair.decode()
                except ValueError as error:
                    rospy.logwarn_throttle(5, str(error))
                    self.report_frame_error(pair, generation, "invalid_frame")
                    continue
                try:
                    tracks = self.tracker.update(self.detector.detect(bgr), depth,
                                                 protect=self.mode != "observe")
                except Exception as error:
                    rospy.logerr_throttle(5, f"Person inference failed: {error}")
                    self.report_frame_error(pair, generation, "inference_error")
                    continue

                stamp = pair.rgb.header.stamp.to_sec()
                feature = None
                with self.lock:
                    crop = None
                    if self.reid is not None and generation == self.command_generation and self.follower.enabled:
                        guard = self.guard
                        crop = guard.feature_track(tracks, stamp)
                if crop is not None:
                    try:
                        edge = len(tracks) == 1 and guard.edge_crop_allowed(crop, bgr, depth)
                        feature = self.reid.extract(bgr, crop.box, allow_edge=edge)
                    except Exception as error:
                        rospy.logwarn_throttle(5, f"OSNet unavailable for this frame: {error}")
                with self.lock:
                    if not self.can_publish(pair, generation):
                        continue
                    self.last_image, self.last_header = bgr, pair.rgb.header
                    decision = self.guard.evaluate(self.follower, tracks, bgr, stamp, feature,
                                                   depth=depth, blocked=self.tracker.blocked)
                    self.publish("frame", decision, pair, tracks)
        except Exception as error:
            self.worker_error = error
        finally:
            self.closed.set()

    def can_publish(self, pair, generation):
        if self.closed.is_set() or generation != self.command_generation:
            return False
        if not pair.fresh(self.settings):
            return False
        self.watchdog.reset(pair.received_at)
        return True

    def report_frame_error(self, pair, generation, reason):
        with self.lock:
            if self.can_publish(pair, generation):
                self.publish("frame_error", self.follower.unavailable(reason), pair)

    def publish(self, event, decision, pair=None, tracks=()):
        target = decision.target
        distance = target.distance_m if target and usable_distance(target.distance_m) else None
        debug = self.annotate(decision, tracks)
        now = rospy.Time.now()
        header = pair.rgb.header if pair else Header()
        latency = max((now - header.stamp).to_sec() * 1e3, 0) if pair else float("nan")
        self.status_pub.publish(Status(
            header=Header(stamp=now),
            frame_stamp=header.stamp,
            mode=self.mode,
            enabled=self.follower.enabled,
            decision=decision.action,
            stop_reason=decision.stop_reason,
            latency_ms=latency,
            near_m=self.settings.near_m,
            far_m=self.settings.far_m,
        ))
        self.target_pub.publish(Target(
            header=header,
            valid=target is not None,
            track_id=target.track_id if target else -1,
            bbox_xyxy=target.box if target else [0.0] * 4,
            distance_valid=distance is not None,
            distance_m=distance if distance is not None else float("nan"),
        ))
        self.debug_pub.publish(debug)
        self.log.record(event, now.to_sec(), self.mode, self.follower.enabled, decision, distance, pair,
                        locked_id=self.follower.track_id, tracks=tracks, raw_id=self.guard.raw_id,
                        reid_score=self.guard.similarity if event == "frame" else None,
                        reid_min=self.guard.min_similarity if event == "frame" else None,
                        reference_count=len(self.guard.references),
                        enrollment=self.guard.enrollment if self.reid is not None else "off",
                        match_method=self.guard.match_method if event == "frame" else "",
                        clear_frames=len(self.guard.clear_scores) if event == "frame" else None)

    def annotate(self, decision, tracks):
        image = self.last_image.copy()
        height, width = image.shape[:2]
        selected_id = self.guard.raw_id
        if selected_id is None and decision.target is not None:
            selected_id = decision.target.track_id
        for track in tracks:
            selected = (decision.target is not None and track.track_id == selected_id
                        and usable_distance(track.distance_m) and self.follower.enabled)
            color = (60, 230, 100) if selected else (40, 200, 255)
            x1, y1, x2, y2 = (int(value) for value in track.box)
            left, right = max(0, x1), min(width - 1, x2)
            top, bottom = max(0, y1), min(height - 1, y2)
            if right <= left or bottom <= top:
                continue
            distance = f"{track.distance_m:.2f} m" if usable_distance(track.distance_m) else "no depth"
            cv2.rectangle(image, (left, top), (right, bottom), color, 2)
            identity = f"T{track.track_id}"
            if selected and self.follower.track_id is not None:
                identity = f"#{self.follower.track_id} / {identity}"
            cv2.putText(image, f"{identity} {distance}", (left, max(44, top - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        label = f"{self.mode.upper()} | {decision.action.upper()}"
        if self.follower.track_id is not None and self.follower.enabled and self.reid is not None:
            if self.guard.expired:
                label += " | ReID expired"
            elif self.guard.ready:
                label += " | ReID 3/3"
                if self.guard.clear_scores:
                    label += f" | RGB-D {len(self.guard.clear_scores)}"
                elif self.guard.outfit_scores:
                    label += f" | match {len(self.guard.outfit_scores)}/9"
            else:
                label += f" | ReID {len(self.guard.references)}/3 {self.guard.enrollment}"
        if decision.stop_reason:
            label += f" | {decision.stop_reason}"
        cv2.rectangle(image, (0, 0), (width, 27), (24, 24, 24), cv2.FILLED)
        cv2.putText(image, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (235, 235, 235), 1, cv2.LINE_AA)
        if self.mode != "observe":
            motion = self.motion
            text = motion[1] if motion and monotonic()-motion[0] < 1 else "motion status unavailable"
            cv2.rectangle(image, (0, height-26), (width, height), (24, 24, 24), cv2.FILLED)
            cv2.putText(image, text, (8, height-7), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, (235, 235, 235), 1, cv2.LINE_AA)
        return Image(
            header=self.last_header, height=height, width=width, encoding="bgr8",
            is_bigendian=0, step=width * 3, data=image.tobytes(),
        )

    def run(self):
        self.worker.start()
        try:
            while not rospy.is_shutdown() and not self.closed.wait(0.05):
                with self.lock:
                    if self.watchdog.expired(monotonic()):
                        self.publish("watchdog", self.follower.unavailable("frame_timeout"))
        finally:
            with self.lock:
                self.closed.set()
                self.ready.set()
            self.worker.join()
            with self.lock:
                self.log.close()
        if self.worker_error is not None:
            raise RuntimeError("Follower worker exited unexpectedly") from self.worker_error


def main():
    rospy.init_node("follower")
    try:
        FollowerNode().run()
    except Exception as error:
        rospy.logfatal("Follower failed: %s", error)
        raise


if __name__ == "__main__":
    main()
