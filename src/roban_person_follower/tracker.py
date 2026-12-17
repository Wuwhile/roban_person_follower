from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

from .bytetrack.byte_tracker import BYTETracker
from .core import Track, torso_distance, usable_distance


def depth_bands(depth, box):
    """Subsample registered depth in upper and lower central patches, in metres."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    x0, x1 = max(0, int(left + .32*w)), min(depth.shape[1], int(left + .68*w))
    for lo, hi in ((.10, .22), (.54, .74)):
        y0, y1 = max(0, int(top + lo*h)), min(depth.shape[0], int(top + hi*h))
        patch = depth[y0:y1:3, x0:x1:3]
        if depth.dtype.kind == "u":
            patch = patch.astype(np.float32) * .001
        yield patch


def body_depth_clear(depth, box):
    if depth is None:
        return False
    centers = []
    for patch in depth_bands(depth, box):
        valid = patch[np.isfinite(patch) & (patch > .45)]
        if valid.size < max(20, .60 * patch.size):
            return False
        center = np.median(valid)
        if np.count_nonzero(np.abs(valid - center) < .15) < .60 * patch.size:
            return False
        centers.append(center)
    return abs(centers[0] - centers[1]) <= .22


class PersonTracker:
    def __init__(self, min_depth_coverage: float, depth_correction=None, *, track_buffer=30):
        options = SimpleNamespace(
            track_thresh=0.4, match_thresh=0.8, track_buffer=track_buffer, mot20=False,
        )
        self.tracker = BYTETracker(options)
        self.min_depth_coverage = min_depth_coverage
        self.depth_correction = depth_correction
        self.blocked = False

    def distance(self, depth, box):
        raw = torso_distance(depth, box, self.min_depth_coverage)
        return self.depth_correction.correct(raw) if self.depth_correction else raw

    def obstructed(self, depth, box):
        x0, y0, x1, y1 = box
        w, h = x1-x0, y1-y0
        if (w > 1.12*h or w > .90*depth.shape[1]
                or not usable_distance(self.distance(depth, box))):
            return True
        # A very close object can leave a plausible background median in the torso.
        for patch in depth_bands(depth, box):
            if patch.size and np.count_nonzero((patch > 0) & (patch < .40)) > .35*patch.size:
                return True
        return False

    def update(self, detections, depth, *, protect=False):
        self.blocked = False
        if protect and len(detections):
            keep = []
            for i, detection in enumerate(detections):
                x0, y0, x1, y1, score = detection
                if self.obstructed(depth, detection[:4]):
                    # Do not let a close foreground box take the old track ID.
                    # Abstain if it may be hiding the person, even with another hit.
                    if (score >= .4 and x1-x0 >= .25*depth.shape[1]
                            and y1-y0 >= .25*depth.shape[0]):
                        self.blocked = True
                else:
                    keep.append(i)
            self.blocked = self.blocked or not keep
            detections = detections[:0] if self.blocked else detections[keep]
        tracks = []
        for track in self.tracker.update(detections):
            box = tuple(float(value) for value in track.tlbr)
            tracks.append(Track(track.track_id, box, self.distance(depth, box)))
        return tracks


def torso_colors(bgr, box):
    """Median BGR in two torso bands. Do not retain the camera frame."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    height, width = bgr.shape[:2]
    x0, x1 = max(0, int(left + .30 * w)), min(width, int(left + .70 * w))
    y0, y1 = max(0, int(top + .25 * h)), min(height, int(top + .60 * h))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    patch = cv2.resize(bgr[y0:y1, x0:x1], (12, 16), interpolation=cv2.INTER_AREA)
    return np.median(patch.reshape(2, -1, 3), axis=1)


def outfit_colors(bgr, box):
    """Two independent patches for the low-mounted camera's partial body views."""
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    x0, x1 = max(0, int(left + .32 * w)), min(bgr.shape[1], int(left + .68 * w))
    if x1 - x0 < 12 or h < 80:
        return None
    colors = []
    for start, end in ((.10, .22), (.54, .74)):
        y0, y1 = max(0, int(top + start * h)), min(bgr.shape[0], int(top + end * h))
        if y1 - y0 < 8:
            return None
        patch = cv2.resize(bgr[y0:y1, x0:x1], (12, 10), interpolation=cv2.INTER_AREA)
        colors.append(np.median(patch.reshape(-1, 3), axis=0))
    return np.array(colors)


def same_outfit(reference, current):
    if reference is None or current is None:
        return False
    # Require distinctive upper/lower contrast, not just a shared neutral color.
    baseline = reference[0].mean() - reference[1].mean()
    observed = current[0].mean() - current[1].mean()
    if min(abs(baseline), abs(observed)) < 38 or baseline * observed <= 0:
        return False
    delta = current - reference
    brightness = delta.mean(axis=1, keepdims=True)
    return (np.abs(brightness).max() <= 52 and abs(observed - baseline) <= 46
            and np.abs(delta - brightness).max() <= 22)


def crowded(target, tracks, limit=.45):
    """Reject substantial overlap with either a closer or a smaller person."""
    x0, y0, x1, y1 = target.box
    area = (x1 - x0) * (y1 - y0)
    for other in tracks:
        if other.track_id == target.track_id:
            continue
        a, b, c, d = other.box
        overlap = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
        if overlap > limit * min(area, (c - a) * (d - b)):
            return True
    return False


class TargetGuard:
    """Validate current observations before handing them to a sticky-ID follower."""

    MAX_GAP_S = 2.5
    MAX_SAMPLE_S = .20
    CONFIRM_FRAMES = 3
    REID_WINDOW_S = 15.
    REID_FRAMES = 5
    REID_THRESHOLD = .84
    WINDOW_SIZE = 7
    SUPPORT_THRESHOLD = .82
    SCORE_FLOOR = .78
    REFERENCE_FRAMES = 3

    def __init__(self):
        self.last_stamp = None
        self.last_seen = None
        self.box = self.colors = self.distance = None
        self.expired = False
        self.raw_id = None
        self.references = []
        self.reference_colors = []
        self.outfit = None
        self.color_sample_at = None
        self.color_frozen = False
        self.outfit_scores = deque(maxlen=9)
        self.clear_scores = deque(maxlen=6)
        self.reference_stamp = None
        self.bystanders = set()
        self.companion_runs = {}
        self.transient_ids = set()
        self.similarity = self.min_similarity = None
        self.match_method = ""
        self.enrollment = "waiting"
        self.candidate = None
        self.scores = deque(maxlen=self.WINDOW_SIZE)
        self.confirm_id = None
        self.count = 0
        self.recovering = False

    @property
    def ready(self):
        return len(self.references) == self.REFERENCE_FRAMES

    def _observe_companions(self, target, tracks):
        # A single detector split must not permanently ban a future target ID.
        runs = {}
        for other in tracks:
            key = other.track_id
            if key == target.track_id or key in self.bystanders:
                continue
            self.transient_ids.add(key)
            if not usable_distance(other.distance_m) or crowded(other, [target], limit=.05):
                continue
            runs[key] = self.companion_runs.get(key, 0) + 1
            if runs[key] >= 5:
                self.bystanders.add(key)
                self.transient_ids.discard(key)
        self.companion_runs = runs

    def _candidate(self, tracks):
        # Ignore only previously observed companions, never a second unknown person.
        possible = [t for t in tracks if t.track_id not in self.bystanders]
        if len(possible) != 1:
            return None
        candidate = possible[0]
        if len(tracks) > 1 and (candidate.track_id == self.raw_id
                                or crowded(candidate, tracks, limit=.05)):
            return None
        return candidate

    def _needs_reid(self, target, stamp):
        gap = stamp - self.last_seen
        return (target is None or gap > self.MAX_GAP_S
                or (gap >= .20 and self.recovering and not self._nearby(self.box, self.distance, target)))

    def feature_track(self, tracks, stamp):
        """Choose the actual crop before running OSNet outside the ROS lock."""
        if self.expired or not tracks:
            return None
        if self.ready:
            if stamp - self.last_seen > self.REID_WINDOW_S:
                return None
            original = next((t for t in tracks if t.track_id == self.raw_id), None)
            if not self._needs_reid(original, stamp):
                return None
            target = self._candidate(tracks)
        else:
            if self.reference_stamp is not None and stamp - self.reference_stamp < .12:
                return None
            if self.raw_id is None:
                target = tracks[0] if len(tracks) == 1 else None
            else:
                target = next((t for t in tracks if t.track_id == self.raw_id), None)
            if target is not None and crowded(target, tracks, limit=.05):
                return None
        return target if target is not None and usable_distance(target.distance_m) else None

    def _remember(self, feature, stamp, bgr, box):
        # Anchor identity to the first clear views, never to a reidentified crop.
        if self.ready or (self.reference_stamp is not None and stamp - self.reference_stamp < .12):
            return
        if feature is None:
            self.enrollment = "crop"
            return
        # A poor first crop must not veto every later clear view. Only restart
        # an incomplete set on the original, continuously validated track.
        if self.references and min(float(feature @ v) for v in self.references) < .80:
            self.references.clear()
            self.reference_colors.clear()
        self.references.append(feature.copy())
        patches = outfit_colors(bgr, box)
        if patches is not None:
            self.reference_colors.append(patches)
        if self.ready and len(self.reference_colors) == self.REFERENCE_FRAMES:
            self.outfit = np.median(self.reference_colors, axis=0)
        self.reference_stamp = stamp
        self.enrollment = "ready" if self.ready else "sampling"

    def _refine_outfit(self, bgr, target, stamp):
        # At startup the camera often sees only the waist. Prefer a median
        # including more distant views, strictly before any loss or interference.
        if (self.color_frozen or self.outfit is None or len(self.reference_colors) >= 10
                or stamp - self.reference_stamp > 5.
                or not usable_distance(target.distance_m) or target.distance_m < .90
                or (self.color_sample_at is not None and stamp - self.color_sample_at < .20)
                or target.box[0] < 3 or target.box[2] > bgr.shape[1] - 3):
            return
        patches = outfit_colors(bgr, target.box)
        if patches is None:
            return
        delta = patches - self.outfit
        if np.abs(delta - delta.mean(axis=1, keepdims=True)).max() > 22:
            return
        self.reference_colors.append(patches)
        self.outfit = np.median(self.reference_colors, axis=0)
        self.color_sample_at = stamp

    def _interrupt(self):
        self.companion_runs.clear()
        if self.ready:
            self.color_frozen = True
        self.confirm_id = None
        self.count = 0
        self.recovering = self.last_seen is not None
        self.candidate = None
        self.scores.clear()
        self.outfit_scores.clear()
        self.clear_scores.clear()

    def edge_crop_allowed(self, track, bgr, depth):
        if not self.ready or self.box is None or self.outfit is None:
            return False
        x0, y0, x1, y1 = track.box
        width = bgr.shape[1]
        visible = min(x1, width) - max(x0, 0)
        return ((x0 < 2) != (x1 > width - 2)
                and visible >= max(.25*width, .65*(self.box[2] - self.box[0]))
                and visible >= .85*(x1-x0) and y1-y0 >= .55*bgr.shape[0]
                and body_depth_clear(depth, track.box)
                and same_outfit(self.outfit, outfit_colors(bgr, track.box)))

    def _clear_confirmed(self):
        # Separate path for uninterrupted single-person RGB-D observations.
        # It never contributes lower scores to the original confirmation window.
        scores = self.clear_scores
        if len(scores) >= 3 and min(list(scores)[-3:]) >= .85:
            return True
        return (len(scores) == 6 and scores[-1] >= .79 and max(scores) >= .81
                and sum(scores) / len(scores) >= .80 and min(scores) >= .78)

    def _outfit_confirmed(self):
        # A single poor reference can veto a good match in the original path.
        # Require two strong views, distinctive clothing and a longer stable run.
        scores = self.outfit_scores
        return (len(scores) == scores.maxlen and scores[-1] >= .80
                and max(scores) >= .83 and sum(s >= .80 for s in scores) >= 7
                and sum(scores) / len(scores) >= .81)

    def _confirmed(self):
        # A strong run can finish immediately. Allow small fluctuations only
        # inside one uninterrupted track, with a strong peak and a good last frame.
        scores = list(self.scores)
        if len(scores) >= self.REID_FRAMES and min(scores[-self.REID_FRAMES:]) >= self.REID_THRESHOLD:
            return True
        return (len(scores) == self.WINDOW_SIZE
                and scores[-1] >= self.SUPPORT_THRESHOLD
                and max(scores) >= self.REID_THRESHOLD
                and sum(s >= self.SUPPORT_THRESHOLD for s in scores) >= self.REID_FRAMES)

    def _wait(self, follower, reason):
        self._interrupt()
        return follower.unavailable(reason if follower.enabled else follower.idle_reason)

    @staticmethod
    def _nearby(box, distance, target):
        x0, y0, x1, y1 = box
        a, b, c, d = target.box
        # Use box-relative offsets so a change of resolution is not a tuning knob.
        if (abs(a + c - x0 - x1) > 1.2 * (x1 - x0)
                or abs(b + d - y0 - y1) > .8 * (y1 - y0)
                or not .55 <= (d - b) / (y1 - y0) <= 1.8):
            return False
        return (not usable_distance(target.distance_m) or distance is None
                or abs(target.distance_m - distance) <= .60)

    def _consistent(self, target, colors):
        if not self._nearby(self.box, self.distance, target):
            return False
        # Compare chroma and brightness separately to tolerate exposure changes.
        delta = colors - self.colors
        brightness = delta.mean(axis=1, keepdims=True)
        return (np.abs(delta - brightness).max() <= 55
                and np.abs(brightness).mean() <= 75)

    def _reidentify(self, follower, tracks, bgr, stamp, feature, depth):
        if not follower.enabled or not tracks or stamp - self.last_seen < .20:
            return self._wait(follower, "target_id_missing" if tracks else "target_searching")
        track = self._candidate(tracks)
        if track is None:
            return self._wait(follower, "reid_mismatch" if len(tracks) == 1 else "reid_ambiguous")
        if not usable_distance(track.distance_m):
            return self._wait(follower, "target_recovery_depth")
        colors = torso_colors(bgr, track.box)
        if feature is None or colors is None:
            return self._wait(follower, "reid_crop")
        scores = sorted(float(feature @ v) for v in self.references)
        self.min_similarity = scores[0]
        self.similarity = scores[1]  # Two references must agree, with a floor on all three.
        delta = colors - self.colors
        chroma = delta - delta.mean(axis=1, keepdims=True)
        if not .70 <= self.min_similarity <= self.similarity <= scores[-1] <= 1.001:
            return self._wait(follower, "reid_mismatch")
        strong = self.min_similarity >= self.SCORE_FLOOR
        paired = (len(tracks) == 1 and self.similarity >= .78 and self.outfit is not None
                  and same_outfit(self.outfit, outfit_colors(bgr, track.box)))
        transient = track.track_id in self.transient_ids
        if transient and not (paired and body_depth_clear(depth, track.box)):
            return self._wait(follower, "reid_mismatch")
        if not strong and not paired:
            return self._wait(follower, "reid_mismatch")
        if np.abs(chroma).max() > 42 or np.abs(delta).mean() > 55:
            return self._wait(follower, "reid_color")
        if (self.candidate is None or self.candidate.track_id != track.track_id
                or not self._nearby(self.candidate.box, self.candidate.distance_m, track)):
            self._interrupt()
        self.candidate = track
        if strong:
            self.scores.append(self.similarity)
        else:
            self.scores.clear()
        if paired:
            self.outfit_scores.append(self.similarity)
        else:
            self.outfit_scores.clear()
        if (paired and self.min_similarity >= .75 and body_depth_clear(depth, track.box)
                and track.box[2] - track.box[0] < track.box[3] - track.box[1]):
            self.clear_scores.append(self.similarity)
        else:
            self.clear_scores.clear()
        if transient and len(self.outfit_scores) < 5:
            return follower.unavailable("reid_confirming")
        if self._clear_confirmed():
            self.match_method = "rgbd"
        elif self._confirmed():
            self.match_method = "appearance"
        elif self._outfit_confirmed():
            self.match_method = "outfit"
        else:
            confirming = max(self.scores, default=0.) >= self.REID_THRESHOLD or len(self.outfit_scores) >= 3
            reason = "reid_confirming" if confirming else "reid_low_score"
            return follower.unavailable(reason)
        self._interrupt()
        self.transient_ids.discard(track.track_id)
        self.raw_id = track.track_id
        self.colors, self.box = colors, track.box
        self.distance, self.last_seen = track.distance_m, stamp
        self.recovering = False
        return self._publish(follower, track, bgr.shape[1])

    def _publish(self, follower, target, width):
        # The motion session consumes a stable ID and only the current measurement.
        stable = follower.track_id if follower.track_id is not None else target.track_id
        return follower.evaluate([Track(stable, target.box, target.distance_m)], width)

    def evaluate(self, follower, tracks, bgr, stamp, feature=None, *, depth=None, blocked=False):
        self.similarity = self.min_similarity = None
        self.match_method = ""
        width = bgr.shape[1]
        locked = follower.track_id
        if not follower.keep_lost_target or (not follower.enabled and locked is None):
            return follower.evaluate(tracks, width)
        if self.last_stamp is not None:
            if stamp <= self.last_stamp:
                return self._wait(follower, "target_stale")
            if stamp - self.last_stamp > self.MAX_SAMPLE_S:
                self._interrupt()
        self.last_stamp = stamp
        if locked is None:
            if blocked:
                return self._wait(follower, "view_obstructed")
            target = follower.select_target(tracks, width)
            if target is None:
                return self._wait(follower, "ambiguous_target" if tracks else "target_lost")
        else:
            limit = self.REID_WINDOW_S if self.ready else self.MAX_GAP_S
            if self.expired or self.last_seen is None or stamp - self.last_seen > limit:
                self.expired = True
                self.references.clear()
                self.reference_colors.clear()
                self.outfit = None
                self.enrollment = "expired"
                return self._wait(follower, "target_reselect")
            if blocked:
                return self._wait(follower, "view_obstructed")
            target = next((t for t in tracks if t.track_id == self.raw_id), None)
            if self.ready and self._needs_reid(target, stamp):
                self.companion_runs.clear()
                return self._reidentify(follower, tracks, bgr, stamp, feature, depth)
            if target is None:
                return self._wait(follower, "target_id_missing" if tracks else "target_lost")

        self.candidate = None
        self.scores.clear()
        self.outfit_scores.clear()
        self.clear_scores.clear()
        if not usable_distance(target.distance_m):
            if not self.ready:
                self.enrollment = "depth"
            return self._wait(follower, "target_recovery_depth" if self.recovering else "invalid_depth")
        if self.ready and len(tracks) > 1:
            self.color_frozen = True
        if crowded(target, tracks):
            if not self.ready:
                self.enrollment = "overlap"
            return self._wait(follower, "target_overlap")
        colors = torso_colors(bgr, target.box)
        if colors is None or (locked is not None and not self._consistent(target, colors)):
            return self._wait(follower, "target_mismatch")
        if locked is None or self.recovering:
            if (target.track_id != self.confirm_id
                    or (locked is None and not self._consistent(target, colors))):
                self.confirm_id, self.count = target.track_id, 0
                if locked is None:
                    self.box, self.colors = target.box, colors
                    self.distance = target.distance_m if usable_distance(target.distance_m) else None
            self.count += 1
            if self.count < self.CONFIRM_FRAMES:
                return self._pending(follower)
        # Only learn from accepted observations. Freeze the reference during recovery.
        if locked is None:
            self.colors = colors
        elif follower.enabled and not self.recovering and len(tracks) == 1:
            self.colors = .98 * self.colors + .02 * colors
        self.last_seen, self.box, self.distance = stamp, target.box, target.distance_m
        if follower.enabled and not self.recovering:
            self._observe_companions(target, tracks)
            if self.ready:
                self._refine_outfit(bgr, target, stamp)
            else:
                if crowded(target, tracks, limit=.05):
                    self.enrollment = "overlap"
                elif locked is not None or len(tracks) == 1:
                    self._remember(feature, stamp, bgr, target.box)
        self.raw_id = target.track_id
        self.recovering = False
        self.count = 0
        return self._publish(follower, target, width)

    def _pending(self, follower):
        reason = "target_recovering" if self.recovering else "target_confirming"
        return follower.unavailable(reason if follower.enabled else follower.idle_reason)
