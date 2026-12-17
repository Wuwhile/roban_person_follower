import csv
import os
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import cv2
import numpy as np

from roban_person_follower.core import DepthCorrection, Follower, Settings, Track
from roban_person_follower.detector import PersonDetector
from roban_person_follower.model import MODEL_SHA256, sha256
from roban_person_follower.run_log import RunLog
from roban_person_follower.tracker import PersonTracker, TargetGuard


class TrackerTest(unittest.TestCase):
    def test_high_then_low_confidence_preserves_id_and_empty_frame_clears_target(self):
        tracker = PersonTracker(0.25)
        depth = np.full((100, 100), 1500, dtype=np.uint16)
        high_score = np.array([[20, 15, 80, 95, 0.9]], dtype=np.float32)
        low_score = np.array([[21, 15, 81, 95, 0.25]], dtype=np.float32)
        first = tracker.update(high_score, depth)[0]
        continued = tracker.update(low_score, depth)[0]
        self.assertEqual(first.track_id, continued.track_id)
        self.assertAlmostEqual(continued.distance_m, 1.5)
        self.assertEqual(tracker.update(np.empty((0, 5), dtype=np.float32), depth), [])

    def test_hand_does_not_move_tracker_or_steal_lock(self):
        tracker = PersonTracker(.25, track_buffer=60)
        guard = TargetGuard()
        follower = Follower(Settings(), keep_lost_target=True)
        follower.command("start")
        bgr = np.full((480, 640, 3), (110, 90, 80), np.uint8)
        depth = np.full((480, 640), 910, np.uint16)
        person = np.array([[289, 0, 584, 480, .93]], np.float32)
        # Field examples: hand near the lens spanned almost the entire width,
        # then shrank into the bottom half of the image.
        hands = np.array([[0, 0, 584, 480, .92], [295, 225, 596, 480, .91],
                          [323, 174, 544, 480, .93]], np.float32)
        stamp = 0.

        def frame(det, z):
            nonlocal stamp
            stamp += .04
            tracks = tracker.update(det, z, protect=True)
            return guard.evaluate(follower, tracks, bgr, stamp, depth=z, blocked=tracker.blocked)

        for _ in range(6):
            selected = frame(person, depth)
        identity = selected.target.track_id
        previous = (guard.last_seen, guard.box, guard.distance)
        for _ in range(8):
            for hand in hands:
                self.assertEqual(frame(hand[None], depth * 0).stop_reason, "view_obstructed")
                self.assertEqual((guard.last_seen, guard.box, guard.distance), previous)
        for _ in range(2):
            self.assertIsNone(frame(person, depth).target)
        self.assertEqual(frame(person, depth).target.track_id, identity)
        self.assertEqual(guard.raw_id, identity)

    def test_near_object_rejected_even_if_torso_median_still_valid(self):
        tracker = PersonTracker(.25)
        det = np.array([[150, 0, 440, 480, .96]], np.float32)
        for dtype, scale in ((np.float32, 1.), (np.uint16, 1000.)):
            z = np.full((480, 640), 1.0 * scale, dtype=dtype)
            z[260:360] = .23 * scale
            self.assertEqual(tracker.update(det, z, protect=True), [])
            self.assertTrue(tracker.blocked)
            self.assertEqual(tracker.update(np.array([[0, 180, 639, 479, .9]], np.float32),
                                            np.ones_like(z)*scale, protect=True), [])
            self.assertTrue(tracker.blocked)

    def test_calibrated_distances_drive_hold_forward_and_invalid_stop(self):
        model = DepthCorrection(1.0, -.168, .70, 1.55)
        tracker = PersonTracker(0.25, model)
        follower = Follower(Settings())
        follower.command("start")
        detection = np.array([[20, 15, 80, 95, 0.9]], dtype=np.float32)
        for raw_mm, action, reason in ((1173, "hold", ""), (1450, "forward", ""),
                                       (1551, "stop", "invalid_depth")):
            depth = np.full((100, 100), raw_mm, dtype=np.uint16)
            result = follower.evaluate(tracker.update(detection, depth), 100)
            self.assertEqual((result.action, result.stop_reason), (action, reason))


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.follower = Follower(Settings(), keep_lost_target=True)
        self.follower.command("start")
        self.guard = TargetGuard()
        self.frame = np.full((100, 100, 3), (30, 30, 180), dtype=np.uint8)
        self.person = Track(7, (20, 15, 80, 95), 1.5)
        self.stamp = 0.

    def see(self, *tracks, dt=.04):
        self.stamp += dt
        return self.guard.evaluate(self.follower, tracks, self.frame, self.stamp)

    def lock(self):
        for _ in range(2):
            self.assertIsNone(self.see(self.person).target)
        self.assertEqual(self.see(self.person).target, self.person)

    def test_initial_confirmation_restarts_on_id_or_appearance_change(self):
        self.assertEqual(self.see(self.person).stop_reason, "target_confirming")
        self.assertIsNone(self.see(Track(9, self.person.box, 1.5)).target)
        self.assertIsNone(self.see(self.person).target)
        self.frame[:] = (200, 20, 30)
        self.lock()

    def test_real_bytetrack_recovers_after_40_empty_frames_without_prediction(self):
        tracker = PersonTracker(.25, track_buffer=60)
        depth = np.full((100, 100), 1500, dtype=np.uint16)
        detection = np.array([[20, 15, 80, 95, .9]], dtype=np.float32)
        for _ in range(3):
            result = self.see(*tracker.update(detection, depth))
        original_id = result.target.track_id
        for _ in range(40):
            self.assertIsNone(self.see(*tracker.update(detection[:0], depth)).target)
        for _ in range(2):
            result = self.see(*tracker.update(detection, depth))
            self.assertEqual(result.stop_reason, "target_recovering")
            self.assertIsNone(result.target)
        self.assertEqual(self.see(*tracker.update(detection, depth)).target.track_id, original_id)

    def test_no_switch_after_expiry_even_if_id_returns(self):
        self.lock()
        self.assertEqual(self.see(Track(8, self.person.box, 1.5)).stop_reason, "target_id_missing")
        self.assertEqual(self.see(dt=2.5).stop_reason, "target_reselect")
        for _ in range(4):
            self.assertIsNone(self.see(self.person).target)
        self.assertEqual(self.follower.track_id, 7)

    def test_overlap_then_same_id_different_shirt(self):
        self.lock()
        self.assertEqual(self.see(self.person, Track(8, (25, 15, 85, 95), 1.4)).stop_reason,
                         "target_overlap")
        self.frame[:] = (200, 20, 20)
        for _ in range(5):
            self.assertEqual(self.see(self.person).stop_reason, "target_mismatch")
        self.frame[:] = (55, 55, 205)
        self.lock()

    def test_far_bystander_allowed_but_position_and_distance_jumps_rejected(self):
        self.lock()
        self.assertEqual(self.see(self.person, Track(8, (0, 0, 15, 90), 1.8)).target, self.person)
        for other in (Track(7, (75, 15, 105, 95), 1.5), Track(7, self.person.box, 2.5)):
            self.assertEqual(self.see(other).stop_reason, "target_mismatch")

    def test_no_depth_never_acquires_or_refreshes_a_lock(self):
        hand = Track(7, (35, 40, 87, 96), None)
        for _ in range(10):
            self.assertIsNone(self.see(hand).target)
        self.assertIsNone(self.follower.track_id)
        self.lock()
        old = (self.guard.box, self.guard.last_seen)
        for _ in range(10):
            self.assertIsNone(self.see(hand).target)
            self.assertEqual((self.guard.box, self.guard.last_seen), old)
        self.lock()

    def test_recovery_needs_fresh_frames_and_depth(self):
        self.lock()
        missing = Track(7, self.person.box, None)
        self.assertEqual(self.see(missing).stop_reason, "invalid_depth")
        self.assertEqual(self.see(self.person, dt=.25).stop_reason, "target_recovering")
        self.assertEqual(self.see(self.person, dt=0).stop_reason, "target_stale")
        self.assertIsNone(self.see(self.person).target)
        self.assertEqual(self.see(missing).stop_reason, "target_recovery_depth")
        self.lock()

    def test_stop_preserves_lock_and_observe_is_unchanged(self):
        self.lock()
        self.follower.command("stop")
        self.assertEqual(self.see(self.person).action, "stop")
        self.assertIsNone(self.see(Track(9, self.person.box, 1.5)).target)
        self.follower.command("start")
        self.lock()
        self.follower = Follower(Settings())
        self.follower.command("start")
        self.assertEqual(self.see(self.person).target, self.person)

    def test_log_distinguishes_missing_original_from_empty_scene(self):
        self.lock()
        other = Track(8, self.person.box, 1.5)
        with TemporaryDirectory() as directory:
            log = RunLog(Path(directory))
            try:
                log.record("frame", 1., "field_test", True, self.see(other), None,
                           locked_id=self.follower.track_id, tracks=[other])
            finally:
                log.close()
            with log.path.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual((row["locked_id"], row["visible_ids"], row["track_id"]), ("7", "8", ""))


class ReIDTest(unittest.TestCase):
    def setUp(self):
        self.follower = Follower(Settings(), keep_lost_target=True)
        self.follower.command("start")
        self.guard = TargetGuard()
        self.image = np.full((240, 400, 3), (40, 60, 190), dtype=np.uint8)
        self.first = Track(7, (10, 15, 100, 215), 1.5)
        self.returned = Track(19, (240, 15, 330, 215), 1.8)
        self.stamp = 0.
        self.same = np.array([1., 0.])
        for _ in range(8):
            self.see(self.first)
        self.assertTrue(self.guard.ready)

    def see(self, *tracks, dt=.08, feature="same"):
        self.stamp += dt
        if isinstance(feature, str):
            feature = self.same
        if self.guard.feature_track(tracks, self.stamp) is None:
            feature = None
        return self.guard.evaluate(self.follower, tracks, self.image, self.stamp, feature)

    def confirm(self, track):
        for _ in range(4):
            decision = self.see(track)
            self.assertIsNone(decision.target)
            self.assertEqual(decision.stop_reason, "reid_confirming")
        result = self.see(track)
        self.assertEqual(result.target, Track(7, track.box, track.distance_m))
        self.assertEqual(self.guard.raw_id, track.track_id)
        self.assertEqual(self.see(track).target, result.target)

    def test_field_return_with_companion_first_in_list(self):
        self.guard = TargetGuard()
        self.follower.command("end")
        self.follower.command("start")
        person = Track(30, (155, 15, 245, 215), 1.5)
        companion = Track(36, (10, 15, 95, 215), 1.6)
        for _ in range(4):
            self.see(Track(30, person.box, None))
        self.assertEqual(self.guard.enrollment, "depth")
        self.assertIsNone(self.follower.track_id)
        for _ in range(3):
            self.see(companion, person)
        self.assertEqual(self.follower.track_id, 30)
        self.assertEqual(self.guard.feature_track([companion, person], self.stamp + .08), person)
        for _ in range(12):
            self.see(companion, person)
        self.assertTrue(self.guard.ready)
        self.assertEqual(self.guard.bystanders, {36})
        self.see(companion, dt=3.)
        for _ in range(8):
            self.assertIsNone(self.see(companion).target)
        self.assertEqual(self.guard.feature_track([companion, self.returned], self.stamp + .08), self.returned)
        for _ in range(4):
            self.assertIsNone(self.see(companion, self.returned).target)
        self.assertEqual(self.see(companion, self.returned).target.track_id, 30)
        self.assertEqual(self.guard.raw_id, 19)

    def test_overlap_does_not_enroll_or_confirm(self):
        self.guard = TargetGuard()
        self.follower.command("end")
        self.follower.command("start")
        for _ in range(4):
            self.see(self.first, feature=None)
        overlap = Track(55, (82, 15, 175, 215), 1.8)
        for _ in range(10):
            self.see(overlap, self.first)
        self.assertEqual(self.guard.references, [])
        self.assertEqual(self.guard.enrollment, "overlap")
        for _ in range(7):
            self.see(self.first)
        self.assertTrue(self.guard.ready)
        self.see(dt=3.)
        other = Track(55, (250, 15, 340, 215), 1.6)
        for _ in range(8):
            self.assertEqual(self.see(other, self.returned).stop_reason, "reid_ambiguous")

    def test_incomplete_bad_reference_can_be_replaced_but_ready_set_is_frozen(self):
        self.guard = TargetGuard()
        self.follower.command("end")
        self.follower.command("start")
        wrong = np.array([0., 1.])
        for _ in range(3):
            self.see(self.first, feature=wrong)
        self.assertEqual(len(self.guard.references), 1)
        for _ in range(8):
            self.see(self.first)
        self.assertTrue(self.guard.ready)
        for _ in range(5):
            self.see(self.first, feature=wrong)
        self.assertTrue(all(np.array_equal(v, self.same) for v in self.guard.references))

    def test_two_strong_references_require_a_floor_on_the_third(self):
        self.see(dt=3.)
        for lowest in (.76, .79):
            self.guard.references[0] = np.array([lowest, np.sqrt(1-lowest**2)])
            for _ in range(4):
                self.assertIsNone(self.see(self.returned).target)
            result = self.see(self.returned)
            self.assertAlmostEqual(self.guard.min_similarity, lowest)
            self.assertEqual(result.target is not None, lowest > .78)

    # Actual median and minimum scores from the T52 -> T57 return.
    FIELD_SCORES = ((.804, .763), (.820, .792), (.798, .771), (.798, .776),
                    (.834, .759), (.818, .737), (.839, .761), (.813, .723), (.829, .745),
                    (.805, .712), (.823, .740), (.819, .745), (.843, .806))

    def outfit_setup(self):
        self.guard = TargetGuard()
        self.follower.command("end")
        self.follower.command("start")
        self.image[:75] = (216, 216, 217)
        self.image[75:] = (122, 105, 86)
        self.same = np.array([1., 0., 0.])
        for _ in range(8):
            self.see(self.first)
        self.guard.references[0] = np.array([.9, np.sqrt(.19), 0.])
        self.assertTrue(self.guard.ready)
        self.see(dt=2.5)

    def field_frame(self, scores, *others, depth=None):
        median, lowest = scores
        y = (lowest - .9 * median) / np.sqrt(.19)
        v = np.array([median, y, np.sqrt(1-median**2-y**2)])
        self.stamp += .05
        tracks = (self.returned, *others)
        if self.guard.feature_track(tracks, self.stamp) is None:
            v = None
        return self.guard.evaluate(self.follower, tracks, self.image, self.stamp, v, depth=depth)

    def test_same_raw_id_after_large_position_change_rechecks_immediately(self):
        self.see(dt=.35)
        shifted = Track(7, self.returned.box, 1.6)
        self.assertIsNone(self.see(shifted, feature=np.array([0.,1.])).target)
        self.confirm(shifted)
        self.assertLess(self.stamp, 2.5)

    def test_hand_block_freezes_enrollment_and_release_needs_current_measurements(self):
        self.outfit_setup()
        saved = self.guard.outfit.copy()
        for _ in range(20):
            self.stamp += .04
            result = self.guard.evaluate(self.follower, [], self.image, self.stamp, blocked=True)
            self.assertEqual(result.stop_reason, "view_obstructed")
            self.assertIsNone(result.target)
        np.testing.assert_array_equal(self.guard.outfit, saved)
        self.assertTrue(self.guard.ready)
        self.assertEqual(self.guard.raw_id, 7)

    def test_one_frame_split_cannot_permanently_ban_the_returning_track(self):
        # T8 and T9 coexisted for one frame before an obstruction.
        self.outfit_setup()
        self.guard.last_seen = self.stamp
        self.guard.recovering = False
        self.see(self.first, self.returned)
        self.assertNotIn(19, self.guard.bystanders)
        self.assertIn(19, self.guard.transient_ids)
        self.see(dt=1.25)
        z = np.full(self.image.shape[:2], 1450, np.uint16)
        for _ in range(6):
            self.assertIsNone(self.field_frame((.88,.86), depth=z*0).target)
        for _ in range(4):
            self.assertIsNone(self.field_frame((.88,.86), depth=z).target)
        self.assertEqual(self.field_frame((.88,.86), depth=z).target.track_id, 7)
        self.assertEqual(self.guard.raw_id, 19)
        self.assertNotIn(19, self.guard.transient_ids)

    def test_confirmed_companion_stays_excluded_despite_similar_clothes(self):
        self.outfit_setup()
        self.guard.last_seen = self.stamp
        self.guard.recovering = False
        for _ in range(5):
            self.see(self.first, self.returned)
        self.assertIn(19, self.guard.bystanders)
        self.see(dt=1.25)
        z = np.full(self.image.shape[:2], 1450, np.uint16)
        for _ in range(9):
            self.assertIsNone(self.field_frame((.90,.86), depth=z).target)

    def test_real_t73_score_run_requires_two_clear_depth_bands_and_outfit(self):
        scores = [(.7835,.7577), (.8188,.7874), (.8121,.7828), (.8177,.8035),
                  (.7917,.7831), (.7999,.789)]
        for clear in (False, True):
            self.outfit_setup()
            z = np.full(self.image.shape[:2], 1450, np.uint16)
            if not clear:
                z[120:185] = 250
            for pair in scores[:-1]:
                self.assertIsNone(self.field_frame(pair, depth=z).target)
            result = self.field_frame(scores[-1], depth=z)
            self.assertEqual(result.target is not None, clear)

    def test_strong_three_frame_recovery_needs_depth_and_clothing(self):
        self.outfit_setup()
        z = np.full(self.image.shape[:2], 1.45, np.float32)
        for pair in ((.851,.848), (.887,.880)):
            self.assertIsNone(self.field_frame(pair, depth=z).target)
        self.assertEqual(self.field_frame((.878,.878), depth=z).target.track_id, 7)
        self.assertEqual(self.guard.match_method, "rgbd")

    def test_edge_crop_needs_one_visible_side_clear_depth_and_matching_clothing(self):
        self.outfit_setup()
        z = np.full(self.image.shape[:2], 1.4, np.float32)
        edge = Track(19, (-3, 15, 140, 215), 1.8)
        self.assertTrue(self.guard.edge_crop_allowed(edge, self.image, z))
        for box in ((-50, 15, 110, 215), (0, 15, 30, 215), (0, 15, 400, 215)):
            self.assertFalse(self.guard.edge_crop_allowed(Track(19, box, 1.8), self.image, z))
        self.assertFalse(self.guard.edge_crop_allowed(edge, self.image, z*0))
        self.image[:75] = (60, 80, 200)
        self.assertFalse(self.guard.edge_crop_allowed(edge, self.image, z))

    def test_field_scores_with_matching_two_tone_clothing(self):
        self.outfit_setup()
        self.image[:75] = (199, 198, 196)
        self.image[75:] = (114, 98, 87)
        for pair in self.FIELD_SCORES[:8]:
            self.assertIsNone(self.field_frame(pair).target)
        self.assertEqual(self.field_frame(self.FIELD_SCORES[8]).target.track_id, 7)
        self.assertEqual(self.guard.raw_id, 19)

    def test_partial_view_uses_clearer_pre_loss_samples_only(self):
        self.guard = TargetGuard()
        self.follower.command("end")
        self.follower.command("start")
        self.image[:75], self.image[75:] = (122, 123, 123), (85, 83, 71)
        for _ in range(8):
            self.see(Track(52, self.first.box, .72))
        self.image[:75], self.image[75:] = (194, 195, 192), (81, 81, 68)
        for _ in range(20):
            self.see(Track(52, self.first.box, 1.13))
        self.assertGreater(self.guard.outfit[0].mean(), 180)
        before = self.guard.outfit.copy()
        self.see(dt=2.5)
        self.image[:75], self.image[75:] = (161, 162, 159), (52, 53, 43)
        self.guard.references = [np.array([.9, np.sqrt(.19), 0.]), np.array([1.,0.,0.]), np.array([1.,0.,0.])]
        for pair in self.FIELD_SCORES[:9]:
            result = self.field_frame(pair)
        self.assertEqual(result.target.track_id, 52)
        for _ in range(8):
            self.see(self.returned)
        np.testing.assert_array_equal(before, self.guard.outfit)

    def test_field_scores_cannot_match_changed_jacket_or_trousers(self):
        for garment in (slice(0, 75), slice(75, None)):
            self.outfit_setup()
            self.image[garment] = (70, 80, 200)
            for pair in self.FIELD_SCORES:
                self.assertIsNone(self.field_frame(pair).target)

    def test_outfit_window_resets_on_other_person_depth_or_tracking_gap(self):
        for interruption in ("other", "depth", "gap", "weak"):
            self.outfit_setup()
            for pair in self.FIELD_SCORES[:8]:
                self.assertIsNone(self.field_frame(pair).target)
            self.assertEqual(len(self.guard.outfit_scores), 8)
            if interruption == "other":
                self.field_frame(self.FIELD_SCORES[8], Track(40, self.first.box, 1.2))
            elif interruption == "depth":
                self.see(Track(19, self.returned.box, None))
            elif interruption == "gap":
                self.stamp += .25
            else:
                self.field_frame((.84, .67))
            self.assertIsNone(self.field_frame(self.FIELD_SCORES[8]).target)
            self.assertEqual(len(self.guard.outfit_scores), 1)

    def test_outfit_alone_never_confirms_and_expires(self):
        self.outfit_setup()
        for _ in range(18):
            self.assertIsNone(self.field_frame((.79, .75)).target)
        self.assertEqual(self.see(dt=15).stop_reason, "target_reselect")
        self.assertIsNone(self.guard.outfit)
        self.assertFalse(self.guard.outfit_scores)

    def test_return_from_other_side_with_new_raw_id(self):
        self.assertEqual(self.see(dt=4.).stop_reason, "target_searching")
        self.confirm(self.returned)
        self.assertEqual(self.see(self.returned).action, "turn_right")
        self.assertEqual(self.see(self.first).stop_reason, "target_id_missing")
        self.assertEqual(self.follower.track_id, 7)

    def test_no_match_on_shirt_alone_or_embedding_alone(self):
        self.see(dt=3.)
        for _ in range(6):
            self.assertEqual(self.see(self.returned, feature=np.array([0., 1.])).stop_reason,
                             "reid_mismatch")
        self.image[:] = (190, 60, 40)
        self.assertEqual(self.see(self.returned).stop_reason, "reid_color")
        self.assertEqual(self.guard.raw_id, 7)

    def test_competing_people_or_bystander_do_not_take_over(self):
        self.see(self.first, self.returned)
        self.see(dt=1.)
        self.assertEqual(self.see(self.returned, self.first, dt=3.).stop_reason, "reid_ambiguous")
        for _ in range(6):
            self.assertEqual(self.see(self.returned).stop_reason, "reid_mismatch")

    def test_missing_embeddings_depth_and_stale_frames_break_confirmation(self):
        self.see(dt=4.)
        for _ in range(4):
            self.see(self.returned)
        self.assertEqual(self.see(self.returned, feature=None).stop_reason, "reid_crop")
        self.see(self.returned)
        self.assertEqual(self.see(Track(19, self.returned.box, None)).stop_reason, "target_recovery_depth")
        self.see(self.returned)
        self.assertEqual(self.see(self.returned, dt=0.).stop_reason, "target_stale")
        self.confirm(self.returned)

    def test_new_id_or_sample_gap_restarts_confirmation(self):
        self.see(dt=5.)
        for _ in range(4):
            self.see(Track(20, self.returned.box, 1.8))
        self.assertIsNone(self.see(self.returned).target)
        self.stamp += .4
        self.confirm(self.returned)

    def test_stop_and_expiry_never_reassign(self):
        self.follower.command("stop")
        for _ in range(6):
            self.assertIsNone(self.see(self.returned, dt=.3).target)
        self.follower.command("start")
        self.assertEqual(self.see(self.returned, dt=15.).stop_reason, "target_reselect")
        self.assertFalse(self.guard.ready)
        self.assertEqual(self.see(self.first).stop_reason, "target_reselect")

    def scored(self, score):
        feature = np.array([score, np.sqrt(1 - score ** 2)])
        return self.see(self.returned, feature=feature)

    def test_return_with_fluctuating_scores_preserves_identity(self):
        self.see(dt=3.)
        for score in (.820, .823, .836, .846, .842, .847):
            self.assertIsNone(self.scored(score).target)
        result = self.scored(.826)
        self.assertEqual(result.target, Track(7, self.returned.box, self.returned.distance_m))

    def test_two_borderline_frames_allowed_with_strong_peak(self):
        self.see(dt=4.)
        for score in (.801, .781, .832, .833, .821, .845):
            self.assertIsNone(self.scored(score).target)
        self.assertEqual(self.scored(.833).target.track_id, 7)

    def test_no_peak_or_too_few_supporting_frames_cannot_match(self):
        self.see(dt=4.)
        for score in [.835] * 12 + [.69] + [.85, .79, .81, .80] * 4:
            self.assertIsNone(self.scored(score).target)

    def test_window_needs_good_current_frame_and_resets_on_outlier(self):
        self.see(dt=4.)
        for score in (.845, .83, .83, .83, .83, .83, .79, .77, .85, .85, .85, .85):
            self.assertIsNone(self.scored(score).target)
        self.assertEqual(self.scored(.85).target.track_id, 7)

    def test_window_resets_on_ambiguous_frame_and_invalid_depth(self):
        self.see(dt=4.)
        for interruption in ((self.first, self.returned), (Track(19, self.returned.box, None),)):
            for score in (.83, .85, .83, .83, .83, .83):
                self.assertIsNone(self.scored(score).target)
            self.assertIsNone(self.see(*interruption).target)
            self.assertIsNone(self.scored(.83).target)
            self.see()

    def test_old_raw_id_also_needs_reid_after_long_gap(self):
        self.see(dt=4.)
        self.assertEqual(self.see(self.first, feature=np.array([.6, .8])).stop_reason, "reid_mismatch")
        self.confirm(self.first)


@unittest.skipUnless(all(os.environ.get(k) for k in
                         ("ROBAN_TEST_MODEL", "ROBAN_TEST_IMAGE", "ROBAN_TEST_REID")),
                     "Set the YOLOX, multi-person image and OSNet paths")
class RealReIDTest(unittest.TestCase):
    def test_companion_stays_visible_across_a_new_track_with_real_features(self):
        from roban_person_follower.reid import PersonReID
        image = cv2.imread(os.environ["ROBAN_TEST_IMAGE"])
        detector = PersonDetector(Path(os.environ["ROBAN_TEST_MODEL"]), threads=2)
        model = PersonReID(os.environ["ROBAN_TEST_REID"])
        boxes = [tuple(b[:4]) for b in detector.detect(image) if model.extract(image, b[:4]) is not None]
        self.assertGreaterEqual(len(boxes), 2)
        # Center one crop in a controlled scene, then change both order and track ID.
        scene = np.zeros((400, 900, 3), np.uint8)
        center, side = (380, 20, 520, 380), (60, 20, 200, 380)
        for box, dest in zip(boxes, (center, side)):
            x, y, r, b = map(round, box)
            a, top, c, bottom = dest
            scene[top:bottom, a:c] = cv2.resize(image[y:b, x:r], (c-a, bottom-top))
        guard = TargetGuard()
        follower = Follower(Settings(), keep_lost_target=True)
        follower.command("start")
        stamp = 0.

        def frame(*tracks, dt=.08):
            nonlocal stamp
            stamp += dt
            crop = guard.feature_track(tracks, stamp)
            feature = model.extract(scene, crop.box) if crop is not None else None
            return guard.evaluate(follower, tracks, scene, stamp, feature)

        companion = Track(36, side, 1.3)
        for _ in range(12):
            frame(companion, Track(30, center, .95))
        self.assertTrue(guard.ready)
        self.assertEqual(follower.track_id, 30)
        self.assertIsNone(frame(companion, dt=4.).target)
        for _ in range(8):
            self.assertIsNone(frame(Track(38, side, 1.3)).target)
        for _ in range(6):
            result = frame(companion, Track(40, center, 1.25))
        self.assertEqual((result.target.track_id, guard.raw_id), (30, 40))

    def test_osnet_edge_crop_is_opt_in_and_clamps_negative_pixels(self):
        from roban_person_follower.reid import PersonReID
        model = PersonReID(os.environ["ROBAN_TEST_REID"])
        image = cv2.imread(os.environ["ROBAN_TEST_IMAGE"])
        self.assertIsNone(model.extract(image, (-2, 10, 150, 270)))
        edge = model.extract(image, (-2, 10, 150, 270), allow_edge=True)
        self.assertIsNotNone(edge)
        np.testing.assert_allclose(edge, model.extract(image, (0, 10, 150, 270), allow_edge=True))
        self.assertIsNone(model.extract(image, (-100, 10, 15, 270), allow_edge=True))

    def test_real_photo_new_bytetrack_id_and_different_person(self):
        from roban_person_follower.reid import PersonReID
        detector = PersonDetector(Path(os.environ["ROBAN_TEST_MODEL"]), threads=2)
        reid = PersonReID(os.environ["ROBAN_TEST_REID"])
        image = cv2.imread(os.environ["ROBAN_TEST_IMAGE"])
        boxes = detector.detect(image)
        visible = [box for box in boxes if reid.extract(image, box[:4]) is not None]
        self.assertGreaterEqual(len(visible), 2)
        tracker = PersonTracker(.25, track_buffer=60)
        guard = TargetGuard()
        follower = Follower(Settings(), keep_lost_target=True)
        follower.command("start")
        depth = np.full(image.shape[:2], 1500, dtype=np.uint16)
        stamp = 0.

        def frame(detections, bgr=image):
            nonlocal stamp
            stamp += .08
            tracks = tracker.update(np.asarray(detections, np.float32).reshape(-1, 5), depth)
            crop = guard.feature_track(tracks, stamp)
            feature = reid.extract(bgr, crop.box) if crop is not None else None
            return guard.evaluate(follower, tracks, bgr, stamp, feature)

        for _ in range(9):
            frame([visible[0]])
        self.assertTrue(guard.ready)
        original = guard.raw_id
        for _ in range(65):
            self.assertIsNone(frame([]).target)
        for _ in range(7):
            self.assertIsNone(frame([visible[1]]).target)
        for _ in range(8):
            decision = frame([visible[0]], cv2.convertScaleAbs(image, alpha=.95, beta=5))
        self.assertNotEqual(guard.raw_id, original)
        self.assertEqual(decision.target.track_id, original)


@unittest.skipUnless(os.environ.get("ROBAN_TEST_MODEL") and os.environ.get("ROBAN_TEST_IMAGE"),
                     "Set ROBAN_TEST_MODEL and ROBAN_TEST_IMAGE for the real CPU model smoke test")
class RealModelTest(unittest.TestCase):
    def test_official_yolox_on_cpu_with_person_photo_and_synthetic_depth(self):
        model = Path(os.environ["ROBAN_TEST_MODEL"])
        self.assertEqual(sha256(model), MODEL_SHA256)
        image = cv2.imread(os.environ["ROBAN_TEST_IMAGE"], cv2.IMREAD_COLOR)
        self.assertIsNotNone(image, "Cannot open ROBAN_TEST_IMAGE")
        detector = PersonDetector(model, threads=2)
        self.assertEqual(detector.session.get_providers(), ["CPUExecutionProvider"])
        detections = detector.detect(image)
        self.assertGreaterEqual(len(detections), 1)
        depth = np.full(image.shape[:2], 1500, dtype=np.uint16)
        tracks = PersonTracker(0.25).update(detections, depth)
        self.assertGreaterEqual(len(tracks), 1)
        for track in tracks:
            self.assertAlmostEqual(track.distance_m, 1.5)


if __name__ == "__main__":
    unittest.main()
