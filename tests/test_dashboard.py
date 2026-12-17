import http.client
import json
from pathlib import Path
from threading import Thread
import unittest

from roban_person_follower.dashboard_http import DashboardServer


class TestDashboard(unittest.TestCase):
    def setUp(self):
        self.band = (1.3, 1.7)
        self.stride = (.025, .02)
        self.commands = []
        self.motion_commands = []
        self.connections = 0
        self.motion_arm_error = ""
        self.server = DashboardServer(0, Path(__file__).resolve().parents[1] / "web", self)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": .02})
        self.thread.start()
        self.addCleanup(self.close)

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def snapshot(self):
        return {"online": True, "status": {"near_m": self.band[0], "far_m": self.band[1]}}

    def set_distance(self, near, far):
        self.band = (near, far)
        return True, ""

    def set_stride(self, forward, approach):
        if self.motion_arm_error:
            return False, self.motion_arm_error
        self.stride = (forward, approach)
        return True, ""

    def tracking(self, command):
        self.commands.append(command)
        return True, ""

    def connect_motion(self):
        self.connections += 1
        return not self.motion_arm_error, self.motion_arm_error

    def arm_motion(self, command):
        if self.motion_arm_error:
            return False, self.motion_arm_error
        self.motion_commands.append(command)
        return True, ""

    def stop_motion(self):
        self.motion_commands.append("stop")
        return True, ""

    def next_image(self, last):
        return (1, b"fixture-jpeg") if last == 0 else None

    def request(self, method, path, value=None, headers=None):
        client = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            options = dict(headers or {})
            if value is not None:
                options["Content-Type"] = "application/json"
            client.request(method, path, json.dumps(value) if value is not None else None, options)
            response = client.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            client.close()

    def test_page_and_annotated_video_route(self):
        page = self.request("GET", "/")[2].decode()
        self.assertIn("实时视觉", page)
        self.assertIn('data-motion="arm_once"', page)
        self.assertIn('data-motion="arm"', page)
        self.assertIn('data-motion="stop"', page)
        status, mime, content = self.request("GET", "/video.mjpg")
        self.assertEqual(status, 200)
        self.assertIn("multipart/x-mixed-replace", mime)
        self.assertIn(b"Content-Type: image/jpeg\r\n", content)
        self.assertIn(b"fixture-jpeg", content)

    def test_connect_has_its_own_route_and_never_dispatches_commands(self):
        self.assertIn('id="connect-motion"', self.request("GET", "/")[2].decode())
        path = "/api/motion/connect"
        self.assertEqual(self.request("GET", path)[0], 404)
        self.assertEqual(self.request("POST", path, {}, {"Origin": "http://external.example"})[0], 403)
        self.assertEqual(self.request("POST", path, {"command": "arm"})[0], 400)
        self.assertEqual(self.connections, 0)
        self.assertEqual(self.request("POST", path, {})[0], 200)
        self.motion_arm_error = "bodyhub_busy"
        status, _, content = self.request("POST", path, {})
        self.assertEqual((status, json.loads(content)["error"]), (503, "bodyhub_busy"))
        self.assertEqual(self.connections, 2)
        self.assertEqual(self.motion_commands + self.commands, [])

    def test_stride_update_does_not_send_motion_or_change_distance(self):
        payload = {"forward_step_m": .023, "approach_step_m": .018}
        status, _, result = self.request("POST", "/api/stride", payload)
        self.assertEqual((status, json.loads(result)["ok"]), (200, True))
        self.assertEqual(self.stride, (.023, .018))
        self.assertEqual(self.band, (1.3, 1.7))
        self.assertEqual(self.motion_commands, [])
        self.motion_arm_error = "motion_busy"
        payload["forward_step_m"] = .025
        status, _, result = self.request("POST", "/api/stride", payload)
        self.assertEqual((status, json.loads(result)["error"]), (503, "motion_busy"))
        self.assertEqual(self.stride, (.023, .018))

    def test_stride_rejects_invalid_pairs_and_cross_origin(self):
        for forward, approach in ((.051, .02), (.02, .021), (.02, 0), (.02, .004),
                                  ("0.02", .01), (True, .02), (.02, float("nan")), (float("inf"), .02)):
            payload = {"forward_step_m": forward, "approach_step_m": approach}
            status, _, result = self.request("POST", "/api/stride", payload)
            self.assertEqual((status, json.loads(result)["error"]), (400, "invalid_stride"))
        self.assertEqual(self.request("POST", "/api/stride", {"forward_step_m": .02})[0], 400)
        self.assertEqual(self.request("POST", "/api/stride", {"forward_step_m": .02, "approach_step_m": .02},
                                      {"Origin": "http://external.example"})[0], 403)
        self.assertEqual(self.stride, (.025, .02))

    def test_distance_update_and_reflected_status(self):
        status, _, content = self.request("POST", "/api/distance", {"near_m": .95, "far_m": 1.08})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(content)["ok"])
        self.assertEqual(json.loads(self.request("GET", "/api/status")[2])["status"],
                         {"near_m": .95, "far_m": 1.08})
        for near, far in ((1.5, 1.0), (False, 1.2), (float("nan"), 1.2)):
            self.assertEqual(self.request("POST", "/api/distance", {"near_m": near, "far_m": far})[0], 400)
        self.assertEqual(self.band, (.95, 1.08))

    def test_write_routes_reject_foreign_origin_and_motion_arm(self):
        self.assertEqual(self.request("GET", "/", headers={"Host": "external.example"})[0], 403)
        self.assertEqual(self.request("POST", "/api/tracking", {"command": "start"},
                                      {"Origin": "http://external.example"})[0], 403)
        self.assertEqual(self.request("POST", "/api/tracking", {"command": "arm"})[0], 400)
        self.assertEqual(self.request("POST", "/api/tracking", {"command": "stop"})[0], 200)
        self.assertEqual(self.commands, ["stop"])

    def test_motion_route_dispatches_only_follow_and_stop_commands(self):
        for command in ("arm_once", "arm"):
            status, _, content = self.request("POST", "/api/motion", {"command": command})
            self.assertEqual((status, json.loads(content)), (200, {"ok": True, "error": ""}))
        for command in ("start", "reset_estop", ["arm"]):
            self.assertEqual(self.request("POST", "/api/motion", {"command": command})[0], 400)
        self.assertEqual(self.request("POST", "/api/motion", {"command": "arm"},
                                      {"Origin": "http://external.example"})[0], 403)
        self.assertEqual(self.motion_commands, ["arm_once", "arm"])
        self.assertEqual(self.commands, [])

    def test_stop_following_does_not_require_arm_readiness_or_stop_tracking(self):
        self.motion_arm_error = "target_depth_required"
        status, _, content = self.request("POST", "/api/motion", {"command": "stop"})
        self.assertEqual((status, json.loads(content)), (200, {"ok": True, "error": ""}))
        self.assertEqual(self.motion_commands, ["stop"])
        self.assertEqual(self.commands, [])

    def test_motion_rejection_reports_why_the_command_was_blocked(self):
        self.motion_arm_error = "target_depth_required"
        status, _, content = self.request("POST", "/api/motion", {"command": "arm"})
        self.assertEqual((status, json.loads(content)),
                         (503, {"ok": False, "error": "target_depth_required"}))
        self.assertEqual(self.motion_commands, [])
