"""Connection and stop races with fake ROS services. No hardware commands."""
from collections import deque
import importlib.util
from pathlib import Path
from threading import Lock, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def motion_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "supervised_motion_node.py"
    spec = importlib.util.spec_from_file_location("motion_fixture", path)
    module = importlib.util.module_from_spec(spec)
    names = ("rospy", "message_filters", "sensor_msgs.msg", "std_msgs.msg",
             "std_srvs.srv", "roban_person_follower.msg", "roban_person_follower.srv")
    with patch.dict("sys.modules", {name: Mock() for name in names}):
        spec.loader.exec_module(module)
    module.rospy.is_shutdown.return_value = False
    return module


class TestMotionConnect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = motion_module()

    def setUp(self):
        module = self.module
        node = self.node = module.MotionNode.__new__(module.MotionNode)
        node.worker_lock, node.lock = Lock(), RLock()
        node.queue = deque()
        node.pending_band = node.session = None
        node.near, node.far = .95, 1.08
        node.cfg = module.MotionSettings()
        node.estop = False
        node.device, node.notify = Mock(), Mock()
        node.device.service.side_effect = [SimpleNamespace(data=0), SimpleNamespace(data="preReady")]

    def test_connect_is_idle_and_idempotent(self):
        node = self.node
        for command in ("arm_once", "arm"):
            node.receive_motion_command(SimpleNamespace(data=command))
        self.assertFalse(node.queue)
        self.assertEqual(node.connect_motion(None), (True, ""))
        session = node.session
        self.assertFalse(session.engaged)
        self.assertEqual(node.connect_motion(None), (True, ""))
        self.assertIs(node.session, session)
        node.notify.assert_called_once_with("standby", "none", "startup", 0)
        self.assertEqual([c.args[0] for c in node.device.service.call_args_list],
                         ["GetMasterID", "GetStatus"])
        self.assertEqual(len(node.device.method_calls), 2)

    def test_unavailable_and_busy_hub_fail_closed(self):
        node = self.node
        node.device.service.side_effect = TimeoutError()
        self.assertEqual(node.connect_motion(None), (False, "bodyhub_unavailable"))
        for owner, state in ((47, "preReady"), (0, "walking")):
            node.device.service.side_effect = [SimpleNamespace(data=owner), SimpleNamespace(data=state)]
            self.assertEqual(node.connect_motion(None), (False, "bodyhub_busy"))
        self.assertIsNone(node.session)

    def test_estop_and_concurrent_connect(self):
        node = self.node
        with node.worker_lock:
            self.assertEqual(node.connect_motion(None), (False, "motion_busy"))
        node.estop = True
        self.assertEqual(node.connect_motion(None), (False, "estop"))
        node.device.service.assert_not_called()
        self.assertIsNone(node.session)

    def test_stop_during_readback_wins(self):
        node = self.node

        def read(service, *args, **kwargs):
            if service == "GetMasterID":
                return SimpleNamespace(data=0)
            node.receive_motion_command(SimpleNamespace(data="stop"))
            return SimpleNamespace(data="preReady")

        node.device.service.side_effect = read
        self.assertEqual(node.connect_motion(None), (False, "motion_busy"))
        self.assertIsNone(node.session)
        self.assertEqual(list(node.queue), ["stop"])
