from pathlib import Path

import cv2
import numpy as np

from .model import ros_data_dir, sha256


MODEL_PATH = ros_data_dir() / "models" / "osnet-person.onnx"
MODEL_HASH = "ede232aa2ad68a76010861437c707a7b1207075308b666ee6cd8ff7f3cf41941"


class PersonReID:
    """Extract a unit-length appearance vector from one current detection."""

    def __init__(self, path=MODEL_PATH):
        import onnxruntime as ort
        if sha256(Path(path)) != MODEL_HASH:
            raise ValueError("Unexpected OSNet checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.mean = np.array([.485, .456, .406], np.float32)
        self.std = np.array([.229, .224, .225], np.float32)

    def extract(self, bgr, box, *, allow_edge=False):
        x0, y0, x1, y1 = map(round, box)
        h, w = bgr.shape[:2]
        # Wait for a clear crop when someone is just entering the image.
        if not allow_edge and (x0 < 2 or x1 > w - 2):
            return None
        x0, x1 = max(0, x0), min(w, x1)
        if x1 - x0 < 32 or y1 - y0 < 80:
            return None
        crop = bgr[max(0, y0):min(h, y1), x0:x1]
        if crop.shape[0] < 80:
            return None
        rgb = cv2.resize(crop, (128, 256))[:, :, ::-1].astype(np.float32)
        tensor = ((rgb / 255. - self.mean) / self.std).transpose(2, 0, 1)[None]
        vector = self.session.run(["output"], {"input": tensor})[0][0]
        norm = np.linalg.norm(vector)
        if vector.shape != (512,) or not np.isfinite(norm) or norm < 1e-6:
            return None
        return vector / norm
