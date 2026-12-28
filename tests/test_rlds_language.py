import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from prepare_data.hdf5_to_rlds.rlds_dataset.rlds_dataset import _generate_examples


class InstructionTests(unittest.TestCase):
    def test_scalar_and_singleton_utf8_instructions(self):
        text = "Pick up 蓝色方块"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.hdf5"
            for value in (text, [text], np.bytes_(text.encode("utf-8"))):
                with self.subTest(value=value):
                    with h5py.File(path, "w") as episode:
                        episode["language_raw"] = value
                        for field in ("action", "ee_action", "observations/qpos", "observations/ee_qpos"):
                            episode[field] = np.zeros((2, 17))
                        for camera in ("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"):
                            episode["observations/images/" + camera] = np.zeros((2, 4, 4, 3), dtype=np.uint8)
                    _, example = next(_generate_examples([str(path)]))
                    self.assertEqual([s["language_instruction"] for s in example["steps"]], [text, text])
