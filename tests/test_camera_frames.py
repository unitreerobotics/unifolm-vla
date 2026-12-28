import unittest

import torch

from prepare_data.convert_lerobot_to_hdf5 import LeRobotDataProcessor


def step():
    data = {"task": "demo", "observation.images.head": torch.ones(3, 4, 5)}
    for kind in ("observation", "action"):
        for side in ("left", "right"):
            data[f"{kind}.{side}_arm"] = torch.zeros(7)
            data[f"{kind}.{side}_ee"] = torch.zeros(6)
            data[f"{kind}.{side}_gripper"] = torch.tensor(0.0)
        data[f"{kind}.body"] = torch.zeros(15)
    return data


class Frames(list):
    episode_data_index = {"from": torch.tensor([0]), "to": torch.tensor([2])}


class CameraTests(unittest.TestCase):
    def test_reject_partial_camera_streams(self):
        for missing in (0, 1):
            processor = LeRobotDataProcessor.__new__(LeRobotDataProcessor)
            processor.image_dtype = "to_unit8"
            processor.dataset = Frames([step(), step()])
            processor.dataset[1 - missing]["observation.images.wrist"] = torch.ones(3, 4, 5)
            with self.assertRaisesRegex(ValueError, "camera"):
                processor.process_episode(0)

    def test_consistent_cameras(self):
        processor = LeRobotDataProcessor.__new__(LeRobotDataProcessor)
        processor.image_dtype = "to_unit8"
        processor.dataset = Frames([step(), step()])
        episode = processor.process_episode(0)
        self.assertEqual(len(episode["cameras"]["head"]), 2)
