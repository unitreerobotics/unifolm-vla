import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from prepare_data.convert_lerobot_to_hdf5 import H5Writer


class EpisodeOutputTest(unittest.TestCase):
    def test_failed_write_can_be_retried_without_losing_the_last_good_file(self):
        episode = dict(
            episode_index=7, episode_length=2, task="pick up the cube", cameras={},
            state=[[1], [2]], action=[[3], [4]], ee_state=[[1], [2]], ee_action=[[3], [4]],
            data_cfg=dict(state_dim=1, action_dim=1, ee_state_dim=1, ee_action_dim=1),
        )
        invalid = dict(episode, action=[[1, 2], [3, 4]])
        with tempfile.TemporaryDirectory() as folder:
            writer = H5Writer(Path(folder))
            path = Path(folder) / "episode_7.hdf5"
            with self.assertRaises(TypeError):
                writer.write_to_h5(invalid)
            self.assertFalse(path.exists())

            writer.write_to_h5(episode)
            with self.assertRaises(TypeError):
                writer.write_to_h5(invalid)
            with h5py.File(path) as saved:
                np.testing.assert_array_equal(saved["action"][:], episode["action"])
            self.assertEqual(list(Path(folder).iterdir()), [path])
