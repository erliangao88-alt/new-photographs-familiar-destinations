"""Verify selected images, regional STOP labels, rewards and balanced lane assignment."""
import unittest

import numpy as np
import torch

from experiments.four_room.environment import ASSET_ROOT, SCENES, make_room, read_catalog


class SelectedTasks(unittest.TestCase):
    def test_resets_stops_and_rewards(self):
        catalog = read_catalog()
        for scene in SCENES:
            with self.subTest(scene=scene):
                cfg = {"gamma": .958, "lanes_per_room": 512}
                room = make_room(cfg, "cpu", scene)
                try:
                    room.reset(render=False)
                    counts = torch.bincount(room.goal_indices, minlength=5).tolist()
                    self.assertEqual(sorted(counts), [102, 102, 102, 103, 103])
                    self.assertEqual(room.goal_pose_indices.tolist(), catalog[scene]["goal_pose_indices"])
                    self.assertGreater(len(torch.unique(room.pose_indices)), 128)
                    distances = np.load(ASSET_ROOT / (scene + ".distances.npy"))
                    starts, assigned = [], []
                    for goal, target in enumerate(room.goal_pose_indices.tolist()):
                        # Uniform starts exclude the target's own cell.
                        suitable = np.flatnonzero((distances[:, goal] > .125) & (distances[:, goal] <= 1))
                        self.assertGreater(len(suitable), 0)
                        near = int(suitable[0]) * 24
                        far = int(np.argmax(distances[:, goal])) * 24
                        self.assertGreater(distances[far // 24, goal], 1)
                        heading = target % 24
                        starts.extend([near + heading, near + (heading + 12) % 24, far + heading])
                        assigned.extend([goal] * 3)
                    lanes = torch.arange(len(starts))
                    room.reset(lanes=lanes, start_indices=starts, goal_indices=assigned, render=False)
                    ok, misaligned = room.stop_status_now(lanes)
                    self.assertEqual(ok.tolist(), [True, False, False] * 5)
                    self.assertEqual(misaligned.tolist(), [False, True, False] * 5)
                    reward, ended, timeout, _ = room.step(torch.full((len(lanes),), 4), lanes=lanes)
                    self.assertTrue(bool(ended.all()))
                    self.assertFalse(bool(timeout.any()))
                    self.assertEqual(room.last_success[lanes].tolist(), ok.tolist())
                    by_goal = reward.reshape(5, 3)
                    self.assertTrue(bool((by_goal[:, 0] > by_goal[:, 1]).all()))
                    self.assertTrue(bool((by_goal[:, 1] > by_goal[:, 2]).all()))
                finally:
                    room.close()


if __name__ == "__main__":
    unittest.main()
