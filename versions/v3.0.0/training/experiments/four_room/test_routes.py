"""Fast regression checks for the room-local IDs accepted by the shared learner."""
import unittest

import torch

from experiments.four_room.routes import budget_share, combine_examples, split_room_rollouts
from experiments.kitchen_multigoal.route_teacher import RouteBatch


class FourRoomRoutesTest(unittest.TestCase):
    def test_room_slices_and_bounds(self):
        global_ids = torch.arange(20)
        nodes = torch.arange(5).repeat(4)
        rooms = global_ids // 5
        rollout = dict(goal_index=global_ids, room_index=rooms, state_node_ids=nodes)
        parts = split_room_rollouts(rollout, 4)
        for i, part in enumerate(parts):
            self.assertTrue(torch.equal(part['goal_index'], torch.arange(5)))
            self.assertTrue(torch.equal(part['state_node_ids'], nodes[:5]))
            self.assertEqual(part['state_node_ids'].data_ptr(), nodes[i*5:].data_ptr())
        # A global goal label leaking into another room must fail before lookup.
        global_ids[18] = 1
        with self.assertRaises(ValueError):
            split_room_rollouts(rollout, 4)
        global_ids[18] = 18
        rooms[7], rooms[12] = 2, 1
        with self.assertRaises(ValueError):
            split_room_rollouts(rollout, 4)

    def test_room_and_pair_identity_survives_joint_update(self):
        batches = []
        for room in range(4):
            goals = torch.arange(5)
            expected_global = goals + 5*room
            state = torch.tensor([room * 10])
            valid = torch.ones(5, 5, dtype=torch.bool)
            meta = dict(group_counts=[2, 1, 1, 1], visited=3, dynamic_route={
                'queries': 2, 'by_goal': {'2': {'far_visits': 1}}})
            batches.append(RouteBatch(state.expand(5, 1), expected_global, valid, valid,
                torch.tensor([0, 0, 1, 2, 3]), goals, meta, torch.tensor([1, 1, 0, 0, 0]), valid))
        joint = combine_examples(batches, list('ABCD'), 1, 351)
        self.assertEqual(len(joint), 20)
        self.assertTrue(torch.equal(joint.goal_index, joint.goal))
        self.assertTrue(torch.equal(joint.goal_index//5, joint.state[:, 0]//10))
        self.assertCountEqual(joint.goal_index.tolist(), list(range(20)))
        for i in range(4):
            mask = joint.pair_id == i+1
            self.assertEqual(int(mask.sum()), 2)
            self.assertTrue(bool((joint.goal_index[mask]//5 == i).all()))
        self.assertEqual(joint.provenance['group_counts'], [8, 4, 4, 4])
        self.assertEqual(joint.provenance['dynamic_route']['queries'], 8)
        self.assertCountEqual(joint.provenance['dynamic_route']['by_goal'], ('2','7','12','17'))

    def test_budgets_conserve_the_original_round_totals(self):
        by_room = [0]*4
        for rd in range(1, 5):
            q = [budget_share(10, i, 4, rd) for i in range(4)]
            self.assertEqual(sum(q), 10)
            for i in range(4):
                by_room[i] += q[i]
        self.assertEqual(by_room, [10]*4)
        self.assertEqual([budget_share(256, i, 4, 1) for i in range(4)], [64]*4)


if __name__ == '__main__':
    unittest.main()
