"""Проверки IK без подключения к приводам."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from grasp.controller import Stop
from grasp.moveit import MoveIt
from grasp.optimization import ranked_poses
from grasp.robot import Dynamics, TIPS, URDF


class OptimizationTests(unittest.TestCase):
    def test_pose(self):
        """
        Вход: self (OptimizationTests) — тест прямой и обратной кинематики.
        Выход: None.
        Описание функции: проверяет обе ладони, границы суставов и сортировку.
        """
        model = Dynamics(URDF)
        start = np.zeros(29)
        target = start.copy()
        target[[15, 22]] = -.3
        target[[18, 25]] = .6
        model.update(target)
        goals = []
        for tip in TIPS:
            pose = model.data.oMf[model.model.getFrameId(tip)]
            goals.append((pose.translation.copy(), Rotation.from_matrix(pose.rotation).as_quat()))
        solutions = ranked_poses(model, start, goals)
        self.assertTrue(solutions)
        costs = [item[0] for item in solutions]
        self.assertEqual(costs, sorted(costs))
        for _, q in solutions:
            np.testing.assert_array_equal(q[:15], start[:15])
            self.assertTrue(np.all(q >= model.model.lowerPositionLimit[model.iq]))
            self.assertTrue(np.all(q <= model.model.upperPositionLimit[model.iq]))
            model.update(q)
            for tip, (xyz, quat) in zip(TIPS, goals):
                pose = model.data.oMf[model.model.getFrameId(tip)]
                self.assertLess(np.linalg.norm(pose.translation - xyz), .001)
                delta = Rotation.from_quat(quat).inv() * Rotation.from_matrix(pose.rotation)
                self.assertLess(delta.magnitude(), .002)

    def test_retry(self):
        """
        Вход: self (OptimizationTests) — два решения одной цели.
        Выход: None.
        Описание функции: коллизия на промежуточном шаге исключает первый путь.
        """
        first, second = np.ones(29), np.zeros(29)
        planner = MoveIt.__new__(MoveIt)
        planner.layout = None
        planner.check = Mock(side_effect=[None, Stop("collision"), None, None])
        candidates = [(1., .4, 10., [second, first, first]),
                      (2., .5, 10., [second, first, second])]
        with patch("grasp.moveit.ranked_paths", return_value=candidates):
            path = planner.approach(second, [], model=Dynamics(URDF))
        self.assertIs(path[-1], second)
        self.assertEqual(planner.check.call_count, 4)
