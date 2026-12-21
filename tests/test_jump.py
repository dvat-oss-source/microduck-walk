"""Deterministic jump metrics without MuJoCo, network or policy weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from duckmac.jump import STAND, HOP, RECOVER, adjust, outcomes, rollout
from tools.fetch_happy_hop import fetch


class JumpTest(unittest.TestCase):
    def test_adjust_is_symmetric_and_preserves_other_joints(self):
        raw = np.ones((2, 14))
        result = adjust(raw, np.array([[1.1, .9, 1.02], [1., 1., 1.]]))
        np.testing.assert_array_equal(result[0], [1, 1, 1.1, .9, 1.02, 1, 1, 1, 1, 1, 1, 1.1, .9, 1.02])
        np.testing.assert_array_equal(result[1], 1)
        np.testing.assert_array_equal(raw, 1)

    def test_only_stable_two_foot_jump_passes(self):
        shape = (STAND + HOP + RECOVER, 10)
        contact = np.ones((*shape, 2), bool)
        feet = np.zeros_like(contact, float)
        root = np.zeros((*shape, 3))
        upright = np.ones(shape)
        speed = np.zeros(shape)
        done = np.zeros(shape, bool)
        flight = slice(STAND + 5, STAND + 8)
        contact[flight] = False
        feet[flight] = .035
        root[flight, :, 2] = .02
        contact[flight, 1, 0] = True  # one foot stays planted
        contact[STAND + 6, 2] = True  # intermittent contact
        root[flight, 3, 2] = 0  # leg tuck without rising
        done[STAND + 20, 4] = True  # auto reset into upright pose
        feet[flight, 5, 1] = .015
        contact[STAND - 1, 6] = False
        upright[-1, 7] = .8
        speed[-1, 8] = .3
        root[-1, 9, 0] = .2
        result = outcomes(contact, feet, root, upright, speed, done)
        np.testing.assert_array_equal(result["success"], [True] + [False] * 9)
        self.assertAlmostEqual(result["peak_mm"][0], 35)
        self.assertTrue(np.isfinite(result["score"]).all())

    def test_handoff_and_unstable_entry(self):
        class FakeEnv:
            num_envs = 2

            def reset(self):
                self.actions = []
                self.A = dict(S_root_pos=np.zeros((2, 3)),
                              S_root_linvel_w=np.zeros((2, 3)),
                              S_foot_pos=np.zeros((2, 2, 3)),
                              S_root_quat=np.array([[1., 0., 0., 0.]] * 2))
                return np.zeros((2, 61)), None

            def step(self, action):
                i = len(self.actions)
                self.actions.append(action.copy())
                flying = i in (STAND + 1, STAND + 2)
                self.A["S_root_pos"][0, 2] = .02 if flying else 0
                self.A["S_feet_found"] = np.array([[not flying] * 2, [i != STAND - 2] * 2])
                return (np.zeros((2, 61)), None), None, np.zeros(2, bool), {}

        env = FakeEnv()
        rollout(env, lambda x: np.zeros((len(x), 14)), lambda x: np.ones((len(x), 14)), np.ones(3))
        actions = np.stack(env.actions)
        np.testing.assert_array_equal(np.flatnonzero(actions[:, 0, 0]), np.arange(STAND, STAND + 4))
        np.testing.assert_array_equal(actions[:, 1], 0)

    def test_refuse_to_overwrite_unknown_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.onnx"
            path.write_bytes(b"other model")
            with self.assertRaises(ValueError):
                fetch(path)
            self.assertEqual(path.read_bytes(), b"other model")
