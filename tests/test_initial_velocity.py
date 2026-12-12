import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from physduo.data import TrajectoryDataset
from physduo.evaluation import _load_object


class InitialVelocityTest(unittest.TestCase):
    def check_loaders(self, fields, expected_velocity):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "0_1.h5"
            cloud = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
            with h5py.File(path, "w") as handle:
                handle["x"] = np.stack([cloud + i * 0.01 for i in range(12)])
                handle["norm_coeffs/scale"] = 0.5
                handle["vol"] = np.full(4, 0.008, dtype=np.float32)
                handle["mass"] = 2.0
                handle["drag_mask"] = np.ones((1, 4), dtype=bool)
                handle["drag_point"] = np.asarray([[0.25, 0.25, 0.25]], np.float32)
                for key, value in fields.items():
                    handle[key] = np.asarray(value, dtype=np.float32)

            dataset = TrajectoryDataset(
                directory, mode="self", points=4, world_scale=0.25,
                reference_dt=0.04, strides=(1,),
            )
            train = dataset._load_object(path, stride=1, target=1)
            _, physical, mass, force, drag_point, _ = _load_object(
                path, points=4, world_scale=0.25, point_sampling="random",
                point_seed=0, reference_dt=0.04,
            )
            expected = np.asarray(expected_velocity, np.float32)
            np.testing.assert_allclose(train["physical"][3:6], expected)
            np.testing.assert_array_equal(train["physical"], physical)
            np.testing.assert_array_equal(train["force"], force)
            np.testing.assert_array_equal(train["drag_point"], drag_point)
            self.assertEqual(train["mass"].item(), mass)
            if fields:
                # Model-space per-point volume is .008 * .5**3 = .001.
                np.testing.assert_allclose(force[0], expected * (2.0 / 0.04) / 9.8, rtol=1e-6)
                np.testing.assert_allclose(force[1], [0, 0, -9.81], rtol=1e-6)
            else:
                np.testing.assert_allclose(force[0], [0, 0, -9.81], rtol=1e-6)
                np.testing.assert_array_equal(force[1], [0, 0, 0])

    def test_legacy_single_and_movi_velocity_and_impulse(self):
        self.check_loaders({"drag_force": [[2, -4, 1]]}, [1, -2, 0.5])

    def test_pair_uses_first_velocity_frame(self):
        self.check_loaders({"velocities": [[2, -4, 1], [8, 6, 4]]}, [1, -2, 0.5])

    def test_velocities_take_priority_even_when_zero(self):
        self.check_loaders(
            {"velocities": [[0, 0, 0], [8, 6, 4]], "drag_force": [[2, -4, 1]]},
            [0, 0, 0],
        )

    def test_missing_both_fields_defaults_to_zero(self):
        self.check_loaders({}, [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
