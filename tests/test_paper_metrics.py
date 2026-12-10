import itertools
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from physduo.collision_geometry import read_collision_asset
from physduo.evaluation import SceneScorer
from physduo.paper_metrics import MetricObject, endpoint_errors, interval_mean, interval_samples


class PaperMetricsTest(unittest.TestCase):
    def test_off_center_origin_rotation(self):
        identity = (np.eye(3)[None], np.zeros((1, 3)))
        turned = (Rotation.from_euler("z", [90], degrees=True).as_matrix(), np.zeros((1, 3)))
        pos, angle = endpoint_errors(np.array([1, 0, 0]), turned, identity, 0)
        np.testing.assert_allclose([pos, angle], [np.sqrt(2), 90])

    def test_native_frame_and_scene_rmse(self):
        assets = Path(__file__).resolve().parents[1] / "datasets/objects"
        vertices = read_collision_asset(assets / "cube/collision_geometry.obj").vertices
        objects = []
        for shift in (0, 10):
            cloud = vertices + [shift, 0, 0]
            objects.append(dict(asset_id="cube", cloud0=cloud, world_offset=np.zeros(3), scene_scale=1.,
                                mesh_vertex_indices=np.arange(len(cloud)), point_source=np.ones(len(cloud)),
                                object_friction=.4, object_restitution=.3, floor_friction=.5, floor_restitution=.5))
        scorer = SceneScorer(objects, assets, .1, compute_viou=False)
        gt = np.repeat(np.array([obj["cloud0"] for obj in objects])[:, None], 3, axis=1)
        pred = gt.copy()
        pred[1, 2, :, 0] += 3
        row = scorer.score(pred, gt, np.array([0, 10, 20]), 10, [20], 1, .00417, 2)[20]
        self.assertAlmostEqual(row["position_rmse_m"], np.sqrt(9 / 2))
        self.assertIsNone(row["momentum_error"])
        with self.assertRaisesRegex(ValueError, "native"):
            scorer.score(pred, gt, np.array([9, 19, 29]), 10, [20], 1, .00417, 2)

    def test_disjoint_intervals_and_empty_windows(self):
        times = np.array([50, 60, 100, 110])
        values = np.array([9., 1., 3., 9.])
        self.assertEqual(interval_mean(times, values, 50, 100), 2.)
        self.assertIsNone(interval_mean(times, values, 0, 40))

    def test_collision_volume_and_floor_impulse(self):
        # Only the first two of three unit cubes overlap, by half their volume.
        vertices = np.array(list(itertools.product([-.5, .5], repeat=3)))
        obj = MetricObject(np.zeros(3), vertices, [np.arange(8)], np.zeros(3), 1., 1., .5, .5)
        frames = np.arange(0, 61, 10)
        rotations = np.repeat(np.eye(3)[None], len(frames), axis=0)
        def poses(z):
            return [(rotations, np.tile([x, 0, z], (len(frames), 1))) for x in (0., .5, 8.)]
        pen_t, pen, mom_t, mom = interval_samples([obj] * 3, poses(.5), frames, 10, .00417, 2)
        np.testing.assert_array_equal(pen_t, [40, 50, 60])
        np.testing.assert_allclose(pen, 50 / 3)
        np.testing.assert_array_equal(mom_t, [50, 50, 60, 60])
        np.testing.assert_allclose(mom, 0, atol=1e-12)
        # Identical stationary motion in midair cannot be explained by floor support.
        airborne = interval_samples([obj] * 3, poses(3.), frames, 10, .00417, 2)[-1]
        np.testing.assert_allclose(airborne, 4.17)


if __name__ == "__main__":
    unittest.main()
