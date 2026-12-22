import sys
from pathlib import Path
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geometry import normalize, rotate
from model import PoseNet, error_degrees, random_rotations, rotation_6d
from prepare import fixed_cases, load_manifest


class PipelineTests(unittest.TestCase):
    def test_patient_split_and_fixed_rotations(self):
        rows = load_manifest()
        counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")}
        self.assertEqual(counts, {"train": 1440, "val": 180, "test": 180})
        cases = fixed_cases(rows, 8)
        self.assertEqual(len(cases), 2880)
        self.assertEqual(cases, fixed_cases(rows, 8))
        for case in cases[:24]:
            matrix = np.array(case["rotation"])
            np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(matrix), 1)

    def test_normalize_and_inverse_rigid_mesh(self):
        points = np.random.default_rng(1).normal(size=(128, 3)) + [3, 8, -2]
        normalized, center, radius = normalize(points)
        np.testing.assert_allclose(np.linalg.norm(normalized, axis=1).max(), 1, atol=1e-7)
        np.testing.assert_allclose(normalized.mean(axis=0), 0, atol=1e-7)
        np.testing.assert_allclose(normalized * radius + center, points, atol=5e-7)
        matrix = Rotation.from_euler("xyz", [30, -70, 156], degrees=True).as_matrix()
        transformed = rotate(points, matrix, center)
        np.testing.assert_allclose(rotate(transformed, matrix.T, center), points, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1),
                                   np.linalg.norm(np.diff(transformed, axis=0), axis=1))

    def test_rotation_output_and_tensor_convention(self):
        rotations = random_rotations(24, torch.Generator().manual_seed(123), "cpu")
        rotations_6d = rotations[:, :, :2].transpose(1, 2).reshape(-1, 6)
        reconstructed = rotation_6d(rotations_6d)
        torch.testing.assert_close(reconstructed, rotations)
        torch.testing.assert_close(torch.linalg.det(reconstructed), torch.ones(24))
        points = torch.randn(24, 32, 3)
        target = rotations.transpose(1, 2)
        torch.testing.assert_close((points @ target) @ target.transpose(1, 2), points)
        self.assertTrue((error_degrees(reconstructed, rotations) < 0.07).all())

    def test_pca_model_rotation_equivariance(self):
        torch.manual_seed(123)
        model = PoseNet().eval()
        cloud = torch.randn(4, 128, 3) * torch.tensor([3.0, 2.0, 1.0])
        rotation = random_rotations(4, torch.Generator().manual_seed(123), "cpu")
        indices = torch.arange(96)
        with torch.inference_mode():
            original = model(cloud, indices)
            rotated = model(cloud @ rotation.transpose(1, 2), indices)
        torch.testing.assert_close(rotated @ rotation, original, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
