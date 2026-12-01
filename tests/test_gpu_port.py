import unittest

import torch

from rust_emeans import GPUEMeans  # noqa: E402


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class GPUPortTest(unittest.TestCase):
    def test_well_separated_clusters(self):
        centers = torch.tensor(
            [
                [-10.0, -10.0, -10.0],
                [-10.0, 10.0, 10.0],
                [10.0, -10.0, 10.0],
                [10.0, 10.0, -10.0],
            ],
            device="cuda",
        )
        generator = torch.Generator(device="cuda").manual_seed(7)
        labels = torch.randint(
            0, 4, (8000,), device="cuda", generator=generator
        )
        x = centers[labels] + 0.05 * torch.randn(
            8000, 3, device="cuda", generator=generator
        )
        model = GPUEMeans(
            3,
            4,
            nepochs=2,
            batch_size=256,
            alpha0=0.5,
            revival="off",
            closing_handover=False,
        )
        result = model.train(x, centers)
        mse = torch.cdist(x, result.centroids).square().min(dim=1).values.mean()
        self.assertLess(float(mse), 0.01)
        self.assertEqual(len(result.centroids), 4)

    def test_default_revival_and_finite_state(self):
        generator = torch.Generator(device="cuda").manual_seed(11)
        centers = 4.0 * torch.randn(64, 8, device="cuda", generator=generator)
        labels = torch.randint(
            0, 64, (16000,), device="cuda", generator=generator
        )
        x = centers[labels] + torch.randn(
            16000, 8, device="cuda", generator=generator
        )
        init = x[torch.randperm(16000, device="cuda", generator=generator)[:64]]
        model = GPUEMeans(8, 64, nepochs=1, batch_size=500, seed=3)
        result = model.train(x, init)
        self.assertTrue(torch.isfinite(result.centroids).all())
        self.assertEqual(len(result.labels), len(x))
        self.assertGreater(result.n_splits, 0)
        distances, assigned = model.assign(x[:128])
        self.assertEqual(len(distances), 128)
        self.assertEqual(len(assigned), 128)

    def test_spherical_centroids_are_unit_norm(self):
        angles = torch.linspace(0, 3.1, 5000, device="cuda")
        x = torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), 1)
        model = GPUEMeans(
            3,
            3,
            nepochs=2,
            batch_size=256,
            spherical=True,
            revival="off",
            closing_handover=False,
        )
        result = model.train(x)
        norm = torch.linalg.vector_norm(result.centroids, dim=1)
        self.assertTrue(torch.allclose(norm, torch.ones_like(norm), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
