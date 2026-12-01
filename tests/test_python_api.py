import unittest

import numpy as np

from rust_emeans import Emeans


class PythonAPITest(unittest.TestCase):
    def test_train_assign_and_recipe(self):
        rng = np.random.RandomState(17)
        centers = (rng.randn(8, 5) * 5.0).astype(np.float32)
        labels = rng.randint(0, 8, 4000)
        x = centers[labels] + rng.randn(4000, 5).astype(np.float32)

        model = Emeans(
            5,
            8,
            nepochs=2,
            batch_size=256,
            alpha0=0.4,
            seed=17,
            closing_handover=False,
            threads=4,
        )
        centroids, assignments = model.train(x, centers)
        self.assertEqual(centroids.shape, (8, 5))
        self.assertEqual(assignments.shape, (4000,))
        self.assertEqual(model.centroids.shape, (8, 5))
        self.assertEqual(model.assignments.shape, (4000,))
        self.assertEqual(model.recipe["d"], 5)
        self.assertEqual(model.recipe["k"], 8)
        self.assertEqual(len(model.obj), 2)

        distances, assigned = model.assign(x[:100])
        self.assertEqual(distances.shape, (100,))
        self.assertEqual(assigned.shape, (100,))
        self.assertTrue(np.isfinite(distances).all())

    def test_dtype_and_shape_validation(self):
        model = Emeans(4, 2)
        centroids, labels = model.train(np.zeros((10, 4), dtype=np.float64))
        self.assertEqual(centroids.shape, (2, 4))
        self.assertEqual(labels.shape, (10,))
        with self.assertRaises(ValueError):
            model.train(np.zeros((10, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            model.train(np.zeros(10, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
