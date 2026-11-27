import unittest

import numpy as np

from lytime_paper.intrinsic_dimension import two_nn


class TwoNNTests(unittest.TestCase):
    def test_equation4_known_ratios_and_exact_duplicate_accounting(self):
        x = np.array([[0.0], [1.0], [3.0]])
        self.assertAlmostEqual(two_nn(x), 3 / np.log(9))
        info = two_nn(np.concatenate([x, x[:1]]), return_metadata=True)
        self.assertAlmostEqual(info['estimate'], 3 / np.log(9))
        self.assertEqual(info['n_samples'], 4)
        self.assertEqual(info['n_unique'], 3)
        self.assertEqual(info['duplicates_removed'], 1)
        self.assertEqual(info['scaling'], 'none')

    def test_translation_rotation_scaling_and_order_invariance(self):
        x = np.array([[0, 0], [1, 0], [1, 2], [3, 5], [-2, 1]], dtype=float)
        transform = np.array([[0, -1], [1, 0]])
        self.assertAlmostEqual(two_nn(x), two_nn((x[::-1] @ transform) * 7 + 4))

    def test_degenerate_samples_raise_instead_of_fake_finite_estimates(self):
        cases = [[[0], [0], [1]], [[0], [1]], [[0], [np.nan], [2]],
                 [[-1, 0], [0, -1], [1, 0], [0, 1]]]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                two_nn(case)


if __name__ == '__main__':
    unittest.main()
