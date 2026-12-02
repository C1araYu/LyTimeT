import unittest
import numpy as np
from lytime_paper.metrics import gaussian_kde_mutual_information


class MetricsTests(unittest.TestCase):
    def test_gaussian_dependence_and_affine_invariance(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(512,1))
        y=.8*x+.6*rng.normal(size=(512,1))
        score=gaussian_kde_mutual_information(x,y)
        self.assertAlmostEqual(score['estimate'], -.5*np.log(1-.8**2), delta=.15)
        transformed=gaussian_kde_mutual_information(3*x+7,-2*y+8)
        self.assertAlmostEqual(score['estimate'],transformed['estimate'],places=10)

    def test_pair_sum_constant_and_subsampling(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(128,2)); x[:,1]=1
        y=rng.normal(size=(128,2))
        score=gaussian_kde_mutual_information(x,y,max_samples=64,seed=3)
        self.assertEqual(score,gaussian_kde_mutual_information(x,y,max_samples=64,seed=3))
        self.assertEqual(score['pairwise'][1],[0.,0.])
        self.assertAlmostEqual(score['estimate'],np.sum(score['pairwise']))
        self.assertEqual(score['samples_used'],64)

    def test_singular_and_invalid_data_are_not_fabricated(self):
        x=np.arange(20.)[:,None]
        result=gaussian_kde_mutual_information(x,x)
        self.assertIsNone(result['estimate'])
        self.assertEqual(len(result['undefined_pairs']),1)
        with self.assertRaises(ValueError):
            gaussian_kde_mutual_information(x,np.zeros((19,1)))
