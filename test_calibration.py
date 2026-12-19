import unittest
import numpy as np
from calibrate_real import select_threshold,classify,context_features
from optimize_context import weight_candidates


class CalibrationTests(unittest.TestCase):
    def test_ensemble_weights_are_convex_and_keep_original_candidate(self):
        weights=weight_candidates()
        self.assertEqual(weights[0],(.6,0.,.4))
        self.assertEqual(len(weights),len(set(weights)))
        for w in weights:
            self.assertTrue(all(v>=0 for v in w))
            self.assertAlmostEqual(sum(w),1.)

    def test_entropy_direction_can_be_selected_on_validation(self):
        y=np.array([1,1,0,0]);x=np.array([1.,2.,3.,4.])
        setting=select_threshold(y,x,[1.5,2.5,3.5],('high','low'))
        self.assertEqual(setting['direction'],'low')
        self.assertEqual(setting['threshold'],2.5)
        np.testing.assert_array_equal(classify(x,setting),y)

    def test_tie_preserves_predeclared_first_candidate(self):
        s=select_threshold(np.array([0,1]),np.array([0.,1.]),[.75,.5])
        self.assertEqual(s['threshold'],.75)

    def test_context_comparator_uses_only_input_window_statistics(self):
        s=np.arange(2*20*12,dtype=float).reshape(2,20,12)
        f=context_features(s)
        self.assertEqual(f.shape,(2,24))
        np.testing.assert_allclose(f[:,:12],s.mean(axis=1))
        np.testing.assert_allclose(f[:,12:],s.std(axis=1))


if __name__=='__main__':unittest.main()
