import unittest
import json
import numpy as np
from improve_baselines import four_features,interval_predict,select_interval,json_safe
from real_experiment import FEATURES


class BaselineImprovementTests(unittest.TestCase):
    def test_four_features_use_raw_ratio_and_guard_zero_length(self):
        x=np.zeros((2,len(FEATURES)))
        x[:,0]=[20,0];x[:,FEATURES.index('numeric')]=[5,0]
        x[:,FEATURES.index('entropy')]=[2,3];x[:,FEATURES.index('labels')]=[4,6]
        np.testing.assert_allclose(four_features(x),[[20,2,4,.25],[0,3,6,0]])

    def test_interval_selection_uses_validation_labels(self):
        fit=np.linspace(0,10,101);val=np.array([0,1,4,5,6,9,10]);y=np.array([0,0,1,1,1,0,0])
        setting,trials=select_interval(fit,val,y)
        np.testing.assert_array_equal(interval_predict(val,setting),y)
        self.assertEqual(setting['validation_balanced_accuracy'],1.)
        self.assertGreater(len(trials),1)

    def test_infinite_interval_settings_roundtrip_strict_json(self):
        s={'low':-np.inf,'high':2.,'inside_positive':True}
        saved=json.loads(json.dumps(json_safe(s),allow_nan=False))
        np.testing.assert_array_equal(interval_predict(np.array([-4,0,3]),saved),[1,1,0])


if __name__=='__main__':unittest.main()
