import unittest
import numpy as np
import pandas as pd
from real_experiment import select_contiguous, sequences


class RealExperimentTests(unittest.TestCase):
    def test_sampling_counts_and_contiguous_windows(self):
        rows=[]
        for label in (0,1):
            for source in ("a","b"):
                for i in range(100):
                    rows.append({"label":label,"capture":f"{label}_{source}","partition":"fit","source_row":i})
        df=pd.DataFrame(rows)
        chosen=select_contiguous(df,"fit",60,np.random.default_rng(42))
        self.assertEqual(chosen.label.value_counts().to_dict(),{0:60,1:60})
        self.assertTrue(chosen.equals(select_contiguous(df,"fit",60,np.random.default_rng(42))))
        x=np.arange(120*12).reshape(120,12)
        windows,labels,endpoints=sequences(chosen,x)
        self.assertEqual(windows.shape,(6,20,12))
        np.testing.assert_array_equal(labels,chosen.iloc[endpoints].label)
        np.testing.assert_array_equal(windows[:,-1],x[endpoints])

    def test_gap_rejected(self):
        df=pd.DataFrame({"capture":["a"]*20,"source_row":list(range(19))+[30],"label":[1]*20})
        with self.assertRaises(AssertionError): sequences(df,np.zeros((20,12)))

    def test_insufficient_class_rejected(self):
        df=pd.DataFrame({"capture":["a"]*20,"source_row":range(20),"label":[0]*20,"partition":["fit"]*20})
        with self.assertRaises(ValueError): select_contiguous(df,"fit",20,np.random.default_rng(42))


if __name__=="__main__": unittest.main()
