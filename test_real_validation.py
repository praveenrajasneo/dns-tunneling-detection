import unittest
import numpy as np
import pandas as pd
from real_experiment import context_features, sequences
from validate_real import assign_folds, measure


class ValidationTests(unittest.TestCase):
    def test_each_capture_has_one_fold_and_each_fold_has_both_classes(self):
        df=pd.DataFrame([{'capture':f'{label}_{i}','label':label}
                         for label,n in [(0,6),(1,12)] for i in range(n) for _ in range((i+1)*20)])
        mapping=assign_folds(df)
        self.assertEqual(len(mapping),18)
        self.assertEqual(mapping,assign_folds(df))
        for fold in range(5):
            group=df[df.capture.map(mapping).eq(fold)]
            self.assertEqual(set(group.label),{0,1})
            self.assertFalse(set(group.capture)&set(df[~df.capture.map(mapping).eq(fold)].capture))

    def test_single_class_metrics_do_not_invent_fpr(self):
        m=measure([1,1],[1,0])
        self.assertIsNone(m['fpr_pct'])
        self.assertEqual((m['tp'],m['fn'],m['tn'],m['fp']),(1,1,0,0))

    def test_precision_is_undefined_with_no_positive_predictions(self):
        result = measure([0, 1], [0, 0])
        self.assertIsNone(result['precision'])
        self.assertEqual(result['recall'], 0)

    def test_context_rf_summaries_use_the_same_capture_windows_and_targets(self):
        df = pd.DataFrame({'capture': ['a'] * 20 + ['b'] * 20,
                           'source_row': list(range(20)) * 2,
                           'label': [0] * 20 + [1] * 20})
        rows = np.arange(40).reshape(-1, 1) * np.arange(1, 13)
        windows, labels, endpoints = sequences(df, rows)
        summaries = context_features(windows)
        self.assertEqual(summaries.shape, (2, 24))
        np.testing.assert_array_equal(endpoints, [19, 39])
        np.testing.assert_array_equal(labels, [0, 1])
        for summary, source_rows in zip(summaries, [rows[:20], rows[20:]]):
            np.testing.assert_allclose(summary[:12], source_rows.mean(axis=0))
            np.testing.assert_allclose(summary[12:], source_rows.std(axis=0), rtol=1e-6)


if __name__=='__main__':unittest.main()
