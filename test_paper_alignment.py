import tempfile
from pathlib import Path
import unittest
import numpy as np

from classifiers import _make_sequences
from dataset import generate_synthetic_dataset, load_dataset, load_generic_csv, train_test_split_df
from features import FEATURE_NAMES
from rules import should_escalate


class PaperAlignmentTests(unittest.TestCase):
    def test_window_endpoint_alignment(self):
        X = np.arange(21 * 7).reshape(21, 7)
        y = np.arange(21)
        seq, labels = _make_sequences(X, y)
        self.assertEqual(seq.shape, (2, 20, 4))
        np.testing.assert_array_equal(labels, [19, 20])
        np.testing.assert_array_equal(seq[-1, -1], X[20, [0, 1, 4, 5]])

    def test_missing_real_data_never_becomes_synthetic(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset("does-not-exist.csv")

    def test_generation_deterministic_and_feature_roundtrip(self):
        df = generate_synthetic_dataset(40, 40)
        self.assertTrue(df.equals(generate_synthetic_dataset(40, 40)))
        self.assertTrue(df.f6_temporal_score.eq(0).all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.csv"
            df.to_csv(path, index=False)
            loaded = load_generic_csv(str(path))
            np.testing.assert_allclose(loaded[FEATURE_NAMES], df[FEATURE_NAMES])
        Xtr, Xte, ytr, yte = train_test_split_df(df)
        self.assertEqual((len(Xtr), len(Xte)), (64, 16))
        self.assertEqual(int(yte.sum()), 8)

    def test_paper_prefilter(self):
        self.assertFalse(should_escalate(1))
        self.assertTrue(should_escalate(2))


if __name__ == "__main__":
    unittest.main()
