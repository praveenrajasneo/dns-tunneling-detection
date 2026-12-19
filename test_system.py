"""
Unit and integration tests for the DNS Tunneling Detection System.
Run: python test_system.py
"""

import os, sys, time, math
sys.path.insert(0, os.path.dirname(__file__))

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

# ─── Feature tests ──────────────────────────────────────────────────────────

class TestFeatureExtraction(unittest.TestCase):

    def setUp(self):
        from features import (shannon_entropy, ngram_deviation, subdomain_depth,
                               digit_ratio, extract_features, feature_vector, FEATURE_NAMES)
        self.entropy = shannon_entropy
        self.ngram   = ngram_deviation
        self.depth   = subdomain_depth
        self.digits  = digit_ratio
        self.extract = extract_features
        self.fvec    = feature_vector
        self.names   = FEATURE_NAMES

    def test_entropy_uniform(self):
        # "aaaa" → entropy 0; "ab" → 1 bit; "abcd" → 2 bits
        self.assertAlmostEqual(self.entropy("aaaa"), 0.0)
        self.assertAlmostEqual(self.entropy("ab"), 1.0)
        self.assertAlmostEqual(self.entropy("abcd"), 2.0)

    def test_entropy_high_for_base64(self):
        b64 = "aHR0cHM6Ly9leGFtcGxlLmNvbQ"  # base64 of a URL
        self.assertGreater(self.entropy(b64), 4.0)

    def test_entropy_low_for_english_word(self):
        # Common English words have low entropy
        self.assertLess(self.entropy("google"), 3.5)

    def test_ngram_deviation_high_for_random(self):
        import random, string
        random.seed(42)
        random_str = ''.join(random.choices(string.ascii_lowercase + string.digits, k=40))
        domain = f"{random_str}.evil.com"
        self.assertGreater(self.ngram(domain), 5.0)

    def test_ngram_deviation_low_for_english(self):
        domain = "mail.google.com"
        self.assertLess(self.ngram(domain), 10.0)

    def test_subdomain_depth(self):
        self.assertEqual(self.depth("google.com"), 2)
        self.assertEqual(self.depth("mail.google.com"), 3)
        self.assertEqual(self.depth("a.b.c.d.e.evil.com"), 7)

    def test_digit_ratio(self):
        self.assertAlmostEqual(self.digits("abc123"), 0.5)
        self.assertAlmostEqual(self.digits("google"), 0.0)
        self.assertAlmostEqual(self.digits("123456"), 1.0)

    def test_extract_features_returns_7(self):
        feats = self.extract("mail.example.com")
        self.assertEqual(len(feats), 7)
        for name in self.names:
            self.assertIn(name, feats)

    def test_feature_vector_length(self):
        feats = self.extract("abc.def.com")
        fv = self.fvec(feats)
        self.assertEqual(len(fv), 7)
        for val in fv:
            self.assertIsInstance(val, float)

    def test_tunneling_domain_high_entropy(self):
        feats = self.extract("aHR0cHM6Ly9leGFtcGxlLmNvbQ.evil-c2.net")
        self.assertGreater(feats["f2_entropy"], 4.0)

    def test_long_tunnel_query_length(self):
        domain = "a" * 60 + ".evil.com"
        feats = self.extract(domain)
        self.assertGreater(feats["f1_query_length"], 50)

    def test_normal_domain_low_features(self):
        feats = self.extract("google.com")
        self.assertLess(feats["f1_query_length"], 15)
        self.assertLess(feats["f2_entropy"], 4.0)
        self.assertLess(feats["f3_subdomain_depth"], 5)


# ─── Whitelist tests ─────────────────────────────────────────────────────────

class TestWhitelist(unittest.TestCase):

    def setUp(self):
        from whitelist import Whitelist
        self.wl = Whitelist()

    def test_google_whitelisted(self):
        self.assertTrue(self.wl.is_whitelisted("www.google.com"))

    def test_akamai_whitelisted(self):
        self.assertTrue(self.wl.is_whitelisted("a1234.akamaitech.net"))

    def test_cloudflare_whitelisted(self):
        self.assertTrue(self.wl.is_whitelisted("cdn.cloudflare.com"))

    def test_evil_domain_not_whitelisted(self):
        self.assertFalse(self.wl.is_whitelisted("evil-c2.net"))

    def test_random_domain_not_whitelisted(self):
        self.assertFalse(self.wl.is_whitelisted("xyzabc12345.badguy.ru"))

    def test_add_domain(self):
        self.wl.add("mycompany.internal")
        self.assertTrue(self.wl.is_whitelisted("host.mycompany.internal"))

    def test_subdomain_of_whitelisted(self):
        # complex Akamai subdomain
        self.assertTrue(self.wl.is_whitelisted(
            "a1234bcde.akamai.net"))

    def test_whitelist_size_reasonable(self):
        self.assertGreater(self.wl.size(), 40)

    def test_cache_works(self):
        domain = "cache.test.cloudflare.net"
        result1 = self.wl.is_whitelisted(domain)
        result2 = self.wl.is_whitelisted(domain)
        self.assertEqual(result1, result2)


# ─── Rule engine tests ───────────────────────────────────────────────────────

class TestRuleEngine(unittest.TestCase):

    def setUp(self):
        from rules import rule_score, should_escalate, ESCALATION_THRESHOLD
        self.rule_score = rule_score
        self.should_escalate = should_escalate
        self.threshold = ESCALATION_THRESHOLD

    def _normal_features(self):
        return {
            "f1_query_length": 20,
            "f2_entropy": 2.5,
            "f3_subdomain_depth": 3,
            "f4_ngram_deviation": 3.0,
            "f5_digit_ratio": 0.05,
            "f6_temporal_score": 0.1,
            "f7_response_ratio": 2.0,
        }

    def _tunnel_features(self):
        return {
            "f1_query_length": 65,
            "f2_entropy": 5.0,
            "f3_subdomain_depth": 6,
            "f4_ngram_deviation": 20.0,
            "f5_digit_ratio": 0.45,
            "f6_temporal_score": 0.8,
            "f7_response_ratio": 12.0,
        }

    def test_normal_domain_low_score(self):
        score, reasons = self.rule_score(self._normal_features())
        self.assertEqual(score, 0)
        self.assertEqual(len(reasons), 0)

    def test_tunnel_domain_max_score(self):
        score, reasons = self.rule_score(self._tunnel_features())
        self.assertEqual(score, 7)
        self.assertEqual(len(reasons), 7)

    def test_escalation_threshold(self):
        feats = self._normal_features()
        feats["f2_entropy"] = 5.0   # trigger entropy rule
        feats["f1_query_length"] = 60  # trigger length rule
        score, _ = self.rule_score(feats)
        self.assertEqual(score, 2)
        self.assertTrue(self.should_escalate(score))

    def test_no_escalation_below_threshold(self):
        # Score 0 should NOT escalate (threshold is 1)
        feats = self._normal_features()
        score, _ = self.rule_score(feats)
        self.assertEqual(score, 0)
        self.assertFalse(self.should_escalate(score))

    def test_entropy_rule_triggered(self):
        feats = self._normal_features()
        feats["f2_entropy"] = 4.6
        score, reasons = self.rule_score(feats)
        self.assertGreater(score, 0)
        self.assertTrue(any("entropy" in r.lower() for r in reasons))

    def test_response_ratio_rule(self):
        feats = self._normal_features()
        feats["f7_response_ratio"] = 9.0
        score, reasons = self.rule_score(feats)
        self.assertGreater(score, 0)
        self.assertTrue(any("response" in r.lower() for r in reasons))


# ─── Classifier tests ────────────────────────────────────────────────────────

class TestClassifiers(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import classifiers
        from dataset import generate_synthetic_dataset, train_test_split_df

        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        model_dir = Path(directory.name)
        paths = patch.multiple(classifiers, RF_MODEL_PATH=model_dir / 'rf.pkl',
                               SCALER_PATH=model_dir / 'scaler.pkl')
        paths.start()
        cls.addClassCleanup(paths.stop)
        data = generate_synthetic_dataset(n_normal=400, n_tunnel=400)
        train_x, _, train_y, _ = train_test_split_df(data)
        classifiers.train_random_forest(train_x, train_y)

    def test_fuse_high_risk(self):
        from classifiers import fuse_decisions
        label, score = fuse_decisions(0.9, 0.85, threshold=0.75)
        self.assertEqual(label, "HIGH RISK")
        self.assertGreater(score, 0.75)

    def test_fuse_low_risk(self):
        from classifiers import fuse_decisions
        label, score = fuse_decisions(0.1, 0.2, threshold=0.75)
        self.assertEqual(label, "LOW RISK")
        self.assertLess(score, 0.45)

    def test_fuse_medium_risk(self):
        from classifiers import fuse_decisions
        label, score = fuse_decisions(0.55, 0.5, threshold=0.75)
        self.assertEqual(label, "MEDIUM RISK")

    def test_fuse_weights(self):
        from classifiers import fuse_decisions
        # 0.6*1.0 + 0.4*0.0 = 0.6 → below 0.75 threshold
        label, score = fuse_decisions(1.0, 0.0, threshold=0.75)
        self.assertAlmostEqual(score, 0.6, places=3)
        self.assertEqual(label, "MEDIUM RISK")

    def test_fuse_clamps_to_unit_interval(self):
        from classifiers import fuse_decisions
        label, score = fuse_decisions(1.5, 1.5)  # out-of-range inputs
        self.assertLessEqual(score, 1.0)
        self.assertGreaterEqual(score, 0.0)

    def test_models_exist_after_training(self):
        from classifiers import models_exist
        self.assertTrue(models_exist())

    def test_rf_predict_proba_range(self):
        from classifiers import load_random_forest, rf_predict_proba
        from features import extract_features, feature_vector
        rf, scaler = load_random_forest()
        feats = extract_features("test.example.com")
        fv = feature_vector(feats)
        prob = rf_predict_proba(rf, scaler, fv)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_rf_high_prob_for_tunnel(self):
        from classifiers import load_random_forest, rf_predict_proba
        from features import extract_features, feature_vector
        rf, scaler = load_random_forest()
        domain = "aHR0cHM6Ly9leGFtcGxlLmNvbQ.evil-c2.net"
        feats = extract_features(domain, response_len=800)
        fv = feature_vector(feats)
        prob = rf_predict_proba(rf, scaler, fv)
        self.assertGreater(prob, 0.5)

    def test_rf_low_prob_for_normal(self):
        from classifiers import load_random_forest, rf_predict_proba
        from features import extract_features, feature_vector
        rf, scaler = load_random_forest()
        feats = extract_features("mail.google.com")
        fv = feature_vector(feats)
        prob = rf_predict_proba(rf, scaler, fv)
        self.assertLess(prob, 0.5)


# ─── Pipeline integration tests ──────────────────────────────────────────────

class TestPipeline(unittest.TestCase):

    def setUp(self):
        from pipeline import DetectionPipeline, DNSRecord
        self.pipeline = DetectionPipeline(use_lstm=False)
        self.Record = DNSRecord

    def _make_record(self, domain, src_ip="192.168.1.1", resp_len=0):
        return self.Record(domain=domain, src_ip=src_ip, response_len=resp_len)

    def test_google_is_benign(self):
        result = self.pipeline.process_query(self._make_record("www.google.com"))
        self.assertEqual(result.label, "BENIGN")
        self.assertTrue(result.whitelisted)

    def test_cloudflare_is_benign(self):
        result = self.pipeline.process_query(self._make_record("cdn.cloudflare.net"))
        self.assertEqual(result.label, "BENIGN")

    def test_tunnel_is_high_risk(self):
        # Long encoded payload triggers at least two paper prefilter conditions.
        domain = "aHR0cHM6Ly9leGFtcGxlLmNvbQaHR0cHM6Ly9leGFtcGxlLmNvbQ.evil-c2.net"
        result = self.pipeline.process_query(self._make_record(domain, resp_len=800))
        self.assertIn(result.label, ["HIGH RISK", "MEDIUM RISK"])

    def test_short_payload_below_paper_prefilter(self):
        from features import _temporal_state
        _temporal_state.pop("192.0.2.123", None)
        record = self._make_record("aHR0cHM6Ly9leGFtcGxlLmNvbQ.evil-c2.net",
                                   src_ip="192.0.2.123", resp_len=800)
        result = self.pipeline.process_query(record)
        self.assertLess(result.rule_score, 2)
        self.assertEqual(result.label, "LOW RISK")

    def test_result_has_all_fields(self):
        result = self.pipeline.process_query(self._make_record("test.example.com"))
        self.assertIsNotNone(result.domain)
        self.assertIsNotNone(result.label)
        self.assertIsInstance(result.p_rf, float)
        self.assertIsInstance(result.fused_score, float)
        self.assertIsInstance(result.processing_ms, float)

    def test_processing_is_fast(self):
        # Each query should process in under 100ms
        domain = "abc123.evil.com"
        result = self.pipeline.process_query(self._make_record(domain))
        self.assertLess(result.processing_ms, 100.0)

    def test_batch_csv(self):
        import tempfile, pandas as pd
        domains = [
            "google.com",
            "mail.example.com",
            "aHR0cHM6Ly9leGFtcGxlLmNvbQ.evil.com",
            "a1b2c3d4e5f6a7b8c9d0.tunnel.badguy.net",
        ]
        df = pd.DataFrame({"domain": domains})
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode='w') as f:
            df.to_csv(f, index=False)
            tmp = f.name

        results = self.pipeline.process_csv(tmp)
        os.unlink(tmp)

        self.assertEqual(len(results), 4)
        labels = [r.label for r in results]
        self.assertIn("BENIGN", labels)  # google.com

    def test_results_to_dataframe(self):
        import pandas as pd
        domains = ["google.com", "abc.evil.com"]
        results = [self.pipeline.process_query(self._make_record(d)) for d in domains]
        df = self.pipeline.results_to_dataframe(results)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
        self.assertIn("label", df.columns)
        self.assertIn("fused_score", df.columns)

    def test_fused_score_in_range(self):
        for domain in ["google.com", "evil.com", "abc123.tunnel.net"]:
            result = self.pipeline.process_query(self._make_record(domain))
            self.assertGreaterEqual(result.fused_score, 0.0)
            self.assertLessEqual(result.fused_score, 1.0)


# ─── Dataset tests ───────────────────────────────────────────────────────────

class TestDataset(unittest.TestCase):

    def test_synthetic_generation(self):
        from dataset import generate_synthetic_dataset
        df = generate_synthetic_dataset(100, 100)
        self.assertEqual(len(df), 200)
        self.assertIn("domain", df.columns)
        self.assertIn("label", df.columns)
        self.assertEqual(df["label"].nunique(), 2)

    def test_balanced_labels(self):
        from dataset import generate_synthetic_dataset
        df = generate_synthetic_dataset(500, 500)
        counts = df["label"].value_counts()
        self.assertEqual(counts[0], 500)
        self.assertEqual(counts[1], 500)

    def test_tunnel_domains_longer(self):
        from dataset import generate_synthetic_dataset
        df = generate_synthetic_dataset(200, 200)
        normal = df[df["label"] == 0]["f1_query_length"].mean()
        tunnel = df[df["label"] == 1]["f1_query_length"].mean()
        self.assertGreater(tunnel, normal)

    def test_tunnel_higher_entropy(self):
        from dataset import generate_synthetic_dataset
        df = generate_synthetic_dataset(200, 200)
        normal_ent = df[df["label"] == 0]["f2_entropy"].mean()
        tunnel_ent = df[df["label"] == 1]["f2_entropy"].mean()
        self.assertGreater(tunnel_ent, normal_ent)

    def test_train_test_split(self):
        from dataset import generate_synthetic_dataset, train_test_split_df
        df = generate_synthetic_dataset(400, 400)
        X_train, X_test, y_train, y_test = train_test_split_df(df, test_size=0.25)
        total = len(X_train) + len(X_test)
        self.assertEqual(total, 800)
        self.assertAlmostEqual(len(X_test) / total, 0.25, delta=0.01)


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  DNS Tunneling Detector — Test Suite")
    print("=" * 65)
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureExtraction))
    suite.addTests(loader.loadTestsFromTestCase(TestWhitelist))
    suite.addTests(loader.loadTestsFromTestCase(TestRuleEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestClassifiers))
    suite.addTests(loader.loadTestsFromTestCase(TestPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestDataset))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
