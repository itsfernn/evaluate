import numpy as np
import pytest

from evaluate import load


@pytest.fixture
def ece_metric():
    return load("metrics/ece")


class TestExpectedCalibrationError:
    def test_perfectly_calibrated(self, ece_metric):
        n = 2000
        np.random.seed(42)
        probs = np.random.uniform(0, 1, n)
        labels = (np.random.uniform(0, 1, n) < probs).astype(float)
        results = ece_metric.compute(references=labels, predictions=probs, n_bins=10)
        assert results["ece"] == pytest.approx(0.0, abs=0.025)
        assert results["mce"] == pytest.approx(0.0, abs=0.06)
        assert 0 <= results["adaptive_ece"] <= 1

    def test_completely_miscalibrated(self, ece_metric):
        n = 1000
        np.random.seed(42)
        probs = np.full(n, 0.9)
        labels = np.random.binomial(1, 0.5, n).astype(float)
        results = ece_metric.compute(references=labels, predictions=probs, n_bins=10)
        expected_gap = abs(0.5 - 0.9)
        assert results["ece"] == pytest.approx(expected_gap, abs=0.02)
        assert results["mce"] == pytest.approx(expected_gap, abs=0.02)

    def test_all_correct_high_confidence(self, ece_metric):
        references = np.ones(100)
        predictions = np.ones(100)
        results = ece_metric.compute(references=references, predictions=predictions, n_bins=10)
        assert results["ece"] == 0.0
        assert results["mce"] == 0.0
        assert results["adaptive_ece"] == 0.0

    def test_all_incorrect_high_confidence(self, ece_metric):
        references = np.zeros(100)
        predictions = np.full(100, 0.9)
        results = ece_metric.compute(references=references, predictions=predictions, n_bins=10)
        assert results["ece"] == pytest.approx(0.9, abs=0.01)
        assert results["mce"] == pytest.approx(0.9, abs=0.01)

    def test_n_bins_param(self, ece_metric):
        references = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        predictions = np.array([0.1, 0.2, 0.3, 0.9, 0.6, 0.7, 0.8, 0.95])
        r2 = ece_metric.compute(references=references, predictions=predictions, n_bins=2)
        r5 = ece_metric.compute(references=references, predictions=predictions, n_bins=5)
        assert r2["ece"] != r5["ece"]

    def test_adaptive_strategy(self, ece_metric):
        references = np.array([0, 0, 0, 1, 1, 1])
        predictions = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        results = ece_metric.compute(
            references=references, predictions=predictions, n_bins=3, strategy="adaptive"
        )
        assert "ece" in results
        assert 0 <= results["ece"] <= 1

    def test_return_detailed(self, ece_metric):
        references = np.array([0, 0, 1, 1])
        predictions = np.array([0.25, 0.25, 0.75, 0.75])
        results = ece_metric.compute(
            references=references, predictions=predictions, n_bins=2, return_detailed=True
        )
        assert "reliability_diagram" in results
        assert len(results["reliability_diagram"]) == 2
        for entry in results["reliability_diagram"]:
            assert "bin" in entry
            assert "count" in entry
            assert "accuracy" in entry
            assert "confidence" in entry
            assert "gap" in entry

    def test_known_values(self, ece_metric):
        references = np.array([0, 0, 1, 1])
        predictions = np.array([0.25, 0.25, 0.75, 0.75])
        results = ece_metric.compute(references=references, predictions=predictions, n_bins=2)
        assert results["ece"] == pytest.approx(0.25, abs=1e-10)
        assert results["mce"] == pytest.approx(0.25, abs=1e-10)

    def test_invalid_strategy(self, ece_metric):
        references = np.array([0, 1])
        predictions = np.array([0.5, 0.5])
        with pytest.raises(ValueError, match="Unknown strategy"):
            ece_metric.compute(references=references, predictions=predictions, strategy="invalid")

    def test_single_element_bins(self, ece_metric):
        references = np.array([0, 1])
        predictions = np.array([0.3, 0.7])
        results = ece_metric.compute(references=references, predictions=predictions, n_bins=10)
        assert 0 <= results["ece"] <= 1
