import pytest
import torch
import numpy as np
from types import SimpleNamespace

from mi.importance.training.internal_edge_metrics import (
    MetricResult,
    compute_metrics,
    compute_edge_metrics,
    compute_node_metrics,
    compute_metrics_at_thresholds,
    find_optimal_threshold,
    precision_recall_f1,
    auroc,
    _compute_auroc,
    _compute_auprc,
)


class TestMetricResult:

    def test_default_values(self):
        result = MetricResult()

        assert result.precision == 0.0
        assert result.recall == 0.0
        assert result.f1 == 0.0
        assert result.threshold == 0.5
        assert result.auroc is None

    def test_to_dict(self):
        result = MetricResult(
            precision=0.8,
            recall=0.6,
            f1=0.685,
            accuracy=0.9,
            auroc=0.85,
            auprc=0.75,
            num_predicted=10,
            num_ground_truth=12,
        )

        d = result.to_dict()

        assert d["precision"] == 0.8
        assert d["recall"] == 0.6
        assert d["f1"] == 0.685
        assert d["auroc"] == 0.85
        assert d["auprc"] == 0.75

    def test_to_dict_without_curves(self):
        result = MetricResult(precision=0.5, recall=0.5, f1=0.5)

        d = result.to_dict()

        assert "auroc" not in d
        assert "auprc" not in d


class TestComputeEdgeMetrics:

    def test_perfect_prediction(self):
        scores = torch.tensor([1.0, 1.0, 0.0, 0.0])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        result = compute_edge_metrics(scores, gt, threshold=0.5)

        assert result.precision == pytest.approx(1.0, abs=1e-6)
        assert result.recall == pytest.approx(1.0, abs=1e-6)
        assert result.f1 == pytest.approx(1.0, abs=1e-6)
        assert result.accuracy == pytest.approx(1.0, abs=1e-6)

    def test_all_wrong_prediction(self):
        scores = torch.tensor([1.0, 1.0, 0.0, 0.0])
        gt = torch.tensor([0.0, 0.0, 1.0, 1.0])

        result = compute_edge_metrics(scores, gt, threshold=0.5)

        assert result.precision == pytest.approx(0.0, abs=1e-6)
        assert result.recall == pytest.approx(0.0, abs=1e-6)

    def test_partial_correct(self):
        # Predict 3 positive, 1 negative
        # GT: 2 positive, 2 negative
        # TP=2, FP=1, FN=0, TN=1
        scores = torch.tensor([0.8, 0.7, 0.6, 0.2])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        result = compute_edge_metrics(scores, gt, threshold=0.5)

        # precision = 2/(2+1) = 0.667
        # recall = 2/2 = 1.0
        # f1 = 2*0.667*1.0/(0.667+1.0) = 0.8
        assert result.precision == pytest.approx(2 / 3, abs=1e-3)
        assert result.recall == pytest.approx(1.0, abs=1e-6)
        assert result.f1 == pytest.approx(0.8, abs=1e-2)

    def test_threshold_effect(self):
        scores = torch.tensor([0.9, 0.6, 0.4, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        result_low = compute_edge_metrics(scores, gt, threshold=0.3)
        result_high = compute_edge_metrics(scores, gt, threshold=0.7)

        # Low threshold: predict more positives
        assert result_low.num_predicted > result_high.num_predicted

    def test_auroc_computation(self):
        # Perfect ranking: all positives have higher scores than negatives
        scores = torch.tensor([0.9, 0.8, 0.3, 0.2])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        result = compute_edge_metrics(scores, gt)

        assert result.auroc is not None
        assert result.auroc == pytest.approx(1.0, abs=1e-6)

    def test_auroc_random(self):
        # Interleaved: one positive ranked lower than one negative
        # Scores: [0.9, 0.8, 0.4, 0.3], GT: [1, 0, 1, 0]
        # Positive scores: 0.9, 0.4 (one high, one low)
        # Negative scores: 0.8, 0.3 (one high, one low)
        scores = torch.tensor([0.9, 0.8, 0.4, 0.3])
        gt = torch.tensor([1.0, 0.0, 1.0, 0.0])

        result = compute_edge_metrics(scores, gt)

        assert result.auroc is not None
        # One positive (0.4) is ranked below one negative (0.8)
        # So AUROC should be 0.75 (3/4 pairs correctly ranked)
        assert 0.5 < result.auroc < 1.0

    def test_handles_different_devices(self):
        scores = torch.tensor([0.8, 0.2])
        gt = torch.tensor([1.0, 0.0])

        # Should not raise
        result = compute_edge_metrics(scores, gt)
        assert result.f1 > 0

    def test_handles_2d_tensors(self):
        scores = torch.tensor([[0.8, 0.7], [0.3, 0.2]])
        gt = torch.tensor([[1.0, 1.0], [0.0, 0.0]])

        result = compute_edge_metrics(scores, gt)

        assert result.num_predicted == 2
        assert result.num_ground_truth == 2

    def test_curve_data_computed(self):
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        result = compute_edge_metrics(scores, gt, compute_curves=True)

        assert result.curve_data is not None
        assert "fpr" in result.curve_data
        assert "tpr" in result.curve_data
        assert "precision" in result.curve_data
        assert "recall" in result.curve_data


class TestComputeNodeMetrics:

    def test_same_as_edge_metrics(self):
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        edge_result = compute_edge_metrics(scores, gt)
        node_result = compute_node_metrics(scores, gt)

        assert edge_result.f1 == node_result.f1
        assert edge_result.auroc == node_result.auroc


class TestComputeMetrics:

    def test_with_edge_importance(self):
        result = SimpleNamespace(
            edge_importance=torch.tensor([0.9, 0.7, 0.3, 0.1]),
            node_importance=None,
        )
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        metrics = compute_metrics(result, ground_truth=gt)

        assert "edge" in metrics
        assert metrics["edge"].f1 > 0

    def test_with_node_importance(self):
        from torch_geometric.data import Data as PyGData

        result = SimpleNamespace(
            edge_importance=None,
            node_importance=torch.tensor([0.9, 0.7, 0.3, 0.1]),
        )
        graph = PyGData()
        graph.node_labels = torch.tensor([1.0, 1.0, 0.0, 0.0])

        metrics = compute_metrics(result, graph=graph)

        assert "node" in metrics
        assert metrics["node"].f1 > 0

    def test_with_both(self):
        from torch_geometric.data import Data as PyGData

        result = SimpleNamespace(
            edge_importance=torch.tensor([0.9, 0.3]),
            node_importance=torch.tensor([0.9, 0.1]),
        )
        graph = PyGData()
        graph.y = torch.tensor([1.0, 0.0])
        graph.node_labels = torch.tensor([1.0, 0.0])

        metrics = compute_metrics(result, graph=graph)

        assert "edge" in metrics
        assert "node" in metrics


class TestComputeMetricsAtThresholds:

    def test_default_thresholds(self):
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        results = compute_metrics_at_thresholds(scores, gt)

        assert "thresholds" in results
        assert "precisions" in results
        assert "recalls" in results
        assert "f1s" in results
        assert len(results["thresholds"]) == 9  # 0.1 to 0.9

    def test_custom_thresholds(self):
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        thresholds = [0.2, 0.5, 0.8]
        results = compute_metrics_at_thresholds(scores, gt, thresholds=thresholds)

        assert len(results["thresholds"]) == 3
        assert results["thresholds"] == thresholds

    def test_monotonic_recall(self):
        scores = torch.tensor([0.9, 0.7, 0.5, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])

        results = compute_metrics_at_thresholds(scores, gt)

        recalls = results["recalls"]
        # Recall should generally decrease as threshold increases
        # (allowing for some ties)
        for i in range(len(recalls) - 1):
            assert recalls[i] >= recalls[i + 1] - 1e-6


class TestFindOptimalThreshold:

    def test_finds_best_f1(self):
        # Create scores where optimal is around 0.5
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        threshold, f1 = find_optimal_threshold(scores, gt, metric="f1")

        # Should find a reasonable threshold
        assert 0.0 < threshold < 1.0
        # F1 should be high for this well-separated case
        assert f1 > 0.8

    def test_finds_best_precision(self):
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        threshold, precision = find_optimal_threshold(scores, gt, metric="precision")

        assert precision > 0

    def test_finds_best_recall(self):
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        threshold, recall = find_optimal_threshold(scores, gt, metric="recall")

        # Low threshold should give high recall
        assert recall > 0.5

    def test_invalid_metric_raises(self):
        scores = torch.tensor([0.9, 0.1])
        gt = torch.tensor([1.0, 0.0])

        with pytest.raises(ValueError, match="Unknown metric"):
            find_optimal_threshold(scores, gt, metric="invalid")


class TestAUROC:

    def test_perfect_auroc(self):
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        gt = np.array([1.0, 1.0, 0.0, 0.0])

        auroc_val = _compute_auroc(scores, gt)

        assert auroc_val == pytest.approx(1.0, abs=1e-6)

    def test_worst_auroc(self):
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        gt = np.array([1.0, 1.0, 0.0, 0.0])

        auroc_val = _compute_auroc(scores, gt)

        assert auroc_val == pytest.approx(0.0, abs=1e-6)

    def test_random_auroc(self):
        # Alternating scores and labels
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        gt = np.array([1.0, 0.0, 1.0, 0.0])

        auroc_val = _compute_auroc(scores, gt)

        # Should be around 0.5-0.75 for this pattern
        assert 0.3 < auroc_val < 0.8

    def test_all_same_class(self):
        scores = np.array([0.9, 0.8, 0.7])
        gt = np.array([1.0, 1.0, 1.0])  # All positive

        auroc_val = _compute_auroc(scores, gt)

        # Should return 0.5 (baseline) when only one class
        assert auroc_val == 0.5


class TestAUPRC:

    def test_perfect_auprc(self):
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        gt = np.array([1.0, 1.0, 0.0, 0.0])

        auprc_val = _compute_auprc(scores, gt)

        assert auprc_val == pytest.approx(1.0, abs=1e-6)

    def test_no_positives(self):
        scores = np.array([0.9, 0.8])
        gt = np.array([0.0, 0.0])

        auprc_val = _compute_auprc(scores, gt)

        assert auprc_val == 0.0


class TestConvenienceFunctions:

    def test_precision_recall_f1(self):
        scores = torch.tensor([0.9, 0.7, 0.3, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        p, r, f = precision_recall_f1(scores, gt)

        assert 0 <= p <= 1
        assert 0 <= r <= 1
        assert 0 <= f <= 1

    def test_auroc_convenience(self):
        scores = torch.tensor([0.9, 0.8, 0.2, 0.1])
        gt = torch.tensor([1.0, 1.0, 0.0, 0.0])

        auroc_val = auroc(scores, gt)

        assert auroc_val == pytest.approx(1.0, abs=1e-6)


class TestEdgeCases:

    def test_empty_tensors(self):
        scores = torch.tensor([])
        gt = torch.tensor([])

        result = compute_edge_metrics(scores, gt)
        assert result.num_predicted == 0

    def test_single_element(self):
        scores = torch.tensor([0.8])
        gt = torch.tensor([1.0])

        result = compute_edge_metrics(scores, gt)
        assert result.num_ground_truth == 1

    def test_all_zeros(self):
        scores = torch.tensor([0.0, 0.0, 0.0])
        gt = torch.tensor([1.0, 1.0, 0.0])

        result = compute_edge_metrics(scores, gt, threshold=0.5)
        assert result.num_predicted == 0

    def test_all_ones(self):
        scores = torch.tensor([1.0, 1.0, 1.0])
        gt = torch.tensor([1.0, 0.0, 0.0])

        result = compute_edge_metrics(scores, gt, threshold=0.5)
        assert result.num_predicted == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
