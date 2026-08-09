import importlib.util
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch


# =============================================================================
# Mock missing submodule packages so mi.evaluation can be imported without
# the full dependency tree (auto_circuit, torch_geometric, etc.)
# =============================================================================

class _MockFinder:
    """Auto-create mock packages for any import under specified prefixes."""

    _PREFIXES = (
        "auto_circuit",
        "tracr",
        "circuits_benchmark",
        "torch_geometric",
        "eap",
        "MIB_circuit_track",
        "edge_pruning",
    )

    def find_module(self, fullname, path=None):
        for prefix in self._PREFIXES:
            if fullname == prefix or fullname.startswith(prefix + "."):
                return self
        return None

    def find_spec(self, fullname, path=None, target=None):
        del path, target
        for prefix in self._PREFIXES:
            if fullname == prefix or fullname.startswith(prefix + "."):
                return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def load_module(self, fullname):
        if fullname in sys.modules:
            return sys.modules[fullname]

        class _AttrModule(types.ModuleType):
            """Module that returns MagicMock for any attribute."""
            def __getattr__(self, name):
                return MagicMock()

        mod = _AttrModule(fullname)
        mod.__path__ = []
        mod.__package__ = fullname
        mod.__loader__ = self
        sys.modules[fullname] = mod
        return mod


_MOCK_FINDER = _MockFinder()
sys.meta_path.insert(0, _MOCK_FINDER)

from mi.evaluation.evaluators import (  # noqa: E402
    CMDCPREvaluator,
    EvaluationResult,
    MIBAUROCEvaluator,
    OfficialMIBBehaviorEvaluator,
)

sys.meta_path = [finder for finder in sys.meta_path if finder is not _MOCK_FINDER]


# =============================================================================
# Tests
# =============================================================================


class TestCMDCPREvaluatorWithDataloader:

    def test_behavior_endpoints_have_no_singular_ranking_metric(self):
        evaluator = CMDCPREvaluator(
            model=MagicMock(),
            dataloader=MagicMock(),
            task="ioi",
            eap_graph=MagicMock(),
        )
        result = EvaluationResult(
            metrics={"cpr": 0.7, "cmd": 0.2, "cmd_minus_cpr": -0.5},
            primary_metric_name=evaluator.primary_metric_name,
        )

        assert evaluator.primary_metric_name is None
        assert evaluator.higher_is_better is None
        with pytest.raises(ValueError, match="multiple primary endpoints"):
            _ = result.primary_metric

    def test_returns_new_evaluator_with_new_dataloader(self):
        mock_model = MagicMock()
        mock_dataloader_1 = MagicMock(name="dataloader_1")
        mock_dataloader_2 = MagicMock(name="dataloader_2")
        mock_task = "ioi"
        mock_eap_graph = MagicMock(name="eap_graph")
        mock_copied_graph = MagicMock(name="copied_eap_graph")

        evaluator = CMDCPREvaluator(
            model=mock_model,
            dataloader=mock_dataloader_1,
            task=mock_task,
            eap_graph=mock_eap_graph,
        )

        with patch(
            "mi.evaluation.mib_methods.copy_eap_graph",
            return_value=mock_copied_graph,
        ) as mock_copy:
            new_evaluator = evaluator.with_dataloader(mock_dataloader_2)

        assert new_evaluator.dataloader is mock_dataloader_2
        assert new_evaluator.dataloader is not mock_dataloader_1
        mock_copy.assert_called_once_with(mock_eap_graph)

    def test_returns_fresh_eap_graph(self):
        mock_eap_graph = MagicMock(name="original_graph")
        mock_copied_graph = MagicMock(name="copied_graph")

        evaluator = CMDCPREvaluator(
            model=MagicMock(),
            dataloader=MagicMock(),
            task="ioi",
            eap_graph=mock_eap_graph,
        )

        with patch(
            "mi.evaluation.mib_methods.copy_eap_graph",
            return_value=mock_copied_graph,
        ):
            new_evaluator = evaluator.with_dataloader(MagicMock())

        assert new_evaluator.eap_graph is mock_copied_graph
        assert new_evaluator.eap_graph is not mock_eap_graph

    def test_shares_model_and_task(self):
        mock_model = MagicMock(name="model")
        mock_task = "mcqa"

        evaluator = CMDCPREvaluator(
            model=mock_model,
            dataloader=MagicMock(),
            task=mock_task,
            eap_graph=MagicMock(),
        )

        with patch(
            "mi.evaluation.mib_methods.copy_eap_graph",
            return_value=MagicMock(),
        ):
            new_evaluator = evaluator.with_dataloader(MagicMock())

        assert new_evaluator.model is mock_model
        assert new_evaluator.task == mock_task

    def test_returns_new_instance(self):
        mock_dataloader_1 = MagicMock(name="dataloader_1")
        mock_dataloader_2 = MagicMock(name="dataloader_2")

        evaluator = CMDCPREvaluator(
            model=MagicMock(),
            dataloader=mock_dataloader_1,
            task="ioi",
            eap_graph=MagicMock(),
        )

        with patch(
            "mi.evaluation.mib_methods.copy_eap_graph",
            return_value=MagicMock(),
        ):
            new_evaluator = evaluator.with_dataloader(mock_dataloader_2)

        assert new_evaluator is not evaluator
        assert evaluator.dataloader is mock_dataloader_1

    def test_preserves_metric_fn(self):
        metric_fn = MagicMock(name="metric_fn")
        evaluator = CMDCPREvaluator(
            model=MagicMock(),
            dataloader=MagicMock(),
            task="case_42",
            eap_graph=MagicMock(),
            metric_fn=metric_fn,
        )

        with patch(
            "mi.evaluation.mib_methods.copy_eap_graph",
            return_value=MagicMock(),
        ):
            new_evaluator = evaluator.with_dataloader(MagicMock())

        assert new_evaluator.metric_fn is metric_fn


class TestOfficialMIBBehaviorEvaluator:

    def test_evaluates_only_a_frozen_importances_file(self):
        population_events: list[str] = []

        def _dataloader_factory():
            population_events.append("population")
            return MagicMock()

        evaluator = OfficialMIBBehaviorEvaluator(
            model=MagicMock(),
            dataloader_factory=_dataloader_factory,
            task="ioi",
        )
        official_result = types.SimpleNamespace(cpr=0.7, cmd=0.2)

        assert population_events == []
        with patch(
            "mi.evaluation.cmd_cpr.evaluate_official_mib_cmd_cpr",
            return_value=official_result,
        ) as evaluate:
            result = evaluator.evaluate_importances_json("importances.json")

        assert population_events == ["population"]
        assert result.metrics == {"cpr": 0.7, "cmd": 0.2}
        assert result.primary_metric_name is None
        evaluate.assert_called_once()
        assert evaluate.call_args.kwargs["importances_path"] == "importances.json"

    def test_rejects_in_memory_scores(self):
        evaluator = OfficialMIBBehaviorEvaluator(
            model=MagicMock(),
            dataloader_factory=lambda: pytest.fail(
                "official population must not load for in-memory scores"
            ),
            task="ioi",
        )

        with pytest.raises(RuntimeError, match="frozen importances.json"):
            evaluator.evaluate_edge_scores(torch.ones(3), MagicMock())


class TestMIBAUROCEvaluator:
    """The reported AUROC comes from the official implementation reading the exported
    ``importances.json``, not from a score tensor held in memory.
    An in-memory path would report a number for edges nobody can re-derive from the
    submitted artifact.
    """

    def test_frozen_graph_uses_official_auroc_without_dataloader(self):
        hypothesis = object()
        official = types.SimpleNamespace(
            load_graph_from_json=MagicMock(return_value=hypothesis),
            evaluate_area_under_roc=MagicMock(
                return_value={"FPR": [0.0, 1.0], "TPR": [0.0, 1.0]},
            ),
        )
        gt_graph = object()
        evaluator = MIBAUROCEvaluator(gt_graph=gt_graph)

        with patch(
            "mi.evaluation.official_mib_api.load_official_mib_api",
            return_value=official,
        ):
            result = evaluator.evaluate_importances_json("importances.json")

        assert result.metrics == {"auroc": 0.5}
        official.load_graph_from_json.assert_called_once_with("importances.json")
        official.evaluate_area_under_roc.assert_called_once_with(
            gt_graph,
            hypothesis,
        )

    def test_rejects_in_memory_scores(self):
        evaluator = MIBAUROCEvaluator(
            gt_graph=MagicMock(),
        )

        with pytest.raises(RuntimeError, match="frozen importances.json"):
            evaluator.evaluate_edge_scores(torch.ones(3), MagicMock())
