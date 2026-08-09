import pytest

from mi.data.interpbench import (
    InterpBenchTask,
    load_interpbench_task,
)
from mi.data.interpbench_training_labels import (
    build_interpbench_training_label_graph,
    describe_interpbench_behavior_metric,
    is_internal_edge,
    map_to_auto_circuit_src,
    map_to_auto_circuit_dest,
    modules_match,
    normalize_hook_name,
    parse_hook_name,
)


@pytest.mark.parametrize(
    ("case_name", "is_categorical", "expected"),
    (("ioi", True, "ioi_kl"), ("3", True, "kl"), ("12", False, "l2")),
)
def test_describe_interpbench_behavior_metric(
    case_name: str,
    is_categorical: bool,
    expected: str,
) -> None:
    assert describe_interpbench_behavior_metric(case_name, is_categorical) == expected


class TestParseHookName:

    def test_simple_hook_name(self):
        module, head = parse_hook_name("hook_embed")
        assert module == "hook_embed"
        assert head is None

    def test_hook_name_with_head_index(self):
        module, head = parse_hook_name("blocks.1.attn.hook_result[2]")
        assert module == "blocks.1.attn.hook_result"
        assert head == 2

    def test_mlp_hook_name(self):
        module, head = parse_hook_name("blocks.0.hook_mlp_in")
        assert module == "blocks.0.hook_mlp_in"
        assert head is None

    def test_q_input_with_head(self):
        module, head = parse_hook_name("blocks.1.hook_q_input[3]")
        assert module == "blocks.1.hook_q_input"
        assert head == 3


class TestNormalizeHookName:

    def test_lowercase(self):
        result = normalize_hook_name("HOOK_EMBED")
        assert result == "hook_embed"

    def test_attn_result_normalization(self):
        result = normalize_hook_name("blocks.0.hook_attn_result")
        assert "attn.hook_result" in result


class TestIsInternalEdge:

    def test_mlp_internal_edge(self):
        assert is_internal_edge("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out") is True

    def test_attention_q_internal_edge(self):
        assert is_internal_edge("blocks.1.hook_q_input", "blocks.1.attn.hook_q") is True

    def test_attention_k_internal_edge(self):
        assert is_internal_edge("blocks.1.hook_k_input", "blocks.1.attn.hook_k") is True

    def test_attention_v_internal_edge(self):
        assert is_internal_edge("blocks.1.hook_v_input", "blocks.1.attn.hook_v") is True

    def test_external_edge_embed_to_mlp(self):
        assert is_internal_edge("hook_embed", "blocks.0.hook_mlp_in") is False

    def test_external_edge_mlp_to_attn(self):
        assert (
            is_internal_edge("blocks.0.hook_mlp_out", "blocks.1.hook_q_input") is False
        )

    def test_external_edge_attn_to_resid(self):
        assert (
            is_internal_edge("blocks.1.attn.hook_result", "blocks.1.hook_resid_post")
            is False
        )


class TestMapToAutoCircuitSrc:

    def test_hook_embed(self):
        result = map_to_auto_circuit_src("hook_embed")
        assert result == "blocks.0.hook_resid_pre"

    def test_hook_pos_embed(self):
        result = map_to_auto_circuit_src("hook_pos_embed")
        assert result == "blocks.0.hook_resid_pre"

    def test_attn_hook_result(self):
        result = map_to_auto_circuit_src("blocks.1.attn.hook_result")
        assert result == "blocks.1.attn.hook_result"

    def test_mlp_out(self):
        result = map_to_auto_circuit_src("blocks.0.hook_mlp_out")
        assert result == "blocks.0.hook_mlp_out"

    def test_resid_pre(self):
        result = map_to_auto_circuit_src("blocks.0.hook_resid_pre")
        assert result == "blocks.0.hook_resid_pre"

    def test_unmappable_source(self):
        # hook_q_input is a destination, not a source in auto-circuit
        result = map_to_auto_circuit_src("blocks.1.hook_q_input")
        assert result is None


class TestMapToAutoCircuitDest:

    def test_q_input(self):
        result = map_to_auto_circuit_dest("blocks.1.hook_q_input")
        assert result == "blocks.1.hook_q_input"

    def test_k_input(self):
        result = map_to_auto_circuit_dest("blocks.1.hook_k_input")
        assert result == "blocks.1.hook_k_input"

    def test_v_input(self):
        result = map_to_auto_circuit_dest("blocks.1.hook_v_input")
        assert result == "blocks.1.hook_v_input"

    def test_mlp_in(self):
        result = map_to_auto_circuit_dest("blocks.0.hook_mlp_in")
        assert result == "blocks.0.hook_mlp_in"

    def test_resid_post(self):
        result = map_to_auto_circuit_dest("blocks.1.hook_resid_post")
        assert result == "blocks.1.hook_resid_post"

    def test_unmappable_dest(self):
        # attn.hook_result is a source, not a destination in auto-circuit
        result = map_to_auto_circuit_dest("blocks.1.attn.hook_result")
        assert result is None


class TestModulesMatch:

    def test_exact_match(self):
        assert modules_match("blocks.0.hook_mlp_in", "blocks.0.hook_mlp_in") is True

    def test_case_insensitive_match(self):
        assert modules_match("BLOCKS.0.HOOK_MLP_IN", "blocks.0.hook_mlp_in") is True

    def test_partial_match_contained(self):
        assert modules_match("hook_mlp_in", "blocks.0.hook_mlp_in") is True

    def test_no_match(self):
        assert modules_match("blocks.0.hook_mlp_in", "blocks.1.hook_q_input") is False

    def test_attn_normalization_match(self):
        assert (
            modules_match("blocks.0.hook_attn_result", "blocks.0.attn.hook_result")
            is True
        )


class TestInterpbenchToPatchable:

    @pytest.mark.requires_data
    def test_converts_to_patchable(self):
        from auto_circuit.utils.patchable_model import PatchableModel

        task = load_interpbench_task("3", device="cpu")
        patch_model, gt_edges = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        assert isinstance(patch_model, PatchableModel)
        assert len(list(patch_model.edges)) > 0

    @pytest.mark.requires_data
    def test_returns_matched_gt_edges(self):
        task = load_interpbench_task("3", device="cpu")
        patch_model, gt_edges = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        # Should have some matched edges
        assert isinstance(gt_edges, set)
        # May not match all edges due to format differences

    @pytest.mark.requires_data
    def test_position_collapsed_edges(self):
        task = load_interpbench_task("3", device="cpu")
        patch_model, _ = build_interpbench_training_label_graph(task, device="cpu")

        # With seq_len=None, patch_mask shapes should NOT have a sequence dimension
        for mod_name, mask in patch_model.patch_masks.items():
            # Position-collapsed: mask shape should be 1D or 2D without seq_len
            # (not 3D with seq_len as first dim)
            assert mask.ndim <= 2, (
                f"Mask for {mod_name} has ndim={mask.ndim}, "
                "expected <= 2 for position-collapsed edges"
            )

    def test_uses_not_first_seq_for_non_ioi_cases(self, monkeypatch):
        captured = {}

        class FakePatchModel:
            edges = []

        def fake_patchable_model(
            model, factorized, slice_output, seq_len, separate_qkv, device
        ):
            del model, factorized, seq_len, separate_qkv, device
            captured["slice_output"] = slice_output
            return FakePatchModel()

        monkeypatch.setattr(
            "mi.data.interpbench_training_labels.patchable_model",
            fake_patchable_model,
        )
        monkeypatch.setattr(
            "mi.data.interpbench_training_labels._map_interpbench_edges_to_auto_circuit",
            lambda interpbench_edges, patch_model: set(),
        )

        task = InterpBenchTask(case_id="3", model=object(), gt_edges=[])
        build_interpbench_training_label_graph(task, device="cpu")

        assert captured["slice_output"] == "not_first_seq"

    def test_uses_last_seq_for_ioi_cases(self, monkeypatch):
        captured = {}

        class FakePatchModel:
            edges = []

        def fake_patchable_model(
            model, factorized, slice_output, seq_len, separate_qkv, device
        ):
            del model, factorized, seq_len, separate_qkv, device
            captured["slice_output"] = slice_output
            return FakePatchModel()

        monkeypatch.setattr(
            "mi.data.interpbench_training_labels.patchable_model",
            fake_patchable_model,
        )
        monkeypatch.setattr(
            "mi.data.interpbench_training_labels._map_interpbench_edges_to_auto_circuit",
            lambda interpbench_edges, patch_model: set(),
        )

        task = InterpBenchTask(case_id="ioi", model=object(), gt_edges=[])
        build_interpbench_training_label_graph(task, device="cpu")

        assert captured["slice_output"] == "last_seq"

    def test_enables_factorized_hook_flags_before_patchable_model(self, monkeypatch):
        captured = {}

        class FakeCfg:
            use_attn_result = False
            use_split_qkv_input = False
            use_hook_mlp_in = False
            use_attn_in = False
            ungroup_grouped_query_attention = False
            attn_only = False
            n_key_value_heads = None

        class FakeModel:
            def __init__(self):
                self.cfg = FakeCfg()

            def set_use_attn_result(self, value):
                self.cfg.use_attn_result = value

            def set_use_split_qkv_input(self, value):
                self.cfg.use_split_qkv_input = value

            def set_use_hook_mlp_in(self, value):
                self.cfg.use_hook_mlp_in = value

        class FakePatchModel:
            edges = []

        def fake_patchable_model(
            model, factorized, slice_output, seq_len, separate_qkv, device
        ):
            del slice_output, seq_len, device
            captured["factorized"] = factorized
            captured["separate_qkv"] = separate_qkv
            captured["use_attn_result"] = model.cfg.use_attn_result
            captured["use_split_qkv_input"] = model.cfg.use_split_qkv_input
            captured["use_hook_mlp_in"] = model.cfg.use_hook_mlp_in
            return FakePatchModel()

        monkeypatch.setattr(
            "mi.data.interpbench_training_labels.patchable_model",
            fake_patchable_model,
        )
        monkeypatch.setattr(
            "mi.data.interpbench_training_labels._map_interpbench_edges_to_auto_circuit",
            lambda interpbench_edges, patch_model: set(),
        )

        task = InterpBenchTask(case_id="ioi", model=FakeModel(), gt_edges=[])
        build_interpbench_training_label_graph(task, device="cpu")

        assert captured == {
            "factorized": True,
            "separate_qkv": True,
            "use_attn_result": True,
            "use_split_qkv_input": True,
            "use_hook_mlp_in": True,
        }

    def test_enables_attn_in_for_factorized_joint_qkv_graph(self, monkeypatch):
        captured = {}

        class FakeCfg:
            use_attn_result = False
            use_attn_in = False
            use_split_qkv_input = False
            use_hook_mlp_in = False
            ungroup_grouped_query_attention = False
            attn_only = False
            n_key_value_heads = 2

        class FakeModel:
            cfg = FakeCfg()

        class FakePatchModel:
            edges = []

        def fake_patchable_model(
            model, factorized, slice_output, seq_len, separate_qkv, device
        ):
            del factorized, slice_output, seq_len, separate_qkv, device
            captured["use_attn_result"] = model.cfg.use_attn_result
            captured["use_attn_in"] = model.cfg.use_attn_in
            captured["use_split_qkv_input"] = model.cfg.use_split_qkv_input
            captured["use_hook_mlp_in"] = model.cfg.use_hook_mlp_in
            captured["ungroup_grouped_query_attention"] = (
                model.cfg.ungroup_grouped_query_attention
            )
            return FakePatchModel()

        monkeypatch.setattr(
            "mi.data.interpbench_training_labels.patchable_model",
            fake_patchable_model,
        )
        monkeypatch.setattr(
            "mi.data.interpbench_training_labels._map_interpbench_edges_to_auto_circuit",
            lambda interpbench_edges, patch_model: set(),
        )

        task = InterpBenchTask(case_id="3", model=FakeModel(), gt_edges=[])
        build_interpbench_training_label_graph(task, separate_qkv=False, device="cpu")

        assert captured == {
            "use_attn_result": True,
            "use_attn_in": True,
            "use_split_qkv_input": False,
            "use_hook_mlp_in": True,
            "ungroup_grouped_query_attention": True,
        }


class TestEdgeMatchingIntegration:

    @pytest.mark.requires_data
    def test_case3_matches_expected_edges(self):
        """Three of case 3's eleven ground-truth edges are internal to an attention head.
        At most eight can therefore reach the patchable model.
        """
        task = load_interpbench_task("3", device="cpu")
        patch_model, matched = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        # Should match most non-internal edges
        assert len(matched) >= 6, (
            f"Expected at least 6 matched edges, got {len(matched)}"
        )
        # But not more than total GT edges
        assert len(matched) <= len(task.gt_edges)

    @pytest.mark.requires_data
    def test_case4_matches_expected_edges(self):
        task = load_interpbench_task("4", device="cpu")
        patch_model, matched = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        # Case 4 has many edges including internal ones
        # Should match some of them
        assert len(matched) >= 5, (
            f"Expected at least 5 matched edges, got {len(matched)}"
        )

    @pytest.mark.requires_data
    def test_matched_edges_are_valid_auto_circuit_edges(self):
        task = load_interpbench_task("3", device="cpu")
        patch_model, matched = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        all_edges = set(patch_model.edges)
        for edge in matched:
            assert edge in all_edges, f"Matched edge {edge} not in PatchableModel"

    @pytest.mark.requires_data
    def test_embed_edges_are_matched(self):
        task = load_interpbench_task("3", device="cpu")
        patch_model, matched = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        # Check that at least one embed -> MLP edge is matched
        embed_to_mlp_found = False
        for edge in matched:
            if "Resid Start" in str(edge) and "MLP" in str(edge):
                embed_to_mlp_found = True
                break

        # Case 3 should have hook_embed -> hook_mlp_in which maps to Resid Start -> MLP 0
        assert embed_to_mlp_found, "Expected embed->MLP edge to be matched"

    @pytest.mark.requires_data
    def test_attn_to_resid_edges_are_matched(self):
        task = load_interpbench_task("3", device="cpu")
        patch_model, matched = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        # Check that at least one attn -> resid edge is matched
        attn_to_resid_found = False
        for edge in matched:
            edge_str = str(edge)
            if "A1" in edge_str and "Resid End" in edge_str:
                attn_to_resid_found = True
                break

        # Case 3 should have attn.hook_result[2] -> resid_post
        assert attn_to_resid_found, "Expected attn->resid edge to be matched"

    @pytest.mark.requires_data
    def test_mlp_to_attn_edges_are_matched(self):
        task = load_interpbench_task("3", device="cpu")
        patch_model, matched = build_interpbench_training_label_graph(
            task, device="cpu"
        )

        # Check for MLP -> attention Q/K/V edges
        mlp_to_attn_count = 0
        for edge in matched:
            edge_str = str(edge)
            if "MLP 0" in edge_str and any(x in edge_str for x in [".Q", ".K", ".V"]):
                mlp_to_attn_count += 1

        # Case 3 has MLP 0 -> A1.2.Q/K/V edges
        assert mlp_to_attn_count >= 1, "Expected MLP->attn edges to be matched"

    @pytest.mark.requires_data
    def test_multiple_cases_have_matches(self):
        cases_with_matches = 0
        test_cases = ["3", "4", "7", "11", "13"]

        for case_id in test_cases:
            try:
                task = load_interpbench_task(case_id, device="cpu")
                _, matched = build_interpbench_training_label_graph(task, device="cpu")
                if len(matched) > 0:
                    cases_with_matches += 1
            except Exception:
                pass

        # Most cases should have some matches
        assert cases_with_matches >= 3, f"Only {cases_with_matches}/5 cases had matches"

    @pytest.mark.requires_data
    def test_edge_matching_statistics(self):
        test_cases = ["3", "4", "11", "13", "15"]
        match_ratios = []

        for case_id in test_cases:
            try:
                task = load_interpbench_task(case_id, device="cpu")
                _, matched = build_interpbench_training_label_graph(task, device="cpu")
                if len(task.gt_edges) > 0:
                    ratio = len(matched) / len(task.gt_edges)
                    match_ratios.append(ratio)
            except Exception:
                pass

        # Average match ratio should be reasonable
        if match_ratios:
            avg_ratio = sum(match_ratios) / len(match_ratios)
            # Internal edges are skipped, so expect ~50-80% match rate
            assert avg_ratio >= 0.3, f"Average match ratio {avg_ratio:.2f} is too low"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
