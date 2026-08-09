import pickle
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from mi.data.mib import (
    MIBTask,
    QUICK_MIB_TASK_CONFIGS,
    create_autocircuit_dataloader_from_mib,
    list_mib_tasks,
    list_mib_task_ids,
    list_quick_mib_task_ids,
    parse_task_id,
    load_mib_task,
    get_mib_validation_tasks,
    get_mib_test_tasks,
    MIB_MODEL_METADATA,
    MODEL_REGISTRY,
    TASK_REGISTRY,
    MIB_TASK_CONFIGS,
)

pytestmark = pytest.mark.compatibility


class TestMIBTaskDataclass:

    def test_dataclass_fields(self):
        import dataclasses

        fields = {f.name for f in dataclasses.fields(MIBTask)}
        assert "task_id" in fields
        assert "model_name" in fields
        assert "task_name" in fields
        assert "model" in fields
        assert "tokenizer" in fields
        assert "device" in fields

    def test_post_init_sets_hf_model_name(self):
        task = MIBTask(task_id="gpt2_ioi", model_name="gpt2", task_name="ioi")
        assert task.hf_model_name == "gpt2-small"

    def test_custom_hf_model_name_preserved(self):
        task = MIBTask(
            task_id="custom_ioi",
            model_name="custom",
            task_name="ioi",
            hf_model_name="my-custom-model",
        )
        assert task.hf_model_name == "my-custom-model"

    def test_get_dataset_bypasses_fork_wrapper_and_matches_upstream_constructor(
        self,
        monkeypatch,
    ):
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        class _Dataset:
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

        task = MIBTask(
            task_id="gpt2_ioi",
            model_name="gpt2",
            task_name="ioi",
            tokenizer=object(),
        )
        monkeypatch.setattr(
            "mi.evaluation.official_mib_api.load_official_mib_dataset_class",
            lambda: _Dataset,
        )

        dataset = task.get_dataset("test", num_examples=100)

        assert isinstance(dataset, _Dataset)
        assert calls == [
            (
                (TASK_REGISTRY["ioi"], task.tokenizer),
                {
                    "split": "test",
                    "task": "ioi",
                    "model_name": "gpt2",
                    "num_examples": 100,
                },
            )
        ]


class TestListMIBTasks:

    def test_returns_dict(self):
        tasks = list_mib_tasks()
        assert isinstance(tasks, dict)

    def test_contains_gpt2(self):
        tasks = list_mib_tasks()
        assert "gpt2" in tasks
        assert "ioi" in tasks["gpt2"]

    def test_contains_qwen(self):
        tasks = list_mib_tasks()
        assert "qwen2.5" in tasks


class TestListMIBTaskIds:

    def test_returns_list(self):
        task_ids = list_mib_task_ids()
        assert isinstance(task_ids, list)

    def test_contains_known_tasks(self):
        task_ids = list_mib_task_ids()
        assert "gpt2_ioi" in task_ids
        assert "qwen2.5_ioi" in task_ids

    def test_excludes_archived_greater_than(self):
        task_ids = list_mib_task_ids()
        assert "gpt2_greater_than" not in task_ids

    def test_format(self):
        task_ids = list_mib_task_ids()
        for task_id in task_ids:
            assert "_" in task_id
            parts = task_id.split("_", 1)
            assert len(parts) == 2

    def test_quick_mib_task_ids_are_canonical_reporting_subset(self):
        """The quick set exists for smoke runs.
        Asserting a strict subset stops it being mistaken for the reporting population.
        """
        quick_task_ids = list_quick_mib_task_ids()
        assert quick_task_ids == [
            "interpbench_ioi",
            "gpt2_ioi",
            "qwen2.5_ioi",
            "qwen2.5_mcqa",
        ]
        assert set(quick_task_ids) < set(list_mib_task_ids())


class TestParseTaskId:

    def test_valid_task_id(self):
        model, task = parse_task_id("gpt2_ioi")
        assert model == "gpt2"
        assert task == "ioi"

    def test_task_with_underscore(self):
        model, task = parse_task_id("llama3_arithmetic_addition")
        assert model == "llama3"
        assert task == "arithmetic_addition"

    def test_invalid_format(self):
        with pytest.raises(ValueError):
            parse_task_id("invalid")


class TestLoadMIBTask:

    def test_invalid_task_raises(self):
        with pytest.raises(ValueError):
            load_mib_task("invalid_task", load_model=False)

    def test_archived_greater_than_task_raises(self):
        with pytest.raises(ValueError):
            load_mib_task("gpt2_greater_than", load_model=False)

    def test_lazy_loading(self):
        task = load_mib_task("gpt2_ioi", load_model=False)
        assert task.model is None
        assert task.tokenizer is None

    def test_task_attributes(self):
        task = load_mib_task("gpt2_ioi", load_model=False)
        assert task.task_id == "gpt2_ioi"
        assert task.model_name == "gpt2"
        assert task.task_name == "ioi"

    @patch("transformer_lens.HookedTransformer.HookedTransformer.from_pretrained")
    def test_forwards_n_devices_for_multi_gpu_transformerlens_load(self, mock_from_pretrained):
        """A model-parallel TransformerLens load starts from the primary CUDA device and
        spreads across the next ``n_devices - 1``, so the caller's ``cuda:2`` has its
        index stripped rather than being forwarded.
        """
        cfg = SimpleNamespace(
            use_split_qkv_input=False,
            use_attn_result=False,
            use_hook_mlp_in=False,
            attn_only=False,
            n_key_value_heads=None,
            ungroup_grouped_query_attention=False,
        )
        mock_from_pretrained.return_value = SimpleNamespace(tokenizer="tok", cfg=cfg)

        task = load_mib_task("gemma2_ioi", device="cuda:2", load_model=True, n_devices=3)

        assert task.tokenizer == "tok"
        kwargs = mock_from_pretrained.call_args.kwargs
        assert kwargs["device"] == "cuda"
        assert kwargs["n_devices"] == 3
        assert task.model.cfg.use_split_qkv_input is True
        assert task.model.cfg.use_attn_result is True
        assert task.model.cfg.use_hook_mlp_in is True

    @patch("transformer_lens.HookedTransformer.HookedTransformer.from_pretrained")
    def test_enables_grouped_attention_expansion_for_gqa_models(self, mock_from_pretrained):
        cfg = SimpleNamespace(
            use_split_qkv_input=False,
            use_attn_result=False,
            use_hook_mlp_in=False,
            attn_only=False,
            n_key_value_heads=4,
            ungroup_grouped_query_attention=False,
        )
        mock_from_pretrained.return_value = SimpleNamespace(tokenizer="tok", cfg=cfg)

        task = load_mib_task("qwen2.5_ioi", device="cuda", load_model=True, n_devices=3)

        kwargs = mock_from_pretrained.call_args.kwargs
        assert kwargs["attn_implementation"] == "eager"
        assert kwargs["torch_dtype"] is torch.bfloat16
        assert task.model.cfg.ungroup_grouped_query_attention is True

    @patch("transformer_lens.HookedTransformer.HookedTransformer.from_pretrained")
    def test_gpt2_load_uses_upstream_default_model_options(self, mock_from_pretrained):
        cfg = SimpleNamespace(
            use_split_qkv_input=False,
            use_attn_result=False,
            use_hook_mlp_in=False,
            attn_only=False,
            n_key_value_heads=None,
            ungroup_grouped_query_attention=False,
        )
        mock_from_pretrained.return_value = SimpleNamespace(tokenizer="tok", cfg=cfg)

        task = load_mib_task("gpt2_ioi", device="cuda", load_model=True)

        kwargs = mock_from_pretrained.call_args.kwargs
        assert "attn_implementation" not in kwargs
        assert "torch_dtype" not in kwargs
        assert task.model.cfg.use_split_qkv_input is True
        assert task.model.cfg.use_attn_result is True
        assert task.model.cfg.use_hook_mlp_in is True
        assert task.model.cfg.ungroup_grouped_query_attention is True

    @patch("transformer_lens.HookedTransformer.HookedTransformer.from_pretrained")
    def test_attribution_flags_match_upstream_unconditionally(self, mock_from_pretrained):
        cfg = SimpleNamespace(
            use_split_qkv_input=False,
            use_attn_result=False,
            use_hook_mlp_in=False,
            attn_only=True,
            n_key_value_heads=None,
            ungroup_grouped_query_attention=False,
        )
        mock_from_pretrained.return_value = SimpleNamespace(tokenizer="tok", cfg=cfg)

        task = load_mib_task("gpt2_ioi", device="cuda", load_model=True)

        assert task.model.cfg.use_split_qkv_input is True
        assert task.model.cfg.use_attn_result is True
        assert task.model.cfg.use_hook_mlp_in is True
        assert task.model.cfg.ungroup_grouped_query_attention is True

    def test_interpbench_branch_uses_weights_only_state_dict_load(
        self, tmp_path, monkeypatch
    ):
        cfg_path = tmp_path / "ll_model_cfg.pkl"
        model_path = tmp_path / "ll_model.pth"
        graph_path = tmp_path / "interpbench_graph.json"
        with open(cfg_path, "wb") as f:
            pickle.dump({"n_layers": 1, "n_heads": 1, "device": "cpu"}, f)
        model_path.write_bytes(b"placeholder")
        graph_path.write_text("{}")

        captured: dict[str, object] = {}

        def fake_hf_hub_download(repo_id, filename, subfolder=None):
            if filename == "ll_model_cfg.pkl":
                return str(cfg_path)
            if filename == "ll_model_100_100_80.pth":
                return str(model_path)
            if filename == "interpbench_graph.json":
                return str(graph_path)
            raise AssertionError((repo_id, filename, subfolder))

        class FakeModel:
            def __init__(self, cfg):
                self.cfg = cfg
                self.tokenizer = "tok"

            def load_state_dict(self, state_dict):
                captured["state_dict"] = state_dict

        monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hf_hub_download)
        monkeypatch.setattr("transformer_lens.HookedTransformer", FakeModel)
        monkeypatch.setattr(
            "transformer_lens.HookedTransformerConfig.from_dict",
            lambda payload: SimpleNamespace(
                device=payload["device"],
                use_split_qkv_input=False,
                use_attn_result=False,
                use_hook_mlp_in=False,
                attn_only=False,
                n_key_value_heads=None,
                ungroup_grouped_query_attention=False,
            ),
        )
        monkeypatch.setattr(
            "eap.graph.Graph.from_json",
            staticmethod(lambda path: {"graph_path": path}),
        )
        monkeypatch.setattr(
            "mi.data.mib.torch.load",
            lambda path, map_location=None, weights_only=None: (
                captured.__setitem__("weights_only", weights_only) or {}
            ),
        )

        task = load_mib_task("interpbench_ioi", device="cpu", load_model=True)

        assert task.tokenizer == "tok"
        assert captured["weights_only"] is True


class TestGetMIBValidationTasks:

    def test_returns_list(self):
        tasks = get_mib_validation_tasks()
        assert isinstance(tasks, list)

    def test_non_empty(self):
        tasks = get_mib_validation_tasks()
        assert len(tasks) > 0

    def test_valid_task_ids(self):
        tasks = get_mib_validation_tasks()
        all_tasks = list_mib_task_ids()
        for task_id in tasks:
            assert task_id in all_tasks


class TestGetMIBTestTasks:

    def test_returns_list(self):
        tasks = get_mib_test_tasks()
        assert isinstance(tasks, list)

    def test_disjoint_from_validation(self):
        val_tasks = set(get_mib_validation_tasks())
        test_tasks = set(get_mib_test_tasks())
        assert val_tasks.isdisjoint(test_tasks)

    def test_covers_all_tasks(self):
        val_tasks = set(get_mib_validation_tasks())
        test_tasks = set(get_mib_test_tasks())
        all_tasks = set(list_mib_task_ids())
        assert val_tasks | test_tasks == all_tasks


class TestModelRegistry:

    def test_contains_known_models(self):
        assert "gpt2" in MODEL_REGISTRY
        assert "qwen2.5" in MODEL_REGISTRY
        assert "llama3" in MODEL_REGISTRY

    def test_values_are_strings(self):
        for key, value in MODEL_REGISTRY.items():
            assert isinstance(key, str)
            assert isinstance(value, str)

    def test_model_metadata_covers_registry_models(self):
        assert set(MIB_MODEL_METADATA) == set(MODEL_REGISTRY)

    def test_model_metadata_records_standard_model_shapes(self):
        """These shapes are transcribed so benchmark statistics can be reported
        without downloading any weights.
        """
        assert MIB_MODEL_METADATA["gpt2"] == {
            "parameter_count": 124_439_808,
            "n_layers": 12,
            "n_heads": 12,
            "d_model": 768,
            "d_mlp": 3072,
            "n_ctx": 1024,
            "d_vocab": 50_257,
        }
        assert MIB_MODEL_METADATA["qwen2.5"]["parameter_count"] == 494_032_768
        assert MIB_MODEL_METADATA["gemma2"]["parameter_count"] == 2_614_341_888
        assert MIB_MODEL_METADATA["llama3"]["parameter_count"] == 8_030_261_248


class TestTaskRegistry:

    def test_matches_audited_upstream_dataset_registry(self):
        assert TASK_REGISTRY == {
            "ioi": "mib-bench/ioi",
            "mcqa": "mib-bench/copycolors_mcqa",
            "arithmetic_addition": "mib-bench/arithmetic_addition",
            "arithmetic_subtraction": "mib-bench/arithmetic_subtraction",
            "arc_easy": "mib-bench/arc_easy",
            "arc_challenge": "mib-bench/arc_challenge",
        }

    def test_contains_known_tasks(self):
        assert "ioi" in TASK_REGISTRY
        assert "mcqa" in TASK_REGISTRY
        assert "greater_than" not in TASK_REGISTRY

    def test_values_are_hf_paths(self):
        for key, value in TASK_REGISTRY.items():
            assert isinstance(value, str)
            assert "mib-bench" in value


class TestMIBTaskConfigs:

    def test_is_list_of_tuples(self):
        assert isinstance(MIB_TASK_CONFIGS, list)
        for config in MIB_TASK_CONFIGS:
            assert isinstance(config, tuple)
            assert len(config) == 2

    def test_models_in_registry(self):
        for model, task in MIB_TASK_CONFIGS:
            assert model in MODEL_REGISTRY

    def test_tasks_in_registry(self):
        for model, task in MIB_TASK_CONFIGS:
            # Handle compound task names
            base_task = task.split("_")[0] if "_" in task else task
            assert task in TASK_REGISTRY or base_task in ["arithmetic", "arc"]

    def test_quick_configs_are_supported_registry_subset(self):
        assert QUICK_MIB_TASK_CONFIGS == [
            ("interpbench", "ioi"),
            ("gpt2", "ioi"),
            ("qwen2.5", "ioi"),
            ("qwen2.5", "mcqa"),
        ]
        for config in QUICK_MIB_TASK_CONFIGS:
            assert config in MIB_TASK_CONFIGS


class TestCreateAutoCircuitDataloaderFromMIB:

    def test_batches_expose_dataset_local_indices(self):
        class DummyTokenizer:
            def __call__(self, texts, return_tensors, padding, add_special_tokens):
                assert return_tensors == "pt"
                assert padding is True
                assert add_special_tokens is False
                tokens = [
                    torch.tensor(
                        [ord(text[0]) % 17, ord(text[-1]) % 17],
                        dtype=torch.long,
                    )
                    for text in texts
                ]
                return {"input_ids": torch.stack(tokens)}

        dataset_rows = [
            ("alpha", "omega", [7, 3]),
            ("beta", "theta", [8, 4]),
            ("gamma", "delta", [9, 5]),
        ]

        task = SimpleNamespace(
            tokenizer=DummyTokenizer(),
            get_dataset=lambda split, num_examples=None: dataset_rows[:num_examples],
            load_model=lambda device=None: None,
        )

        dataloader = create_autocircuit_dataloader_from_mib(
            task,
            split="validation",
            n_samples=3,
            batch_size=2,
            device="cpu",
        )

        batch = next(iter(dataloader))

        assert torch.equal(batch.indices, torch.tensor([0, 1], dtype=torch.long))
        assert torch.equal(batch.answers[:, 0], torch.tensor([7, 8], dtype=torch.long))
        assert torch.equal(batch.wrong_answers[:, 0], torch.tensor([3, 4], dtype=torch.long))
