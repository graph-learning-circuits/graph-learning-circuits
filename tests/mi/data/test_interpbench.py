import json
import pickle
from types import SimpleNamespace

import pytest
import torch

import mi.data.interpbench as interpbench_module
from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME,
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    InterpBenchCasePaths,
    InterpBenchTask,
    canonical_interpbench_case_ids_by_source,
    get_case_metadata,
    interpbench_case_inventory_path,
    list_interpbench_case_ids_on_disk,
    load_additional_tracrbench_program,
    load_additional_tracrbench_program_source,
    load_interpbench_case_inventory,
    load_interpbench_metadata,
    load_interpbench_task,
    resolve_additional_tracrbench_program_source_path,
    resolve_interpbench_case_paths,
    resolve_interpbench_case_source,
    summarize_additional_tracrbench_staging,
)


def test_published_inventory_case_ids_are_checksum_bound(
    tmp_path,
    monkeypatch,
) -> None:
    payload = json.loads(interpbench_case_inventory_path().read_text(encoding="utf-8"))
    payload["numeric_case_ids"][0] = "1"
    payload["numeric_case_ids"] = sorted(
        payload["numeric_case_ids"], key=lambda case_id: int(case_id)
    )
    tampered_path = tmp_path / "interpbench_case_inventory.json"
    tampered_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        "mi.data.interpbench.interpbench_case_inventory_path",
        lambda: tampered_path,
    )

    with pytest.raises(ValueError, match="do not match the SHA-256 checksum"):
        load_interpbench_case_inventory()


class TestInterpbenchCaseInventory:
    def test_canonical_sources_form_disjoint_84_plus_30_inventory(self, monkeypatch):
        original_case_ids = [str(case_id) for case_id in range(1, 85)]
        monkeypatch.setattr(
            "mi.data.interpbench.canonical_interpbench_case_ids",
            lambda *, include_ioi: original_case_ids + (["ioi"] if include_ioi else []),
        )

        originals, courtney = canonical_interpbench_case_ids_by_source()

        assert originals == tuple(original_case_ids)
        assert courtney == ADDITIONAL_TRACRBENCH_CASE_IDS
        assert len(originals) == 84
        assert len(courtney) == 30
        assert set(originals).isdisjoint(courtney)
        assert len(set(originals) | set(courtney)) == 114

    def test_canonical_sources_reject_overlapping_original_and_additional_ids(
        self,
        monkeypatch,
    ):
        original_case_ids = [str(case_id) for case_id in range(1, 84)] + ["132"]
        monkeypatch.setattr(
            "mi.data.interpbench.canonical_interpbench_case_ids",
            lambda *, include_ioi: original_case_ids,
        )

        with pytest.raises(ValueError, match="case IDs overlap"):
            canonical_interpbench_case_ids_by_source()

    def test_mapped_additional_source_does_not_consult_original_metadata(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            "mi.data.interpbench.canonical_interpbench_case_ids_by_source",
            lambda **kwargs: (_ for _ in ()).throw(
                AssertionError(
                    "AdditionalTracrBench source resolution must not consult original metadata"
                )
            ),
        )

        assert resolve_interpbench_case_source("132") == "courtney"

    def test_list_interpbench_case_ids_on_disk_appends_staged_extension_cases(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        for root, case_ids in (
            (interpbench_dir, ("3", "7", "ioi")),
            (additional_dir, ("132", "180")),
        ):
            for case_id in case_ids:
                case_dir = root / case_id
                case_dir.mkdir(parents=True)
                torch.save({}, case_dir / "ll_model.pth")
                with open(case_dir / "ll_model_cfg.pkl", "wb") as f:
                    pickle.dump({}, f)

        monkeypatch.setattr(
            "mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )

        assert list_interpbench_case_ids_on_disk() == ["3", "7", "ioi", "132", "180"]
        assert list_interpbench_case_ids_on_disk(include_ioi=False) == [
            "3",
            "7",
            "132",
            "180",
        ]

    def test_resolve_interpbench_case_paths_supports_staged_extension_filenames(
        self,
        tmp_path,
        monkeypatch,
    ):
        interpbench_dir = tmp_path / "interpbench"
        additional_dir = tmp_path / "additional"
        case_dir = additional_dir / "132"
        case_dir.mkdir(parents=True)
        torch.save({}, case_dir / "ll_model_510.pth")
        with open(case_dir / "ll_model_cfg_510.pkl", "wb") as f:
            pickle.dump({}, f)
        with open(case_dir / "meta_510.json", "w") as f:
            json.dump({"task_name": "Case 132"}, f)
        with open(case_dir / "manifest.json", "w") as f:
            json.dump({"case_id": "132", "task_description": "ATB case"}, f)

        monkeypatch.setattr(
            "mi.data.interpbench.get_interpbench_dir", lambda: interpbench_dir
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )

        resolved = resolve_interpbench_case_paths("132")

        assert isinstance(resolved, InterpBenchCasePaths)
        assert resolved.case_dir == case_dir
        assert resolved.source_root == additional_dir
        assert resolved.model_path.name == "ll_model_510.pth"
        assert resolved.config_path.name == "ll_model_cfg_510.pkl"
        assert resolved.meta_path is not None
        assert resolved.meta_path.name == "meta_510.json"
        assert resolved.manifest_path is not None
        assert resolved.manifest_path.name == "manifest.json"

    def test_additional_program_collection_covers_the_curated_case_map(self):
        source_paths = {
            case_id: resolve_additional_tracrbench_program_source_path(case_id)
            for case_id in ADDITIONAL_TRACRBENCH_CASE_IDS
        }

        assert len(source_paths) == 30
        assert {path.stem for path in source_paths.values()} == set(
            ADDITIONAL_TRACRBENCH_CASE_ID_TO_TASK_NAME.values()
        )
        assert all(path.is_file() for path in source_paths.values())
        assert "has_two" in load_additional_tracrbench_program_source("138")
        assert "if x == 1" in load_additional_tracrbench_program_source("141")

    def test_additional_corrected_programs_define_the_affected_outputs(self):
        from tracr.rasp import rasp

        case_138 = load_additional_tracrbench_program("138")
        case_141 = load_additional_tracrbench_program("141")

        assert list(rasp.evaluate(case_138, [7])) == [0]
        assert list(rasp.evaluate(case_141, [1, 2, 3, 4, 8])) == [1, 1, 0, 1, 1]

    def test_summarize_additional_tracrbench_staging_uses_classes_and_program_sources(
        self,
        tmp_path,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "mi.data.interpbench.ADDITIONAL_TRACRBENCH_CASE_IDS",
            ("132", "133"),
        )
        artifacts_root = tmp_path / "artifacts"

        def _resolve_case(case_id, root):
            assert root == artifacts_root
            if case_id == "133":
                return None
            return SimpleNamespace(case_id=case_id)

        def _resolve_program(case_id):
            return tmp_path / f"{case_id}.py"

        def _load_case(case_id):
            if case_id == "133":
                raise ImportError(case_id)
            return SimpleNamespace(get_name=lambda: case_id)

        monkeypatch.setattr(
            "mi.data.interpbench._resolve_interpbench_case_paths_in_root",
            _resolve_case,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.resolve_additional_tracrbench_program_source_path",
            _resolve_program,
        )
        monkeypatch.setattr(
            "mi.data.additional_tracrbench_cases.load_additional_tracrbench_case",
            _load_case,
        )

        summary = summarize_additional_tracrbench_staging(
            artifacts_root=artifacts_root,
        )

        assert summary["source"] == "courtney_program_map"
        assert summary["artifacts_root"] == str(artifacts_root)
        assert summary["expected_case_ids"] == ["132", "133"]
        assert summary["ready_case_ids"] == ["132"]
        assert summary["missing_artifact_case_ids"] == ["133"]
        assert summary["missing_program_source_case_ids"] == []
        assert summary["missing_case_source_case_ids"] == ["133"]


class TestLoadInterpbenchMetadata:
    def test_returns_dict(self):
        metadata = load_interpbench_metadata()
        assert isinstance(metadata, dict)

    def test_contains_cases_key(self):
        metadata = load_interpbench_metadata()
        if metadata:
            assert "cases" in metadata or len(metadata) == 0


class TestGetCaseMetadata:
    def test_returns_dict(self):
        metadata = get_case_metadata("3")
        assert isinstance(metadata, dict)

    def test_nonexistent_case_returns_empty(self):
        metadata = get_case_metadata("99999")
        assert metadata == {}


class TestLoadInterpbenchTask:
    @pytest.mark.requires_data
    def test_load_case_3(self):
        task = load_interpbench_task("3", device="cpu")

        assert isinstance(task, InterpBenchTask)
        assert task.case_id == "3"

    @pytest.mark.requires_data
    def test_model_is_hooked_transformer(self):
        from transformer_lens import HookedTransformer

        task = load_interpbench_task("3", device="cpu")
        assert isinstance(task.model, HookedTransformer)

    @pytest.mark.requires_data
    def test_model_is_in_eval_mode(self):
        task = load_interpbench_task("3", device="cpu")
        assert not task.model.training

    @pytest.mark.requires_data
    def test_config_is_populated(self):
        task = load_interpbench_task("3", device="cpu")
        assert len(task.config) > 0
        assert "n_layers" in task.config
        assert "n_heads" in task.config

    def test_native_ioi_config_is_auto_circuit_ready_at_model_construction(
        self,
        tmp_path,
        monkeypatch,
    ):
        captured: dict[str, object] = {}
        case_dir = tmp_path / "ioi"
        case_dir.mkdir()
        config_path = case_dir / "ll_model_cfg.pkl"
        model_path = case_dir / "ll_model.pt"
        with open(config_path, "wb") as f:
            pickle.dump(
                {
                    "n_layers": 1,
                    "n_heads": 1,
                    "use_hook_mlp_in": False,
                    "use_attn_result": False,
                    "use_split_qkv_input": False,
                },
                f,
            )
        model_path.write_bytes(b"")

        paths = InterpBenchCasePaths(
            case_id="ioi",
            source_root=tmp_path,
            case_dir=case_dir,
            model_path=model_path,
            config_path=config_path,
            meta_path=None,
            manifest_path=None,
        )

        class FakeModel:
            def __init__(self, cfg):
                self.cfg = cfg
                self.training = True

            def load_state_dict(self, state_dict):
                self.state_dict = state_dict

            def to(self, device, print_details=False):
                del print_details
                self.device = device
                return self

            def eval(self):
                self.training = False
                return self

        def fake_from_dict(config_dict):
            captured["config_dict"] = dict(config_dict)
            return SimpleNamespace(**config_dict)

        monkeypatch.setattr(
            interpbench_module,
            "resolve_interpbench_case_paths",
            lambda case_id: paths,
        )
        monkeypatch.setattr(
            interpbench_module, "_load_state_dict", lambda *args, **kwargs: {}
        )
        monkeypatch.setattr(
            interpbench_module.HookedTransformerConfig,
            "from_dict",
            staticmethod(fake_from_dict),
        )
        monkeypatch.setattr(interpbench_module, "HookedTransformer", FakeModel)

        task = load_interpbench_task("ioi", device="cpu")

        assert task.model.cfg.use_hook_mlp_in is True
        assert task.model.cfg.use_attn_result is True
        assert task.model.cfg.use_split_qkv_input is True
        assert captured["config_dict"]["use_hook_mlp_in"] is True
        assert captured["config_dict"]["use_attn_result"] is True
        assert captured["config_dict"]["use_split_qkv_input"] is True

    def test_invalid_case_raises_error(self):
        with pytest.raises(FileNotFoundError):
            load_interpbench_task("99999", device="cpu")

    @pytest.mark.requires_data
    def test_task_type_is_valid(self):
        task = load_interpbench_task("3", device="cpu")
        assert task.task_type in ["classification", "regression"]

    def test_device_argument_overrides_saved_config_device(self, tmp_path, monkeypatch):
        case_dir = tmp_path / "3"
        case_dir.mkdir(parents=True)
        torch.save({}, case_dir / "ll_model.pth")
        with open(case_dir / "ll_model_cfg.pkl", "wb") as f:
            pickle.dump(
                {
                    "device": "cuda",
                    "n_layers": 1,
                    "n_heads": 1,
                    "use_qk_norm": True,
                },
                f,
            )
        with open(case_dir / "meta.json", "w") as f:
            json.dump({}, f)

        captured = {}

        class FakeConfig:
            def __init__(self, payload):
                self.payload = payload

        class FakeModel:
            def __init__(self, config):
                captured["config_device"] = config.payload["device"]
                self.training = False
                self.cfg = type("Cfg", (), {})()

            def load_state_dict(self, state_dict):
                captured["state_dict"] = state_dict

            def to(self, device, print_details=True):
                captured["model_device"] = device
                captured["print_details"] = print_details
                return self

            def eval(self):
                captured["eval_called"] = True
                self.training = False
                return self

        monkeypatch.setattr("mi.data.interpbench.get_interpbench_dir", lambda: tmp_path)
        monkeypatch.setattr(
            "mi.data.interpbench.HookedTransformerConfig.from_dict",
            lambda payload: (
                captured.__setitem__("config_payload", dict(payload))
                or FakeConfig(payload)
            ),
        )
        monkeypatch.setattr("mi.data.interpbench.HookedTransformer", FakeModel)
        monkeypatch.setattr("mi.data.interpbench.get_case_metadata", lambda case_id: {})
        monkeypatch.setattr(
            "mi.data.interpbench.torch.load",
            lambda path, map_location=None, weights_only=None: (
                captured.__setitem__("weights_only", weights_only) or {}
            ),
        )

        task = load_interpbench_task("3", device="cpu")

        assert task.case_id == "3"
        assert captured["config_device"] == "cpu"
        assert captured["model_device"] == "cpu"
        assert captured["print_details"] is False
        assert captured["eval_called"] is True
        assert captured["weights_only"] is True
        assert "use_qk_norm" not in captured["config_payload"]

    def test_loads_staged_additional_tracrbench_case(self, tmp_path, monkeypatch):
        additional_dir = tmp_path / "additional"
        case_dir = additional_dir / "132"
        case_dir.mkdir(parents=True)
        torch.save({}, case_dir / "ll_model_510.pth")
        with open(case_dir / "ll_model_cfg_510.pkl", "wb") as f:
            pickle.dump(
                {
                    "device": "cuda",
                    "n_layers": 1,
                    "n_heads": 1,
                    "use_qk_norm": True,
                },
                f,
            )
        with open(case_dir / "meta_510.json", "w") as f:
            json.dump({"task_name": "ATB task"}, f)
        with open(case_dir / "manifest.json", "w") as f:
            json.dump({"case_id": "132", "task_description": "ATB manifest task"}, f)

        captured = {}

        class FakeConfig:
            def __init__(self, payload):
                self.payload = payload

        class FakeModel:
            def __init__(self, config):
                captured["config_device"] = config.payload["device"]
                self.training = False
                self.cfg = type("Cfg", (), {})()

            def load_state_dict(self, state_dict):
                captured["state_dict"] = state_dict

            def to(self, device, print_details=False):
                del print_details
                captured["model_device"] = device
                return self

            def eval(self):
                captured["eval_called"] = True
                self.training = False
                return self

        monkeypatch.setattr(
            "mi.data.interpbench.get_additional_tracrbench_dir",
            lambda: additional_dir,
        )
        monkeypatch.setattr(
            "mi.data.interpbench.get_interpbench_dir",
            lambda: tmp_path / "interpbench",
        )
        monkeypatch.setattr(
            "mi.data.interpbench.HookedTransformerConfig.from_dict",
            lambda payload: (
                captured.__setitem__("config_payload", dict(payload))
                or FakeConfig(payload)
            ),
        )
        monkeypatch.setattr("mi.data.interpbench.HookedTransformer", FakeModel)
        monkeypatch.setattr(
            "mi.data.interpbench.torch.load",
            lambda path, map_location=None, weights_only=None: (
                captured.__setitem__("loaded_path", str(path)) or {}
            ),
        )

        task = load_interpbench_task("132", device="cpu")

        assert task.case_id == "132"
        assert task.task_description == "ATB manifest task"
        assert captured["config_device"] == "cpu"
        assert captured["model_device"] == "cpu"
        assert captured["eval_called"] is True
        assert captured["loaded_path"].endswith("ll_model_510.pth")
        assert "use_qk_norm" not in captured["config_payload"]


class TestInterpbenchModelProperties:
    @pytest.mark.requires_data
    def test_model_forward_pass(self):
        import torch

        task = load_interpbench_task("3", device="cpu")
        model = task.model

        batch_size = 2
        seq_len = task.config.get("n_ctx", 5)
        vocab_size = task.config.get("d_vocab", 6)

        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        output = model(x)

        assert output is not None
        assert output.shape[0] == batch_size
        assert output.shape[1] == seq_len

    @pytest.mark.requires_data
    def test_model_run_with_cache(self):
        import torch

        task = load_interpbench_task("3", device="cpu")
        model = task.model

        batch_size = 2
        seq_len = task.config.get("n_ctx", 5)
        vocab_size = task.config.get("d_vocab", 6)

        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        output, cache = model.run_with_cache(x)

        assert cache is not None
        assert len(cache) > 0
