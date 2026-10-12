from types import SimpleNamespace

import pytest

import mi.evaluation.interpbench_behavior as behavior


def test_case_runtime_passes_the_reviewed_sampling_contract(monkeypatch) -> None:
    observed: dict[str, object] = {}

    def build_splits(_task, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(actual_examples_per_split=99)

    monkeypatch.setattr(
        behavior,
        "load_interpbench_task",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        behavior,
        "build_interpbench_behavior_splits",
        build_splits,
    )

    with pytest.raises(ValueError, match="provided 99"):
        behavior.load_case_runtime(
            case_id="2",
            device="cuda:0",
            examples_per_split=100,
            batch_size=32,
        )

    assert observed == {
        "examples_per_split": 100,
        "batch_size": 32,
        "clean_seed": 52,
        "corrupt_seed": 53,
        "sample_offset": 0,
        "unique_data": False,
        "device": "cuda:0",
    }
