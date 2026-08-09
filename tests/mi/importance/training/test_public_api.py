import mi.importance.training as training


def test_package_exports_maintained_line_graph_surface():
    assert training.LineGraphTrainer is not None
    assert training.LineGraphTrainerConfig is not None
    assert training.LineGraphTrainResult is not None
    assert training.build_line_graph_backend is not None
    assert training.create_line_graph_trainer is not None
    assert training.selection_metric_direction is not None


def test_package_does_not_export_retired_mask_trainers():
    assert not hasattr(training, "UnifiedGNNTrainer")
    assert not hasattr(training, "UnifiedGNNTrainerConfig")
    assert not hasattr(training, "MIBTrainingConfig")
    assert not hasattr(training, "train_with_mib_loss")
    assert not hasattr(training, "train_with_warmstart")
