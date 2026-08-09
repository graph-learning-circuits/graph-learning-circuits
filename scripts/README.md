# Scripts

Use these commands to set up dependencies, prepare data, run experiments, evaluate results, and test the code.

## Main commands

- `conda env create -f environment.yml`: Create the Python environment.
- `conda activate mi`: Activate the Python environment.
- `python scripts/fetch_submodules.py`: Fetch pinned dependencies when using a source archive instead of a Git checkout.
- `source scripts/cluster_env.sh`: Set the data, output, cache, scratch, and Python paths for a cluster shell.
- `python -u scripts/line_graph/stage_additional_tracrbench_artifacts.py`: Copy the bundled AdditionalTracrBench artifacts into the data root.
- `python -u scripts/line_graph/validate_additional_tracrbench_reconstruction.py`: Validate the staged AdditionalTracrBench cases and write their validation manifest.
- `python -u scripts/line_graph/preflight_line_graph_feature_bank.py --help`: Check an optional stored feature bank without computing features.
- `python -u scripts/line_graph/orchestrate_interpbench_feature_bank.py --help`: Build an optional stored feature bank across benchmark cases.
- `python -u scripts/line_graph/run_log_workflow.py hpo --help`: Preview or run the hyperparameter search.
- `python -u scripts/line_graph/run_log_workflow.py post-hpo --help`: Retrain selected configurations and evaluate held-out cases.
- `python -u scripts/line_graph/aggregate_log_post_hpo.py --help`: Manually combine held-out results when they were not collected by the post-HPO workflow.
- `python -u scripts/line_graph/train_inductive_line_graph.py --help`: Train one graph learner configuration.
- `python -u scripts/line_graph/evaluate_log_interpbench_checkpoint.py --help`: Evaluate one trained checkpoint on InterpBench.
- `python -u scripts/line_graph/compare_inductive_line_graph.py --help`: Compare graph learner backends on one cached feature bank.
- `python -u scripts/line_graph/run_interpbench_runtime_comparison.py --help`: Compare inference runtime with the InterpBench baselines.
- `python -u scripts/line_graph/evaluate_mib_line_graph_task.py --help`: Evaluate trained checkpoints on one MIB task.
- `python -u scripts/line_graph/run_pg_explainer.py --help`: Fit and evaluate PGExplainer for one target.
- `python -u scripts/inspect_structural_split.py --help`: Print the structural data split without running training.
- `python -u scripts/run_pytest.py tests/`: Run the test suite.
