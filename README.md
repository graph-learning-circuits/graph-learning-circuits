# Can Graph Learning Learn Circuits?

This is the official repository for the paper *Can Graph Learning Learn Circuits?* ([arXiv:2608.08536](https://arxiv.org/abs/2608.08536)).

## Contents

- [`src/mi/`](src/mi/) contains data loading, graph construction, model backends, training, and evaluation code.
- [`scripts/`](scripts/) contains commands for setup, experiments, evaluation, and tests.
- [`scripts/line_graph/`](scripts/line_graph/) contains feature-store, training, and evaluation commands.
- [`config/`](config/) contains experiment, cluster, and data-split configuration files.
- [`data/`](data/) contains the bundled AdditionalTracrBench case artifacts.
- [`tests/`](tests/) contains the test suite.
- [`submodules/`](submodules/) contains pinned external research repositories.

## Installation

```bash
git submodule update --init --recursive  # a git checkout
python scripts/fetch_submodules.py       # an extracted archive
```

```bash
conda env create -f environment.yml
conda activate mi
```

```bash
pip install torch_scatter==2.1.2+pt25cu124 torch_sparse==0.6.18+pt25cu124 \
  -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
```

## Storage

Set these environment variables before running:

| Variable | Purpose |
|---|---|
| `MI_DATA_ROOT` | Input data and cached features |
| `MI_OUTPUT_ROOT` | Checkpoints, metrics, and results |
| `MI_CACHE_ROOT` | Downloaded models and datasets |
| `MI_SCRATCH_ROOT` | Temporary files and compiler caches |

## Reproducing the reported results

Full reproduction runs on a SLURM cluster in four steps.
Copy and configure `config/cluster_profile.example.json`, then pass it to the cluster commands with `--cluster-profile`.

**1. Build the feature store.**
Check cached feature coverage, then build the missing features.

```bash
python -u scripts/line_graph/preflight_line_graph_feature_bank.py --help
python -u scripts/line_graph/orchestrate_interpbench_feature_bank.py --help
```

**2. Run the hyperparameter search.**
Search the development cases for the configurations to retrain.

```bash
python -u scripts/line_graph/run_log_workflow.py hpo \
  --cluster-profile <cluster-profile.json> \
  --run-id <run-id> \
  --concurrency <max-parallel-tasks>
```

Without `--submit`, this command prints the jobs without submitting them.

**3. Retrain and evaluate.**
Retrain the selected configurations with five seeds and evaluate them on 16 held-out cases.

```bash
python -u scripts/line_graph/run_log_workflow.py post-hpo \
  --hpo-completion <path-written-by-step-2> \
  --cluster-profile <cluster-profile.json> \
  --output-root <where-results-go>
```

**4. Collect results.**
Collect the five-seed results into one summary.

```bash
python -u scripts/line_graph/aggregate_log_post_hpo.py --help
```

## Citation

Please cite the accompanying paper:

```bibtex
@misc{10.48550/arXiv.2608.08536,
      title={Can Graph Learning Learn Circuits?}, 
      author={Chester Tan and Moritz Lampert and Courtney Maynard and Ankit Ramakrishnan and Tina Eliassi-Rad and Ingo Scholtes},
      year={2026},
      eprint={2608.08536},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.08536}, 
}
```
