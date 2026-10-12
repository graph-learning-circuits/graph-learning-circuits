# Can Graph Learning Learn Circuits?

Code and results for *Can Graph Learning Learn Circuits?* ([arXiv:2608.08536](https://arxiv.org/abs/2608.08536)).
The paper compares 46 configurations of Graph Circuit Learning (GCL) with EAP, EAP-IG, ACDC, PGExplainer, and Subnetwork Probing.
The cases come from InterpBench and from additional models derived from TracrBench, which this repository calls AdditionalTracrBench.
Grouped 5-fold cross-validation uses 25 cases, and the test set has 16 held-out cases.

## Results

[`results/heldout.json`](results/heldout.json) contains the held-out results reported in the paper and the settings selected on validation data.
After [setup](#setup), generate the table rows and figure data with:

```bash
PYTHONPATH=src python -m scripts.export_log_tables \
  --results results/heldout.json --output results/tables
```

For edge ROC curves over all circuits, pass a file of the same form whose summaries come from evaluations made with `--edge-roc all-circuits`, as described in [`scripts/README.md`](scripts/README.md#circuit-evaluation).

## Setup

Run the experiments on Linux with an NVIDIA GPU:

```bash
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive
conda env create -f environment.yml
conda activate mi
python -m pip install torch_scatter==2.1.2+pt25cu124 torch_sparse==0.6.18+pt25cu124 \
  -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
python -m pip install --no-deps --require-hashes \
  --target "$CONDA_PREFIX/interpbench-overlay" \
  -r requirements/official-interpbench-runtime-overlay.txt
export PYTHONPATH="$PWD/src:$CONDA_PREFIX/interpbench-overlay:$PWD/submodules/acdc:$PWD/submodules/auto-circuit:$PWD/submodules/iit:$PWD/submodules/mib/EAP-IG/src:$PWD/submodules/mib:$PWD/submodules/interpbench:$PWD/submodules/tracr:$PWD"
```

The second `pip install` command installs the TorchTyping and Typeguard versions required by the InterpBench baseline scripts.
These scripts need one visible CUDA device.
The Git submodules pin InterpBench, MIB, and the other upstream code to the revisions used in the paper.

Set these environment variables to choose where experiments read and write files:

| Variable | Contents |
|---|---|
| `MI_DATA_ROOT` | Benchmark models and inputs. |
| `MI_RESULT_ROOT` | Completed results and checkpoints. |
| `MI_OUTPUT_ROOT` | Working outputs. |
| `MI_CACHE_ROOT` | Feature caches. |
| `HF_HOME` | Hugging Face cache. |
| `TMPDIR` | Temporary files. |

[`scripts/README.md`](scripts/README.md) lists the commands for data preparation, training, and evaluation.

## Development

```bash
python -m pytest
uvx ruff check --select E9,F,I src scripts config tests
uvx ruff format src scripts config tests
uv tool run radon cc src scripts config -s
uv tool run radon mi src scripts config -s
```

To include the tests that read benchmark data from `MI_DATA_ROOT`, run `CUDA_VISIBLE_DEVICES=0 python -m pytest -m ""`.
The GPU tests need two visible GPUs and run with `python -m pytest tests/mi/graphs tests/mi/importance -m gpu`.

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
