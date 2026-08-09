# mi

The package the experiments import.
Where a method has an official implementation, this code calls it through a thin wrapper.
The repo-local code is the caching, feature lifting, batching, training, and evaluation around those calls.

| Package | Contents |
|---|---|
| [`data/`](data/) | Benchmark task loading, the cached feature store, the train and held-out split |
| [`graphs/`](graphs/) | Building a PyTorch Geometric graph from a patchable transformer, and the three graph transformations |
| [`importance/`](importance/) | The graph learner: what is selectable, the backends, training, promotion |
| [`evaluation/`](evaluation/) | The boundary to the official evaluators and the baseline circuit-discovery methods |
| [`cluster/`](cluster/) | The cluster profile format and SLURM submission helpers |
| [`utils/`](utils/) | Path resolution, memory and runtime profiling, progress logging |
