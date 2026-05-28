# Tokenization R-D-C Experiments

Python implementation of a rate-distortion-complexity tokenizer comparison pipeline.

## Contents

- `src/toklab/`: experiment package
- `scripts/`: shell and Slurm entry points
- `pyproject.toml`: package metadata
- `requirements.txt`: Python dependencies

## Package Modules

- `prepare_data.py`: dataset materialization
- `tokenizers.py`: tokenizer builders and wrappers
- `compute_metrics.py`: tokenization metric computation
- `encode_dataset.py`: encoded dataset creation
- `train_lm.py`: language-model training
- `evaluate_lm.py`: language-model evaluation
- `measure_throughput.py`: throughput measurement
- `fano_mine.py`: mutual-information diagnostic
- `plot_results.py`: figure generation
- `make_tables.py`: table generation
