# DeepDDI-X

DeepDDI-X predicts 210 drug–drug interaction types and three severity grades from molecular structures.

## Installation (Linux)

```bash
conda env create -f environment.yml
conda activate deepddix
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU-only use on Linux, install PyTorch from `https://download.pytorch.org/whl/cpu` instead and train with `--device cpu` (omit `--gpu`).

## Data

Obtain DrugBank 5.1.13 and the eight DDInter CSV files as described in [data/README.md](data/README.md). Complete the local semantic review before training. Source data, derived data and pretrained weights are not distributed.

## Example

```bash
python prepare_data.py --validate-paper-counts
python train_deepddix.py --device cuda --gpu 0
python run_deepddix.py --device cpu -i ddi_input.txt -o output
```

Training creates the model used for prediction. CPU and GPU use the same model and protocol.
