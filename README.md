# DeepDDI-X

DeepDDI-X predicts 210 drug–drug interaction types and three severity grades from molecular structures.

## Environment

```bash
conda env create -f environment.yml
conda activate deepddix
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU-only use on Linux, install PyTorch from `https://download.pytorch.org/whl/cpu` instead and train with `--device cpu` (omit `--gpu`).

## Data

DrugBank and DDInter data are subject to their respective licenses. We do not redistribute these datasets. Please obtain the data from their original sources and follow the instructions in [data/README.md](data/README.md).

## Example

```bash
python prepare_data.py --validate-paper-counts
python train_deepddix.py --device cuda --gpu 0
python run_deepddix.py --device cpu -i ddi_input.txt -o output
```

Training creates the model used for prediction. CPU and GPU use the same model and protocol.
