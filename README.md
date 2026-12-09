# DeepDDI-X

DeepDDI-X predicts 210 drug–drug interaction types and three severity grades from molecular structures.

This repository provides the data preparation, feature construction, training, calibration, evaluation, and prediction workflow for DeepDDI-X.

## Environment

```bash
conda env create -f environment.yml
conda activate deepddix
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU-only use on Linux, install PyTorch from `https://download.pytorch.org/whl/cpu` instead and train with `--device cpu` (omit `--gpu`).

## Data

DrugBank version 5.1.13 and DDInter version 1.0 are required for data preparation. Obtain DrugBank through academic data access and DDInter from its original provider under the applicable licenses. Follow the instructions in [data/README.md](data/README.md).

Source datasets and pretrained model weights are not distributed. Model weights and fitted molecular representations are generated locally.

A [synthetic example](data/README.md#synthetic-example) is provided for software testing without the source databases.

## Example

Complete the data preparation and review steps in [data/README.md](data/README.md) before training.

```bash
python train_deepddix.py --device cuda --gpu 0
python run_deepddix.py --device cpu -i ddi_input.txt -o output
```

The input file is a tab- or comma-separated table with `smiles_a` and `smiles_b` columns. The optional `name_a` and `name_b` columns specify drug names for the predicted interaction descriptions. Use a new output directory for each prediction run.

Training creates the model used for prediction. CPU and GPU use the same model and protocol.

Interaction type numbers in the manuscript and supplementary datasets range from 1 to 210, corresponding to the model output indices from 0 to 209, respectively.
