# Data preparation

## Data sources

- [DrugBank 5.1.13](https://portal.drugbank.com/releases/5-1-13) (2025-01-02): obtain the XML file through academic data access and place `full_database_5113.xml` in `data/drugbank/`.
- [DDInter version 1.0](https://ddinter.scbdd.com/download/): place the eight original CSV files (A, B, D, H, L, P, R, V) in `data/ddinter/` without modifying their column headers.

## Preparation

Run from the repository root:

```bash
python prepare_data.py --validate-paper-counts
```

When `LOCAL_REVIEW_REQUIRED` appears, review the generated ontology, semantic rules, report, accepted events and unresolved records in `runs/main_local_inputs/rebuild/`. Verify interaction types and directionality, including flagged accepted records and excluded unresolved records.

After completing and agreeing with the review, run:

```bash
python prepare_data.py --approve-reviewed --reviewer YOUR_IDENTIFIER --validate-paper-counts
```

Enter `REVIEWED` to confirm the completed review.

The study dataset contains 210 interaction types, 1,185,597 unordered drug pairs, 2,643 approved small-molecule reference structures and 50 PCA components. `PREPARATION_COMPLETE` indicates successful preparation. Numerical reproduction requires matching source data and review decisions.

## Training and prediction

Follow the root README. The default training protocol uses seeds 42, 43 and 44 with up to 60 epochs and early stopping.

Trained models are saved in `runs/main/final_model_bundle/`. Prediction results are written to the specified output directory.

## Synthetic example

`data/public/` contains a synthetic DrugBank-format XML (100 records), eight synthetic DDInter-format CSV files, and example prediction inputs. These are fabricated test data, not source database records or clinical annotations. They do not reproduce the paper's results.

```bash
python prepare_data.py --xml data/public/drugbank_toy.xml --ddinter data/public/ddinter --root runs/toy
```

After `LOCAL_REVIEW_REQUIRED`, inspect the generated files as above. Rerun with the following command and enter `REVIEWED` after completing the review.

```bash
python prepare_data.py --xml data/public/drugbank_toy.xml --ddinter data/public/ddinter --root runs/toy --approve-reviewed --reviewer YOUR_IDENTIFIER
python train_deepddix.py --root runs/toy --device cpu --epochs 2
python run_deepddix.py --device cpu --bundle runs/toy/final_model_bundle -i data/public/toy_pairs.txt -o runs/toy_prediction
```

Use separate run directories and omit `--validate-paper-counts` for synthetic data.
