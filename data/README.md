# Data preparation

## Data sources

- [DrugBank 5.1.13](https://portal.drugbank.com/releases/5-1-13) (2025-01-02): place `full_database_5113.xml` in `data/drugbank/`.
- [DDInter](https://ddinter.scbdd.com/): place the eight original CSV files (A, B, D, H, L, P, R, V) in `data/ddinter/` without modifying their column headers. The release identifier of the study snapshot was not independently verified.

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
