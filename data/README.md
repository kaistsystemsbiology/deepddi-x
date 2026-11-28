# Local data preparation

## Obtain the source files

- DrugBank 5.1.13 (XML export dated 2025-01-02): https://portal.drugbank.com/releases/5-1-13 . Place the licensed full XML at `data/drugbank/full_database_5113.xml`.
- DDInter: https://ddinter.scbdd.com/ . Place the eight source CSV files (A, B, D, H, L, P, R, V) in `data/ddinter/`. The parser expects `DDInterID_A`, `Drug_A`, `DDInterID_B`, `Drug_B`, and `Level` columns. Use the same original snapshot as the study for a numerical reproduction; its release identifier was not independently verified.

Obtain access and comply with the providers' terms. The repository contains neither source databases, database-derived files, review decisions nor trained weights. Access to the historical snapshots may be restricted; the code cannot supply the necessary permissions or files.

## Prepare the paper dataset

From the repository root:

```bash
python prepare_data.py --validate-paper-counts
```

On first execution, `LOCAL_REVIEW_REQUIRED` and exit code 2 are expected. Review the locally generated `label_ontology.tsv`, `type_semantics.json`, `report.json`, `events.tsv.gz`, `all_unresolved.tsv.gz`, and `accepted_review_records.tsv.gz` under `runs/main_local_inputs/rebuild/`. Verify the templates, directionality, flagged accepted records and excluded unresolved records. The approval command records acceptance of the generated inventory and flagged accepted events, and exclusion of held or unresolved records. It does not perform the review or resolve discrepancies. If that policy is not appropriate for the reviewed records, stop before training.

After completing and agreeing with the review, run:

```bash
python prepare_data.py --approve-reviewed --reviewer YOUR_IDENTIFIER --validate-paper-counts
```

Enter `REVIEWED` only after actually completing the review. Subsequent runs can reuse the existing local decision without `--approve-reviewed`. An existing matching decision can also be supplied with `--review-decisions`; for an independently regenerated source with an existing reviewed reconstruction, use both `--reviewed-rebuild PATH` and `--review-decisions PATH`.

The paper count check expects 210 interaction types, 1,185,597 unordered drug pairs, 2,643 approved small-molecule reference structures, and 50 PCA components. `PREPARATION_COMPLETE` indicates completion. Matching totals alone do not establish identical review decisions or data; independent reconstruction may differ. To prepare a different research dataset, omit the paper count check and use a separate `--root` directory.

## Train and predict

The default training budget is 60 epochs with early stopping for each of seeds 42, 43 and 44. The same model, data split, loss functions, calibration and inference procedures are used on CPU and CUDA. `--epochs` below 60 is intended for software testing, not paper reproduction. `--threads` sets the CPU thread budget (1–8 for training and evaluation; default 2). Full CPU training can be substantially slower than GPU training. Adequate RAM and local disk space are required in either mode.

The final ensemble metrics are written to `runs/main/finalization/ensembles/mlp_separate_joint_softmax/test_metrics.json` and the locally trained inference bundle to `runs/main/final_model_bundle/`. `ddi_input.txt` illustrates the required SMILES columns, with optional names. Prediction writes `predictions.json`, `interaction_types.tsv`, and `severity.tsv` to a new output directory. The example is illustrative, not clinical guidance. Keep all source and generated data private in accordance with applicable terms. Do not commit `runs/`, review records, model bundles or prediction outputs.
