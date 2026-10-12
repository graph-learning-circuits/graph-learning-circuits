# Reproducing the experiments

Run these commands after [setup](../README.md#setup).
Each training and evaluation command handles one configuration, method, case, or seed, so many of them can run as one job array.
The [study manifest](../config/studies.json) lists the 46 GCL configurations and their hyperparameter grids.
The [split record](../config/splits/split_b/record.json) lists the cross-validation folds and the held-out test cases.

## Data

```bash
huggingface-cli download cybershiptrooper/InterpBench \
  --revision a1242a84f8a4d07d1be9a8f5ec710415198016b2 \
  --include '[0-9]*/ll_model.pth' '[0-9]*/ll_model_cfg.pkl' \
  --local-dir "$MI_DATA_ROOT/interpbench"
python -m scripts.stage_additional_tracrbench
python -m scripts.preflight_additional_tracrbench
python -m scripts.inspect_structural_split --split split_b
```

The AdditionalTracrBench models are included in [`data/additional_tracrbench/`](../data/additional_tracrbench/), and the second command copies them to `MI_DATA_ROOT`.

## GCL

Set `CONFIGURATION` to a GCL configuration name from the study manifest.
List its 18 hyperparameter settings, then set `SETTING_INDEX` to each printed index and run:

```bash
python -c 'import sys; from config.study import load_study_manifest; m = load_study_manifest(hpo_profile="screening"); print(*m.selected_config_indices(m.arm(sys.argv[1]).grid))' "$CONFIGURATION"
python -m scripts.hpo_candidate_worker --split split_b --hpo-profile screening \
  --study-arm-name "$CONFIGURATION" --config-idx "$SETTING_INDEX"
```

Each setting trains on the five grouped cross-validation folds for 1,000 steps and is evaluated on validation data every 100 steps.
`hpo_candidate_worker` selects the training duration, raw or absolute scores, and top-k or backward greedy sampling with the highest validation AUROC.
The validation AUROC gives equal weight to each group of related cases.
`hpo_candidate_worker` only considers steps up to the first point where validation AUROC has not improved for five evaluations in a row.
To run the folds as separate tasks, add `--fold-index "$FOLD"`, then combine the five outputs with `--merge`.

Collect the outputs of all settings under `HPO_RESULTS`.
Then select the settings and train each selected configuration with seeds 0 through 4.
The last command combines the training outputs collected under `TRAINING_RESULTS`:

```bash
PLAN="$MI_RESULT_ROOT/gcl/post_hpo_plan.json"
python -m scripts.post_hpo_plan --split split_b --hpo-profile screening \
  --results-root "$HPO_RESULTS" --output "$PLAN"
python -m scripts.post_hpo_worker --split split_b \
  --plan "$PLAN" --arm "$CONFIGURATION" --seed "$SEED"
python -m scripts.aggregate_post_hpo --split split_b \
  --results-root "$TRAINING_RESULTS" --plans "$PLAN" \
  --output "$MI_RESULT_ROOT/post_hpo_results.json"
```

For each configuration, `post_hpo_plan` selects the hyperparameter setting with the highest validation AUROC.
`post_hpo_worker` trains the selected setting for the selected duration and evaluates it on the 16 held-out cases.
To evaluate a saved checkpoint again, keep its `result.json` in the same directory and run:

```bash
python -m scripts.evaluate_interpbench_checkpoint --split split_b \
  --checkpoint "$CHECKPOINT" --method-id "$CONFIGURATION" --seed "$SEED" \
  --output-dir "$EVALUATIONS"
```

## Baselines

```bash
python -m scripts.run_baselines run --split split_b \
  --method "$METHOD" --case-id "$CASE" --seed "$SEED"
```

`METHOD` is `eap`, `eap_ig`, `acdc`, `subnetwork_probing_edgewise`, or `subnetwork_probing_nodewise`.
Use seed 1234 for EAP and EAP-IG, and seeds 0 through 4 for Subnetwork Probing.
For ACDC, run `r` from 0 through 4 with `SEED=r` and `--runner-seed 1234 --clean-data-seed $((42 + 2*r)) --corrupted-data-seed $((43 + 2*r))`.
ACDC runs the 16 thresholds and Subnetwork Probing runs the 16 regularization strengths from the InterpBench release.
To run the Subnetwork Probing regularization strengths as separate tasks, use `run-setting --setting-index "$SETTING"`, then `merge-settings`.
Each run writes its outputs to `MI_RESULT_ROOT/METHOD/CASE/sSEED`.

PGExplainer trains one model per case for a fixed number of epochs:

```bash
python -m scripts.run_pg_explainer plan-hpo --split split_b --output "$PG_PLAN"
python -m scripts.run_pg_explainer fit-many --split split_b --study hpo \
  --plan "$PG_PLAN" --case-id "$CASE" --output-dir "$MI_RESULT_ROOT"
python -m scripts.run_pg_explainer aggregate-hpo --split split_b \
  --plan "$PG_PLAN" --results-root "$PG_RESULTS" --output "$PG_SELECTION"
python -m scripts.run_pg_explainer fit-many --split split_b --study heldout \
  --plan "$PG_PLAN" --selection "$PG_SELECTION" --case-id "$CASE" \
  --output-dir "$MI_RESULT_ROOT"
python -m scripts.run_pg_explainer aggregate-heldout --split split_b \
  --plan "$PG_PLAN" --selection "$PG_SELECTION" --results-root "$PG_RESULTS" \
  --output "$MI_RESULT_ROOT/pg_heldout.json"
```

Run the `--study hpo` fits on the cross-validation cases in `PG_PLAN` and the `--study heldout` fits on its held-out cases.
`aggregate-hpo` selects the training settings, raw or absolute scores, and top-k or backward greedy sampling with the highest grouped validation AUROC.

## Circuit evaluation

Evaluate a saved score file that contains `case_id`, `ordered_edge_identities`, and `scores`:

```bash
python -m scripts.evaluate_interpbench_secondary_metrics --scores "$SCORES" \
  --method-id "$METHOD" --seed "$SEED" --semantics "$SEMANTICS" \
  --sampler "$SAMPLER" --score-transform "$SCORE_TRANSFORM" \
  --output "$EVALUATIONS/$SCORE_TRANSFORM/$SAMPLER/$METHOD/$CASE/s$SEED/evaluation.json"
```

Set `SEMANTICS` to `signed_attribution` for EAP and EAP-IG, and to `keep_logit` for GCL and PGExplainer.
Set `SCORE_TRANSFORM` to `identity` or `absolute` and `SAMPLER` to `top_k` or `greedy`.
Add `--split validation` to evaluate on the validation examples instead of the test examples.
`evaluate_interpbench_secondary_metrics` also selects the largest circuit with at most as many edges as the ground-truth circuit, counted after InterpBench's head-promotion rule.

Subnetwork Probing and ACDC have their own evaluation scripts:

```bash
python -m scripts.evaluate_interpbench_sp \
  --native-root "$BASELINE_RESULTS/$METHOD/$CASE/s$SEED" \
  --sampler "$SAMPLER" --output "$EVALUATIONS"
python -m scripts.evaluate_interpbench_acdc \
  --native-root "$BASELINE_RESULTS/acdc/$CASE/s$SEED" \
  --output "$EVALUATIONS/native_circuit/acdc/$CASE/s$SEED"
```

`evaluate_interpbench_sp` selects the regularization strength with the lowest validation CMD minus CPR, separately for raw and absolute scores and for each sampling method.
It then uses that strength at every test sparsity level and at the size of the ground-truth circuit.
For each sparsity level, `evaluate_interpbench_acdc` selects the ACDC circuit with the best validation faithfulness among the circuits within that level's edge limit.
It selects the circuit for the ground-truth size in the same way, with the number of ground-truth edges as the edge limit.

Add `--edge-roc all-circuits` to these three scripts to build the edge ROC curve from all circuits instead of the circuits at the ten sparsity levels.
For GCL, PGExplainer, EAP, and EAP-IG, the curve uses the circuits above every score threshold.
EAP and EAP-IG edges are ranked by absolute score.
CMD and CPR then use top-k sampling on the inclusion probabilities of GCL and PGExplainer, and on the absolute EAP and EAP-IG scores for CMD and the signed scores for CPR.
For ACDC and Subnetwork Probing, the curve uses the 16 circuits of the sweep.
Subnetwork Probing then uses raw scores with top-k sampling.
For ACDC, CMD and CPR use the full model at sparsity level 1 and the empty circuit at each level that no circuit fits.
The precision and recall at the size of the ground-truth circuit then use the largest of these circuits with at most as many edges as the ground-truth circuit.

## Summaries

```bash
python -m scripts.summarize_evaluations \
  --results-root "$EVALUATIONS/$SCORE_TRANSFORM/$SAMPLER/$METHOD" \
  --seeds 0 1 2 3 4 --output "$SUMMARY"
python -m scripts.export_log_tables \
  --summaries "$RAW_TOP_K_SUMMARY" "$RAW_GREEDY_SUMMARY" \
    "$ABSOLUTE_TOP_K_SUMMARY" "$ABSOLUTE_GREEDY_SUMMARY" "$ACDC_SUMMARY" \
  --validation "$(dirname "$PLAN")/validation_observations.json" \
    "$(dirname "$PG_SELECTION")/validation_observations.json" "$VALIDATION_ROOT" \
  --output "$TABLES"
```

Use `--seeds 1234` for EAP and EAP-IG, and `--results-root "$EVALUATIONS/native_circuit/acdc"` for ACDC.
`summarize_evaluations` requires results for every test case and seed.
It also reports the precision and recall at each sparsity level and at the size of the ground-truth circuit.
For evaluations made with `--edge-roc all-circuits`, it reports them only at the size of the ground-truth circuit.
`export_log_tables` reports one choice of raw or absolute scores and top-k or backward greedy sampling for each method except ACDC, chosen on validation data.
It uses the choices from hyperparameter search for GCL and PGExplainer, and the lowest validation CMD minus CPR for EAP, EAP-IG, and Subnetwork Probing.
Pass all four summaries for each method except ACDC, and one summary for ACDC.
Put the Subnetwork Probing `selection.json` files under `VALIDATION_ROOT/SCORE_TRANSFORM/SAMPLER/METHOD/CASE/sSEED/`.
`--summaries` also accepts the output files of `aggregate_post_hpo` and `run_pg_explainer aggregate-heldout`.
For evaluations made with `--edge-roc all-circuits`, pass the summaries to `export_log_tables` with `--results`, as described in [`README.md`](../README.md#results).
