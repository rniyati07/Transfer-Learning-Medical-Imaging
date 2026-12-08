# Implementation Roadmap

**Project:** Transfer Learning for Skin Lesion Classification Using HAM10000  
**Version:** 1.0 — Stage 0D execution baseline  
**Status:** Stage 0 planning complete; Phases 1–12 pending.

Companion documents: [Scope and Requirements](01_Project_Scope_and_Requirements.md) · [Technical Design and Methodology](02_Technical_Design_and_Methodology.md).

## 1. Execution principles

Complete each phase in order, verify its acceptance gate, and retain its outputs before starting dependent work. Use the finalized E01–E07 experiment matrix and scope; do not introduce optional models or additional infrastructure during core implementation. All reported outcomes must come from actual execution. This roadmap is a plan, not a record of completed development.

Use local VS Code for source code, small smoke tests and documentation; use Colab or Kaggle GPU for full training. GPU availability, runtime compatibility, storage and package versions must be verified in Phase 1. Maintain one repository and one shared training pipeline across both environments. Transfer code, configuration, audited manifests and dataset files to the training environment, then retrieve checkpoints, metrics and figures after each run. Do not commit raw medical images, large checkpoints, credentials or virtual environments to Git. Preserve necessary artifacts in accessible storage.

## 2. Proposed repository structure

The following paths are planned, not claims about files already present. Only the three planning documents exist at this stage. Keep the structure lightweight; create directories and modules as their phases begin.

```text
Transfer-Learning-Medical-Imaging/
├── docs/
│   ├── 01_Project_Scope_and_Requirements.md
│   ├── 02_Technical_Design_and_Methodology.md
│   ├── 03_Implementation_Roadmap.md
│   ├── Final_Project_Report.pdf          # Phase 12
│   └── Explanation_Script.md             # Phase 12
├── config/
│   └── defaults.json
├── data/
│   ├── raw/                             # ignored; JPEGs + metadata
│   └── manifests/
│       ├── audited_images.csv
│       ├── audit_issues.csv
│       ├── train.csv
│       ├── val.csv
│       ├── test.csv
│       ├── class_mapping.json
│       └── split_summary.json
├── src/
│   ├── data_audit.py
│   ├── split.py
│   ├── preprocessing.py
│   ├── data_pipeline.py
│   ├── models.py
│   ├── training.py
│   ├── evaluation.py
│   └── explainability.py
├── scripts/
│   ├── audit_data.py
│   ├── split_data.py
│   ├── preview_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── explain.py
│   └── predict.py
├── tests/
│   └── test_*.py
├── checkpoints/                        # ignored; E01–E07 best models
├── results/
│   ├── audit_summary.json
│   ├── preprocessing_config.json
│   ├── figures/
│   ├── E01/ ... E07/                    # configs, histories, validation metrics
│   ├── experiment_comparison.csv
│   ├── final_selection.json
│   └── test/                            # baseline and final model only
├── .gitignore
├── requirements.txt
└── README.md
```

Paths and modules are proposed implementation contracts. `config/defaults.json` should hold seed, paths, resolution, augmentation, training defaults and model/preprocessing options; resolved run configurations belong under `results/`. Use the manifest schema and results contracts from [Design §§2 and 7](02_Technical_Design_and_Methodology.md). No separate research document, database, API or deployment files are required.

## 3. Phase-by-phase plan

### Phase 1 — Project initialization and environment setup

**Objective:** Establish a reproducible, working local and GPU training environment.  
**Dependencies:** Stage 0D scope and the three planning documents.

**Tasks**

- Initialize the project directory and Git repository; preserve the three documentation files and create `.gitignore`, minimal README and package/module directories.
- Select a compatible Python and TensorFlow/Keras version; create a local virtual environment and install OpenCV, NumPy, Pandas, scikit-learn, Matplotlib and Seaborn. Pin tested versions in `requirements.txt`.
- Check Colab/Kaggle GPU availability, TensorFlow device detection, storage capacity and dataset access. Record environment versions and hardware. Choose one available runtime for experiments where practical.
- Establish `config/defaults.json`, relative/configurable paths, seed 42, output locations and logging convention. Smoke-test imports, tensor execution, a tiny model fit and `.keras` save/load using dummy data.

**Expected outputs:** `requirements.txt`, `.gitignore`, `README.md` (setup skeleton), `config/defaults.json`, `results/environment.json`, basic environment smoke check.

**Verification / completion gate:** Local imports and smoke check pass; a compatible cloud training runtime and artifact-transfer procedure are verified; versions and device details recorded. If GPU access is blocked, record the blocker and resolve it before full training. No dataset/model experiment is claimed complete.

### Phase 2 — Dataset acquisition and exploratory data analysis

**Objective:** Obtain and audit the original HAM10000 release.  
**Dependencies:** Phase 1 environment; dataset and duplicate-audit source access.

**Tasks**

- Download/extract original JPEGs and metadata under `data/raw/` following source access and licensing conditions. Record dataset provenance; exclude reduced-resolution CSV files.
- Implement audit checks for IDs, labels, paths, decode success, lesion consistency, file hashes and known cross-lesion duplicate pairs. Resolve connected groups and document exclusions/conflicts as specified in [Design §2](02_Technical_Design_and_Methodology.md#2-data-integrity-and-leakage-prevention).
- Generate original versus retained counts, class distributions, group sizes, relevant metadata missingness and representative image examples. Investigate unexpected counts before continuing.

**Expected outputs:** `src/data_audit.py`, `scripts/audit_data.py`, `data/manifests/audited_images.csv`, `data/manifests/audit_issues.csv`, `results/audit_summary.json`, `results/figures/` EDA plots, audit tests.

**Verification / completion gate:** All original metadata rows accounted for; retained images readable and correctly labeled; confirmed duplicate groups resolved; no unresolved conflicting labels enter retained data; EDA and audit counts reconcile. The nominal 10,015 source count is not assumed to be the retained count.

### Phase 3 — Leakage-controlled dataset partitioning

**Objective:** Produce permanent, reproducible group-disjoint train/validation/test manifests.  
**Dependencies:** Accepted Phase 2 audit and resolved group IDs.

**Tasks**

- Implement stratified group-level 70:15:15 splitting using seed 42, expanding groups back to image rows; assess image/group class proportions.
- Persist the fixed seven-class mapping and three split manifests. Store class counts, actual ratios, audit provenance and manifest hashes.
- Validate complete coverage, pairwise image/lesion/group disjointness, exact duplicates and known duplicate links; verify all seven classes occur in each partition. Document any allocation adjustment based solely on metadata.
- Freeze manifests and verify that the training loader will use only train/validation. Preserve a separate test path for Phase 10.

**Expected outputs:** `src/split.py`, `scripts/split_data.py`, `data/manifests/{train,val,test}.csv`, `class_mapping.json`, `split_summary.json`, split tests and class-by-split plot.

**Verification / completion gate:** Zero confirmed group, lesion or image overlap; all retained records assigned exactly once; all classes present; repeat run on unchanged input reproduces manifests. Actual ratios documented; patient-level disjointness not claimed.

### Phase 4 — Medical image preprocessing

**Objective:** Implement standard and DullRazor-inspired processing.  
**Dependencies:** Phases 2–3; training manifest available for visual inspection.

**Tasks**

- Implement RGB decode/resize and configurable hair detection, binary mask and inpainting using OpenCV. Preserve shape/range and handle empty masks.
- Inspect representative training images, including hair-free images; fix kernel, threshold and inpainting settings before experiments. Do not choose settings from test examples or scores.
- Save before/mask/after examples and `preprocessing_config.json`. Keep standard and hair-removal configurations separate; no CLAHE in core experiments.

**Expected outputs:** `src/preprocessing.py`, `scripts/preview_preprocessing.py`, `results/preprocessing_config.json`, preprocessing examples in `results/figures/`, preprocessing tests.

**Verification / completion gate:** Both pipelines produce valid RGB 224 × 224 output; repeat deterministic processing matches; no-hair/empty-mask behavior checked; examples and parameter choices documented, including possible damage to lesion structures.

### Phase 5 — Data pipeline development

**Objective:** Supply efficient, consistent model-ready batches.  
**Dependencies:** Frozen manifests (Phase 3), processing functions (Phase 4).

**Tasks**

- Implement `tf.data` loaders for train/validation from manifests, with configurable processing, integer labels, shuffle, train-only augmentation, batching and prefetch.
- Implement the shared normalization contract: custom CNN [0,1], MobileNetV2 [-1,1], EfficientNetB0 [0,255]. Prefer model-embedded normalization with raw-range inputs from the loader; verify no double scaling.
- Confirm deterministic validation ordering and processing; build the evaluation-only test loader interface without using test data for development. Perform smoke checks on training/validation batches or fixtures.
- Validate cloud paths and copied manifest hashes. Choose batch size 32 or documented fallback 16, ensuring fair comparisons.

**Expected outputs:** `src/data_pipeline.py`, updated config, pipeline tests, smoke-check log and representative training/validation batch information.

**Verification / completion gate:** Input/label shapes, class indices, ranges and augmentation boundaries pass; validation order is stable; copied manifests match; no test data are loaded by training. Streaming batches work without loading the dataset into memory.

### Phase 6 — Custom CNN baseline (E01)

**Objective:** Establish the conventional scratch-trained comparator.  
**Dependencies:** Phase 5 pipeline and verified GPU training environment.

**Tasks**

- Implement the three Conv–BN–ReLU–MaxPool blocks and common head in `src/models.py`.
- Implement reusable training/evaluation helpers and `scripts/train.py`: Adam, sparse cross-entropy, full-validation macro-F1 callback, early stopping, LR reduction, best `.keras` checkpoint and history logging.
- Verify forward pass, gradients, callbacks, metric calculation and save/load with a small smoke run. Train E01 (unweighted, standard processing, maximum 25 epochs).
- Record validation metrics, best epoch, duration, parameter counts and learning curves; preserve its best model for final test evaluation.

**Expected outputs:** `src/models.py`, `src/training.py`, `src/evaluation.py`, `scripts/train.py`, `checkpoints/E01.keras`, `results/E01/{config.json,history.csv,validation_metrics.json}`, baseline plots and model/metric tests.

**Verification / completion gate:** Model outputs seven finite probabilities; training and validation complete; best checkpoint matches validation macro-F1 selection and reloads; E01 has a complete validation record. No test evaluation.

### Phase 7 — Frozen transfer learning (E02, E03)

**Objective:** Compare pretrained MobileNetV2 and EfficientNetB0 as frozen feature extractors.  
**Dependencies:** Phases 5–6 reusable pipeline, trainer and metric implementation.

**Tasks**

- Extend the model factory with ImageNet-pretrained backbones, `include_top=False` and the common classification head. Apply architecture-specific normalization.
- Freeze backbone weights, verify head-only trainability and run E02 (MobileNetV2) and E03 (EfficientNetB0), unweighted standard preprocessing, maximum 15 epochs each.
- Save best checkpoints and records; compare validation macro-F1, balanced accuracy, accuracy, complexity and time. Keep both models for Phase 8 regardless of initial ranking.

**Expected outputs:** Updated `src/models.py` and `src/training.py`, `checkpoints/E02.keras`, `checkpoints/E03.keras`, `results/E02/`, `results/E03/`, frozen-stage comparison and trainability checks.

**Verification / completion gate:** Both ImageNet backbones load and have unchanged frozen weights; head learns; both best checkpoints reload and have complete validation records under the same split and evaluation rules. No test evaluation.

### Phase 8 — Selective fine-tuning (E04, E05)

**Objective:** Measure the additional fine-tuning stage for each backbone.  
**Dependencies:** Verified E02 and E03 best frozen checkpoints.

**Tasks**

- Inspect each architecture's final blocks and choose explicit unfreezing boundaries before training; record names and trainable counts. Freeze earlier layers and backbone BatchNormalization; use backbone inference mode.
- Reload E02 for E04 and E03 for E05; recompile at 1e-5 with fresh Adam. Verify expected trainability and weight updates using a smoke batch; reload clean starting checkpoint for the actual run if the smoke batch changed weights.
- Train each fine-tuning configuration for at most 15 additional epochs. Save distinct checkpoints and validation histories, even if the frozen stage performs better.
- Compare E02/E04 and E03/E05; rank E02–E05 by validation macro-F1 using the documented tie rule and record the best transfer configuration T.

**Expected outputs:** Updated training/model functions, `checkpoints/E04.keras`, `checkpoints/E05.keras`, `results/E04/`, `results/E05/`, trainability verification, validation comparison and T selection record.

**Verification / completion gate:** Intended final blocks update, frozen/BN weights do not; both fine-tuned records complete; frozen checkpoints retained; selected T reproducible from validation records alone. No test evaluation.

### Phase 9 — Controlled ablation experiments (E06, E07)

**Objective:** Determine the effects of class weighting and medical hair removal under matched training protocols.  
**Dependencies:** Phase 8 selection T; Phase 4 fixed preprocessing settings.

**Tasks**

- Calculate balanced weights from the training image labels only; verify the formula and actual weighted loss application.
- Retrain T from original ImageNet initialization and a fresh head with class weights (E06). If T uses fine-tuning, repeat both stages and restore E06's own best frozen checkpoint. Match unrelated settings with T.
- Compare T vs. E06 by validation macro-F1 and select weighting configuration W; report changes to class-wise recall and precision.
- Retrain W's architecture/protocol/weighting from original ImageNet initialization with DullRazor-inspired preprocessing (E07). Compare W vs. E07 and select the final transfer configuration using the same ranking rule.
- Consolidate E01–E07 records; save final selection with configuration, checkpoint and manifest hashes before opening test evaluation.

**Expected outputs:** `checkpoints/E06.keras`, `checkpoints/E07.keras`, stage checkpoints as needed, `results/E06/`, `results/E07/`, `results/experiment_comparison.csv`, `results/final_selection.json`, validation comparison plots.

**Verification / completion gate:** Seven complete validation records exist; ablation comparisons isolate the intended factor within the matched protocol; weighting derived only from training; no test-based decisions. Final checkpoint, preprocessing and selection record locked.

### Phase 10 — Final model evaluation

**Objective:** Evaluate only the locked baseline E01 and selected transfer model on the held-out test split.  
**Dependencies:** Phase 9 completed, selection and checkpoints locked; manifests verified.

**Tasks**

- Verify saved checkpoints, configuration and manifest hashes. Load the test split for the first final model evaluation, using deterministic processing appropriate to each model and no augmentation.
- Generate ordered probabilities and predictions, accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1/support, macro OvR ROC-AUC, raw and normalized confusion matrices and ROC curves. Compare baseline/final test performance and retain seven-configuration validation comparisons separately.
- Record training times and parameter counts, summarize performance versus non-binding aspirations, discuss class imbalance and small minority support. Do not tune based on test results.

**Expected outputs:** `scripts/evaluate.py`, `results/test/E01/`, `results/test/<selected-experiment-id>/` (metrics, prediction CSVs, classification reports), test comparison and figures, final evaluation record.

**Verification / completion gate:** Both test evaluations use the same fixed manifest; prediction count/class order/probability checks pass; metrics and plots can be recalculated from saved outputs; no other configurations are test-evaluated and no model changes are made using test results. If an execution defect requires correction, document it transparently.

### Phase 11 — Explainability and inference

**Objective:** Demonstrate the final model's behavior and reusable single-image predictions.  
**Dependencies:** Phase 10 locked model and saved test predictions.

**Tasks**

- Implement Grad-CAM for the selected model's final spatial convolutional features; verify connected gradients, safe normalization, inference mode and consistent preprocessing.
- Produce labeled examples of correct, incorrect and high-confidence incorrect predictions. Compare focus on lesion and artifacts; note limitations rather than presenting heatmaps as clinical explanations.
- Implement `scripts/predict.py` for an image path and saved final-selection/model settings; return seven probabilities and class with academic disclaimer; optionally export heatmap.
- Test valid and invalid image inputs and compare a known evaluation image with its saved prediction. Do not retrain after viewing test failures.

**Expected outputs:** `src/explainability.py`, `scripts/explain.py`, `scripts/predict.py`, `results/figures/` Grad-CAM and failure examples, `results/failure_analysis.md`, inference tests.

**Verification / completion gate:** Grad-CAM outputs are valid and traceable to selected checkpoint; correct/incorrect/confident failure cases documented; inference matches recorded predictions within numerical tolerance; unreadable inputs handled; no diagnostic claims.

### Phase 12 — Final documentation and submission

**Objective:** Deliver a concise, reproducible academic project package.  
**Dependencies:** Phases 1–11 complete; saved measured results and artifacts.

**Tasks**

- Finalize README with project objective, dataset provenance, setup, runnable phase commands, model/preprocessing choices, measured validation/test results, limitations and artifact access instructions.
- Prepare concise `Final_Project_Report.pdf` covering methodology, selected figures, seven validation experiments, baseline/final test evaluation, Grad-CAM and conclusions. Prepare `Explanation_Script.md` describing what was implemented and observed.
- Verify code and documentation paths, tests, manifest hashes, experiment records and checkpoint accessibility. Exclude large raw data and weights from Git; include retrieval instructions for required artifacts.
- Review FR/NFR and D01–D06 acceptance criteria in [Scope](01_Project_Scope_and_Requirements.md). Record deviations and unresolved issues; do not report aspirations as actual scores. Commit/push only when appropriate to the user's repository workflow.

**Expected outputs:** Final `README.md`, `docs/Final_Project_Report.pdf`, `docs/Explanation_Script.md`, complete source and tests, final model and artifact-access instructions, acceptance review.

**Verification / completion gate:** All six deliverable categories accepted; seven configurations and locked test protocol documented; reproduction instructions verified; actual figures and results consistent across artifacts; limitations and academic-use disclaimer included. Optional work only after this gate.

## 4. Progress checklist

Stage 0 planning is complete; the following implementation items are not yet executed.

| Phase | Completion evidence | Status |
|---|---|---|
| 1 | Verified local/cloud environment and config | Pending |
| 2 | Reconciled dataset audit and EDA | Pending |
| 3 | Fixed disjoint split manifests | Pending |
| 4 | Validated hair-removal and standard pipelines | Pending |
| 5 | Data pipeline tests and smoke check | Pending |
| 6 | E01 checkpoint and validation record | Pending |
| 7 | E02/E03 checkpoints and validation records | Pending |
| 8 | E04/E05 checkpoints and T selection | Pending |
| 9 | E06/E07 records, comparison CSV, final lock | Pending |
| 10 | E01/final test metrics and figures | Pending |
| 11 | Grad-CAM, failure analysis and inference | Pending |
| 12 | README, final PDF, script and acceptance review | Pending |

At every gate, save the evidence before marking the phase complete. Update the checklist with the verified outcome; record technical blockers instead of skipping required checks.

## 5. Open implementation decisions

| Decision | Resolve by | Constraint |
|---|---|---|
| Python/package versions, GPU runtime and artifact storage | Phase 1 | Verify compatibility and availability; no unverified runtime guarantee. |
| Exact audited counts and duplicate/conflict resolutions | Phase 2 | Retain evidence; do not silently change labels or assume counts. |
| Actual group-aware split ratios | Phase 3 | Zero confirmed overlap and all classes represented. |
| Hair-removal kernel, mask threshold and inpainting settings | Phase 4 | Choose on training examples; fix before model comparison. |
| Batch size and preprocessing implementation details | Phase 5 | Consistent across matched comparisons; no double normalization. |
| LR reduction factor/minimum and callback implementation | Phase 6 | Document before full runs; monitor validation macro-F1. |
| Exact final blocks to unfreeze for each backbone | Phase 8 | Architecture-specific, verified; frozen backbone BatchNorm. |
| Selected architecture, weighting, preprocessing and measured metrics | Phases 8–10 | Determine from validation; test only after final lock. |

These open details are implementation-level decisions, not permission to redesign the approved project. Any necessary change must be documented and checked against the scope and technical methodology.
