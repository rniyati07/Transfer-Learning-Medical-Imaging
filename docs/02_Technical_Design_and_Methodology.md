# Technical Design and Methodology

**Project:** Transfer Learning for Skin Lesion Classification Using HAM10000  
**Version:** 1.0 — Stage 0C–0D design baseline  
**Status:** Proposed implementation specification; no models trained or results measured.

Companion documents: [Scope and Requirements](01_Project_Scope_and_Requirements.md) · [Implementation Roadmap](03_Implementation_Roadmap.md).

## 1. System workflow

```mermaid
flowchart TD
    A[Original JPEGs and metadata] --> B[Integrity and duplicate audit]
    B --> C[Stratified group split and manifests]
    C --> D[Train and validation data]
    C --> T[Locked test manifest]
    D --> P[Standard or hair-removal preprocessing]
    P --> Q[tf.data and model-specific normalization]
    Q --> M[E01-E05: baseline and transfer learning]
    M --> W[E06: weighting comparison]
    W --> H[E07: hair removal comparison]
    H --> S[Lock selected model using validation macro-F1]
    T --> V[Final baseline and selected-model test evaluation]
    S --> V
    V --> X[Grad-CAM, failure analysis and inference]
    X --> Y[Report and reproducibility artifacts]
```

Implement one shared pipeline with configurable model, preprocessing, weighting and training stage. Store experiments as separate records and checkpoints; do not build a service or database. The test manifest is generated early but is not loaded by training or model-selection routines.

## 2. Data integrity and leakage prevention

### 2.1 Audit procedure

1. Read `HAM10000_metadata.csv` and inventory both original JPEG folders. Use `image_id` as the unique image key and `lesion_id` as the original group key. Resolve image paths independently of the original extraction directory.
2. Check required fields (`image_id`, `lesion_id`, `dx`), null values, unique keys, valid seven-class labels, file existence, decode success and image channels. Record extra files separately. Check whether images associated with the same lesion have consistent labels.
3. Compute file hashes to identify byte-identical files; decoded pixel hashes can detect identical content with differing file metadata. Consult the [published duplicate audit data](https://zenodo.org/records/12739457) for known cross-lesion pairs. Confirm mapped pairs against the local release and record the evidence. Do not assume all visually similar lesions are duplicates.
4. Build connected groups from lesion IDs and confirmed duplicate links, including transitive links. Assign stable `group_id` values. Exact duplicates may be represented once by a deterministic retained image, with exclusions logged. Keep confirmed non-identical duplicate views together. Quarantine unresolved contradictory labels or identifiers; do not silently relabel.
5. Generate audited image records, exclusions/resolution log and EDA: source and retained counts, class/lesion distribution, example images, group sizes and relevant metadata missingness. Reconcile source totals to retained plus excluded rows.

The original 10,015 images and approximately 7,470 lesions are reference counts, not verified local results. Exact retained counts and duplicate resolutions are TBD. See [Scope §3](01_Project_Scope_and_Requirements.md#3-dataset-and-model-scope) for class definitions.

### 2.2 Split algorithm and validation

- Fix the class index order to `akiec=0, bcc=1, bkl=2, df=3, mel=4, nv=5, vasc=6`; persist this mapping in `data/manifests/class_mapping.json`.
- Construct one row per resolved group and its validated class. Split groups with a stratified 70% train / 30% remainder, then stratify the remainder 50:50 into validation and test using seed 42. Expand group assignments to image rows. This is approximate stratification by group, so image proportions may differ.
- Check group and image counts and class proportions for all partitions. If a class is absent or the split is substantially distorted by group sizes, use a documented deterministic group-aware allocation (based only on metadata, never model scores). Freeze the accepted split before training.
- Assert pairwise disjoint `image_id`, `lesion_id`, `group_id` and confirmed duplicate links across partitions; check exact-content hashes for unintended cross-split duplicates. Assert complete coverage of retained records, no duplicated assignment, valid paths, labels and all seven classes in each partition. Record deviations from target ratios rather than moving individual images across groups.
- Save manifests and their hashes; use exactly these files in every experiment. Revalidate them after transfer to cloud storage. Do not reshuffle the split for different models. No claim of patient-level separation is justified by the available grouping metadata.

### 2.3 Manifest contract

| Artifact | Required content |
|---|---|
| `data/manifests/audited_images.csv` | `image_id, lesion_id, group_id, dx, label_id, relative_path, file_sha256` for retained images |
| `data/manifests/audit_issues.csv` | Affected ID/path, issue type, decision and reason; duplicate links/resolutions where applicable |
| `data/manifests/{train,val,test}.csv` | Same retained-image schema plus `split` (`train`, `val`, `test`) |
| `data/manifests/class_mapping.json` | Fixed class-to-index mapping |
| `data/manifests/split_summary.json` | Seed, policy, counts by class/group/split, manifest hashes, overlap checks and audit provenance |

Paths are relative to a configured dataset root and must not depend on a particular Windows or notebook directory. Test images remain inaccessible to the training code path, even when a hair-removal variant is supported.

## 3. Medical image preprocessing and input pipeline

### 3.1 Deterministic processing

| Step | Standard (E01–E06) | Hair removal (E07) |
|---|---|---|
| Decode | RGB original image | RGB original image |
| Artifact processing | None | DullRazor-inspired black-hat, mask, inpaint |
| Resize | 224 × 224, consistent interpolation and resize policy | Identical resize |
| Augmentation | Train only | Same train-only policy |
| Normalization | Model-specific | Model-specific |

Use one fixed resize policy across experiments. Initial engineering choice: direct bilinear resize to 224 × 224; document distortion trade-off. A different policy, if needed, must be decided before comparative runs and applied consistently. No color or metadata inputs beyond the RGB image.

### 3.2 Hair removal implementation

Implement `src/preprocessing.py` with an RGB-in/RGB-out function that optionally returns the mask for visualization. Convert to grayscale; apply morphological black-hat (`closing - image`) to emphasize dark thin structures; threshold to a binary mask; use OpenCV inpainting on the RGB image; preserve uint8 range and shape. Apply hair removal at original resolution before resize. Ensure OpenCV RGB/BGR conversions are explicit when reading or saving files.

Kernel shape/size, threshold and inpainting radius/method are TBD during Phase 4. Inspect representative **training** images with hair, without hair and across classes; choose fixed settings based on visual quality, not test metrics. Review mask coverage, over-removal and artifacts. An empty mask should preserve the original image. Store before/mask/after examples and settings. This is DullRazor-inspired, not a claim of exact replication. Do not combine CLAHE, background removal or aggressive color changes in E07.

### 3.3 Augmentation and data loading

| Transformation | Initial policy |
|---|---|
| Horizontal and vertical flips | Enabled |
| Rotation | ±15° |
| Zoom | Up to 10% |
| Translation | Up to 5% per axis |
| Brightness, hue, saturation, contrast jitter | Disabled |

Read images and integer labels from manifests using `tf.data`; apply deterministic decode/processing/resize, shuffle training only, apply augmentation only to training, normalize per architecture, batch and prefetch. Validation and test preserve manifest ordering and receive no stochastic augmentation. Use on-disk caching only if justified; cache keys must include split and deterministic preprocessing settings. Do not cache randomized augmentation outputs. Avoid loading the entire dataset into RAM. Use float32 inputs for the initial implementation. If augmentation is embedded in a Keras model, ensure inference mode disables it and avoid applying it again in the data loader.

## 4. Model design

All models output seven softmax probabilities, with the class order in §2.2. Use sparse integer labels and sparse categorical cross-entropy (`from_logits=False`). Use a shared classifier head: global average pooling → Dense(128, ReLU) → Dropout(0.3) → Dense(7, softmax).

| Model | Feature extractor | Input scaling |
|---|---|---|
| Custom CNN | Three Conv–BatchNorm–ReLU–MaxPool blocks (32, 64, 128 filters) | `x / 255` → [0,1] |
| MobileNetV2 | `include_top=False`, `weights="imagenet"` | `mobilenet_v2.preprocess_input(x)` → [-1,1] |
| EfficientNetB0 | `include_top=False`, `weights="imagenet"` | [0,255]; built-in Keras preprocessing |

Initial baseline layer details: 3 × 3 convolution, same padding, stride 1, no bias before BatchNorm; 2 × 2 max pooling with stride 2. These are implementation defaults, not tuned findings. Validate model input/output shapes, parameter counts and preprocessing numerically. Do not apply a universal `1/255` rescaling to the pretrained backbones. The approximate backbone parameter counts are 2.26M (MobileNetV2) and 4.05M (EfficientNetB0); record actual total/trainable counts from the implemented models.

Keep model-specific normalization in a single shared preprocessing contract (preferably embedded in the serialized model; if so, the loader passes [0,255] RGB tensors). Never normalize twice. Record where normalization lives so inference and Grad-CAM reuse the exact contract.

## 5. Training and fine-tuning

| Setting | Initial default |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Seed | 42 |
| Batch size | 32; 16 if required by memory |
| Baseline maximum epochs | 25 |
| Frozen maximum epochs | 15 |
| Fine-tuning maximum epochs | 15 additional |
| Initial LR | 1e-3 |
| Fine-tuning LR | 1e-5 |
| Early stopping patience | 5 epochs |
| LR reduction patience | 2 epochs |
| Checkpoint metric | `val_macro_f1`, maximize |
| Checkpoint format | `.keras` |

These are initial defaults. If resource limitations require a batch-size or other training change, document it and apply it to matched comparisons. LR reduction factor/minimum LR and fine-tuning block names are TBD before training; log the actual settings. Compute validation macro-F1 from all validation predictions (not an average of per-batch F1) at each epoch; expose it before callbacks that monitor it. Use unweighted validation metrics regardless of training loss weighting. Restore the best checkpoint and save epoch histories. Define a deterministic earliest-best tie rule within each training run.

### 5.1 Scratch and frozen training

E01: train every custom CNN layer from random initialization. E02/E03: initialize the selected backbone with ImageNet weights, remove its original head, freeze every backbone layer, and train only the new classifier head. Verify frozen weights are unchanged and the classifier receives gradients. Save each best model separately.

### 5.2 Selective fine-tuning

E04 starts from E02's best frozen checkpoint; E05 starts from E03's. Unfreeze selected final feature blocks appropriate to each architecture (exact block names determined from model summaries in Phase 8). Keep earlier layers frozen and every backbone BatchNormalization layer non-trainable; call the backbone with `training=False` to preserve its inference statistics. Recompile with a fresh Adam optimizer at 1e-5. Verify names and parameter counts, check that intended weights receive gradients/change and frozen/BN weights do not. Save the best fine-tuning-stage checkpoint separately, even if its validation result is worse than the frozen model; retain the frozen checkpoint as a selection candidate.

## 6. Class imbalance handling

The original dataset is dominated by `nv`; predicting it exclusively would yield about 67% accuracy but balanced accuracy of 1/7. Use standard loss in E01–E05. E06 uses balanced class weights calculated from the fixed **training image labels**:

`w_c = N / (7 × N_c)`

where `N` is the retained training image count and `N_c` the number in class `c`. Check all classes are present; save the weights keyed by integer class ID and confirm they are applied to training loss (`class_weight` or equivalent per-example sample weights, not both). Verify the weighted loss with a small controlled check. Never use validation or test labels to calculate weights or weight evaluation metrics. Weighting is selected empirically; increased minority recall may reduce precision or majority-class performance.

## 7. Experimental design

### 7.1 Fixed matrix

| ID | Architecture | Training protocol | Weighted loss | Hair removal |
|---|---|---|---|---|
| E01 | Custom CNN | Scratch | No | No |
| E02 | MobileNetV2 | Frozen | No | No |
| E03 | EfficientNetB0 | Frozen | No | No |
| E04 | MobileNetV2 | Frozen E02 → fine-tuned | No | No |
| E05 | EfficientNetB0 | Frozen E03 → fine-tuned | No | No |
| E06 | Best E02–E05 transfer configuration | Repeat selected protocol from original ImageNet weights and newly initialized head | Yes | No |
| E07 | Selected transfer configuration after E06 | Repeat selected protocol from original ImageNet weights and newly initialized head | Selected | Yes |

E06 and E07 use the same seed/head initialization procedure and epoch budgets as their matched comparator. If the selected protocol includes fine-tuning, each ablation repeats both the frozen and fine-tuning stages and restores its own best frozen checkpoint. Do not continue training a previously fitted model to create a weighted or hair-removal ablation. Record stage-specific histories, best epochs and both checkpoints for such ablations; the configuration's endpoint is the best checkpoint of its prescribed final stage.

### 7.2 Decision protocol and research questions

| Step | Comparison | Question / selection rule |
|---|---|---|
| 1 | E01 vs. E02/E03 | Practical scratch CNN versus pretrained configurations; no causal isolation of pretraining. |
| 2 | E02 vs. E03 | Which frozen backbone performs better? |
| 3 | E02 vs. E04; E03 vs. E05 | Effect of the extra fine-tuning stage for each backbone. |
| 4 | E02–E05 | Select the best transfer configuration, T, using validation macro-F1. |
| 5 | T vs. E06 | Effect of class weighting. Keep the better matched configuration, W. |
| 6 | W vs. E07 | Effect of hair removal under the selected architecture/protocol/weighting. |
| 7 | W vs. E07 | Lock the better transfer configuration as final model; retain E01 as test comparator. |

Rank by full-precision validation macro-F1; use higher balanced accuracy as tie-breaker and earlier experiment ID for an exact remaining tie (proposed deterministic rule). Report class-wise precision/recall and accuracy alongside the ranking. The custom CNN is a comparator, not a candidate for the transfer-model selection; report honestly if it outperforms the selected transfer model. The sequential design tests weighting and preprocessing locally under selected settings, not their full factorial interaction.

### 7.3 Controls and experiment records

Keep the same split, input resolution, label mapping, augmentation, head structure for pretrained models, metric implementation and checkpoint rules. Match training budgets and all unrelated settings for E06/E07. Early stopping may cause different actual epoch counts; report them and acknowledge fine-tuning comparisons include additional optimization. For each run record configuration, seed, split hashes, package versions, hardware, training duration, model parameters, trainable block names, class weights (if used), checkpoint paths and best validation metrics. Store `results/E01/` through `results/E07/`, with `config.json`, `history.csv`, `validation_metrics.json` and model/checkpoint references; use stage-specific history files when needed. Maintain `results/experiment_comparison.csv` with one row per configuration and `results/final_selection.json` with candidate IDs, metric values, winner, preprocessing/normalization settings and checkpoint hash. Do not fabricate missing fields; log failed runs and resolve issues before marking a configuration complete.

## 8. Evaluation and reporting

### 8.1 Metric contract

Collect ordered true labels and probability arrays, verify sample counts, finite values, probability sums, and class order; derive predicted labels by argmax. Use scikit-learn or equivalent validated definitions:

| Metric | Definition / reporting |
|---|---|
| Accuracy | Correct predictions / total images |
| Macro-F1 | Unweighted mean of seven class F1 scores; primary selection metric |
| Balanced accuracy | Mean recall across seven classes |
| Precision, recall, F1, support | Per class with fixed labels; explicitly handle zero predicted examples (`zero_division=0`) |
| Macro OvR ROC-AUC | Unweighted mean of per-class one-vs-rest AUCs from probabilities, not hard predictions |
| Parameter count | Total and trainable parameters per stage |
| Training time | Wall-clock fit time, stage-specific and cumulative where applicable, with hardware context |

If an AUC is undefined, report the reason rather than inventing a value. Split checks should prevent absent classes; use consistent label ordering in every confusion matrix and ROC curve. Evaluate at image level, not patient level. Report per-class support to contextualize rare-class estimates.

### 8.2 Test lock and outputs

Training, early stopping, ablations and selection use train/validation only. Once E01–E07 are complete, save final selection and freeze the baseline and selected model checkpoints, configuration and split hashes. Then evaluate **only E01 and the selected transfer model** on the same held-out test manifest using each configuration's deterministic preprocessing. No model, threshold, hyperparameter or preprocessing changes based on test scores. If a genuine execution defect requires correction, log it and distinguish any repeated evaluation; do not present it as untouched evidence.

Save test metrics JSON and classification report, ordered predictions (IDs, true/predicted labels, seven scores), raw and row-normalized confusion matrices, OvR ROC curves and a baseline/final comparison. Save training/validation learning curves, all seven validation comparison plots, and data/preprocessing visualizations. Label every figure as train/validation/test as appropriate; never mix validation with test scores as a direct ranking. No results are currently available. See [Scope §8](01_Project_Scope_and_Requirements.md#8-deliverables-and-acceptance-criteria) for deliverable gates and non-binding performance aspirations.

## 9. Explainability and single-image inference

Use Grad-CAM for the locked final transfer model: identify a suitable final spatial convolutional feature tensor, compute gradients of the selected class score (prefer pre-softmax logit when accessible) with respect to the feature maps, spatially average gradients, weight maps, sum, apply ReLU and normalize safely. Handle zero activation without division by zero. For nested Keras backbones verify the gradient is connected to the classifier and the model is in inference mode. Overlay heatmaps on the model-input image, retaining the original image and showing the processed version if hair removal is selected.

Select a small documented set of correctly classified, incorrectly classified and high-confidence incorrect test examples (sort incorrect predictions by maximum softmax score). Show image ID, true class, predicted class and score; describe lesion focus or artifact focus as qualitative observations. Do not change the model as a result of test-case inspection. Heatmaps do not establish clinical validity.

Provide `scripts/predict.py` with an image path and final selection/model path; validate the input, reuse the locked preprocessing and class mapping, load the selected checkpoint, return predicted class and seven probabilities, and optionally save Grad-CAM. Do not apply augmentation. Include a clear academic-use disclaimer. Verify inference on a saved evaluation example against the recorded prediction within numerical tolerance; reject invalid/unreadable files.

## 10. Reproducibility and lightweight verification

- Pin package versions after the environment smoke test; record Python, TensorFlow/Keras, OpenCV, CUDA/GPU and runtime details. Set Python/NumPy/TensorFlow seeds and enable deterministic operations where supported; record unsupported operations or nondeterminism.
- Save data provenance, manifest hashes, model settings and checkpoints. Use relative/configurable paths, keep source and configuration in Git, and exclude large raw data, environment files and checkpoints from Git by default. Preserve checkpoints and measured outputs in accessible artifact storage.
- Test data integrity, group overlap, class mapping, deterministic preprocessing, shape/range, weight formula/application, metric calculation and inference with lightweight fixtures. Verify save/load prediction equivalence and fine-tuning trainability on a smoke batch.
- Use a small training/validation-only smoke test before full GPU runs. Resume from verified checkpoints rather than repeating completed experiments unnecessarily. Do not claim reproducibility until artifacts and checks exist.

## 11. Technical risk register

| Risk | Mitigation / boundary |
|---|---|
| Known or unknown duplicate leakage | Resolve confirmed duplicate groups; assert overlaps; report remaining unknown/patient-level leakage limits. |
| Severe imbalance and rare-class test support | Macro-F1 selection, balanced accuracy, per-class support and matched weighted comparison. |
| Incorrect backbone normalization | Model-specific range checks and shared preprocessing contract. |
| Fine-tuning fails to unfreeze intended weights or destabilizes BN | Verify trainable names/gradients, freeze BN, inference mode and recompile at low LR. |
| Hair removal damages lesion texture | Training-only visual inspection, isolated E07 experiment, retain raw pipeline if superior. |
| Cloud GPU quota or RAM limits | Batch fallback, streaming `tf.data`, persistent checkpoints and staged execution; availability TBD. |
| Test leakage through repeated tuning | Lock selection before final test; no test-driven changes. |
| Overinterpretation of confidence or Grad-CAM | Academic disclaimer, qualitative findings, no clinical or calibrated-risk claims. |
| Single-seed or sequential design uncertainty | Acknowledge limited robustness and interaction/causal claims; optional extensions only after core work. |

## 12. Technical decision rationale and references

These choices synthesize Stage 0A–0C research and repository audit findings. Reported repository results are historical author-reported evidence, not independently reproduced benchmarks; differences in splits, architectures and metrics preclude direct comparison. The R02 README was rechecked in Stage 0C; the other audit findings are carried forward, not freshly re-audited here.

| Source | Adopt / modify / exclude |
|---|---|
| [R01 — FFGraca/Project-DL](https://github.com/FFGraca/Project-DL) | Adopt hair-removal visualization; isolate DullRazor-inspired processing; exclude compounded preprocessing and initial background removal. |
| [R02 — SelimDoumet/skin-cancer-ham10000](https://github.com/SelimDoumet/skin-cancer-ham10000) | Primary reference: group-disjoint split, normalization, macro-F1, conservative augmentation, two-stage training, Grad-CAM. Add explicit group stratification and selective fine-tuning; omit deployment. |
| [R03 — MinaTayebi03/skin-lesion-classification](https://github.com/MinaTayebi03/skin-lesion-classification) | Adopt lightweight backbones and frozen/fine-tuned comparison; ensure class weights actually enter training; avoid universal layer-index cutoffs and resolution confounds. |
| [R04 — MalekSum/ham10000-skin-lesion-classification](https://github.com/MalekSum/ham10000-skin-lesion-classification) | Adopt stratified lesion grouping and inverse-frequency weighting; correct pretrained normalization and verify unfreezing; do not report validation as test. |
| [R05 — krishu22/skin-lesion-eval](https://github.com/krishu22/skin-lesion-eval) | Adopt persistent manifests, configurable experiments and balanced metrics; revalidate splits, lock test, omit advanced infrastructure and transformer architecture. |

For context, R01 reported 70.0% test accuracy; R02 reported 73.67% test accuracy and 0.6391 macro-F1; R03 reported 76.7% test accuracy and 0.475 macro-F1; R04 reported 75.26% validation accuracy for a frozen ResNet18. No comparable final score was established for R05 in our audit. These values are not our results or acceptance thresholds.

Primary and implementation references:

- [HAM10000 dataset paper](https://doi.org/10.1038/sdata.2018.161) — dataset characteristics.
- [Published duplicate audit data](https://zenodo.org/records/12739457) — known duplicate links to validate locally.
- [Dermoscopic hair removal study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9907627/) — limitations of hair-removal methods.
- [Keras transfer learning guide](https://keras.io/guides/transfer_learning/) — freezing, recompiling and low-LR fine-tuning.
- [MobileNet](https://keras.io/api/applications/mobilenet/mobilenet_models/) and [EfficientNet](https://keras.io/api/applications/efficientnet/efficientnet_models/) — backbone preprocessing contracts.
- [scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) — classification metrics.
- [Keras Grad-CAM example](https://keras.io/examples/vision/grad_cam/) — qualitative heatmap implementation.

Unresolved engineering details (package versions, actual GPU, audit resolutions, exact hair-removal settings, fine-tuning block names, LR reduction settings) are resolved at the corresponding implementation phases and recorded. They do not authorize scope expansion.
