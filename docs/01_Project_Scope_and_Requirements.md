# Project Scope and Requirements

**Project:** Transfer Learning for Skin Lesion Classification Using HAM10000  
**Repository:** `Transfer-Learning-Medical-Imaging`  
**Version:** 1.0 — Stage 0D scope baseline  
**Status:** Planning complete; implementation and measured results pending.

Companion documents: [Technical Design and Methodology](02_Technical_Design_and_Methodology.md) · [Implementation Roadmap](03_Implementation_Roadmap.md).

## 1. Background and problem statement

The mentor assignment is to apply transfer learning and medical image processing using HAM10000 or NIH ChestX-ray14. This project selects HAM10000 to investigate seven-class classification of dermoscopic skin lesion images within a manageable academic implementation. Dermoscopic classification is challenging because of visual similarities between classes, substantial class imbalance, hair artifacts and limited labeled medical data. Repeated photographs of the same lesion can also inflate performance if distributed across training and evaluation sets.

Develop and evaluate a custom CNN and two ImageNet-pretrained CNNs under a common, leakage-controlled protocol. Compare frozen feature extraction, selective fine-tuning, class weighting and DullRazor-inspired hair removal. Select the final model using validation macro-F1, evaluate it on held-out data, and illustrate its predictions with Grad-CAM. The system is for educational and experimental use; it is not a clinical diagnostic tool.

## 2. Objectives

| ID | Objective |
|---|---|
| O01 | Audit the image dataset, metadata, class distribution and lesion/duplicate groups. |
| O02 | Develop standard and medical image preprocessing pipelines. |
| O03 | Establish a conventional CNN baseline. |
| O04 | Implement ImageNet-pretrained MobileNetV2 and EfficientNetB0. |
| O05 | Compare frozen feature extraction and selective fine-tuning. |
| O06 | Measure the effect of class weighting on imbalanced classification. |
| O07 | Measure the effect of hair removal using a matched experiment. |
| O08 | Select and evaluate models using a consistent, leakage-controlled protocol. |
| O09 | Explain predictions qualitatively and examine confident errors. |
| O10 | Produce reproducible code, experiment records and concise documentation. |

## 3. Dataset and model scope

Use the original HAM10000 RGB JPEGs and accompanying metadata from [the Kaggle dataset](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000); cite the [original dataset paper](https://doi.org/10.1038/sdata.2018.161). Do not use the low-resolution MNIST CSV variants or NIH ChestX-ray14.

| Class code | Diagnostic category | Original image count |
|---|---|---:|
| `akiec` | Actinic keratoses / intraepithelial carcinoma | 327 |
| `bcc` | Basal cell carcinoma | 514 |
| `bkl` | Benign keratosis-like lesions | 1,099 |
| `df` | Dermatofibroma | 115 |
| `mel` | Melanoma | 1,113 |
| `nv` | Melanocytic nevi | 6,705 |
| `vasc` | Vascular lesions | 142 |
| **Total** | | **10,015** |

Counts describe the source dataset, not audited or split counts. Metadata identifies approximately 7,470 lesions before duplicate reconciliation. Use approximately 70:15:15 training/validation/test partitions, stratified by resolved lesion/duplicate group, with seed 42. Do not claim patient-level disjointness. Input shape is 224 × 224 × 3; output is a seven-class probability vector and predicted class.

| Model | Purpose | Initialization |
|---|---|---|
| Custom CNN | Conventional baseline | Random |
| MobileNetV2 | Lightweight transfer learning | ImageNet |
| EfficientNetB0 | Compact alternative transfer learning backbone | ImageNet |

The seven core configurations E01–E07 and exact controls are defined in [Document 02](02_Technical_Design_and_Methodology.md#7-experimental-design). Their validation results are recorded individually. Only E01 and the selected final model are evaluated on the locked test split after selection.

## 4. Functional requirements

| ID | Requirement | Verification |
|---|---|---|
| FR01 | Ingest original images and metadata; audit image IDs, labels, lesion IDs, file integrity and duplicates. | Audit accounts for all source rows and explains every exclusion or resolution. |
| FR02 | Create reproducible, approximately stratified group-disjoint partitions. | Persistent manifests; no confirmed group/image overlap; all seven classes represented in each split. |
| FR03 | Support standard RGB processing and DullRazor-inspired hair removal. | Both configurations produce valid model inputs; before/mask/after examples reviewed. |
| FR04 | Supply model-specific normalization and training-only augmentation through a reusable `tf.data` pipeline. | Shape, range, label mapping and deterministic evaluation checks pass. |
| FR05 | Implement the custom CNN, MobileNetV2 and EfficientNetB0 with a common classification head. | Forward passes produce seven finite probabilities summing approximately to one. |
| FR06 | Support scratch training, frozen feature extraction and selective fine-tuning. | Histories and checkpoints exist; trainable layers and BatchNorm behavior verified. |
| FR07 | Support training-only balanced class weights and controlled hair-removal comparison. | Matched E06/E07 records demonstrate changed factor and correct applied weights/preprocessing. |
| FR08 | Execute E01–E07 and select by validation macro-F1. | Seven complete validation records; final configuration locked before test evaluation. |
| FR09 | Evaluate E01 and the selected model on unseen test data with required metrics. | Test records and plots match the frozen test manifest and model IDs. |
| FR10 | Generate Grad-CAM and analyze correct, incorrect and confident incorrect predictions. | Labeled examples with correct model/preprocessing and written limitations. |
| FR11 | Provide single-image inference using the selected checkpoint. | Valid image yields predicted class and seven probabilities; invalid input yields a clear error. |
| FR12 | Document setup, methods, results and reproduction instructions. | README, final PDF report and explanation script contain measured rather than fabricated results. |

## 5. Non-functional requirements

| ID | Requirement | Acceptance evidence |
|---|---|---|
| NFR01 | Evaluation integrity | Zero confirmed group overlap; test data not used for fitting, early stopping or selection. |
| NFR02 | Reproducibility | Fixed seed, persisted manifests, class mapping, configuration, package versions, checkpoint and result identifiers. Identical split regenerated from unchanged audited inputs. |
| NFR03 | Feasibility | Local development and cloud GPU training; batch size 32 or documented fallback to 16; no full dataset required in RAM. |
| NFR04 | Maintainability | Shared data/model/training/evaluation functions; relative/configurable paths; no duplicated model-specific training scripts. |
| NFR05 | Reliability | Lightweight automated checks for data, preprocessing, shapes, class weights, metrics and inference; clear errors for missing or invalid inputs. |
| NFR06 | Traceability | Every experiment linked to data split, configuration, checkpoint, training history and validation metrics. |
| NFR07 | Responsible use | Academic-use disclaimer in README/report/inference; no clinical recommendations, claims of patient-level independence or clinical validation. |

## 6. Technology stack

| Component | Selected technology |
|---|---|
| Language and development | Python, VS Code |
| Deep learning | TensorFlow/Keras, `tf.data` |
| Image processing | OpenCV |
| Data and metrics | NumPy, Pandas, scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Explainability | Grad-CAM |
| Training | Colab or Kaggle GPU; availability and compatible runtime TBD |
| Version control | Git/GitHub |
| Experiment records | CSV, JSON and `.keras` checkpoints |

## 7. Scope boundaries

| Mandatory | Optional only after core completion | Excluded |
|---|---|---|
| HAM10000, audit and fixed manifests | CLAHE as separate experiment | NIH ChestX-ray14 and other datasets |
| Standard and DullRazor-inspired processing | ResNet50 | Transformers, ensembles |
| Custom CNN, MobileNetV2, EfficientNetB0 | Additional random seeds | Synthetic data, SMOTE |
| Feature extraction, selective fine-tuning | Matched-backbone scratch comparison | Segmentation, multimodal fusion |
| Class weighting and seven core configurations | Simple prediction UI | Advanced losses, extensive tuning |
| Evaluation, Grad-CAM, inference | | APIs, databases, deployment, complex MLOps |
| Source code and documentation | | Clinical diagnosis or clinical validation |

Optional experiments do not form part of E01–E07 or the completion criteria. No additional feature should delay the mandatory work.

## 8. Deliverables and acceptance criteria

| ID | Deliverable | Required evidence for acceptance |
|---|---|---|
| D01 | Audited dataset and manifests | Audit summary, EDA plots, documented exclusions, three manifests, zero confirmed overlaps and all classes present. |
| D02 | Medical preprocessing | Reusable standard and hair-removal pipelines; representative original/mask/processed examples; valid 224 × 224 RGB outputs. |
| D03 | Model implementation | Three architectures, working training pipeline, best `.keras` checkpoint and history for each E01–E07 configuration. |
| D04 | Experiments and evaluation | Seven validation records, matched comparisons, selection record, E01/final test metrics, learning curves, confusion matrices, ROC curves and comparison plots. |
| D05 | Explainability and inference | Grad-CAM examples, confident failure analysis, final checkpoint and working single-image inference script. |
| D06 | Documentation | GitHub-ready source, README, concise final PDF report and project explanation script; instructions and results agree with saved artifacts. |

Success requires every mandatory deliverable and FR/NFR verification above, not a prescribed accuracy score. See [Roadmap](03_Implementation_Roadmap.md) for phase-specific completion gates.

### Performance aspirations (not acceptance gates)

| Metric | Aspiration |
|---|---:|
| Test accuracy | 70–80% |
| Macro-F1 | ≥ 0.60 |
| Balanced accuracy | ≥ 65% |
| Macro one-vs-rest ROC-AUC | ≥ 0.90 |
| Melanoma recall | ≥ 70% |

Zero confirmed group overlap is a strict integrity requirement, not a performance aspiration. All performance values above are planning targets, not measured results or guarantees. A negative ablation finding is acceptable if the experiment is valid and transparently reported.

## 9. Constraints and limitations

- HAM10000 is imbalanced; original `nv` frequency is about 67%. Accuracy alone is insufficient.
- Rare classes may have few validation/test images. Report support and avoid strong conclusions from small samples.
- Lesion/confirmed duplicate grouping does not establish patient-level independence or eliminate unknown duplicates.
- A single fixed seed and one internal split limit uncertainty and generalization claims; external clinical validation is not included.
- Comparing a custom CNN with pretrained architectures does not isolate the causal effect of pretraining. Sequential ablations do not establish all factor interactions.
- Hair removal can distort useful visual structures; keep it only if supported by validation, while documenting its effects either way.
- Softmax scores are not calibrated clinical risk estimates; Grad-CAM is qualitative, not proof of diagnostic reasoning.
- Final audited counts, package versions, cloud GPU availability, measured runtime and model performance are TBD during implementation.

## 10. Scope change control

This is the Stage 0D baseline. Necessary adjustments (e.g., batch size or environment compatibility) must be documented with rationale, impact on fair comparisons and updated configuration. Do not change the dataset, experiment matrix, evaluation boundary or mandatory deliverables silently. All work remains pending until the corresponding roadmap acceptance gates are met.
