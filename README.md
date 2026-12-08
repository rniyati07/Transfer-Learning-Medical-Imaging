# Transfer Learning for Skin Lesion Classification Using HAM10000

Academic project investigating transfer learning and medical image preprocessing for seven-class dermoscopic image classification. This repository is not a clinical diagnostic tool.

## Project scope

Custom CNN, ImageNet MobileNetV2 and EfficientNetB0; seven controlled configurations E01–E07; lesion/confirmed-duplicate group-disjoint splits; class weighting; DullRazor-inspired hair removal; validation macro-F1 selection; locked baseline/final test evaluation; Grad-CAM.

See the authoritative planning documents:

- [Scope and requirements](docs/01_Project_Scope_and_Requirements.md)
- [Technical design and methodology](docs/02_Technical_Design_and_Methodology.md)
- [Implementation roadmap](docs/03_Implementation_Roadmap.md)

## Environment

Local development: Windows, VS Code, Python 3.13 virtual environment, CPU. Primary training: Kaggle GPU; Google Colab is a fallback. Candidate package pins in `requirements.txt` must pass installation and smoke checks before being considered verified. Use one GPU initially. No local CUDA installation is required.

From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python scripts/check_environment.py --runtime local
```

For Kaggle, attach the original [HAM10000 dataset](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000), enable GPU, transfer the same `config/defaults.json` and `scripts/check_environment.py`, and run from the transferred repository root:

```bash
python scripts/check_environment.py --runtime kaggle
```

The smoke test checks imports, tensor execution, tiny synthetic model training and `.keras` save/load equivalence. It writes `results/environment_local.json` or `results/environment_kaggle.json` plus a temporary-purpose model under `results/smoke/`. Kaggle additionally checks metadata access. The final combined `results/environment.json` is produced after reviewing both reports in Phase 1F. The smoke model is not a project experiment.

Paths and proposed defaults are in `config/defaults.json`. Relative paths are resolved from the repository root. Hair-removal settings, fine-tuning boundaries and LR-reduction details remain unset until their respective phases.

## Progress

Stage 0 planning complete. Phase 1 setup and environment verification in progress; no real dataset processing, model experiment or measured classification performance yet. Subsequent work follows the implementation roadmap.

Do not commit raw images, large checkpoints, secrets or virtual environments. Retain experiment records and accessible copies of necessary artifacts.
