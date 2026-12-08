"""Phase 1 synthetic smoke check; never trains on HAM10000."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "tensorflow": "tensorflow", "keras": "keras", "numpy": "numpy",
    "pandas": "pandas", "opencv": "cv2", "scikit-learn": "sklearn",
    "matplotlib": "matplotlib", "seaborn": "seaborn",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def same_device(expected, actual):
    """Compare TensorFlow device type and index, not raw device strings."""
    import tensorflow as tf

    expected_spec = tf.DeviceSpec.from_string(expected)
    actual_spec = tf.DeviceSpec.from_string(actual)
    return (
        expected_spec.device_type == actual_spec.device_type
        and expected_spec.device_index == actual_spec.device_index
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=["local", "kaggle"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/defaults.json")
    parser.add_argument("--dataset-root", type=Path)
    args = parser.parse_args()
    # Set backend and hide GPUs for the local process BEFORE importing TensorFlow.
    os.environ["KERAS_BACKEND"] = "tensorflow"
    if args.runtime == "local":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    report_path = ROOT / "results" / f"environment_{args.runtime}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "runtime": args.runtime, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(), "status": "FAILED", "checks": {},
        "free_disk_gib": round(shutil.disk_usage(ROOT).free / 1024**3, 2),
    }

    def passed(name, detail=True):
        report["checks"][name] = {"status": "PASSED", "detail": detail}
        print(f"PASS: {name}: {detail}", flush=True)

    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        report["config_sha256"] = sha256(args.config)
        report["smoke_script_sha256"] = sha256(Path(__file__))
        seed = int(config["seed"])
        require(len(config["dataset"]["class_mapping"]) == 7, "Expected seven classes")
        require(sorted(config["dataset"]["class_mapping"].values()) == list(range(7)), "Invalid class indices")
        require(math.isclose(sum(config["dataset"]["split_ratios"].values()), 1.0), "Invalid split ratios")
        passed("configuration", {"seed": seed, "config_sha256": report["config_sha256"]})

        imported = {name: importlib.import_module(module) for name, module in PACKAGES.items()}
        if args.runtime == "local":
            imported["pytest"] = importlib.import_module("pytest")
        report["package_versions"] = {name: getattr(module, "__version__", "unknown") for name, module in imported.items()}
        report["distribution_versions"] = {}
        for name in ["tensorflow", "keras", "numpy", "pandas", "opencv-python", "opencv-python-headless", "scikit-learn", "matplotlib", "seaborn", "pytest"]:
            try:
                report["distribution_versions"][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                report["distribution_versions"][name] = None
        passed("imports", report["package_versions"])
        tf, np, cv2 = imported["tensorflow"], imported["numpy"], imported["opencv"]
        report["tensorflow_cuda_build"] = bool(tf.test.is_built_with_cuda())
        report["tensorflow_build_info"] = dict(tf.sysconfig.get_build_info())
        gpus = tf.config.list_physical_devices("GPU")
        report["detected_gpus"] = [str(gpu) for gpu in gpus]
        if args.runtime == "kaggle":
            require(bool(gpus), "Kaggle GPU not detected; enable GPU and start a fresh session")
            idx = int(config["runtime"]["cloud_gpu_index"])
            require(0 <= idx < len(gpus), "Configured GPU unavailable")
            tf.config.set_visible_devices([gpus[idx]], "GPU")
            tf.config.experimental.set_memory_growth(gpus[idx], True)
            report["selected_gpu"] = tf.config.experimental.get_device_details(gpus[idx])
            if shutil.which("nvidia-smi"):
                report["nvidia_smi"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False).stdout
            device = "/GPU:0"
        else:
            device = "/CPU:0"
        tf.keras.utils.set_random_seed(seed)
        passed("device_selection", device)
        with tf.device(device):
            value = tf.matmul(tf.constant([[1.0, 2.0]]), tf.constant([[3.0], [4.0]]))
            np.testing.assert_allclose(value.numpy(), [[11.0]])
            require(same_device(device, value.device), f"Tensor executed on unexpected device: {value.device}")
        passed("tensor_execution", {"result": value.numpy().tolist(), "device": value.device})
        # OpenCV synthetic RGB operation, independent of medical preprocessing.
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        require(gray.shape == (16, 16), "Unexpected OpenCV output shape")
        passed("opencv_operation")

        # No real data or actual project architecture; eight synthetic samples only.
        rng = np.random.default_rng(seed)
        x = rng.random((8, 16, 16, 3), dtype=np.float32)
        y = np.arange(8, dtype=np.int32) % 7
        with tf.device(device):
            model = tf.keras.Sequential([
                tf.keras.Input(shape=(16, 16, 3)),
                tf.keras.layers.Conv2D(4, 3, activation="relu"),
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(7, activation="softmax"),
            ])
            model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
            before = [w.numpy().copy() for w in model.trainable_weights]
            history = model.fit(x, y, batch_size=4, epochs=1, verbose=2)
            losses = history.history["loss"]
            require(all(math.isfinite(float(v)) for v in losses), "Non-finite loss")
            require(any(not np.array_equal(a, b.numpy()) for a, b in zip(before, model.trainable_weights)), "No trainable weight changed")
            predictions = model(x, training=False).numpy()
            require(predictions.shape == (8, 7) and np.isfinite(predictions).all(), "Invalid model output")
            np.testing.assert_allclose(predictions.sum(axis=1), 1.0, atol=1e-5)
            weight_device = model.trainable_weights[0].value.device
            require(same_device(device, weight_device), f"Unexpected model weight device: {weight_device}")
        passed("synthetic_training", {"loss": float(losses[-1]), "prediction_shape": list(predictions.shape), "weight_device": weight_device})

        model_path = ROOT / "results" / "smoke" / f"{args.runtime}_smoke.keras"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with tf.device(device):
            model.save(model_path)
            restored = tf.keras.models.load_model(model_path, compile=False)
            restored_predictions = restored(x, training=False).numpy()
        np.testing.assert_allclose(predictions, restored_predictions, rtol=1e-5, atol=1e-6)
        passed("keras_save_reload", {"file": str(model_path.relative_to(ROOT)), "sha256": sha256(model_path), "max_abs_prediction_diff": float(np.max(np.abs(predictions - restored_predictions)))})

        if args.runtime == "kaggle":
            dataset_root = args.dataset_root or Path(config["paths"]["kaggle_dataset_root"])
            dataset_metadata = dataset_root / config["dataset"]["metadata_filename"]
            require(dataset_metadata.is_file(), f"Dataset metadata missing: {dataset_metadata}")
            # Phase 1 access only: do not read or audit the complete dataset.
            passed("dataset_access", str(dataset_metadata))
        else:
            report["checks"]["dataset_access"] = {"status": "NOT_REQUIRED", "detail": "Local dataset acquisition is Phase 2"}
        report["status"] = "PASSED"
    except Exception as exc:
        report["error"] = str(exc)
        traceback.print_exc()
    finally:
        report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"\nENVIRONMENT SMOKE CHECK: {report['status']}")
        print(f"Report: {report_path}")
    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
