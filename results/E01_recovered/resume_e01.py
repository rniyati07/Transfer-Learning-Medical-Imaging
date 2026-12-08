"""Resume verified E01 epoch 18 without modifying original experiment files."""
from pathlib import Path
import os
import shutil
import time
import json
import traceback
import numpy as np
import pandas as pd
import tensorflow as tf
from scripts.train import configure_runtime, check_phase5
from src.data_pipeline import Pipeline, digest, read_json
from src.evaluation import collect_predictions, classification_metrics
from src.training import FullValidation, learning_curves, write_json, parameter_counts

ROOT = Path.cwd()
original = ROOT / 'results/E01'
source = ROOT / 'checkpoints/E01.keras'
out = ROOT / 'results/E01_recovered'
checkpoint = ROOT / 'checkpoints/E01_recovered.keras'
assert not out.exists() and not checkpoint.exists(), 'Recovery artifacts already exist; preserve them before retrying.'
configure_runtime()
cfg = read_json(original / 'config.json')
policy = cfg['training_policy']
assert cfg['experiment'] == 'E01' and not cfg['smoke'] and cfg['batch_size'] == 32
assert cfg['class_weight'] is None and policy['baseline']['max_epochs'] == 25
assert policy['baseline']['preprocessing'] == 'standard'
assert not cfg['test_loader_called']
for name, expected_hash in cfg['input_sha256'].items():
    assert digest(ROOT / name) == expected_hash, name
history = pd.read_csv(original / 'history.csv')
assert history['epoch'].tolist() == list(range(18))
assert history['val_macro_f1'].idxmax() == 17
history['epoch'] += 1  # interrupted CSVLogger uses zero-based epochs
old_best = float(history.iloc[-1]['val_macro_f1'])
source_hash = digest(source)
original_history_hash = digest(original / 'history.csv')
pipe = Pipeline(ROOT, cfg['dataset_root'])
check_phase5(pipe)
train = pipe.training_dataset('train', 'standard', 32)
val = pipe.training_dataset('val', 'standard', 32)
expected = np.array([int(r['label_id']) for r in pipe.training_rows('val')], dtype=np.int32)
assert len(expected) == 1502 and int(tf.data.experimental.cardinality(train)) == 220
assert int(tf.data.experimental.cardinality(val)) == 47
model = tf.keras.models.load_model(source, compile=True)
assert type(model.optimizer).__name__ == 'Adam'
assert int(model.optimizer.iterations.numpy()) == 3960
assert np.isclose(float(model.optimizer.learning_rate.numpy()), .00025, rtol=0, atol=1e-9)
y, p = collect_predictions(model, val, expected)
initial = classification_metrics(y, p)
assert abs(initial['macro_f1'] - old_best) < 1e-6
assert abs(initial['accuracy'] - float(history.iloc[-1]['val_accuracy'])) < 1e-6
assert parameter_counts(model) == cfg['parameters']

# Start with the verified epoch-18 model as the incumbent, even if no later epoch improves.
out.mkdir(parents=True)
shutil.copy2(source, checkpoint)
shutil.copy2(original / 'model_summary.txt', out / 'model_summary.txt')
shutil.copy2(Path(__file__), out / 'resume_e01.py')
write_json(out / 'config.json', {**cfg, 'status': 'RUNNING_RECOVERY', 'checkpoint': 'checkpoints/E01_recovered.keras'})
full = FullValidation(val, expected)
full.best_epoch, full.best_score, full.best_predictions = 18, old_best, p.copy()

class ContinuationPolicy(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.early_wait = self.lr_wait = 0  # epoch 18 was a strict improvement

    def on_epoch_end(self, epoch, logs=None):
        if full.best_epoch == epoch + 1:
            self.model.save(checkpoint)
            self.early_wait = self.lr_wait = 0
            print(f'Saved improved checkpoint at epoch {epoch + 1}', flush=True)
        else:
            self.early_wait += 1
            self.lr_wait += 1
            if self.lr_wait >= policy['lr_reduction_patience']:
                lr = float(self.model.optimizer.learning_rate.numpy())
                if lr > policy['min_learning_rate']:
                    new_lr = max(lr * policy['lr_reduction_factor'], policy['min_learning_rate'])
                    self.model.optimizer.learning_rate.assign(new_lr)
                    self.lr_wait = 0
                    print(f'Reduced LR to {new_lr:.8g}', flush=True)
            if self.early_wait >= policy['early_stopping_patience']:
                self.model.stop_training = True
                print('Early stopping triggered', flush=True)

        # Persist combined one-based history after each completed resumed epoch.
        combined = pd.concat([history, pd.DataFrame(full.records)], ignore_index=True)
        tmp = out / 'history.tmp.csv'
        combined.to_csv(tmp, index=False)
        os.replace(tmp, out / 'history.csv')

try:
    print('E01 RECOVERY: starting at epoch 19; original checkpoint preserved', flush=True)
    start = time.perf_counter()
    model.fit(train, validation_data=val, initial_epoch=18, epochs=25,
              callbacks=[full, ContinuationPolicy()], verbose=2)
    resume_seconds = time.perf_counter() - start
    combined = pd.read_csv(out / 'history.csv')
    assert combined['epoch'].tolist() == list(range(1, len(combined)+1))
    assert 18 < len(combined) <= 25
    best_row = combined.loc[combined['val_macro_f1'].idxmax()]
    assert int(best_row['epoch']) == full.best_epoch
    best = tf.keras.models.load_model(checkpoint, compile=False)
    y, p = collect_predictions(best, val, expected)
    metrics = classification_metrics(y, p)
    assert abs(metrics['macro_f1'] - full.best_score) < 1e-6
    np.testing.assert_allclose(full.best_predictions, p, atol=1e-6, rtol=1e-5)
    assert metrics['images'] == 1502 and all(c['support'] > 0 for c in metrics['per_class'].values())
    assert digest(source) == source_hash and digest(original / 'history.csv') == original_history_hash
    learning_curves(combined.to_dict('records'), out / 'learning_curves.png')
    recovery = {'interrupted_after_epoch': 18, 'resumed_from_epoch': 19,
                'source_checkpoint_sha256': source_hash, 'source_history_sha256': original_history_hash,
                'optimizer_iterations_restored': 3960, 'starting_learning_rate': .00025,
                'recovery_script_sha256': digest(Path(__file__)),
                'original_fit_seconds': None, 'resumed_fit_seconds': resume_seconds,
                'limitation': 'Shuffle, augmentation and dropout RNG state not exactly restored; not an uninterrupted run.'}
    metrics.update({'status': 'PASSED', 'experiment': 'E01', 'batch_size': 32,
                    'best_epoch': full.best_epoch, 'epochs_completed': len(combined),
                    'selected_val_macro_f1': float(full.best_score),
                    'validation_loss': float(best_row['val_loss']), 'fit_seconds': None,
                    'checkpoint_reloaded': True,
                    'reload_prediction_max_abs_diff': float(np.max(np.abs(full.best_predictions-p))),
                    'parameters': cfg['parameters'], 'checkpoint_sha256': digest(checkpoint),
                    'input_sha256': cfg['input_sha256'], 'test_loader_called': False, 'recovery': recovery})
    write_json(out / 'validation_metrics.json', metrics)
    write_json(out / 'config.json', {**cfg, 'status': 'PASSED', 'checkpoint': 'checkpoints/E01_recovered.keras',
                                    'checkpoint_sha256': digest(checkpoint), 'recovery': recovery})
    print(f"E01 RECOVERY: PASSED | epochs {len(combined)} | best epoch {full.best_epoch} | macro-F1 {metrics['macro_f1']:.6f}")
except Exception:
    record = read_json(out / 'config.json')
    record.update(status='FAILED_RECOVERY', error=traceback.format_exc())
    write_json(out / 'config.json', record)
    raise
