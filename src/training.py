"""Reusable training utilities; full-validation callback, earliest best checkpoint."""
import csv
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from src.evaluation import classification_metrics, collect_predictions


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def parameter_counts(model):
    return {'total':int(model.count_params()),
            'trainable':sum(int(np.prod(w.shape)) for w in model.trainable_weights),
            'non_trainable':sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)}


def compile_model(model, learning_rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')],
                  jit_compile=False)


class FullValidation(tf.keras.callbacks.Callback):
    def __init__(self, dataset, expected_labels=None):
        super().__init__()
        self.dataset = dataset
        self.expected_labels = expected_labels
        self.records = []
        self.best_epoch = None
        self.best_score = -np.inf
        self.best_predictions = None

    def on_epoch_begin(self, epoch, logs=None):
        self.lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            raise RuntimeError('Keras did not supply epoch logs')
        y, p = collect_predictions(self.model, self.dataset, self.expected_labels)
        m = classification_metrics(y,p)
        logs['val_macro_f1'] = m['macro_f1']
        if m['balanced_accuracy'] is not None:
            logs['val_balanced_accuracy'] = m['balanced_accuracy']
        if m['macro_ovr_auc'] is not None:
            logs['val_macro_ovr_auc'] = m['macro_ovr_auc']
        logs['epoch_learning_rate'] = self.lr
        for key in ('loss','val_loss','accuracy','val_accuracy','val_macro_f1'):
            if key not in logs or not np.isfinite(float(logs[key])):
                raise RuntimeError(f'Invalid epoch metric: {key}')
        self.records.append({'epoch':epoch+1, **{k:float(v) for k,v in logs.items()}})
        if m['macro_f1'] > self.best_score:
            self.best_epoch = epoch+1
            self.best_score = m['macro_f1']
            self.best_predictions = p.copy()
        print(f"Full validation: macro-F1={m['macro_f1']:.6f}; best epoch={self.best_epoch}", flush=True)


def fit_and_verify(model, train, val, expected_labels, cfg, checkpoint, result_dir, epochs,
                   class_weight=None):
    """Only train/validation datasets accepted by caller; reload best after fitting."""
    checkpoint, result_dir = Path(checkpoint), Path(result_dir)
    cb = FullValidation(val, expected_labels)
    callbacks = [cb,
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_macro_f1',
            mode='max', save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_macro_f1',mode='max',
            min_delta=0.,patience=cfg['early_stopping_patience'],restore_best_weights=False,verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_macro_f1',mode='max',
            min_delta=0.,patience=cfg['lr_reduction_patience'],factor=cfg['lr_reduction_factor'],
            min_lr=cfg['min_learning_rate'],verbose=1),
        tf.keras.callbacks.CSVLogger(str(result_dir/'history.csv'))]
    start = time.perf_counter()
    model.fit(train, validation_data=val, epochs=epochs, callbacks=callbacks,
              class_weight=class_weight, verbose=2)
    duration = time.perf_counter()-start
    if cb.best_epoch is None or not checkpoint.is_file():
        raise RuntimeError('No best checkpoint saved')
    best = tf.keras.models.load_model(checkpoint, compile=False)
    y,p = collect_predictions(best,val,expected_labels)
    metrics = classification_metrics(y,p)
    if abs(metrics['macro_f1'] - cb.best_score) > 1e-10:
        raise RuntimeError('Reloaded checkpoint macro-F1 differs from selected epoch')
    # Compare the full ordered predictions from the selected epoch to its reload.
    pred1, pred2 = cb.best_predictions, p
    np.testing.assert_allclose(pred1,pred2,atol=1e-6,rtol=1e-5)
    # Preserve the actual callback records (learning rate used, not the next epoch's LR).
    keys = list(dict.fromkeys(k for record in cb.records for k in record))
    with (result_dir/'history.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(cb.records)
    metrics.update({'validation_loss':cb.records[cb.best_epoch-1]['val_loss'],
                    'best_epoch':cb.best_epoch,'epochs_completed':len(cb.records),
                    'selected_val_macro_f1':float(cb.best_score),'fit_seconds':duration,
                    'reload_prediction_max_abs_diff':float(np.max(np.abs(pred1-pred2))),
                    'checkpoint_reloaded':True})
    return metrics,cb.records,best


def learning_curves(records,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs=[r['epoch'] for r in records]
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,keys,title in zip(axes,[('loss','val_loss'),('accuracy','val_accuracy'),('val_macro_f1','val_balanced_accuracy')],
                             ['Cross-entropy','Accuracy','Validation selection metrics']):
        for k in keys:
            if k in records[0]: ax.plot(epochs,[r[k] for r in records],marker='.',label=k)
        ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
