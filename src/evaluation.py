"""Fixed seven-class image-level metrics, shared by all experiments."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)

CLASSES = ('akiec','bcc','bkl','df','mel','nv','vasc')
LABELS = np.arange(7)


def classification_metrics(y_true, probabilities):
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=np.float64)
    if (y.ndim != 1 or not len(y) or not np.issubdtype(y.dtype, np.integer)
            or not np.isin(y, LABELS).all() or p.shape != (len(y), 7)):
        raise ValueError('Invalid labels or probability shape')
    if (not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1., atol=1e-5, rtol=0)):
        raise ValueError('Invalid probability values or row sums')
    pred = p.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=LABELS, zero_division=0)
    auc = [float(roc_auc_score(y == i, p[:, i])) if 0 < support[i] < len(y)
           else None for i in LABELS]
    return {'images':len(y), 'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1.mean()),
            'balanced_accuracy':float(recall.mean()) if np.all(support) else None,
            'macro_ovr_auc':float(np.mean(auc)) if all(a is not None for a in auc) else None,
            'auc_undefined_reason':None if all(a is not None for a in auc) else 'One or more classes lack positive or negative examples',
            'per_class':{c:{'precision':float(precision[i]),'recall':float(recall[i]),
                            'f1':float(f1[i]),'support':int(support[i]),'ovr_auc':auc[i]}
                         for i,c in enumerate(CLASSES)},
            'confusion_matrix':confusion_matrix(y,pred,labels=LABELS).tolist()}


def collect_predictions(model, dataset, expected_labels=None):
    """Single ordered inference pass; labels and predictions come from same batches."""
    ys, ps = [], []
    for images, labels in dataset:
        ys.append(np.asarray(labels))
        ps.append(np.asarray(model(images, training=False)))
    if not ys:
        raise ValueError('Empty evaluation dataset')
    y, p = np.concatenate(ys), np.concatenate(ps)
    if expected_labels is not None:
        np.testing.assert_array_equal(y, np.asarray(expected_labels))
    return y, p
