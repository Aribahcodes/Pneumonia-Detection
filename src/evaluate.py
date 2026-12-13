"""Evaluation utilities: predictions, confusion matrix, classification report, ROC curves.

Used by notebooks/04_evaluation_metrics.ipynb. Run on the val split while
iterating; touch the test split exactly once, for the final reported numbers.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (auc, classification_report, confusion_matrix,
                             fbeta_score, roc_curve)

from src.model import build_model

CLASS_NAMES = ['Normal', 'No Opacity / Not Normal', 'Lung Opacity']


def load_model(checkpoint_path, device, num_classes=3):
    """Rebuild DenseNet121 and load saved weights from `checkpoint_path`.

    freeze_backbone doesn't matter at inference: it only controls which
    weights train, and every weight is overwritten by the checkpoint.
    """
    model = build_model(num_classes, freeze_backbone=False)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, loader, device):
    """Run the model over a loader.

    Returns (labels, preds, probs) as NumPy arrays:
      labels: (N,) true class ids
      preds:  (N,) argmax predicted class ids
      probs:  (N, num_classes) softmax probabilities, needed for ROC curves
    """
    model.eval()
    all_labels, all_probs = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_labels.append(np.asarray(labels))
    labels = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    preds = probs.argmax(axis=1)
    return labels, preds, probs


def compute_metrics(labels, preds, probs, class_names=CLASS_NAMES):
    """All headline numbers in one JSON-safe dict."""
    n = len(class_names)
    report = classification_report(labels, preds, labels=list(range(n)),
                                   target_names=class_names, output_dict=True,
                                   zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(n)))
    roc_auc = {}
    for c, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(labels == c, probs[:, c])
        roc_auc[name] = float(auc(fpr, tpr))
    return {
        'n_samples': int(len(labels)),
        'accuracy': float(report['accuracy']),
        'lo_f2': float(fbeta_score(labels, preds, beta=2, labels=[2],
                                   average=None, zero_division=0)[0]),
        'per_class': {name: {k: float(report[name][k])
                             for k in ('precision', 'recall', 'f1-score', 'support')}
                      for name in class_names},
        'macro_avg': {k: float(v) for k, v in report['macro avg'].items()},
        'roc_auc_ovr': roc_auc,
        'confusion_matrix': cm.tolist(),   # rows = true class, cols = predicted class
    }


def print_report(labels, preds, class_names=CLASS_NAMES):
    """Human-readable classification report."""
    print(classification_report(labels, preds, labels=list(range(len(class_names))),
                                target_names=class_names, digits=3, zero_division=0))


def plot_confusion_matrix(labels, preds, class_names=CLASS_NAMES, title='Confusion Matrix',
                          save_path=None):
    """Two panels: raw counts, and row-normalised (each row = recall for that true class)."""
    n = len(class_names)
    cm = confusion_matrix(labels, preds, labels=list(range(n)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, mat, fmt, sub in [(axes[0], cm, 'd', 'Counts'),
                              (axes[1], cm_norm, '.2f', 'Row-normalised (recall)')]:
        im = ax.imshow(mat, cmap='Blues')
        ax.set_xticks(range(n), class_names, rotation=20, ha='right')
        ax.set_yticks(range(n), class_names)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(sub)
        thresh = mat.max() / 2
        for i in range(n):
            for j in range(n):
                ax.text(j, i, format(mat[i, j], fmt), ha='center', va='center',
                        color='white' if mat[i, j] > thresh else 'black')
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return cm


def plot_roc_curves(labels, probs, class_names=CLASS_NAMES, title='ROC Curves (one-vs-rest)',
                    save_path=None):
    """One ROC curve per class, each treating that class as positive vs the rest."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for c, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(labels == c, probs[:, c])
        ax.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc(fpr, tpr):.3f})')
    ax.plot([0, 1], [0, 1], ls='--', c='gray', lw=1, label='Chance')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def save_metrics(metrics, path):
    """Write the metrics dict to JSON (creates the parent folder if needed)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)
