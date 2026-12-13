import copy

import torch
from sklearn.metrics import recall_score, fbeta_score


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def validate_one_epoch(model, loader, criterion, device):
    """Run one validation epoch (no gradient updates).

    Returns (avg_loss, accuracy, all_preds, all_labels). Predictions and
    labels are returned as plain lists so per-class metrics can be computed
    afterward (recall/F2 can't be averaged batch-by-batch the way
    loss/accuracy can).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, all_preds, all_labels


def compute_recall(labels, preds, num_classes=3):
    """Per-class recall as an array, e.g. [recall_normal, recall_no_opacity, recall_opacity].

    Argument order matters: (y_true, y_pred). Swapping them silently returns
    per-class precision instead.
    """
    return recall_score(labels, preds, labels=list(range(num_classes)), average=None, zero_division=0)


def compute_f2(labels, preds, target_class=2):
    """F2 score for one class (default: Lung Opacity, class 2).

    beta=2 weights recall ~4x more than precision: missing pneumonia is
    penalised heavily, but predicting Lung Opacity for everything still
    costs precision, so the score can't be gamed the way recall alone can.
    """
    return float(fbeta_score(labels, preds, beta=2, labels=[target_class],
                             average=None, zero_division=0)[0])


def train_model(model, train_loader, val_loader, optimizer, criterion, device,
                num_epochs=5, save_path=None, patience=None):
    """Train for multiple epochs with best-epoch checkpointing and optional early stopping.

    Model selection metric: Lung Opacity F2 (class 2), not accuracy.
      - The best epoch's weights are kept in memory, written to `save_path`
        (if given), and loaded back into the model at the end, so the
        model you're left with is the best epoch, not the last one.
      - `patience`: stop after this many epochs without LO F2 improvement.
        None disables early stopping (runs all `num_epochs`).

    Returns `history`, a dict of per-epoch lists (safe to concatenate across
    progressive-unfreeze stages). Best epoch = argmax of history['val_f2_lo'].
    """
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'val_recall_per_class': [],   # [Normal, No Opacity, Lung Opacity] per epoch
        'val_recall_lo': [],          # Lung Opacity recall per epoch
        'val_f2_lo': [],              # Lung Opacity F2 per epoch (selection metric)
    }
    best_f2 = -1.0
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_preds, val_labels = validate_one_epoch(model, val_loader, criterion, device)

        recalls = compute_recall(val_labels, val_preds)
        lo_recall = float(recalls[2])
        lo_f2 = compute_f2(val_labels, val_preds)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_recall_per_class'].append(recalls.tolist())  # NumPy -> list, JSON-safe
        history['val_recall_lo'].append(lo_recall)
        history['val_f2_lo'].append(lo_f2)

        # Best-epoch checkpoint. deepcopy is required: state_dict() returns
        # live references that keep changing as training continues
        improved = lo_f2 > best_f2
        if improved:
            best_f2, best_epoch = lo_f2, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            if save_path is not None:
                torch.save(best_state, save_path)
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch+1}/{num_epochs} — "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
              f"LO Recall: {lo_recall:.4f}, LO F2: {lo_f2:.4f}"
              f"{'  <- best' if improved else ''}")

        # Early stopping on LO F2
        if patience is not None and epochs_without_improvement >= patience:
            print(f"Early stopping: no LO F2 improvement for {patience} epoch(s).")
            break

    # Restore the best epoch's weights (fixes the final-epoch checkpoint bug)
    model.load_state_dict(best_state)
    print(f"Best epoch: {best_epoch} (LO F2 = {best_f2:.4f})"
          f"{f' -> saved to {save_path}' if save_path else ''}")
    return history
