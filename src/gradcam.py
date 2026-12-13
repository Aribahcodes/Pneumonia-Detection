"""Grad-CAM for the DenseNet121 pneumonia classifier, written by hand (no hooks).

Used by notebooks/05_gradcam_explainability.ipynb (and later the Streamlit app).

How Grad-CAM works, in four steps:
  1. Take the feature maps A from the last conv block: shape (1024, 7, 7).
     1024 channels, each a 7x7 grid over the image.
  2. Backprop the score of the class you want to explain (its logit) down to A.
  3. Average each channel's gradient over the 7x7 grid -> one weight per channel
     ("how much does this channel push the class score up?").
  4. Weighted sum of the 1024 maps, then ReLU (keep only evidence FOR the class),
     then upsample 7x7 -> 224x224 and scale to [0, 1].

Why no hooks: torchvision's DenseNet.forward() applies an *in-place* ReLU right
after the feature extractor. In-place ops and backward hooks don't mix well
(the saved activation gets overwritten). So `forward_with_features` re-runs the
exact same steps as DenseNet.forward() but keeps the feature maps as a normal
tensor we can take gradients with respect to.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn.functional as F

from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD

CLASS_NAMES = ['Normal', 'No Opacity / Not Normal', 'Lung Opacity']

# RSNA DICOMs are 1024x1024; the model sees 224x224 (see cache_image / val_transform)
ORIG_SIZE = 1024
MODEL_SIZE = 224


# ---------------------------------------------------------------------------
# Core Grad-CAM
# ---------------------------------------------------------------------------

def get_features(model, images):
    """Last-conv-block feature maps, (B, 1024, 7, 7), post-ReLU.

    This is exactly what the classifier head sees. The ReLU is NOT in-place,
    on purpose (see module docstring).
    """
    return F.relu(model.features(images))


def classify_features(model, features):
    """The classifier head: global average pool -> flatten -> Linear(1024 -> 3)."""
    pooled = F.adaptive_avg_pool2d(features, (1, 1))   # (B, 1024, 1, 1)
    return model.classifier(torch.flatten(pooled, 1))  # (B, num_classes)


def forward_with_features(model, images):
    """Same computation as torchvision DenseNet.forward(), but also returns the
    feature maps. Returns (logits, features)."""
    features = get_features(model, images)
    return classify_features(model, features), features


def compute_gradcam(model, images, target_classes=None):
    """Grad-CAM heatmaps for a batch.

    Args:
      model:          the DenseNet121 classifier (put in eval mode by this function)
      images:         (B, 3, 224, 224) normalised tensor, already on the model's device
      target_classes: which class to explain for each image. None = the model's
                      own prediction. An int = the same class for every image.
                      A list/array/tensor of length B = one class per image.

    Returns (all NumPy):
      cams:  (B, 224, 224) heatmaps scaled to [0, 1] (all zeros if no positive evidence)
      preds: (B,) predicted class
      probs: (B, num_classes) softmax probabilities
    """
    model.eval()  # BatchNorm must use its running stats, not batch stats

    # The backbone runs WITHOUT gradient tracking: we only need gradients w.r.t.
    # the feature maps, not w.r.t. the 7M backbone weights. Same result, a
    # fraction of the GPU memory. Gradients are then tracked from the feature
    # maps onward (the tiny pool + Linear head).
    with torch.no_grad():
        features = get_features(model, images)
    features.requires_grad_(True)

    with torch.enable_grad():
        logits = classify_features(model, features)
        preds = logits.argmax(dim=1)

        if target_classes is None:
            targets = preds
        elif isinstance(target_classes, int):
            targets = torch.full_like(preds, target_classes)
        else:
            targets = torch.as_tensor(target_classes, device=logits.device).long()

        # Score of the target class for each image. Summing over the batch is safe:
        # in eval mode each image's logit depends only on its own features, so the
        # gradient of the sum w.r.t. image i's features is just image i's gradient.
        scores = logits.gather(1, targets.view(-1, 1)).sum()
        grads = torch.autograd.grad(scores, features)[0]        # (B, 1024, 7, 7)

    weights = grads.mean(dim=(2, 3), keepdim=True)              # step 3: (B, 1024, 1, 1)
    cam = F.relu((weights * features).sum(dim=1, keepdim=True))  # step 4: (B, 1, 7, 7)
    cam = F.interpolate(cam, size=images.shape[-2:], mode='bilinear', align_corners=False)
    cam = cam.squeeze(1)

    # Scale each heatmap to [0, 1] independently (for display + comparison)
    cam_max = cam.flatten(1).max(dim=1).values.view(-1, 1, 1)
    cam = cam / cam_max.clamp(min=1e-8)

    probs = torch.softmax(logits, dim=1)
    return (cam.detach().cpu().numpy(),
            preds.detach().cpu().numpy(),
            probs.detach().cpu().numpy())


def compute_cam(model, images, target_classes):
    """Classic CAM (Zhou et al., 2016): weights come straight from the classifier.

    Only used as a sanity check. Because DenseNet121 ends in global-average-pool
    + one Linear layer, the Grad-CAM gradient for channel k is just
    classifier.weight[c, k] / 49, so Grad-CAM and CAM should give the SAME map
    after normalisation. If they don't, something is wrong in compute_gradcam.
    """
    model.eval()
    with torch.no_grad():
        _, features = forward_with_features(model, images)
        targets = torch.as_tensor(target_classes, device=features.device).long().view(-1)
        if targets.numel() == 1:
            targets = targets.expand(features.shape[0])
        w = model.classifier.weight[targets].view(features.shape[0], -1, 1, 1)
        cam = F.relu((w * features).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze(1)
        cam = cam / cam.flatten(1).max(dim=1).values.view(-1, 1, 1).clamp(min=1e-8)
    return cam.cpu().numpy()


# ---------------------------------------------------------------------------
# Bounding-box helpers (localisation check)
# ---------------------------------------------------------------------------

def get_boxes(labels_df, patient_id, scale=MODEL_SIZE / ORIG_SIZE):
    """Lung Opacity boxes for one patient, rescaled from 1024x1024 to 224x224.

    `labels_df` is RSNA's stage_2_train_labels.csv (one row per box; Target=0
    rows have NaN boxes). Returns a list of (x, y, w, h) in 224-pixel units.
    """
    rows = labels_df[(labels_df['patientId'] == patient_id) & (labels_df['Target'] == 1)]
    return [(r.x * scale, r.y * scale, r.width * scale, r.height * scale)
            for r in rows.itertuples()]


def boxes_to_mask(boxes, size=MODEL_SIZE):
    """Union of all boxes as a boolean (size, size) mask. Pixel centres inside a box = True."""
    mask = np.zeros((size, size), dtype=bool)
    for x, y, w, h in boxes:
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        x1, y1 = int(np.ceil(x + w)), int(np.ceil(y + h))
        mask[max(y0, 0):min(y1, size), max(x0, 0):min(x1, size)] = True
    return mask


def localization_scores(cam, mask):
    """How well one heatmap lines up with the radiologists' boxes.

    Returns a dict:
      energy_in_box: share of the total heat that falls inside the boxes (0-1)
      box_area:      share of the image the boxes cover (0-1). This is the
                     BASELINE: a flat, uninformative heatmap would score exactly this.
      lift:          energy_in_box / box_area. 1.0 = no better than chance;
                     2.0 = heat is twice as concentrated in the boxes as random.
      pointing_hit:  True if the single hottest pixel is inside a box
                     (the "pointing game" metric).
    """
    total = cam.sum()
    box_area = mask.mean()
    energy = float(cam[mask].sum() / total) if total > 0 else 0.0
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    return {
        'energy_in_box': energy,
        'box_area': float(box_area),
        'lift': float(energy / box_area) if box_area > 0 else float('nan'),
        'pointing_hit': bool(mask[peak]) if total > 0 else False,
    }


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def denormalize(img_tensor):
    """(3, 224, 224) normalised tensor -> (224, 224) grayscale array in [0, 1] for plotting."""
    img = img_tensor.detach().cpu().numpy()[0]  # all 3 channels are identical copies
    return np.clip(img * IMAGENET_STD[0] + IMAGENET_MEAN[0], 0, 1)


def overlay(gray, cam, alpha=0.4, cmap='jet'):
    """Blend a [0,1] heatmap onto a [0,1] grayscale image. Returns (H, W, 3) RGB in [0, 1]."""
    heat = plt.get_cmap(cmap)(cam)[..., :3]
    base = np.stack([gray] * 3, axis=-1)
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def draw_boxes(ax, boxes, color='lime', lw=1.5):
    """Draw (x, y, w, h) boxes onto a matplotlib axis."""
    for x, y, w, h in boxes:
        ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=lw,
                                       edgecolor=color, facecolor='none'))


def plot_gradcam(gray, cam, title='', boxes=None, save_path=None):
    """Three panels for one image: X-ray | heatmap | overlay (+ boxes if given)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(gray, cmap='gray')
    axes[0].set_title('X-ray')
    im = axes[1].imshow(cam, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM')
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].imshow(overlay(gray, cam))
    axes[2].set_title('Overlay')
    if boxes:
        for ax in (axes[0], axes[2]):
            draw_boxes(ax, boxes)
    for ax in axes:
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
