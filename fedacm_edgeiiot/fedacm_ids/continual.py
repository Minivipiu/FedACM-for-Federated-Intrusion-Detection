"""Client-local replay buffers and the tabular adaptation of FedProK."""

import numpy as np
import torch


@torch.inference_mode()
def translate_features(model, X, y, memory_ids, memory, new_classes, device, cap, rng):
    """Transfer vectors from the most similar available new class (FedProK, Eqs. 5–8)."""
    old_mask = ~np.isin(memory_ids, new_classes)
    if not old_mask.any():
        return None, None
    eligible = [cls for cls in new_classes if np.any(y == cls)]
    if not eligible:
        return None, None
    model.to(device).eval()
    centers, samples = [], []
    for cls in eligible:
        indices = np.flatnonzero(y == cls)
        subset = rng.choice(indices, min(cap, len(indices)), replace=False)
        captured = model.encode(torch.from_numpy(X[subset]).to(device)).cpu().numpy()
        total = np.zeros(model.classifier.in_features, dtype=np.float64)
        for start in range(0, len(indices), 4096):
            features = torch.from_numpy(X[indices[start:start + 4096]]).to(device)
            total += model.encode(features).cpu().numpy().sum(axis=0, dtype=np.float64)
        centers.append((total / len(indices)).astype(np.float32))
        samples.append(captured)
    centers = np.stack(centers)
    old = memory[old_mask]
    similarity = (old @ centers.T) / np.maximum(np.linalg.norm(old, axis=1)[:, None] * np.linalg.norm(centers, axis=1), 1e-12)
    best = similarity.argmax(axis=1)
    vectors = np.concatenate([samples[i] + (target - centers[i]) for i, target in zip(best, old)])
    labels = np.repeat(memory_ids[old_mask], [len(samples[i]) for i in best])
    order = rng.permutation(len(labels))
    return vectors[order], labels[order]


def replay_training_rows(X, y, buffer, rng):
    """Replace at most a quarter of the rows, preserving the local step budget."""
    count = min(len(y) // 4, len(buffer['labels'].numpy()))
    if not count:
        return X, y
    chosen = rng.choice(len(y), count, replace=False)
    old = rng.choice(len(buffer['labels'].numpy()), count, replace=False)
    mixed, labels = X.copy(), y.copy()
    mixed[chosen] = buffer['features'].numpy()[old]
    labels[chosen] = buffer['labels'].numpy()[old]
    return mixed, labels


def refresh_replay(X, y, cap, rng):
    """Return a per-class sample from the local data available at the stage end."""
    selected = []
    for cls in np.unique(y):
        indices = np.flatnonzero(y == cls)
        selected.extend(rng.choice(indices, min(cap, len(indices)), replace=False))
    selected = np.asarray(selected, dtype=np.int64)
    return X[selected], y[selected]
