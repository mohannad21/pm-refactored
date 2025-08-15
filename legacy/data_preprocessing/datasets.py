import numpy as np
import torch
from torch.utils.data import Dataset

class NPZWindowsDataset(Dataset):
    """
    .npz keys expected:
      X: [N, T, F]
      labels: [N] (optional)
      features: list/array (optional)
    Target = last step features in the window (reconstruct state at origin).
    """
    def __init__(self, npz_path: str, label_keep=None, indices=None):
        dat = np.load(npz_path, allow_pickle=True)
        X = dat["X"].astype(np.float32)              # [N, T, F]
        labels = dat.get("labels", None)
        if labels is not None:
            labels = labels.astype(np.int64)
        else:
            labels = np.full((X.shape[0],), 0, dtype=np.int64)

        if X.ndim != 3:
            raise ValueError(f"X must be 3D [N,T,F], got {X.shape}")

        # optional label filtering
        mask = np.ones((X.shape[0],), dtype=bool)
        if label_keep is not None:
            label_keep = set(int(l) for l in label_keep)
            mask &= np.isin(labels, list(label_keep))

        # optional index subset (for holdout)
        if indices is not None:
            imask = np.zeros_like(mask)
            imask[np.array(indices, dtype=int)] = True
            mask &= imask

        self.X = X[mask]
        self.labels = labels[mask]
        self.features = [str(x) for x in dat.get("features", np.array([], dtype=object)).tolist()]
        self.target = self.X[:, -1, :].copy()       # [N, F]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])           # [T, F]
        y = torch.from_numpy(self.target[idx])      # [F]
        return x, y

def make_holdout_indices(n_items: int, val_fraction: float = 0.1, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_items)
    rng.shuffle(idx)
    v = int(round(n_items * val_fraction))
    val_idx = idx[:v]
    train_idx = idx[v:]
    return train_idx, val_idx
