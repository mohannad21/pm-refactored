import numpy as np
import torch
from torch.utils.data import Dataset

class LatentTrajDataset(Dataset):
    """
    Uses latents_train.npz:
      Z: [N, d], engine_ids: [N], start_index: [N]
    We sort per engine by start_index+look_back (i.e., cycle_origin), then for each i with enough future,
    build (cond = z[i], target_path = Z[i+1 : i+1+h]).
    """
    def __init__(self, npz_path: str, horizon: int, look_back: int, delta: int, labels=None, normals_only: bool=True):
        d = np.load(npz_path, allow_pickle=True)
        Z = d["Z"].astype(np.float32)
        engine = d["engine_ids"].astype(np.int64)
        starts = d["start_index"].astype(np.int64)
        lbls = d.get("labels", None) if labels is None else labels

        if normals_only and (lbls is not None) and (lbls.size == Z.shape[0]):
            mask = (lbls == 0)
            Z, engine, starts = Z[mask], engine[mask], starts[mask]

        # sort per-engine
        order = np.lexsort((starts, engine))
        Z, engine, starts = Z[order], engine[order], starts[order]

        # group by engine; make sliding pairs with stride 1 in the latent index
        conds, futures = [], []
        for eid in np.unique(engine):
            idx = np.where(engine == eid)[0]
            if idx.size < (horizon + 1):  # need at least one (cond, future) pair
                continue
            # ensure uniform deltas in starts (should equal delta)
            # we won't enforce strictly; we just take consecutive indices
            for i in range(0, idx.size - horizon - 0 + 1):
                i0 = idx[i]
                i1 = idx[i + 1 : i + 1 + horizon]
                if i1.size != horizon:
                    continue
                conds.append(Z[i0])         # [d]
                futures.append(Z[i1])      # [h, d]

        if not conds:
            self.Zc = np.empty((0, Z.shape[1]), np.float32)
            self.X  = np.empty((0, horizon, Z.shape[1]), np.float32)
        else:
            self.Zc = np.stack(conds, axis=0)
            self.X  = np.stack(futures, axis=0)

        self.h = horizon
        self.d = Z.shape[1]

    def __len__(self):
        return self.Zc.shape[0]

    def __getitem__(self, i):
        # return cond z and trajectory x0
        zc = torch.from_numpy(self.Zc[i])             # [d]
        x0 = torch.from_numpy(self.X[i]).transpose(0,1)  # [d, h]
        return zc, x0
