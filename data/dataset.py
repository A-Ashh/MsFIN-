"""
MsFIN Dataset
-------------
Loads pre-extracted features (saved as .pt files) for training.
Each sample is a dict with:
  frame_feats : (T, d)
  obj_feats   : (T, N, d)
  label       : int  (1=accident, 0=normal)
  t_ao        : int  (accident frame index, -1 for negatives)
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import json


class MsFINDataset(Dataset):
    def __init__(
        self,
        data_dir:   str,
        split:      str = "train",     # "train" or "test"
        max_frames: int = 100,
        n_objects:  int = 19,
    ):
        """
        Expected directory structure:
        data_dir/
          train/
            sample_0001.pt
            sample_0002.pt
            ...
          test/
            ...
          metadata.json      ← maps filename → {label, t_ao}
        """
        self.data_dir   = os.path.join(data_dir, split)
        self.max_frames = max_frames
        self.n_objects  = n_objects

        # Load metadata
        meta_path = os.path.join(data_dir, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {}

        # List all feature files
        self.samples = sorted([
            f for f in os.listdir(self.data_dir)
            if f.endswith(".pt")
        ])

        print(f"[Dataset] {split}: {len(self.samples)} samples found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname = self.samples[idx]
        fpath = os.path.join(self.data_dir, fname)
        data  = torch.load(fpath, map_location="cpu")

        frame_feats = data["frame_feats"]                    # (T, d)
        obj_feats   = data["obj_feats"]                      # (T, N, d)
        label       = data.get("label", 0)
        t_ao        = data.get("t_ao", -1)

        # ── Pad or truncate to max_frames ─────────────────────────
        T = frame_feats.shape[0]
        if T < self.max_frames:
            pad = self.max_frames - T
            frame_feats = torch.cat([
                frame_feats,
                torch.zeros(pad, frame_feats.shape[1])
            ], dim=0)
            obj_feats = torch.cat([
                obj_feats,
                torch.zeros(pad, obj_feats.shape[1], obj_feats.shape[2])
            ], dim=0)
        elif T > self.max_frames:
            frame_feats = frame_feats[:self.max_frames]
            obj_feats   = obj_feats[:self.max_frames]

        return {
            "frame_feats": frame_feats,                      # (T, d)
            "obj_feats":   obj_feats,                        # (T, N, d)
            "label":       torch.tensor(label, dtype=torch.long),
            "t_ao":        torch.tensor(t_ao,  dtype=torch.long),
            "fname":       fname,
        }


def get_dataloaders(
    data_dir:   str,
    batch_size: int = 8,
    max_frames: int = 100,
    n_objects:  int = 19,
    num_workers:int = 2,
):
    train_ds = MsFINDataset(data_dir, split="train",
                            max_frames=max_frames, n_objects=n_objects)
    test_ds  = MsFINDataset(data_dir, split="test",
                            max_frames=max_frames, n_objects=n_objects)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


# ─────────────────────────────────────────────
# Utility: save extracted features as a .pt file
# ─────────────────────────────────────────────
def save_sample(
    save_path:   str,
    frame_feats: torch.Tensor,
    obj_feats:   torch.Tensor,
    label:       int,
    t_ao:        int = -1,
):
    """Save a single extracted sample to disk."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "frame_feats": frame_feats,
        "obj_feats":   obj_feats,
        "label":       label,
        "t_ao":        t_ao,
    }, save_path)
    print(f"  Saved: {save_path}")
