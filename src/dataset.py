"""
dataset.py
----------
ForestNet PyTorch Dataset class.

Dataset structure expected:
    <root>/
        train.csv
        val.csv
        test.csv
        examples/
            <lat>_<lon>/
                images/
                    visible/
                        composite.png          # RGB composite (3-channel PNG)
                        <date>_cloud_<n>.png   # individual acquisitions
                    infrared/
                        composite.npy          # multi-band infrared composite (C, H, W)
                        <date>_cloud_<n>.npy
                auxiliary/
                    gfc.npy    # Global Forest Change raster
                    ncep.npy   # Climate data
                    srtm.npy   # Elevation (SRTM)
                    osm.json   # OpenStreetMap features
                    peat.json  # Peat presence
                forest_loss_region.pkl  # polygon mask of loss region

CSV columns:
    label, merged_label, latitude, longitude, year, example_path
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


# ------------------------------------------------------------------
# Label mappings
# ------------------------------------------------------------------
# 'merged_label' is the coarser 7-class target used for classification
MERGED_LABEL_TO_IDX = {
    "Plantation":               0,
    "Smallholder agriculture":  1,
    "Grassland shrubland":      2,
    "Other":                    3,
    "Mining":                   4,
    "Fish pond":                5,
    "Secondary forest":         6,
}

IDX_TO_MERGED_LABEL = {v: k for k, v in MERGED_LABEL_TO_IDX.items()}
NUM_CLASSES = len(MERGED_LABEL_TO_IDX)


# ------------------------------------------------------------------
# Default transforms
# ------------------------------------------------------------------
def get_transforms(split: str, img_size: int = 224):
    """Return torchvision transform pipelines for each split."""
    mean = [0.485, 0.456, 0.406]   # ImageNet statistics (decent starting point)
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:   # val / test
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ------------------------------------------------------------------
# Dataset class
# ------------------------------------------------------------------
class ForestNetDataset(Dataset):
    """
    ForestNet satellite imagery dataset for forest-loss driver classification.

    Args:
        root_dir   : Path to the ForestNetDataset folder (contains train.csv etc.)
        split      : One of 'train', 'val', 'test'
        transform  : torchvision transform applied to the visible composite image.
                     If None, a sensible default is applied.
        use_infrared : If True, load infrared composite (stacked with visible).
        use_auxiliary: If True, load auxiliary numpy arrays (gfc, ncep, srtm).
        img_size   : Resize target for the image transforms.
        max_samples: If set, truncate the dataset (useful for CPU smoke-tests).
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform=None,
        use_infrared: bool = False,
        use_auxiliary: bool = False,
        img_size: int = 224,
        max_samples: int = None,
    ):
        self.root_dir      = Path(root_dir)
        self.split         = split
        self.use_infrared  = use_infrared
        self.use_auxiliary = use_auxiliary
        self.img_size      = img_size

        # Load split CSV
        csv_path = self.root_dir / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        self.df = pd.read_csv(csv_path)

        # Drop rows whose example folder is missing
        self.df = self.df[
            self.df["example_path"].apply(
                lambda p: (self.root_dir / p).is_dir()
            )
        ].reset_index(drop=True)

        if max_samples is not None:
            self.df = self.df.iloc[:max_samples].reset_index(drop=True)

        # Build label index
        self.df["label_idx"] = self.df["merged_label"].map(MERGED_LABEL_TO_IDX)
        unknown = self.df["label_idx"].isna()
        if unknown.any():
            bad = self.df.loc[unknown, "merged_label"].unique().tolist()
            raise ValueError(f"Unknown labels in {split}.csv: {bad}")

        self.transform = transform or get_transforms(split, img_size)

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.df)

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        example_dir = self.root_dir / row["example_path"]

        # ---- Visible composite (RGB PNG) ----
        vis_path = example_dir / "images" / "visible" / "composite.png"
        img = Image.open(vis_path).convert("RGB")
        img_tensor = self.transform(img)   # (3, H, W)

        # ---- Infrared composite (optional) ----
        if self.use_infrared:
            ir_path = example_dir / "images" / "infrared" / "composite.npy"
            ir = np.load(ir_path).astype(np.float32)  # (C, H, W) or (H, W, C)
            if ir.ndim == 2:
                ir = ir[np.newaxis, ...]               # (1, H, W)
            elif ir.shape[-1] < ir.shape[0]:           # if (H, W, C), transpose
                ir = ir.transpose(2, 0, 1)
            # Resize to match visible
            ir_tensor = torch.from_numpy(ir)
            ir_tensor = torch.nn.functional.interpolate(
                ir_tensor.unsqueeze(0), size=(self.img_size, self.img_size),
                mode="bilinear", align_corners=False
            ).squeeze(0)
            img_tensor = torch.cat([img_tensor, ir_tensor], dim=0)

        # ---- Auxiliary data (optional) ----
        aux_tensor = None
        if self.use_auxiliary:
            aux_path = example_dir / "auxiliary"
            gfc  = np.load(aux_path / "gfc.npy").astype(np.float32).flatten()
            ncep = np.load(aux_path / "ncep.npy").astype(np.float32).flatten()
            srtm = np.load(aux_path / "srtm.npy").astype(np.float32).flatten()
            aux_tensor = torch.from_numpy(np.concatenate([gfc, ncep, srtm]))

        label = torch.tensor(int(row["label_idx"]), dtype=torch.long)

        sample = {
            "image":  img_tensor,
            "label":  label,
            "path":   str(example_dir),
            "year":   int(row["year"]),
        }
        if aux_tensor is not None:
            sample["auxiliary"] = aux_tensor

        return sample


# ------------------------------------------------------------------
# Quick smoke-test (run this file directly)
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else (
        r"c:\Users\johan\Documents\Sunway stuff\Sem 8\CP2\deep\downloads\ForestNetDataset"
    )

    print("=== Smoke-testing ForestNetDataset ===")
    for split in ("train", "val", "test"):
        ds = ForestNetDataset(root, split=split, max_samples=8)
        sample = ds[0]
        print(f"[{split:5s}] len={len(ds):5d} | image={tuple(sample['image'].shape)} "
              f"| label={sample['label'].item()} ({IDX_TO_MERGED_LABEL[sample['label'].item()]})")
    print("OK — dataset loads correctly.")
