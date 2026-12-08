"""
dataset_bitemporal.py
---------------------
PyTorch Dataset and DataLoaders for the Forest-Change Bi-Temporal Deforestation Benchmark.

Dataset layout expected:
    <root>/
        images/
            train/
                A/       (pre-change optical satellite images)
                B/       (post-change optical satellite images)
                label/   (binary deforestation change masks)
            val/
                A/, B/, label/
            test/
                A/, B/, label/

Pairs:
    Image A:  480x480 RGB (Time 1, pre-change)
    Image B:  480x480 RGB (Time 2, post-change)
    Mask:     480x480 Grayscale (0 = No Change, 255 = Deforestation)
"""

import os
import random
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


class SynchronizedBiTemporalTransform:
    """
    Applies synchronized geometric transformations to Image A, Image B, and the Label mask
    so spatial correspondence across the bi-temporal pair is strictly maintained.
    """

    def __init__(
        self,
        img_size: int = 224,
        is_train: bool = True,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        orientation_eval: str = None,
    ):
        self.img_size = img_size
        self.is_train = is_train
        self.mean = mean
        self.std = std
        self.orientation_eval = orientation_eval

    def __call__(self, img_a: Image.Image, img_b: Image.Image, mask: Image.Image):
        # 1. Resize: bilinear for images, nearest for mask to avoid blurring edges
        img_a = TF.resize(img_a, (self.img_size, self.img_size), interpolation=InterpolationMode.BILINEAR)
        img_b = TF.resize(img_b, (self.img_size, self.img_size), interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=InterpolationMode.NEAREST)

        # 2. Controlled orientation evaluation (for testing rotation invariance)
        if self.orientation_eval is not None:
            if self.orientation_eval == "rot90":
                img_a = TF.rotate(img_a, 90)
                img_b = TF.rotate(img_b, 90)
                mask = TF.rotate(mask, 90)
            elif self.orientation_eval == "rot180":
                img_a = TF.rotate(img_a, 180)
                img_b = TF.rotate(img_b, 180)
                mask = TF.rotate(mask, 180)
            elif self.orientation_eval == "rot270":
                img_a = TF.rotate(img_a, 270)
                img_b = TF.rotate(img_b, 270)
                mask = TF.rotate(mask, 270)
            elif self.orientation_eval == "hflip":
                img_a = TF.hflip(img_a)
                img_b = TF.hflip(img_b)
                mask = TF.hflip(mask)
            elif self.orientation_eval == "vflip":
                img_a = TF.vflip(img_a)
                img_b = TF.vflip(img_b)
                mask = TF.vflip(mask)

        # 3. Training augmentations (synchronized discrete rotation & flips)
        elif self.is_train:
            # Random horizontal flip
            if random.random() > 0.5:
                img_a = TF.hflip(img_a)
                img_b = TF.hflip(img_b)
                mask = TF.hflip(mask)

            # Random vertical flip
            if random.random() > 0.5:
                img_a = TF.vflip(img_a)
                img_b = TF.vflip(img_b)
                mask = TF.vflip(mask)

            # Random discrete 90-degree rotation (0, 90, 180, 270) - no black corner padding
            angle = random.choice([0, 90, 180, 270])
            if angle > 0:
                img_a = TF.rotate(img_a, angle)
                img_b = TF.rotate(img_b, angle)
                mask = TF.rotate(mask, angle)

            # Radiometric jitter (independent slight brightness/contrast variations)
            if random.random() > 0.5:
                factor = 1.0 + random.uniform(-0.15, 0.15)
                img_a = TF.adjust_brightness(img_a, factor)
                img_b = TF.adjust_brightness(img_b, factor)

        # 4. Convert to tensors
        t_a = TF.to_tensor(img_a)  # (3, H, W) in [0, 1]
        t_b = TF.to_tensor(img_b)
        t_a = TF.normalize(t_a, self.mean, self.std)
        t_b = TF.normalize(t_b, self.mean, self.std)

        # 5. Binarize mask: raw values >= 128 become 1.0 (deforestation), else 0.0 (no change)
        mask_np = np.array(mask)
        bin_mask = (mask_np >= 128).astype(np.float32)
        t_mask = torch.from_numpy(bin_mask).unsqueeze(0)  # (1, H, W)

        return t_a, t_b, t_mask


class ForestChangeDataset(Dataset):
    """
    Bi-temporal Forest-Change Dataset.
    Loads matching (Image A, Image B, Label Mask) triplets.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        img_size: int = 224,
        max_samples: int = None,
        orientation_eval: str = None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.img_size = img_size

        # Resolve path whether given root or root/images
        if (self.root_dir / "images" / split).exists():
            split_dir = self.root_dir / "images" / split
        elif (self.root_dir / split).exists():
            split_dir = self.root_dir / split
        else:
            raise FileNotFoundError(f"Cannot find split '{split}' in {root_dir}")

        dir_a = split_dir / "A"
        dir_b = split_dir / "B"
        dir_l = split_dir / "label"

        for p in (dir_a, dir_b, dir_l):
            if not p.exists():
                raise FileNotFoundError(f"Missing required folder: {p}")

        # Collect paired files
        files_a = sorted([f for f in dir_a.iterdir() if f.suffix.lower() in VALID_EXTENSIONS])
        self.pairs = []
        for fa in files_a:
            fb = dir_b / fa.name
            fl = dir_l / fa.name
            if fb.exists() and fl.exists():
                self.pairs.append((fa, fb, fl))

        if len(self.pairs) == 0:
            raise ValueError(f"No valid image pairs found in {split_dir}")

        if max_samples is not None:
            self.pairs = self.pairs[:max_samples]

        self.transform = SynchronizedBiTemporalTransform(
            img_size=img_size,
            is_train=(split == "train" and orientation_eval is None),
            orientation_eval=orientation_eval,
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        path_a, path_b, path_l = self.pairs[idx]

        img_a = Image.open(path_a).convert("RGB")
        img_b = Image.open(path_b).convert("RGB")
        mask = Image.open(path_l).convert("L")

        t_a, t_b, t_mask = self.transform(img_a, img_b, mask)

        return {
            "image_A": t_a,         # (3, H, W)
            "image_B": t_b,         # (3, H, W)
            "mask": t_mask,         # (1, H, W) float in {0.0, 1.0}
            "filename": path_a.name,
            "split": self.split,
        }


def get_bitemporal_loaders(
    root_dir: str,
    batch_size: int = 8,
    img_size: int = 224,
    num_workers: int = 0,
    max_samples: int = None,
):
    """Factory creating train, val, and test DataLoaders."""
    train_ds = ForestChangeDataset(root_dir, split="train", img_size=img_size, max_samples=max_samples)
    val_ds = ForestChangeDataset(root_dir, split="val", img_size=img_size, max_samples=max_samples)
    test_ds = ForestChangeDataset(root_dir, split="test", img_size=img_size, max_samples=max_samples)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Smoke-test data loading
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [repo_root / "Forest-Change-dataset", repo_root.parent / "Forest-Change-dataset"]
    test_root = str(next((p for p in candidates if p.exists()), candidates[-1]))
    print("=== Testing ForestChangeDataset ===")
    for s in ("train", "val", "test"):
        ds = ForestChangeDataset(test_root, split=s, img_size=224, max_samples=4)
        sample = ds[0]
        deforest_pct = sample["mask"].sum().item() / sample["mask"].numel() * 100
        print(f"[{s:5s}] Count={len(ds)} | A={tuple(sample['image_A'].shape)} | "
              f"B={tuple(sample['image_B'].shape)} | Mask={tuple(sample['mask'].shape)} | Deforest%={deforest_pct:.2f}%")
    print("OK — ForestChangeDataset loaded successfully!")
