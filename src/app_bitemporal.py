"""
app_bitemporal.py
-----------------
Streamlit Web Dashboard for Bi-Temporal Deforestation Change Detection & Explainability.

Features:
  - Accepts Image A (pre-change) and Image B (post-change).
  - Runs Siamese ViT-Base/16 or Siamese ResNet-50 change detection.
  - Generates binary deforestation segmentation mask.
  - Computes spatial overlay on Image B with adjustable transparency.
  - Calculates estimated deforestation area percentage.
  - Displays Bi-Temporal Attention Rollout differential heatmaps (|Delta R|).
  - Evaluates live IoU & Dice when selecting Forest-Change benchmark tiles.

Usage:
    streamlit run src/app_bitemporal.py
"""

import os
import io
import gc
import sys
import shutil
import zipfile
import tempfile
import urllib.request
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import streamlit as st
from openpyxl.styles import Font, PatternFill, Alignment

sys.path.insert(0, os.path.dirname(__file__))
from models_bitemporal import build_bitemporal_model
from explain_bitemporal import (
    compute_bitemporal_attention_difference,
    create_mask_overlay,
    create_heatmap_overlay,
    denormalize_image,
)
from loss import compute_segmentation_metrics

st.set_page_config(
    page_title="Forest-Change | Bi-Temporal Deforestation Detection",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background-color: #ffffff;
        padding: 14px 18px;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        margin-bottom: 10px;
    }
    .badge-deforest {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 6px 12px;
        border-radius: 6px;
        font-weight: 700;
        display: inline-block;
    }
    .badge-stable {
        background-color: #dcfce7;
        color: #166534;
        padding: 6px 12px;
        border-radius: 6px;
        font-weight: 700;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Fixed Project Model Registry (Default: Best ViT-Base/16)
# ------------------------------------------------------------------
PROJECT_MODELS = {
    "vit_b_16": {
        "label": "Siamese ViT-Base/16 (Best Model)",
        "checkpoint": Path("checkpoints") / "best_siamese_vit_b_16.pt",
        "url_env": "VIT_CKPT_URL",
        "default_url": "https://github.com/bkboyrule2/Deforestation-Dashboard/releases/latest/download/best_siamese_vit_b_16.zip",
    },
    "resnet50": {
        "label": "Siamese ResNet-50 (Best Model)",
        "checkpoint": Path("checkpoints") / "best_siamese_resnet50.pt",
        "url_env": "RESNET_CKPT_URL",
        "default_url": "https://github.com/bkboyrule2/Deforestation-Dashboard/releases/latest/download/best_siamese_resnet50.zip",
    },
}


def _get_checkpoint_url(model_name: str) -> str:
    """Resolves checkpoint URL from env var, Streamlit secrets, or GitHub Releases."""
    cfg = PROJECT_MODELS.get(model_name, {})
    env_key = cfg.get("url_env", "")
    if env_key:
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
        try:
            if env_key in st.secrets:
                return str(st.secrets[env_key]).strip()
        except Exception:
            pass
    return cfg.get("default_url", "")


def _ensure_checkpoint(model_name: str, checkpoint_path: str) -> tuple[str | None, str | None]:
    """Returns a local checkpoint path, streaming & extracting (.zip or .pt) if missing."""
    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    tmp_cache = Path(tempfile.gettempdir()) / "forest_change_checkpoints" / (ckpt_file.name if ckpt_file else "model.pt")

    for candidate in (ckpt_file, tmp_cache):
        if candidate and candidate.exists():
            return str(candidate), None

    remote_url = _get_checkpoint_url(model_name)
    if ckpt_file and remote_url:
        dest = ckpt_file
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            probe = dest.parent / ".write_test"
            probe.touch()
            probe.unlink()
        except Exception:
            tmp_cache.parent.mkdir(parents=True, exist_ok=True)
            dest = tmp_cache

        dl_file = dest.with_suffix(".download")
        part_file = dest.with_suffix(".pt.part")
        try:
            req = urllib.request.Request(remote_url, headers={"User-Agent": "ForestChangeDashboard/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(dl_file, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1024 * 1024)

            if zipfile.is_zipfile(dl_file):
                with zipfile.ZipFile(dl_file, "r") as zf:
                    pt_members = [m for m in zf.namelist() if m.endswith(".pt") and not m.startswith("__MACOSX")]
                    if not pt_members:
                        raise RuntimeError("Downloaded .zip archive does not contain a .pt file.")
                    target_member = next((m for m in pt_members if Path(m).name == ckpt_file.name), pt_members[0])
                    with zf.open(target_member, "r") as src_f, open(part_file, "wb") as out_f:
                        shutil.copyfileobj(src_f, out_f, length=1024 * 1024)
                dl_file.unlink(missing_ok=True)
                os.replace(part_file, dest)
            else:
                os.replace(dl_file, dest)

            return str(dest), None
        except Exception as err:
            dl_file.unlink(missing_ok=True)
            part_file.unlink(missing_ok=True)
            return None, (
                f"Trained checkpoint `{ckpt_file.name}` not found locally and could not be downloaded "
                f"from `{remote_url}`.\n\n**Reason:** {err}\n\n"
                "Make sure you uploaded the `.zip` checkpoint files to a **GitHub Release** on "
                "`bkboyrule2/Deforestation-Dashboard` (or placed `.pt` files in `checkpoints/`)."
            )

    name_str = ckpt_file.name if ckpt_file else "checkpoint.pt"
    return None, f"Trained checkpoint `{name_str}` not found in `checkpoints/`."


# ------------------------------------------------------------------
# Model Cache (max_entries=1 keeps cloud RAM usage within free tier)
# ------------------------------------------------------------------
@st.cache_resource(max_entries=1, show_spinner="Loading trained model weights (first cloud launch may download weights)...")
def load_model(model_name: str, checkpoint_path: str):
    """
    Loads one of the trained project models from its best checkpoint.
    If the checkpoint is missing or invalid, returns None along with an error message
    instead of running inference with untrained weights.
    """
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved_path, err_msg = _ensure_checkpoint(model_name, checkpoint_path)
    if err_msg or not resolved_path:
        return None, device, {
            "success": False,
            "message": err_msg or "Checkpoint unavailable.",
        }

    try:
        model = build_bitemporal_model(model_name, pretrained=False)
        ckpt = torch.load(resolved_path, map_location=device, weights_only=False)
        epoch_str = f" (Epoch {ckpt.get('epoch', '?')})" if isinstance(ckpt, dict) and "epoch" in ckpt else ""
        iou_str = f" [Val IoU: {ckpt['val_iou']*100:.1f}%]" if isinstance(ckpt, dict) and "val_iou" in ckpt else ""
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)
        del ckpt, state_dict
        gc.collect()
        model.to(device)
        model.eval()

        return model, device, {
            "success": True,
            "message": f"Loaded `{Path(resolved_path).name}`{epoch_str}{iou_str}.",
        }
    except Exception as err:
        return None, device, {
            "success": False,
            "message": (
                f"Failed to load `{Path(resolved_path).name}` for {model_name}.\n\n"
                f"**Reason:** {type(err).__name__}: {str(err)[:180]}"
            ),
        }


def preprocess_images(img_a: Image.Image, img_b: Image.Image, img_size: int = 224):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    a_resized = img_a.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    b_resized = img_b.convert("RGB").resize((img_size, img_size), Image.BILINEAR)

    t_a = TF.normalize(TF.to_tensor(a_resized), mean, std).unsqueeze(0)
    t_b = TF.normalize(TF.to_tensor(b_resized), mean, std).unsqueeze(0)

    np_a = np.array(a_resized)
    np_b = np.array(b_resized)
    return t_a, t_b, np_a, np_b


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

EXPORT_COLUMNS = [
    "Image pair ID",
    "Before-image filename",
    "After-image filename",
    "Valid pixel count",
    "Predicted deforestation pixel count",
    "Predicted unchanged pixel count",
    "Predicted deforestation percentage",
    "Mean predicted probability",
    "Prediction threshold",
]


def _safe_rel_path(raw_name: str) -> Path | None:
    """Sanitizes a relative path from a zip archive or browser directory upload."""
    normalized = raw_name.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p not in ("", ".", "..") and ":" not in p]
    if not parts or "__MACOSX" in parts:
        return None
    return Path(*parts)


def _unwrap_dataset_root(base_dir: Path) -> Path:
    """Unwraps single outer wrapper directories so A/, B/, or images/ sits at root."""
    cur = base_dir
    for _ in range(3):
        if (cur / "A").is_dir() or (cur / "images").is_dir():
            break
        subdirs = [d for d in cur.iterdir() if d.is_dir() and d.name != "__MACOSX"]
        files = [f for f in cur.iterdir() if f.is_file() and not f.name.startswith(".")]
        if len(subdirs) == 1 and len(files) == 0:
            cur = subdirs[0]
        else:
            break
    return cur


def prepare_uploaded_directory(uploaded_files) -> str | None:
    """Persists browser directory-uploaded files to a session temp folder once per upload."""
    if not uploaded_files:
        return None

    sig = tuple(sorted((f.name, f.size) for f in uploaded_files))
    if st.session_state.get("uploaded_dir_sig") == sig and st.session_state.get("uploaded_dir_root"):
        existing = Path(st.session_state["uploaded_dir_root"])
        if existing.exists():
            return str(existing)

    base_dir = Path(tempfile.mkdtemp(prefix="fc_dir_"))
    for uf in uploaded_files:
        rel = _safe_rel_path(uf.name)
        if rel is None or rel.suffix.lower() not in VALID_EXTENSIONS:
            continue
        dest = base_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(uf.getbuffer())

    resolved = _unwrap_dataset_root(base_dir)
    st.session_state["uploaded_dir_sig"] = sig
    st.session_state["uploaded_dir_root"] = str(resolved)
    return str(resolved)


def prepare_uploaded_zip(uploaded_zip) -> tuple[str | None, str | None]:
    """Extracts an uploaded dataset .zip archive to a session temp folder once per upload."""
    if uploaded_zip is None:
        return None, None

    sig = (uploaded_zip.name, uploaded_zip.size)
    if st.session_state.get("uploaded_zip_sig") == sig and st.session_state.get("uploaded_zip_root"):
        existing = Path(st.session_state["uploaded_zip_root"])
        if existing.exists():
            return str(existing), None

    base_dir = Path(tempfile.mkdtemp(prefix="fc_zip_"))
    try:
        with zipfile.ZipFile(io.BytesIO(uploaded_zip.getvalue()), "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = _safe_rel_path(member.filename)
                if rel is None or rel.suffix.lower() not in VALID_EXTENSIONS:
                    continue
                dest = base_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src_f, open(dest, "wb") as out_f:
                    shutil.copyfileobj(src_f, out_f, length=1024 * 1024)
    except Exception as err:
        return None, f"Could not extract `{uploaded_zip.name}`: {err}"

    resolved = _unwrap_dataset_root(base_dir)
    st.session_state["uploaded_zip_sig"] = sig
    st.session_state["uploaded_zip_root"] = str(resolved)
    return str(resolved), None


def _collect_ab_pairs(dir_a: Path, dir_b: Path, prefix: str = "") -> list[tuple[str, Path, Path]]:
    """Matches before/after image files inside A/ and B/ directories."""
    if not dir_a.is_dir() or not dir_b.is_dir():
        return []

    b_by_stem = {
        f.stem: f
        for f in sorted(dir_b.iterdir())
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    }

    pairs = []
    for fa in sorted(dir_a.iterdir()):
        if not (fa.is_file() and fa.suffix.lower() in VALID_EXTENSIONS):
            continue
        fb = dir_b / fa.name
        if not fb.is_file():
            fb = b_by_stem.get(fa.stem)
        if fb is not None and fb.is_file():
            pair_id = f"{prefix}/{fa.stem}" if prefix else fa.stem
            pairs.append((pair_id, fa, fb))
    return pairs


def discover_dataset_pairs(dataset_dir: str) -> tuple[dict[str, list[tuple[str, Path, Path]]], str | None]:
    """
    Discovers bi-temporal A/B image pairs under the selected dataset directory.
    Supports:
      - Flat folder containing A/ and B/
      - Benchmark structure containing images/{train,val,test}/{A,B} or {train,val,test}/{A,B}
      - Custom folders containing named subdirectories with A/ and B/
    """
    if not dataset_dir or not dataset_dir.strip():
        return {}, "Enter a valid dataset directory path in the sidebar."

    root = Path(dataset_dir.strip())
    if not root.exists() or not root.is_dir():
        return {}, f"Dataset directory not found: `{dataset_dir}`"

    # Case 1: Direct A/ and B/ inside selected directory
    if (root / "A").is_dir() and (root / "B").is_dir():
        direct_pairs = _collect_ab_pairs(root / "A", root / "B")
        if not direct_pairs:
            return {}, f"Found `A/` and `B/` in `{root}`, but no matching image pairs."
        return {f"All pairs in folder ({len(direct_pairs)} pairs)": direct_pairs}, None

    # Case 2: Split-based structure (under root/images or directly under root)
    base = (root / "images") if (root / "images").is_dir() else root
    preferred_order = ["train", "val", "test"]
    subdirs = [d for d in sorted(base.iterdir()) if d.is_dir() and (d / "A").is_dir() and (d / "B").is_dir()]
    ordered_dirs = sorted(
        subdirs,
        key=lambda d: (preferred_order.index(d.name) if d.name in preferred_order else len(preferred_order), d.name),
    )

    if not ordered_dirs:
        return {}, f"No `A/` and `B/` pair folders found inside `{dataset_dir}`."

    # Check if stems collide across splits/subfolders
    raw_by_split = {}
    seen_stems = set()
    has_stem_collision = False
    for d in ordered_dirs:
        split_pairs = _collect_ab_pairs(d / "A", d / "B")
        if split_pairs:
            raw_by_split[d.name] = split_pairs
            for pid, _, _ in split_pairs:
                if pid in seen_stems:
                    has_stem_collision = True
                seen_stems.add(pid)

    if not raw_by_split:
        return {}, f"No matching A/B image pairs found inside `{dataset_dir}`."

    if has_stem_collision:
        raw_by_split = {
            split_name: _collect_ab_pairs((base / split_name / "A"), (base / split_name / "B"), prefix=split_name)
            for split_name in raw_by_split
        }

    all_pairs = []
    for split_pairs in raw_by_split.values():
        all_pairs.extend(split_pairs)

    scopes = {}
    if len(raw_by_split) > 1:
        scopes[f"All splits in dataset ({len(all_pairs)} pairs)"] = all_pairs
    for split_name, split_pairs in raw_by_split.items():
        scopes[f"{split_name} split ({len(split_pairs)} pairs)"] = split_pairs

    return scopes, None


def analyze_dataset_pairs(
    model,
    device: torch.device,
    pairs: list[tuple[str, Path, Path]],
    threshold: float,
    img_size: int = 224,
    batch_size: int = 8,
    progress_callback=None,
) -> list[dict]:
    """Runs batched inference over all discovered image pairs and builds export rows."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    rows = []
    total = len(pairs)

    model.eval()
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch_items = pairs[start : start + batch_size]
            tensors_a = []
            tensors_b = []

            for _, path_a, path_b in batch_items:
                with Image.open(path_a) as im_a, Image.open(path_b) as im_b:
                    a_res = im_a.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
                    b_res = im_b.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
                tensors_a.append(TF.normalize(TF.to_tensor(a_res), mean, std))
                tensors_b.append(TF.normalize(TF.to_tensor(b_res), mean, std))

            batch_a = torch.stack(tensors_a, dim=0).to(device)
            batch_b = torch.stack(tensors_b, dim=0).to(device)

            logits = model(batch_a, batch_b)
            probs_batch = torch.sigmoid(logits).squeeze(1).cpu().numpy()

            for idx, (pair_id, path_a, path_b) in enumerate(batch_items):
                probs = probs_batch[idx]
                valid_mask = np.isfinite(probs)
                valid_pixels = int(valid_mask.sum())
                deforest_pixels = int((valid_mask & (probs >= threshold)).sum())
                unchanged_pixels = int(valid_pixels - deforest_pixels)
                deforest_pct = (deforest_pixels / valid_pixels) * 100.0 if valid_pixels > 0 else 0.0
                mean_prob = float(probs[valid_mask].mean()) if valid_pixels > 0 else 0.0

                rows.append({
                    "Image pair ID": pair_id,
                    "Before-image filename": path_a.name,
                    "After-image filename": path_b.name,
                    "Valid pixel count": valid_pixels,
                    "Predicted deforestation pixel count": deforest_pixels,
                    "Predicted unchanged pixel count": unchanged_pixels,
                    "Predicted deforestation percentage": round(deforest_pct, 4),
                    "Mean predicted probability": round(mean_prob, 6),
                    "Prediction threshold": round(float(threshold), 4),
                })

            if progress_callback is not None:
                done = min(start + len(batch_items), total)
                progress_callback(done, total)

    return rows


def build_results_excel(rows: list[dict]) -> bytes:
    """Serializes recorded bi-temporal analysis rows to a formatted .xlsx workbook."""
    df = pd.DataFrame(rows, columns=EXPORT_COLUMNS)
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        sheet_name = "Change Detection Results"
        df.to_excel(writer, index=False, sheet_name=sheet_name)
        ws = writer.sheets[sheet_name]

        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1E4620", end_color="1E4620", fill_type="solid")
        header_align = Alignment(horizontal="center", vertical="center")

        for col_idx, col_name in enumerate(EXPORT_COLUMNS, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_align

            # Auto-fit column width based on header and cell contents
            max_len = max(
                [len(str(col_name))] + [len(str(df.iloc[r, col_idx - 1])) for r in range(len(df))]
            )
            ws.column_dimensions[cell.column_letter].width = min(max_len + 4, 42)

        # Apply clean number formatting per column
        int_cols = {4, 5, 6}
        for row_idx in range(2, len(df) + 2):
            for col_idx in range(1, len(EXPORT_COLUMNS) + 1):
                c = ws.cell(row=row_idx, column=col_idx)
                if col_idx in int_cols:
                    c.number_format = "#,##0"
                elif col_idx == 7:
                    c.number_format = "0.00"
                elif col_idx == 8:
                    c.number_format = "0.0000"
                elif col_idx == 9:
                    c.number_format = "0.00"

        ws.freeze_panes = "A2"

    buffer.seek(0)
    return buffer.getvalue()


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
st.sidebar.title("🌲 System Controls")
st.sidebar.markdown("**Bi-Temporal Deforestation Detection**")

model_choice = st.sidebar.selectbox(
    "Model",
    list(PROJECT_MODELS.keys()),
    index=0,
    format_func=lambda k: PROJECT_MODELS[k]["label"],
)
ckpt_path = str(PROJECT_MODELS[model_choice]["checkpoint"])

# Load model (cached) & check integrity
model, device, status_info = load_model(model_choice, ckpt_path)

if status_info["success"]:
    st.sidebar.success(f"✓ {status_info['message']}")
else:
    st.sidebar.error(status_info["message"])

prob_threshold = st.sidebar.slider("Detection Probability Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
overlay_alpha = st.sidebar.slider("Mask Overlay Transparency", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

_repo_root = Path(__file__).resolve().parent.parent
_candidate_dirs = [
    _repo_root / "Forest-Change-dataset",
    _repo_root.parent / "Forest-Change-dataset",
    Path("Forest-Change-dataset"),
]
_existing_local_dir = next((p for p in _candidate_dirs if p.exists()), None)
default_data_dir = str(_existing_local_dir or _candidate_dirs[0])

_source_options = ["Upload dataset folder", "Upload dataset (.zip)", "Local directory path"]
_default_source_idx = 2 if _existing_local_dir is not None else 0
dataset_source = st.sidebar.radio(
    "Dataset Source (for browsing & batch export)",
    _source_options,
    index=_default_source_idx,
)

active_dataset_path = ""
dataset_upload_error = None

if dataset_source == "Upload dataset folder":
    st.sidebar.caption("Select a folder containing `A/` and `B/` subfolders (or `train`/`val`/`test` splits).")
    dir_files = st.sidebar.file_uploader(
        "Select Dataset Folder",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        accept_multiple_files="directory",
        key="dataset_dir_uploader",
    )
    if dir_files:
        active_dataset_path = prepare_uploaded_directory(dir_files) or ""
elif dataset_source == "Upload dataset (.zip)":
    st.sidebar.caption("Upload a `.zip` archive containing `A/` and `B/` subfolders (recommended for Safari/mobile or large datasets).")
    zip_file = st.sidebar.file_uploader(
        "Upload Dataset Archive (.zip)",
        type=["zip"],
        key="dataset_zip_uploader",
    )
    if zip_file is not None:
        active_dataset_path, dataset_upload_error = prepare_uploaded_zip(zip_file)
        active_dataset_path = active_dataset_path or ""
else:
    active_dataset_path = st.sidebar.text_input("Dataset Directory Path", value=default_data_dir)

discovered_scopes, discovery_err = ({}, None)
if dataset_upload_error:
    st.sidebar.error(dataset_upload_error)
elif active_dataset_path:
    discovered_scopes, discovery_err = discover_dataset_pairs(active_dataset_path)
    if discovered_scopes:
        first_count = len(next(iter(discovered_scopes.values())))
        st.sidebar.success(f"✓ Dataset ready: {first_count} pair(s) detected.")
    elif dataset_source != "Local directory path":
        st.sidebar.warning(discovery_err)

# ------------------------------------------------------------------
# Main View
# ------------------------------------------------------------------
st.title("🛰️ Bi-Temporal Satellite Deforestation Detection Platform")
st.markdown(
    "Automated pixel-level forest change segmentation comparing pre-change ($T_1$) and post-change ($T_2$) "
    "optical satellite observations using Siamese deep neural networks."
)

tab_infer, tab_about = st.tabs(["🔍 Interactive Change Detection", "ℹ️ Benchmark Dataset Info"])

with tab_infer:
    col_input, col_pred = st.columns([1, 1])

    _has_active_dataset = len(discovered_scopes) > 0
    input_mode = col_input.radio(
        "Choose Input Mode:",
        ["Inspect pair from dataset", "Upload single image pair (A & B)"],
        index=0 if _has_active_dataset else 1,
    )

    pil_a, pil_b, gt_mask = None, None, None
    sample_name = ""

    if input_mode == "Inspect pair from dataset":
        if _has_active_dataset:
            scope_keys = list(discovered_scopes.keys())
            # Prefer test split by default for quick inspection when multiple splits exist
            default_inspect_idx = next((i for i, k in enumerate(scope_keys) if k.startswith("test split")), 0)
            if len(scope_keys) > 1:
                inspect_scope = col_input.selectbox("Dataset Split / Group", scope_keys, index=default_inspect_idx)
            else:
                inspect_scope = scope_keys[0]

            inspect_pairs = discovered_scopes[inspect_scope]
            pair_map = {f"{pid} ({pa.name})": (pa, pb) for pid, pa, pb in inspect_pairs}
            selected_label = col_input.selectbox("Select Image Pair", list(pair_map.keys()))
            if selected_label:
                path_a, path_b = pair_map[selected_label]
                sample_name = path_a.name
                label_dir = path_a.parent.parent / "label"
                path_l = None
                if label_dir.is_dir():
                    cand_l = label_dir / path_a.name
                    if not cand_l.is_file():
                        cand_l = next(
                            (f for f in label_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS and f.stem == path_a.stem),
                            None,
                        )
                    path_l = cand_l

                pil_a = Image.open(path_a)
                pil_b = Image.open(path_b)
                if path_l is not None and path_l.is_file():
                    gt_img = Image.open(path_l).convert("L").resize((224, 224), Image.NEAREST)
                    gt_mask = (np.array(gt_img) >= 128).astype(np.float32)
        else:
            if dataset_source == "Local directory path" and discovery_err:
                col_input.info(f"{discovery_err} Or switch **Dataset Source** in the sidebar to upload a folder / `.zip`.")
            else:
                col_input.info("Select a dataset folder or upload a `.zip` archive in the **System Controls** sidebar to browse pairs here.")

    else:
        file_a = col_input.file_uploader("Upload Image A (Pre-change / T1)", type=["png", "jpg", "jpeg", "tif"])
        file_b = col_input.file_uploader("Upload Image B (Post-change / T2)", type=["png", "jpg", "jpeg", "tif"])
        if file_a and file_b:
            pil_a = Image.open(file_a)
            pil_b = Image.open(file_b)
            sample_name = f"{file_a.name} & {file_b.name}"

    if pil_a is not None and pil_b is not None:
        if model is None or not status_info["success"]:
            col_pred.error(status_info["message"])
        else:
            t_a, t_b, np_a, np_b = preprocess_images(pil_a, pil_b, img_size=224)
            t_a = t_a.to(device)
            t_b = t_b.to(device)

            with st.spinner("Executing Siamese forward pass & change detection..."):
                if model_choice == "vit_b_16":
                    logits, attn_a, attn_b = model.forward_with_attention(t_a, t_b)
                    diff_heatmap, _, _ = compute_bitemporal_attention_difference(attn_a, attn_b)
                else:
                    logits = model(t_a, t_b)
                    diff_heatmap = None

                probs = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
                valid_mask = np.isfinite(probs)
                valid_pixels = int(valid_mask.sum())

                pred_mask = np.where(valid_mask & (probs >= prob_threshold), 1.0, 0.0).astype(np.float32)

                deforest_pixels = int((valid_mask & (probs >= prob_threshold)).sum())
                deforest_pct = (deforest_pixels / valid_pixels) * 100.0 if valid_pixels > 0 else 0.0

                overlay_img = create_mask_overlay(np_b, pred_mask, alpha=overlay_alpha)

            with col_pred:
                st.subheader("Change Detection Summary")
                st.metric("Estimated Deforestation Area", f"{deforest_pct:.2f}% of tile")
                st.metric("Deforested Pixels Detected", f"{deforest_pixels:,} / {valid_pixels:,}")

                if deforest_pct > 0.5:
                    st.markdown(f"<div class='badge-deforest'>⚠️ Deforestation Change Detected ({deforest_pct:.2f}%)</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='badge-stable'>✅ Forest Canopy Stable (< 0.5% Change)</div>", unsafe_allow_html=True)

                if gt_mask is not None:
                    gt_pct = (gt_mask.sum() / gt_mask.size) * 100.0
                    st.markdown(f"**Ground Truth Deforestation:** {gt_pct:.2f}%")
                    # Live segmentation metrics
                    m_live = compute_segmentation_metrics(torch.from_numpy(logits.squeeze(0).detach().cpu().numpy()).unsqueeze(0), torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0), threshold=prob_threshold)
                    c_iou, c_dice, c_prec, c_rec = st.columns(4)
                    c_iou.metric("Sample IoU", f"{m_live['iou']*100:.1f}%")
                    c_dice.metric("Sample Dice", f"{m_live['dice']*100:.1f}%")
                    c_prec.metric("Precision", f"{m_live['precision']*100:.1f}%")
                    c_rec.metric("Recall", f"{m_live['recall']*100:.1f}%")

            st.markdown("---")
            st.subheader("Visual Analysis & Change Overlays")

            row1_col1, row1_col2, row1_col3 = st.columns(3)
            with row1_col1:
                st.image(np_a, caption="Image A: Pre-Change (Time 1)", use_container_width=True)
            with row1_col2:
                st.image(np_b, caption="Image B: Post-Change (Time 2)", use_container_width=True)
            with row1_col3:
                st.image(overlay_img, caption="Predicted Deforestation Overlay (on Image B)", use_container_width=True)

            row2_col1, row2_col2, row2_col3 = st.columns(3)
            with row2_col1:
                st.image(pred_mask, caption=f"Predicted Binary Mask (Cutoff: {prob_threshold:.2f})", clamp=True, use_container_width=True)
            with row2_col2:
                if gt_mask is not None:
                    st.image(gt_mask, caption="Ground Truth Mask (Forest-Change)", clamp=True, use_container_width=True)
                else:
                    st.info("Ground truth not available for custom uploads.")
            with row2_col3:
                if diff_heatmap is not None:
                    attn_vis = create_heatmap_overlay(np_b, diff_heatmap, alpha=0.55)
                    st.image(attn_vis, caption="Attention Rollout Differential (|Delta R|)", use_container_width=True)
                else:
                    st.info("Attention Rollout is available for ViT-Base/16.")

    st.markdown("---")
    st.subheader("📥 Export Full Dataset Results (.xlsx)")

    if not discovered_scopes:
        st.info(
            "Upload a dataset folder or `.zip` archive in the **System Controls** sidebar "
            "(or specify a valid local directory path) to batch-analyse all image pairs and download `.xlsx` results."
        )
    elif model is None or not status_info["success"]:
        st.error(status_info["message"])
    else:
        scope_options = list(discovered_scopes.keys())
        selected_scope = st.selectbox(
            "Dataset Pairs to Export",
            scope_options,
            index=0,
        )
        pairs_to_export = discovered_scopes[selected_scope]

        if st.button(
            f"⚙️ Analyse All {len(pairs_to_export)} Pair(s) & Generate .xlsx",
            type="primary",
            width="stretch",
        ):
            progress_bar = st.progress(0.0, text=f"Analysing 0 / {len(pairs_to_export)} pairs...")

            def _on_progress(done: int, total: int):
                progress_bar.progress(done / total, text=f"Analysing {done} / {total} pairs...")

            rows = analyze_dataset_pairs(
                model=model,
                device=device,
                pairs=pairs_to_export,
                threshold=prob_threshold,
                img_size=224,
                batch_size=8,
                progress_callback=_on_progress,
            )
            progress_bar.empty()

            excel_bytes = build_results_excel(rows)
            st.session_state["dataset_export_data"] = {
                "rows": rows,
                "excel_bytes": excel_bytes,
                "dataset_path": active_dataset_path,
                "scope": selected_scope,
                "model_choice": model_choice,
                "threshold": round(float(prob_threshold), 4),
            }

        export_state = st.session_state.get("dataset_export_data")
        if export_state:
            settings_changed = (
                export_state["dataset_path"] != active_dataset_path
                or export_state["scope"] != selected_scope
                or export_state["model_choice"] != model_choice
                or export_state["threshold"] != round(float(prob_threshold), 4)
            )
            if settings_changed:
                st.warning(
                    "Sidebar settings or dataset selection changed since the report below was generated. "
                    "Click **Analyse All ... & Generate .xlsx** above to refresh."
                )

            df_export = pd.DataFrame(export_state["rows"], columns=EXPORT_COLUMNS)
            st.caption(
                f"Prepared **{len(df_export)}** image pair(s) from `{export_state['scope']}` "
                f"using **{PROJECT_MODELS[export_state['model_choice']]['label']}** "
                f"(Threshold: {export_state['threshold']:.2f})."
            )
            st.dataframe(df_export, width="stretch", hide_index=True)

            st.download_button(
                label="📥 Download Dataset Results (.xlsx)",
                data=export_state["excel_bytes"],
                file_name="forest_change_dataset_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                width="stretch",
            )

with tab_about:
    st.subheader("Forest-Change Benchmark Overview")
    st.markdown("""
    - **Total Benchmark Pairs:** 334 bi-temporal satellite pairs ($480 \\times 480$ RGB).
    - **Splits:** Train = 270 pairs, Validation = 31 pairs, Test = 33 pairs.
    - **Average Deforestation Coverage:** ~4.5% (demonstrating severe real-world spatial class imbalance).
    - **Temporal Baseline:** ~1-year observation interval across tropical and subtropical forest regions.
    - **Models Compared:**
      1. **Siamese ResNet-50:** Weight-shared convolutional feature pyramid with multi-scale difference fusion.
      2. **Siamese ViT-Base/16:** Weight-shared Vision Transformer with patch-level temporal difference and Attention Rollout.
    """)
