import os, sys, time, tempfile, io, traceback, subprocess, threading, json, shutil
import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use('QtAgg')
import pandas as pd
import seaborn as sns

from pathlib import Path
from typing import List, Dict, Optional, Callable

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PIL import Image

from qtpy.QtWidgets import (
    QGroupBox, QVBoxLayout, QPushButton, QWidget,
    QHBoxLayout, QLabel, QLineEdit, QFileDialog, QTextEdit, QSizePolicy,
    QComboBox, QFrame
)
from qtpy.QtCore import QObject, QEvent

def show_info(message: str):
    from napari.utils.notifications import show_info as _show_info
    _show_info(message)

def show_error(message: str):
    from napari.utils.notifications import show_error as _show_error
    _show_error(message)

APP_DIR  = Path(__file__).parent
CFG_FILE = APP_DIR / "config.json"
APP_DIR.mkdir(parents=True, exist_ok=True)

def _sitk_to_numpy_and_scale(img):
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    finite = np.isfinite(arr)
    if finite.any():
        lo, hi = np.percentile(arr[finite], [1, 99])
        if hi > lo:
            arr = np.clip(arr, lo, hi)
            arr = (arr - lo) / (hi - lo)
    sx, sy, sz = img.GetSpacing()
    return arr, (sz, sy, sx)

def _auto_device_default() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

APP_TITLE       = "Pancreatic radiomics analysis tool"
DEFAULT_DATASET = os.environ.get("NNV_DATASET", "555")
DEFAULT_CONFIG  = os.environ.get("NNV_CONFIG",  "3d_fullres")
DEFAULT_FOLDS   = os.environ.get("NNV_FOLDS",   "0")

current_dir = Path(__file__).parent
DEFAULT_CFG = {
    "images_dir":      os.environ.get("NNV_IMAGES",     str(current_dir)),
    "labels_dir":      os.environ.get("NNV_LABELS",     str(current_dir)),
    "preds_dir":       os.environ.get("NNV_PREDS",      str(current_dir / "predicts")),
    "results_dir":     os.environ.get("nnUNet_results", str(current_dir / "nnUNet_results")),
    "dataset_id":      DEFAULT_DATASET,
    "config":          DEFAULT_CONFIG,
    "folds":           DEFAULT_FOLDS,
    "checkpoint_file": "",
}

def load_cfg() -> dict:
    if CFG_FILE.exists():
        try:
            return {**DEFAULT_CFG, **json.loads(CFG_FILE.read_text(encoding="utf-8"))}
        except Exception:
            pass
    return DEFAULT_CFG.copy()

def save_cfg(cfg: dict):
    CFG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

CFG = load_cfg()

def resolve_checkpoint_best(cfg: dict) -> Path:
    if cfg.get("checkpoint_file"):
        p = Path(cfg["checkpoint_file"])
        if p.exists():
            return p
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    results = Path(cfg["results_dir"])
    ds_id   = str(cfg["dataset_id"]).strip()
    config  = str(cfg["config"]).strip()
    folds   = str(cfg["folds"]).strip()
    pattern  = f"Dataset{ds_id}_*/nnUNetTrainer__nnUNetPlans__{config}/fold_{folds}/checkpoint_best.pth"
    pattern2 = f"**/Dataset{ds_id}_*/nnUNetTrainer__nnUNetPlans__{config}/fold_{folds}/checkpoint_best.pth"
    hits = sorted(results.glob(pattern)) or sorted(results.glob(pattern2))
    if hits:
        return hits[0]
    raise FileNotFoundError(
        "Could not locate checkpoint_best.pth.\n"
        f"Searched under: {results}\n"
        f"Dataset ID={ds_id}, Config={config}, Folds={folds}"
    )

def build_predict_cmd(i_dir: Path, o_dir: Path, cfg: dict) -> list:
    _ = resolve_checkpoint_best(cfg)
    device = str(cfg.get("device", _auto_device_default())).lower()
    return [
        "nnUNetv2_predict",
        "-i", str(i_dir), "-o", str(o_dir),
        "-d", str(cfg["dataset_id"]),
        "-c", str(cfg["config"]),
        "-f", str(cfg["folds"]),
        "-chk", "checkpoint_best.pth",
        "-device", device,
        "--disable_tta", "-npp", "1", "-nps", "1",
    ]

def _default_images_dir() -> Path:
    v = os.environ.get("NNV_IMAGES", "")
    return Path(v) if v else Path.home()

def _default_preds_dir() -> Path:
    v = os.environ.get("NNV_PREDS", "")
    return Path(v) if v else (Path.home() / "nnunet_preds")

def _default_labels_dir(images_dir: Path) -> Optional[Path]:
    cand = images_dir.parent / "labelsTr"
    return cand if cand.exists() else None

def _stem_of(p: Path) -> str:
    n = p.name
    if n.endswith(".nii.gz"): return n[:-7]
    if n.endswith(".nii"):    return n[:-4]
    return p.stem

def _nii_candidates(stem: str, folder: Path) -> List[Path]:
    out = []
    out.extend(folder.glob(f"{stem}.nii"))
    out.extend(folder.glob(f"{stem}.nii.gz"))
    return out


# ── Application state ────────────────────────────────────────────────────────
class AppState:
    def __init__(self, viewer):
        self.viewer   = viewer
        self.images_dir: Path = _default_images_dir()
        self.preds_dir:  Path = _default_preds_dir()
        self.labels_dir: Optional[Path] = _default_labels_dir(self.images_dir)
        self.images: List[Path]      = []
        self.labels: Dict[str, Path] = {}
        self.preds:  Dict[str, Path] = {}
        self.idx: int = 0
        self.cmd_preview_updater: Optional[Callable[[], None]] = None
        self.modality_selected      = False
        self.on_modality_selected_cb = None
        # clinical widget refs (set in build_data_preparation_panel)
        self._edit_weight  = None
        self._edit_height  = None
        self._edit_hba1c   = None
        self._edit_glu120  = None
        self._combo_stage  = None
        self._combo_visit  = None
        # callbacks
        self.load_extracted_points_func = None
        self.update_plot_func           = None
        self.reload_group_csv_func      = None
        self.last_radiomics_csv         = None
        self.group_csv_path             = None
        self.show_3d_surface            = None

    def current_image_path(self) -> Optional[Path]:
        if not self.images: return None
        return self.images[self.idx]

    def set_single_image(self, image_path: Path, pred_path: Optional[Path] = None):
        if not Path(image_path).exists():
            raise FileNotFoundError(f"MRI file not found: {image_path}")
        self.images = [Path(image_path)]
        self.labels.clear(); self.preds.clear(); self.idx = 0
        if pred_path and Path(pred_path).exists():
            self.preds[_stem_of(Path(image_path))] = Path(pred_path)

    def _load_image_resilient(self, path: Path, name: Optional[str] = None):
        try:
            img = sitk.ReadImage(str(path))
            data, scale = _sitk_to_numpy_and_scale(img)
            self._last_sitk_img = img
            self.viewer.add_image(data, name=name or f"img:{path.stem}",
                                  scale=scale, contrast_limits=(0.0, 1.0))
            return
        except Exception as e_sitk:
            pass
        try:
            import nibabel as nib
            nii   = nib.load(str(path))
            data  = nii.get_fdata(dtype=np.float32)
            zooms = nii.header.get_zooms()
            scale = tuple(float(x) for x in zooms[:data.ndim]) if len(zooms) >= data.ndim else (1.0,)*data.ndim
            self.viewer.add_image(data, name=name or f"img:{path.stem}", scale=scale,
                                  contrast_limits=(float(np.percentile(data,1)), float(np.percentile(data,99))))
        except Exception as e2:
            try: self.viewer.open(str(path))
            except Exception as e3:
                show_error(f"Failed to load {path.name}")
                raise

    def _load_labels_resilient(self, path: Path, name: Optional[str] = None):
        try:
            ref = getattr(self, "_last_sitk_img", None)
            lab = sitk.ReadImage(str(path))
            if ref is not None:
                lab = sitk.Resample(lab, ref, sitk.Transform(),
                                    sitk.sitkNearestNeighbor, 0, lab.GetPixelID())
            sx, sy, sz = lab.GetSpacing()
            arr = sitk.GetArrayFromImage(lab).astype(np.int32)
            self.viewer.add_labels(arr, name=name or f"lab:{path.stem}", scale=(sz,sy,sx))
            return
        except Exception: pass
        try:
            import nibabel as nib
            nii   = nib.load(str(path))
            arr   = nii.get_fdata().astype(np.int32)
            zooms = nii.header.get_zooms()
            scale = tuple(float(x) for x in zooms[:arr.ndim]) if len(zooms) >= arr.ndim else (1.0,)*arr.ndim
            self.viewer.add_labels(arr, name=name or f"lab:{path.stem}", scale=scale)
        except Exception as e:
            show_error(f"Failed to load labels {path.name}: {e}")

    def add_or_refresh_prediction_layer(self, pred_path: Path):
        p = Path(pred_path)
        if not p.is_file(): return
        stem = _stem_of(p)
        try:
            for lyr in list(self.viewer.layers):
                if lyr.name.startswith("pred:"): self.viewer.layers.remove(lyr)
        except Exception: pass
        try:
            ref = getattr(self, "_last_sitk_img", None)
            lab = sitk.ReadImage(str(p))
            if ref is not None:
                lab = sitk.Resample(lab, ref, sitk.Transform(),
                                    sitk.sitkNearestNeighbor, 0, lab.GetPixelID())
            sx, sy, sz = lab.GetSpacing()
            arr = sitk.GetArrayFromImage(lab).astype(np.int32)
            self.viewer.add_labels(arr, name=f"pred:{stem}", scale=(sz,sy,sx), opacity=0.45)
            return
        except Exception: pass
        try:
            import nibabel as nib
            nii   = nib.load(str(p))
            arr   = nii.get_fdata().astype(np.int32)
            zooms = nii.header.get_zooms()
            scale = tuple(float(x) for x in zooms[:arr.ndim]) if len(zooms) >= arr.ndim else (1.0,)*arr.ndim
            self.viewer.add_labels(arr, name=f"pred:{stem}", scale=scale, opacity=0.45)
        except Exception as e:
            show_error(f"Failed to load prediction {pred_path.name}: {e}")

    def load_current(self):
        if not self.images:
            show_error("No image loaded."); return
        while len(self.viewer.layers): self.viewer.layers.pop(-1)
        img  = self.images[self.idx]
        stem = _stem_of(img)
        self._load_image_resilient(img, name=f"img:{stem}")
        if stem in self.labels: self._load_labels_resilient(self.labels[stem], name=f"lab:{stem}")
        if stem in self.preds:
            try: self.add_or_refresh_prediction_layer(self.preds[stem])
            except Exception: pass
        try:
            self.viewer.reset_view()
            self.viewer.dims.set_current_step(0, 0)
        except Exception: pass
        self.viewer.status = f"{self.idx+1}/{len(self.images)}  {img.name}"
        show_info(self.viewer.status)


# ── Widget 1: Data preparation ───────────────────────────────────────────────
def build_data_preparation_panel(viewer, state: AppState):
    g   = QGroupBox("Data preparation")
    lay = QVBoxLayout(g)
    lay.setContentsMargins(8, 8, 8, 8)
    lay.setSpacing(6)

    _img_path = {"v": None}

    # ── MRI File ──────────────────────────────────────────────────────────
    row_img = QHBoxLayout()
    row_img.addWidget(QLabel("MRI File"))
    btn_sel_img = QPushButton("Select")
    row_img.addWidget(btn_sel_img)
    lay.addLayout(row_img)

    lbl_img_path = QLabel("—")
    lbl_img_path.setStyleSheet("color: gray; font-size: 10px;")
    lay.addWidget(lbl_img_path)

    # Image info labels (hidden until image loaded)
    lbl_img_info = QLabel("")
    lbl_img_info.setStyleSheet("color: gray; font-size: 10px;")
    lbl_img_info.setWordWrap(True)
    lbl_img_info.setVisible(False)
    lay.addWidget(lbl_img_info)

    def _select_image():
        f, _ = QFileDialog.getOpenFileName(g, "Select MRI", str(_default_images_dir()),
                                            "NIfTI (*.nii *.nii.gz);;All files (*)")
        if f:
            try:
                state.preds_dir = Path(CFG.get("preds_dir", str(current_dir / "predicts")))
                state.set_single_image(Path(f))
                state.load_current()
                lbl_img_path.setText(Path(f).name)

                # ── Extract and display image information ──────────────────
                img_sitk = sitk.ReadImage(str(f))
                size     = img_sitk.GetSize()          # (x, y, z) voxels
                spacing  = img_sitk.GetSpacing()       # (sx, sy, sz) mm
                direction = img_sitk.GetDirection()    # 9-element tuple

                volume_mm3 = size[0]*size[1]*size[2] * spacing[0]*spacing[1]*spacing[2]
                sp_str  = f"{spacing[0]:.2f} × {spacing[1]:.2f} × {spacing[2]:.2f} mm"
                sz_str  = f"{size[0]} × {size[1]} × {size[2]} voxels"
                # Format direction matrix as 3×3
                d = direction
                dir_str = (f"[{d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f}]\n"
                           f"[{d[3]:.2f}, {d[4]:.2f}, {d[5]:.2f}]\n"
                           f"[{d[6]:.2f}, {d[7]:.2f}, {d[8]:.2f}]")

                info_text = (f"Volume : {volume_mm3/1000:.1f} cm³  ({sz_str})\n"
                             f"Spacing: {sp_str}\n"
                             f"Direction:\n{dir_str}")
                lbl_img_info.setText(info_text)
                lbl_img_info.setVisible(True)

                show_info(f"Loaded: {Path(f).name}")
            except Exception as e:
                show_error(f"Load failed: {e}\n{traceback.format_exc()}")

    btn_sel_img.clicked.connect(_select_image)

    sep0 = QFrame(); sep0.setFrameShape(QFrame.HLine); sep0.setFrameShadow(QFrame.Sunken)
    lay.addWidget(sep0)

    # ── MRI Type ──────────────────────────────────────────────────────────
    row_mod = QHBoxLayout()
    row_mod.addWidget(QLabel("MRI Type"))
    combo_modality = QComboBox()
    combo_modality.addItems(["— select —", "Water", "Fat", "In-phase", "Out-phase"])
    combo_modality.setEnabled(False)
    row_mod.addWidget(combo_modality)
    row_mod.addStretch()
    lay.addLayout(row_mod)

    _MODALITY_MAP = {"Water":"666","Fat":"777","In-phase":"888","Out-phase":"999"}

    def _on_modality_changed(label: str):
        if label not in _MODALITY_MAP: return
        ds_id = _MODALITY_MAP[label]
        CFG["dataset_id"]      = ds_id
        CFG["modality_label"]  = label
        CFG["checkpoint_file"] = ""
        save_cfg(CFG)
        show_info(f"MRI Type: {label} (Dataset {ds_id})")
        state.modality_selected = True
        if state.on_modality_selected_cb:
            state.on_modality_selected_cb()

    combo_modality.currentTextChanged.connect(_on_modality_changed)

    def _on_layers_changed(event=None):
        has_img = any(getattr(l,"name","").startswith("img:") for l in viewer.layers)
        combo_modality.setEnabled(has_img)

    viewer.layers.events.inserted.connect(_on_layers_changed)
    viewer.layers.events.removed.connect(_on_layers_changed)

    sep1 = QFrame(); sep1.setFrameShape(QFrame.HLine); sep1.setFrameShadow(QFrame.Sunken)
    lay.addWidget(sep1)

    # ── Visit ─────────────────────────────────────────────────────────────
    from qtpy.QtWidgets import QRadioButton, QButtonGroup
    row_visit = QHBoxLayout()
    row_visit.addWidget(QLabel("Visit"))
    radio_bl   = QRadioButton("Baseline")
    radio_12m  = QRadioButton("12 Months")
    radio_bl.setChecked(True)
    visit_group = QButtonGroup()
    visit_group.addButton(radio_bl)
    visit_group.addButton(radio_12m)
    for rb in (radio_bl, radio_12m):
        row_visit.addWidget(rb)
    row_visit.addStretch()
    lay.addLayout(row_visit)

    class _VisitProxy:
        def currentText(self):
            if radio_12m.isChecked(): return "12 Months"
            return "Baseline"

    combo_visit = _VisitProxy()

    # ── Weight ────────────────────────────────────────────────────────────
    row_w = QHBoxLayout()
    row_w.addWidget(QLabel("Weight (kg)"))
    edit_weight = QLineEdit(); edit_weight.setPlaceholderText("e.g. 70.5")
    row_w.addWidget(edit_weight)
    lay.addLayout(row_w)

    # ── Height ────────────────────────────────────────────────────────────
    row_h = QHBoxLayout()
    row_h.addWidget(QLabel("Height (cm)"))
    edit_height = QLineEdit(); edit_height.setPlaceholderText("e.g. 175.5")
    row_h.addWidget(edit_height)
    lay.addLayout(row_h)

    # ── BSA (auto-calculated) ─────────────────────────────────────────────
    from qtpy.QtWidgets import QDialog, QDialogButtonBox
    from qtpy.QtCore import Qt

    row_bsa = QHBoxLayout()
    lbl_bsa = QLabel("BSA: — (m<sup>2</sup>)")
    lbl_bsa.setTextFormat(Qt.RichText)
    row_bsa.addWidget(lbl_bsa)

    btn_bsa_info = QPushButton("ℹ")
    btn_bsa_info.setFixedSize(20, 20)
    btn_bsa_info.setFlat(True)
    btn_bsa_info.setStyleSheet(
        "QPushButton { color: #4a90d9; font-weight: bold; font-size: 12px; border: none; }"
        "QPushButton:hover { color: #1a60a9; }"
    )
    row_bsa.addWidget(btn_bsa_info)
    row_bsa.addStretch()
    lay.addLayout(row_bsa)

    def _show_bsa_info():
        dlg = QDialog()
        dlg.setWindowTitle("BSA Formula")
        dlg.setMinimumWidth(320)
        dlg_lay = QVBoxLayout(dlg)
        info = QLabel(
            "<b>Body Surface Area (Mosteller formula)</b><br><br>"
            "BSA = √( Height(cm) × Weight(kg) / 3600 )<br><br>"
            "Unit: m²"
        )
        info.setWordWrap(True)
        info.setTextFormat(Qt.RichText)
        dlg_lay.addWidget(info)
        btns = QDialogButtonBox(QDialogButtonBox.Ok)
        btns.accepted.connect(dlg.accept)
        dlg_lay.addWidget(btns)
        dlg.exec_()

    btn_bsa_info.clicked.connect(_show_bsa_info)

    def _update_bsa():
        try:
            bsa = (float(edit_height.text()) * float(edit_weight.text()) / 3600) ** 0.5
            lbl_bsa.setText(f"BSA: {bsa:.4f} (m<sup>2</sup>)")
        except ValueError:
            lbl_bsa.setText("BSA: — (m<sup>2</sup>)")

    edit_weight.textChanged.connect(_update_bsa)
    edit_height.textChanged.connect(_update_bsa)

    # ── HbA1c ────────────────────────────────────────────────────────────
    row_hba = QHBoxLayout()
    row_hba.addWidget(QLabel("HbA1c (%)"))
    edit_hba1c = QLineEdit(); edit_hba1c.setPlaceholderText("e.g. 5.8")
    row_hba.addWidget(edit_hba1c)
    lay.addLayout(row_hba)

    # ── GLU120 ───────────────────────────────────────────────────────────
    row_glu = QHBoxLayout()
    row_glu.addWidget(QLabel("GLU120 (mg/dL)"))
    edit_glu120 = QLineEdit(); edit_glu120.setPlaceholderText("e.g. 120.1")
    row_glu.addWidget(edit_glu120)
    lay.addLayout(row_glu)

    # ── T1D Stage ────────────────────────────────────────────────────────
    row_stage = QHBoxLayout()
    lbl_stage = QLabel("T1D Stage")
    lbl_stage.setToolTip("Click ℹ for stage definitions")
    row_stage.addWidget(lbl_stage)

    btn_stage_info = QPushButton("ℹ")
    btn_stage_info.setFixedSize(20, 20)
    btn_stage_info.setFlat(True)
    btn_stage_info.setStyleSheet(
        "QPushButton { color: #4a90d9; font-weight: bold; font-size: 12px; border: none; }"
        "QPushButton:hover { color: #1a60a9; }"
    )
    btn_stage_info.setToolTip("T1D Stage definitions")
    row_stage.addWidget(btn_stage_info)

    combo_stage = QComboBox()
    combo_stage.addItems(["—", "0", "SAB", "1", "2", "3"])
    row_stage.addWidget(combo_stage)
    row_stage.addStretch()
    lay.addLayout(row_stage)

    def _show_stage_info():
        dlg = QDialog()
        dlg.setWindowTitle("T1D Stage Definitions")
        dlg.setMinimumWidth(360)
        dlg_lay = QVBoxLayout(dlg)
        info = QLabel(
            "<b>Type 1 Diabetes Stage Classification</b><br><br>"
            "<b>Stage 0</b> — Presymptomatic: ≥2 islet autoantibodies,<br>"
            "&nbsp;&nbsp;&nbsp;&nbsp;normal glucose tolerance<br><br>"
            "<b>SAB</b> — Single autoantibody positive<br><br>"
            "<b>Stage 1</b> — Presymptomatic: ≥2 autoantibodies,<br>"
            "&nbsp;&nbsp;&nbsp;&nbsp;normal glucose, dysglycemia absent<br><br>"
            "<b>Stage 2</b> — Presymptomatic: ≥2 autoantibodies,<br>"
            "&nbsp;&nbsp;&nbsp;&nbsp;abnormal glucose (dysglycemia)<br><br>"
            "<b>Stage 3</b> — Symptomatic: clinical diagnosis of T1D"
        )
        info.setWordWrap(True)
        info.setTextFormat(Qt.RichText)
        dlg_lay.addWidget(info)
        btns = QDialogButtonBox(QDialogButtonBox.Ok)
        btns.accepted.connect(dlg.accept)
        dlg_lay.addWidget(btns)
        dlg.exec_()

    btn_stage_info.clicked.connect(_show_stage_info)

    # Store widget refs on state for cross-panel access
    state._edit_weight  = edit_weight
    state._edit_height  = edit_height
    state._edit_hba1c   = edit_hba1c
    state._edit_glu120  = edit_glu120
    state._combo_stage  = combo_stage
    state._combo_visit  = combo_visit

    viewer.window.add_dock_widget(g, area="left", name="Data preparation")


# ── Widget 2: Pancreas Radiomic Analysis ─────────────────────────────────────
def build_pyradiomics_panel(viewer, state: AppState):
    box = QGroupBox("Pancreas Radiomic Analysis")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(8, 8, 8, 8)
    lay.setSpacing(6)

    # ── Output Path ───────────────────────────────────────────────────────
    row_out = QHBoxLayout()
    row_out.addWidget(QLabel("Output Path"))
    out_edit = QLineEdit(str(CFG.get("preds_dir", str(current_dir / "predicts"))))
    btn_browse = QPushButton("Browse")
    row_out.addWidget(out_edit)
    row_out.addWidget(btn_browse)
    lay.addLayout(row_out)

    def _apply_out_dir(p: str):
        p = (p or "").strip()
        if not p: return
        CFG["preds_dir"] = p
        save_cfg(CFG)
        try:
            state.preds_dir = Path(p)
            state.preds_dir.mkdir(parents=True, exist_ok=True)
        except Exception: pass

    out_edit.editingFinished.connect(lambda: _apply_out_dir(out_edit.text()))
    btn_browse.clicked.connect(lambda: (
        lambda p: (_apply_out_dir(p), out_edit.setText(p)) if p else None
    )(QFileDialog.getExistingDirectory(box, "Select output folder", out_edit.text())))

    sep0 = QFrame(); sep0.setFrameShape(QFrame.HLine); sep0.setFrameShadow(QFrame.Sunken)
    lay.addWidget(sep0)

    # ── Device ────────────────────────────────────────────────────────────
    device      = _auto_device_default()
    device_icon = "GPU (CUDA)" if device == "cuda" else "CPU (no GPU found)"
    lbl_device  = QLabel(f"Device: {device_icon}")
    lay.addWidget(lbl_device)

    # ── Run Segmentation ──────────────────────────────────────────────────
    btn_run_seg = QPushButton("Run Segmentation")
    btn_run_seg.setEnabled(False)
    lay.addWidget(btn_run_seg)

    def _on_modality_selected():
        btn_run_seg.setEnabled(True)

    state.on_modality_selected_cb = _on_modality_selected

    def _on_run_seg():
        dev  = _auto_device_default()
        lbl_device.setText(f"Device: {'GPU (CUDA)' if dev == 'cuda' else 'CPU (no GPU found)'}")
        run_inference_local(viewer, state)

    btn_run_seg.clicked.connect(_on_run_seg)

    sep1 = QFrame(); sep1.setFrameShape(QFrame.HLine); sep1.setFrameShadow(QFrame.Sunken)
    lay.addWidget(sep1)

    # ── Load Segmented ────────────────────────────────────────────────────
    row_pred = QHBoxLayout()
    row_pred.addWidget(QLabel("Load Segmented"))
    btn_sel_pred = QPushButton("Select")
    row_pred.addWidget(btn_sel_pred)
    lay.addLayout(row_pred)

    lbl_pred_path = QLabel("—")
    lbl_pred_path.setStyleSheet("color: gray; font-size: 10px;")
    lay.addWidget(lbl_pred_path)

    def _select_pred():
        f, _ = QFileDialog.getOpenFileName(box, "Select Segmentation Mask",
                                            str(_default_preds_dir()),
                                            "NIfTI (*.nii *.nii.gz);;All files (*)")
        if f:
            try:
                pred     = Path(f)
                img_path = state.current_image_path()
                if not img_path:
                    show_error("Load an MRI first."); return
                stem = _stem_of(img_path)
                state.preds[stem] = pred
                state.add_or_refresh_prediction_layer(pred)
                lbl_pred_path.setText(pred.name)
                show_info(f"Segmented mask loaded: {pred.name}")
                _refresh_state()
                # Auto-render 3D surface
                if state.show_3d_surface:
                    state.show_3d_surface()
            except Exception as e:
                show_error(f"Load mask failed: {e}\n{traceback.format_exc()}")

    btn_sel_pred.clicked.connect(_select_pred)

    # (no separator after Load Segmented)

    # ── Run Feature Extraction ────────────────────────────────────────────
    extract_status = QLabel("Status: waiting for MRI + Segmented mask")
    extract_status.setStyleSheet("color: gray; font-size: 10px;")
    extract_status.setFixedHeight(16)
    extract_status.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
    lay.addWidget(extract_status)

    run_btn = QPushButton("Run Feature Extraction")
    run_btn.setEnabled(False)
    lay.addWidget(run_btn)

    def _has_mri_and_label():
        has_img = any(getattr(l,"name","").startswith("img:") for l in viewer.layers)
        has_lab = any(getattr(l,"name","").startswith(("lab:","pred:")) for l in viewer.layers)
        return has_img and has_lab

    def _refresh_state():
        ok = _has_mri_and_label()
        extract_status.setText("Ready" if ok else "Status: waiting for MRI + Segmented mask")
        run_btn.setEnabled(ok)

    def _run_extraction():
        img_path = state.current_image_path()
        if not img_path:
            show_error("No MRI loaded."); return
        stem     = _stem_of(img_path)
        lab_path = state.preds.get(stem) or state.labels.get(stem)
        if not lab_path:
            show_error("No segmented mask found."); return

        pyrad_dir = Path(state.preds_dir) / "Pyradiomics"
        pyrad_dir.mkdir(parents=True, exist_ok=True)
        savefile  = pyrad_dir / f"radiomics_{stem}_shape_binWidth128.csv"
        state.last_radiomics_csv = savefile

        run_btn.setEnabled(False)
        extract_status.setText("Running feature extraction...")

        def _worker():
            try:
                import warnings, logging, radiomics, radiomics.featureextractor
                warnings.filterwarnings(action="ignore")
                radiomics.logger.setLevel(logging.ERROR)

                image    = sitk.ReadImage(str(img_path))
                mask_raw = sitk.ReadImage(str(lab_path))
                mask_arr = sitk.GetArrayFromImage(mask_raw)
                mask_arr = (mask_arr == 1).astype("uint8")
                mask_bin = sitk.GetImageFromArray(mask_arr)
                mask_bin.CopyInformation(mask_raw)

                settings = {"binWidth":128,"resampledPixelSpacing":(1,1,1),
                            "interpolator":"sitkBSpline","normalize":True,"verbose":True}
                extractor = radiomics.featureextractor.RadiomicsFeatureExtractor(**settings)
                extractor.settings["enableCExtensions"] = True
                extractor.disableAllFeatures()
                extractor.enableFeatureClassByName("shape")
                extractor.disableAllImageTypes()
                extractor.enableImageTypeByName("Original")

                feature_vector = extractor.execute(image, mask_bin)

                cols, feats = [], []
                for name in sorted(feature_vector.keys()):
                    if "shape" in name:
                        cols.append(name); feats.append(feature_vector[name])

                result = pd.concat([pd.DataFrame({"ID":[stem]}),
                                    pd.DataFrame([feats], columns=cols)], axis=1)
                if savefile.exists():
                    result.to_csv(savefile, mode="a", header=False, index=False)
                else:
                    result.to_csv(savefile, mode="w", header=True,  index=False)

                show_info(f"Feature extraction done: {savefile.name} ({len(cols)} features)")
                extract_status.setText(f"Done: {savefile.name}")
                btn_load_pts.setEnabled(True)

            except ImportError:
                show_error("pyradiomics not found.\nInstall: pip install pyradiomics")
                extract_status.setText("Error: pyradiomics not installed")
            except Exception as e:
                show_error(f"Feature extraction failed:\n{e}\n{traceback.format_exc()}")
                extract_status.setText("Feature extraction failed")
            finally:
                run_btn.setEnabled(True)

        threading.Thread(target=_worker, daemon=True).start()

    run_btn.clicked.connect(_run_extraction)
    viewer.layers.events.inserted.connect(lambda e: _refresh_state())
    viewer.layers.events.removed.connect(lambda e: _refresh_state())
    _refresh_state()

    sep3 = QFrame(); sep3.setFrameShape(QFrame.HLine); sep3.setFrameShadow(QFrame.Sunken)
    lay.addWidget(sep3)

    # ── Load Extracted Points (placeholder — actual button is in analysis panel) ─
    # We expose a "btn_load_pts" ref so the analysis panel can enable/disable via state
    btn_load_pts = QPushButton("")  # hidden placeholder for enable-control
    btn_load_pts.setVisible(False)
    lay.addWidget(btn_load_pts)

    # ── _build_subject_data ───────────────────────────────────────────────
    def _build_subject_data():
        w_text = state._edit_weight.text() if state._edit_weight else ""
        h_text = state._edit_height.text() if state._edit_height else ""
        try:
            weight = float(w_text); height = float(h_text)
        except ValueError:
            raise ValueError("Enter valid numeric values for Weight and Height.")
        if weight <= 0 or height <= 0:
            raise ValueError("Weight and Height must be positive.")

        bsa = (height * weight / 3600) ** 0.5
        bmi = weight / (height / 100) ** 2

        csv_path = state.last_radiomics_csv
        if csv_path is None or not Path(csv_path).exists():
            pyrad_dir  = Path(state.preds_dir) / "Pyradiomics"
            candidates = sorted(pyrad_dir.glob("radiomics_*_shape_binWidth128.csv"),
                                key=lambda p: p.stat().st_mtime, reverse=True)
            if not candidates:
                raise ValueError("No radiomics CSV found. Run Feature Extraction first.")
            csv_path = candidates[0]
        csv_path = Path(csv_path)

        df = pd.read_csv(csv_path)
        insert_cols = {}
        if "Weight_kg" not in df.columns: insert_cols["Weight_kg"] = weight
        if "Height_cm" not in df.columns: insert_cols["Height_cm"] = height
        if "BSA"       not in df.columns: insert_cols["BSA"]       = round(bsa, 6)
        if insert_cols:
            df = pd.concat([df[["ID"]], pd.DataFrame([insert_cols], index=df.index),
                            df.drop(columns=["ID"])], axis=1)

        for col in ("original_shape_VoxelVolume","original_shape_SurfaceArea","original_shape_MeshVolume"):
            norm = f"{col}_per_BSA"
            if col in df.columns and norm not in df.columns:
                df[norm] = pd.to_numeric(df[col], errors="coerce") / bsa

        df.to_csv(csv_path, index=False)

        col_map = {
            "original_shape_MeshVolume":"MeshVolume","original_shape_SurfaceArea":"SurfaceArea",
            "original_shape_VoxelVolume":"VoxelVolume","original_shape_Elongation":"Elongation",
            "original_shape_Flatness":"Flatness","original_shape_LeastAxisLength":"LeastAxisLength",
            "original_shape_MajorAxisLength":"MajorAxisLength",
            "original_shape_Maximum2DDiameterColumn":"Maximum2DDiameterColumn",
            "original_shape_Maximum2DDiameterRow":"Maximum2DDiameterRow",
            "original_shape_Maximum2DDiameterSlice":"Maximum2DDiameterSlice",
            "original_shape_Maximum3DDiameter":"Maximum3DDiameter",
            "original_shape_MinorAxisLength":"MinorAxisLength",
            "original_shape_Sphericity":"Sphericity","original_shape_SurfaceVolumeRatio":"SurfaceVolumeRatio",
        }
        row0 = df.iloc[0]

        visit_raw   = state._combo_visit.currentText() if state._combo_visit else "—"
        visit_short = {"Baseline":"bl","12 Months":"12m"}.get(visit_raw, np.nan)
        stage_val   = state._combo_stage.currentText() if state._combo_stage else "—"

        def _opt_float(text):
            try: return float(text.strip())
            except: return np.nan

        hba_text = state._edit_hba1c.text() if state._edit_hba1c else ""
        glu_text = state._edit_glu120.text() if state._edit_glu120 else ""

        subject_data = {
            "Stage":stage_val,"BSA":bsa,"WEIGHTKG":weight,"HEIGHTCM":height,
            "BMI":round(bmi,4),"Weight_kg":weight,"Height_cm":height,
            "VISIT":visit_raw if visit_raw != "—" else np.nan,
            "VISIT_short":visit_short,
            "HBA1C_RESULT":_opt_float(hba_text),"GLU120":_opt_float(glu_text),
        }
        for src, dst in col_map.items():
            if src in df.columns:
                subject_data[dst] = pd.to_numeric(row0[src], errors="coerce")

        return subject_data, df, csv_path, bsa

    def _load_extracted_points():
        try:
            subject_data, _, _, bsa = _build_subject_data()
        except ValueError as e:
            show_error(str(e)); return
        except Exception as e:
            show_error(f"Error:\n{e}\n{traceback.format_exc()}"); return

        stage_val = state._combo_stage.currentText() if state._combo_stage else "—"
        if stage_val == "—":
            show_error("Select T1D Stage in Data preparation first."); return

        if state.update_plot_func:
            state.update_plot_func(new_subject_row=subject_data)
            show_info(f"Overlay added: Stage={stage_val}  BSA={bsa:.4f}")
        else:
            show_error("Load a CSV in Radiomic Feature Visualization first.")

    def _append_to_group_csv():
        try:
            subject_data, _, _, bsa = _build_subject_data()
        except ValueError as e:
            show_error(str(e)); return
        except Exception as e:
            show_error(f"Error:\n{e}\n{traceback.format_exc()}"); return

        group_csv = state.group_csv_path
        if group_csv is None or not Path(group_csv).exists():
            show_error("No group CSV loaded.\nUse 'Select' in Radiomic Feature Visualization first.")
            return
        try:
            df_group = pd.read_csv(group_csv)
        except Exception as e:
            show_error(f"Could not read group CSV:\n{e}"); return

        new_row = {col: np.nan for col in df_group.columns}
        for key, val in subject_data.items():
            if key in new_row: new_row[key] = val

        df_new = pd.concat([df_group, pd.DataFrame([new_row])], ignore_index=True)
        try:
            df_new.to_csv(group_csv, index=False)
            show_info(f"Row appended to {Path(group_csv).name}")
            if state.reload_group_csv_func: state.reload_group_csv_func()
        except Exception as e:
            show_error(f"Failed to append:\n{e}")

    # Store functions on state for use in analysis panel
    state.load_extracted_points_func = _load_extracted_points
    state.append_to_group_csv_func   = _append_to_group_csv
    state._btn_load_pts_enabler      = lambda enabled: btn_load_pts  # unused but kept

    viewer.window.add_dock_widget(box, area="left", name="Pancreas Radiomic Analysis")


# ── Widget 3 (bottom): Radiomic Feature Visualization ───────────────────────
def build_analysis_plots_panel(viewer, state: AppState):
    from qtpy.QtWidgets import QCheckBox

    box = QGroupBox("Radiomic Feature Visualization")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(8, 8, 8, 8)
    lay.setSpacing(4)

    # ── Load Existing Radiomic Features row ───────────────────────────────
    row_csv = QHBoxLayout()
    row_csv.addWidget(QLabel("Load Existing Radiomic Features"))
    btn_select_csv = QPushButton("Select")
    lbl_csv = QLabel("")
    lbl_csv.setStyleSheet("color: gray; font-size: 10px;")
    row_csv.addWidget(btn_select_csv)
    row_csv.addWidget(lbl_csv, stretch=1)
    lay.addLayout(row_csv)

    # ── Load Extracted Points button ──────────────────────────────────────
    btn_load_pts = QPushButton("Load Extracted Points")
    btn_load_pts.setEnabled(False)
    btn_load_pts.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    lay.addWidget(btn_load_pts)

    def _on_load_pts():
        if state.load_extracted_points_func:
            state.load_extracted_points_func()

    btn_load_pts.clicked.connect(_on_load_pts)

    # Enable "Load Extracted Points" when feature extraction is done
    # We poll via a simple check: last_radiomics_csv exists
    def _check_enable_load_pts():
        csv = state.last_radiomics_csv
        btn_load_pts.setEnabled(csv is not None and Path(csv).exists())

    # Connect to a timer-free approach: re-check on every plot update
    # (button is also enabled explicitly after extraction completes via state)

    sep0 = QFrame(); sep0.setFrameShape(QFrame.HLine); sep0.setFrameShadow(QFrame.Sunken)
    lay.addWidget(sep0)

    # ── Visit filter ──────────────────────────────────────────────────────
    row_visit = QHBoxLayout()
    row_visit.addWidget(QLabel("Visit:"))
    chk_bl  = QCheckBox("Baseline");  chk_bl.setChecked(True)
    chk_12m = QCheckBox("12 Months"); chk_12m.setChecked(True)
    row_visit.addWidget(chk_bl)
    row_visit.addWidget(chk_12m)
    row_visit.addStretch()
    lay.addLayout(row_visit)

    # ── Feature checkboxes ────────────────────────────────────────────────
    FEATURES = [
        ("MeshVolume",        True),
        ("SurfaceArea",       True),
        ("Elongation",        False),
        ("Flatness",          False),
        ("SurfaceVolumeRatio",False),
        ("Sphericity",        False),
    ]
    feat_row = QHBoxLayout()
    feat_row.addWidget(QLabel("Features:"))
    feat_checks = {}
    for fname, _ in FEATURES:
        chk = QCheckBox(fname)
        chk.setChecked(fname in ("MeshVolume","SurfaceArea"))
        feat_row.addWidget(chk)
        feat_checks[fname] = chk
    feat_row.addStretch()
    lay.addLayout(feat_row)

    # ── Plot canvas ───────────────────────────────────────────────────────
    state.fig    = Figure(dpi=100)
    state.canvas = FigureCanvas(state.fig)
    state.canvas.setMinimumHeight(320)
    lay.addWidget(state.canvas)

    _df           = {"v": None}
    _last_subject = {"v": None}
    STAGE_ORDER   = ["0","SAB","1","2","3"]
    STAGE_PALETTE = {"0":"#5DA5DA","SAB":"#FAA43A","1":"#60BD68","2":"#F17CB0","3":"#B2912F"}

    def _get_filtered_df():
        df = _df["v"]
        if df is None: return None
        visits = []
        if chk_bl.isChecked():  visits.append("bl")
        if chk_12m.isChecked(): visits.append("12m")
        if not visits: return df.iloc[0:0]
        return df[df["VISIT_short"].str.strip().isin(visits)].copy()

    def _plot_one(ax, df, col, needs_bsa, present_stages, palette, subject_row):
        if needs_bsa and "BSA" in df.columns:
            y_col   = f"{col}_BSA"
            df[y_col] = pd.to_numeric(df[col],errors="coerce") / pd.to_numeric(df["BSA"],errors="coerce")
            unit    = "mm³/m²" if col == "MeshVolume" else "mm²/m²"
            ylabel  = f"{col} / BSA  [{unit}]"
        else:
            y_col, ylabel = col, col

        sns.boxplot(data=df,x="Stage",y=y_col,order=present_stages,hue="Stage",
                    hue_order=present_stages,palette=palette,legend=False,
                    width=0.5,fliersize=0,ax=ax)
        sns.stripplot(data=df,x="Stage",y=y_col,order=present_stages,hue="Stage",
                      hue_order=present_stages,palette=palette,legend=False,
                      alpha=0.5,size=4,jitter=True,ax=ax)

        if subject_row is not None:
            try:
                subj_visit = str(subject_row.get("VISIT_short","")).strip()
                visible = (
                    (subj_visit == "bl"  and chk_bl.isChecked()) or
                    (subj_visit == "12m" and chk_12m.isChecked()) or
                    (subj_visit not in ("bl","12m"))
                )
                if visible:
                    val = float(subject_row.get(col, np.nan))
                    bsa = float(subject_row.get("BSA", np.nan))
                    stg = str(subject_row.get("Stage",""))
                    if needs_bsa and np.isfinite(bsa) and bsa > 0: val = val / bsa
                    if np.isfinite(val) and stg in present_stages:
                        ax.scatter(present_stages.index(stg), val,
                                   color="red",s=35,zorder=6,
                                   marker="D",edgecolors="darkred",linewidths=0.8)
            except Exception: pass

        ax.set_title("")
        ax.set_xlabel("Stage",fontsize=7)
        ax.set_ylabel(ylabel,fontsize=7)
        ax.tick_params(labelsize=7)

    def update_plots(new_subject_row=None):
        if new_subject_row is not None:
            _last_subject["v"] = new_subject_row
        subject_row = _last_subject["v"]

        _check_enable_load_pts()

        state.fig.clear()
        df = _get_filtered_df()

        NCOLS = len(FEATURES)
        state.fig.set_size_inches(NCOLS * 3.5, 3.5)

        if df is not None and not df.empty:
            present_stages = [s for s in STAGE_ORDER if s in df["Stage"].values]
            palette        = {s: STAGE_PALETTE[s] for s in present_stages}
        else:
            present_stages = []; palette = {}

        for slot, (fname, needs_bsa) in enumerate(FEATURES):
            ax = state.fig.add_subplot(1, NCOLS, slot+1)
            if not feat_checks[fname].isChecked():
                ax.axis("off"); continue
            if df is not None and not df.empty and fname in df.columns:
                try:
                    _plot_one(ax, df.copy(), fname, needs_bsa, present_stages, palette, subject_row)
                except Exception as e:
                    ax.text(0.5,0.5,f"Error:\n{e}",ha="center",va="center",fontsize=7)
                    ax.set_ylabel(fname,fontsize=7)
            else:
                ax.text(0.5,0.5,"Load CSV" if df is None else f"Missing:\n{fname}",
                        ha="center",va="center",color="gray",fontsize=8)

        state.fig.tight_layout(pad=1.2)
        state.canvas.draw()

    state.update_plot_func = update_plots

    def _load_csv():
        f, _ = QFileDialog.getOpenFileName(box,"Open CSV","","CSV files (*.csv);;All files (*)")
        if not f: return
        try:
            df = pd.read_csv(f)
            def _cs(v):
                try: return str(int(float(v)))
                except: return str(v).strip()
            if "Stage"       in df.columns: df["Stage"]       = df["Stage"].apply(_cs)
            if "VISIT_short" in df.columns: df["VISIT_short"] = df["VISIT_short"].astype(str).str.strip()
            _df["v"] = df
            state.group_csv_path = f
            lbl_csv.setText(Path(f).name)
            lbl_csv.setStyleSheet("color: black; font-size: 10px;")
            stage_vals = sorted(df["Stage"].unique().tolist(),key=str) if "Stage" in df.columns else []
            visit_vals = sorted(df["VISIT_short"].unique().tolist(),key=str) if "VISIT_short" in df.columns else []
            show_info(f"CSV loaded: {Path(f).name}  ({len(df)} rows)\n"
                      f"Stage: {stage_vals}  VISIT_short: {visit_vals}")
            update_plots()
        except Exception as e:
            show_error(f"Failed to load CSV:\n{e}")

    btn_select_csv.clicked.connect(_load_csv)

    def _reload_group_csv():
        csv_p = state.group_csv_path
        if csv_p and Path(csv_p).exists():
            try:
                df = pd.read_csv(csv_p)
                def _cs(v):
                    try: return str(int(float(v)))
                    except: return str(v).strip()
                if "Stage"       in df.columns: df["Stage"]       = df["Stage"].apply(_cs)
                if "VISIT_short" in df.columns: df["VISIT_short"] = df["VISIT_short"].astype(str).str.strip()
                _df["v"] = df
                update_plots()
            except Exception as e:
                show_error(f"Reload failed:\n{e}")

    state.reload_group_csv_func = _reload_group_csv

    chk_bl.stateChanged.connect(lambda _: update_plots())
    chk_12m.stateChanged.connect(lambda _: update_plots())
    for chk in feat_checks.values():
        chk.stateChanged.connect(lambda _: update_plots())

    viewer.window.add_dock_widget(box, area="bottom", name="Radiomic Feature Visualization")


# ── Local inference helpers ──────────────────────────────────────────────────
def _nnv_expected_channels_from_dataset_json(ds_id: str) -> int:
    try:
        root = Path(os.environ.get("nnUNet_preprocessed", str(current_dir/"nnUNet_preprocessed")))
        hits = sorted(root.glob(f"Dataset{ds_id}_*/dataset.json"))
        if not hits: return 1
        js = json.loads(hits[0].read_text(encoding="utf-8"))
        ch = js.get("channel_names") or js.get("channel_names_case_sensitive")
        if isinstance(ch,(dict,list)): return len(ch)
        return 1
    except Exception: return 1

def _nnv_stage_case_for_predict(src_img: Path, images_dir: Path, n_channels: int) -> Path:
    base   = Path(tempfile.gettempdir()) / "nnv_imagesTs"
    base.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="nnv_cases_", dir=str(base)))
    stem   = src_img.name.replace(".nii.gz","").replace(".nii","")
    ext    = ".nii.gz" if src_img.name.endswith(".nii.gz") else ".nii"
    for k in range(n_channels):
        shutil.copy2(src_img, tmpdir / f"{stem}_{k:04d}{ext}")
    return tmpdir

def run_inference_local(viewer, state: AppState):
    tmpdir = None
    try:
        img_path = state.current_image_path()
        if not (img_path and img_path.exists()):
            show_error("No MRI loaded."); return

        out_dir  = Path(state.preds_dir)
        mask_dir = out_dir / "mask"
        logs_dir = out_dir / "logs"
        out_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        device = _auto_device_default()
        CFG["device"] = device
        show_info(f"Inference device: {device.upper()}")

        ds_id      = str(CFG.get("dataset_id","555")).strip()
        n_channels = max(1, _nnv_expected_channels_from_dataset_json(ds_id))
        tmpdir     = _nnv_stage_case_for_predict(img_path, Path(CFG["images_dir"]), n_channels)

        base_dir     = Path(__file__).parent.absolute()
        results_path = str(base_dir / "nnUNet_results")
        preproc_path = str(base_dir / "nnUNet_preprocessed")
        raw_path     = str(base_dir / "nnUNet_raw")

        cmd_list = build_predict_cmd(Path(tmpdir), out_dir, CFG)

        if os.name == "nt":
            env = os.environ.copy()
            env["nnUNet_results"]=results_path; env["nnUNet_raw"]=raw_path
            env["nnUNet_preprocessed"]=preproc_path
            full_cmd=cmd_list; use_shell=False; preexec_fn=None
        else:
            prefix = (f"ulimit -c 0 && export nnUNet_results='{results_path}' && "
                      f"export nnUNet_raw='{raw_path}' && "
                      f"export nnUNet_preprocessed='{preproc_path}' && ")
            full_cmd=prefix+" ".join(cmd_list); use_shell=True; env=None
            def preexec_fn():
                import resource; resource.setrlimit(resource.RLIMIT_CORE,(0,0))

        viewer.status = f"Running nnUNetv2_predict [{device.upper()}]…"
        show_info(viewer.status)

        completed = subprocess.run(full_cmd,capture_output=True,text=True,
                                   shell=use_shell,env=env,preexec_fn=preexec_fn)

        log = logs_dir / f"nnunet_predict_{int(time.time())}.log"
        log.write_text(f"DEVICE: {device}\nCOMMAND:\n{full_cmd}\n\n"
                       f"STDOUT:\n{completed.stdout}\n\nSTDERR:\n{completed.stderr}",
                       encoding="utf-8")

        for meta_name in ("dataset.json","plans.json","predict_from_raw_data_args.json"):
            meta_src = out_dir / meta_name
            if meta_src.exists():
                try: meta_src.rename(logs_dir / meta_name)
                except Exception: pass

        if completed.returncode != 0:
            raise RuntimeError(f"nnUNetv2_predict failed (see log): {log}")

        stem          = _stem_of(img_path)
        raw_pred_path = out_dir / img_path.name
        if not raw_pred_path.exists():
            matches = list(out_dir.glob(f"{stem}*.nii*"))
            if matches: raw_pred_path = matches[0]
            else: raise FileNotFoundError(f"No prediction found for {stem} in {out_dir}")

        ext        = ".nii.gz" if raw_pred_path.name.endswith(".nii.gz") else ".nii"
        final_path = mask_dir / f"predicted_mask_{stem}{ext}"
        try:
            if final_path.exists(): final_path.unlink()
            raw_pred_path.rename(final_path)
        except Exception: final_path = raw_pred_path

        state.preds[stem] = final_path
        state.add_or_refresh_prediction_layer(final_path)
        show_info(f"Segmentation complete [{device.upper()}]: {final_path.name}")

    except Exception as e:
        show_error(f"Segmentation failed: {e}\n{traceback.format_exc()}")
    finally:
        if tmpdir and Path(tmpdir).exists():
            shutil.rmtree(tmpdir, ignore_errors=True)


# ── 3D Surface Overlay (bottom-right of canvas) ─────────────────────────────
def build_3d_panel(viewer, state):
    """Create a right-side panel with PyVista 3D surface viewer.
    The QtInteractor is created lazily (on first use) to avoid stealing
    napari's OpenGL context at startup."""
    
    box = QGroupBox("3D Pancreas")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(8, 8, 8, 8)
    lay.setSpacing(4)

    # Status label
    status_label = QLabel("Load a segmented mask to view 3D surface")
    status_label.setStyleSheet("color: gray; font-size: 10px;")
    lay.addWidget(status_label)

    # Placeholder for the plotter widget (created lazily)
    _refs = {"plotter_widget": None, "plotter": None}

    def _ensure_plotter():
        """Create PyVista plotter on first use."""
        if _refs["plotter"] is not None:
            return _refs["plotter"]

        from pyvistaqt import QtInteractor

        # Create the QtInteractor widget
        plotter = QtInteractor(box)
        plotter.set_background("white")
        lay.addWidget(plotter.interactor)

        _refs["plotter_widget"] = plotter.interactor
        _refs["plotter"] = plotter
        return plotter

    def show_3d_surface():
        # Find segmentation mask layer
        pred_layers = [l for l in viewer.layers if l.name.startswith("pred:")]
        if not pred_layers:
            lab_layers = [l for l in viewer.layers if l.name.startswith("lab:")]
            if not lab_layers:
                show_error("No segmentation mask loaded."); return
            pred_layers = lab_layers

        mask_layer = pred_layers[0]
        mask_arr   = np.asarray(mask_layer.data)
        spacing    = tuple(float(s) for s in mask_layer.scale)

        binary = (mask_arr == 1).astype(np.uint8)
        if binary.sum() == 0:
            show_error("Empty mask — nothing to render."); return

        # Lazy-create plotter
        plotter = _ensure_plotter()
        status_label.setText("Rendering 3D volume...")

        import pyvista as pv

        # Build PyVista ImageData and extract smooth surface
        grid = pv.ImageData(
            dimensions=binary.shape,
            spacing=spacing,
        )
        grid.point_data["mask"] = binary.flatten(order="F")
        
        # Extract isosurface and smooth it
        surface = grid.contour(isosurfaces=[0.5], scalars="mask")
        surface = surface.smooth(n_iter=100)  # More smoothing for better appearance

        plotter.clear()
        
        # Render with solid pancreas color
        plotter.add_mesh(
            surface,
            color="#D2691E",  # Chocolate/pancreas brown color
            opacity=1.0,  # Fully opaque
            smooth_shading=True,
            specular=0.8,
            specular_power=30,
            ambient=0.3,
            diffuse=0.7,
            show_scalar_bar=False,
        )
        
        plotter.reset_camera()
        plotter.render()

        status_label.setText("3D volume rendered")
        show_info("3D volume rendered.")

    state.show_3d_surface = show_3d_surface

    viewer.window.add_dock_widget(box, area="right", name="3D Pancreas Surface")


# ── Build full UI ────────────────────────────────────────────────────────────
def build_ui(viewer, state: AppState):
    build_data_preparation_panel(viewer, state)   # left: Data preparation
    build_pyradiomics_panel(viewer, state)         # left: Pancreas Radiomic Analysis
    build_analysis_plots_panel(viewer, state)      # bottom: Radiomic Feature Visualization
    build_3d_panel(viewer, state)                  # right: 3D Pancreas Surface


# ── Entry point ──────────────────────────────────────────────────────────────
def main():
    import napari
    from qtpy.QtCore import Qt, QTimer
    from qtpy.QtWidgets import QApplication

    viewer = napari.Viewer(title=APP_TITLE)
    viewer.theme = "light"
    viewer.window.qt_viewer.dockLayerControls.setVisible(False)
    viewer.window.qt_viewer.dockLayerList.setVisible(False)

    state = AppState(viewer)
    build_ui(viewer, state)

    # ── Maximize window after event loop starts ───────────────────────────
    qt_win = viewer.window._qt_window

    def _delayed_maximize():
        screen = QApplication.primaryScreen().availableGeometry()
        qt_win.setGeometry(screen)
        qt_win.showMaximized()

    QTimer.singleShot(300, _delayed_maximize)

    try:
        pd_dir = Path(CFG.get("preds_dir", str(current_dir / "predicts")))
        pd_dir.mkdir(parents=True, exist_ok=True)
        state.preds_dir = pd_dir
    except Exception:
        pass

    napari.run()


if __name__ == "__main__":
    main()
