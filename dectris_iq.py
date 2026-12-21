"""Load DECTRIS frames, integrate I(q), and hold the constants for this book."""

from pathlib import Path

import numpy as np
import tifffile
from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
from scipy.ndimage import median_filter

BOOK_DIR = Path(__file__).resolve().parent
DATA_DIR = BOOK_DIR / "data"

PONI_PATH = DATA_DIR / "auto_poni.poni"
BG_MASK_PATH = DATA_DIR / "bg_mask.npy"
AGBH_TIFF = DATA_DIR / "agbh.tif"
LAB6_PROCESSED = DATA_DIR / "lab6_processed.npy"
BACKGROUND_PROCESSED = DATA_DIR / "background_processed.npy"

DECTRIS_NO_DATA = 4294967295
EXPOSURE_S = 180.0
NPT = 2000
Q_UNIT = "q_nm^-1"
XMIN_NM = 0.75
AGBH_D_A = 58.380
WAVELENGTH_A = 0.56

CURVES = (
    ("AgBh", "agbh", "#1f77b4"),
    ("LaB6", "lab6", "#d62728"),
    ("background", "background", "#7f7f7f"),
)


def preprocess_agbh(path: Path = AGBH_TIFF, exposure_s: float = EXPOSURE_S) -> np.ndarray:
    """3x3 median, divide by exposure, clip negatives. No-data pixels stay NaN."""
    raw = np.asarray(tifffile.imread(path))
    image = raw.astype(np.float64)
    image[raw >= DECTRIS_NO_DATA] = np.nan
    filled = np.nan_to_num(image, nan=0.0)
    filtered = median_filter(filled, size=3)
    filtered[~np.isfinite(image)] = np.nan
    processed = filtered / float(exposure_s)
    processed = np.clip(processed, 0.0, None)
    processed[~np.isfinite(image)] = np.nan
    return processed.astype(np.float32)


def load_processed(path: Path) -> np.ndarray:
    image = np.asarray(np.load(path), dtype=np.float32)
    image[~np.isfinite(image)] = np.nan
    return image


def load_mask() -> np.ndarray:
    return np.asarray(np.load(BG_MASK_PATH), dtype=bool)


def load_integrator() -> AzimuthalIntegrator:
    return AzimuthalIntegrator.sload(str(PONI_PATH))


def integrate_frame(image: np.ndarray, ai: AzimuthalIntegrator | None = None, extra_mask: np.ndarray | None = None):
    if ai is None:
        ai = load_integrator()
    frame = np.asarray(image, dtype=np.float32)
    mask = ~np.isfinite(frame)
    if extra_mask is not None:
        mask = mask | np.asarray(extra_mask, dtype=bool)
    filled = np.where(mask, np.float32(0.0), frame)
    q, intensity = ai.integrate1d(
        filled,
        npt=NPT,
        mask=mask,
        unit=Q_UNIT,
        method="csr",
    )
    q = np.asarray(q, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    intensity = np.where(np.isfinite(intensity), intensity, np.nan)
    return q, intensity


def load_curves():
    """Return {name: (q, I)} for AgBh, LaB6, and background."""
    ai = load_integrator()
    mask = load_mask()
    frames = {
        "agbh": preprocess_agbh(),
        "lab6": load_processed(LAB6_PROCESSED),
        "background": load_processed(BACKGROUND_PROCESSED),
    }
    return {name: integrate_frame(image, ai=ai, extra_mask=mask) for name, image in frames.items()}


def visible_max(q, intensity, xmin: float = XMIN_NM) -> float:
    selected = (q >= xmin) & np.isfinite(intensity)
    if not np.any(selected):
        return float("nan")
    return float(np.nanmax(intensity[selected]))


def q_at_max(q, intensity, xmin: float = XMIN_NM) -> float:
    selected = (q >= xmin) & np.isfinite(intensity)
    if not np.any(selected):
        return float("nan")
    idx = np.nanargmax(np.where(selected, intensity, np.nan))
    return float(q[idx])


def agbh_ring_q_nm(order: int) -> float:
    d_nm = (AGBH_D_A / float(order)) * 0.1
    return 2.0 * np.pi / d_nm
