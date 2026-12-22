"""Load DECTRIS and Photon III frames, integrate I(q), and hold the constants for this book."""

import json
from pathlib import Path

import numpy as np
import tifffile
from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

BOOK_DIR = Path(__file__).resolve().parent
DATA_DIR = BOOK_DIR / "data"

PONI_PATH = DATA_DIR / "auto_poni.poni"
BG_MASK_PATH = DATA_DIR / "bg_mask.npy"
AGBH_PROCESSED = DATA_DIR / "agbh_processed.npy"
LAB6_PROCESSED = DATA_DIR / "lab6_processed.npy"
BACKGROUND_PROCESSED = DATA_DIR / "background_processed.npy"
PHOTONIII_MASK_PATH = DATA_DIR / "photoniii_bg_mask.npy"
PHOTONIII_AGBH_PROCESSED = DATA_DIR / "photoniii_agbh_processed.npy"
PHOTONIII_LAB6_PROCESSED = DATA_DIR / "photoniii_lab6_processed.npy"
PHOTONIII_BACKGROUND_PROCESSED = DATA_DIR / "photoniii_background_processed.npy"
PHOTONIII_AGBH_JSON = DATA_DIR / "photoniii_agbh_integration.json"
PHOTONIII_LAB6_JSON = DATA_DIR / "photoniii_lab6_integration.json"
PHOTONIII_BACKGROUND_JSON = DATA_DIR / "photoniii_background_integration.json"
PHOTONIII_AGBH_BGREMOVED_JSON = DATA_DIR / "photoniii_agbh_integration_BGremoved.json"
PHOTONIII_LAB6_BGREMOVED_JSON = DATA_DIR / "photoniii_lab6_integration_BGremoved.json"
AGBH_JSON = DATA_DIR / "agbh_integration.json"
LAB6_JSON = DATA_DIR / "lab6_integration.json"
BACKGROUND_JSON = DATA_DIR / "background_integration.json"
AGBH_BGREMOVED_JSON = DATA_DIR / "agbh_integration_BGremoved.json"
LAB6_BGREMOVED_JSON = DATA_DIR / "lab6_integration_BGremoved.json"

DECTRIS_NO_DATA = 4294967295
EXPOSURE_S = 180.0
NPT = 2000
Q_UNIT = "q_nm^-1"
XMIN_NM = 0.75
YMAX_QMIN_NM = 1.8
DISPLAY_LO_PCT = 1.0
DISPLAY_HI_PCT = 98.0
AGBH_D_A = 58.380
WAVELENGTH_A = 0.56

CURVES = (
    ("AgBh", "agbh", "#1f77b4"),
    ("LaB6", "lab6", "#d62728"),
    ("background", "background", "#7f7f7f"),
)


def preprocess_agbh(path: Path, exposure_s: float = EXPOSURE_S) -> np.ndarray:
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


def load_json_iq(path: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    q = np.asarray(payload["q"], dtype=np.float64)
    intensity = np.asarray(payload["i"], dtype=np.float64)
    intensity = np.where(np.isfinite(intensity), intensity, np.nan)
    return q, intensity


def load_mask() -> np.ndarray:
    return np.asarray(np.load(BG_MASK_PATH), dtype=bool)


def load_photoniii_mask() -> np.ndarray:
    return np.asarray(np.load(PHOTONIII_MASK_PATH), dtype=bool)


def load_frames() -> dict[str, np.ndarray]:
    """Processed DECTRIS AgBh, LaB6, and background frames, in counts per second."""
    return {
        "agbh": load_processed(AGBH_PROCESSED),
        "lab6": load_processed(LAB6_PROCESSED),
        "background": load_processed(BACKGROUND_PROCESSED),
    }


def load_photoniii_frames() -> dict[str, np.ndarray]:
    """Processed Photon III AgBh, LaB6, and background frames."""
    return {
        "agbh": load_processed(PHOTONIII_AGBH_PROCESSED),
        "lab6": load_processed(PHOTONIII_LAB6_PROCESSED),
        "background": load_processed(PHOTONIII_BACKGROUND_PROCESSED),
    }


def integration_mask(image: np.ndarray, bg_mask: np.ndarray | None = None) -> np.ndarray:
    """Pixels left out of I(q): no-data on this frame, plus the background mask."""
    mask = ~np.isfinite(np.asarray(image))
    if bg_mask is None:
        bg_mask = load_mask()
    return mask | np.asarray(bg_mask, dtype=bool)


def display_image(image: np.ndarray, log_scale: bool = True) -> np.ndarray:
    """Scale a detector frame for display. No-data pixels are drawn as zero."""
    arr = np.clip(np.asarray(image, dtype=np.float64), 0.0, None)
    if log_scale:
        arr = np.log1p(arr)
    finite = arr[np.isfinite(arr)]
    if finite.size:
        lo, hi = np.percentile(finite, (DISPLAY_LO_PCT, DISPLAY_HI_PCT))
        if hi > lo:
            arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        else:
            arr = np.zeros_like(arr)
    arr[~np.isfinite(arr)] = 0.0
    return arr


def load_integrator() -> AzimuthalIntegrator:
    return AzimuthalIntegrator.sload(str(PONI_PATH))


def integrate_frame(image: np.ndarray, ai: AzimuthalIntegrator | None = None, extra_mask: np.ndarray | None = None):
    if ai is None:
        ai = load_integrator()
    frame = np.asarray(image, dtype=np.float32)
    mask = integration_mask(frame, extra_mask)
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


def load_photoniii_curves():
    """Photon III I(q) from the integration JSON files."""
    return {
        "agbh": load_json_iq(PHOTONIII_AGBH_JSON),
        "lab6": load_json_iq(PHOTONIII_LAB6_JSON),
        "background": load_json_iq(PHOTONIII_BACKGROUND_JSON),
    }


def load_photoniii_bg_removed_curves():
    """Photon III I(q) after background subtraction, from the BG-removed JSON files."""
    return {
        "agbh": load_json_iq(PHOTONIII_AGBH_BGREMOVED_JSON),
        "lab6": load_json_iq(PHOTONIII_LAB6_BGREMOVED_JSON),
    }


def load_curves():
    """DECTRIS I(q) from the integration JSON files."""
    return {
        "agbh": load_json_iq(AGBH_JSON),
        "lab6": load_json_iq(LAB6_JSON),
        "background": load_json_iq(BACKGROUND_JSON),
    }


def load_bg_removed_curves():
    """DECTRIS I(q) after background subtraction, from the BG-removed JSON files."""
    return {
        "agbh": load_json_iq(AGBH_BGREMOVED_JSON),
        "lab6": load_json_iq(LAB6_BGREMOVED_JSON),
    }


def panel_ymax(curve_pairs, qmin: float = YMAX_QMIN_NM, headroom: float = 1.2) -> float:
    """Y-limit from the tallest point at or above qmin, so later peaks stay visible."""
    peak = 0.0
    for q, intensity in curve_pairs:
        selected = (np.asarray(q) >= qmin) & np.isfinite(intensity)
        if np.any(selected):
            peak = max(peak, float(np.nanmax(np.asarray(intensity)[selected])))
    return peak * headroom if peak > 0.0 else 1.0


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


def find_curve_peaks(q, intensity, xmin: float = 5.0, prominence: float = 0.0004):
    """Peak indices above xmin, using a prominence cut that keeps the LaB6 rings."""
    q = np.asarray(q, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    peaks, _ = find_peaks(np.nan_to_num(intensity, nan=-np.inf), prominence=prominence, distance=12, width=2)
    return [int(p) for p in peaks if q[p] >= xmin]


def agbh_later_peak_indices(q, intensity):
    """Indices of the 2nd, 3rd, and 4th AgBh peaks above the plot xmin."""
    peaks = find_curve_peaks(q, intensity, xmin=XMIN_NM, prominence=0.005)
    return peaks[1:4]


def agbh_ring_q_nm(order: int) -> float:
    d_nm = (AGBH_D_A / float(order)) * 0.1
    return 2.0 * np.pi / d_nm
