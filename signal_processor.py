import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

import config as cfg


def samples(ms, fs):
    return round(ms * fs / 1000)


def filter_signal(raw_data, fs):
    if not np.isfinite(fs) or fs <= 2 * max(cfg.BANDPASS_HIGH_HZ, cfg.NOTCH_HZ):
        raise ValueError("Частота дискретизации должна превышать 100 Гц.")
    if raw_data.ndim != 1 or not raw_data.size or not np.isfinite(raw_data).all():
        raise ValueError("Нужен непустой столбец конечных чисел.")
    band = signal.butter(cfg.BUTTER_ORDER, [cfg.BANDPASS_LOW_HZ, cfg.BANDPASS_HIGH_HZ],
                         btype="bandpass", fs=fs, output="sos")
    b, a = signal.iirnotch(cfg.NOTCH_HZ, cfg.NOTCH_Q, fs=fs)
    if raw_data.size <= 3 * (2 * len(band) + 1):
        raise ValueError("Слишком мало отсчётов для двунаправленной фильтрации.")
    centered = raw_data - raw_data[0]
    filtered = signal.sosfiltfilt(band, centered)
    return signal.filtfilt(b, a, filtered)


def detect_events(filtered_data, fs):
    # Порог для отведения с положительными R-пиками.
    center = np.median(filtered_data)
    scale = np.percentile(filtered_data, cfg.R_PERCENTILE) - center
    threshold = cfg.R_THRESHOLD_FRACTION * scale
    peaks, _ = signal.find_peaks(
        filtered_data, height=center + threshold, prominence=threshold,
        distance=samples(cfg.MIN_RR_MS, fs)
    )
    delay = samples(cfg.J_DELAY_MS, fs)
    return [{"r_index": r, "j_index": r + delay if r + delay < len(filtered_data) else None}
            for r in peaks.tolist()]


def spline_baseline(filtered_data, event_indices, fs):
    """Интерполировать изолинию между серединами опорных окон перед R."""
    positions, levels = [], []
    for event in event_indices:
        r = event["r_index"]
        start = r + samples(cfg.BASELINE_START_MS, fs)
        stop = r + samples(cfg.BASELINE_END_MS, fs)
        if start < 0:
            continue
        positions.append((start + stop - 1) / 2)
        levels.append(np.median(filtered_data[start:stop]))
    if len(positions) < 2:
        return np.full(len(filtered_data), np.nan)
    spline = CubicSpline(positions, levels, bc_type="natural", extrapolate=False)
    return spline(np.arange(len(filtered_data)))


def extract_features(filtered_data, event_indices, fs, baseline=None):
    if baseline is None:
        baseline = spline_baseline(filtered_data, event_indices, fs)
    shifts = []
    width = samples(cfg.ST_WINDOW_MS, fs)
    for event in event_indices:
        j = event["j_index"]
        if j is None or j + width > len(filtered_data):
            continue
        window = slice(j, j + width)
        if np.isfinite(baseline[window]).all():
            shifts.append(np.mean(filtered_data[window] - baseline[window]))
    return {
        "mean_st_shift": float(np.mean(shifts)) if shifts else None,
        "valid_cycles": len(shifts),
    }


def process_biosignal(raw_signal_list, fs=cfg.DEFAULT_FS_HZ):
    raw = np.asarray(raw_signal_list, dtype=float)
    filtered = filter_signal(raw, fs)
    if not np.isfinite(filtered).all():
        raise ValueError("Слишком большой диапазон значений сигнала.")
    events = detect_events(filtered, fs)
    baseline = spline_baseline(filtered, events, fs)
    return {
        "raw_signal": raw.tolist(),
        "filtered_signal": filtered.tolist(),
        "baseline": [float(x) if np.isfinite(x) else None for x in baseline],
        "detected_events": events,
        "calculated_features": extract_features(filtered, events, fs, baseline),
    }
