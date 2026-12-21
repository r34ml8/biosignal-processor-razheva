import numpy as np
from scipy import signal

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


def extract_features(filtered_data, event_indices, fs):
    shifts = []
    for event in event_indices:
        r, j = event["r_index"], event["j_index"]
        start = r + samples(cfg.BASELINE_START_MS, fs)
        stop = r + samples(cfg.BASELINE_END_MS, fs)
        width = samples(cfg.ST_WINDOW_MS, fs)
        if start < 0 or j is None or j + width > len(filtered_data):
            continue
        baseline = np.median(filtered_data[start:stop])
        shifts.append(np.mean(filtered_data[j:j + width]) - baseline)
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
    return {
        "raw_signal": raw.tolist(),
        "filtered_signal": filtered.tolist(),
        "detected_events": events,
        "calculated_features": extract_features(filtered, events, fs),
    }
