from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import numpy as np
import pandas as pd


try:
    from importlib.metadata import version as _pkg_version
except Exception:
    _pkg_version = None

def _ver(name: str) -> Optional[str]:
    try:
        if _pkg_version:
            return _pkg_version(name)
    except Exception:
        return None
    return None

try:
    from scipy.signal import butter, filtfilt, find_peaks
    SCIPY_OK = True
    SCIPY_VER = _ver("scipy")
except Exception:  
    butter = filtfilt = find_peaks = None
    SCIPY_OK = False
    SCIPY_VER = None

try:
    import cvxeda 
    CVXEDA_OK = True
    CVXEDA_VER = _ver("cvxeda")
except Exception:
    cvxeda = None
    CVXEDA_OK = False
    CVXEDA_VER = None

NP_VER = np.__version__
PD_VER = pd.__version__

DEVICE_SERIALS: Dict[str, str] = {
    "29": "A013E1",
    "30": "A01A3A",
    "31": "A013E1", 
    "32": "A01A3A",
}

EEG_COLUMNS_CANON = [
    "delta", "theta", "lowalpha", "highalpha",
    "lowbeta", "highbeta", "lowgamma", "middlegamma",
    "attention", "meditation",
]

def parse_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess K-EmoCon for CTAF (EEG + peripheral) with reproducible manifest")

    p.add_argument("--dataset_root", type=str, required=True,
                   help="Path to the extracted K-EmoCon dataset root directory.")
    p.add_argument("--output_dir", type=str, default="./processed",
                   help="Directory to save outputs (CSV + per-window NPZ sequences).")

    p.add_argument("--window_length", type=float, default=5.0,
                   help="Window length in seconds; 5 s matches annotation grid.")
    p.add_argument("--baseline_seconds", type=int, default=120,
                   help="If baseline times are missing, take this many seconds before debate_start.")
    p.add_argument("--left_inclusive", action="store_true",
                   help="Windows are [start, start+len) (left-inclusive). Enabled by default here.")
    p.set_defaults(left_inclusive=True)

    p.add_argument("--bvp_bp_low", type=float, default=1.0, help="BVP bandpass low cutoff [Hz].")
    p.add_argument("--bvp_bp_high", type=float, default=8.0, help="BVP bandpass high cutoff [Hz].")
    p.add_argument("--bvp_bp_order", type=int, default=3, help="BVP bandpass filter order.")

    p.add_argument("--eda_lowpass_hz", type=float, default=1.0, help="EDA low-pass cutoff [Hz].")
    p.add_argument("--eda_lowpass_order", type=int, default=2, help="EDA low-pass order.")
    p.add_argument("--enable_cvxeda", action="store_true", help="Attempt cvxEDA decomposition if cvxeda is installed.")

    p.add_argument("--temp_detrend_sec", type=int, default=60, help="Median window (s) for temperature detrending.")
    p.add_argument("--hr_median_kernel", type=int, default=3, help="Kernel for HR median smoothing.")

    p.add_argument("--max_interp_gap", type=float, default=0.0,
                   help="Max seconds to bridge by interpolation within a modality. 0 disables interpolation.")

    p.add_argument("--use_polar_hr", action="store_true",
                   help="Prefer Polar H7 HR over Empatica-derived HR if available.")

    p.add_argument("--contract_min_phys_tokens", type=int, default=None, help="Record expected min phys tokens per 5s.")
    p.add_argument("--contract_min_eeg_tokens", type=int, default=None, help="Record expected min EEG tokens per 5s.")
    p.add_argument("--contract_tol_phys", type=float, default=None, help="Record temporal tolerance for phys tokens [s].")
    p.add_argument("--contract_tol_eeg", type=float, default=None, help="Record temporal tolerance for EEG tokens [s].")
    p.add_argument("--contract_seq_len", type=int, default=None, help="Record expected sequence length S (tokens per 5s).")
    p.add_argument("--contract_token_bin_ms", type=int, default=None, help="Record token bin width [ms], if any.")

    p.add_argument("--plot", action="store_true", help="Make quick diagnostic plots (downsampled).")
    return p.parse_args()

def _infer_time_unit_from_numeric(ts_series: pd.Series) -> str:
    median_ts = pd.to_numeric(ts_series, errors="coerce").dropna().median()
    return "ms" if median_ts and median_ts > 1e10 else "s"

def load_subject_metadata(metadata_dir: Path) -> pd.DataFrame:
    subjects_path = Path(metadata_dir) / "subjects.csv"
    if not subjects_path.exists():
        raise FileNotFoundError(f"Missing subjects.csv at {subjects_path}")
    df = pd.read_csv(subjects_path)
    df.columns = [c.lower().strip() for c in df.columns]

    id_col: Optional[str] = None
    for c in ["pid", "participant", "subject", "id"]:
        if c in df.columns:
            id_col = c
            break
    if id_col is None:
        raise ValueError("Could not find a participant identifier column in subjects.csv")

    def find_col(prefixes: List[str]) -> Optional[str]:
        for c in df.columns:
            for pre in prefixes:
                if c.startswith(pre):
                    return c
        return None

    debate_start = find_col(["debate_start", "start", "starttime_debate", "debatestart"]) or find_col(["starttime"])
    debate_end = find_col(["debate_end", "end", "endtime_debate", "debateend"]) or find_col(["endtime"])
    base_start = find_col(["baseline_start", "base_start"])
    base_end = find_col(["baseline_end", "base_end"])

    def to_dt(col: Optional[str]) -> pd.Series:
        if col is None or col not in df.columns:
            return pd.Series(pd.NaT, index=df.index)
        try:
            unit = _infer_time_unit_from_numeric(df[col])
            return pd.to_datetime(df[col], unit=unit, utc=True)
        except Exception:
            return pd.to_datetime(df[col], utc=True, errors="coerce")

    out = pd.DataFrame({
        "debate_start": to_dt(debate_start),
        "debate_end": to_dt(debate_end),
        "baseline_start": to_dt(base_start),
        "baseline_end": to_dt(base_end),
    })
    out.index = df[id_col].astype(str)
    return out

def read_e4_signal(file_path: Path, col_name: str, device_serial: Optional[str] = None) -> pd.DataFrame:
    if not Path(file_path).exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(file_path)
        df.columns = [c.lower().strip() for c in df.columns]
    except Exception:
        df = pd.read_csv(file_path, header=None)
        df.columns = ["timestamp", col_name]

    if device_serial and "device_serial" in df.columns:
        df = df.loc[df["device_serial"].astype(str) == str(device_serial)]

    ts_col = next((c for c in df.columns if "time" in c), df.columns[0])

    val_col = col_name.lower() if col_name.lower() in df.columns else None
    if val_col is None:
        for c in df.columns:
            if c == ts_col or c == "device_serial":
                continue
            try:
                pd.to_numeric(df[c].head(10))
                val_col = c
                break
            except Exception:
                continue
    if val_col is None:
        val_col = df.columns[1] if len(df.columns) > 1 else ts_col

    df[ts_col] = pd.to_numeric(df[ts_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[ts_col, val_col])
    if df.empty:
        return pd.DataFrame()

    unit = _infer_time_unit_from_numeric(df[ts_col])
    df[ts_col] = pd.to_datetime(df[ts_col], unit=unit, utc=True)
    df = df.set_index(ts_col).sort_index()
    return df[[val_col]].rename(columns={val_col: col_name})

def read_brainwave(file_path: Path) -> pd.DataFrame:
    if not Path(file_path).exists():
        return pd.DataFrame()
    df = pd.read_csv(file_path)
    df.columns = [c.lower().strip() for c in df.columns]
    ts_col = next((c for c in df.columns if "timestamp" in c or "time" in c), df.columns[0])

    eeg_cols = [c for c in EEG_COLUMNS_CANON if c in df.columns]
    if not eeg_cols:
        eeg_cols = [c for c in df.columns if c != ts_col]

    df[ts_col] = pd.to_numeric(df[ts_col], errors="coerce")
    for c in eeg_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[ts_col])
    if df.empty:
        return pd.DataFrame()

    unit = _infer_time_unit_from_numeric(df[ts_col])
    df[ts_col] = pd.to_datetime(df[ts_col], unit=unit, utc=True)
    df = df.set_index(ts_col).sort_index()

    for c in eeg_cols:
        x = df[c].astype(float)
        x = x.mask(x <= 0.0)
        df[c] = np.log1p(x)
    return df[eeg_cols]

def _infer_fs(index: pd.DatetimeIndex) -> Optional[float]:
    if index is None or len(index) < 2:
        return None
    diffs = np.diff(index.view(np.int64)) / 1e9  
    med = np.median(diffs)
    if med <= 0:
        return None
    return float(1.0 / med)

def _butter_bandpass_filter(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    if butter is None or filtfilt is None or fs is None or np.isnan(fs) or fs <= 0:
        return x
    nyq = 0.5 * fs
    low_n = max(low / nyq, 1e-6)
    high_n = min(high / nyq, 0.999)
    if high_n <= low_n:
        return x
    b, a = butter(order, [low_n, high_n], btype="band")
    try:
        return filtfilt(b, a, x.astype(float), method="gust")
    except Exception:
        return x

def clean_bvp(df: pd.DataFrame, bp_low: float, bp_high: float, bp_order: int) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if df.empty:
        return df, {}
    fs = _infer_fs(df.index)
    x = df.iloc[:, 0].astype(float).values
    x = _butter_bandpass_filter(x, fs, low=bp_low, high=bp_high, order=bp_order)

    feats: Dict[str, float] = {}
    if find_peaks is not None and fs:
        peaks, _ = find_peaks(x, distance=max(int(0.3 * fs), 1))
        if len(peaks) >= 2:
            ibi_s = np.diff(peaks) / fs
            hr_series = 60.0 / np.clip(ibi_s, 1e-3, None)
            feats["hr_mean"] = float(np.mean(hr_series))
            feats["hr_std"] = float(np.std(hr_series))
            if len(ibi_s) >= 2:
                feats["hrv_rmssd"] = float(np.sqrt(np.mean(np.diff(ibi_s) ** 2)))
    out = pd.DataFrame(x, index=df.index, columns=df.columns)
    return out, feats

def clean_eda(df: pd.DataFrame, lowpass_hz: float, order: int, enable_cvx: bool) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, bool]]:

    flags = {"lowpass_applied": False, "cvxeda_used": False}
    if df.empty:
        return df, None, flags
    fs = _infer_fs(df.index)
    x = df.iloc[:, 0].astype(float)
    x = x.mask(x < 0)  

    if fs and butter is not None:
        nyq = 0.5 * fs
        cutoff = min(lowpass_hz / nyq, 0.999)
        try:
            b, a = butter(order, cutoff, btype="low")
            xf = filtfilt(b, a, x.ffill().bfill().values, method="gust")
            x = pd.Series(xf, index=x.index)
            flags["lowpass_applied"] = True
        except Exception:
            pass

    components = None
    if enable_cvx and CVXEDA_OK and fs:
        try:
            tonic, phasic, _ = cvxeda.cvx_eda(x.ffill().bfill().values, 1.0 / fs)
            components = pd.DataFrame({"eda_tonic": tonic, "eda_phasic": phasic}, index=df.index)
            flags["cvxeda_used"] = True
        except Exception:
            components = None
            flags["cvxeda_used"] = False

    return pd.DataFrame(x, index=df.index, columns=df.columns), components, flags

def detrend_temp(df: pd.DataFrame, window_s: int) -> pd.DataFrame:
    if df.empty:
        return df
    fs = _infer_fs(df.index) or 4.0
    k = max(int(window_s * fs), 3)
    med = df.iloc[:, 0].rolling(k, center=True, min_periods=max(1, k // 4)).median()
    x = df.iloc[:, 0] - med
    return pd.DataFrame(x, index=df.index, columns=df.columns)

def smooth_hr(df: pd.DataFrame, kernel: int) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.iloc[:, 0].astype(float)
    xs = x.rolling(kernel, center=True, min_periods=1).median()
    return pd.DataFrame(xs, index=df.index, columns=df.columns)


def load_annotations(annotation_file: Path) -> pd.DataFrame:
    try:
        df_h = pd.read_csv(annotation_file)
        cols = [c.lower().strip() for c in df_h.columns]
        df_h.columns = cols
        if "arousal" in cols and "valence" in cols:
            out = df_h[["arousal", "valence"]].copy()
            out["arousal"] = pd.to_numeric(out["arousal"], errors="coerce")
            out["valence"] = pd.to_numeric(out["valence"], errors="coerce")
            return out.reset_index(drop=True)
    except Exception:
        pass

    df = pd.read_csv(annotation_file, header=None)
    if df.shape[1] == 1:
        codes = df.iloc[:, 0].astype(str).str.strip()
        out = pd.DataFrame({
            "arousal": pd.to_numeric(codes.str[0], errors="coerce"),
            "valence": pd.to_numeric(codes.str[1], errors="coerce"),
        })
        return out.reset_index(drop=True)
    else:
        out = df.iloc[:, :2].copy()
        out.columns = ["arousal", "valence"]
        out["arousal"] = pd.to_numeric(out["arousal"], errors="coerce")
        out["valence"] = pd.to_numeric(out["valence"], errors="coerce")
        mask_valid = out[["arousal", "valence"]].applymap(np.isfinite).any(axis=1)
        out = out[mask_valid]
        return out.reset_index(drop=True)

def align_annotations(ann_df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, window_len: float) -> pd.DataFrame:
    if pd.isna(start) or pd.isna(end):
        return pd.DataFrame()
    total_seconds = (end - start).total_seconds()
    expected_windows = int(total_seconds // window_len)
    if expected_windows <= 0:
        return pd.DataFrame()

    if len(ann_df) > expected_windows:

        ann_df = ann_df.tail(expected_windows).reset_index(drop=True)

    window_index = pd.date_range(start=start, periods=expected_windows, freq=f"{int(window_len)}s", inclusive="left")
    labels = ann_df.copy()
    labels.index = window_index[: len(labels)]
    labels = labels.reindex(window_index, method="ffill")
    return labels

def compute_baseline_range(meta_row: pd.Series, fallback_seconds: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    ds, de = meta_row.get("debate_start"), meta_row.get("debate_end")
    bs, be = meta_row.get("baseline_start"), meta_row.get("baseline_end")
    if pd.notna(bs) and pd.notna(be) and bs < be:
        return bs, be
    if pd.notna(ds):
        return ds - pd.Timedelta(seconds=fallback_seconds), ds
    return pd.NaT, pd.NaT

def fit_zscore(series: pd.Series) -> Tuple[float, float]:
    mu = float(np.nanmean(series.values))
    sigma = float(np.nanstd(series.values))
    if not np.isfinite(sigma) or sigma == 0.0:
        sigma = 1.0
    return mu, sigma

def slice_series(series: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    if series is None or len(series) == 0:
        return np.array([]), np.array([]), np.array([])
    if not isinstance(series.index, pd.DatetimeIndex):
        return np.array([]), np.array([]), np.array([])
    seg = series.loc[(series.index >= t0) & (series.index < t1)]
    if seg.empty:
        return np.array([]), np.array([]), np.array([])
    t = (seg.index.view(np.int64) - int(t0.value)) / 1e9
    x = seg.values.astype(float)
    m = np.isfinite(x).astype(np.uint8)
    return t, x, m

def aggregate_segment_timeaware(df: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    means = df.mean()
    stds = df.std()
    slopes = {}
    if len(df.index) > 0:
        tt_all = (df.index.view(np.int64) - int(t0.value)) / 1e9
        for c in df.columns:
            y = df[c].values.astype(float)
            idx = np.isfinite(y)
            if idx.sum() < 2:
                slopes[c] = np.nan
                continue
            tt = np.asarray(tt_all)[idx]
            yy = y[idx]
            A = np.vstack([tt, np.ones_like(tt)]).T
            try:
                slope, _ = np.linalg.lstsq(A, yy, rcond=None)[0]
            except Exception:
                slope = np.nan
            slopes[c] = slope
    out = pd.concat([
        means.add_prefix("mean_"),
        stds.add_prefix("std_"),
        pd.Series(slopes).add_prefix("slope_"),
    ])
    return out


def process_participant(
    pid: str,
    root: Path,
    meta_row: pd.Series,
    window_len: float,
    sequences_dir: Path,
    summary_rows: List[pd.Series],
    participants_meta_rows: List[dict],
    use_polar_hr: bool,
    device_serials: Dict[str, str],
    baseline_seconds: int,
    bvp_bp_low: float,
    bvp_bp_high: float,
    bvp_bp_order: int,
    eda_lowpass_hz: float,
    eda_lowpass_order: int,
    enable_cvxeda: bool,
    temp_detrend_sec: int,
    hr_median_kernel: int,
    make_plots: bool,
) -> None:
    e4_dir = root / "e4_data" / pid
    ns_dir = root / "neurosky_polar_data" / pid
    ann_dir = root / "emotion_annotations"

    device_serial = device_serials.get(pid)

    bvp = read_e4_signal(e4_dir / "E4_BVP.csv", "bvp", device_serial)
    eda = read_e4_signal(e4_dir / "E4_EDA.csv", "eda", device_serial)
    temp = read_e4_signal(e4_dir / "E4_TEMP.csv", "temp", device_serial)
    hr_emp = read_e4_signal(e4_dir / "E4_HR.csv", "hr", device_serial)
    hr_pol = read_e4_signal(ns_dir / "Polar_HR.csv", "hr")
    hr = (hr_pol if use_polar_hr and not hr_pol.empty else hr_emp)

    eeg = read_brainwave(ns_dir / "BrainWave.csv")

    bvp_c, bvp_feats = clean_bvp(bvp, bvp_bp_low, bvp_bp_high, bvp_bp_order)
    eda_f, eda_comp, eda_flags = clean_eda(eda, eda_lowpass_hz, eda_lowpass_order, enable_cvxeda)
    temp_d = detrend_temp(temp, window_s=temp_detrend_sec)
    hr_s = smooth_hr(hr, kernel=hr_median_kernel)

    bs, be = compute_baseline_range(meta_row, baseline_seconds)

    def zscore_df(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        b = df.loc[(df.index >= bs) & (df.index < be)] if pd.notna(bs) and pd.notna(be) else df.iloc[:0]
        mu, sg = (b.mean(), b.std()) if not b.empty else (df.mean(), df.std())
        mu = mu.replace({0.0: 0.0}).astype(float)
        sg = sg.replace({0.0: 1.0}).astype(float).where(np.isfinite(sg), 1.0)
        out = (df - mu) / sg
        return out

    bvp_z = zscore_df(bvp_c)
    eda_z = zscore_df(eda_f)
    temp_z = zscore_df(temp_d)
    hr_z = zscore_df(hr_s)
    eeg_z = zscore_df(eeg)

    eda_tonic_z = zscore_df(eda_comp[["eda_tonic"]]) if (eda_comp is not None and "eda_tonic" in eda_comp) else pd.DataFrame()
    eda_phasic_z = zscore_df(eda_comp[["eda_phasic"]]) if (eda_comp is not None and "eda_phasic" in eda_comp) else pd.DataFrame()

    ds, de = meta_row.get("debate_start"), meta_row.get("debate_end")
    if pd.isna(ds) or pd.isna(de) or de <= ds:
        print(f"Skipping participant {pid}: invalid debate times")
        return

    self_ann = ann_dir / "self_annotations" / f"P{pid}.self.csv"
    if not self_ann.exists():
        self_ann = ann_dir / "self_annotations" / f"{pid}.self.csv"
    ann_df = load_annotations(self_ann) if self_ann.exists() else pd.DataFrame({"arousal": [], "valence": []})
    labels = align_annotations(ann_df, ds, de, window_len)
    if labels.empty:
        print(f"Warning: no labels for participant {pid}")

    pid_seq_dir = sequences_dir / f"P{pid}"
    pid_seq_dir.mkdir(parents=True, exist_ok=True)

    cov_aggr = {"bvp": [], "eda": [], "temp": [], "hr": []}

    for i, (t0, rowlab) in enumerate(labels.iterrows()):
        t1 = t0 + pd.Timedelta(seconds=window_len)

        t_bvp, x_bvp, m_bvp = slice_series(bvp_z.iloc[:, 0] if not bvp_z.empty else pd.Series(dtype=float), t0, t1)
        t_eda, x_eda, m_eda = slice_series(eda_z.iloc[:, 0] if not eda_z.empty else pd.Series(dtype=float), t0, t1)
        t_tmp, x_tmp, m_tmp = slice_series(temp_z.iloc[:, 0] if not temp_z.empty else pd.Series(dtype=float), t0, t1)
        t_hr,  x_hr,  m_hr  = slice_series(hr_z.iloc[:, 0]  if not hr_z.empty  else pd.Series(dtype=float), t0, t1)

        eeg_payload = {}
        if not eeg_z.empty:
            for c in eeg_z.columns:
                t_c, x_c, m_c = slice_series(eeg_z[c], t0, t1)
                key = c.replace(" ", "_")
                eeg_payload[f"eeg_{key}_t"] = t_c
                eeg_payload[f"eeg_{key}_x"] = x_c
                eeg_payload[f"eeg_{key}_m"] = m_c

        def coverage(m: np.ndarray) -> float:
            return float(m.mean()) if m.size else 0.0
        cov_bvp = coverage(m_bvp); cov_eda = coverage(m_eda)
        cov_tmp = coverage(m_tmp); cov_hr  = coverage(m_hr)
        cov_aggr["bvp"].append(cov_bvp); cov_aggr["eda"].append(cov_eda)
        cov_aggr["temp"].append(cov_tmp); cov_aggr["hr"].append(cov_hr)

        seg_phys = pd.DataFrame(index=pd.DatetimeIndex([]))
        parts = []
        if t_bvp.size:
            seg = pd.DataFrame({"bvp": x_bvp}, index=[t0 + pd.to_timedelta(t, unit="s") for t in t_bvp]); parts.append(seg)
        if t_eda.size:
            seg = pd.DataFrame({"eda": x_eda}, index=[t0 + pd.to_timedelta(t, unit="s") for t in t_eda]); parts.append(seg)
        if t_tmp.size:
            seg = pd.DataFrame({"temp": x_tmp}, index=[t0 + pd.to_timedelta(t, unit="s") for t in t_tmp]); parts.append(seg)
        if t_hr.size:
            seg = pd.DataFrame({"hr": x_hr}, index=[t0 + pd.to_timedelta(t, unit="s") for t in t_hr]); parts.append(seg)
        if parts:
            seg_phys = pd.concat(parts, axis=1).sort_index()
        feats = aggregate_segment_timeaware(seg_phys, t0, t1)
        for k, v in (bvp_feats.items()):
            feats[f"bvp_{k}"] = v

        ar = pd.to_numeric([rowlab.get("arousal")], errors="coerce")[0]
        va = pd.to_numeric([rowlab.get("valence")], errors="coerce")[0]

        npz_path = pid_seq_dir / f"win_{i:04d}.npz"
        np.savez_compressed(
            npz_path,
            participant=np.array(pid),
            window_index=np.array(i, dtype=np.int32),
            window_start=np.array(t0.value, dtype=np.int64),  # ns since epoch
            window_len=np.array(window_len, dtype=np.float32),
            arousal=np.array(ar, dtype=float),
            valence=np.array(va, dtype=float),
            bvp_t=t_bvp, bvp_x=x_bvp, bvp_m=m_bvp,
            eda_t=t_eda, eda_x=x_eda, eda_m=m_eda,
            temp_t=t_tmp, temp_x=x_tmp, temp_m=m_tmp,
            hr_t=t_hr, hr_x=x_hr, hr_m=m_hr,
            cov_bvp=np.array(cov_bvp, dtype=np.float32),
            cov_eda=np.array(cov_eda, dtype=np.float32),
            cov_temp=np.array(cov_tmp, dtype=np.float32),
            cov_hr=np.array(cov_hr, dtype=np.float32),
            **eeg_payload,
        )

        row = feats.copy()
        row["participant"] = pid
        row["window_start"] = t0
        row["arousal"] = ar
        row["valence"] = va
        row["cov_bvp"] = cov_bvp; row["cov_eda"] = cov_eda
        row["cov_temp"] = cov_tmp; row["cov_hr"]  = cov_hr
        summary_rows.append(row)

    hr_src = "polar" if (use_polar_hr and not hr_pol.empty) else ("empatica" if not hr_emp.empty else "none")
    pmeta = {
        "participant": pid,
        "debate_start": str(meta_row.get("debate_start")) if pd.notna(meta_row.get("debate_start")) else None,
        "debate_end":   str(meta_row.get("debate_end"))   if pd.notna(meta_row.get("debate_end"))   else None,
        "baseline_start": str(meta_row.get("baseline_start")) if pd.notna(meta_row.get("baseline_start")) else None,
        "baseline_end":   str(meta_row.get("baseline_end"))   if pd.notna(meta_row.get("baseline_end"))   else None,
        "baseline_fallback_seconds": int(baseline_seconds) if (pd.isna(meta_row.get("baseline_start")) or pd.isna(meta_row.get("baseline_end"))) else 0,
        "device_serial_used": device_serial if device_serial else None,
        "hr_source": hr_src,
        "has_eeg": (not eeg.empty),
        "has_eda_components": bool(eda_comp is not None),
        "cvxeda_used": bool(eda_flags.get("cvxeda_used", False)),
        "windows": len(labels),
        "avg_cov_bvp": float(np.mean(cov_aggr["bvp"])) if cov_aggr["bvp"] else 0.0,
        "avg_cov_eda": float(np.mean(cov_aggr["eda"])) if cov_aggr["eda"] else 0.0,
        "avg_cov_temp": float(np.mean(cov_aggr["temp"])) if cov_aggr["temp"] else 0.0,
        "avg_cov_hr": float(np.mean(cov_aggr["hr"])) if cov_aggr["hr"] else 0.0,
    }
    participants_meta_rows.append(pmeta)

    if make_plots:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(12, 4))
            if not bvp_z.empty: ax.plot(bvp_z.index, bvp_z.iloc[:, 0], label="BVP (z)", alpha=0.6)
            if not eda_z.empty: ax.plot(eda_z.index, eda_z.iloc[:, 0], label="EDA (z)", alpha=0.6)
            if not temp_z.empty: ax.plot(temp_z.index, temp_z.iloc[:, 0], label="Temp (z)", alpha=0.6)
            if not hr_z.empty:  ax.plot(hr_z.index,  hr_z.iloc[:, 0],  label="HR (z)", alpha=0.6)
            ds, de = meta_row.get("debate_start"), meta_row.get("debate_end")
            if pd.notna(ds): ax.axvline(ds, color="k", linestyle=":", alpha=0.7)
            if pd.notna(de): ax.axvline(de, color="k", linestyle=":", alpha=0.7)
            ax.legend(); ax.set_title(f"P{pid} cleaned (z-scored)")
            plot_path = sequences_dir / f"P{pid}_quickplot.png"
            fig.savefig(plot_path); plt.close(fig)
        except Exception:
            pass

def main() -> None:
    args = parse_arguments()
    root = Path(args.dataset_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_dir = root / "metadata"
    subjects = load_subject_metadata(metadata_dir)

    sequences_dir = out_dir / "sequences"
    sequences_dir.mkdir(parents=True, exist_ok=True)

    all_summary: List[pd.Series] = []
    participants_meta_rows: List[dict] = []

    e4_root = root / "e4_data"
    if not e4_root.exists():
        raise FileNotFoundError(f"Missing e4_data at {e4_root}")

    for pdir in sorted(e4_root.iterdir()):
        if not pdir.is_dir():
            continue
        pid = pdir.name
        if pid not in subjects.index:
            print(f"Skipping participant {pid}: no metadata available")
            continue
        meta_row = subjects.loc[pid]
        print(f"Processing P{pid}: debate=({meta_row['debate_start']}, {meta_row['debate_end']})")
        process_participant(
            pid=pid,
            root=root,
            meta_row=meta_row,
            window_len=args.window_length,
            sequences_dir=sequences_dir,
            summary_rows=all_summary,
            participants_meta_rows=participants_meta_rows,
            use_polar_hr=args.use_polar_hr,
            device_serials=DEVICE_SERIALS,
            baseline_seconds=args.baseline_seconds,
            bvp_bp_low=args.bvp_bp_low,
            bvp_bp_high=args.bvp_bp_high,
            bvp_bp_order=args.bvp_bp_order,
            eda_lowpass_hz=args.eda_lowpass_hz,
            eda_lowpass_order=args.eda_lowpass_order,
            enable_cvxeda=args.enable_cvxeda,
            temp_detrend_sec=args.temp_detrend_sec,
            hr_median_kernel=args.hr_median_kernel,
            make_plots=args.plot,
        )

    if all_summary:
        summary_df = pd.DataFrame(all_summary)
        front = [c for c in ["participant", "window_start", "arousal", "valence"] if c in summary_df.columns]
        covs = [c for c in summary_df.columns if c.startswith("cov_")]
        others = [c for c in summary_df.columns if c not in set(front + covs)]
        summary_df = summary_df[front + covs + others]
        summary_path = out_dir / "kemocon_summary_windows.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved summary CSV to {summary_path}")

    if participants_meta_rows:
        pmeta_df = pd.DataFrame(participants_meta_rows)
        pmeta_path = out_dir / "participants_meta.csv"
        pmeta_df.to_csv(pmeta_path, index=False)
        print(f"Saved participants metadata to {pmeta_path}")

    manifest = {
        "dataset_root": str(root.resolve()),
        "sequences_dir": str(sequences_dir.resolve()),
        "summary_csv": str((out_dir / "kemocon_summary_windows.csv").resolve()) if all_summary else None,
        "participants_meta_csv": str((out_dir / "participants_meta.csv").resolve()) if participants_meta_rows else None,
        "window_length_s": float(args.window_length),
        "window_semantics": "left_inclusive" if args.left_inclusive else "right_inclusive",
        "labels_alignment_policy": "drop_head_extras_keep_tail_then_ffill",
        "baseline_policy": {
            "preferred_columns": ["baseline_start", "baseline_end"],
            "fallback_seconds_before_debate_start": int(args.baseline_seconds)
        },
        "processing": {
            "bvp_bandpass_hz": {"low": float(args.bvp_bp_low), "high": float(args.bvp_bp_high), "order": int(args.bvp_bp_order)},
            "eda_lowpass_hz": {"cutoff": float(args.eda_lowpass_hz), "order": int(args.eda_lowpass_order)},
            "cvxeda_requested": bool(args.enable_cvxeda),
            "cvxeda_available": bool(CVXEDA_OK),
            "temp_detrend_seconds": int(args.temp_detrend_sec),
            "hr_median_kernel": int(args.hr_median_kernel),
            "interpolation": {"max_gap_seconds": float(args.max_interp_gap), "note": "Interpolation disabled if 0"},
            "eeg_transform": "log1p after masking non-positive",
            "zscore_scope": "within-participant; prefer baseline slice if present else full-trace",
            "hr_source_preference": "polar_if_available" if args.use_polar_hr else "empatica_if_available",
            "eda_components_in_npz": False
        },
        "devices": {
            "device_serial_overrides": DEVICE_SERIALS,
        },
        "env": {
            "python": sys.version.split()[0],
            "numpy": NP_VER,
            "pandas": PD_VER,
            "scipy": SCIPY_VER,
            "cvxeda": CVXEDA_VER,
        },
        "training_contract": {
            "seq_len": int(args.contract_seq_len) if args.contract_seq_len is not None else None,
            "token_bin_ms": int(args.contract_token_bin_ms) if args.contract_token_bin_ms is not None else None,
            "min_phys_tokens": int(args.contract_min_phys_tokens) if args.contract_min_phys_tokens is not None else None,
            "min_eeg_tokens": int(args.contract_min_eeg_tokens) if args.contract_min_eeg_tokens is not None else None,
            "tol_phys_s": float(args.contract_tol_phys) if args.contract_tol_phys is not None else None,
            "tol_eeg_s": float(args.contract_tol_eeg) if args.contract_tol_eeg is not None else None,
            "note": "Recorded for reproducibility; these do not affect preprocessing outputs."
        },
        "note": "Each P*/win_*.npz contains per-modality (t,x,m) arrays in seconds relative to window_start."
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest to {out_dir / 'manifest.json'}")

if __name__ == "__main__":
    main()

