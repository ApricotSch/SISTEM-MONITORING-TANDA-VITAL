"""
BP Pipeline - Standalone (tanpa GUI)
Diekstrak dari main_app_fix.py (compute_blood_pressure / _run_predict) milik kating.
Metode: 10 fitur fisiologis (QT, TQ, QTc Bazett, Hjorth mobility/complexity, RMS,
SDI, SDIn, HR, HRV) -> Domain Adaptation ke domain training MIT-BIH -> GPR
(Gaussian Process Regression) untuk prediksi SBP/DBP (mean +/- std).

PENTING (soal urutan/dependency antar pipeline):
BP TIDAK butuh output dari HR atau RR pipeline. BP punya R-peak detection
sendiri (self.detector, instance terpisah dari punya HR/RR) dan fitur
"HR(bpm)" di dalam 10 fitur GPR-nya dihitung ulang secara internal dari
R-peaks miliknya sendiri (lihat FeatureExtractorRevisi.compute), bukan
diambil dari hasil HRPipeline. Satu-satunya syarat BP adalah signal window
minimal 20 detik (FEATURE_WINDOW_SEC) untuk ekstraksi fitur yang stabil.

Perubahan dari kode asli:
- Tidak lagi jadi method di class ECG_GUI, jadi class mandiri (BPPipeline).
- State yang tadinya self.xxx di ECG_GUI (da_stats, sbp_hist, dbp_hist,
  da_ready, da_total_windows) sekarang jadi state internal BPPipeline,
  dipertahankan antar pemanggilan .process() supaya domain adaptation dan
  smoothing 3-window tetap jalan seperti aslinya.
- Output murni dict, tidak ada update label GUI.
- Logic perhitungan (termasuk clip fisiologis 80-200 / 40-130, SBP = mean -
  std, DBP = mean + std) tidak diubah sama sekali.
"""

import os
import json
import math
import time
from collections import deque

import numpy as np
from joblib import load as joblib_load
from scipy.signal import butter, filtfilt, iirnotch

# TODO: sesuaikan path import ini dengan lokasi file algo Pan-Tompkins kamu
from algo.pan_tompkins_plus_plus_v2 import Pan_Tompkins_Plus_Plus

FEATURE_WINDOW_SEC = 20
DA_MIN_SAMPLES = 15

# Statistik fitur training (MIT-BIH) untuk domain adaptation - JANGAN DIUBAH,
# ini hasil kalibrasi dari ECG_features_summary.csv training set.
MITBIH_STATS = {
    "Mean_QT(s)":        {"mean": 0.16677517628000713, "std": 0.06299517293060142},
    "TQ(s)":             {"mean": 0.5694139594114122,  "std": 0.15839566289940465},
    "QTc_Bazett(s)":      {"mean": 0.19947462373196448, "std": 0.08778862864971136},
    "Hjorth_Mobility":    {"mean": 0.5540765718546059,  "std": 0.1957138682586237},
    "Hjorth_Complexity":  {"mean": 1.894426795663087,   "std": 0.43456218794481016},
    "RMS":                {"mean": 0.557967122217131,   "std": 0.2654334826537493},
    "SDI(QT/TQ)":         {"mean": 0.3814838919454695,  "std": 0.5107865234766669},
    "SDIn(QT/RR)":        {"mean": 0.24078524359236897, "std": 0.126874361432792},
    "HR(bpm)":             {"mean": 84.00825367532502,   "std": 15.599935239848898},
    "HRV(ms)":             {"mean": 60.0,                "std": 25.0},
}


def refine_rpeaks(sig_norm, r_peaks, fs, min_rr_ms=280, amp_thr_rel=0.30):
    r_peaks = np.asarray(r_peaks, dtype=int)
    if r_peaks.size == 0:
        return r_peaks

    amps = np.abs(sig_norm[r_peaks])
    max_amp = np.max(amps)
    if max_amp <= 0:
        return np.array([], dtype=int)

    amp_thr = amp_thr_rel * max_amp
    cand = r_peaks[amps >= amp_thr]
    if cand.size == 0:
        return np.array([r_peaks[np.argmax(amps)]], dtype=int)

    cand = np.sort(cand)
    min_dist = int((min_rr_ms / 1000.0) * fs)

    refined = [cand[0]]
    for p in cand[1:]:
        if p - refined[-1] < min_dist:
            if np.abs(sig_norm[p]) > np.abs(sig_norm[refined[-1]]):
                refined[-1] = p
        else:
            refined.append(p)

    return np.asarray(refined, dtype=int)


class FeatureExtractorRevisi:
    def __init__(self, fs):
        self.fs = fs

    def compute(self, ecg, r_peaks):
        fs = self.fs
        ecg = np.asarray(ecg, float)
        N = len(ecg)

        r_peaks = np.asarray([p for p in r_peaks if 0 < p < N - 1], int)
        if N < fs * 3 or len(r_peaks) < 3:
            return None

        rms = float(np.sqrt(np.mean(ecg ** 2)))

        rr = np.diff(r_peaks) / fs
        if len(rr) == 0:
            return None
        mean_rr = float(np.nanmean(rr))
        hr = 60.0 / mean_rr if mean_rr > 0 else np.nan
        hrv = float(np.std(rr) * 1000.0) if len(rr) > 1 else np.nan

        qt_list, tq_list = [], []
        for i in range(len(r_peaks) - 1):
            r1, r2 = r_peaks[i], r_peaks[i + 1]

            search_start = r1 + int(0.15 * fs)
            search_stop = r1 + int(0.4 * fs)
            search_start = max(search_start, 0)
            search_stop = min(search_stop, N)
            if search_stop <= search_start:
                continue

            seg = ecg[search_start:search_stop]
            t_rel = int(np.argmax(seg))
            t_idx = search_start + t_rel

            qt = (t_idx - r1) / fs
            tq = (r2 - t_idx) / fs

            if qt > 0 and tq > 0:
                qt_list.append(qt)
                tq_list.append(tq)

        qt_arr = np.array(qt_list)
        tq_arr = np.array(tq_list)

        mean_qt = float(np.nanmean(qt_arr)) if qt_arr.size else np.nan
        mean_tq = float(np.nanmean(tq_arr)) if tq_arr.size else np.nan

        if mean_qt > 0 and mean_rr > 0:
            qtc_bazett = float(mean_qt / np.sqrt(mean_rr))
        else:
            qtc_bazett = np.nan

        diff1 = np.diff(ecg)
        diff2 = np.diff(diff1)
        var0 = float(np.var(ecg))
        var1 = float(np.var(diff1))
        var2 = float(np.var(diff2))

        hj_mob = float(np.sqrt(var1 / var0)) if var0 > 0 else np.nan
        hj_comp = float(np.sqrt(var2 / var1)) if var1 > 0 else np.nan

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_qt_tq = qt_arr / tq_arr if (qt_arr.size and tq_arr.size) else np.array([])
            ratio_qt_rr = qt_arr / rr[:len(qt_arr)] if rr.size else np.array([])

        sdi_qt_tq = float(np.nanstd(ratio_qt_tq)) if ratio_qt_tq.size else np.nan
        sdin_qt_rr = float(np.nanstd(ratio_qt_rr)) if ratio_qt_rr.size else np.nan

        return {
            "Mean_QT(s)": mean_qt,
            "TQ(s)": mean_tq,
            "QTc_Bazett(s)": qtc_bazett,
            "Hjorth_Mobility": hj_mob,
            "Hjorth_Complexity": hj_comp,
            "RMS": rms,
            "SDI(QT/TQ)": sdi_qt_tq,
            "SDIn(QT/RR)": sdin_qt_rr,
            "HR(bpm)": float(hr),
            "HRV(ms)": hrv,
        }


class PredictorRevisi:
    def __init__(self, sbp_model_path, dbp_model_path, feature_order_path, calib_path=None):
        self.model_sbp = joblib_load(sbp_model_path)
        self.model_dbp = joblib_load(dbp_model_path)

        with open(feature_order_path, "r") as f:
            self.feature_order = json.load(f)

        self.calib = None
        if calib_path and os.path.exists(calib_path):
            try:
                with open(calib_path, "r") as f:
                    self.calib = json.load(f)
            except Exception as e:
                print(f"[WARN] Gagal membaca calibration.json: {e}")
                self.calib = None

    def predict(self, feat_dict):
        try:
            X = np.array([[feat_dict[k] for k in self.feature_order]], dtype=float)
        except KeyError as e:
            return None, None, None, None, f"Fitur hilang: {e}"

        if np.any(~np.isfinite(X)):
            return None, None, None, None, "Ada fitur NaN/inf"

        try:
            sbp_mean, sbp_std = self.model_sbp.predict(X, return_std=True)
            dbp_mean, dbp_std = self.model_dbp.predict(X, return_std=True)

            sbp_mean = float(sbp_mean[0])
            sbp_std = float(sbp_std[0])
            dbp_mean = float(dbp_mean[0])
            dbp_std = float(dbp_std[0])

            if self.calib is not None:
                try:
                    a = self.calib["SBP"]["a"]
                    b = self.calib["SBP"]["b"]
                    c = self.calib["DBP"]["c"]
                    d = self.calib["DBP"]["d"]

                    sbp_mean = a * sbp_mean + b
                    dbp_mean = c * dbp_mean + d
                except Exception as e:
                    print(f"[WARN] Gagal mengaplikasikan kalibrasi output: {e}")

            return sbp_mean, sbp_std, dbp_mean, dbp_std, None

        except Exception as e:
            return None, None, None, None, str(e)


class BPPipeline:
    def __init__(self, fs, sbp_model_path, dbp_model_path, feature_order_path, calib_path=None):
        self.fs = fs
        self.detector = Pan_Tompkins_Plus_Plus()
        self.extractor = FeatureExtractorRevisi(fs)
        self.predictor = PredictorRevisi(sbp_model_path, dbp_model_path, feature_order_path, calib_path)

        self.sbp_hist = deque(maxlen=3)
        self.dbp_hist = deque(maxlen=3)

        self.da_stats = {name: {"n": 0, "mean": 0.0, "M2": 0.0} for name in MITBIH_STATS.keys()}
        self.da_ready = False
        self.da_total_windows = 0

    def process(self, signal: np.ndarray, timestamp: float = None) -> dict:
        """
        signal: array raw ECG (belum difilter), minimal 20 detik (FEATURE_WINDOW_SEC).
        timestamp: T0-relative timestamp (detik).

        Return: {"sbp": float, "dbp": float, "unit": "mmHg", "timestamp": float}
        Logic identik dengan compute_blood_pressure() di kode asli (versi FINAL
        yang dipakai update_loop, bukan _run_predict versi lama).
        """
        if timestamp is None:
            timestamp = time.time()

        sbp, dbp = self._compute_blood_pressure(signal, self.fs)
        return {"sbp": sbp, "dbp": dbp, "unit": "mmHg", "timestamp": timestamp}

    def _compute_blood_pressure(self, signal, fs):
        try:
            sig = np.asarray(signal, float)
            if sig.size < int(20 * fs):
                print("[BP] Sinyal < 20 detik")
                return None, None

            sig = sig - np.mean(sig)

            try:
                b, a = butter(2, [0.5 / (fs / 2), 40 / (fs / 2)], btype="band")
                sig_f = filtfilt(b, a, sig)

                bn, an = iirnotch(50.0 / (fs / 2), Q=30)
                sig_f = filtfilt(bn, an, sig_f)
            except Exception as e:
                print(f"[BP] Filter ERROR: {e}")
                sig_f = sig

            try:
                sig_norm = sig_f / (np.max(np.abs(sig_f)) + 1e-9)
                raw_peaks = self.detector.rpeak_detection(sig_norm, fs)
                r_peaks = refine_rpeaks(sig_norm, raw_peaks, fs)
            except Exception as e:
                print(f"[BP] R-peak ERROR: {e}")
                return None, None

            if len(r_peaks) < 3:
                print("[BP] R-peaks terlalu sedikit")
                return None, None

            win = int(20 * fs)
            buf = sig_f[-win:]
            r_win = r_peaks[r_peaks >= len(sig_f) - win] - (len(sig_f) - win)

            if len(r_win) < 3:
                print("[BP] R-peak di window tidak cukup")
                return None, None

            feat = self.extractor.compute(buf, r_win)
            if feat is None:
                print("[BP] Fitur tidak lengkap")
                return None, None

            self._update_da_stats(feat)
            feat_for_model = self._apply_domain_adapt(feat)

            sbp_mean, sbp_std, dbp_mean, dbp_std, err = self.predictor.predict(feat_for_model)
            if err or sbp_mean is None:
                print(f"[BP] Prediksi error: {err}")
                return None, None

            sbp_mean = float(np.clip(sbp_mean, 80, 200))
            dbp_mean = float(np.clip(dbp_mean, 40, 130))

            sbp = float(sbp_mean - sbp_std)
            dbp = float(dbp_mean + dbp_std)

            self.sbp_hist.append(sbp)
            self.dbp_hist.append(dbp)

            sbp_final = float(np.nanmean(self.sbp_hist))
            dbp_final = float(np.nanmean(self.dbp_hist))

            return round(sbp_final, 1), round(dbp_final, 1)

        except Exception as e:
            print(f"[BP] ERROR: {e}")
            return None, None

    def _update_da_stats(self, feat):
        for name, st in self.da_stats.items():
            if name not in feat:
                continue
            val = feat[name]
            if val is None or not math.isfinite(val):
                continue
            n = st["n"] + 1
            delta = val - st["mean"]
            mean = st["mean"] + delta / n
            M2 = st["M2"] + delta * (val - mean)
            st["n"], st["mean"], st["M2"] = n, mean, M2

        self.da_total_windows += 1

        if not self.da_ready and self.da_total_windows >= DA_MIN_SAMPLES:
            ready = True
            for name, st in self.da_stats.items():
                if st["n"] < max(3, DA_MIN_SAMPLES // 2):
                    ready = False
                    break
                if st["n"] > 1:
                    std = math.sqrt(st["M2"] / (st["n"] - 1))
                    if std < 1e-6:
                        ready = False
                        break
            self.da_ready = ready

    def _apply_domain_adapt(self, feat):
        if not self.da_ready:
            return feat

        adapted = dict(feat)
        for name, target in MITBIH_STATS.items():
            if name not in feat:
                continue
            st = self.da_stats[name]
            if st["n"] < 2:
                continue
            mu_s = st["mean"]
            std_s = math.sqrt(st["M2"] / (st["n"] - 1))
            if std_s < 1e-6:
                continue

            mu_t = target["mean"]
            std_t = target["std"] if target["std"] > 0 else 1.0

            z = (feat[name] - mu_s) / std_s
            adapted[name] = z * std_t + mu_t

        return adapted


if __name__ == "__main__":
    fs = 125
    dummy_signal = np.random.randn(fs * 20)  # 20 detik, ganti dengan ECG asli
    pipeline = BPPipeline(
        fs=fs,
        sbp_model_path="model/gpr_sbp_revisi2.pkl",
        dbp_model_path="model/gpr_dbp_revisi2.pkl",
        feature_order_path="model/features_order2.json",
    )
    result = pipeline.process(dummy_signal, timestamp=0.0)
    print(result)
