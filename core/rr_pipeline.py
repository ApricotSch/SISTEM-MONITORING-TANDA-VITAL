"""
RR Pipeline - Standalone (tanpa GUI)
Diekstrak dari main_app_fix.py (compute_respiratory_rate_v2) milik kating.
Metode: Amplitude Modulation pada kompleks QRS (RMS window) + FFT untuk cari
frekuensi respirasi dominan, dinormalisasi terhadap median RR interval.

Perubahan dari kode asli:
- Tidak lagi jadi method di class ECG_GUI, jadi class mandiri.
- Output murni dict {value, status, unit, timestamp}, tidak ada update label GUI.
- Logic perhitungan tidak diubah sama sekali.

Catatan penting: fungsi ini butuh signal yang CUKUP PANJANG dalam satu window
(bukan cuma beberapa detik) karena butuh minimal 15 RR interval + 16 nilai RMS
sebelum bisa mengembalikan hasil (lihat rr_window_size / rms_window_size di
bawah). Di GUI asli, ini dipanggil dengan window signal ~60 detik.
"""

import time
import numpy as np
from scipy.signal import butter, filtfilt

from algo.pan_tompkins_plus_plus_v2 import Pan_Tompkins_Plus_Plus


class RRPipeline:
    def __init__(self, fs: int = 125):
        self.fs = fs
        self.ptpp = Pan_Tompkins_Plus_Plus()

    def process(self, signal: np.ndarray, timestamp: float = None) -> dict:
        """
        signal: array raw ECG (belum difilter), idealnya >= 60 detik.
        timestamp: T0-relative timestamp (detik).

        Return: {"value": rr_bpm (int) atau None, "status": str atau None,
                 "unit": "breaths/min", "timestamp": float}
        Logic identik dengan compute_respiratory_rate_v2() di kode asli.
        """
        if timestamp is None:
            timestamp = time.time()

        result = self._compute_respiratory_rate_v2(signal, self.fs)
        if result is None:
            return {"value": None, "status": None, "unit": "breaths/min", "timestamp": timestamp}

        rr_bpm, status = result
        return {"value": rr_bpm, "status": status, "unit": "breaths/min", "timestamp": timestamp}

    def _compute_respiratory_rate_v2(self, signal, fs):
        try:
            # R-peak detection
            r_peaks = np.array(self.ptpp.rpeak_detection(ecg=signal, fs=fs), dtype=int)

            if len(r_peaks) < 5:
                return None

            # Filter 8-40 Hz
            b, a = butter(2, [8 / (fs / 2), 40 / (fs / 2)], btype="band")
            filtered_ecg = filtfilt(b, a, signal)

            # Ekstraksi QRS window dan RMS
            qrs_win = int(0.08 * fs)
            rms_values = []

            for r in r_peaks:
                s = max(0, r - qrs_win)
                e = min(len(filtered_ecg), r + qrs_win)

                seg = filtered_ecg[s:e]

                target_len = 2 * qrs_win + 1
                if len(seg) < target_len:
                    pad = target_len - len(seg)
                    seg = np.pad(seg, (0, pad), mode='constant')

                rms_values.append(np.sqrt(np.mean(seg ** 2)))

            rms_values = np.array(rms_values) * 1000.0

            # RR interval
            rr_intervals = np.diff(r_peaks) / fs

            if len(rr_intervals) < 15 or len(rms_values) < 16:
                return None

            # Window mekanisme (16 & 15)
            rms_window_size = 16
            rr_window_size = 15

            num_iter = len(rms_values) - rms_window_size + 1

            resp_rates = []

            for i in range(num_iter):
                rr_w = rr_intervals[i:i + rr_window_size]
                median_rr = np.median(rr_w)

                # Frekuensi respirasi = peak FFT / median RR
                rms_w = rms_values[i:i + rms_window_size]
                n = len(rms_w)

                fft_vals = np.fft.fft(rms_w)
                freqs = np.arange(0, n // 2) / n
                power = np.abs(fft_vals[:n // 2]) ** 2

                # freq range 0.083-0.667 Hz
                mask = (freqs >= 0.083) & (freqs <= 0.667)

                if not np.any(mask):
                    continue

                f_valid = freqs[mask]
                p_valid = power[mask]

                peak_idx = np.argmax(p_valid)
                f_peak = f_valid[peak_idx]

                rr_bpm = (f_peak * 60) / median_rr

                if 4 <= rr_bpm <= 40:
                    resp_rates.append(rr_bpm)

            if len(resp_rates) == 0:
                return None

            # Final median
            median_resp = float(np.median(resp_rates))

            # Klasifikasi
            if median_resp < 12:
                status = "Slow"
            elif median_resp <= 20:
                status = "Normal"
            else:
                status = "Fast"

            return round(median_resp), status

        except Exception as e:
            print("Resp rate error:", e)
            return None


if __name__ == "__main__":
    fs = 125
    dummy_signal = np.random.randn(fs * 60)  # 60 detik, ganti dengan ECG asli
    pipeline = RRPipeline(fs=fs)
    result = pipeline.process(dummy_signal, timestamp=0.0)
    print(result)
