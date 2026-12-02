"""
HR Pipeline - Standalone (tanpa GUI)
Diekstrak dari main_app_fix.py (compute_heart_rate) milik kating.
Algoritma: Pan-Tompkins++ untuk R-peak detection.

Perubahan dari kode asli:
- Tidak lagi jadi method di class ECG_GUI, jadi class mandiri.
- Tidak ada state PyQt (self.hr_label, dsb). Output murni dict {value, timestamp}.
- Tidak mengubah logic deteksi R-peak / perhitungan BPM sama sekali.
"""

import time
import numpy as np

from algo.pan_tompkins_plus_plus_v2 import Pan_Tompkins_Plus_Plus

class HRPipeline:
    def __init__(self, fs: int = 125):
        self.fs = fs
        self.ptpp = Pan_Tompkins_Plus_Plus()

    def process(self, signal: np.ndarray, timestamp: float = None) -> dict:
        """
        signal: array raw ECG (belum difilter), minimal beberapa detik.
        timestamp: T0-relative timestamp (detik). Kalau None, pakai time.time().

        Return: {"value": bpm (float) atau None, "unit": "bpm", "timestamp": float}
        Logic identik dengan compute_heart_rate() di kode asli.
        """
        if timestamp is None:
            timestamp = time.time()

        bpm = self._compute_heart_rate(signal, self.fs)
        return {"value": bpm, "unit": "bpm", "timestamp": timestamp}

    def _compute_heart_rate(self, signal, fs):
        try:
            r_peaks = self.ptpp.rpeak_detection(ecg=signal, fs=fs)

            corrected_peaks = []
            new_thresh = int(0.200 * fs)
            flag = 0
            for i in range(len(r_peaks)):
                if i > 0 and (r_peaks[i] - r_peaks[i - 1]) < new_thresh:
                    if flag == 0:
                        flag = 1
                        continue
                corrected_peaks.append(r_peaks[i])
                flag = 0
            corrected_peaks = np.array(corrected_peaks)

            if len(corrected_peaks) > 1:
                rr_intervals = np.diff(corrected_peaks) / fs
                bpm = 60.0 / rr_intervals
                avg_bpm = np.mean(bpm)
                return float(avg_bpm)
            else:
                return None
        except Exception as e:
            print("Pan-Tompkins++ error:", e)
            return None


if __name__ == "__main__":
    # Contoh pemakaian dengan dummy signal (ganti dengan data datasheet asli)
    fs = 125
    dummy_signal = np.random.randn(fs * 10)  # 10 detik noise, ganti dengan ECG asli
    pipeline = HRPipeline(fs=fs)
    result = pipeline.process(dummy_signal, timestamp=0.0)
    print(result)
