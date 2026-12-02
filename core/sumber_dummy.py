"""
SUMBER DUMMY ECG — sumber sinyal kontinu untuk pengujian RM2.
Letak: core/sumber_dummy.py

Prinsip:
  * TIDAK ada injeksi clock error / ppm. Sumber berjalan pada fs nominal (128 Hz)
    dengan pacing deadline absolut terhadap time.perf_counter().
  * Perbedaan antarskema timestamp yang terukur murni berasal dari efek nyata:
    penjadwalan OS, IPC, dan perbedaan beban komputasi HR/RR/BP.
  * Morfologi ECG dibuat fisiologis (P-QRS-T + RSA + modulasi amplitudo napas)
    agar ketiga pipeline benar-benar menghasilkan keluaran selama 6 jam.

API kompatibel dengan MockAcquisitionProcess (sinkronisasi_v8.py):
    buat_stream(port=None) -> generator float (mV), 1 sampel per iterasi
    get_stats()            -> dict statistik pacing
    PORT, FS

Uji cepat bentuk sinyal (tanpa pipeline):
    python core/sumber_dummy.py --detik 20 --cepat --plot
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import time
from typing import Optional

import numpy as np

# ============================ konfigurasi ============================
FS = 128
PORT = "DUMMY"
DURATION_HOURS: Optional[float] = 7.0   # > durasi sesi (6 jam); berhenti lewat dashboard
SEED = 20261112                          # reprodusibel antar-replikasi

# --- parameter fisiologis ---
HR_BASE_BPM      = 72.0
HRV_RSA          = 0.045     # respiratory sinus arrhythmia (±4.5%)
HR_SLOW_HZ       = 0.008     # drift HR sangat lambat
RESP_BASE_RPM    = 15.0
RESP_DRIFT_RPM   = 1.2
RESP_SLOW_HZ     = 1.0 / 300.0
AMP_RESP         = 0.14      # modulasi amplitudo QRS -> dasar EDR
BASELINE_RESP    = 0.05
BASELINE_SLOW_MV = 0.03
BASELINE_SLOW_HZ = 0.017
NOISE_MV         = 0.012

# --- pacing ---
BLOCK_SAMPLES    = 64        # blok pembangkitan (bukan burst pengiriman)
SPIN_TAIL_S      = 0.0015    # spin tail sub-ms
LATE_FLAG_S      = 0.005
PROGRESS_EVERY_S = 600.0     # log tiap 10 menit

_STATS: dict = {"mode": "dummy", "status": "not_started"}


def get_stats() -> dict:
    return dict(_STATS)


class _TimerResolution:
    """Windows: resolutions timer 1 ms agar time.sleep() tidak melompat ~15.6 ms."""

    def __enter__(self):
        self._winmm = None
        self.ok = False
        if os.name == "nt":
            try:
                self._winmm = ctypes.WinDLL("winmm")
                self.ok = (self._winmm.timeBeginPeriod(1) == 0)
            except Exception:
                self.ok = False
        return self

    def __exit__(self, *exc):
        if self.ok and self._winmm is not None:
            try:
                self._winmm.timeEndPeriod(1)
            except Exception:
                pass
        return False


def _wait_until(deadline: float) -> None:
    """Tunggu sampai deadline absolut: sleep kasar + spin halus di ekor."""
    while True:
        sisa = deadline - time.perf_counter()
        if sisa <= 0.0:
            return
        if sisa > SPIN_TAIL_S + 0.001:
            time.sleep(min(sisa - SPIN_TAIL_S, 0.05))


class _EcgSynth:
    """Pembangkit ECG single-lead streaming, memori O(1), fase berbasis indeks sampel."""

    def __init__(self, fs: int, rng: np.random.Generator):
        self.fs = int(fs)
        self.rng = rng
        self.buf = np.empty(0, dtype=float)
        self.beat_start = 0          # indeks sampel global awal beat berikutnya
        self.resp_phase = 0.0
        self.rr = 60.0 / HR_BASE_BPM

    @staticmethod
    def _g(tau, c, w, a):
        return a * np.exp(-0.5 * ((tau - c) / w) ** 2)

    def _beat(self) -> np.ndarray:
        n = max(int(round(self.rr * self.fs)), int(0.35 * self.fs))
        idx = np.arange(self.beat_start, self.beat_start + n, dtype=np.int64)
        tau = (idx - self.beat_start) / self.fs      # waktu lokal dalam beat
        t_abs = idx / self.fs                        # waktu logis absolut (eksak)

        f_resp = (RESP_BASE_RPM
                  + RESP_DRIFT_RPM * np.sin(2 * np.pi * RESP_SLOW_HZ * t_abs)) / 60.0
        phi = self.resp_phase + np.cumsum(2 * np.pi * f_resp / self.fs)
        self.resp_phase = float(phi[-1] % (2 * np.pi))

        amp = 1.0 + AMP_RESP * np.sin(phi)           # EDR berbasis amplitudo
        t_t = 0.42 * math.sqrt(max(self.rr, 0.40) / 0.833)

        y = (self._g(tau, 0.100, 0.022, 0.12)             # P
             + self._g(tau, 0.235, 0.010, -0.09 * amp)    # Q
             + self._g(tau, 0.260, 0.011, 1.00 * amp)     # R
             + self._g(tau, 0.292, 0.012, -0.20 * amp)    # S
             + self._g(tau, t_t,   0.045, 0.26))          # T
        y = y + BASELINE_RESP * np.sin(phi)
        y = y + BASELINE_SLOW_MV * np.sin(2 * np.pi * BASELINE_SLOW_HZ * t_abs)
        y = y + NOISE_MV * self.rng.standard_normal(n)

        self.beat_start += n
        rr_next = (60.0 / HR_BASE_BPM) * (
            1.0 + HRV_RSA * math.sin(self.resp_phase)
            + 0.02 * math.sin(2 * np.pi * HR_SLOW_HZ * (self.beat_start / self.fs)))
        rr_next *= (1.0 + 0.006 * float(self.rng.standard_normal()))
        self.rr = float(np.clip(rr_next, 0.60, 1.20))
        return y

    def read(self, n: int) -> np.ndarray:
        while self.buf.size < n:
            self.buf = np.concatenate((self.buf, self._beat()))
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def buat_stream(port=None, fs: int = FS,
                duration_hours: Optional[float] = DURATION_HOURS,
                seed: int = SEED):
    """Generator sampel ECG (mV) berkecepatan fs nominal, satu per satu."""
    fs = int(fs)
    period = 1.0 / fs
    total = None if not duration_hours else int(float(duration_hours) * 3600 * fs)
    rng = np.random.default_rng(seed)
    synth = _EcgSynth(fs, rng)

    count = 0
    late_sum = late_sq = late_max = 0.0
    n_late = 0
    t_start = time.perf_counter()
    t_start_mono = time.monotonic()
    next_progress = PROGRESS_EVERY_S

    _STATS.clear()
    _STATS.update({
        "mode": "dummy", "status": "running", "fs_target": fs, "seed": int(seed),
        "t_start_perf": t_start, "t_start_monotonic": t_start_mono,
        "duration_target_hours": duration_hours, "injected_ppm": 0.0,
        "note": "sumber dummy tanpa injeksi clock error; deviasi = efek OS/IPC/komputasi",
    })
    dur_txt = "tanpa batas" if total is None else f"{duration_hours:g} jam"
    print(f"[DUMMY] fs={fs} Hz | durasi generator={dur_txt} | seed={seed} | "
          f"HR~{HR_BASE_BPM:.0f} bpm | RR~{RESP_BASE_RPM:.0f}/min | tanpa injeksi ppm",
          flush=True)

    try:
        with _TimerResolution() as tr:
            _STATS["win_timer_1ms"] = bool(tr.ok)
            while total is None or count < total:
                block = synth.read(BLOCK_SAMPLES)
                for v in block:
                    deadline = t_start + count * period
                    _wait_until(deadline)
                    now = time.perf_counter()
                    late = now - deadline
                    if late > 0.0:
                        late_sum += late
                        late_sq += late * late
                    if late > late_max:
                        late_max = late
                    if late > LATE_FLAG_S:
                        n_late += 1

                    yield float(v)
                    count += 1

                    elapsed = now - t_start
                    if elapsed >= next_progress:
                        print(f"[DUMMY] {elapsed/3600:.2f} jam | sampel={count} | "
                              f"fs_eff={count/max(elapsed,1e-9):.3f} Hz | "
                              f"late_mean={late_sum/max(count,1)*1e3:.3f} ms | "
                              f"late_max={late_max*1e3:.1f} ms", flush=True)
                        next_progress += PROGRESS_EVERY_S

                    if total is not None and count >= total:
                        return
    finally:
        wall = max(time.perf_counter() - t_start, 1e-9)
        n = max(count, 1)
        _STATS.update({
            "status": "finished",
            "samples_yielded": count,
            "wall_duration_s": wall,
            "fs_effective": (count - 1) / wall if count > 1 else 0.0,
            "lateness_mean_ms": late_sum / n * 1e3,
            "lateness_rms_ms": math.sqrt(late_sq / n) * 1e3,
            "lateness_max_ms": late_max * 1e3,
            "n_late_gt_5ms": n_late,
            "pacing_drift_total_ms": (wall - (count - 1) * period) * 1e3,
            "t_end_monotonic": time.monotonic(),
        })
        print(f"[DUMMY] Selesai. sampel={count} | durasi={wall/3600:.3f} jam | "
              f"fs_eff={_STATS['fs_effective']:.4f} Hz | "
              f"late mean={_STATS['lateness_mean_ms']:.3f} ms | "
              f"maks={_STATS['lateness_max_ms']:.1f} ms | "
              f"telat>5ms={n_late}", flush=True)


# ============================ uji mandiri ============================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Preview sumber dummy ECG")
    ap.add_argument("--detik", type=float, default=20.0)
    ap.add_argument("--fs", type=int, default=FS)
    ap.add_argument("--out", default="dummy_preview.csv")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--cepat", action="store_true",
                    help="bangkitkan tanpa pacing (hanya cek morfologi)")
    a = ap.parse_args()

    n = int(a.detik * a.fs)
    if a.cepat:
        ys = _EcgSynth(a.fs, np.random.default_rng(SEED)).read(n)
    else:
        ys = np.fromiter(buat_stream(fs=a.fs, duration_hours=a.detik / 3600.0),
                         dtype=float, count=n)
    xs = np.arange(len(ys)) / a.fs

    import csv as _csv
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["t_s", "ecg_mV"])
        w.writerows(zip(xs.tolist(), ys.tolist()))
    print(f"[DUMMY] preview tersimpan: {a.out} ({len(ys)} sampel)")

    if a.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=False)
        ax[0].plot(xs, ys, lw=0.8)
        ax[0].set_xlim(0, min(10, xs[-1]))
        ax[0].set_title("ECG dummy (10 s pertama)")
        ax[0].set_xlabel("s"); ax[0].set_ylabel("mV"); ax[0].grid(alpha=.3)
        m = xs <= min(120, xs[-1])
        ax[1].plot(xs[m], ys[m], lw=0.5)
        ax[1].set_title("Tampilan panjang (cek modulasi pernapasan)")
        ax[1].set_xlabel("s"); ax[1].grid(alpha=.3)
        fig.tight_layout(); plt.show()