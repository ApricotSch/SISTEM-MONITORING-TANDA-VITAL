"""
SUMBER DATA MODE REPLAY: baca rekaman ECG dari part_1.mat (atau dummy kalau
file tidak ada). Pacing diatur di sini sehingga dari luar perilakunya sama
seperti aliran real-time: yield satu sample per iterasi.
"""
import os
import time
import numpy as np
from scipy.io import loadmat

FS = 125                 # sampling rate Shimmer3 (versi kode kating)
RECORD_INDEX = 0         # 0-999 di part_1.mat
CHANNEL_ECG = 2          # channel index 2 = ECG (catatan kode kating)
SPEED_FACTOR = 1.0       # 1.0 = real-time; >1 = dipercepat untuk testing
DURATION_SEC = None      # None = seluruh record; atau isi jumlah detik

def _muat_sinyal():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'part_1.mat')
    
    if os.path.exists(file_path):
        # Gunakan file_path yang sudah absolut, bukan string literal
        mat = loadmat(file_path)
        sig = np.asarray(mat["p"][0][RECORD_INDEX][CHANNEL_ECG], dtype=float).ravel()
    else:
        print(f"⚠️ File {file_path} tidak ditemukan, menggunakan sinyal dummy")
        t = np.arange(0, 300, 1 / FS)
        sig = 0.6 * np.sin(2 * np.pi * 1.2 * t) + 0.05 * np.random.randn(len(t))
    
    if DURATION_SEC is not None:
        sig = sig[: int(DURATION_SEC * FS)]
    
    return sig

def buat_stream():
    sig = _muat_sinyal()
    delay = (1.0 / FS) / SPEED_FACTOR
    for val in sig:
        yield float(val)
        time.sleep(delay)