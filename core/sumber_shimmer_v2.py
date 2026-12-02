"""
Instrumented Shimmer source (v2).
Adds per-session statistics:
- packets_received     : paket yang diterima dari device Shimmer3
- samples_extracted    : sampel ECG berhasil dikonversi dari paket
- callback_errors      : error dalam callback atau konversi ADC
- samples_yielded      : sampel yang benar-benar dikeluarkan generator (dihitung di stream())
- t_first_sample_monotonic : monotonic clock saat sampel pertama di-yield
- t_last_sample_monotonic  : monotonic clock saat sampel terakhir di-yield
"""

import queue
import time
import threading
import serial
from pyshimmer import ShimmerBluetooth, DEFAULT_BAUDRATE, DataPacket, EChannelType

FS = 128
PORT = "COM3"

# module-level stats (reset on each import/process start)
_stats = {
    "packets_received": 0,
    "samples_extracted": 0,       # counted in _handle_packet
    "packets_without_ecg": 0,
    "callback_errors": 0,
    "samples_yielded": 0,          # counted in stream() — NOT in _handle_packet
    "queue_residual": 0,
    "t_first_sample_monotonic": None,
    "t_last_sample_monotonic": None,
}

class _ShimmerSource:
    def __init__(self, port=None, baudrate=DEFAULT_BAUDRATE):
        global _stats
        _stats.update({
            "packets_received": 0,
            "samples_extracted": 0,
            "packets_without_ecg": 0,
            "callback_errors": 0,
            "samples_yielded": 0,
            "queue_residual": 0,
            "t_first_sample_monotonic": None,
            "t_last_sample_monotonic": None,
        })
        self.q = queue.Queue()               # unbounded, safe for 128/s
        self._stop = threading.Event()
        self._thread = None
        self._dev = None
        self._conn = None
        self.port = port or PORT
        self.baudrate = baudrate

    @staticmethod
    def adc_to_milivolts(adc, gain=6, offset=0, vref=2.42, adc_bits=24):
        sens = (vref * 1000) / (2 ** (adc_bits - 1) - 1)
        return ((adc - offset) * sens) / gain

    def _handle_packet(self, pkt: DataPacket):
        # count packet regardless of content
        _stats["packets_received"] += 1
        try:
            if EChannelType.EXG_ADS1292R_1_CH1_24BIT in pkt._values:
                val = pkt[EChannelType.EXG_ADS1292R_1_CH1_24BIT]
                vals = val if isinstance(val, (list, tuple)) else [val]
                for v in vals:
                    self.q.put(float(self.adc_to_milivolts(v)))
                    _stats["samples_extracted"] += 1
                    # samples_yielded is NOT incremented here; see stream()
            else:
                _stats["packets_without_ecg"] += 1
        except Exception as e:
            print(f"[Shimmer] packet error: {e}")
            _stats["callback_errors"] += 1

    def _run(self):
        try:
            self._conn = serial.Serial(self.port, self.baudrate, rtscts=False, dsrdtr=False)
            self._dev = ShimmerBluetooth(self._conn)
            self._dev.initialize()
            print(f"[Shimmer] terhubung: {self._dev.get_device_name()}")
            self._dev.add_stream_callback(self._handle_packet)
            self._dev.start_streaming()
            while not self._stop.is_set():
                self._stop.wait(0.05)
            self._dev.stop_streaming()
            self._dev.shutdown()
            self._conn.close()
        except Exception as e:
            print(f"[Shimmer] error koneksi: {e}")
            _stats["callback_errors"] += 1
            self._stop.set()

    def stream(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        last = time.monotonic()
        limit = 20            # tolerance for initial connection (s)
        try:
            while not self._stop.is_set():
                try:
                    val = self.q.get(timeout=1.0)
                    t_now = time.monotonic()
                    # track timing and count yielded samples here (separable from extracted)
                    if _stats["t_first_sample_monotonic"] is None:
                        _stats["t_first_sample_monotonic"] = t_now
                    _stats["t_last_sample_monotonic"] = t_now
                    _stats["samples_yielded"] += 1
                    last = t_now
                    limit = 5     # after first data, >5 s idle stops
                    yield val
                except queue.Empty:
                    if time.monotonic() - last > limit:
                        print(f"[Shimmer] no data for {limit} s, ending session")
                        break
            # drain remaining samples in queue so nothing is lost upon stop
            while not self.q.empty():
                try:
                    val = self.q.get_nowait()
                    t_now = time.monotonic()
                    if _stats["t_first_sample_monotonic"] is None:
                        _stats["t_first_sample_monotonic"] = t_now
                    _stats["t_last_sample_monotonic"] = t_now
                    _stats["samples_yielded"] += 1
                    yield val
                except queue.Empty:
                    break
        finally:
            self._stop.set()
            _stats["queue_residual"] = self.q.qsize()
            self._thread.join(timeout=3)

    def stop(self):
        self._stop.set()

def buat_stream(port=None):
    """Yield raw ECG samples (mV) from the Shimmer device.
    After the generator is exhausted the module-level ``_stats`` dict contains
    the per-session counters.
    """
    yield from _ShimmerSource(port=port).stream()

def get_stats():
    """Return a copy of the current statistics dictionary.
    Called after the stream has finished.
    """
    res = dict(_stats)
    res["mode"] = "realtime"
    return res
