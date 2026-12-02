"""
SINKRONISASI V8 – entry point baru dengan instrumentasi RM1.
Semua import diarahkan ke modul versi baru (sumber_shimmer_v2) dan proses
menyertakan statistik per‑sesi. Kode asli (sinkronisasi_v7.py) tidak diubah.
"""

import time
import argparse
import multiprocessing as mp
import os
import queue
import uuid
import json
from itertools import chain
from collections import deque
from datetime import datetime, timezone
import numpy as np
from pathlib import Path

# Import pipeline workers (unaltered)
from core.hr_pipeline import HRPipeline
from core.rr_pipeline import RRPipeline
from core.bp_pipeline import BPPipeline
# Use instrumented source module
from core.sumber_shimmer_v2 import buat_stream

STOP_FLAG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stop.flag")

CHUNK_SEC = 0.5            # raw ECG chunk duration (seconds)

DB_CONFIG = {
    "host": "localhost",
    "port": 27017,
    "db": "monitoring_tanda_vital",
    "collection": "tanda_vital_ts",
    "collection_raw": "ecg_raw_ts",
    "collection_metrics": "session_metrics",
}

# ---------------------------------------------------------------------------
# 1. ACQUISITION (MockAcquisitionProcess) – instrumented
# ---------------------------------------------------------------------------
class MockAcquisitionProcess(mp.Process):
    def __init__(self, fs, output_queues, results_queue, t0_shared,
                 t0_ready_event, wall_clock_anchor, realtime=False, port=None,
                 session_id=None, manager_dict=None, duration_sec=None):
        super().__init__()
        self.fs = fs
        self.output_queues = output_queues
        self.results_queue = results_queue
        self.t0_shared = t0_shared
        self.t0_ready_event = t0_ready_event
        self.wall_clock_anchor = wall_clock_anchor
        self.realtime = realtime
        self.port = port
        self.session_id = session_id
        self.manager_dict = manager_dict  # shared dict for final aggregation
        self.duration_sec = duration_sec  # None = unlimited; e.g. 600.0 for 10 min

    def run(self):
        # local statistics
        stats = {
            "samples_received": 0,
            "samples_timestamped": 0,
            "samples_distributed": 0,
            "worker_deliveries": 0,
            "chunks_sent": 0,
            "samples_in_chunks": 0,
            "acq_start_monotonic": None,
            "acq_end_monotonic": None,
            "stop_reason": None,
        }

        # pick source (real-time or replay)
        dummy = self.realtime and str(self.port).upper() == "DUMMY"
        source_mod = __import__("core.sumber_dummy" if dummy else ("core.sumber_shimmer_v2" if self.realtime else "core.sumber_dataset"), fromlist=[''])
        # forward selected COM port to the shimmer source (if realtime)
        if self.realtime:
            source_mod.PORT = self.port or source_mod.PORT
            it = iter(source_mod.buat_stream(port=self.port))
        else:
            it = iter(source_mod.buat_stream())
        # source_stats will be collected after the stream ends via source_mod.get_stats()

        first = next(it, None)        # menunggu sampai konek + sample pertama
        if first is None:
            print("[ACQ] no sample received, session aborted")
            self.t0_ready_event.set()
            for q in self.output_queues:
                q.put(None)
            stats["stop_reason"] = "no_sample"
            stats["session_id"] = self.session_id
            stats["source_mode"] = "dummy" if dummy else ("realtime" if self.realtime else "replay")
            stats["acq_fs"] = self.fs
            self.results_queue.put(("acq_stats", stats, self.session_id))
            return

        t0 = time.monotonic()         # T0 sekarang diset SETELAH data pertama datang
        self.t0_shared.value = t0
        self.wall_clock_anchor.value = time.time()
        self.t0_ready_event.set()

        stats["acq_start_monotonic"] = t0
        idx = 0
        chunk = []
        ts_chunk = None
        chunk_n = int(CHUNK_SEC * self.fs)
        start_idx_chunk = 0
        for val in chain([first], it):
            if os.path.exists(STOP_FLAG):      # permintaan stop dari dashboard
                stats["stop_reason"] = "stop_flag"
                break
            # auto-stop bila durasi yang diminta sudah tercapai
            if self.duration_sec is not None:
                elapsed = time.monotonic() - t0
                if elapsed >= self.duration_sec:
                    stats["stop_reason"] = "duration_reached"
                    print(f"[ACQ] Durasi {self.duration_sec:.0f}s tercapai "
                          f"(aktual {elapsed:.2f}s), menghentikan akuisisi.")
                    break
            t_terima = time.monotonic()        # waktu kedatangan asli
            ts = t0 + (idx / self.fs)          # timestamp nominal (tetap)
            if ts_chunk is None:
                ts_chunk = ts
                start_idx_chunk = idx
            # --- statistics update ---
            stats["samples_received"] += 1
            stats["samples_timestamped"] += 1
            stats["samples_distributed"] += 1
            # send to workers (ts, val, t_terima, session_idx)
            for q in self.output_queues:
                q.put((ts, float(val), t_terima, idx))
                stats["worker_deliveries"] += 1
            # build raw chunk
            chunk.append(float(val))
            if len(chunk) >= chunk_n:
                # raw chunk message augmented with start/end indices
                end_idx = idx  # current index inclusive
                self.results_queue.put(("raw", ts_chunk, chunk, start_idx_chunk, end_idx, self.session_id))
                stats["chunks_sent"] += 1
                stats["samples_in_chunks"] += len(chunk)
                chunk = []
                ts_chunk = None
            idx += 1
        # close generator iterator cleanly to trigger generator finally block
        if hasattr(it, "close"):
            try:
                it.close()
            except Exception as e:
                print(f"[ACQ] error closing source iterator: {e}")
        if stats["stop_reason"] is None:
            stats["stop_reason"] = "source_exhausted_or_disconnected"
        # handle remaining partial chunk
        if chunk:
            end_idx = idx - 1
            self.results_queue.put(("raw", ts_chunk, chunk, start_idx_chunk, end_idx, self.session_id))
            stats["chunks_sent"] += 1
            stats["samples_in_chunks"] += len(chunk)
        # finalisation
        stats["acq_end_monotonic"] = time.monotonic()
        stats["source_mode"] = "realtime" if self.realtime else "replay"
        stats["acq_fs"] = self.fs
        stats["duration_target_sec"] = self.duration_sec
        # collect source module statistics if available
        if not self.realtime:
            # replay mode: Bluetooth stats are not applicable
            source_stats = {
                "mode": "replay",
                "packets_received": "not_applicable",
                "samples_extracted": "not_applicable",
                "callback_errors": "not_applicable",
                "samples_yielded": "not_applicable",
                "t_first_sample_monotonic": "not_applicable",
                "t_last_sample_monotonic": "not_applicable",
                "note": "replay mode does not use Bluetooth; counters are not measured",
            }
        else:
            try:
                source_stats = source_mod.get_stats() if hasattr(source_mod, "get_stats") else {
                    "note": "source module has no get_stats()"
                }
            except Exception as e:
                print(f"[ACQ] unable to get source stats: {e}")
                source_stats = {"error": str(e), "status": "not_measured"}
        if self.realtime and isinstance(source_stats, dict) and "mode" not in source_stats:
            source_stats["mode"] = "realtime"
        # send source stats (optional)
        self.results_queue.put(("source_stats", source_stats, self.session_id))
        # send acquisition stats (no sentinel yet)
        self.results_queue.put(("acq_stats", stats, self.session_id))
        # sentinel for workers (DB writer will get sentinel later from orchestrator)
        for q in self.output_queues:
            q.put(None)
# ---------------------------------------------------------------------------
# 2. PIPELINE WORKER – wrapper adds counters, forwards session_id
# ---------------------------------------------------------------------------
class PipelineWorker(mp.Process):
    """Base class for HR/RR/BP workers.
    Handles buffering, windowing, timing, and result emission.
    Subclasses must define:
      - name (str)
      - window_sec (float)
      - process_interval_sec (float)
      - _make_pipeline(self) -> pipeline instance
      - _compute(self, pipeline, window_signal, ts_end) -> result dict or None
    """
    def __init__(self, input_queue, results_queue, fs, t0_shared, ready_event, session_id=None):
        super().__init__()
        self.input_queue = input_queue
        self.results_queue = results_queue
        self.fs = fs
        self.t0_shared = t0_shared
        self.ready_event = ready_event
        self.session_id = session_id
        self.stats = {
            "input_samples_received": 0,
            "compute_attempts": 0,
            "compute_success": 0,
            "compute_errors": 0,
            "compute_no_result": 0,
            "results_enqueued": 0,
        }

    def run(self):
        # Initialise pipeline
        pipeline = self._make_pipeline()
        # Signal ready for main orchestrator
        self.ready_event.set()
        buffer = deque()
        last_run = None
        while True:
            item = self.input_queue.get()
            if item is None:
                # send worker stats before exiting
                self.results_queue.put(("worker_stats", self.name, self.stats, self.session_id))
                break
            # item = (ts, val, t_terima, session_idx)
            ts, val, t_terima, session_idx = item
            self.stats["input_samples_received"] += 1
            buffer.append((ts, val))
            # drop old samples outside the sliding window
            cutoff = ts - self.window_sec
            while buffer and buffer[0][0] < cutoff:
                buffer.popleft()
            if last_run is None:
                last_run = ts
                continue
            if ts - last_run >= self.process_interval_sec and len(buffer) > 1:
                last_run = ts
                window_signal = np.array([v for _, v in buffer])
                self.stats["compute_attempts"] += 1
                try:
                    compute_start = time.monotonic()
                    result = self._compute(pipeline, window_signal, ts)
                    compute_end = time.monotonic()
                except Exception as e:
                    self.stats["compute_errors"] += 1
                    print(f"[{self.name.upper()}] compute error: {e}")
                    result = None
                if result is None:
                    self.stats["compute_no_result"] += 1
                    continue
                self.stats["compute_success"] += 1
                # attach timing and session info
                result["_t_compute_start"] = compute_start
                result["_t_compute_end"] = compute_end
                result["_ts_end"] = ts
                result["_t_terima"] = t_terima
                result["session_id"] = self.session_id
                result["session_idx_end"] = session_idx
                self.results_queue.put(("hasil", self.name, result))
                self.stats["results_enqueued"] += 1

# ---------------------------------------------------------------------------
# 2a. HR, RR, BP workers – inherit from PipelineWorker
# ---------------------------------------------------------------------------
class HRWorker(PipelineWorker):
    name = "hr"
    window_sec = 10
    process_interval_sec = 0.5
    def _make_pipeline(self):
        return HRPipeline(fs=self.fs)
    def _compute(self, pipeline, window_signal, ts_end):
        return pipeline.process(window_signal, timestamp=ts_end)

class RRWorker(PipelineWorker):
    name = "rr"
    window_sec = 60
    process_interval_sec = 60.0
    def _make_pipeline(self):
        return RRPipeline(fs=self.fs)
    def _compute(self, pipeline, window_signal, ts_end):
        return pipeline.process(window_signal, timestamp=ts_end)

class BPWorker(PipelineWorker):
    name = "bp"
    window_sec = 60
    process_interval_sec = 10.0
    def _make_pipeline(self):
        return BPPipeline(
            fs=self.fs,
            sbp_model_path="model/gpr_sbp_revisi2.pkl",
            dbp_model_path="model/gpr_dbp_revisi2.pkl",
            feature_order_path="model/features_order2.json",
        )
    def _compute(self, pipeline, window_signal, ts_end):
        if len(window_signal) < int(20 * self.fs):
            return None
        return pipeline.process(window_signal, timestamp=ts_end)


# ---------------------------------------------------------------------------
# 3. DB WRITER – aggregates raw ECG and vital results, produces db_stats
# ---------------------------------------------------------------------------
class DBWriterProcess(mp.Process):
    def __init__(self, results_queue, stats_queue, t0_shared,
                 wall_clock_anchor, fs, nama_pasien="uji_coba", session_id=None):
        super().__init__()
        self.results_queue = results_queue
        self.stats_queue = stats_queue
        self.t0_shared = t0_shared
        self.wall_clock_anchor = wall_clock_anchor
        self.fs = fs
        self.nama_pasien = nama_pasien
        self.session_id = session_id
        self.db = None  # will be created lazily

        # counters
        self.raw_stats = {
            "chunks_received": 0,
            "samples_received": 0,
            "chunks_inserted": 0,
            "chunks_failed": 0,
            "samples_verified": 0,
            "insert_errors_total": 0,      # total count (tidak dibatasi)
            "insert_errors_sample": [],    # hanya 20 contoh pertama
        }
        self.vital_stats = {
            "hr": {"received": 0, "insert_success": 0, "insert_failed": 0},
            "rr": {"received": 0, "insert_success": 0, "insert_failed": 0},
            "bp": {"received": 0, "insert_success": 0, "insert_failed": 0},
        }
        self.session_summaries = []
        self.raw_chunk_ranges = []   # list of (idx_start, idx_end) for integrity check

    def _get_db(self):
        if self.db is None:
            from pymongo import MongoClient
            client = MongoClient(DB_CONFIG["host"], DB_CONFIG["port"], serverSelectionTimeoutMS=2000)
            db = client[DB_CONFIG["db"]]
            # Ensure timeseries collections exist with proper schema
            for coll_name in (DB_CONFIG["collection"], DB_CONFIG["collection_raw"]):
                if coll_name not in db.list_collection_names():
                    try:
                        db.create_collection(coll_name, timeseries={
                            "timeField": "time", "metaField": "meta",
                            "granularity": "seconds"
                        })
                    except Exception:
                        pass
            self.coll_raw = db[DB_CONFIG["collection_raw"]]
            self.coll_vital = db[DB_CONFIG["collection"]]
            self.coll_metrics = db[DB_CONFIG["collection_metrics"]]
            self.db = db
        return self.db

    def _check_integrity(self):
        """Verify sample index continuity across received raw ECG chunks."""
        if not self.raw_chunk_ranges:
            return {
                "status": "not_applicable",
                "reason": "no_chunks_received",
            }
        sorted_ranges = sorted(self.raw_chunk_ranges, key=lambda x: x[0])
        gaps = []
        duplicates = []
        expected_next = None
        for (start, end) in sorted_ranges:
            if expected_next is not None:
                if start > expected_next:
                    gaps.append({
                        "from_idx": expected_next,
                        "to_idx": start - 1,
                        "count": start - expected_next,
                    })
                elif start < expected_next:
                    duplicates.append({
                        "at_idx": start,
                        "overlap_to": min(end, expected_next - 1),
                    })
            # always advance expected_next to cover the current chunk end
            expected_next = max(expected_next or 0, end + 1)
        return {
            "status": "verified",
            "chunks_checked": len(sorted_ranges),
            "first_idx": sorted_ranges[0][0],
            "last_idx": sorted_ranges[-1][1],
            "total_span": sorted_ranges[-1][1] - sorted_ranges[0][0] + 1,
            "gaps_found": len(gaps),
            "total_gap_samples": sum(g["count"] for g in gaps),
            "duplicate_chunk_starts": len(duplicates),
            "gap_details": gaps[:20],   # cap at first 20 to avoid huge docs
        }

    def run(self):
        while True:
            msg = self.results_queue.get()
            if msg is None:
                break
            tag = msg[0]
            if tag == "raw":
                _, ts_start, values, idx_start, idx_end, session_id = msg
                self.raw_stats["chunks_received"] += 1
                self.raw_stats["samples_received"] += len(values)
                self.raw_chunk_ranges.append((idx_start, idx_end))  # for integrity check
                try:
                    t0 = self.t0_shared.value
                    t_wall = datetime.fromtimestamp(
                        self.wall_clock_anchor.value + (ts_start - t0),
                        tz=timezone.utc
                    )
                    doc = {
                        "time": t_wall,
                        "meta": {"modul": "ecg_raw", "pasien": self.nama_pasien, "session_id": session_id},
                        "session_id": session_id,
                        "t0": t0,
                        "ts_start": ts_start,
                        "values": values,
                        "n": len(values),
                        "fs": self.fs,
                        "idx_start": idx_start,
                        "idx_end": idx_end,
                    }
                    self._get_db()
                    self.coll_raw.insert_one(doc)
                    self.raw_stats["chunks_inserted"] += 1
                    self.raw_stats["samples_verified"] += len(values)
                except Exception as e:
                    self.raw_stats["chunks_failed"] += 1
                    self.raw_stats["insert_errors_total"] += 1
                    if len(self.raw_stats["insert_errors_sample"]) < 20:
                        self.raw_stats["insert_errors_sample"].append(str(e))
            elif tag == "hasil":
                _, worker_name, result = msg
                self.vital_stats[worker_name]["received"] += 1
                try:
                    t0 = self.t0_shared.value
                    ts_end = result["_ts_end"]
                    t_selesai = result.get("_t_compute_end") or time.monotonic()
                    t_compute_start = result.get("_t_compute_start", t_selesai)
                    t_wall = datetime.fromtimestamp(
                        self.wall_clock_anchor.value + (ts_end - t0),
                        tz=timezone.utc
                    )
                    sess_id_res = result.get("session_id", self.session_id)
                    doc = {
                        "time": t_wall,
                        "meta": {"modul": worker_name, "pasien": self.nama_pasien, "session_id": sess_id_res},
                        "session_id": sess_id_res,
                        "t0": t0,
                        "ts_end": ts_end,
                        "t_rel_sec": ts_end - t0,
                        "t_selesai": t_selesai,
                        "compute_ms": (t_selesai - t_compute_start) * 1000.0,
                        "unit": result.get("unit"),
                        "session_idx_end": result.get("session_idx_end"),
                    }
                    if result.get("_t_terima") is not None:
                        doc["t_terima"] = result["_t_terima"]
                        doc["sync_delay_ms"] = (t_selesai - result["_t_terima"]) * 1000.0
                    if worker_name == "bp":
                        doc["value"] = {"sbp": result.get("sbp"), "dbp": result.get("dbp")}
                    elif worker_name == "rr":
                        doc["value"] = {"rr": result.get("value"), "status": result.get("status")}
                    else:
                        doc["value"] = {"hr": result.get("value")}

                    self._get_db()
                    self.coll_vital.insert_one(doc)
                    self.vital_stats[worker_name]["insert_success"] += 1
                except Exception as e:
                    self.vital_stats[worker_name]["insert_failed"] += 1
                    self.raw_stats["insert_errors_total"] += 1
                    if len(self.raw_stats["insert_errors_sample"]) < 20:
                        self.raw_stats["insert_errors_sample"].append(f"{worker_name}: {e}")
            elif tag == "acq_stats":
                _, acq_stats, session_id = msg
                acq_stats["session_id"] = session_id
                if self.session_id is None:
                    self.session_id = session_id
                self.session_summaries.append({"type": "acquisition", "data": acq_stats})
            elif tag == "source_stats":
                _, source_stats, session_id = msg
                self.session_summaries.append({"type": "source", "data": source_stats})
            elif tag == "worker_stats":
                _, worker_name, wstats, session_id = msg
                wstats["session_id"] = session_id
                self.session_summaries.append({"type": "worker", "worker": worker_name, "data": wstats})
        # after loop: run integrity check, and query readback verification from DB
        sid = self.session_id or "unknown"
        integrity = self._check_integrity()

        db_readback = {
            "status": "not_connected",
            "raw_samples": 0,
            "raw_chunks": 0,
            "vital_counts": {"hr": 0, "rr": 0, "bp": 0},
            "verified_against_db": False,
        }
        if self.db is not None:
            try:
                t0_val = self.t0_shared.value
                match_raw = {"$or": [
                    {"meta.session_id": sid},
                    {"session_id": sid},
                    {"t0": t0_val}
                ]}
                agg = list(self.coll_raw.aggregate([
                    {"$match": match_raw},
                    {"$group": {"_id": None, "n": {"$sum": "$n"}, "chunks": {"$sum": 1}}}
                ]))
                if agg:
                    db_readback["raw_samples"] = agg[0].get("n", 0)
                    db_readback["raw_chunks"] = agg[0].get("chunks", 0)
                for m_name in ("hr", "rr", "bp"):
                    db_readback["vital_counts"][m_name] = self.coll_vital.count_documents({
                        "$and": [
                            {"meta.modul": m_name},
                            {"$or": [
                                {"meta.session_id": sid},
                                {"session_id": sid},
                                {"t0": t0_val}
                            ]}
                        ]
                    })
                db_readback["status"] = "verified"
                db_readback["verified_against_db"] = True
            except Exception as e:
                db_readback["status"] = "error"
                db_readback["error"] = str(e)

        final = {
            "session_id": sid,
            "raw": self.raw_stats,
            "vital": self.vital_stats,
            "db_readback": db_readback,
            "integrity_check": integrity,
            "acquisition_stats": [s for s in self.session_summaries if s["type"] == "acquisition"],
            "source_stats": [s for s in self.session_summaries if s["type"] == "source"],
            "worker_stats": [s for s in self.session_summaries if s["type"] == "worker"],
            "t0": self.t0_shared.value,
            "wall_clock_anchor": self.wall_clock_anchor.value,
        }
        # try insert into metrics collection, fallback to JSON file
        insert_ok = False
        try:
            self._get_db()
            self.coll_metrics.insert_one(final)
            final.pop("_id", None)   # strip ObjectId so final is JSON-serializable
            insert_ok = True
        except Exception as e:
            print(f"[DB] session_metrics insert failed: {e}, writing to fallback JSON")
            metrics_dir = Path(__file__).parent / "metrics"
            metrics_dir.mkdir(exist_ok=True)
            out_path = metrics_dir / f"session_{sid}.json"
            out_path.write_text(json.dumps(final, indent=2, default=str), encoding="utf-8")
            print(f"[DB] fallback metrics saved to {out_path}")
        final["_metrics_insert_ok"] = insert_ok
        # push to stats_queue for orchestrator logging (safe to json.dumps)
        self.stats_queue.put(final)

# ---------------------------------------------------------------------------
# 4. ORCHESTRATOR – builds processes, aggregates final summary
# ---------------------------------------------------------------------------
def main():
    if os.path.exists(STOP_FLAG):
        try:
            os.remove(STOP_FLAG)
        except Exception:
            pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--port",   type=str,   default=None,  help="COM port for Shimmer3")
    parser.add_argument("--pasien", type=str,   default="uji_coba")
    parser.add_argument("--replay", action="store_true", help="use dataset source")
    parser.add_argument("--durasi", type=float, default=None,
                        help="Durasi sesi dalam detik, misal 600 untuk 10 menit. "
                             "Default: tidak ada batas (stop manual)")
    parser.add_argument("--session-id", type=str, default=None,
                        help="Session ID (UUID), jika tidak diisi akan digenerate baru")
    args = parser.parse_args()

    realtime = not args.replay
    session_id = args.session_id if args.session_id else str(uuid.uuid4())
    dur_label = f"{args.durasi:.0f}s ({args.durasi/60:.1f} menit)" if args.durasi else "tidak terbatas (stop manual)"
    print(f"[ORCH] Session ID : {session_id}")
    mode_label = "dummy ECG (uji RM2)" if str(args.port).upper() == "DUMMY" else ("realtime Shimmer3" if realtime else "replay dataset")
    print(f"[ORCH] Mode       : {mode_label}")
    print(f"[ORCH] Durasi target: {dur_label}")

    manager = mp.Manager()
    stats_queue = manager.Queue()
    results_queue = manager.Queue()
    t0_shared = manager.Value('d', 0.0)
    wall_clock_anchor = manager.Value('d', 0.0)
    ready_events = [mp.Event() for _ in range(4)]

    # queues for workers
    q_hr = mp.Queue()
    q_rr = mp.Queue()
    q_bp = mp.Queue()
    output_queues = [q_hr, q_rr, q_bp]

    # acquisition
    acq = MockAcquisitionProcess(
        fs=128,
        output_queues=output_queues,
        results_queue=results_queue,
        t0_shared=t0_shared,
        t0_ready_event=ready_events[0],
        wall_clock_anchor=wall_clock_anchor,
        realtime=realtime,
        port=args.port,
        session_id=session_id,
        manager_dict=None,
        duration_sec=args.durasi,    # None = no auto-stop; float = stop after N seconds
    )
    # workers
    hr_worker = HRWorker(q_hr, results_queue, fs=128, t0_shared=t0_shared, ready_event=ready_events[1], session_id=session_id)
    rr_worker = RRWorker(q_rr, results_queue, fs=128, t0_shared=t0_shared, ready_event=ready_events[2], session_id=session_id)
    bp_worker = BPWorker(q_bp, results_queue, fs=128, t0_shared=t0_shared, ready_event=ready_events[3], session_id=session_id)
    # DB writer
    db_writer = DBWriterProcess(results_queue, stats_queue, t0_shared, wall_clock_anchor, fs=128, nama_pasien=args.pasien, session_id=session_id)

    # start all
    for p in (acq, hr_worker, rr_worker, bp_worker, db_writer):
        p.start()

    # Proper shutdown sequence:
    # 1. Wait for acquisition to finish (it sends sentinels to workers when done)
    acq.join()
    print("[ORCH] Acquisition finished.")
    # 2. Wait for all workers to finish (they send worker_stats to results_queue then exit)
    hr_worker.join()
    rr_worker.join()
    bp_worker.join()
    print("[ORCH] All workers finished.")
    # 3. Now send exactly ONE sentinel to DB writer so it knows all results are in
    results_queue.put(None)
    # 4. Wait for DB writer to push final metrics and exit
    try:
        final_metrics = stats_queue.get(timeout=35)
    except Exception as e:
        print(f"[ORCH] Warning: stats_queue.get timed out or failed: {e}")
        final_metrics = {"error": f"stats_queue_timeout: {e}"}
    db_writer.join(timeout=10)
    print("[ORCH] Session finished, metrics collected.")
    print(json.dumps(final_metrics, indent=2, default=str))

if __name__ == "__main__":
    main()
