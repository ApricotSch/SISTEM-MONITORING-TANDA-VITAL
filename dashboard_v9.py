"""
Dashboard V9 - tampilan klinis (untuk dokter), ringan.

Dua mode:
  LIVE   : ECG 10 detik terakhir bergulir + kartu HR/RR/BP terbaru.
           Hanya aktif jika sesi sedang direkam DAN "Follow LIVE" dicentang.
  REVIEW : seluruh sinyal sesi bisa dilihat. Strip ringkasan (overview) di bawah
           menampilkan seluruh sesi; jendela 10/30/60 detik digeser dengan slider,
           tombol < >, atau klik pada strip ringkasan. Tidak ada timer yang jalan.

Semua keperluan RM (rasio, statistik, tabel) ada di script terpisah, bukan di sini.
"""
import atexit
import csv
import io
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import plotly.graph_objects as go
import serial.tools.list_ports
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots
from pymongo import MongoClient
from scipy.signal import butter, sosfilt, sosfilt_zi

# ============================ konfigurasi ============================
DB_CONFIG = {
    "host": "localhost",
    "port": 27017,
    "db": "monitoring_tanda_vital",
    "collection": "tanda_vital_ts",
    "collection_raw": "ecg_raw_ts",
}
WIB = ZoneInfo("Asia/Jakarta")
FS = 128
CHUNK_SEC = 0.5
LIVE_WINDOW_SEC = 10          # lebar jendela ECG saat LIVE
LIVE_WARMUP_SEC = 2           # data tambahan di kiri jendela hanya untuk pemanasan filter
LIVE_FRESH_SEC = 15.0         # sesi non-dashboard dianggap aktif bila data masuk < 15 s lalu
WIN_CHOICES = [10, 30, 60]    # pilihan lebar jendela REVIEW (detik)
OVERVIEW_BUCKETS = 1500       # titik maksimum pada strip ringkasan
TREND_LIVE_SEC = 1800         # tren saat LIVE hanya menampilkan 30 menit terakhir
TREND_MAX_POINTS = 1500
SHOW_BENCHMARK = os.environ.get("SHOW_BENCHMARK") == "1"   # sembunyikan pasien "Benchmark_*"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STOP_FLAG = os.path.join(BASE_DIR, "stop.flag")
PIPELINE_SCRIPT = "sinkronisasi_v8.py"

client = MongoClient(DB_CONFIG["host"], DB_CONFIG["port"], tz_aware=True)
coll = client[DB_CONFIG["db"]][DB_CONFIG["collection"]]
coll_raw = client[DB_CONFIG["db"]][DB_CONFIG["collection_raw"]]

PROC: dict[str, Any] = {"proc": None, "log": None, "pasien": None,
                        "launched_at": None, "stopping": False, "last_rc": None}
STATE: dict[str, Any] = {"slider_key": None, "slider_live": False}
LIVE: dict[str, Any] = {"t0": None, "last_ts": -1.0, "zi": None}
LIVE_LOCK = threading.Lock()      # build ulang & append ECG live tidak boleh saling menimpa
_LABEL: dict[tuple, str] = {}
_OVERVIEW_CACHE: dict[tuple, Any] = {}


# ============================ kontrol pipeline ============================
def proc_alive():
    p = PROC.get("proc")
    return p is not None and p.poll() is None


def _close_log():
    if PROC.get("log"):
        try:
            PROC["log"].close()
        except Exception:
            pass
        PROC["log"] = None


def _kill(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                       capture_output=True)
    else:
        p.kill()


def launch_pipeline(port, durasi_sec, nama_pasien):
    if os.path.exists(STOP_FLAG):
        os.remove(STOP_FLAG)                       # sisa stop sesi sebelumnya
    PROC.update(stopping=False, pasien=nama_pasien, last_rc=None,
                launched_at=datetime.now(timezone.utc))
    cmd = [sys.executable, "-u", os.path.join(BASE_DIR, PIPELINE_SCRIPT)]
    cmd += ["--replay"] if port == "REPLAY" else ["--port", port]
    if durasi_sec is not None:
        cmd += ["--durasi", str(durasi_sec)]
    cmd += ["--pasien", nama_pasien, "--session-id", str(uuid.uuid4())]
    log = open(os.path.join(BASE_DIR, f"pipeline_{int(time.time())}.log"), "w", encoding="utf-8")
    log.write(f"CMD: {cmd}\n")
    log.flush()
    PROC["log"] = log
    PROC["proc"] = subprocess.Popen(cmd, cwd=BASE_DIR, stdout=log, stderr=log,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def stop_pipeline(timeout=30):
    PROC["stopping"] = True
    p = PROC.get("proc")
    if p is not None and p.poll() is None:
        open(STOP_FLAG, "w").close()               # minta berhenti dengan sopan
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill(p)
    _close_log()
    PROC["proc"] = None
    PROC["stopping"] = False


atexit.register(stop_pipeline)


# ============================ helper data ============================
def _aware(dt):
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def mmss(sec):
    sec = int(max(0, sec))
    return f"{sec // 60:02d}:{sec % 60:02d}"


_SOS = None
def bandpass(y, zi=None):
    """Filter tampilan 0.5-40 Hz (hanya untuk display, data mentah tetap utuh)."""
    global _SOS
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y, zi
    if _SOS is None:
        _SOS = np.vstack([butter(2, 0.5, btype="highpass", fs=FS, output="sos"),
                          butter(2, 40.0, btype="lowpass", fs=FS, output="sos")])
    if zi is None:
        zi = sosfilt_zi(_SOS) * y[0]               # hindari transient di awal jendela
    yf, zo = sosfilt(_SOS, y, zi=zi)
    return yf, zo


def latest_status():
    """Satu query ringan per detik: sesi terakhir yang masuk & apakah masih aktif."""
    d = coll_raw.find_one(sort=[("time", -1)], projection={"t0": 1, "time": 1, "meta.pasien": 1})
    if not d:
        return {"t0": None, "pasien": None, "active": False}
    now = datetime.now(timezone.utc)
    t_doc = _aware(d["time"])
    launched = PROC.get("launched_at")
    if proc_alive() and launched and t_doc >= launched - timedelta(seconds=2):
        active = True                               # dokumen milik sesi yang diluncurkan dashboard
    else:
        gen = getattr(d.get("_id"), "generation_time", None)   # waktu INSERT sebenarnya
        if gen is not None:
            active = (now - _aware(gen)).total_seconds() < LIVE_FRESH_SEC
        else:
            active = (now - t_doc).total_seconds() < 30
    return {"t0": float(d["t0"]), "pasien": (d.get("meta") or {}).get("pasien"), "active": bool(active)}


def durasi_sesi(pasien, t0):
    d = coll_raw.find_one({"meta.pasien": pasien, "t0": t0}, sort=[("ts_start", -1)],
                          projection={"ts_start": 1, "n": 1})
    if not d:
        return 0.0
    return float(d["ts_start"] - t0) + d.get("n", int(CHUNK_SEC * FS)) / FS


def flatten_ecg(docs, t0):
    if not docs:
        return np.array([]), np.array([])
    xs = np.concatenate([(d["ts_start"] - t0) + np.arange(len(d["values"])) / d.get("fs", FS)
                         for d in docs])
    ys = np.concatenate([np.asarray(d["values"], dtype=float) for d in docs])
    return xs, ys


def ambil_chunks(pasien, t0, a, b):
    q = {"meta.pasien": pasien, "t0": t0,
         "ts_start": {"$gte": t0 + a - CHUNK_SEC, "$lte": t0 + b}}
    return list(coll_raw.find(q, projection={"ts_start": 1, "values": 1, "fs": 1}).sort("ts_start", 1))


def overview_data(pasien, t0):
    """Ringkasan seluruh sesi: min/max per chunk (dihitung di MongoDB), lalu digabung ke <= N bucket."""
    q = {"meta.pasien": pasien, "t0": t0}
    try:
        rows = list(coll_raw.aggregate([
            {"$match": q},
            {"$project": {"_id": 0, "s": "$ts_start",
                          "mn": {"$min": "$values"}, "mx": {"$max": "$values"}}},
        ], allowDiskUse=True))
    except Exception:                               # cadangan: hitung di Python
        rows = [{"s": d["ts_start"], "mn": min(d["values"]), "mx": max(d["values"])}
                for d in coll_raw.find(q, projection={"ts_start": 1, "values": 1})]
    rows = [r for r in rows if r.get("mn") is not None]
    rows.sort(key=lambda r: r["s"])
    if not rows:
        return np.array([]), np.array([]), np.array([])
    s = np.array([r["s"] for r in rows]) - t0
    mn = np.array([r["mn"] for r in rows], dtype=float)
    mx = np.array([r["mx"] for r in rows], dtype=float)
    k = int(np.ceil(len(s) / OVERVIEW_BUCKETS))
    if k > 1:
        n = (len(s) // k) * k
        s2, mn2, mx2 = s[:n:k], mn[:n].reshape(-1, k).min(axis=1), mx[:n].reshape(-1, k).max(axis=1)
        s, mn, mx = s2, mn2, mx2
    return s, mn, mx


def warna_hr(v):
    return "#4CAF50" if 60 <= v <= 100 else "#FB8C00"


def warna_rr(s):
    return {"Normal": "#4CAF50", "Slow": "#FB8C00", "Fast": "#FB8C00"}.get(s, "#9e9e9e")


def warna_bp(s, d):
    if s < 90 or d < 60:
        return "#1e88e5"
    if s >= 140 or d >= 90:
        return "#e53935"
    return "#4CAF50"


def _last(pasien, t0, modul, kunci, t_cut):
    q = {"meta.pasien": pasien, "meta.modul": modul, "t0": t0, f"value.{kunci}": {"$ne": None}}
    if t_cut is not None:
        q["t_rel_sec"] = {"$lte": t_cut}
    return coll.find_one(q, sort=[("t_rel_sec", -1)])


def kartu(pasien, t0, t_cut=None):
    hr = _last(pasien, t0, "hr", "hr", t_cut)
    rr = _last(pasien, t0, "rr", "rr", t_cut)
    bp = _last(pasien, t0, "bp", "sbp", t_cut)
    hr_val = f"{hr['value']['hr']:.0f}" if hr else "--"
    hr_sty = {"color": warna_hr(hr["value"]["hr"])} if hr else {}
    rr_val = f"{rr['value']['rr']}" if rr else "--"
    rr_sty = {"color": warna_rr(rr["value"].get("status"))} if rr else {}
    rr_txt = f"breaths/min · {rr['value'].get('status', '-')}" if rr else "breaths/min"
    bp_val = f"{bp['value']['sbp']:.0f}/{bp['value']['dbp']:.0f}" if bp else "--/--"
    bp_sty = {"color": warna_bp(bp["value"]["sbp"], bp["value"]["dbp"])} if bp else {}
    return hr_val, hr_sty, rr_val, rr_sty, rr_txt, bp_val, bp_sty


def ambil_seri(pasien, t0, modul, kunci, t_min=None):
    q = {"meta.pasien": pasien, "meta.modul": modul, "t0": t0, f"value.{kunci}": {"$ne": None}}
    if t_min is not None:
        q["t_rel_sec"] = {"$gte": t_min}
    docs = list(coll.find(q, projection={"t_rel_sec": 1, "value": 1}).sort("t_rel_sec", 1))
    return [d["t_rel_sec"] for d in docs], [d["value"] for d in docs]


def blok_mean(x, y, n=TREND_MAX_POINTS):
    """Ringkas deret panjang ke <= n titik (rata-rata per blok) agar tren tetap ringan."""
    if len(x) <= n:
        return x, y
    k = int(np.ceil(len(x) / n))
    m = (len(x) // k) * k
    xs = np.asarray(x[:m], dtype=float).reshape(-1, k).mean(axis=1)
    ys = np.asarray(y[:m], dtype=float).reshape(-1, k).mean(axis=1)
    return xs.tolist(), ys.tolist()


# ============================ figure ============================
_AX = dict(gridcolor="#17301b", zerolinecolor="#17301b", color="#9e9e9e")


def figur_ecg(uirev="ecg", gl=True):
    # LIVE memakai go.Scatter + list Python biasa: Plotly.extendTraces TIDAK bisa menambah data
    # ke trace yang x/y-nya berupa array numpy (diserialisasi sebagai bdata) -> grafik berhenti.
    trace = go.Scattergl if gl else go.Scatter
    fig = go.Figure(trace(x=[], y=[], mode="lines", line=dict(color="#00e676", width=1.4)))
    fig.update_layout(
        plot_bgcolor="#000000", paper_bgcolor="#000000", height=400, uirevision=uirev,
        margin=dict(l=50, r=15, t=15, b=40), showlegend=False, font=dict(size=14),
        xaxis=dict(title="Time (s)", tickfont=dict(size=13), **_AX),
        yaxis=dict(title="mV", tickfont=dict(size=13), **_AX),
    )
    return fig


def figur_overview(s=None, mn=None, mx=None, start=0, width=30):
    fig = go.Figure()
    if s is not None and len(s):
        fig.add_trace(go.Scattergl(x=s, y=mx, mode="lines", hoverinfo="none",
                                   line=dict(color="#00e676", width=1)))
        fig.add_trace(go.Scattergl(x=s, y=mn, mode="lines", hoverinfo="none",
                                   line=dict(color="#00e676", width=1),
                                   fill="tonexty", fillcolor="rgba(0,230,118,0.28)"))
        lo, hi = float(np.percentile(mn, 0.5)), float(np.percentile(mx, 99.5))
        pad = max((hi - lo) * 0.2, 0.05)
        yr = [lo - pad, hi + pad]
    else:
        yr = None
    fig.update_layout(
        plot_bgcolor="#000000", paper_bgcolor="#000000", height=130, showlegend=False,
        margin=dict(l=50, r=15, t=6, b=30), hovermode="x", dragmode=False,
        xaxis=dict(title=None, tickfont=dict(size=12), **_AX),
        yaxis=dict(range=yr, showticklabels=False, **_AX),
        shapes=[cursor_shape(start, width)],
    )
    return fig


def cursor_shape(start, width):
    return dict(type="rect", xref="x", yref="paper", x0=start, x1=start + width, y0=0, y1=1,
                fillcolor="rgba(79,195,247,0.20)", line=dict(color="#4fc3f7", width=1))


def figur_tren():
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("Heart Rate (bpm)", "Respiratory Rate (breaths/min)",
                                        "Blood Pressure (mmHg)"))
    for row, color in [(1, "#e53935"), (2, "#40c4ff"), (3, "#b388ff"), (3, "#69f0ae")]:
        fig.add_trace(go.Scatter(x=[], y=[], mode="lines+markers" if row > 1 else "lines",
                                 line=dict(color=color)), row=row, col=1)
    fig.update_layout(height=640, margin=dict(l=50, r=20, t=55, b=45), showlegend=False,
                      plot_bgcolor="#0b0b0b", paper_bgcolor="#000000", font=dict(size=14))
    fig.update_xaxes(title_text="seconds since start", row=3, col=1, gridcolor="#1c1c1c",
                     zerolinecolor="#1c1c1c", color="#9e9e9e")
    fig.update_yaxes(gridcolor="#1c1c1c", zerolinecolor="#1c1c1c", color="#9e9e9e")
    fig.update_annotations(font=dict(color="#bdbdbd", size=16))
    return fig


# ============================ layout ============================
app = Dash(__name__, update_title=None)
app.title = "Patient Vital Sign Monitor"

app.layout = html.Div([
    html.H1("Patient Vital Sign Monitor Using Single Channel ECG", id="judul"),
    html.Div([
        html.Div([html.Label("Patient"), dcc.Dropdown(id="pilih-pasien", clearable=False)], className="filter"),
        html.Div([html.Label("Session"), dcc.Dropdown(id="pilih-sesi", clearable=False)], className="filter"),
    ], className="row-filters"),
    html.Div([
        html.Div([
            dcc.Dropdown(id="pilih-port", clearable=False, className="port-dd"),
            html.Button("🔄", id="btn-refresh-port", className="ctrl-btn", title="Refresh COM port list"),
            html.Button("▶ Start", id="btn-start", className="ctrl-btn ctrl-ok"),
            html.Button("⏹ Stop", id="btn-stop", className="ctrl-btn ctrl-stop", disabled=True),
            html.Span("👤 Pasien:", className="lbl"),
            dcc.Input(id="input-pasien", type="text", value="pasien_1", placeholder="Nama Pasien",
                      className="in-box", style={"width": "110px"}),
            html.Span("⏱ Auto-stop:", className="lbl", title="Durasi auto-stop dalam detik (600 = 10 menit)"),
            dcc.Input(id="input-durasi", type="number", value=600, min=10, step=10,
                      className="in-box", style={"width": "70px"}),
            html.Span("s", className="lbl"),
            html.Span("● IDLE", id="badge-status", className="badge", style={"color": "#9e9e9e"}),
        ], className="ctrl-cluster"),
        html.Div([
            html.Button("⬇ Vitals CSV", id="btn-exp-vitals", className="ctrl-btn"),
            html.Button("⬇ Raw ECG CSV", id="btn-exp-raw", className="ctrl-btn"),
            html.Button("📈 Trend", id="btn-tren", className="ctrl-btn"),
            dcc.Checklist(id="follow-live", options=[{"label": " Follow LIVE", "value": "f"}],
                          value=["f"], className="follow"),
        ], className="ctrl-cluster"),
    ], className="ctrl-bar"),
    html.P(id="info-sesi"),
    html.Div([
        html.Div([
            dcc.Graph(id="grafik-ecg", figure=figur_ecg(), config={"displayModeBar": False}),
            html.Div([
                html.Button("◀", id="btn-prev", className="ctrl-btn nav-btn", disabled=True),
                html.Div(dcc.Slider(id="slider-pos", min=0, max=0, step=1, value=0, marks=None,
                                    updatemode="mouseup", disabled=True), className="slider-wrap"),
                html.Button("▶", id="btn-next", className="ctrl-btn nav-btn", disabled=True),
                dcc.RadioItems(id="win-width", options=[{"label": f"{w} s", "value": w} for w in WIN_CHOICES],
                               value=30, inline=True, className="winw"),
            ], className="nav-row"),
            html.Div(dcc.Graph(id="grafik-overview", figure=figur_overview(),
                               config={"displayModeBar": False}),
                     id="overview-wrap", style={"display": "none"}),
        ], className="ecg-panel"),
        html.Div([
            html.Div([html.H2("❤️ Heart Rate"), html.P("--", id="card-hr", className="nilai"), html.P("bpm")],
                     className="card card-hr"),
            html.Div([html.H2("🌬 Respiratory Rate"), html.P("--", id="card-rr", className="nilai"),
                      html.P("breaths/min", id="card-rr-status")], className="card card-rr"),
            html.Div([html.H2("🩸 Blood Pressure"), html.P("--/--", id="card-bp", className="nilai"),
                      html.P("mmHg")], className="card card-bp"),
        ], className="vitals-col"),
    ], className="monitor-row"),
    html.Div([dcc.Graph(id="grafik-tren", figure=figur_tren(), config={"displayModeBar": False})],
             id="tren-wrap", hidden=True),
    dcc.Download(id="download-csv"),
    dcc.Store(id="store-status", data=None),
    dcc.Store(id="store-mode", data=None),
    dcc.Interval(id="timer", interval=1000, n_intervals=0),                  # status (ringan, 1 query)
    dcc.Interval(id="timer-live", interval=1000, n_intervals=0, disabled=True),  # hanya jalan saat LIVE
])


# ============================ port & start/stop ============================
@app.callback(Output("pilih-port", "options"), Output("pilih-port", "value"),
              Input("btn-refresh-port", "n_clicks"), State("pilih-port", "value"))
def isi_port(n, current):
    opts = [{"label": "REPLAY dataset (no Shimmer)", "value": "REPLAY"},
            {"label": "DUMMY ECG 128 Hz (uji RM2)", "value": "DUMMY"}]
    opts += [{"label": f"{p.device} — {p.description}", "value": p.device}
             for p in serial.tools.list_ports.comports()]
    vals = [o["value"] for o in opts]
    if current in vals:
        return opts, current
    return opts, (vals[1] if len(vals) > 1 else vals[0])


@app.callback(Output("badge-status", "children", allow_duplicate=True),
              Output("badge-status", "style", allow_duplicate=True),
              Input("btn-start", "n_clicks"), State("pilih-port", "value"),
              State("input-durasi", "value"), State("input-pasien", "value"),
              prevent_initial_call=True)
def start_now(n, port, durasi_val, nama_pasien):
    if proc_alive():
        return no_update, no_update
    if not port:
        return "⚠ Pilih COM port dulu", {"color": "#FB8C00"}
    try:
        client.admin.command("ping")
    except Exception:
        return "⚠ MongoDB tidak aktif! Nyalakan mongod sebelum Start", {"color": "#e53935"}
    pasien = str(nama_pasien).strip() if nama_pasien else "pasien_1"
    durasi = float(durasi_val) if durasi_val and float(durasi_val) > 0 else None
    launch_pipeline(port, durasi, pasien)
    return f"● STARTING... ({pasien}, auto-stop: {f'{durasi:.0f}s' if durasi else 'manual'})", {"color": "#00e676"}


@app.callback(Output("badge-status", "children", allow_duplicate=True),
              Output("badge-status", "style", allow_duplicate=True),
              Input("btn-stop", "n_clicks"), prevent_initial_call=True)
def stop_now(n):
    stop_pipeline()
    return "● STOPPED", {"color": "#ff5252"}


@app.callback(Output("badge-status", "children"), Output("badge-status", "style"),
              Output("btn-stop", "disabled"), Output("btn-start", "disabled"),
              Output("store-status", "data"),
              Input("timer", "n_intervals"), State("store-status", "data"))
def tick(n, prev_status):
    """Satu-satunya polling terus-menerus: status proses + 1 query sesi terakhir."""
    if proc_alive():
        if os.path.exists(STOP_FLAG) or PROC.get("stopping"):
            badge, sty, stop_dis, start_dis = "● STOPPING...", {"color": "#FB8C00"}, True, True
        else:
            badge, sty, stop_dis, start_dis = "● RUNNING", {"color": "#00e676"}, False, True
    else:
        p = PROC.get("proc")
        if p is not None:                           # proses baru saja selesai sendiri
            PROC["last_rc"] = p.poll()
            _close_log()
            PROC["proc"] = None
        rc = PROC.get("last_rc")
        if rc not in (None, 0):
            badge, sty = f"⚠ Pipeline berhenti (kode {rc}) - cek pipeline_*.log", {"color": "#FB8C00"}
        else:
            badge, sty = "● IDLE", {"color": "#9e9e9e"}
        stop_dis, start_dis = True, False
    st = latest_status()
    return badge, sty, stop_dis, start_dis, (st if st != prev_status else no_update)


# ============================ pilih pasien & sesi ============================
@app.callback(Output("pilih-pasien", "options"), Output("pilih-pasien", "value"),
              Input("store-status", "data"),
              State("pilih-pasien", "value"), State("pilih-pasien", "options"), State("follow-live", "value"))
def isi_pasien(status, current, cur_opts, follow):
    names = sorted({str(p) for p in coll.distinct("meta.pasien") if p})
    status = status or {}
    if status.get("pasien"):                         # data raw tiba sebelum vitals -> jangan sampai terlewat
        names = sorted(set(names) | {str(status["pasien"])})
    if not SHOW_BENCHMARK:
        names = [p for p in names if not p.startswith("Benchmark_")]
    opts = [{"label": p, "value": p} for p in names]
    if follow and status.get("active") and status.get("pasien") in names:
        new = status["pasien"]
    elif current in names:
        new = current
    elif status.get("pasien") in names:
        new = status["pasien"]
    else:
        new = names[-1] if names else None
    return (opts if opts != cur_opts else no_update), (new if new != current else no_update)


@app.callback(Output("pilih-sesi", "options"), Output("pilih-sesi", "value"),
              Input("pilih-pasien", "value"), Input("store-status", "data"),
              State("pilih-sesi", "value"), State("pilih-sesi", "options"), State("follow-live", "value"))
def isi_sesi(pasien, status, current, cur_opts, follow):
    if not pasien:
        return [], None
    t0s = {float(t) for t in coll.distinct("t0", {"meta.pasien": pasien}) if t is not None}
    t0s |= {float(t) for t in coll_raw.distinct("t0", {"meta.pasien": pasien}) if t is not None}
    if (status or {}).get("pasien") == pasien and status.get("t0") is not None:
        t0s.add(float(status["t0"]))
    t0s = sorted(t0s, reverse=True)
    opts = []
    for t0 in t0s:
        key = (pasien, t0)
        if key not in _LABEL:
            d = coll_raw.find_one({"meta.pasien": pasien, "t0": t0}, sort=[("time", 1)],
                                  projection={"time": 1}) or \
                coll.find_one({"meta.pasien": pasien, "t0": t0}, sort=[("time", 1)], projection={"time": 1})
            if not d:
                opts.append({"label": f"t0={t0:.1f}", "value": t0})
                continue
            _LABEL[key] = f"{_aware(d['time']).astimezone(WIB):%d-%m-%Y %H:%M:%S}"
        opts.append({"label": _LABEL[key], "value": t0})
    status = status or {}
    live_t0 = status.get("t0")
    if (follow and status.get("active") and status.get("pasien") == pasien
            and live_t0 is not None and any(abs(live_t0 - t) < 0.01 for t in t0s)):
        new = next(t for t in t0s if abs(live_t0 - t) < 0.01)
    elif current in t0s:
        new = current
    else:
        new = t0s[0] if t0s else None
    return (opts if opts != cur_opts else no_update), (new if new != current else no_update)


# ============================ mode LIVE / REVIEW ============================
@app.callback(Output("store-mode", "data"), Output("timer-live", "disabled"),
              Input("pilih-sesi", "value"), Input("store-status", "data"), Input("follow-live", "value"),
              State("pilih-pasien", "value"), State("store-mode", "data"))
def calc_mode(sesi, status, follow, pasien, prev):
    """Status LIVE dihitung di sini saja (bukan di tiap callback)."""
    if sesi is None or not pasien:
        mode = {"t0": None, "pasien": None, "live": False}
    else:
        t0, status = float(sesi), status or {}
        live = bool(follow and status.get("active") and status.get("t0") is not None
                    and abs(status["t0"] - t0) < 0.01 and status.get("pasien") == pasien)
        mode = {"t0": t0, "pasien": pasien, "live": live}
    if mode == prev:
        return no_update, no_update
    return mode, (not mode["live"])


# ============================ slider & navigasi (REVIEW) ============================
@app.callback(Output("slider-pos", "max"), Output("slider-pos", "value"), Output("slider-pos", "disabled"),
              Output("btn-prev", "disabled"), Output("btn-next", "disabled"),
              Input("store-mode", "data"), Input("win-width", "value"), State("slider-pos", "value"))
def config_slider(mode, width, cur):
    if not mode or mode["t0"] is None:
        return 0, 0, True, True, True
    smax = max(0, int(durasi_sesi(mode["pasien"], mode["t0"]) - width))
    key = (mode["pasien"], mode["t0"])
    if mode["live"]:
        val, off = smax, True
    elif STATE["slider_key"] != key:
        val, off = 0, False                          # sesi baru: mulai dari awal sinyal
    elif STATE["slider_live"]:
        val, off = smax, False                       # baru keluar dari LIVE: lompat ke yang terbaru
    else:
        val, off = min(int(cur or 0), smax), False
    STATE["slider_key"], STATE["slider_live"] = key, mode["live"]
    return smax, val, off, off, off


@app.callback(Output("slider-pos", "value", allow_duplicate=True),
              Input("btn-prev", "n_clicks"), Input("btn-next", "n_clicks"), Input("grafik-overview", "clickData"),
              State("slider-pos", "value"), State("slider-pos", "max"), State("win-width", "value"),
              prevent_initial_call=True)
def navigasi(prev, nxt, click, cur, smax, width):
    cur, trig = cur or 0, ctx.triggered_id
    if trig == "btn-prev":
        val = cur - width
    elif trig == "btn-next":
        val = cur + width
    elif trig == "grafik-overview" and click:
        val = click["points"][0]["x"] - width / 2
    else:
        return no_update
    return int(min(max(val, 0), smax))


# ============================ grafik ECG ============================
def live_figure(docs, t0):
    """Gambar ulang SELURUH jendela LIVE dari data terbaru (stateless -> tidak pernah ada celah).
    Data (10 + 2) detik terakhir difilter, lalu hanya 10 detik terakhir yang ditampilkan."""
    fig = figur_ecg("live", gl=False)
    x, y = flatten_ecg(docs, t0)
    if x.size:
        yf, _ = bandpass(y)
        m = x >= x[-1] - LIVE_WINDOW_SEC
        fig.data[0].x, fig.data[0].y = x[m].tolist(), yf[m].tolist()      # list biasa, bukan numpy
    return fig


@app.callback(Output("grafik-ecg", "figure"),
              Input("store-mode", "data"), Input("slider-pos", "value"), Input("win-width", "value"))
def ecg_window(mode, start, width):
    if not mode or mode["t0"] is None:
        return figur_ecg()
    pasien, t0 = mode["pasien"], mode["t0"]
    if mode["live"]:
        if ctx.triggered_id in ("slider-pos", "win-width"):
            return no_update                         # LIVE tidak bergantung pada slider
        with LIVE_LOCK:
            last = coll_raw.find_one({"meta.pasien": pasien, "t0": t0}, sort=[("ts_start", -1)],
                                     projection={"ts_start": 1})
            if not last:
                LIVE.update(t0=t0, last_ts=-1.0)
                return figur_ecg("live", gl=False)
            LIVE.update(t0=t0, last_ts=last["ts_start"])
            docs = ambil_chunks(pasien, t0, last["ts_start"] - t0 - LIVE_WINDOW_SEC - LIVE_WARMUP_SEC,
                                last["ts_start"] - t0 + CHUNK_SEC)
            return live_figure(docs, t0)
    a = float(start or 0)
    b = a + width
    x, y = flatten_ecg(ambil_chunks(pasien, t0, a, b), t0)
    m = (x >= a) & (x <= b)
    yf, _ = bandpass(y[m])
    fig = figur_ecg(f"{t0}-{a}-{width}")
    fig.data[0].x, fig.data[0].y = x[m], yf
    fig.update_xaxes(range=[a, b])
    return fig


@app.callback(Output("grafik-ecg", "figure", allow_duplicate=True),
              Input("timer-live", "n_intervals"), State("store-mode", "data"),
              prevent_initial_call=True)
def ecg_live_tick(n, mode):
    """Tiap detik: kirim ulang jendela 10 detik terakhir secara utuh. Tab yang tidak aktif boleh
    melewatkan sekian tick; tick berikutnya langsung menampilkan kondisi terkini tanpa celah."""
    if not mode or not mode.get("live"):
        return no_update
    t0 = mode["t0"]
    with LIVE_LOCK:
        if LIVE["t0"] != t0:
            return no_update
        lo = LIVE["last_ts"] - (LIVE_WINDOW_SEC + LIVE_WARMUP_SEC)
        docs = list(coll_raw.find({"meta.pasien": mode["pasien"], "t0": t0, "ts_start": {"$gte": lo}},
                                  projection={"ts_start": 1, "values": 1, "fs": 1}).sort("ts_start", 1))
        if not docs or docs[-1]["ts_start"] <= LIVE["last_ts"]:
            return no_update                         # belum ada chunk baru
        LIVE["last_ts"] = docs[-1]["ts_start"]
        return live_figure(docs, t0)


@app.callback(Output("grafik-overview", "figure"), Output("overview-wrap", "style"),
              Input("store-mode", "data"), State("slider-pos", "value"), State("win-width", "value"))
def build_overview(mode, start, width):
    if not mode or mode["t0"] is None or mode["live"]:
        return figur_overview(), {"display": "none"}
    key = (mode["pasien"], mode["t0"])
    if key not in _OVERVIEW_CACHE:
        _OVERVIEW_CACHE[key] = overview_data(*key)
        if len(_OVERVIEW_CACHE) > 8:
            _OVERVIEW_CACHE.pop(next(iter(_OVERVIEW_CACHE)))
    s, mn, mx = _OVERVIEW_CACHE[key]
    return figur_overview(s, mn, mx, start or 0, width), {"display": "block"}


@app.callback(Output("grafik-overview", "figure", allow_duplicate=True),
              Input("slider-pos", "value"), Input("win-width", "value"), State("store-mode", "data"),
              prevent_initial_call=True)
def geser_kursor(start, width, mode):
    if not mode or mode.get("live"):
        return no_update
    p = Patch()
    p["layout"]["shapes"] = [cursor_shape(start or 0, width)]
    return p


# ============================ kartu & info ============================
@app.callback(Output("card-hr", "children"), Output("card-hr", "style"),
              Output("card-rr", "children"), Output("card-rr", "style"),
              Output("card-rr-status", "children"),
              Output("card-bp", "children"), Output("card-bp", "style"),
              Output("info-sesi", "children"),
              Input("store-mode", "data"), Input("slider-pos", "value"), Input("win-width", "value"),
              Input("timer-live", "n_intervals"), State("slider-pos", "max"))
def update_kartu(mode, start, width, n, smax):
    if not mode or mode["t0"] is None:
        return ("--", {}, "--", {}, "breaths/min", "--/--", {}, "Belum ada data di MongoDB.")
    pasien, t0 = mode["pasien"], mode["t0"]
    key = (pasien, t0)
    if key not in _LABEL:
        d = coll_raw.find_one({"meta.pasien": pasien, "t0": t0}, sort=[("time", 1)], projection={"time": 1})
        if d:
            _LABEL[key] = f"{_aware(d['time']).astimezone(WIB):%d-%m-%Y %H:%M:%S}"
    mulai = _LABEL.get(key, "-")
    if mode["live"]:
        cards = kartu(pasien, t0)
        info = f"Patient: {pasien} | Session start: {mulai} WIB | Mode: LIVE"
    else:
        a = float(start or 0)
        cards = kartu(pasien, t0, a + width)
        total = (smax or 0) + width
        info = (f"Patient: {pasien} | Session start: {mulai} WIB | Mode: REVIEW | "
                f"Window {mmss(a)}-{mmss(a + width)} of {mmss(total)}")
    return cards + (info,)


# ============================ tren ============================
@app.callback(Output("tren-wrap", "hidden"), Output("btn-tren", "children"),
              Input("btn-tren", "n_clicks"), prevent_initial_call=True)
def toggle_tren(n):
    show = (n % 2) == 1
    return (not show), ("📈 Trend: ON" if show else "📈 Trend")


@app.callback(Output("grafik-tren", "figure"),
              Input("store-mode", "data"), Input("btn-tren", "n_clicks"), Input("timer-live", "n_intervals"))
def build_tren(mode, n_btn, n_tick):
    if not n_btn or n_btn % 2 == 0 or not mode or mode["t0"] is None:
        return no_update                             # tren tersembunyi: tidak ada query sama sekali
    if ctx.triggered_id == "timer-live" and (n_tick or 0) % 5:
        return no_update                             # saat LIVE perbarui tren tiap 5 detik
    pasien, t0 = mode["pasien"], mode["t0"]
    t_min = None
    if mode["live"]:
        t_min = max(0.0, durasi_sesi(pasien, t0) - TREND_LIVE_SEC)
    fig = figur_tren()
    x, v = ambil_seri(pasien, t0, "hr", "hr")
    x, y = blok_mean(x, [d["hr"] for d in v]) if t_min is None else (x, [d["hr"] for d in v])
    fig.data[0].x, fig.data[0].y = x, y
    x, v = ambil_seri(pasien, t0, "rr", "rr", t_min)
    fig.data[1].x, fig.data[1].y = x, [d["rr"] for d in v]
    x, v = ambil_seri(pasien, t0, "bp", "sbp", t_min)
    fig.data[2].x, fig.data[2].y = x, [d["sbp"] for d in v]
    fig.data[3].x, fig.data[3].y = x, [d["dbp"] for d in v]
    if t_min:
        hr_docs = ambil_seri(pasien, t0, "hr", "hr", t_min)
        fig.data[0].x, fig.data[0].y = blok_mean(hr_docs[0], [d["hr"] for d in hr_docs[1]])
    return fig


# ============================ export CSV ============================
@app.callback(Output("download-csv", "data"),
              Input("btn-exp-vitals", "n_clicks"), Input("btn-exp-raw", "n_clicks"),
              State("store-mode", "data"), prevent_initial_call=True)
def export_csv(nv, nr, mode):
    if not mode or mode["t0"] is None:
        return no_update
    pasien, t0 = mode["pasien"], mode["t0"]
    d0 = coll_raw.find_one({"meta.pasien": pasien, "t0": t0}, sort=[("time", 1)]) or \
        coll.find_one({"meta.pasien": pasien, "t0": t0}, sort=[("time", 1)])
    mulai = _aware(d0["time"]).astimezone(WIB) if d0 else None
    stamp = mulai.strftime("%Y%m%d_%H%M%S") if mulai else "session"
    nama = pasien.replace(" ", "_")
    buf = io.StringIO()
    w = csv.writer(buf)
    if ctx.triggered_id == "btn-exp-vitals":
        w.writerow(["t_rel_sec", "time_iso", "module", "hr", "rr", "status", "sbp", "dbp", "unit",
                    "compute_ms", "sync_delay_ms", "ts_end", "t_selesai", "t0"])
        for d in coll.find({"meta.pasien": pasien, "t0": t0, "meta.modul": {"$ne": "ecg_raw"}}).sort("t_rel_sec", 1):
            v = d.get("value") or {}
            w.writerow([d.get("t_rel_sec"), d["time"].isoformat(), d["meta"]["modul"], v.get("hr"),
                        v.get("rr"), v.get("status"), v.get("sbp"), v.get("dbp"), d.get("unit"),
                        d.get("compute_ms"), d.get("sync_delay_ms"), d.get("ts_end"),
                        d.get("t_selesai"), d.get("t0")])
        return dcc.send_bytes(buf.getvalue().encode("utf-8"), f"{nama}_{stamp}_vitals.csv")
    w.writerow(["t_rel_sec", "time_iso", "sample_index", "value_mV"])
    fallback_idx = 0
    for d in coll_raw.find({"meta.pasien": pasien, "t0": t0}).sort("ts_start", 1):
        fsd = d.get("fs", FS)
        idx_base = d.get("idx_start", fallback_idx)
        base_t = d.get("time")
        off = d["ts_start"] - t0
        for i, v in enumerate(d["values"]):
            tiso = (base_t + timedelta(seconds=i / fsd)).isoformat() if base_t else ""
            w.writerow([off + i / fsd, tiso, idx_base + i, v])
        fallback_idx = idx_base + len(d["values"])
    return dcc.send_bytes(buf.getvalue().encode("utf-8"), f"{nama}_{stamp}_raw_ecg.csv")


if __name__ == "__main__":
    app.run(debug=False, port=8050)