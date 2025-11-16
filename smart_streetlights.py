#!/usr/bin/env python3
import os, time, math, pathlib, cv2, numpy as np, threading, json, random, pickle, csv
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque
from scipy.spatial import KDTree
from ultralytics import YOLO
from flask import Flask, Response, request
from queue import Queue
import matplotlib.pyplot as plt

# ---------------- Paths and constants ----------------
OUT_DIR = "/content/drive/MyDrive/145"
OUT_FILE = os.path.join(OUT_DIR, "smart_streetlights_out.mp4")
LOCAL_VIDEO_PATH = "/content/14590291_2160_3840_60fps (1).mp4"
Q_PATH = os.path.join(OUT_DIR, "qtables.pkl")  # RL persistence
METRICS_LOG = os.path.join(OUT_DIR, "metrics.jsonl")
ENERGY_CSV = os.path.join(OUT_DIR, "energy_trace.csv")
ENERGY_PLOT = os.path.join(OUT_DIR, "energy_plot.png")

DURATION_S = 30.0
DESIRED_FPS = 15.0
TARGET_FRAMES = int(DESIRED_FPS * DURATION_S)
TARGET = {0: "person", 1: "bicycle", 2: "car", 3: "motorbike", 5: "bus", 7: "truck"}

# ---------------- Homography (replace with your calibration) ----------------
H = np.array([[1.0,0.0,0.0],
              [0.0,1.0,0.0],
              [0.0,0.0,1.0]], dtype=np.float32)  # TODO: set real H

def pix_to_world(xp, yp):
    P = np.array([[[xp, yp]]], dtype=np.float32)
    Q = cv2.perspectiveTransform(P, H)  # maps image->world plane
    return float(Q[0,0,0]), float(Q[0,0,1])

# ---------------- SSE server with event IDs ----------------
app = Flask(_name_)
subscribers = set()
sub_lock = threading.Lock()
event_counter = 0

@app.route("/stream", methods=['GET', 'OPTIONS'])
def stream():
    if request.method == 'OPTIONS':
        resp = Response()
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "ngrok-skip-browser-warning, Last-Event-ID"
        return resp

    q = Queue(maxsize=256)
    with sub_lock:
        subscribers.add(q)

    def gen():
        yield "retry: 1000\n\n"
        while True:
            try:
                payload = q.get(timeout=15)
                eid = payload.get("_id", 0)
                yield f"id: {eid}\n"
                yield f"data: {json.dumps(payload)}\n\n"
            except:
                yield f": keep-alive {int(time.time())}\n\n"

    resp = Response(gen(), mimetype="text/event-stream")
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Cache-Control"] = "no-cache, no-transform"
    resp.headers["Connection"] = "keep-alive"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp

def broadcast(payload: dict):
    global event_counter
    event_counter += 1
    payload["_id"] = event_counter
    with sub_lock:
        dead = []
        for q in list(subscribers):
            try:
                q.put_nowait(payload)
            except:
                dead.append(q)
        for q in dead:
            subscribers.discard(q)

def start_sse_server():
    app.run(host="0.0.0.0", port=8765, threaded=True)

# ---------------- Data classes ----------------
@dataclass
class ObjectTrack:
    obj_id: int
    cls: str
    x: float
    y: float
    vx: float
    vy: float
    conf: float = 1.0
    headlights: bool = False
    ts: float = field(default_factory=time.time)

@dataclass
class Lamp:
    lamp_id: str
    x: float
    y: float
    group: Optional[str] = None
    brightness: float = 70.0
    last_cmd_ts: float = field(default_factory=time.time)
    on_since: Optional[float] = None
    off_since: Optional[float] = None

# ---------------- Ambient estimator (HSV histogram) ----------------
class AmbientEstimator:
    def _init_(self, alpha: float = 0.2, p_low: float = 0.10, p_high: float = 0.90):
        self.alpha = alpha
        self.v_med_ema = None
        self.window = deque(maxlen=120)  # ~8s at 15fps
        self.p_low, self.p_high = p_low, p_high

    def compute(self, frame_bgr: np.ndarray) -> float:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        V = hsv[..., 2].astype(np.float32)
        v_med = float(np.median(V))
        self.v_med_ema = v_med if self.v_med_ema is None else (self.alpha * v_med + (1 - self.alpha) * self.v_med_ema)
        self.window.append(self.v_med_ema)
        v_vals = np.array(self.window, dtype=np.float32)
        lo = np.percentile(v_vals, self.p_low*100) if len(v_vals) > 10 else min(30.0, self.v_med_ema)
        hi = np.percentile(v_vals, self.p_high*100) if len(v_vals) > 10 else max(200.0, self.v_med_ema + 1.0)
        if hi <= lo: hi = lo + 1.0
        f_amb = float(np.clip((self.v_med_ema - lo) / (hi - lo), 0.0, 1.0))
        return f_amb  # 0..1 ambient factor

# ---------------- Q-learning agent (tabular) ----------------
class QAgent:
    def _init_(self, actions=(-1, 0, +1), eps=0.1, alpha=0.3, gamma=0.9):
        self.Q: Dict[Tuple, np.ndarray] = {}
        self.actions = actions
        self.eps, self.alpha, self.gamma = eps, alpha, gamma

    def _ensure(self, s: Tuple):
        if s not in self.Q:
            self.Q[s] = np.zeros(len(self.actions), dtype=np.float32)

    def act(self, s: Tuple) -> int:
        self._ensure(s)
        if random.random() < self.eps:
            return random.randrange(len(self.actions))
        return int(np.argmax(self.Q[s]))

    def update(self, s: Tuple, a_idx: int, r: float, s2: Tuple):
        self._ensure(s); self._ensure(s2)
        q = self.Q[s][a_idx]
        td = r + self.gamma * float(np.max(self.Q[s2])) - q
        self.Q[s][a_idx] = q + self.alpha * td

# ---------------- Brightness Engine with RL, dwell, slew ----------------
class BrightnessEngine:
    def _init_(self, lamps: List[Lamp]):
        self.lamps = {l.lamp_id: l for l in lamps}
        self._xy = np.array([[l.x, l.y] for l in lamps])
        self._ids = [l.lamp_id for l in lamps]
        self._tree = KDTree(self._xy)  # kNN

        # Mapping and limits
        # ---- SET MINIMUM BASE BRIGHTNESS TO 70% ----
        self.base_b_min, self.base_b_max = 70.0, 100.0   # base range (min enforced at 70)
        self.b_max, self.gamma, self.s_max = 100.0, 0.6, 3.0

        # Slew-rate: absolute brightness points/sec (recompute based on new range)
        self.rate_limit_pct = 25.0
        # rate_limit in brightness units/sec (absolute)
        self.rate_limit = (self.b_max - self.base_b_min) * (self.rate_limit_pct / 100.0)

        self.k = 5
        self.min_on_s, self.min_off_s = 4.0, 4.0

        # Class parameters
        self.class_w = {"person":1.0,"bicycle":0.85,"car":0.75,"motorbike":0.75,"bus":0.7,"truck":0.7}
        self.range_m = {"person":32.0,"bicycle":36.0,"car":80.0,"motorbike":70.0,"bus":85.0,"truck":85.0}
        self.alpha   = {"person":0.6,"bicycle":0.7,"car":0.9,"motorbike":0.9,"bus":0.9,"truck":0.9}
        self.vmax    = {"person":2.5,"bicycle":8.0,"car":25.0,"motorbike":22.0,"bus":20.0,"truck":20.0}
        self.tau     = {"person":0.6,"bicycle":0.8,"car":1.4,"motorbike":1.2,"bus":1.6,"truck":1.6}

        # Per-class dwell (seconds)
        self.class_min_on  = {"person": 8.0, "bicycle": 6.0, "car": 3.0, "motorbike": 3.0, "bus": 3.5, "truck": 3.5}
        self.class_min_off = {"person": 5.0, "bicycle": 4.0, "car": 2.0, "motorbike": 2.0, "bus": 2.0, "truck": 2.0}

        self.enable_radius_prune = True

        # RL agents per lamp and persistence
        self.agents: Dict[str, QAgent] = {lid: QAgent() for lid in self._ids}
        # Try load persisted Q-tables
        try:
            if os.path.exists(Q_PATH):
                with open(Q_PATH, "rb") as f:
                    saved = pickle.load(f)  # dict: lid -> Q dict
                for lid, Q in saved.items():
                    if lid in self.agents:
                        self.agents[lid].Q = Q
        except Exception as e:
            print(f"[WARN] Could not load Q-tables: {e}")

        # RL bookkeeping
        self.last_actions: Dict[str, int] = {lid: 1 for lid in self._ids}
        self.last_states: Dict[str, Tuple] = {}
        self.last_norm: Dict[str, float] = {lid: 0.0 for lid in self._ids}
        self.last_ts: Dict[str, float] = {lid: time.time() for lid in self._ids}
        self.rewards_hist: Dict[str, deque] = {lid: deque(maxlen=2000) for lid in self._ids}

        # Metrics
        self.req_time_active: Dict[str, Optional[float]] = {lid: None for lid in self._ids}  # request start
        self.response_times: Dict[str, deque] = {lid: deque(maxlen=500) for lid in self._ids}
        self.false_triggers: int = 0
        self.true_triggers: int = 0

    @staticmethod
    def decay(d, R): return math.exp(-max(d,0)/max(R,1e-6))

    def _predict_xy(self, o: ObjectTrack) -> Tuple[float, float, str, float]:
        c = o.cls if o.cls in self.tau else "car"
        px, py = o.x + o.vx * self.tau[c], o.y + o.vy * self.tau[c]
        Rc = self.range_m.get(c, 50.0)
        return px, py, c, Rc

    def _contrib_from_pred(self, o: ObjectTrack, lamp_xy: np.ndarray, c: str) -> float:
        px, py = o.x + o.vx * self.tau[c], o.y + o.vy * self.tau[c]
        w, R = self.class_w.get(c, 0.75), self.range_m.get(c, 50.0)
        v = math.hypot(o.vx, o.vy)
        d = math.hypot(px - lamp_xy[0], py - lamp_xy[1])
        h = 1 + self.alpha.get(c, 0.8) * (v / max(self.vmax.get(c, 10.0), 1e-3))
        p = 1.1 if o.headlights and c in ("car","motorbike","bus","truck") else 1.0
        return w * self.decay(d, R) * h * p

    def _apply_dwell(self, lamp: Lamp, t: float, dominant_class: Optional[str], now: float) -> float:
        c = dominant_class or "car"
        min_on  = self.class_min_on.get(c,  self.min_on_s)
        min_off = self.class_min_off.get(c, self.min_off_s)
        if lamp.on_since is not None and (now - lamp.on_since) < min_on:
            if t < lamp.brightness: t = lamp.brightness
        if lamp.off_since is not None and (now - lamp.off_since) < min_off:
            if t > lamp.brightness: t = lamp.brightness
        return t

    def _smooth(self, lamp: Lamp, target: float, now: float) -> float:
        dt = max(now - lamp.last_cmd_ts, 1e-3)
        delta = target - lamp.brightness
        max_delta = self.rate_limit * dt  # absolute units/sec
        if abs(delta) > max_delta:
            target = lamp.brightness + math.copysign(max_delta, delta)

        if target > lamp.brightness:
            lamp.on_since  = lamp.on_since or now
            lamp.off_since = None
        elif target < lamp.brightness:
            lamp.off_since = lamp.off_since or now
            lamp.on_since  = None
        return target

    # Discretizers
    @staticmethod
    def _bin_sum(norm: float) -> int:
        if norm <= 0.0: return 0
        if norm <= 0.33: return 1
        if norm <= 0.66: return 2
        return 3

    @staticmethod
    def _bin_amb(f_amb: float) -> int:
        if f_amb < 0.33: return 0
        if f_amb < 0.66: return 1
        return 2

    @staticmethod
    def _cls_bin(c: Optional[str]) -> int:
        if c == "person": return 1
        if c in ("bicycle","car","motorbike","bus","truck"): return 2
        return 0

    def _rl_reward(self, lid: str, brightness: float, norm: float, action_idx: int, dominant_class: Optional[str], dt: float) -> float:
        # Normalize brightness to [0,1] and cap dt for stability
        b01 = max(0.0, min(1.0, brightness / self.b_max))
        dtc = min(dt, 1.0)
        # Energy penalty, flicker penalty, safety reward
        r_E = -1.0 * b01 * dtc
        last_a = self.last_actions.get(lid, 1)
        r_F = -0.5 if (last_a != action_idx and last_a != 1 and action_idx != 1) else 0.0
        need = norm > 0.5 or (dominant_class == "person")
        r_S = 0.8 * b01 * dtc if need else 0.0
        return r_E + r_F + r_S

    def update(self, tracks: List[ObjectTrack], f_amb: float) -> Dict[str, float]:
        now = time.time()
        n = len(self._ids)
        S = np.zeros(n, dtype=float)
        best_cls = [None]*n
        best_score = np.zeros(n, dtype=float)

        # Aggregate contributions at predicted position; optional radius prune
        for o in tracks:
            px, py, c_pred, Rc = self._predict_xy(o)
            dists, idxs = self._tree.query([px, py], k=min(self.k, n))
            if np.isscalar(idxs):
                idxs = [int(idxs)]
                dists = [float(dists)]
            for i, di in zip(idxs, dists):
                if self.enable_radius_prune and di > Rc:
                    continue
                s = self._contrib_from_pred(o, self._xy[i], c_pred)
                S[i] += s
                if s > best_score[i]:
                    best_score[i] = s
                    best_cls[i] = c_pred

        base_b_eff = self.base_b_min + f_amb * (self.base_b_max - self.base_b_min)
        # base_b_eff is guaranteed >= base_b_min (70) and <= base_b_max (100)

        cmds = {}
        for i, lid in enumerate(self._ids):
            lamp = self.lamps[lid]
            norm = min(S[i]/self.s_max, 1.0)
            # Track response time metrics: detect demand onset
            if self.req_time_active[lid] is None and norm > 0.5:
                self.req_time_active[lid] = now

            T_nom = base_b_eff + (self.b_max - base_b_eff) * (norm ** self.gamma)

            # RL state and action
            s_tuple = (self._bin_sum(norm), self._bin_amb(f_amb),
                       int(lamp.on_since is not None) - int(lamp.off_since is not None),
                       self._cls_bin(best_cls[i]))
            agent = self.agents[lid]
            a_idx = agent.act(s_tuple)
            step = 5.0
            T_rl = T_nom + step * (a_idx - 1)

            # Enforce dwell and slew
            T_rl = self._apply_dwell(lamp, T_rl, best_cls[i], now)
            T_rl = self._smooth(lamp, T_rl, now)

            # FORCE BRIGHTNESS CLIPPING to [base_b_min, b_max] (ensures 70% minimum)
            if T_rl < self.base_b_min:
                T_rl = self.base_b_min
            if T_rl > self.b_max:
                T_rl = self.b_max

            lamp.brightness = T_rl

            # Response time capture: when brightness crosses a practical “lit” threshold
            lit_thresh = base_b_eff + 10.0
            if self.req_time_active[lid] is not None and lamp.brightness >= lit_thresh:
                self.response_times[lid].append(now - self.req_time_active[lid])
                self.req_time_active[lid] = None

            # False trigger accounting: brightening when demand is minimal
            if (a_idx == 2) and norm < 0.05:
                self.false_triggers += 1
            if norm >= 0.05:
                self.true_triggers += 1

            dt = max(now - self.last_ts.get(lid, now), 1e-3)
            r = self._rl_reward(lid, lamp.brightness, norm, a_idx, best_cls[i], dt)
            s2_tuple = (self._bin_sum(norm), self._bin_amb(f_amb),
                        int(lamp.on_since is not None) - int(lamp.off_since is not None),
                        self._cls_bin(best_cls[i]))
            agent.update(s_tuple, a_idx, r, s2_tuple)

            # Bookkeeping
            self.rewards_hist[lid].append(r)
            self.last_actions[lid] = a_idx
            self.last_states[lid] = s2_tuple
            self.last_norm[lid] = norm
            self.last_ts[lid] = now

            lamp.last_cmd_ts = now
            cmds[lid] = round(lamp.brightness, 1)

        return cmds

# ---------------- Headlight heuristic (CLAHE) ----------------
def est_headlights(f, x1, y1, x2, y2, frac_thr=0.02, pix_thr=220):
    h, w = f.shape[:2]
    xa = max(int(0.35*(x2-x1))+x1, 0); xb = min(int(0.65*(x2-x1))+x1, w-1)
    ya = max(int(0.65*(y2-y1))+y1, 0); yb = min(y2, h-1)
    if xa >= xb or ya >= yb: return False
    roi = f[ya:yb, xa:xb]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))  # robust low-light enhancement
    g = clahe.apply(gray)
    frac = float((g > pix_thr).sum()) / (g.size + 1e-9)
    return frac > frac_thr

# ---------------- Main ----------------
def main():
    threading.Thread(target=start_sse_server, daemon=True).start()

    from pyngrok import ngrok
    tunnel = ngrok.connect(8765)
    public_url = tunnel.public_url
    print(f"\n{'='*60}")
    print(f"🌍 SSE Stream URL (copy this into your HTML):")
    print(f"   {public_url}/stream")
    print(f"{'='*60}\n")

    pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    # metrics log file
    mlog = open(METRICS_LOG, "a", buffering=1)

    cap = cv2.VideoCapture(LOCAL_VIDEO_PATH)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video {LOCAL_VIDEO_PATH}")
    W, H = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(OUT_FILE, cv2.VideoWriter_fourcc(*'mp4v'), DESIRED_FPS, (W, H))
    if not writer.isOpened(): raise RuntimeError("VideoWriter failed")

    model = YOLO("yolov8n.pt")  # tracking mode
    TRACKER_CFG = "bytetrack.yaml"

    lamps = [Lamp("L1",0,0,"A"), Lamp("L2",30,0,"A"), Lamp("L3",60,0,"A"), Lamp("L4",90,0,"A")]
    engine = BrightnessEngine(lamps)
    ambient = AmbientEstimator()

    # Track history for better velocity estimates
    prev: Dict[int, Dict] = {}
    alpha = 0.4
    ttl = 3.0
    frames = 0

    # Energy M&V accumulators (brightness ~ power proxy)
    energy_post = 0.0
    energy_base100 = 0.0
    energy_base70 = 0.0
    last_energy_t = time.time()

    # Energy trace arrays (for CSV / plotting)
    energy_curve_post, energy_curve_100, energy_curve_70 = [], [], []
    energy_trace_rows = []  # rows to write to CSV: frame, ts, avg_b, energy_post, energy_base100, energy_base70, f_amb

    print(f"▶ Processing {TARGET_FRAMES} frames at {DESIRED_FPS} fps...")
    while cap.isOpened() and frames < TARGET_FRAMES:
        ok, frame = cap.read()
        if not ok:
            print("End of video.")
            break
        now = time.time()
        resized = cv2.resize(frame, (1920,1080)) if W > 1920 else frame

        f_amb = ambient.compute(resized)  # scene brightness proxy

        try:
            results = model.track(resized, persist=True, tracker=TRACKER_CFG, verbose=False, classes=list(TARGET.keys()))
        except Exception as e:
            print(f"[WARN] track() failed: {e}")
            continue

        tracks: List[ObjectTrack] = []
        if results and hasattr(results[0], "boxes"):
            res = results[0]
            ids = getattr(res.boxes, "id", None)
            ids = ids.int().cpu().tolist() if ids is not None else list(range(len(res.boxes)))
            xyxy = res.boxes.xyxy.cpu().tolist()
            cls = res.boxes.cls.int().cpu().tolist()
            for tid_raw, box, cid in zip(ids, xyxy, cls):
                if cid not in TARGET:
                    continue
                tid = int(tid_raw); name = TARGET[cid]
                x1, y1, x2, y2 = map(int, box)
                cx, cy = 0.5*(x1+x2), 0.5*(y1+y2)
                wx, wy = pix_to_world(cx, cy)

                if tid not in prev:
                    prev[tid] = {"hist": deque(maxlen=5), "vx": 0.0, "vy": 0.0, "last_ts": now}
                prev[tid]["hist"].append((wx, wy, now))

                vx, vy = prev[tid]["vx"], prev[tid]["vy"]
                hist = prev[tid]["hist"]
                if len(hist) >= 2:
                    x0, y0, t0 = hist[0]; x1_, y1_, t1_ = hist[-1]
                    dtw = max(t1_ - t0, 1e-3)
                    vx_n, vy_n = (x1_ - x0)/dtw, (y1_ - y0)/dtw
                    vx = alpha * vx_n + (1 - alpha) * vx
                    vy = alpha * vy_n + (1 - alpha) * vy
                    prev[tid]["vx"], prev[tid]["vy"] = vx, vy
                    prev[tid]["last_ts"] = now

                headlights = (name in ("car","motorbike","bus","truck")) and est_headlights(resized, x1, y1, x2, y2)
                tracks.append(ObjectTrack(tid, name, wx, wy, vx, vy, 1.0, headlights, now))

        for tid in list(prev.keys()):
            if now - prev[tid]["last_ts"] > ttl:
                del prev[tid]

        cmds = engine.update(tracks, f_amb=f_amb)

        # Energy M&V against baselines
        t2 = time.time()
        dt_frame = t2 - last_energy_t
        last_energy_t = t2
        avg_b = sum(cmds.values())/max(1,len(cmds)) if cmds else engine.base_b_min
        energy_post += (avg_b/100.0) * dt_frame
        energy_base100 += 1.0 * dt_frame
        energy_base70 += 0.7 * dt_frame  # baseline for a system that holds at 70%

        # record curves & CSV row
        energy_curve_post.append(energy_post)
        energy_curve_100.append(energy_base100)
        energy_curve_70.append(energy_base70)
        energy_trace_rows.append({
            "frame": frames+1,
            "ts": t2,
            "avg_b": avg_b,
            "f_amb": f_amb,
            "energy_post": energy_post,
            "energy_base100": energy_base100,
            "energy_base70": energy_base70
        })

        # Periodic telemetry and metrics logging
        if frames % 50 == 0:
            avg_reward = {lid: float(np.mean(engine.rewards_hist[lid])) if engine.rewards_hist[lid] else 0.0 for lid in engine._ids}
            avg_resp = {lid: (float(np.mean(engine.response_times[lid])) if engine.response_times[lid] else None) for lid in engine._ids}
            fpr = (engine.false_triggers / max(1, engine.false_triggers + engine.true_triggers))
            sav_vs100 = (energy_base100 - energy_post)/max(1e-6, energy_base100)
            sav_vs70  = (energy_base70  - energy_post)/max(1e-6, energy_base70)
            telem = {
                "type":"metrics","ts": time.time(),
                "avg_reward": avg_reward,
                "avg_response_s": avg_resp,
                "false_positive_rate": round(fpr,4),
                "savings_vs_100pct": round(sav_vs100*100,2),
                "savings_vs_70pct": round(sav_vs70*100,2),
                "f_amb": round(f_amb,3)
            }
            broadcast(telem)
            mlog.write(json.dumps(telem) + "\n")

        broadcast({"type":"streetlight-frame","ts": time.time(), "cmds": cmds, "f_amb": round(f_amb,3)})
        writer.write(frame)
        frames += 1
        if frames % 10 == 0:
            print(f"  ...processed {frames}/{TARGET_FRAMES}")

    cap.release(); writer.release()

    # Final savings report
    sav_vs100 = (energy_base100 - energy_post)/max(1e-6, energy_base100)
    sav_vs70  = (energy_base70  - energy_post)/max(1e-6, energy_base70)
    print(f"✅ Done: {frames} frames written to {OUT_FILE}")
    print(f"   Savings vs 100% baseline: {sav_vs100*100:.1f}% | vs 70% baseline: {sav_vs70*100:.1f}%")

    # Persist Q-tables for next session
    try:
        with open(Q_PATH, "wb") as f:
            pickle.dump({lid: ag.Q for lid, ag in engine.agents.items()}, f)
        print(f"💾 Q-tables saved to {Q_PATH}")
    except Exception as e:
        print(f"[WARN] Could not save Q-tables: {e}")

    # -------------------------
    # Save energy CSV
    # -------------------------
    try:
        with open(ENERGY_CSV, "w", newline="") as cf:
            writer_csv = csv.DictWriter(cf, fieldnames=["frame","ts","avg_b","f_amb","energy_post","energy_base100","energy_base70"])
            writer_csv.writeheader()
            for r in energy_trace_rows:
                writer_csv.writerow(r)
        print(f"💾 Energy trace CSV saved to {ENERGY_CSV}")
    except Exception as e:
        print(f"[WARN] Could not write energy CSV: {e}")

    # ----------------------------
    # Plot cumulative energy curves and save PNG
    # ----------------------------
    try:
        frames_range = list(range(1, len(energy_curve_post) + 1))
        plt.figure(figsize=(10,5))
        plt.plot(frames_range, energy_curve_post, label="Adaptive AI (Your System)", linewidth=2)
        plt.plot(frames_range, energy_curve_100, label="100% Baseline", linestyle="--")
        plt.plot(frames_range, energy_curve_70, label="70% Baseline", linestyle=":")
        plt.title("Streetlight Energy Consumption vs Frame Number")
        plt.xlabel("Frame Number")
        plt.ylabel("Cumulative Energy (Normalized)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(ENERGY_PLOT)
        try:
            plt.show()
        except:
            # headless envs may fail to show; saved PNG is primary
            pass
        print(f"💾 Energy plot saved to {ENERGY_PLOT}")
    except Exception as e:
        print(f"[WARN] Could not produce energy plot: {e}")

if _name_ == "_main_":
    main()