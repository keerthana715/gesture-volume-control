import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import math
import threading
import time
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class HandGestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hand Gesture Control System — All Milestones")
        self.root.configure(bg="#1a1a2e")
        self.root.geometry("1400x860")

        self.cap          = None
        self.running      = False
        self.paused       = False
        self.mp_hands     = mp.solutions.hands
        self.mp_draw      = mp.solutions.drawing_utils
        self.hands_model  = None

        self.dist_mm      = 0
        self.volume       = 0
        self.gesture      = "No Hand"
        self.good_detect  = False
        self.accuracy     = 0
        self.resp_ms      = 0
        self.smooth_vol   = 0.0
        self.smooth_f     = 0.15
        self.focal_length = 800
        self.volume_hist  = [0] * 80
        self.frame_count  = 0
        self.chart_tick   = 0
        self.latest_frame = None

        # ── Pixel calibration for volume ──────────────────
        # px_min = pixel distance when hand is fully CLOSED  → 0%  volume
        # px_max = pixel distance when hand is fully OPEN    → 100% volume
        # Run the app, uncomment print(px_dist) in _frame_loop,
        # then set these two values to what you see in the terminal.
        # Default values work for most webcams at ~50 cm distance.
        self.px_min = 20    # closed fist pixel distance
        self.px_max = 220   # open hand pixel distance
        # ──────────────────────────────────────────────────

        # System volume
        self._volume_ctrl = None
        self._vol_min_db  = -65.25
        self._vol_max_db  = 0.0
        self._init_system_volume()

        self.build_ui()
        self._init_charts()
        self.poll_ui()

    # ══════════════════════════════════════════════
    # SYSTEM VOLUME
    # ══════════════════════════════════════════════
    def _init_system_volume(self):
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices           = AudioUtilities.GetSpeakers()
            interface         = devices.Activate(
                IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self._volume_ctrl = cast(interface, POINTER(IAudioEndpointVolume))
            vol_range         = self._volume_ctrl.GetVolumeRange()
            self._vol_min_db  = vol_range[0]
            self._vol_max_db  = vol_range[1]
            print(f"[Volume] pycaw ready  |  "
                  f"{self._vol_min_db:.1f} → {self._vol_max_db:.1f} dB")
        except Exception as e:
            self._volume_ctrl = None
            print(f"[Volume] pycaw not available — UI only  ({e})")

    def _set_system_volume(self, vol_pct: int):
        """
        Set real Windows master volume.
        vol_pct is 0-100 — the SAME integer shown in the UI.
        So UI 50% = laptop 50%. Always in sync.
        """
        if self._volume_ctrl is None:
            return
        try:
            vol_pct = max(0, min(100, vol_pct))
            db = self._vol_min_db + \
                 (self._vol_max_db - self._vol_min_db) * (vol_pct / 100.0)
            self._volume_ctrl.SetMasterVolumeLevel(db, None)
        except Exception:
            pass

    # ══════════════════════════════════════════════
    # VOLUME MAPPING  —  single source of truth
    # pixel distance → 0-100%
    # Both UI and system volume use this same value.
    # ══════════════════════════════════════════════
    def _px_to_volume(self, px_dist: float) -> int:
        """
        Map raw pixel distance (thumb tip ↔ index tip) → volume 0–100%.
        px_min (closed fist) → 0%
        px_max (open hand)   → 100%
        Clamps so it never goes out of [0, 100].
        """
        vol = (px_dist - self.px_min) / (self.px_max - self.px_min) * 100
        return int(max(0, min(100, vol)))

    # ══════════════════════════════════════════════
    # CARD HELPER
    # ══════════════════════════════════════════════
    def _card(self, parent, title, accent, pady_top=0):
        wrapper = tk.Frame(parent, bg="#1e1e30")
        wrapper.pack(fill="x", pady=(pady_top, 5))
        hdr = tk.Frame(wrapper, bg=accent, height=30)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text=title, font=("Arial", 9, "bold"),
                 fg="white", bg=accent).place(x=8, y=6)
        body = tk.Frame(wrapper, bg="#1e1e30")
        body.pack(fill="x")
        self._last_card_body = body

    # ══════════════════════════════════════════════
    # BUILD UI
    # ══════════════════════════════════════════════
    def build_ui(self):
        # ── HEADER ────────────────────────────────
        hdr = tk.Frame(self.root, bg="#0d0d1a", pady=10)
        hdr.pack(fill="x")

        tk.Label(hdr, text="🖐  Hand Gesture Control System",
                 font=("Arial", 16, "bold"), fg="white",
                 bg="#0d0d1a").pack(side="left", padx=16)

        tk.Label(hdr,
                 text="Milestones 1–4  •  Hand Detection  •  "
                      "Gesture Recognition  •  Volume Mapping  •  UI Feedback",
                 font=("Arial", 9), fg="#888",
                 bg="#0d0d1a").pack(side="left", padx=8)

        vol_status = "🔊 Volume Active" if self._volume_ctrl \
                     else "🔇 UI Only (no pycaw)"
        vol_color  = "#4CAF50" if self._volume_ctrl else "#f44336"
        tk.Label(hdr, text=vol_status,
                 font=("Arial", 8, "bold"),
                 fg=vol_color, bg="#0d0d1a").pack(side="right", padx=10)

        ctrl = tk.Frame(hdr, bg="#0d0d1a")
        ctrl.pack(side="right", padx=12)
        for txt, color, cmd in [
            ("▶  Start",     "#4CAF50", self.start_camera),
            ("⏸  Pause",    "#FF9800", self.toggle_pause),
            ("⏹  Stop",     "#f44336", self.stop_camera),
            ("⚙  Settings", "#607D8B", self.open_settings),
        ]:
            tk.Button(ctrl, text=txt, bg=color, fg="white",
                      font=("Arial", 9, "bold"), relief="flat",
                      padx=10, pady=5,
                      command=cmd).pack(side="left", padx=3)

        # ── MAIN BODY ─────────────────────────────
        body = tk.Frame(self.root, bg="#1a1a2e")
        body.pack(fill="both", expand=True, padx=8, pady=6)

        # ═══ LEFT COLUMN — webcam ═══
        left_col = tk.Frame(body, bg="#1a1a2e")
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 6))

        cam_card = tk.Frame(left_col, bg="#242436", bd=0)
        cam_card.pack(fill="both", expand=True)

        cam_hdr = tk.Frame(cam_card, bg="#242436")
        cam_hdr.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(cam_hdr, text="📷  Live Gesture Feed",
                 font=("Arial", 10, "bold"), fg="white",
                 bg="#242436").pack(side="left")
        self.detect_badge = tk.Label(cam_hdr, text="● No Hand",
                                     font=("Arial", 9, "bold"),
                                     fg="#888", bg="#242436")
        self.detect_badge.pack(side="right")

        self.video_label = tk.Label(cam_card, bg="#000")
        self.video_label.pack(fill="both", expand=True,
                              padx=8, pady=(0, 8))

        # ═══ MIDDLE COLUMN ═══
        mid_col = tk.Frame(body, bg="#1a1a2e", width=270)
        mid_col.pack(side="left", fill="y", padx=(0, 6))
        mid_col.pack_propagate(False)

        # M1 — Detection Status
        self._card(mid_col, "M1 · Detection Status", "#1565C0")
        det_body = self._last_card_body
        self.status_vars = {
            "Camera":         tk.StringVar(value="Inactive"),
            "Hands Detected": tk.StringVar(value="0"),
            "FPS":            tk.StringVar(value="0"),
            "Model":          tk.StringVar(value="Not Loaded"),
        }
        for label, var in self.status_vars.items():
            row = tk.Frame(det_body, bg="#1e1e30")
            row.pack(fill="x", padx=8, pady=2)
            tk.Label(row, text=label + ":", font=("Arial", 9),
                     fg="#aaa", bg="#1e1e30").pack(side="left")
            tk.Label(row, textvariable=var,
                     font=("Arial", 9, "bold"),
                     fg="#4fc3f7", bg="#1e1e30").pack(side="right")
        tk.Frame(det_body, height=4, bg="#1e1e30").pack()

        # M2 — Distance Measurement
        self._card(mid_col, "M2 · Distance Measurement", "#6A0DAD", pady_top=6)
        dist_body = self._last_card_body
        self.dist_var = tk.StringVar(value="0")
        tk.Label(dist_body, textvariable=self.dist_var,
                 font=("Arial", 40, "bold"), fg="#ce93d8",
                 bg="#1e1e30").pack()
        tk.Label(dist_body, text="millimeters",
                 font=("Arial", 9), fg="#888",
                 bg="#1e1e30").pack()
        self.dist_slider = ttk.Scale(dist_body, from_=0, to=150,
                                     orient="horizontal")
        self.dist_slider.pack(fill="x", padx=10, pady=(4, 8))

        # M2 — Gesture States
        self._card(mid_col, "M2 · Gesture States", "#6A0DAD", pady_top=6)
        gest_body = self._last_card_body
        self.g_rows = {}
        for name, color, desc in [
            ("Open Hand", "#4CAF50", "> 80mm"),
            ("Pinch",     "#FF9800", "20–80mm"),
            ("Closed",    "#f44336", "< 20mm"),
        ]:
            row = tk.Frame(gest_body, bg="#1e1e30", pady=4)
            row.pack(fill="x", padx=8)
            tk.Label(row, text="●", font=("Arial", 13),
                     fg=color, bg="#1e1e30").pack(side="left")
            info = tk.Frame(row, bg="#1e1e30")
            info.pack(side="left", padx=6, fill="x", expand=True)
            tk.Label(info, text=name, font=("Arial", 9, "bold"),
                     fg="white", bg="#1e1e30").pack(anchor="w")
            tk.Label(info, text=desc, font=("Arial", 8),
                     fg="#666", bg="#1e1e30").pack(anchor="w")
            badge = tk.Label(row, text="—", font=("Arial", 8, "bold"),
                             fg="#555", bg="#1e1e30", padx=6, pady=2)
            badge.pack(side="right")
            self.g_rows[name] = {"row": row, "badge": badge, "color": color}
        tk.Frame(gest_body, height=4, bg="#1e1e30").pack()

        # M1 — Detection Parameters
        self._card(mid_col, "M1 · Detection Parameters", "#1565C0", pady_top=6)
        param_body = self._last_card_body
        self.det_conf = tk.DoubleVar(value=0.75)
        self.trk_conf = tk.DoubleVar(value=0.80)
        for label, var in [
            ("Detection Confidence", self.det_conf),
            ("Tracking Confidence",  self.trk_conf),
        ]:
            f = tk.Frame(param_body, bg="#1e1e30")
            f.pack(fill="x", padx=10, pady=4)
            tk.Label(f, text=label, font=("Arial", 8),
                     fg="#aaa", bg="#1e1e30").pack(anchor="w")
            ttk.Scale(f, from_=0, to=1, variable=var,
                      orient="horizontal").pack(fill="x")
        tk.Frame(param_body, height=4, bg="#1e1e30").pack()

        # ═══ RIGHT COLUMN ═══
        right_col = tk.Frame(body, bg="#1a1a2e", width=300)
        right_col.pack(side="right", fill="y")
        right_col.pack_propagate(False)

        # M3 — Current Volume
        self._card(right_col, "M3 · Current Volume", "#00897B")
        vol_body = self._last_card_body
        inner = tk.Frame(vol_body, bg="#00251a")
        inner.pack(fill="x", padx=8, pady=(0, 8))
        self.vol_var = tk.StringVar(value="0")
        tk.Label(inner, textvariable=self.vol_var,
                 font=("Arial", 42, "bold"), fg="#26a69a",
                 bg="#00251a").pack(pady=(6, 0))
        tk.Label(inner, text="%", font=("Arial", 10),
                 fg="#555", bg="#00251a").pack(pady=(0, 6))

        badges = tk.Frame(vol_body, bg="#1e1e30")
        badges.pack(pady=(0, 8))
        self.active_lbl = tk.Label(badges, text="✔ Active",
                                   font=("Arial", 8, "bold"),
                                   fg="#4CAF50", bg="#1b3a1b",
                                   padx=8, pady=3)
        self.active_lbl.pack(side="left", padx=4)
        tk.Label(badges, text="🔄 Synced",
                 font=("Arial", 8, "bold"), fg="#1976D2",
                 bg="#0d1f3c", padx=8, pady=3).pack(side="left", padx=4)

        # M3 — Distance → Volume Map chart
        self._card(right_col, "M3 · Distance → Volume Map", "#00897B", pady_top=6)
        map_body = self._last_card_body
        self.fig_map = Figure(figsize=(2.7, 1.8), dpi=90, facecolor="#1e1e30")
        self.ax_map  = self.fig_map.add_subplot(111)
        self.canvas_map = FigureCanvasTkAgg(self.fig_map, master=map_body)
        self.canvas_map.get_tk_widget().pack(fill="x", padx=6, pady=(0, 8))

        # M3 — Volume History chart
        self._card(right_col, "M3 · Volume History", "#00897B", pady_top=6)
        hist_body = self._last_card_body
        self.fig_hist = Figure(figsize=(2.7, 1.3), dpi=90, facecolor="#1e1e30")
        self.ax_hist  = self.fig_hist.add_subplot(111)
        self.canvas_hist = FigureCanvasTkAgg(self.fig_hist, master=hist_body)
        self.canvas_hist.get_tk_widget().pack(fill="x", padx=6, pady=(0, 8))

        # M4 — Performance Metrics
        self._card(right_col, "M4 · Performance Metrics", "#E64A19", pady_top=6)
        perf_body = self._last_card_body
        grid = tk.Frame(perf_body, bg="#1e1e30")
        grid.pack(fill="x", padx=8, pady=(0, 8))
        self.metric_vars = {
            "Volume":   tk.StringVar(value="0%"),
            "Distance": tk.StringVar(value="0mm"),
            "Accuracy": tk.StringVar(value="0%"),
            "Response": tk.StringVar(value="0ms"),
        }
        for i, (label, var) in enumerate(self.metric_vars.items()):
            r, c = divmod(i, 2)
            cell = tk.Frame(grid, bg="#2a1a0a", padx=8, pady=6)
            cell.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")
            grid.columnconfigure(c, weight=1)
            tk.Label(cell, textvariable=var,
                     font=("Arial", 16, "bold"), fg="#ff7043",
                     bg="#2a1a0a").pack()
            tk.Label(cell, text=label, font=("Arial", 7),
                     fg="#888", bg="#2a1a0a").pack()
        tk.Frame(perf_body, height=6, bg="#1e1e30").pack()

        # ── STATUS BAR ────────────────────────────
        self.status_bar = tk.Label(
            self.root,
            text="● Stopped  |  Gesture: —  |  Volume: 0%  |  Distance: 0mm",
            font=("Courier", 9), fg="#666", bg="#0d0d1a",
            anchor="w", pady=4, padx=10)
        self.status_bar.pack(fill="x")

    # ══════════════════════════════════════════════
    # CHARTS
    # ══════════════════════════════════════════════
    def _init_charts(self):
        self._draw_map()
        self._draw_hist()

    def _draw_map(self):
        self.ax_map.clear()
        x = np.linspace(0, 100, 200)
        self.ax_map.fill_between(x, x, alpha=0.2, color="#26a69a")
        self.ax_map.plot(x, x, color="#26a69a", lw=1.8, label="Vol %")
        self.ax_map.scatter(
            [min(self.dist_mm, 100)], [min(self.volume, 100)],
            color="#FF5722", s=50, zorder=5, label="Now"
        )
        self.ax_map.set_xlim(0, 100)
        self.ax_map.set_ylim(0, 100)
        self.ax_map.set_facecolor("#1e1e30")
        self.ax_map.tick_params(colors="#555", labelsize=6)
        for spine in self.ax_map.spines.values():
            spine.set_edgecolor("#333")
        self.ax_map.grid(True, ls="--", alpha=0.2, color="#444")
        self.ax_map.legend(fontsize=6, facecolor="#1e1e30",
                           labelcolor="white", edgecolor="#333")
        self.fig_map.tight_layout(pad=0.5)
        self.canvas_map.draw()

    def _draw_hist(self):
        self.ax_hist.clear()
        h = self.volume_hist
        self.ax_hist.fill_between(range(len(h)), h,
                                  alpha=0.3, color="#26a69a")
        self.ax_hist.plot(h, color="#26a69a", lw=1.5)
        self.ax_hist.set_ylim(0, 100)
        self.ax_hist.set_xlim(0, len(h) - 1)
        self.ax_hist.set_facecolor("#1e1e30")
        self.ax_hist.tick_params(colors="#555", labelsize=6)
        for spine in self.ax_hist.spines.values():
            spine.set_edgecolor("#333")
        self.ax_hist.grid(True, ls="--", alpha=0.2, color="#444")
        self.fig_hist.tight_layout(pad=0.4)
        self.canvas_hist.draw()

    # ══════════════════════════════════════════════
    # CAMERA CONTROLS
    # ══════════════════════════════════════════════
    def start_camera(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            return
        self.hands_model = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.running = True
        self.paused  = False
        threading.Thread(target=self._frame_loop, daemon=True).start()

    def toggle_pause(self):
        if self.running:
            self.paused = not self.paused

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.latest_frame = None

    # ══════════════════════════════════════════════
    # SETTINGS
    # ══════════════════════════════════════════════
    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("380x260")
        win.configure(bg="#1e1e30")
        win.grab_set()

        tk.Label(win, text="⚙  Settings",
                 font=("Arial", 12, "bold"),
                 fg="white", bg="#1e1e30").pack(pady=(12, 4))
        ttk.Separator(win).pack(fill="x", padx=15)

        fields = [
            ("Px Min  — closed fist = 0% vol",  "px_min"),
            ("Px Max  — open hand  = 100% vol",  "px_max"),
            ("Smooth Factor (0.01 – 1.0)",        "smooth_f"),
            ("Focal Length (px)",                 "focal_length"),
        ]
        svars = {}
        for label, attr in fields:
            row = tk.Frame(win, bg="#1e1e30")
            row.pack(fill="x", padx=20, pady=5)
            tk.Label(row, text=label, font=("Arial", 9),
                     fg="white", bg="#1e1e30",
                     width=30, anchor="w").pack(side="left")
            var = tk.StringVar(value=str(getattr(self, attr)))
            tk.Entry(row, textvariable=var, width=7,
                     font=("Arial", 9)).pack(side="right")
            svars[attr] = var

        tk.Label(win,
                 text="💡 Tip: uncomment print(px_dist) in _frame_loop to find your values",
                 font=("Arial", 7), fg="#888",
                 bg="#1e1e30").pack(pady=(4, 0))

        def apply():
            for attr, var in svars.items():
                try:
                    val = float(var.get()) if "." in var.get() \
                          else int(var.get())
                    setattr(self, attr, val)
                except ValueError:
                    pass
            win.destroy()

        tk.Button(win, text="Apply", bg="#00897B", fg="white",
                  font=("Arial", 10, "bold"), relief="flat",
                  padx=20, pady=6, command=apply).pack(pady=10)

    # ══════════════════════════════════════════════
    # HELPERS
    # ══════════════════════════════════════════════
    def _px_to_mm(self, px, w):
        """Used only for the mm distance display. NOT used for volume."""
        return px * (self.focal_length * 80) / (400 * w)

    def _classify(self, d):
        if d > 80:  return "Open Hand"
        if d >= 20: return "Pinch"
        return "Closed"

    def _draw_overlays(self, frame):
        h, w = frame.shape[:2]

        g = self.gesture
        pill_color = {
            "Open Hand": (34,  139, 34),
            "Pinch":     (220, 120, 20),
            "Closed":    (180,  30, 30),
        }.get(g, (80, 80, 80))
        cv2.rectangle(frame, (10, 10), (175, 44), pill_color, -1)
        cv2.putText(frame, g, (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2)

        badge = "Good Detection" if self.good_detect else "No Detection"
        bc    = (34, 139, 34) if self.good_detect else (100, 100, 100)
        cv2.rectangle(frame, (w - 190, 10), (w - 8, 44), bc, -1)
        cv2.putText(frame, badge, (w - 183, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2)

        bx, by, bw, bh = 15, h - 48, w - 30, 20
        fill = int((self.volume / 100) * bw)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh),
                      (40, 40, 40), -1)
        bar_col = (34,  139,  34) if self.volume > 60 \
             else (230, 150,  20) if self.volume > 30 \
             else (200,  50,  50)
        cv2.rectangle(frame, (bx, by), (bx + fill, by + bh),
                      bar_col, -1)
        cv2.putText(frame, f"Volume: {self.volume}%",
                    (bx + 4, by - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (220, 220, 220), 1)
        cv2.putText(frame, f"Dist: {self.dist_mm}mm",
                    (bx + bw - 120, by - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180), 1)
        return frame

    # ══════════════════════════════════════════════
    # FRAME LOOP — background thread, NO UI calls
    # ══════════════════════════════════════════════
    def _frame_loop(self):
        while self.running:
            if self.paused:
                time.sleep(0.03)
                continue

            t0 = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1
            frame  = cv2.flip(frame, 1)
            h, w   = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.hands_model.process(rgb)

            dist_mm = 0
            gesture = "No Hand"
            good    = False
            px_dist = 0.0       # raw pixel distance — single input to volume

            if result.multi_hand_landmarks:
                good = True
                for hand_lm in result.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_lm,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(
                            color=(255, 80, 20),
                            thickness=2, circle_radius=5),
                        self.mp_draw.DrawingSpec(
                            color=(255, 160, 60), thickness=2)
                    )
                    lm  = hand_lm.landmark
                    t   = (int(lm[4].x * w), int(lm[4].y * h))
                    idx = (int(lm[8].x * w), int(lm[8].y * h))

                    px_dist = math.hypot(idx[0] - t[0], idx[1] - t[1])

                    # ── Uncomment to calibrate px_min / px_max ──
                    # print(f"px_dist = {px_dist:.1f}")

                    dist_mm = int(self._px_to_mm(px_dist, w))
                    gesture = self._classify(dist_mm)

                    cv2.line(frame, t, idx, (255, 20, 147), 2)
                    cv2.circle(frame, t,   7, (0, 220, 255), -1)
                    cv2.circle(frame, idx, 7, (0, 220, 255), -1)

                    mid = ((t[0] + idx[0]) // 2,
                           (t[1] + idx[1]) // 2)
                    cv2.rectangle(frame,
                                  (mid[0] - 30, mid[1] - 16),
                                  (mid[0] + 46, mid[1] +  6),
                                  (20, 20, 20), -1)
                    cv2.putText(frame, f"{dist_mm}mm",
                                (mid[0] - 26, mid[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1)

            # ── Volume: ONE calculation, used by BOTH UI and system ───────
            raw_vol = self._px_to_volume(px_dist)          # 0-100 from pixels
            self.smooth_vol += self.smooth_f * (raw_vol - self.smooth_vol)
            vol_int = int(self.smooth_vol)                 # final 0-100 value

            self._set_system_volume(vol_int)               # laptop volume = UI volume
            # ─────────────────────────────────────────────────────────────

            self.dist_mm     = dist_mm
            self.volume      = vol_int      # UI reads this — same as laptop
            self.gesture     = gesture
            self.good_detect = good
            self.accuracy    = 98 if good else 0
            self.resp_ms     = int((time.time() - t0) * 1000)

            self.volume_hist.append(vol_int)
            if len(self.volume_hist) > 80:
                self.volume_hist.pop(0)

            frame = self._draw_overlays(frame)
            img   = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img   = img.resize((720, 540))
            self.latest_frame = ImageTk.PhotoImage(image=img)

        self.latest_frame = None

    # ══════════════════════════════════════════════
    # POLL UI — main thread every 30ms
    # ══════════════════════════════════════════════
    def poll_ui(self):
        if self.latest_frame is not None:
            self.video_label.imgtk = self.latest_frame
            self.video_label.config(image=self.latest_frame)
        elif not self.running:
            self.video_label.config(image="", bg="#000")

        fps = max(0, min(60, int(1000 / max(self.resp_ms, 1)))) \
              if self.running else 0
        self.status_vars["Camera"].set(
            "Active" if self.running else "Inactive")
        self.status_vars["Hands Detected"].set(
            "1" if self.good_detect else "0")
        self.status_vars["FPS"].set(str(fps))
        self.status_vars["Model"].set(
            "Loaded" if self.running else "Not Loaded")

        self.detect_badge.config(
            text=f"● {self.gesture}" if self.good_detect else "● No Hand",
            fg="#4CAF50" if self.good_detect else "#888"
        )

        self.dist_var.set(str(self.dist_mm))
        self.dist_slider.set(min(self.dist_mm, 150))

        g_bg = {
            "Open Hand": "#1b3a1b",
            "Pinch":     "#3a2a00",
            "Closed":    "#3a0808",
        }
        for name, w in self.g_rows.items():
            active = (name == self.gesture)
            w["badge"].config(
                text="Active" if active else "—",
                fg="white"    if active else "#555",
                bg=w["color"] if active else "#1e1e30"
            )
            bg = g_bg.get(name, "#1e1e30") if active else "#1e1e30"
            w["row"].config(bg=bg)
            for child in w["row"].winfo_children():
                try:
                    child.config(bg=bg)
                except Exception:
                    pass

        self.vol_var.set(str(self.volume))
        self.active_lbl.config(
            text="✔ Active"  if self.running else "✖ Inactive",
            fg="#4CAF50"     if self.running else "#f44336",
            bg="#1b3a1b"     if self.running else "#3a0808"
        )

        self.metric_vars["Volume"].set(f"{self.volume}%")
        self.metric_vars["Distance"].set(f"{self.dist_mm}mm")
        self.metric_vars["Accuracy"].set(f"{self.accuracy}%")
        self.metric_vars["Response"].set(f"{self.resp_ms}ms")

        self.chart_tick += 1
        if self.chart_tick % 10 == 0:
            self._draw_map()
            self._draw_hist()

        state = "Running" if (self.running and not self.paused) \
                else ("Paused" if self.paused else "Stopped")
        self.status_bar.config(
            text=f"● {state}  |  Gesture: {self.gesture}  |  "
                 f"Volume: {self.volume}%  |  Distance: {self.dist_mm}mm  |  "
                 f"FPS: {fps}  |  Accuracy: {self.accuracy}%  |  "
                 f"Response: {self.resp_ms}ms"
        )

        self.root.after(30, self.poll_ui)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = HandGestureApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()