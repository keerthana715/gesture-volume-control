import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import math
import threading
import time
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

class VolumeMappingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Milestone 3: Volume Mapping and Control Module")
        self.root.configure(bg="#1a1a2e")
        self.root.geometry("1250x780")

        self.cap          = None
        self.running      = False
        self.paused       = False

        self.mp_hands     = mp.solutions.hands
        self.mp_draw      = mp.solutions.drawing_utils
        self.hands_model  = None

        self.current_volume = 0
        self.current_dist   = 0
        self.max_dist_mm    = 100
        self.smooth_factor  = 0.15
        self.volume_history = [0] * 60
        self.focal_length   = 800
        self.smooth_vol     = 0.0
        self.frame_count    = 0
        self.chart_tick     = 0

        self.latest_frame   = None
        self.latest_vol     = 0
        self.latest_dist    = 0
        self.latest_gesture = "No Hand"

        self.volume_ctrl = None
        self._init_system_volume()

        self.build_ui()
        self.update_chart()
        self.update_history_chart()
        self.poll_ui()

    # ──────────────────────────────────────────────
    # System Volume (Windows pycaw — optional)
    # ──────────────────────────────────────────────
    def _init_system_volume(self):
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices   = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self.volume_ctrl = cast(interface, POINTER(IAudioEndpointVolume))
        except Exception:
            self.volume_ctrl = None

    def set_system_volume(self, vol_pct):
        if self.volume_ctrl:
            try:
                self.volume_ctrl.SetMasterVolumeLevelScalar(vol_pct / 100.0, None)
            except Exception:
                pass

    # ──────────────────────────────────────────────
    # FINGER COUNTING
    # ──────────────────────────────────────────────
    def count_fingers(self, hand_landmarks, handedness="Right"):
        lm           = hand_landmarks.landmark
        finger_tips  = [8, 12, 16, 20]
        finger_bases = [6, 10, 14, 18]
        fingers_up   = []

        # Thumb — x-axis comparison
        if handedness == "Right":
            fingers_up.append(1 if lm[4].x < lm[3].x else 0)
        else:
            fingers_up.append(1 if lm[4].x > lm[3].x else 0)

        # 4 fingers — tip y < base y = finger up
        for tip, base in zip(finger_tips, finger_bases):
            fingers_up.append(1 if lm[tip].y < lm[base].y else 0)

        return fingers_up   # [thumb, index, middle, ring, pinky]

    # ──────────────────────────────────────────────
    # GESTURE DETECTION
    # ──────────────────────────────────────────────
    def detect_gesture(self, hand_landmarks, handedness="Right"):
        fingers = self.count_fingers(hand_landmarks, handedness)
        total   = sum(fingers)
        thumb, index, middle, ring, pinky = fingers

        # Open Hand  → Unmute
        if total == 5:
            return "Open Hand",     "🔊 UNMUTE",  "#4CAF50", (34,  180,  34)

        # Closed Fist → Mute
        if total == 0:
            return "Closed Fist",   "🔇 MUTE",    "#f44336", (180,  30,  30)

        # Peace / 2 fingers
        if index==1 and middle==1 and ring==0 and pinky==0 and thumb==0:
            return "Peace",         "✌ PEACE",   "#1976D2", (30,  120, 220)

        # Three fingers
        if index==1 and middle==1 and ring==1 and pinky==0 and thumb==0:
            return "Three Fingers", "🤟 THREE",   "#9C27B0", (160,  40, 220)

        # Thumbs up
        if thumb==1 and index==0 and middle==0 and ring==0 and pinky==0:
            return "Thumbs Up",     "👍 GOOD",    "#FF9800", (220, 140,  20)

        # Pinch
        lm   = hand_landmarks.landmark
        dist = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
        if dist < 0.07:
            return "Pinch",         "👌 PINCH",   "#00897B", (0,   150, 130)

        # One finger
        if total == 1 and index == 1:
            return "One Finger",    "☝ ONE",      "#00BCD4", (0,   180, 200)

        # Four fingers
        if total == 4 and thumb == 0:
            return "Four Fingers",  "🖖 FOUR",    "#009688", (0,   160, 140)

        return "Unknown", "? UNKNOWN", "#888888", (100, 100, 100)

    # ──────────────────────────────────────────────
    # BUILD UI
    # ──────────────────────────────────────────────
    def build_ui(self):
        # ── Title bar ─────────────────────────────
        title_frame = tk.Frame(self.root, bg="#00897B", pady=10)
        title_frame.pack(fill="x")

        tk.Label(title_frame,
                 text="Volume Mapping and Control Module",
                 font=("Arial", 13, "bold"), fg="white",
                 bg="#00897B").pack(anchor="w", padx=15)

        tk.Label(title_frame,
                 text="Module: Volume Mapping and Control Module  •  Distance to volume level "
                      "mapping (0-100%)  •  Smooth volume control transitions  •  "
                      "Real-time gesture-based volume adjustment",
                 font=("Arial", 9), fg="#E0F2F1", bg="#00897B",
                 wraplength=1200, justify="left").pack(anchor="w", padx=15)

        # ── Sub-header ────────────────────────────
        sub = tk.Frame(self.root, bg="#f5f5f5", pady=6)
        sub.pack(fill="x")

        tk.Label(sub, text="Volume Control Interface",
                 font=("Arial", 11, "bold"),
                 bg="#f5f5f5").pack(side="left", padx=15)

        btn_f = tk.Frame(sub, bg="#f5f5f5")
        btn_f.pack(side="right", padx=10)

        for txt, color, cmd in [
            ("▶  Start",     "#4CAF50", self.start_camera),
            ("⏸  Pause",    "#FF9800", self.toggle_pause),
            ("⚙  Settings", "#607D8B", self.open_settings),
        ]:
            tk.Button(btn_f, text=txt, bg=color, fg="white",
                      font=("Arial", 9, "bold"), relief="flat",
                      padx=10, pady=4, command=cmd).pack(side="left", padx=3)

        # ── Main body ─────────────────────────────
        content = tk.Frame(self.root, bg="#eceff1")
        content.pack(fill="both", expand=True, padx=10, pady=8)

        # ═══ LEFT — large webcam ═════════════════
        left = tk.Frame(content, bg="white", relief="flat", bd=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        cam_hdr = tk.Frame(left, bg="white")
        cam_hdr.pack(fill="x", padx=10, pady=(8, 4))

        tk.Label(cam_hdr, text="📷  Live Camera Feed",
                 font=("Arial", 10, "bold"),
                 bg="white").pack(side="left")

        self.detect_badge = tk.Label(cam_hdr, text="● No Hand",
                                     font=("Arial", 9, "bold"),
                                     fg="#888", bg="white")
        self.detect_badge.pack(side="right")

        # Webcam fills entire left panel
        self.video_label = tk.Label(left, bg="#111111",
                                    width=700, height=460)
        self.video_label.pack(fill="both", expand=True,
                              padx=8, pady=(0, 4))

        # Gesture legend strip
        leg = tk.Frame(left, bg="#f0f0f0", relief="flat", bd=1)
        leg.pack(fill="x", padx=8, pady=(0, 8))

        tk.Label(leg, text="Gestures →",
                 font=("Arial", 8, "bold"),
                 fg="#555", bg="#f0f0f0").pack(side="left", padx=8, pady=4)

        for emoji, lbl, col in [
            ("🔊", "Open=Unmute",  "#4CAF50"),
            ("🔇", "Fist=Mute",    "#f44336"),
            ("✌",  "2=Peace",      "#1976D2"),
            ("🤟", "3=Three",      "#9C27B0"),
            ("👍", "Thumb=Good",   "#FF9800"),
            ("👌", "Pinch",        "#00897B"),
        ]:
            tk.Label(leg, text=f"{emoji} {lbl}",
                     font=("Arial", 8), fg=col,
                     bg="#f0f0f0").pack(side="left", padx=5, pady=4)

        # ═══ RIGHT PANEL ═════════════════════════
        right = tk.Frame(content, bg="#eceff1", width=340)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # ── Current Volume ──
        vol_card = tk.Frame(right, bg="white", relief="flat", bd=1)
        vol_card.pack(fill="x", pady=(0, 6))

        tk.Label(vol_card, text="🔊  Current Volume",
                 font=("Arial", 10, "bold"),
                 bg="white").pack(anchor="w", padx=12, pady=(8, 4))

        vol_inner = tk.Frame(vol_card, bg="#E0F7FA")
        vol_inner.pack(fill="x", padx=12, pady=(0, 6))

        self.vol_var = tk.StringVar(value="0")
        tk.Label(vol_inner, textvariable=self.vol_var,
                 font=("Arial", 44, "bold"), fg="#00897B",
                 bg="#E0F7FA").pack(pady=(6, 0))
        tk.Label(vol_inner, text="%",
                 font=("Arial", 10), fg="#555",
                 bg="#E0F7FA").pack(pady=(0, 6))

        badge_row = tk.Frame(vol_card, bg="white")
        badge_row.pack(pady=(0, 8))

        self.active_badge = tk.Label(badge_row, text="✔  Active",
                                     font=("Arial", 9, "bold"),
                                     fg="#4CAF50", bg="#E8F5E9",
                                     padx=10, pady=3)
        self.active_badge.pack(side="left", padx=6)

        self.sync_badge = tk.Label(badge_row, text="🔄  Synced",
                                   font=("Arial", 9, "bold"),
                                   fg="#1976D2", bg="#E3F2FD",
                                   padx=10, pady=3)
        self.sync_badge.pack(side="left", padx=6)

        # ── Detected Gesture (small card) ──
        gest_card = tk.Frame(right, bg="white", relief="flat", bd=1)
        gest_card.pack(fill="x", pady=(0, 6))

        tk.Label(gest_card, text="🤚  Detected Gesture",
                 font=("Arial", 10, "bold"),
                 bg="white").pack(anchor="w", padx=12, pady=(6, 2))

        gest_row = tk.Frame(gest_card, bg="white")
        gest_row.pack(fill="x", padx=12, pady=(0, 8))

        self.gest_emoji_var = tk.StringVar(value="—")
        self.gest_label_var = tk.StringVar(value="No Hand Detected")

        self.gest_emoji_lbl = tk.Label(gest_row,
                                       textvariable=self.gest_emoji_var,
                                       font=("Arial", 26),
                                       bg="white", fg="#333")
        self.gest_emoji_lbl.pack(side="left", padx=(0, 10))

        self.gest_name_lbl = tk.Label(gest_row,
                                      textvariable=self.gest_label_var,
                                      font=("Arial", 13, "bold"),
                                      bg="white", fg="#00897B",
                                      anchor="w")
        self.gest_name_lbl.pack(side="left", fill="x", expand=True)

        # ── Distance → Volume Map  (same size as history) ──
        map_card = tk.Frame(right, bg="white", relief="flat", bd=1)
        map_card.pack(fill="x", pady=(0, 6))

        tk.Label(map_card, text="↗  Distance to Volume Mapping",
                 font=("Arial", 10, "bold"),
                 bg="white").pack(anchor="w", padx=12, pady=(8, 0))

        # Fixed figsize so both charts are identical
        self.fig_map = Figure(figsize=(3.2, 2.0), dpi=88, facecolor="white")
        self.ax_map  = self.fig_map.add_subplot(111)
        self.canvas_map = FigureCanvasTkAgg(self.fig_map, master=map_card)
        self.canvas_map.get_tk_widget().pack(fill="x", padx=8, pady=(4, 8))

        # ── Volume History  (same size as map) ──
        hist_card = tk.Frame(right, bg="white", relief="flat", bd=1)
        hist_card.pack(fill="x", pady=(0, 6))

        tk.Label(hist_card, text="🕐  Volume History",
                 font=("Arial", 10, "bold"),
                 bg="white").pack(anchor="w", padx=12, pady=(8, 0))

        # Same figsize as map chart
        self.fig_hist = Figure(figsize=(3.2, 2.0), dpi=88, facecolor="white")
        self.ax_hist  = self.fig_hist.add_subplot(111)
        self.canvas_hist = FigureCanvasTkAgg(self.fig_hist, master=hist_card)
        self.canvas_hist.get_tk_widget().pack(fill="x", padx=8, pady=(4, 8))

    # ──────────────────────────────────────────────
    # CHARTS (both same size via figsize above)
    # ──────────────────────────────────────────────
    def update_chart(self):
        self.ax_map.clear()
        x = np.linspace(0, 100, 300)
        self.ax_map.fill_between(x, x, alpha=0.18, color="#00897B")
        self.ax_map.plot(x, x, color="#00897B", linewidth=2.0,
                         label="Volume %")
        self.ax_map.scatter(
            [min(self.current_dist,   100)],
            [min(self.current_volume, 100)],
            color="#FF5722", s=55, zorder=5, label="Current Position"
        )
        self.ax_map.set_xlim(0, 100)
        self.ax_map.set_ylim(0, 100)
        self.ax_map.set_xlabel("Distance (mm)", fontsize=7)
        self.ax_map.set_ylabel("Volume (%)",    fontsize=7)
        self.ax_map.tick_params(labelsize=6)
        self.ax_map.grid(True, linestyle="--", alpha=0.4, color="#b0bec5")
        self.ax_map.legend(fontsize=6, loc="upper left")
        self.ax_map.set_facecolor("#FAFAFA")
        self.fig_map.tight_layout(pad=0.8)
        self.canvas_map.draw()

    def update_history_chart(self):
        self.ax_hist.clear()
        h = self.volume_history
        self.ax_hist.fill_between(range(len(h)), h,
                                   alpha=0.3, color="#00897B")
        self.ax_hist.plot(h, color="#00897B", linewidth=1.8)
        self.ax_hist.set_ylim(0, 100)
        self.ax_hist.set_xlim(0, len(h) - 1)
        self.ax_hist.set_xlabel("Frames", fontsize=7)
        self.ax_hist.set_ylabel("Volume (%)", fontsize=7)
        self.ax_hist.tick_params(labelsize=6)
        self.ax_hist.set_facecolor("#FAFAFA")
        self.ax_hist.grid(True, linestyle="--", alpha=0.3, color="#b0bec5")
        self.fig_hist.tight_layout(pad=0.8)
        self.canvas_hist.draw()

    # ──────────────────────────────────────────────
    # CAMERA CONTROLS
    # ──────────────────────────────────────────────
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
        self.active_badge.config(text="✔  Active",
                                  fg="#4CAF50", bg="#E8F5E9")
        threading.Thread(target=self.update_frame, daemon=True).start()

    def toggle_pause(self):
        if self.running:
            self.paused = not self.paused

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()

    # ──────────────────────────────────────────────
    # SETTINGS
    # ──────────────────────────────────────────────
    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("320x200")
        win.configure(bg="white")
        win.grab_set()

        tk.Label(win, text="⚙  Settings",
                 font=("Arial", 12, "bold"),
                 bg="white").pack(pady=(12, 4))
        ttk.Separator(win, orient="horizontal").pack(fill="x", padx=15)

        fields = [
            ("Max Distance (mm)",        "max_dist_mm"),
            ("Smooth Factor (0.01–1.0)", "smooth_factor"),
            ("Focal Length (px)",         "focal_length"),
        ]
        s_vars = {}
        for label, attr in fields:
            row = tk.Frame(win, bg="white")
            row.pack(fill="x", padx=20, pady=5)
            tk.Label(row, text=label, font=("Arial", 9),
                     bg="white", width=26, anchor="w").pack(side="left")
            var = tk.StringVar(value=str(getattr(self, attr)))
            tk.Entry(row, textvariable=var, width=8,
                     font=("Arial", 9)).pack(side="right")
            s_vars[attr] = var

        def apply():
            for attr, var in s_vars.items():
                try:
                    val = float(var.get()) if "." in var.get() \
                          else int(var.get())
                    setattr(self, attr, val)
                except ValueError:
                    pass
            win.destroy()

        tk.Button(win, text="Apply", bg="#00897B", fg="white",
                  font=("Arial", 10, "bold"), relief="flat",
                  padx=20, pady=6, command=apply).pack(pady=12)

    # ──────────────────────────────────────────────
    # HELPERS
    # ──────────────────────────────────────────────
    def px_to_mm(self, px_dist, frame_width):
        return px_dist * (self.focal_length * 80) / (400 * frame_width)

    # ──────────────────────────────────────────────
    # POLL UI — main thread every 30ms (NO jitter)
    # ──────────────────────────────────────────────
    def poll_ui(self):
        # Video — fills the left panel dynamically
        if self.latest_frame is not None:
            self.video_label.imgtk = self.latest_frame
            self.video_label.config(image=self.latest_frame)
        elif not self.running:
            self.video_label.config(image="", bg="#111111")

        # Volume number
        self.vol_var.set(str(self.latest_vol))

        # Detection badge
        g = self.latest_gesture
        self.detect_badge.config(
            text=f"● {g}" if g != "No Hand" else "● No Hand",
            fg="#4CAF50" if g != "No Hand" else "#888"
        )

        # Gesture panel
        info_map = {
            "Open Hand":     ("🔊", "UNMUTE",           "#4CAF50"),
            "Closed Fist":   ("🔇", "MUTE",             "#f44336"),
            "Peace":         ("✌",  "PEACE ✌",          "#1976D2"),
            "Three Fingers": ("🤟", "THREE FINGERS",    "#9C27B0"),
            "Thumbs Up":     ("👍", "GOOD / APPROVE",   "#FF9800"),
            "Pinch":         ("👌", "PINCH",             "#00897B"),
            "One Finger":    ("☝",  "ONE",               "#00BCD4"),
            "Four Fingers":  ("🖖", "FOUR FINGERS",     "#009688"),
            "No Hand":       ("—",  "No Hand Detected", "#888888"),
            "Unknown":       ("?",  "Unknown Gesture",  "#888888"),
        }
        emoji, label, color = info_map.get(g, ("?", g, "#888"))
        self.gest_emoji_var.set(emoji)
        self.gest_label_var.set(label)
        self.gest_emoji_lbl.config(fg=color)
        self.gest_name_lbl.config(fg=color)

        # Active / Synced badges
        self.active_badge.config(
            text="✔  Active"   if self.running else "✖  Inactive",
            fg="#4CAF50"       if self.running else "#f44336",
            bg="#E8F5E9"       if self.running else "#FFEBEE"
        )

        # Charts refresh every 10 polls (~300ms) — no jitter
        self.chart_tick += 1
        if self.chart_tick % 10 == 0:
            self.update_chart()
            self.update_history_chart()

        self.root.after(30, self.poll_ui)

    # ──────────────────────────────────────────────
    # FRAME LOOP — background thread, NEVER touches UI
    # ──────────────────────────────────────────────
    def update_frame(self):
        while self.running:
            if self.paused:
                time.sleep(0.03)
                continue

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

            if result.multi_hand_landmarks:
                for hi, hand_lm in enumerate(result.multi_hand_landmarks):

                    # Handedness
                    hand_side = "Right"
                    if result.multi_handedness:
                        try:
                            hand_side = result.multi_handedness[hi]\
                                .classification[0].label
                        except Exception:
                            pass

                    # Draw landmarks
                    self.mp_draw.draw_landmarks(
                        frame, hand_lm,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(
                            color=(0, 180, 150), thickness=2, circle_radius=4),
                        self.mp_draw.DrawingSpec(
                            color=(0, 180, 150), thickness=2)
                    )

                    lm  = hand_lm.landmark
                    t   = (int(lm[4].x * w), int(lm[4].y * h))
                    idx = (int(lm[8].x * w), int(lm[8].y * h))

                    px_dist = math.hypot(idx[0]-t[0], idx[1]-t[1])
                    dist_mm = int(self.px_to_mm(px_dist, w))

                    # Thumb-index line
                    cv2.line(frame, t, idx, (255, 20, 147), 2)
                    cv2.circle(frame, t,   6, (255, 20, 147), -1)
                    cv2.circle(frame, idx, 6, (255, 20, 147), -1)

                    # Distance label at midpoint
                    mid = ((t[0]+idx[0])//2, (t[1]+idx[1])//2)
                    cv2.rectangle(frame,
                                  (mid[0]-28, mid[1]-16),
                                  (mid[0]+44, mid[1]+6),
                                  (20, 20, 20), -1)
                    cv2.putText(frame, f"{dist_mm}mm",
                                (mid[0]-24, mid[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1, cv2.LINE_AA)

                    # Detect gesture
                    gesture, symbol, _, bgr_color = self.detect_gesture(
                        hand_lm, hand_side)

                    # Gesture pill — top left of frame
                    cv2.rectangle(frame, (8, 8), (250, 50), bgr_color, -1)
                    cv2.putText(frame, symbol,
                                (14, 38),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                                (255, 255, 255), 2, cv2.LINE_AA)

                    # Volume smoothing
                    raw_vol          = min(max(
                        dist_mm / self.max_dist_mm * 100, 0), 100)
                    self.smooth_vol += self.smooth_factor * \
                                       (raw_vol - self.smooth_vol)
                    vol_int          = int(self.smooth_vol)

                    # Volume bar — bottom of frame
                    bx, by = 10, h - 44
                    bw, bh = w - 20, 20
                    fill   = int((vol_int / 100) * bw)
                    cv2.rectangle(frame,
                                  (bx, by), (bx+bw, by+bh),
                                  (40, 40, 40), -1)
                    bar_col = (34,139,34)  if vol_int > 60 \
                         else (230,150,20) if vol_int > 30 \
                         else (200, 50,50)
                    cv2.rectangle(frame,
                                  (bx, by), (bx+fill, by+bh),
                                  bar_col, -1)
                    cv2.putText(frame,
                                f"Volume: {vol_int}%   |   Dist: {dist_mm}mm",
                                (bx+4, by-7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (220, 220, 220), 1, cv2.LINE_AA)

                    self.latest_vol     = vol_int
                    self.current_volume = vol_int
                    self.current_dist   = dist_mm
                    self.set_system_volume(vol_int)

            else:
                # No hand — fade volume smoothly to 0
                self.smooth_vol    += self.smooth_factor * \
                                      (0 - self.smooth_vol)
                self.latest_vol     = int(self.smooth_vol)
                self.current_volume = int(self.smooth_vol)

            self.latest_dist    = dist_mm
            self.latest_gesture = gesture

            self.volume_history.append(self.latest_vol)
            if len(self.volume_history) > 60:
                self.volume_history.pop(0)

            self.set_system_volume(self.latest_vol)

            # Resize to fill left panel dynamically
            lw = self.video_label.winfo_width()
            lh = self.video_label.winfo_height()
            if lw > 10 and lh > 10:
                display = cv2.resize(frame, (lw, lh))
            else:
                display = cv2.resize(frame, (700, 460))

            img   = Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
            self.latest_frame = ImageTk.PhotoImage(image=img)

        self.latest_frame = None
        self.active_badge.config(text="✖  Inactive",
                                  fg="#f44336", bg="#FFEBEE")

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = VolumeMappingApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
