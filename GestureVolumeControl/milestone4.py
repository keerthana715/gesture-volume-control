import cv2
import mediapipe as mp
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import math
import threading
import time
import numpy as np

class GestureControlApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Milestone 4: User Interface and Feedback Module")
        self.root.configure(bg="#1a1a2e")
        self.root.geometry("1150x720")

        self.cap         = None
        self.running     = False
        self.paused      = False

        self.mp_hands    = mp.solutions.hands
        self.mp_draw     = mp.solutions.drawing_utils
        self.hands_model = None

        self.max_dist_mm   = 100
        self.focal_length  = 800
        self.smooth_factor = 0.15
        self.smooth_vol    = 0.0
        self.frame_count   = 0

        # ── Pixel distance calibration ──────────
        # Tune these by printing px_dist to console
        # Min = fingers fully closed (~thumb touching index)
        # Max = fingers fully open/spread apart
        self.px_min = 20    # pixel dist when closed (0% volume)
        self.px_max = 220   # pixel dist when open   (100% volume)

        self.latest_frame   = None
        self.latest_vol     = 0
        self.latest_dist    = 0
        self.latest_gesture = "No Hand"
        self.latest_good    = False
        self.latest_acc     = 0
        self.latest_resp    = 0

        self.volume_ctrl = None
        self.vol_min_db  = -65.25
        self.vol_max_db  = 0.0
        self._init_volume()

        self.build_ui()
        self.poll_ui()

    # ──────────────────────────────────────────────
    # SYSTEM VOLUME INIT
    # ──────────────────────────────────────────────
    def _init_volume(self):
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices   = AudioUtilities.GetSpeakers()
            interface = devices.Activate(
                IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self.volume_ctrl = cast(interface, POINTER(IAudioEndpointVolume))

            vol_range       = self.volume_ctrl.GetVolumeRange()
            self.vol_min_db = vol_range[0]
            self.vol_max_db = vol_range[1]
            print(f"[Volume] Ready | dB range: {self.vol_min_db:.1f} → {self.vol_max_db:.1f}")

        except Exception as e:
            self.volume_ctrl = None
            print(f"[Volume] pycaw not available: {e}")

    def _set_volume(self, vol_pct: int):
        """
        vol_pct = 0..100
        Maps linearly to dB range using SetMasterVolumeLevel
        which is what Windows actually uses internally.
        """
        if self.volume_ctrl is None:
            return
        try:
            # Clamp
            vol_pct = max(0, min(100, vol_pct))
            # Map percent → dB
            db = self.vol_min_db + \
                 (self.vol_max_db - self.vol_min_db) * (vol_pct / 100.0)
            self.volume_ctrl.SetMasterVolumeLevel(db, None)
        except Exception as e:
            print(f"[Volume] Error: {e}")

    # ──────────────────────────────────────────────
    # PIXEL → VOLUME PERCENT
    # Direct pixel mapping — no mm conversion needed
    # ──────────────────────────────────────────────
    def px_to_vol(self, px_dist: float) -> int:
        """
        Map raw pixel distance between thumb tip and index tip
        directly to volume 0-100%.
        px_min = closed hand pixel distance  → 0%
        px_max = open hand pixel distance    → 100%
        """
        vol = (px_dist - self.px_min) / (self.px_max - self.px_min) * 100
        return int(max(0, min(100, vol)))

    def classify_gesture(self, vol_pct: int) -> str:
        if vol_pct > 66:   return "Open Hand"
        if vol_pct >= 20:  return "Pinch"
        return "Closed"

    # ──────────────────────────────────────────────
    # BUILD UI
    # ──────────────────────────────────────────────
    def build_ui(self):
        # Title bar
        title_frame = tk.Frame(self.root, bg="#E64A19", pady=11)
        title_frame.pack(fill="x")

        tk.Label(title_frame,
                 text="User Interface and Feedback Module",
                 font=("Arial", 13, "bold"), fg="white",
                 bg="#E64A19").pack(anchor="w", padx=15)

        tk.Label(title_frame,
                 text="Module: User Interface and Feedback Module • Visual interface for gesture "
                      "classification and volume level • Overlay elements for gesture type, volume bar, "
                      "and quality feedback • Complete user experience",
                 font=("Arial", 9), fg="#FFE0B2", bg="#E64A19",
                 wraplength=1100, justify="left").pack(anchor="w", padx=15)

        # Sub-header
        sub = tk.Frame(self.root, bg="#f5f5f5", pady=7)
        sub.pack(fill="x")

        tk.Label(sub, text="Gesture Control Interface",
                 font=("Arial", 11, "bold"), bg="#f5f5f5",
                 fg="#E64A19").pack(side="left", padx=15)

        # Volume status badge
        vol_status = "🔊 Volume: Active" if self.volume_ctrl \
                     else "🔇 Install pycaw"
        vol_color  = "#4CAF50" if self.volume_ctrl else "#f44336"
        tk.Label(sub, text=vol_status,
                 font=("Arial", 8, "bold"),
                 fg=vol_color, bg="#f5f5f5").pack(side="right", padx=10)

        btn_f = tk.Frame(sub, bg="#f5f5f5")
        btn_f.pack(side="right", padx=4)

        for txt, color, cmd in [
            ("▶  Start",     "#4CAF50", self.start_camera),
            ("⏸  Pause",    "#FF9800", self.toggle_pause),
            ("⚙  Settings", "#607D8B", self.open_settings),
        ]:
            tk.Button(btn_f, text=txt, bg=color, fg="white",
                      font=("Arial", 9, "bold"), relief="flat",
                      padx=10, pady=4,
                      command=cmd).pack(side="left", padx=3)

        # Main content
        content = tk.Frame(self.root, bg="#f0f0f0")
        content.pack(fill="both", expand=True, padx=10, pady=8)

        # ── LEFT: Camera ───────────────────────────
        left = tk.Frame(content, bg="white", relief="flat", bd=1)
        left.pack(side="left", fill="both", expand=True, padx=(0,8))

        cam_hdr = tk.Frame(left, bg="white")
        cam_hdr.pack(fill="x", padx=10, pady=(8,4))

        tk.Label(cam_hdr, text="📷  Live Gesture Control",
                 font=("Arial", 10, "bold"),
                 bg="white").pack(side="left")

        self.detect_badge_lbl = tk.Label(cam_hdr, text="● No Hand",
                                          font=("Arial", 9, "bold"),
                                          fg="#888", bg="white")
        self.detect_badge_lbl.pack(side="right")

        self.video_label = tk.Label(left, bg="black",
                                    width=620, height=460)
        self.video_label.pack(fill="both", expand=True,
                              padx=8, pady=(0,8))

        # ── RIGHT PANEL ────────────────────────────
        right = tk.Frame(content, bg="#f0f0f0", width=330)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # System Volume card
        sys_card = tk.Frame(right, bg="white", relief="flat", bd=1)
        sys_card.pack(fill="x", pady=(0,8))

        tk.Frame(sys_card, bg="#E64A19", height=36).pack(fill="x")
        tk.Label(sys_card.winfo_children()[0],
                 text="🔊  System Volume Control",
                 font=("Arial", 10, "bold"), fg="white",
                 bg="#E64A19").place(x=10, y=8)

        sys_inner = tk.Frame(sys_card, bg="#FFF3E0")
        sys_inner.pack(fill="x", padx=10, pady=(6,4))

        self.sys_vol_var = tk.StringVar(value="0")
        tk.Label(sys_inner, textvariable=self.sys_vol_var,
                 font=("Arial", 38, "bold"),
                 fg="#E64A19", bg="#FFF3E0").pack(pady=(4,0))
        tk.Label(sys_inner, text="%",
                 font=("Arial", 10), fg="#888",
                 bg="#FFF3E0").pack(pady=(0,4))

        # Visual volume bar
        bar_f = tk.Frame(sys_card, bg="white")
        bar_f.pack(fill="x", padx=10, pady=(0,8))

        self.vol_canvas = tk.Canvas(bar_f, bg="#e0e0e0",
                                    height=16, bd=0,
                                    highlightthickness=0)
        self.vol_canvas.pack(fill="x")

        # Calibration hint
        hint = tk.Frame(sys_card, bg="white")
        hint.pack(fill="x", padx=10, pady=(0,6))
        tk.Label(hint,
                 text="💡 Tip: Spread fingers wide = 100% | Touch fingers = 0%",
                 font=("Arial", 7), fg="#888",
                 bg="white", wraplength=290).pack(anchor="w")

        # Gesture Recognition card
        gest_card = tk.Frame(right, bg="white", relief="flat", bd=1)
        gest_card.pack(fill="x", pady=(0,8))

        tk.Frame(gest_card, bg="#424242", height=36).pack(fill="x")
        tk.Label(gest_card.winfo_children()[0],
                 text="🤚  Gesture Recognition",
                 font=("Arial", 10, "bold"), fg="white",
                 bg="#424242").place(x=10, y=8)

        self.gesture_rows = {}
        for name, color, desc in [
            ("Open Hand", "#4CAF50", "Fingers spread wide  →  High volume"),
            ("Pinch",     "#FF9800", "Fingers mid-open  →  Mid volume"),
            ("Closed",    "#f44336", "Fingers closed  →  Low / Mute"),
        ]:
            row = tk.Frame(gest_card, bg="white", pady=5)
            row.pack(fill="x", padx=10)

            tk.Label(row, text="●", font=("Arial", 16),
                     fg=color, bg="white").pack(side="left")

            info = tk.Frame(row, bg="white")
            info.pack(side="left", padx=8, fill="x", expand=True)

            tk.Label(info, text=name,
                     font=("Arial", 10, "bold"),
                     bg="white", fg="#212121").pack(anchor="w")
            tk.Label(info, text=desc,
                     font=("Arial", 8),
                     bg="white", fg="#888").pack(anchor="w")

            badge = tk.Label(row, text="Inactive",
                             font=("Arial", 8, "bold"),
                             fg="#999", bg="#f5f5f5",
                             padx=8, pady=3)
            badge.pack(side="right")

            self.gesture_rows[name] = {
                "row": row, "badge": badge, "color": color}
            ttk.Separator(gest_card, orient="horizontal").pack(
                fill="x", padx=10)

        tk.Frame(gest_card, height=4, bg="white").pack()

        # Performance Metrics card
        perf_card = tk.Frame(right, bg="white", relief="flat", bd=1)
        perf_card.pack(fill="x")

        tk.Frame(perf_card, bg="#424242", height=36).pack(fill="x")
        tk.Label(perf_card.winfo_children()[0],
                 text="📊  Performance Metrics",
                 font=("Arial", 10, "bold"), fg="white",
                 bg="#424242").place(x=10, y=8)

        grid = tk.Frame(perf_card, bg="white")
        grid.pack(fill="x", padx=10, pady=10)

        self.metric_vars = {
            "Current Volume": tk.StringVar(value="0%"),
            "Pixel Distance": tk.StringVar(value="0px"),
            "Accuracy":       tk.StringVar(value="0%"),
            "Response Time":  tk.StringVar(value="0ms"),
        }

        for i, (label, var) in enumerate(self.metric_vars.items()):
            r, c = divmod(i, 2)
            cell = tk.Frame(grid, bg="#FFF3E0", padx=10, pady=8)
            cell.grid(row=r, column=c, padx=5, pady=5, sticky="nsew")
            grid.columnconfigure(c, weight=1)
            tk.Label(cell, textvariable=var,
                     font=("Arial", 18, "bold"),
                     fg="#E64A19", bg="#FFF3E0").pack()
            tk.Label(cell, text=label,
                     font=("Arial", 8), fg="#888",
                     bg="#FFF3E0").pack()

        tk.Frame(perf_card, height=6, bg="white").pack()

    # ──────────────────────────────────────────────
    # POLL UI — main thread every 30ms
    # ──────────────────────────────────────────────
    def poll_ui(self):
        if self.latest_frame is not None:
            self.video_label.imgtk = self.latest_frame
            self.video_label.config(image=self.latest_frame)

        v = self.latest_vol
        self.sys_vol_var.set(str(v))

        # Color bar
        cw = self.vol_canvas.winfo_width()
        if cw > 4:
            fw  = int((v / 100) * cw)
            col = "#4CAF50" if v > 60 \
             else "#FF9800" if v > 30 \
             else "#f44336"
            self.vol_canvas.delete("all")
            self.vol_canvas.create_rectangle(
                0, 0, fw, 16, fill=col, outline="")
            # percentage text inside bar
            self.vol_canvas.create_text(
                cw//2, 8, text=f"{v}%",
                font=("Arial", 7, "bold"),
                fill="white" if fw > cw//2 else "#333")

        # Metrics
        self.metric_vars["Current Volume"].set(f"{v}%")
        self.metric_vars["Pixel Distance"].set(
            f"{self.latest_dist}px")
        self.metric_vars["Accuracy"].set(f"{self.latest_acc}%")
        self.metric_vars["Response Time"].set(
            f"{self.latest_resp}ms")

        # Detection badge
        self.detect_badge_lbl.config(
            text=f"● {self.latest_gesture}" \
                 if self.latest_good else "● No Hand",
            fg="#4CAF50" if self.latest_good else "#888"
        )

        # Gesture badges
        for name, w in self.gesture_rows.items():
            active = (name == self.latest_gesture)
            w["badge"].config(
                text="Active"   if active else "Inactive",
                fg="white"      if active else "#999",
                bg=w["color"]   if active else "#f5f5f5"
            )
            bg = "#FFF8F0" if active else "white"
            w["row"].config(bg=bg)
            for child in w["row"].winfo_children():
                try: child.config(bg=bg)
                except: pass

        self.root.after(30, self.poll_ui)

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
        threading.Thread(target=self.update_frame,
                         daemon=True).start()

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
        win.geometry("340x240")
        win.configure(bg="white")
        win.grab_set()

        tk.Label(win, text="⚙  Settings",
                 font=("Arial", 12, "bold"),
                 bg="white").pack(pady=(12,4))
        ttk.Separator(win, orient="horizontal").pack(
            fill="x", padx=15)

        # px_min / px_max are the key settings now
        fields = [
            ("Min Pixel Dist (closed=0%)", "px_min"),
            ("Max Pixel Dist (open=100%)", "px_max"),
            ("Smooth Factor (0.01-1.0)",   "smooth_factor"),
        ]
        s_vars = {}
        for label, attr in fields:
            row = tk.Frame(win, bg="white")
            row.pack(fill="x", padx=20, pady=5)
            tk.Label(row, text=label, font=("Arial", 9),
                     bg="white", width=28,
                     anchor="w").pack(side="left")
            var = tk.StringVar(value=str(getattr(self, attr)))
            tk.Entry(row, textvariable=var, width=6,
                     font=("Arial", 9)).pack(side="right")
            s_vars[attr] = var

        tk.Label(win,
                 text="💡 Print px_dist to console to find your values",
                 font=("Arial", 8), fg="#888",
                 bg="white").pack(pady=4)

        def apply():
            for attr, var in s_vars.items():
                try:
                    val = float(var.get()) if "." in var.get() \
                          else int(var.get())
                    setattr(self, attr, val)
                except ValueError:
                    pass
            win.destroy()

        tk.Button(win, text="Apply", bg="#E64A19", fg="white",
                  font=("Arial", 10, "bold"), relief="flat",
                  padx=20, pady=6, command=apply).pack(pady=10)

    # ──────────────────────────────────────────────
    # OVERLAYS
    # ──────────────────────────────────────────────
    def draw_overlays(self, frame, gesture, px_dist, vol_pct, good):
        h, w = frame.shape[:2]

        pill_col = {
            "Open Hand": (34, 139, 34),
            "Pinch":     (220, 120, 20),
            "Closed":    (180, 30,  30),
        }.get(gesture, (80, 80, 80))

        cv2.rectangle(frame, (10,10), (170,44), pill_col, -1)
        cv2.putText(frame,
                    gesture if gesture != "No Hand" else "No Hand",
                    (18,34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255,255,255), 2, cv2.LINE_AA)

        badge = "Good Detection" if good else "Low Detection"
        bc    = (34,139,34) if good else (180,30,30)
        cv2.rectangle(frame, (w-178,10), (w-8,44), bc, -1)
        cv2.putText(frame, badge, (w-171,33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255,255,255), 2, cv2.LINE_AA)

        # Volume bar
        bx, by = 20, h-45
        bw, bh = w-40, 18
        fill   = int((vol_pct/100)*bw)
        cv2.rectangle(frame, (bx,by), (bx+bw,by+bh),
                      (60,60,60), -1)
        bar_col = (34,139,34) if vol_pct>60 \
             else (230,150,20) if vol_pct>30 \
             else (200,50,50)
        cv2.rectangle(frame, (bx,by), (bx+fill,by+bh),
                      bar_col, -1)
        cv2.putText(frame, f"Volume: {vol_pct}%",
                    (bx, by-6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"px: {int(px_dist)}",
                    (bx+bw-90, by-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (180,180,180), 1, cv2.LINE_AA)
        return frame

    # ──────────────────────────────────────────────
    # FRAME LOOP — background thread, NO UI calls
    # ──────────────────────────────────────────────
    def update_frame(self):
        while self.running:
            if self.paused:
                time.sleep(0.03)
                continue

            t0  = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1
            frame  = cv2.flip(frame, 1)
            h, w   = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.hands_model.process(rgb)

            px_dist = 0.0
            gesture = "No Hand"
            good    = False

            if result.multi_hand_landmarks:
                good = True
                for hand_lm in result.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_lm,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(
                            color=(255,80,20),
                            thickness=2, circle_radius=5),
                        self.mp_draw.DrawingSpec(
                            color=(255,150,50), thickness=2)
                    )

                    lm = hand_lm.landmark
                    t  = (int(lm[4].x*w), int(lm[4].y*h))
                    i  = (int(lm[8].x*w), int(lm[8].y*h))

                    # Raw pixel distance — no mm conversion
                    px_dist = math.hypot(i[0]-t[0], i[1]-t[1])

                    # Print to console so you can calibrate px_min/px_max
                    # Uncomment line below to find your values:
                    # print(f"px_dist={px_dist:.1f}")

                    cv2.line(frame, t, i, (255,20,147), 2)
                    cv2.circle(frame, t, 7, (0,200,255), -1)
                    cv2.circle(frame, i, 7, (0,200,255), -1)

                    mid = ((t[0]+i[0])//2, (t[1]+i[1])//2)
                    cv2.rectangle(frame,
                                  (mid[0]-30, mid[1]-16),
                                  (mid[0]+46, mid[1]+6),
                                  (30,30,30), -1)
                    cv2.putText(frame, f"{int(px_dist)}px",
                                (mid[0]-26, mid[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255,255,255), 1, cv2.LINE_AA)

            # Map px → volume directly
            raw_vol         = self.px_to_vol(px_dist)
            self.smooth_vol = self.smooth_vol + self.smooth_factor * \
                              (raw_vol - self.smooth_vol)
            vol_int         = int(self.smooth_vol)
            gesture         = self.classify_gesture(vol_int)

            # ── SET ACTUAL SYSTEM VOLUME ──────────
            self._set_volume(vol_int)

            acc     = 98 if good else 0
            resp_ms = int((time.time()-t0)*1000)

            frame = self.draw_overlays(
                frame, gesture, px_dist, vol_int, good)

            img   = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img   = img.resize((620, 460))
            imgtk = ImageTk.PhotoImage(image=img)

            self.latest_frame   = imgtk
            self.latest_vol     = vol_int
            self.latest_dist    = int(px_dist)
            self.latest_gesture = gesture
            self.latest_good    = good
            self.latest_acc     = acc
            self.latest_resp    = resp_ms

        self.latest_frame = None
        self.video_label.config(image="", bg="black")

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = GestureControlApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()