#!/home/sizan/Python/anime_aura/venv/bin/python
import math
import os
import random
import sys
import time

if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

# Anime aura presets: (core_bgr, outer_bgr, spark_bgr, label)
AURAS = {
    "1": ((255, 230, 140), (255, 110, 0), (255, 255, 255), "Infinity Blue"),
    "2": ((120, 255, 255), (0, 180, 255), (200, 255, 255), "Super Saiyan Gold"),
    "3": ((120, 190, 255), (0, 60, 255), (150, 240, 255), "Flame Aura"),
    "4": ((255, 140, 220), (160, 20, 140), (255, 210, 255), "Cursed Violet"),
    "5": ((255, 255, 190), (255, 130, 0), (255, 255, 255), "Rasengan"),
    "6": ((255, 255, 210), (255, 170, 30), (255, 255, 255), "Chidori"),
    "7": ((255, 245, 180), (255, 140, 0), (255, 255, 255), "Kamehameha"),
    "8": ((240, 130, 255), (150, 0, 180), (255, 220, 255), "Hollow Purple"),
    "9": ((70, 70, 255), (20, 0, 160), (220, 180, 255), "Bankai Getsuga"),
    "0": ((60, 60, 255), (10, 10, 120), (255, 240, 240), "JJK: Black Flash"),
    "r": ((110, 110, 255), (0, 0, 220), (255, 230, 230), "JJK: Reversal Red"),
    "d": ((255, 235, 180), (220, 90, 40), (255, 255, 255), "JJK: Unlimited Void"),
    "m": ((80, 60, 255), (20, 0, 150), (230, 200, 255), "JJK: Malevolent Shrine"),
    "g": ((255, 240, 160), (255, 160, 20), (255, 255, 255), "DBZ: Spirit Bomb"),
    "u": ((255, 245, 235), (235, 190, 130), (255, 255, 255), "DB: Ultra Instinct"),
    "s": ((255, 240, 120), (255, 140, 0), (255, 255, 220), "DB: Super Saiyan Blue"),
    "f": ((120, 255, 255), (0, 200, 255), (230, 255, 255), "DB: Final Flash"),
    "k": ((80, 170, 255), (0, 60, 255), (180, 230, 255), "Kurama: Nine-Tails"),
    "t": ((90, 230, 255), (0, 140, 255), (220, 255, 255), "Titan: Transformation"),
    "p": ((80, 255, 255), (0, 200, 255), (255, 255, 255), "Pikachu: Thunderbolt"),
    "c": ((70, 140, 255), (0, 30, 220), (180, 220, 255), "Hinokami: Sun Dragon"),
}


class Particle:
    def __init__(self, x, y, core_col, outer_col, spark_col, swirl=False, center=(0, 0)):
        self.x = float(x)
        self.y = float(y)
        self.swirl = swirl
        self.cx, self.cy = center
        self.angle = math.atan2(self.y - self.cy, self.x - self.cx)
        self.orbit_radius = max(12.0, math.hypot(self.x - self.cx, self.y - self.cy))
        self.angular_vel = random.uniform(7.0, 13.0) * (1 if random.random() < 0.5 else -1)

        out_angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(1.5, 6.0)
        self.vx = math.cos(out_angle) * speed
        self.vy = math.sin(out_angle) * speed - random.uniform(0.5, 2.5)
        self.life = random.uniform(0.35, 0.9)
        self.max_life = self.life
        self.radius = random.randint(3, 8)
        self.core_col = core_col
        self.outer_col = outer_col
        self.spark_col = spark_col

    def update(self, dt, new_center=None):
        if new_center is not None:
            self.cx, self.cy = new_center

        if self.swirl:
            self.angle += self.angular_vel * dt
            self.orbit_radius = max(8.0, self.orbit_radius - 18.0 * dt)
            self.x = self.cx + math.cos(self.angle) * self.orbit_radius
            self.y = self.cy + math.sin(self.angle) * self.orbit_radius
        else:
            self.x += self.vx
            self.y += self.vy
            self.vy -= 0.12

        self.life -= dt

    def draw(self, overlay):
        if self.life <= 0:
            return
        alpha = max(0.0, self.life / self.max_life)
        r = max(1, int(self.radius * alpha))
        cx, cy = int(self.x), int(self.y)
        cv2.circle(overlay, (cx, cy), r + 4, self.outer_col, -1)
        cv2.circle(overlay, (cx, cy), r, self.core_col, -1)
        if random.random() < 0.3:
            cv2.circle(overlay, (cx, cy), max(1, r // 2), self.spark_col, -1)


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def get_finger_states(landmarks):
    """Returns [thumb, index, middle, ring, pinky] booleans, scale- and rotation-invariant."""
    wrist = landmarks[0]
    pinky_mcp = landmarks[17]
    index_mcp = landmarks[5]
    palm_width = max(1e-5, _dist(index_mcp, pinky_mcp))

    thumb = (
        _dist(landmarks[4], pinky_mcp) > _dist(landmarks[3], pinky_mcp) * 1.15
        and _dist(landmarks[4], index_mcp) > palm_width * 0.60
        and _dist(landmarks[4], landmarks[9]) > palm_width * 0.50
    )

    states = [thumb]
    for mcp_idx, pip_idx, tip_idx in [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        d_tip = _dist(wrist, landmarks[tip_idx])
        d_pip = _dist(wrist, landmarks[pip_idx])
        d_mcp = _dist(wrist, landmarks[mcp_idx])
        states.append(d_tip > d_pip * 1.06 and d_pip > d_mcp)

    return states


def count_extended_fingers(landmarks):
    """Returns count of extended fingers (0-5)."""
    return sum(1 for s in get_finger_states(landmarks) if s)


def classify_gesture_power(finger_states, num_hands=1):
    """Map hand gesture [thumb, index, middle, ring, pinky] to (power_key, gesture_label, radius, intensity)."""
    thumb, index, middle, ring, pinky = finger_states
    count = sum(1 for s in finger_states if s)

    if num_hands >= 2:
        if count >= 4:
            return "g", "Two-Hand Surge (Spirit Bomb)", 105, 1.7
        if count == 0:
            return "k", "Two-Hand Fist (Nine-Tails)", 92, 1.5
        if index and middle and ring and not pinky:
            return "c", "Two-Hand 3-Fingers (Sun Dragon)", 90, 1.45
        if index and middle and not ring and not pinky:
            return "t", "Two-Hand Peace (Titan Lightning)", 88, 1.45
        if index and not middle and not ring and not pinky:
            return "p", "Two-Hand Point (Thunderbolt)", 84, 1.4
    if count == 0:
        return "0", "Fist (Black Flash)", 54, 1.0
    if thumb and not index and not middle and not ring and not pinky:
        return "2", "Thumbs Up (Super Saiyan)", 72, 1.2
    if thumb and pinky and not index and not middle and not ring:
        return "u", "Shaka (Ultra Instinct)", 80, 1.35
    if index and not middle and not ring and not pinky:
        return "r", "1 Finger (Reversal Red)", 62, 1.15
    if index and middle and not ring and not pinky:
        return "d", "Peace Sign (Unlimited Void)", 76, 1.25
    if index and middle and ring and not pinky:
        return "m", "3 Fingers (Malevolent Shrine)", 82, 1.35
    if index and pinky and not middle and not ring:
        return "6", "Rock Sign (Chidori)", 78, 1.3
    if not thumb and index and middle and ring and pinky:
        return "f", "4 Fingers (Final Flash)", 88, 1.45
    if count >= 4:
        return "7", "Open Palm (Kamehameha)", 95, 1.6
    return "5", f"Channeling ({count} Fingers)", 70, 1.15


def draw_energy_ring(canvas, cx, cy, base_radius, t, core_col, outer_col, intensity):
    num_points = 64
    pts_outer = []
    pts_inner = []

    for i in range(num_points):
        theta = (2 * math.pi * i) / num_points
        wave = (
            math.sin(theta * 6 + t * 10) * (6 * intensity)
            + math.cos(theta * 11 - t * 14) * (3 * intensity)
        )
        r_out = max(10, int(base_radius + wave))
        r_in = max(6, int(base_radius * 0.65 - wave * 0.5))

        pts_outer.append([int(cx + r_out * math.cos(theta)), int(cy + r_out * math.sin(theta))])
        pts_inner.append([int(cx + r_in * math.cos(theta)), int(cy + r_in * math.sin(theta))])

    poly_out = np.array(pts_outer, dtype=np.int32).reshape((-1, 1, 2))
    poly_in = np.array(pts_inner, dtype=np.int32).reshape((-1, 1, 2))

    cv2.polylines(canvas, [poly_out], isClosed=True, color=outer_col, thickness=4)
    cv2.polylines(canvas, [poly_in], isClosed=True, color=core_col, thickness=2)


def draw_rasengan(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    pulse = 1.0 + 0.12 * math.sin(t * 22.0)
    orb_r = max(16, int(base_radius * 0.72 * pulse))

    # Outer chakra shell and bright core
    cv2.circle(canvas, (cx, cy), orb_r + 6, outer_col, 3)
    cv2.circle(canvas, (cx, cy), orb_r, outer_col, -1)
    cv2.circle(canvas, (cx, cy), max(8, int(orb_r * 0.62)), core_col, -1)
    cv2.circle(canvas, (cx, cy), max(4, int(orb_r * 0.28)), spark_col, -1)

    # Rotating chakra vortex arcs inside the sphere
    num_arms = 5
    spin_speed = 11.0 * max(0.8, intensity)
    for arm in range(num_arms):
        base_angle = t * spin_speed + (2 * math.pi * arm) / num_arms
        arc_pts = []
        steps = 18
        for s in range(steps):
            frac = s / (steps - 1)
            r = orb_r * (0.18 + 0.82 * frac)
            theta = base_angle + frac * 2.4
            px = int(cx + r * math.cos(theta))
            py = int(cy + r * math.sin(theta))
            arc_pts.append([px, py])

        poly_arc = np.array(arc_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [poly_arc], isClosed=False, color=spark_col, thickness=2)

    # Counter-rotating outer chakra ring
    ring_pts = []
    ring_segs = 48
    for i in range(ring_segs):
        theta = (2 * math.pi * i) / ring_segs - t * 8.0
        wobble = math.sin(theta * 8 + t * 18) * (4.0 * intensity)
        r = orb_r + 10 + wobble
        ring_pts.append([int(cx + r * math.cos(theta)), int(cy + r * math.sin(theta))])

    poly_ring = np.array(ring_pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [poly_ring], isClosed=True, color=core_col, thickness=2)


def draw_chidori(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw crackling Chidori lightning bolts around a bright electric core."""
    orb_r = max(12, int(base_radius * 0.45 * (1.0 + 0.15 * math.sin(t * 30.0))))
    cv2.circle(canvas, (cx, cy), orb_r + 6, outer_col, 2)
    cv2.circle(canvas, (cx, cy), orb_r, core_col, -1)
    cv2.circle(canvas, (cx, cy), max(4, orb_r // 2), spark_col, -1)

    num_bolts = int(8 * max(0.8, intensity))
    max_len = base_radius * (1.35 + 0.2 * intensity)
    for _ in range(num_bolts):
        angle = random.uniform(0, 2 * math.pi)
        segs = 6
        pts = [(cx, cy)]
        for s in range(1, segs + 1):
            frac = s / segs
            r = max_len * frac
            jitter = random.uniform(-0.35, 0.35)
            px = int(cx + r * math.cos(angle + jitter))
            py = int(cy + r * math.sin(angle + jitter))
            pts.append((px, py))
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [poly], isClosed=False, color=outer_col, thickness=3)
        cv2.polylines(canvas, [poly], isClosed=False, color=spark_col, thickness=1)


def draw_kamehameha(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw a charging Kamehameha plasma sphere with converging energy beams."""
    pulse = 1.0 + 0.14 * math.sin(t * 25.0)
    orb_r = max(16, int(base_radius * 0.78 * pulse))

    cv2.circle(canvas, (cx, cy), orb_r + 12, outer_col, 2)
    cv2.circle(canvas, (cx, cy), orb_r, outer_col, -1)
    cv2.circle(canvas, (cx, cy), max(8, int(orb_r * 0.65)), core_col, -1)
    cv2.circle(canvas, (cx, cy), max(5, int(orb_r * 0.35)), spark_col, -1)

    # Converging energy streaks
    for i in range(10):
        theta = (2 * math.pi * i) / 10 + t * 2.5
        r_start = orb_r + 28 * intensity
        r_end = orb_r * 0.6
        p1 = (int(cx + r_start * math.cos(theta)), int(cy + r_start * math.sin(theta)))
        p2 = (int(cx + r_end * math.cos(theta)), int(cy + r_end * math.sin(theta)))
        cv2.line(canvas, p1, p2, spark_col, 2)


def draw_hollow_purple(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw colliding Red and Blue orbs merging into Hollow Purple."""
    orb_r = max(16, int(base_radius * 0.75 * (1.0 + 0.1 * math.sin(t * 18.0))))
    cv2.circle(canvas, (cx, cy), orb_r + 8, outer_col, 3)
    cv2.circle(canvas, (cx, cy), orb_r, outer_col, -1)
    cv2.circle(canvas, (cx, cy), max(8, int(orb_r * 0.58)), core_col, -1)
    cv2.circle(canvas, (cx, cy), max(4, int(orb_r * 0.25)), spark_col, -1)

    # Orbiting Red and Blue singularities
    orbit_r = orb_r * 0.95
    sub_r = max(6, int(orb_r * 0.28))
    ang = t * 7.5 * max(0.8, intensity)
    blue_pt = (int(cx + orbit_r * math.cos(ang)), int(cy + orbit_r * math.sin(ang)))
    red_pt = (int(cx - orbit_r * math.cos(ang)), int(cy - orbit_r * math.sin(ang)))
    cv2.circle(canvas, blue_pt, sub_r, (255, 120, 40), -1)
    cv2.circle(canvas, red_pt, sub_r, (60, 60, 255), -1)


def draw_bankai_slash(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw dark crimson reiatsu with rotating crescent Getsuga slash arcs."""
    draw_energy_ring(canvas, cx, cy, base_radius * 0.9, t, core_col, outer_col, intensity)
    slash_r = max(24, int(base_radius * 1.15))
    for i in range(3):
        start_deg = int((t * 240 + i * 120) % 360)
        cv2.ellipse(
            canvas,
            (cx, cy),
            (slash_r, int(slash_r * 0.55)),
            i * 60 + int(t * 90),
            start_deg,
            start_deg + 130,
            core_col,
            4,
        )
        cv2.ellipse(
            canvas,
            (cx, cy),
            (slash_r, int(slash_r * 0.55)),
            i * 60 + int(t * 90),
            start_deg,
            start_deg + 130,
            spark_col,
            1,
        )


def draw_black_flash(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Jujutsu Kaisen Black Flash: dark-crimson spatial distortion lightning."""
    orb_r = max(14, int(base_radius * 0.55 * (1.0 + 0.18 * math.sin(t * 32.0))))
    cv2.circle(canvas, (cx, cy), orb_r + 10, core_col, 3)
    cv2.circle(canvas, (cx, cy), orb_r, (10, 10, 15), -1)
    cv2.circle(canvas, (cx, cy), max(6, int(orb_r * 0.5)), outer_col, 2)

    num_sparks = int(10 * max(0.8, intensity))
    max_len = base_radius * (1.45 + 0.25 * intensity)
    for _ in range(num_sparks):
        angle = random.uniform(0, 2 * math.pi)
        pts = [(cx, cy)]
        for s in range(1, 6):
            r = max_len * (s / 5)
            jitter = random.uniform(-0.45, 0.45)
            pts.append((int(cx + r * math.cos(angle + jitter)), int(cy + r * math.sin(angle + jitter))))
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [poly], isClosed=False, color=core_col, thickness=4)
        cv2.polylines(canvas, [poly], isClosed=False, color=(10, 10, 20), thickness=2)


def draw_reversal_red(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Jujutsu Kaisen Cursed Technique Reversal: Red."""
    pulse = 1.0 + 0.12 * math.sin(t * 24.0)
    orb_r = max(14, int(base_radius * 0.65 * pulse))
    cv2.circle(canvas, (cx, cy), orb_r, outer_col, -1)
    cv2.circle(canvas, (cx, cy), max(8, int(orb_r * 0.6)), core_col, -1)
    cv2.circle(canvas, (cx, cy), max(4, int(orb_r * 0.3)), spark_col, -1)

    for ring_idx in range(3):
        phase = (t * 2.2 + ring_idx / 3.0) % 1.0
        shock_r = max(10, int(orb_r + phase * base_radius * 0.9 * intensity))
        cv2.circle(canvas, (cx, cy), shock_r, core_col, 2)


def draw_unlimited_void(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Jujutsu Kaisen Domain Expansion: Unlimited Void."""
    draw_energy_ring(canvas, cx, cy, base_radius * 1.05, t, core_col, outer_col, intensity)
    cv2.circle(canvas, (cx, cy), max(10, int(base_radius * 0.42)), outer_col, 2)
    cv2.circle(canvas, (cx, cy), max(5, int(base_radius * 0.18)), spark_col, -1)

    # Rotating cosmic horizon rings
    for i in range(2):
        r_maj = max(20, int(base_radius * (1.1 + 0.15 * i)))
        r_min = max(10, int(r_maj * 0.38))
        cv2.ellipse(
            canvas,
            (cx, cy),
            (r_maj, r_min),
            int((t * (70 if i == 0 else -55) + i * 60) % 360),
            0,
            360,
            spark_col if i == 0 else core_col,
            2,
        )


def draw_malevolent_shrine(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Jujutsu Kaisen Malevolent Shrine: rapid Cleave & Dismantle slashes."""
    draw_energy_ring(canvas, cx, cy, base_radius * 0.85, t, core_col, outer_col, intensity)
    slash_count = int(9 * max(0.8, intensity))
    span = base_radius * 1.4
    for _ in range(slash_count):
        ang = random.uniform(0, math.pi)
        ox = random.uniform(-base_radius * 0.6, base_radius * 0.6)
        oy = random.uniform(-base_radius * 0.6, base_radius * 0.6)
        dx = math.cos(ang) * span
        dy = math.sin(ang) * span
        p1 = (int(cx + ox - dx), int(cy + oy - dy))
        p2 = (int(cx + ox + dx), int(cy + oy + dy))
        cv2.line(canvas, p1, p2, outer_col, 3)
        cv2.line(canvas, p1, p2, spark_col, 1)


def draw_spirit_bomb(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw DBZ Spirit Bomb (Genkidama): giant sky-blue sphere with gathering ki orbs."""
    pulse = 1.0 + 0.08 * math.sin(t * 14.0)
    orb_r = max(20, int(base_radius * 0.95 * pulse))
    cv2.circle(canvas, (cx, cy), orb_r + 10, outer_col, 3)
    cv2.circle(canvas, (cx, cy), orb_r, outer_col, -1)
    cv2.circle(canvas, (cx, cy), max(10, int(orb_r * 0.68)), core_col, -1)
    cv2.circle(canvas, (cx, cy), max(6, int(orb_r * 0.35)), spark_col, -1)

    for i in range(8):
        phase = (t * 1.4 + i / 8.0) % 1.0
        ang = (2 * math.pi * i) / 8 + t * 1.8
        dist = orb_r * (1.7 - 1.2 * phase)
        ox = int(cx + dist * math.cos(ang))
        oy = int(cy + dist * math.sin(ang))
        cv2.circle(canvas, (ox, oy), max(2, int(5 * (1.0 - phase) + 2)), spark_col, -1)


def draw_ultra_instinct(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Dragon Ball Ultra Instinct: shimmering silver-white & icy-blue ki."""
    draw_energy_ring(canvas, cx, cy, base_radius * 1.05, t * 1.4, core_col, outer_col, intensity)
    draw_energy_ring(canvas, cx, cy, base_radius * 0.75, -t * 1.8, spark_col, core_col, intensity * 0.8)
    for _ in range(int(6 * max(0.8, intensity))):
        ang = random.uniform(0, 2 * math.pi)
        r1 = base_radius * 0.5
        r2 = base_radius * 1.25
        p1 = (int(cx + r1 * math.cos(ang)), int(cy + r1 * math.sin(ang)))
        p2 = (int(cx + r2 * math.cos(ang + random.uniform(-0.15, 0.15))), int(cy + r2 * math.sin(ang)))
        cv2.line(canvas, p1, p2, spark_col, 1)


def draw_ssj_blue(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Dragon Ball Super Saiyan Blue: blazing cyan ki with crackling lightning."""
    draw_energy_ring(canvas, cx, cy, base_radius, t * 1.3, core_col, outer_col, intensity)
    draw_chidori(canvas, cx, cy, base_radius * 0.75, t, core_col, outer_col, spark_col, intensity * 0.85)


def draw_final_flash(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw DBZ Final Flash: golden charging sphere with twin converging flares."""
    draw_kamehameha(canvas, cx, cy, base_radius * 0.9, t * 1.2, core_col, outer_col, spark_col, intensity)
    span = int(base_radius * 1.55)
    for side in (-1, 1):
        p1 = (cx + side * span, cy - int(base_radius * 0.25))
        p2 = (cx, cy)
        p3 = (cx + side * span, cy + int(base_radius * 0.25))
        cv2.line(canvas, p1, p2, outer_col, 3)
        cv2.line(canvas, p3, p2, spark_col, 2)


def draw_kurama_tails(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Nine-Tails Kurama chakra aura with 9 swaying fiery fox tails."""
    draw_energy_ring(canvas, cx, cy, base_radius * 0.78, t * 1.3, core_col, outer_col, intensity)
    tail_len = base_radius * (1.35 + 0.15 * intensity)
    for tail in range(9):
        base_ang = -math.pi * 0.9 + (math.pi * 1.8 * tail) / 8.0
        pts = []
        for s in range(10):
            frac = s / 9.0
            r = tail_len * (0.25 + 0.75 * frac)
            sway = math.sin(t * 7.0 + tail * 0.9 - frac * 3.0) * 0.28 * frac
            pts.append((int(cx + r * math.cos(base_ang + sway)), int(cy + r * math.sin(base_ang + sway))))
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [poly], isClosed=False, color=outer_col, thickness=5)
        cv2.polylines(canvas, [poly], isClosed=False, color=core_col, thickness=2)


def draw_titan_lightning(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Attack on Titan golden bio-electric transformation lightning."""
    draw_chidori(canvas, cx, cy, base_radius * 1.1, t, core_col, outer_col, spark_col, intensity * 1.1)
    pulse_r = max(16, int(base_radius * (0.95 + 0.15 * math.sin(t * 16.0))))
    cv2.circle(canvas, (cx, cy), pulse_r, core_col, 2)


def draw_thunderbolt(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Pikachu Thunderbolt: golden electric orb with jagged yellow lightning."""
    draw_chidori(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity)


def draw_sun_dragon(canvas, cx, cy, base_radius, t, core_col, outer_col, spark_col, intensity):
    """Draw Hinokami Kagura Sun Dragon: swirling fiery dragon vortex."""
    draw_rasengan(canvas, cx, cy, base_radius * 1.05, t, core_col, outer_col, spark_col, intensity)


EFFECT_DRAWERS = {
    "5": draw_rasengan,
    "6": draw_chidori,
    "7": draw_kamehameha,
    "8": draw_hollow_purple,
    "9": draw_bankai_slash,
    "0": draw_black_flash,
    "r": draw_reversal_red,
    "d": draw_unlimited_void,
    "m": draw_malevolent_shrine,
    "g": draw_spirit_bomb,
    "u": draw_ultra_instinct,
    "s": draw_ssj_blue,
    "f": draw_final_flash,
    "k": draw_kurama_tails,
    "t": draw_titan_lightning,
    "p": draw_thunderbolt,
    "c": draw_sun_dragon,
}


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Missing model file: {MODEL_PATH}")
        print(
            "Download it with:\n"
            "wget -O hand_landmarker.task "
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        )
        return

    with open(MODEL_PATH, "rb") as f:
        model_bytes = f.read()

    base_options = python.BaseOptions(model_asset_buffer=model_bytes)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    if "--test" in sys.argv:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
            landmarker.detect_for_video(mp_image, 0)
        print("HandLandmarker self-test OK")
        return

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(0)
    if not cap.isOpened() and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    gamma_lut = np.array([((i / 255.0) ** 0.55) * 255 for i in range(256)], dtype=np.uint8)
    current_key = "5"
    auto_gesture_mode = True
    particles = []
    start_time = time.time()
    prev_time = start_time
    last_timestamp_ms = -1

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            now = time.time()
            dt = max(1e-4, now - prev_time)
            prev_time = now
            timestamp_ms = max(last_timestamp_ms + 1, int((now - start_time) * 1000))
            last_timestamp_ms = timestamp_ms

            core_col, outer_col, spark_col, aura_name = AURAS[current_key]
            swirl_mode = current_key in {"5", "7", "8", "d", "g", "f", "c"}

            aura_layer = np.zeros_like(frame, dtype=np.uint8)
            particle_layer = np.zeros_like(frame, dtype=np.uint8)

            det_frame = frame
            if w > 480:
                det_frame = cv2.resize(frame, (480, max(1, int(h * 480 / w))))
            if det_frame.mean() < 150:
                det_frame = cv2.LUT(det_frame, gamma_lut)

            rgb = np.ascontiguousarray(cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            gesture_label = "No Hand Detected"
            active_center = None
            valid_hands = []
            if results.hand_landmarks:
                for idx, lm in enumerate(results.hand_landmarks):
                    handed_score = (
                        results.handedness[idx][0].score
                        if results.handedness and idx < len(results.handedness)
                        else 1.0
                    )
                    palm_width = _dist(lm[5], lm[17])
                    if handed_score >= 0.55 and palm_width >= 0.045:
                        valid_hands.append(lm)

            num_detected_hands = len(valid_hands)

            if valid_hands:
                for lm in valid_hands:
                    finger_states = get_finger_states(lm)
                    fingers = sum(1 for s in finger_states if s)

                    palm_pts = [lm[idx] for idx in (0, 5, 9, 13, 17)]
                    cx = int((sum(p.x for p in palm_pts) / len(palm_pts)) * w)
                    cy = int((sum(p.y for p in palm_pts) / len(palm_pts)) * h)
                    active_center = (cx, cy)

                    if auto_gesture_mode:
                        hand_key, gesture_label, radius, intensity = classify_gesture_power(
                            finger_states, num_hands=num_detected_hands
                        )
                        current_key = hand_key
                        core_col, outer_col, spark_col, aura_name = AURAS[hand_key]
                        swirl_mode = hand_key in {"5", "7", "8", "d", "g", "f", "c"}
                    else:
                        hand_key = current_key
                        if fingers <= 1:
                            gesture_label = "Fist (Condensed Core)"
                            intensity = 0.8
                            radius = 48
                        elif fingers >= 4:
                            gesture_label = "Open Palm (Full Surge)"
                            intensity = 1.6
                            radius = 95
                        else:
                            gesture_label = f"Channeling ({fingers} Fingers)"
                            intensity = 1.15
                            radius = 70

                    drawer = EFFECT_DRAWERS.get(hand_key)
                    if drawer is not None:
                        drawer(
                            aura_layer,
                            cx,
                            cy,
                            radius,
                            now,
                            core_col,
                            outer_col,
                            spark_col,
                            intensity,
                        )
                    else:
                        draw_energy_ring(
                            aura_layer, cx, cy, radius, now, core_col, outer_col, intensity
                        )

                    spawn_count = int((9 if swirl_mode else 6) * intensity)
                    for _ in range(spawn_count):
                        spawn_r = random.uniform(12, radius * 0.95)
                        ang = random.uniform(0, 2 * math.pi)
                        px = cx + math.cos(ang) * spawn_r
                        py = cy + math.sin(ang) * spawn_r
                        particles.append(
                            Particle(
                                px,
                                py,
                                core_col,
                                outer_col,
                                spark_col,
                                swirl=swirl_mode,
                                center=(cx, cy),
                            )
                        )

                    for tip_idx in [4, 8, 12, 16, 20]:
                        if random.random() < 0.45 * intensity:
                            tx, ty = int(lm[tip_idx].x * w), int(lm[tip_idx].y * h)
                            particles.append(
                                Particle(
                                    tx,
                                    ty,
                                    core_col,
                                    outer_col,
                                    spark_col,
                                    swirl=swirl_mode,
                                    center=(cx, cy),
                                )
                            )

            alive_particles = []
            for p in particles:
                p.update(dt, new_center=active_center if p.swirl else None)
                if p.life > 0:
                    p.draw(particle_layer)
                    alive_particles.append(p)
            particles = alive_particles

            glow = cv2.GaussianBlur(aura_layer, (31, 31), 0)
            combined = cv2.addWeighted(frame, 1.0, glow, 0.9 if swirl_mode else 0.85, 0)
            combined = cv2.addWeighted(combined, 1.0, aura_layer, 0.8, 0)
            combined = cv2.addWeighted(combined, 1.0, particle_layer, 1.0, 0)

            mode_tag = "AUTO" if auto_gesture_mode else "MANUAL"
            cv2.putText(
                combined,
                f"[{mode_tag}] {aura_name} | {gesture_label}",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                combined,
                "A/Space: Auto | 1-9,0,R,D,M,G,U,S,F,K,T,P,C: Lock | Q: Quit",
                (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
            )

            cv2.imshow("Anime Gesture Aura", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("a"), ord("A"), ord(" ")):
                auto_gesture_mode = True
            elif key != 255:
                ch = chr(key).lower()
                if ch in AURAS:
                    current_key = ch
                    auto_gesture_mode = False

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()