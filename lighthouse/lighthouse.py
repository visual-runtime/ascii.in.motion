# lighthouse.py
# (c) 2026 visual-runtime. personal use only, see LICENSE.txt
#
#   pip install -r requirements.txt
#   python lighthouse.py              -> lighthouse.mp4 (takes a while)
#   python lighthouse.py --still 3    -> one frame at t=3s
#
# lighthouse on a rock at night. the lamp turns and the beam finds a boat we couldnt see
# 9 rays per character cell (3x3) so each cell knows what its looking at

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import argparse, shutil, subprocess
from pathlib import Path
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
W, H, FPS, LOOP = 1080, 1920, 30, 20.0
CW, CH = 9, 18
ART_H = 1242     # picture on top, code panel under it
COLS, ROWS = W//CW, ART_H//CH    # 120 x 69
SUB = 3
TAU = 2*np.pi

EYE = np.array([0, 7.0, -46.0])
LOOK_AT = np.array([0, 7.8, 0])
TAN_H = 0.3935
TAN_V = TAN_H * ART_H / W

# tower, in metres
BASE, DECK, GLASS, EAVE, TIP = 2.6, 18.6, 19.1, 21.6, 23.5
LAMP = np.array([0, 20.4, 0])
TURNS = 2    # per loop. has to be a whole number or the loop jumps
TURN0 = 3.142
#TILT = 0   flat beams. looked ok but they went over the boat
TILT = np.radians(33)   # pointing down at the water
SPREAD = np.radians(11)
BEAM_HALF = np.tan(np.radians(7.5))

BOAT = np.array([3.5, 0, -24.0])
AFTERGLOW = 0.75   # s, how long the boat hangs in your eye after the beam
KNOWN = 0.26       # once seen it stays this visible
LOST = (18.9, 19.9)
WAKE = 2.6

SKY, SEA, ROCK, TOWER, GALLERY, RAIL, LANTERN, ROOF, SPIKE, HULL, CABIN, MAST = range(12)
SOLID = (ROCK, TOWER, GALLERY, RAIL, LANTERN, ROOF, SPIKE)
BOAT_PARTS = (HULL, CABIN, MAST)
TOWER_PARTS = (TOWER, GALLERY, RAIL, LANTERN, ROOF, SPIKE)

MOON_AT = (-0.48, 0.56)
#MOON_AT = (-0.58, 0.70)    too far in the corner
MOONLIGHT = np.array([0.8, 0.8, 1.0])
NIGHT = np.array([0.46, 0.4, 0.66])
MIST = np.array([0.66, 0.66, 0.98])
PLANKTON = np.array([0.25, 1.0, 0.85])
LAMPLIGHT = np.array([1.0, 0.84, 0.52])
WHITE, RED = np.array([0.93, 0.93, 0.96]), np.array([0.88, 0.17, 0.19])
STONE, IRON = np.array([0.42, 0.46, 0.56]), np.array([0.3, 0.32, 0.38])
SEA_BLUE = np.array([0.08, 0.27, 0.42])
LUM = np.array([0.25, 0.6, 0.15])

# letters by weight, light to heavy. 8 in each so they can cycle
POOLS = [" .`',:;-", ";!il1tfj", "rcvxznus", "aeoyqpdb", "hkmwAVXY", "08B#&%@$"]
CRAG = [".:;,'-~^", "^/\\<>vx^", "AVXKNZ/\\", "MWNHKA#&", "MW#&@%B8", "MW#&@%B8"]
FONTS = (("lucon.ttf", 15), ("consolab.ttf", 16), ("DejaVuSansMono-Bold.ttf", 15), ("Menlo.ttc", 15), ("cour.ttf", 15))

# tv stuff
SCANLINES = 0.1
CORNERS = 0.24
VIGNETTE = 0.55
BULGE = 0.1      # how much the glass curves. past 0.15 or so the letters get hard to read
PERSIST = 0.66   # 0.8 smeared the flash too much
WARM_UP = 14

# code panel: (start s, which function, lines to light up one after the other)
# timed by hand against the video. if you rename something in those functions fix it here too or it crashes
PANEL = [(-1.6, "def beams(", ["for b in self.beam_dirs(t)", "miss = np.linalg.norm", "core = 0.6", "flare = float", "self.blind = float"]),
         (2.9, "def trace_boat(", ["pitch, roll, heave = boat_pose(a)", "rot = np.array", "blob(hits, lo, ld", "tube(hits, lo - np.array"]),
         (6.0, "def sea(", ["height, slope = swell", "up = d - 2", "seen = trace(p + up", "glitter = shine", "shade = np.clip"]),
         (9.6, "def fan(", ["off = np.arccos", "behind = ((np.arctan2", "linger = np.where"]),
         (13.2, "def draw(", ["level = np.clip((lum", "char[solid] = POOL", "angle = np.degrees", "char[edge] = stroke[edge]"]),
         (18.4, "def beams(", ["for b in self.beam_dirs(t)", "miss = np.linalg.norm", "core = 0.6", "flare = float", "self.blind = float"])]


def g(ch):
    return ord(ch) - 32

POOL = np.array([[g(c) for c in p] for p in POOLS])
CRAGS = np.array([[g(c) for c in p] for p in CRAG])
STROKES = np.array([g(c) for c in "-\\|/-"])


def smooth(x, lo=0.0, hi=1.0):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x*x*(3 - 2*x)

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Hits:
    def __init__(self, n):
        self.t = np.full(n, 1e9)
        self.id = np.zeros(n, int)
        self.n = np.zeros((n, 3))

    def take(self, t, ok, thing, normal):
        win = ok & (t < self.t)
        self.t[win], self.id[win] = t[win], thing
        self.n[win] = normal[win] if normal.ndim == 2 else normal


def tube(hits, o, d, thing, y0, y1, r0, r1):
    # cone or cylinder standing on the y axis. r0 at the bottom, r1 at the top
    k = (r1 - r0) / (y1 - y0)
    at = r0 + k*(o[:, 1] - y0)
    a = d[:, 0]**2 + d[:, 2]**2 - (k*d[:, 1])**2
    b = 2*(o[:, 0]*d[:, 0] + o[:, 2]*d[:, 2] - k*d[:, 1]*at)
    c = o[:, 0]**2 + o[:, 2]**2 - at**2
    disc = b*b - 4*a*c
    root = np.sqrt(np.maximum(disc, 0))
    a = np.where(np.abs(a) < 1e-9, 1e-9, a)
    for t in ((-b - root)/(2*a), (-b + root)/(2*a)):
        p = o + d * t[:, None]
        r = r0 + k*(p[:, 1] - y0)
        ok = (disc > 0) & (t > 1e-3) & (p[:, 1] >= y0) & (p[:, 1] <= y1) & (r > 0)
        hits.take(t, ok, thing, unit(np.stack([p[:, 0], -k * r, p[:, 2]], 1)))


def plate(hits, o, d, thing, y, radius):
    t = (y - o[:, 1]) / np.where(np.abs(d[:, 1]) < 1e-9, 1e-9, d[:, 1])
    p = o + d * t[:, None]
    ok = (t > 1e-3) & (p[:, 0] ** 2 + p[:, 2] ** 2 < radius ** 2)
    hits.take(t, ok, thing, np.stack([np.zeros(len(t)), -np.sign(d[:, 1]), np.zeros(len(t))], 1))


def blob(hits, o, d, centre, radii, thing=ROCK):
    # squashed sphere, only the bit above water counts
    oo, dd = (o - centre) / radii, d / radii
    a, b, c = (dd*dd).sum(1), 2*(oo*dd).sum(1), (oo*oo).sum(1) - 1
    disc = b*b - 4*a*c
    t = (-b - np.sqrt(np.maximum(disc, 0))) / (2*a)
    p = o + d * t[:, None]
    hits.take(t, (disc > 0) & (t > 1e-3) & (p[:, 1] > 0), thing, unit((p - centre) / radii ** 2))


ROCKS = [((0.0, 0.8, 0.0), (8.6, 3.6, 6.2)), ((-6.6, 0.3, -1.0), (4.6, 2.7, 3.2)), ((6.0, 0.2, -1.6), (4.2, 2.3, 3.0)),
         ((2.0, -0.2, -5.0), (4.6, 1.9, 2.6)), ((-3.2, -0.1, -4.6), (3.2, 1.8, 2.2)), ((-9.8, -0.3, -2.2), (2.4, 1.4, 1.8)),
         ((8.9, -0.4, -3.0), (2.2, 1.1, 1.6)), ((-1.0, 0.4, -3.0), (2.0, 2.9, 1.6)), ((3.6, 0.2, -2.6), (1.7, 2.6, 1.5))]

# kx, kz, cycles per loop, phase, height.  cycles must be whole numbers, same reason as TURNS
WAVES = ((0.85, 0.35, 2, 0.0, 1.0), (-0.55, 1.25, 3, 1.7, 0.7), (1.9, 1.1, 5, 0.4, 0.44), (-2.6, 2.3, 7, 2.9, 0.28))

def swell(x, z, a, waves=WAVES):
    x, z = np.asarray(x, float), np.asarray(z, float)
    height = np.zeros(x.shape)
    slope = np.zeros(x.shape + (2,))
    for kx, kz, beats, phase, amp in waves:
        arg = kx * x + kz * z - beats * a + phase
        height += amp * np.sin(arg)
        slope += amp * np.cos(arg)[..., None] * np.array([kx, kz])
    return height, slope


def boat_pose(a):
    # only the 2 long waves move it. the small ones made it jitter
    h, slope = swell(BOAT[0], BOAT[2], a, WAVES[:2])
    pitch = np.arctan(0.24*slope[0])
    roll = np.arctan(0.30*slope[1])
    return pitch, roll, 0.30*h


def trace_boat(o, d, a):
    pitch, roll, heave = boat_pose(a)
    c, s = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    at = BOAT + np.array([0.0, heave, 0.0])
    # easier to turn the rays than the boat
    lo, ld = (o - at) @ rot, d @ rot
    hits = Hits(len(d))
    blob(hits, lo, ld, np.array([0, 0.15, 0]), np.array([2.8, 0.9, 0.9]), HULL)
    cab = lo - np.array([-0.8, 0, 0])
    tube(hits, cab, ld, CABIN, 0.75, 1.75, 0.66, 0.6)
    plate(hits, cab, ld, CABIN, 1.75, 0.66)
    tube(hits, lo - np.array([0.7, 0, 0]), ld, MAST, 0.85, 4.9, 0.07, 0.045)
    hits.n = hits.n @ rot.T
    return hits


def trace(o, d, sea=True):
    hits = Hits(len(d))
    if sea:
        t = -o[:, 1] / np.where(d[:, 1] > -1e-9, -1e-9, d[:, 1])
        hits.take(t, d[:, 1] < -1e-6, SEA, np.array([0.0, 1.0, 0.0]))
    for centre, radii in ROCKS:
        blob(hits, o, d, np.array(centre), np.array(radii))
    tube(hits, o, d, TOWER, BASE, DECK, 2.7, 1.75)
    tube(hits, o, d, GALLERY, DECK, GLASS, 2.75, 2.75)
    plate(hits, o, d, GALLERY, DECK, 2.75)
    tube(hits, o, d, LANTERN, GLASS, EAVE, 1.25, 1.25)
    tube(hits, o, d, ROOF, EAVE, TIP, 1.8, 0.12)
    plate(hits, o, d, ROOF, EAVE, 1.8)
    tube(hits, o, d, SPIKE, TIP, TIP+1.1, 0.1, 0.06)
    # railing is a tube with holes cut in it. 28 posts
    rail = Hits(len(d))
    tube(rail, o, d, RAIL, GLASS, GLASS + 0.95, 2.7, 2.7)
    p = o + d * rail.t[:, None]
    post = (np.abs(((np.arctan2(p[:, 0], -p[:, 2]) / TAU * 28) % 1.0) - 0.5) > 0.36) | (p[:, 1] > GLASS + 0.80)
    hits.take(rail.t, (rail.id == RAIL) & post, RAIL, rail.n)
    return hits


class Lighthouse:
    def __init__(self):
        self.atlas = make_atlas()
        fwd = unit(LOOK_AT - EYE)
        right = unit(np.array([fwd[2], 0.0, -fwd[0]]))
        up = np.cross(fwd, right)
        self.axes = right, up, fwd
        j, i = np.mgrid[0:ROWS * SUB, 0:COLS * SUB]
        sx, sy = (i + 0.5) / (COLS * SUB) * 2 - 1, 1 - (j + 0.5) / (ROWS * SUB) * 2
        self.d = unit(fwd + right * (sx * TAN_H)[..., None] + up * (sy * TAN_V)[..., None]).reshape(-1, 3)
        self.o = np.broadcast_to(EYE, self.d.shape)
        self.moon = unit(fwd + right * MOON_AT[0] * TAN_H + up * MOON_AT[1] * TAN_V)
        self.fill = unit(np.array([0.55, 0.25, -0.80]))

        rng = np.random.default_rng(12)
        self.hash = rng.integers(0, 8, (ROWS, COLS))
        self.rand = rng.random((ROWS, COLS))
        self.rand2 = rng.random((ROWS, COLS))
        n, band = 430, 300   # stars, + a band of faint ones going across
        col = np.concatenate([rng.integers(0, COLS, n), rng.integers(0, COLS, band)])
        river = (0.06 + 0.26 * col[n:] / COLS) * ROWS + rng.normal(0, 2.2, band)
        row = np.concatenate([rng.integers(0, int(ROWS * 0.66), n), np.clip(river, 0, ROWS * 0.6).astype(int)])
        size = np.concatenate([rng.random(n) ** 2.0, 0.45 * rng.random(band) ** 2.5])
        self.star = dict(col=col, row=row, beat=rng.integers(1, 4, n + band), phase=rng.uniform(0, TAU, n + band),
                         size=size, hue=rng.integers(0, 5, n + band))
        self.spark_beat = rng.integers(3, 10, (ROWS, COLS))
        self.spark_phase = rng.uniform(0, TAU, (ROWS, COLS))
        self.noise = rng.random((16, 64))
        mid = self.d.reshape(ROWS * SUB, COLS * SUB, 3)[:, COLS * SUB // 2, 1]
        self.horizon = int(np.argmax(mid < 0)) // SUB
        self.shore = int(self.project(np.array([0.0, 0.0, -7.0]))[1] / CH)   # waterline in front of the rock
        self.backdrop = self.night()
        # when does a beam first land on the boat (2.7s ish)
        ts = np.arange(0, LOOP/TURNS, 0.02)
        lit = [float(self.fan(BOAT, t)[0]) for t in ts]
        self.found_at = float(ts[int(np.argmax(lit))])

    def project(self, p):
        right, up, fwd = self.axes
        v = p - EYE
        return (v @ right / (v @ fwd) / TAN_H * 0.5 + 0.5) * W, (0.5 - v @ up / (v @ fwd) / TAN_V * 0.5) * ART_H

    def turn(self, t):
        return TAU * TURNS * t / LOOP + TURN0

    def beam_dirs(self, t):
        # two beams, back to back
        turn = self.turn(t)
        flat = np.array([np.cos(turn), 0.0, np.sin(turn)]) * np.cos(TILT)
        return [flat * way + np.array([0.0, -np.sin(TILT), 0.0]) for way in (1, -1)]

    def lamp_sees(self, p, a):
        # can the lamp see this point. dont test the lantern or the deck here, they block everything
        tl = LAMP - p
        dist = np.linalg.norm(tl, axis=-1)
        d = tl / np.maximum(dist, 1e-6)[:, None]
        o = p + d*0.06
        hits = Hits(len(p))
        for centre, radii in ROCKS:
            blob(hits, o, d, np.array(centre), np.array(radii))
        tube(hits, o, d, TOWER, BASE, DECK, 2.7, 1.75)
        blocked = (hits.t < dist - 0.3) | (trace_boat(o, d, a).t < dist - 0.3)
        return (~blocked).astype(float)

    # TODO the boats shadow comes out short, should be long
    def shadowed(self, light, p, t):
        some = light > 0.015
        if some.any():
            light = light.copy()
            light[some] *= self.lamp_sees(p[some], TAU*t/LOOP)
        return light

    def fan(self, p, t, afterglow=AFTERGLOW):
        # how much beam lands on p. returns 2 things, the light right now and
        # the light including what is still in your eye after it went past
        fl = p - LAMP
        away = np.linalg.norm(fl, axis=-1)
        toward = fl / np.maximum(away, 1e-6)[..., None]
        now = np.zeros(p.shape[:-1])
        for axis in self.beam_dirs(t):
            off = np.arccos(np.clip(toward @ axis, -1, 1))
            now = np.maximum(now, np.exp(-(off / SPREAD) ** 2))
        now = now / (1 + away / 70.0)
        # angle between the point and the nearest beam, looking from above. goes negative once the beam has gone past.
        # % pi not % 2pi because there are 2 beams
        behind = ((np.arctan2(p[..., 2], p[..., 0]) - self.turn(t) + np.pi / 2) % np.pi) - np.pi / 2
        drop = np.arctan2(-fl[..., 1], np.hypot(fl[..., 0], fl[..., 2]))
        reach = np.exp(-((drop - TILT) / SPREAD) ** 2) / (1 + away / 70.0)
        speed = TAU*TURNS/LOOP
        linger = np.where(behind < 0, np.exp(behind / (speed * afterglow)), 0.0) * reach
        return now, np.maximum(now, 0.9 * linger)

    def surface(self, hits, o, d, flare, t):
        p = o + d * hits.t[:, None]
        n, thing = hits.n, hits.id
        rgb = np.zeros((len(d), 3))
        rim = np.clip(n @ self.moon, 0, 1) ** 0.8  # moon is behind so it only catches edges
        fill = np.clip(n @ self.fill, 0, 1)
        to_lamp = LAMP - p
        facing = (unit(to_lamp) * n).sum(1)
        near = 1.0 / (1.0 + (to_lamp ** 2).sum(1) * 0.20)
        lamp = near * np.clip(facing, 0, 1)
        swept, _ = self.fan(p, t)
        swept = self.shadowed(np.where(thing == ROCK, swept * smooth(facing, -0.15, 0.30), 0.0), p, t)
        light = (NIGHT * (0.42 + 1.05 * fill[:, None]) + MOONLIGHT * 1.25 * rim[:, None]
                 + LAMPLIGHT * 2.2 * (lamp * (0.7 + 0.9 * flare))[:, None] + LAMPLIGHT * (1.6 * swept * (0.4 + 0.6 * fill))[:, None])
        ang = np.arctan2(p[:, 0], -p[:, 2])  # 0 = facing us

        m = thing == TOWER
        band = np.floor((p[:, 1] - BASE) / ((DECK - BASE) / 5)).astype(int)
        rgb[m] = (np.where((band % 2 == 0)[:, None], WHITE, RED) * light)[m]
        door = m & (np.abs(ang) < 0.20) & (p[:, 1] < BASE + 3.4)
        rgb[door] = (np.array([0.22, 0.15, 0.12]) * light)[door]
        for y, turn in ((8.4, 0.42), (12.2, -0.50), (15.6, 0.30)):
            win = m & (np.abs(ang - turn) < 0.10) & (np.abs(p[:, 1] - y) < 0.48)
            rgb[win] = LAMPLIGHT * (0.85 + 0.10 * np.sin(3 * TAU * t / LOOP + y))
        m = thing == ROCK
        rough = 0.95 + 0.65 * np.sin(p[:, 0] * 2.3 + p[:, 1] * 3.1) * np.sin(p[:, 2] * 1.9 + p[:, 1] * 2.2)
        wet = smooth(1.2 - p[:, 1], 0.0, 1.0)
        rgb[m] = (STONE * (rough * (1 - 0.45 * wet))[:, None] * light)[m]
        for part, colour in ((GALLERY, IRON), (RAIL, IRON * 1.5), (ROOF, np.array([0.30, 0.12, 0.13])), (SPIKE, IRON * 1.6)):
            m = thing == part
            rgb[m] = (colour * light)[m]
        m = thing == LANTERN
        bars = np.abs(((ang / TAU * 10) % 1.0) - 0.5) > 0.42
        glass = LAMPLIGHT * (0.75 + 2.6 * flare) * (1 - 0.25 * np.abs(p[:, 1] - LAMP[1]))[:, None]
        rgb[m] = np.where(bars[:, None], IRON * 0.5, glass)[m]

        # boat. no lights on it, it only shows when the beam is on it
        lit =LAMPLIGHT * 1.9 * (0.45 + 0.55 * np.clip(facing, 0, 1))[:, None]
        hull = np.where((p[:, 1] > 0.62)[:, None], np.array([0.88, 0.88, 0.84]), np.array([0.62, 0.20, 0.15]))
        port = (np.abs(p[:, 0] - (BOAT[0] - 0.8)) < 0.28) & (np.abs(p[:, 1] - 1.30) < 0.20)
        cabin = np.where(port[:, None], np.array([0.10, 0.12, 0.16]), np.array([0.86, 0.87, 0.90]))
        for part, colour in ((HULL, hull), (CABIN, cabin), (MAST, np.array([0.78, 0.66, 0.48]))):
            m = thing == part
            rgb[m] = (colour * lit)[m]
        return rgb

    def sea(self, hits, d, flare, t):
        a = TAU*t/LOOP
        p = EYE + d * hits.t[:, None]
        x, z = p[:, 0], p[:, 2]
        far = smooth(hits.t, 30.0, 260.0)
        height, slope = swell(x, z, a)
        crest = smooth(height / 2.42, -0.1, 0.75)   # 2.42 = all the wave heights added up
        # mirror ray for the reflecton. the waves tilt it, but only a bit
        # 0.11 tore the tower reflection to pieces, 0.055 keeps it together
        n =unit(np.stack([-slope[:, 0] * 0.055, np.ones(len(x)), -slope[:, 1] * 0.055], 1))
        up = d - 2 * (d * n).sum(1, keepdims=True) * n
        up[:, 1] = np.abs(up[:, 1])
        seen = trace(p + up * 0.01, up, sea=False)
        mirror = self.surface(seen, p, up, flare, t)
        shine = np.clip(up @ self.moon, 0, 1)
        glitter = shine ** 260 * 2.2 + shine ** 40 * 0.16
        rgb = SEA_BLUE * (0.20 + 0.50 * crest * (1 - 0.6 * far))[:, None] + MOONLIGHT * (glitter * (0.35 + 0.65 * crest))[:, None]
        rgb = rgb + np.where((seen.id != SKY)[:, None], mirror, 0.0) * (0.45 + 0.55 * crest)[:, None]
        swept, _ = self.fan(p, t)
        raw = swept
        swept = self.shadowed(swept, p, t)
        shade = np.clip((raw - swept) * 4.0, 0, 1)
        rgb = rgb + LAMPLIGHT * (swept * 1.35 * (0.40 + 0.60 * crest))[:, None]
        _, wake = self.fan(p, t, WAKE)
        wake = self.shadowed(wake, p, t)
        return rgb * (1 - 0.55 * shade)[:, None], crest, np.clip(wake - raw, 0, 1), shade

    def beams(self, d, depth, t):
        # beams in the air. closest distance between each view ray and the beam axis,
        # small distance = the ray goes through the beam so it lights up
        total = np.zeros(len(d))
        scr = np.zeros((len(d), 2))
        right, up, fwd = self.axes
        w = EYE - LAMP
        for b in self.beam_dirs(t):
            db, dw, bw = d @ b, d @ w, b @ w
            across = np.maximum(1 - db * db, 0.03)
            on_ray, on_beam = (db * bw - dw) / across, (bw - db * dw) / across
            miss = np.linalg.norm(w + d * on_ray[:, None] - b * on_beam[:, None], axis=1)
            wide = 0.30 + on_beam * BEAM_HALF
            core = 0.6 * np.exp(-(miss / wide) ** 2) + 0.4 * np.exp(-(miss / (1.8 * wide)) ** 2)
            lit = core * np.minimum(wide / np.sqrt(across), 4.0) * 0.20 * np.exp(-np.clip(on_beam, 0, None) / 60.0)
            lit = lit * (on_beam > 0.6) * (on_ray > 0) * (on_ray < depth)
            total += np.minimum(lit, 1.5)
            flat = np.array([b @ right / TAN_H * W, -(b @ up) / TAN_V * ART_H])
            scr += lit[:, None] * flat / max(np.linalg.norm(flat), 1e-6)
        # the flash, when a beam points straight at us
        to_us = np.arctan2(EYE[2] - LAMP[2], EYE[0] - LAMP[0])
        off = ((self.turn(t) - to_us + np.pi / 2) % np.pi) - np.pi / 2
        flare = float(np.exp(-(off / 0.15) ** 2))
        self.blind = float(np.exp(-(off / 0.27) ** 2))
        return total, scr, flare

    def cells(self, x):
        # one value per ray -> (rows, cols, 9)
        x = x.reshape((ROWS, SUB, COLS, SUB) + x.shape[1:])
        return np.moveaxis(x, 2, 1).reshape((ROWS, COLS, SUB * SUB) + x.shape[4:])

    def draw(self, ids, depth, colour, kinds, step):
        # all 9 rays on the same thing -> letter, heavier = brighter
        # edge going through the cell  -> a stroke  - \ | /  along the edge
        centre = ids[:, :, 4]     # the middle ray
        mean = colour.mean(2)
        lum = mean @ LUM
        char = np.zeros((ROWS, COLS), int)
        ink = np.zeros((ROWS, COLS, 3))
        solid = np.isin(centre, kinds)
        level = np.clip((lum ** 0.7 * 6.0 + 0.45).astype(int), 0, 5)
        pick = (self.hash + step) % 8
        char[solid] = POOL[level, pick][solid]
        rock = centre == ROCK
        char[rock] = CRAGS[level, pick][rock]
        ink[solid] = (mean * 1.55 + 0.04)[solid]

        isk = np.isin(ids, kinds)
        front = np.take_along_axis(ids, np.where(isk, depth, 1e9).argmin(2)[..., None], 2)[..., 0]
        mask = (ids == front[..., None]) & isk
        edge = mask.any(2) & ~mask.all(2)
        m = mask.reshape(ROWS, COLS, SUB, SUB).astype(float)
        gx = (m[..., 2].mean(-1) - m[..., 0].mean(-1)) / CW
        gy = (m[..., 2, :].mean(-1) - m[..., 0, :].mean(-1)) / CH
        angle = np.degrees(np.arctan2(gx, gy)) % 180
        stroke = STROKES[np.digitize(angle, [22, 68, 112, 158])]
        low = (gy > 0) & (m.mean((-1, -2)) < 0.45) & ((angle < 22) | (angle >= 158))
        stroke = np.where(low, g("_"), stroke)    # flat edge low in the cell, _ sits better than -
        own = (colour * mask[..., None]).sum(2) / np.maximum(mask.sum(2), 1)[..., None]
        char[edge] = stroke[edge]
        ink[edge] = (own * 1.45 + 0.10)[edge]
        return char, ink, solid, edge

    def grid(self, t):
        a = TAU * t / LOOP
        cells = self.cells
        hits = trace(self.o, self.d)
        beam, bdir, flare = self.beams(self.d, hits.t, t)
        rgb = self.surface(hits, self.o, self.d, flare, t)
        water = hits.id == SEA
        sub = Hits(int(water.sum()))
        sub.t, sub.id, sub.n = hits.t[water], hits.id[water], hits.n[water]
        rgb[water], crest, wake, shade = self.sea(sub, self.d[water], flare, t)

        def spread(v):
            out = np.zeros(len(water))
            out[water] = v
            return cells(out)

        ids, depth, colour = cells(hits.id), cells(hits.t), cells(rgb)
        centre = ids[:, :, 4]
        mean = colour.mean(2)
        lum = mean @ LUM
        step = int(t*2)     # letters change twice a second
        char, ink, solid, edge = self.draw(ids, depth, colour, SOLID, step)

        sea_cell = (centre == SEA) & ~edge
        c9 = spread(crest)[:, :, 4]
        bright = np.clip(lum * 2.2, 0, 1)
        r = self.rand
        calm = np.select([c9 > 0.72, c9 > 0.46, c9 > 0.26, c9 > 0.12], [g("~"), g("-"), g("_"), g(".")], g(" "))
        lit = np.select([bright > 0.62, bright > 0.42, bright > 0.26, bright > 0.14],
                        [np.where(r > 0.6, g("*"), g("=")), np.where(r > 0.5, g("="), g("~")),
                         np.where(r > 0.5, g("~"), g("-")), np.where(r > 0.5, g("-"), g("_"))], 0)
        mark = np.where((lit > 0) & ~((c9 < 0.22) & (r > 0.45)), lit, calm)
        sh9 = spread(shade).mean(2)
        mark = np.where(sh9 > 0.22, np.where(r > 0.88, g("."), g(" ")), mark)
        char[sea_cell] = mark[sea_cell]
        ink[sea_cell] = (mean * 2.0 + SEA_BLUE * 0.30)[sea_cell]

        # star reflections. only the bigger ones, and only where the water is dark
        s = self.star
        sb, sglyph, stint = self.starlight(a + 1.0)
        below = 2 * self.horizon - s["row"] + 2
        ok = (below < ROWS) & (s["size"] > 0.25)
        rr, cc = below[ok], np.clip(s["col"][ok] + np.round(1.5 * np.sin(3 * a + s["phase"][ok])).astype(int), 0, COLS - 1)
        dark = sea_cell[rr, cc] & (bright[rr, cc] < 0.14)
        char[rr[dark], cc[dark]] = np.where(sb[ok][dark] > 0.6, g("*"), g("."))
        ink[rr[dark], cc[dark]] = (stint[ok] * sb[ok][:, None] * 0.55)[dark]

        # plankton where the beam just was
        spark = spread(wake).mean(2) * (0.35 + 0.65 * np.clip(np.sin(self.spark_beat * a + self.spark_phase), 0, 1))
        alive = sea_cell & (spark > 0.10 + 0.55 * self.rand2)
        char[alive] = np.select([spark > 0.55, spark > 0.32], [g("*"), g("+")], g("."))[alive]
        ink[alive] = (PLANKTON * (0.35 + 1.5 * spark)[..., None])[alive]

        fog = self.mist(t)
        veil = (fog > 0.10) & (r < 0.25 + fog) & ~np.isin(centre, TOWER_PARTS) & ~edge
        veil &= (ink @ LUM) < 0.30 + 0.35 * fog
        char[veil] = np.select([fog > 0.75, fog > 0.50, fog > 0.28], [g("="), g("~"), g("-")], g("."))[veil]
        ink[veil] = (MIST * (0.20 + 0.55 * fog)[..., None])[veil]

        # the boat is there the whole time but we dont draw it till the beam has found it.
        # after that it stays a bit visible (KNOWN)
        _, shown = self.fan(BOAT, t)
        known = float(smooth(t, self.found_at - 0.3, self.found_at) * (1 - smooth(t, *LOST)))
        shown = max(float(np.clip(shown * 3.2, 0, 1)), KNOWN) * known
        on_boat = np.zeros((ROWS, COLS), bool)
        if shown > 0.04:
            boat = trace_boat(self.o, self.d, a)
            brgb = self.surface(boat, self.o, self.d, flare, t) * shown
            brgb = brgb * (1 - 0.5 * (shown < 0.5)) + NIGHT * 0.20 * known * (boat.id != SKY)[:, None]
            bd = cells(boat.t)
            bchar, bink, bsolid, bedge = self.draw(cells(boat.id), bd, cells(brgb), BOAT_PARTS, step)
            on_boat = (bsolid | bedge) & (bd.min(2) < depth.min(2)) & (r < shown * 4.0)
            char[on_boat], ink[on_boat] = bchar[on_boat], (bink * (0.35 + 0.65 * shown))[on_boat]

        sky = (ids == SKY).all(2)
        moon = self.heavens(char, ink, sky, t, a)

        # beams last, over everything
        b9, dir9 = cells(beam).mean(2), cells(bdir).mean(2)
        b9 = b9 * (1 + 1.3 * fog) * (1 - 0.92 * np.clip(sh9 * 2.5, 0, 1))
        slope = np.degrees(np.arctan2(-dir9[..., 1], dir9[..., 0])) % 180
        ray = np.array([g(c) for c in "-/|\\-"])[np.digitize(slope, [22, 68, 112, 158])]
        glyph = np.select([b9 > 0.95, b9 > 0.42, b9 > 0.18], [g("="), ray, g(":")], g("."))
        shows = (b9 > 0.03) & (b9 > r * 0.58) & ~edge & ~moon & ~on_boat & (~solid | (b9 > 0.6))
        char[shows] = glyph[shows]
        ink[shows] = np.maximum(ink, LAMPLIGHT * np.clip(0.20 + 0.95 * b9, 0, 1.4)[..., None])[shows]
        ink += LAMPLIGHT * (0.30 * np.clip(b9, 0, 1.2))[..., None] * (char > 0)[..., None]

        pitch, _, heave = boat_pose(a)
        info = dict(bearing=np.degrees(self.turn(t)) % 360, found=known > 0.5, pitch=np.degrees(pitch), heave=heave,
                    letters=int((char > 0).sum()), sparks=int(alive.sum()))
        return char, ink, flare, info

    def starlight(self, a):
        s = self.star
        tw = 0.5 + 0.5 * np.sin(s["beat"] * a + s["phase"])
        b = 0.16 + 0.84 * s["size"] * (0.30 + 0.70 * tw)
        glyph = np.where(b > 0.80, g("*"), np.where(b > 0.55, g("+"), np.where(b > 0.30, g("'"), g("."))))
        tint = np.array([[1, 1, 1], [0.72, 0.82, 1.0], [1.0, 0.84, 0.92], [0.80, 0.74, 1.0], [0.70, 1.0, 0.92]])[s["hue"]]
        return b, glyph, tint

    def drift(self, row, col, t, tall, wraps=1):
        # blurry noise that slides sideways and wraps
        u = (col / COLS + wraps * t / LOOP) % 1.0 * 64
        v = np.clip(row / tall, 0, 0.999) * 15
        i, j = u.astype(int), v.astype(int)
        fu, fv = smooth(u - i), smooth(v - j)
        n = self.noise
        return ((n[j, i % 64] * (1 - fu) + n[j, (i + 1) % 64] * fu) * (1 - fv)
                + (n[j + 1, i % 64] * (1 - fu) + n[j + 1, (i + 1) % 64] * fu) * fv)

    def mist(self, t):
        row, col = np.mgrid[0:ROWS, 0:COLS]
        far = np.exp(-((row - self.horizon - 1) / 3.0) ** 2) * self.drift(row - self.horizon + 7, col, t, 14, 1)
        near = np.exp(-((row - self.shore) / 2.6) ** 2) * self.drift(row - self.shore + 6, COLS - col, t, 14, 2) * 0.85
        return smooth(np.maximum(far, near), 0.26, 0.74)

    def night(self):
        # colour behind the letters. sky, sea, a glow on the horizon and one round the moon
        y, x = np.mgrid[0:ART_H, 0:W].astype(np.float32)
        edge = (self.horizon + 0.5) * CH
        up = np.clip((edge - y) / edge, 0, 1)[..., None]
        down = np.clip((y - edge) / (ART_H - edge), 0, 1)[..., None]
        sky = np.array([0.018, 0.016, 0.070]) * up + np.array([0.105, 0.060, 0.190]) * (1 - up) ** 1.6
        sea = np.array([0.030, 0.085, 0.130]) * (1 - down) ** 2 + np.array([0.004, 0.022, 0.040])
        out = np.where(y[..., None] < edge, sky, sea)
        out = out + np.array([0.13, 0.09, 0.22]) * np.exp(-((y - edge) / 110.0) ** 2)[..., None]
        mx, my = (MOON_AT[0] * 0.5 + 0.5) * W, (0.5 - MOON_AT[1] * 0.5) * ART_H
        out = out + np.array([0.26, 0.26, 0.42]) * np.exp(-(np.hypot(x - mx, y - my) / 260.0) ** 2)[..., None]
        return out.astype(np.float32)

    def heavens(self, char, ink, sky, t, a):
        s = self.star
        b, glyph, tint = self.starlight(a)
        seen = sky[s["row"], s["col"]]
        char[s["row"][seen], s["col"][seen]] = glyph[seen]
        ink[s["row"][seen], s["col"][seen]] = (tint * b[:, None])[seen]

        # 2 shooting stars: start s, col, row, dx, dy
        for start, c0, r0, dx, dy in ((6.3, 0.80, 0.05, -1.0, 0.42), (15.2, 0.22, 0.09, 1.0, 0.36)):
            age = (t - start) / 0.75
            if 0 <= age < 1:
                for k in range(11):
                    c = int((c0 + dx * 0.30 * (age - 0.022 * k)) * COLS)
                    r = int((r0 + dy * 0.30 * (age - 0.022 * k)) * ROWS)
                    if age - 0.022 * k >= 0 and 0 <= c < COLS and 0 <= r < ROWS and sky[r, c]:
                        fade = np.sin(np.pi * age) * (1 - k / 11) ** 1.5
                        char[r, c] = g("*") if k == 0 else g("-") if k < 6 else g(".")
                        ink[r, c] = np.array([1.0, 0.97, 0.92]) * (0.25 + 1.0 * fade)

        row, col = np.mgrid[0:ROWS, 0:COLS]
        cloud = smooth(self.drift(row - ROWS * 0.20, col, t, ROWS * 0.20) * np.exp(-((row - ROWS * 0.30) / (ROWS * 0.055)) ** 2), 0.50, 0.80)
        cl = sky & (cloud > 0.12)
        char[cl] = np.select([cloud > 0.75, cloud > 0.45], [g("="), g("~")], g("-"))[cl]
        ink[cl] = (np.array([0.56, 0.48, 0.78]) * (0.30 + 0.60 * cloud)[..., None])[cl]

        # moon. 4x4 samples a cell for this one, otherwise the bottom of it looked chopped off
        cx, cy = (MOON_AT[0] * 0.5 + 0.5) * W, (0.5 - MOON_AT[1] * 0.5) * ART_H
        rad = 112.0
        k = (np.arange(4) + 0.5) / 4
        px = (col[..., None, None] + k[None, None, None, :]) * CW - cx
        py = (row[..., None, None] + k[None, None, :, None]) * CH - cy
        inside = (np.hypot(px, py) < rad) & (np.hypot(px - 0.50 * rad, py + 0.10 * rad) > rad * 0.93)
        cover = inside.mean((-1, -2))
        gx = (inside[..., 2:].mean((-1, -2)) - inside[..., :2].mean((-1, -2))) / CW
        gy = (inside[..., 2:, :].mean((-1, -2)) - inside[..., :2, :].mean((-1, -2))) / CH
        rim = STROKES[np.digitize(np.degrees(np.arctan2(gx, gy)) % 180, [22, 68, 112, 158])]
        thin = np.where(gy > 0, np.where(self.rand > 0.5, g("."), g(",")), np.where(self.rand > 0.5, g("'"), g("`")))
        soft = np.select([cover > 0.62, cover > 0.34], [np.where(self.rand > 0.5, g("0"), g("O")), np.where(self.rand > 0.5, g("o"), g("c"))], 0)
        glyph = np.select([cover > 0.86, cover > 0.34, cover > 0.20], [np.where(self.rand > 0.5, g("#"), g("@")), soft, rim], thin)
        moon = (cover > 0.10) & sky
        char[moon] = glyph[moon]
        ink[moon] = (np.array([1.0, 0.95, 0.88]) * (0.95 + 0.50 * np.clip(cover * 1.4, 0, 1))[..., None])[moon]
        dist = np.hypot((col + 0.5) * CW - cx, (row + 0.5) * CH - cy) / rad
        halo = sky & (cover < 0.02) & (dist < 1.45) & (dist > 0.95) & (self.rand < (1.45 - dist))
        char[halo] = g(".")
        ink[halo] = np.array([0.55, 0.60, 0.75]) * 0.55
        return moon

    def frame(self, t):
        char, ink, flare, info = self.grid(t)
        mask = self.atlas[char].transpose(0, 2, 1, 3).reshape(ART_H, W, 1)
        lit = mask * np.repeat(np.repeat(np.clip(ink, 0, 2.0), CH, 0), CW, 1)
        small = Image.fromarray((np.clip(lit, 0, 1) * 255).astype(np.uint8)).resize((W // 4, ART_H // 4), Image.BOX)
        near = np.asarray(small.filter(ImageFilter.GaussianBlur(2.2)).resize((W, ART_H), Image.BILINEAR), np.float32) / 255
        far = np.asarray(small.filter(ImageFilter.GaussianBlur(17)).resize((W, ART_H), Image.BILINEAR), np.float32) / 255
        out = self.backdrop * (1 - mask) + lit + 0.7*near + 0.85*far     # 2 glows, tight one and a wide one
        lx, ly = self.project(LAMP)
        yy, xx = np.mgrid[0:ART_H, 0:W]
        away = np.hypot(xx - lx, yy - ly)
        out = out + LAMPLIGHT * ((0.14 + 1.1 * flare) * np.exp(-(away / 200.0) ** 2))[..., None]
        out = out + (LAMPLIGHT * 0.8 + 0.2) * (self.blind ** 1.3 * (0.34 + 1.0 * np.exp(-away / 620.0)))[..., None]
        return (np.clip(out, 0, 1) * 255).astype(np.uint8).tobytes(), info


def make_atlas():
    # every printable character drawn once into a 9x18 tile
    font = None
    for name, size in FONTS:
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            pass
    if font is None:
        raise SystemExit("no monospace font found, put a .ttf path in FONTS")
    thin = "bold" not in font.getname()[1].lower() and "b.ttf" not in name.lower()
    ascent, descent = font.getmetrics()
    x, y = (CW - font.getlength("M")) / 2, (CH - (ascent + descent)) / 2
    atlas = np.zeros((95, CH, CW), np.float32)
    for i in range(95):
        tile = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(tile).text((x, y), chr(32 + i), font=font, fill=255)
        glyph = np.asarray(tile, np.float32) / 255
        if thin:   # font has no bold, so print it twice 1px apart
            glyph = np.maximum(glyph, 0.75 * np.roll(glyph, 1, axis=1) * (np.arange(CW) > 0))
        atlas[i] = glyph
    return atlas


def small_font(size):
    for name in ("lucon.ttf", "consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()

def bloom(im, radius, gain):
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), np.float32) * gain


# everything that isnt the picture: tv glass, the readouts, and the strip of code underneath
# (the code strip is this file reading itself)
class Panel:
    def __init__(self):
        self.src = Path(__file__).read_text(encoding="utf-8").splitlines()
        self.font = small_font(19)
        self.hud = small_font(21)
        self.cache = {}
        self.make_tube()

    def make_tube(self):
        # old tv glass, worked out once. for the bulge every pixel looks up a spot
        # a bit further out in the flat picture
        y, x = np.mgrid[0:ART_H, 0:W].astype(np.float32)
        u, v = (x + 0.5) / W * 2 - 1, (y + 0.5) / ART_H * 2 - 1
        k = (1 + BULGE * (u * u + v * v)) / (1 + BULGE)
        sx, sy = (u * k + 1) / 2 * W - 0.5, (v * k + 1) / 2 * ART_H - 0.5
        inside = (sx >= 0) & (sx <= W - 1) & (sy >= 0) & (sy <= ART_H - 1)
        sx, sy = np.clip(sx, 0, W - 1.001), np.clip(sy, 0, ART_H - 1.001)
        self.x0, self.y0 = sx.astype(np.int32), sy.astype(np.int32)
        self.fx, self.fy = (sx - self.x0)[..., None], (sy - self.y0)[..., None]
        yy = np.arange(ART_H, dtype=np.float32)[:, None, None]
        self.lines = 1 - SCANLINES * (0.5 + 0.5 * np.cos(TAU * (yy + 0.5) / 4.5))
        fall = 1 - CORNERS * (u * u * v * v + 0.18 * (u ** 6 + v ** 6))
        vig = 1 - VIGNETTE * smooth(np.hypot(u / 1.08, v - 0.12), 0.55, 1.45)
        rim = 1 - (np.abs(u) ** 6 + np.abs(v) ** 6) ** (1 / 6)
        glass = smooth(rim, 0.0, 0.02) * (0.72 + 0.28 * smooth(rim, 0.0, 0.15))    # black outside, a bit dimmer just inside
        self.glass = (fall * vig * glass * inside)[..., None].astype(np.float32)

    def tube(self, art):
        # scanlines go on before the warp so they bend with the picture
        a = art.astype(np.float32) * self.lines
        x0, y0, fx, fy = self.x0, self.y0, self.fx, self.fy
        top = a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx
        bot = a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx
        return np.clip((top + (bot - top) * fy) * self.glass, 0, 255).astype(np.uint8)

    def code(self, t):
        k = max(i for i, sec in enumerate(PANEL) if sec[0] <= t)
        start, marker, keys = PANEL[k]
        end = PANEL[k + 1][0] if k + 1 < len(PANEL) else PANEL[1][0] + LOOP
        which = min(int((t - start) / (end - start) * len(keys)), len(keys) - 1)
        top = next(i for i, line in enumerate(self.src) if line.lstrip().startswith(marker))
        hot = next(i for i in range(top, len(self.src)) if keys[which] in self.src[i])
        first = max(top - 1, hot - 9)     # lit line stays about a third of the way down
        if (first, hot) not in self.cache:
            im = Image.new("RGB", (W, H - ART_H), (9, 10, 16))
            dr = ImageDraw.Draw(im)
            dr.line((0, 0, W, 0), fill=(46, 50, 70))
            dr.text((22, 14), "lighthouse.py", font=self.font, fill=(120, 126, 160))
            lit = Image.new("RGB", im.size, (0, 0, 0))
            for row in range(23):
                n = first + row
                if n >= len(self.src):
                    break
                line, y = self.src[n], 52 + row * 27
                if n == hot:
                    dr.rectangle((0, y - 4, W, y + 22), fill=(34, 36, 58))
                    dr.text((6, y), ">", font=self.font, fill=(255, 226, 150))
                    ImageDraw.Draw(lit).text((92, y), line[:84], font=self.font, fill=(255, 226, 150))
                dr.text((22, y), f"{n + 1:4d}", font=self.font, fill=(70, 74, 100))
                colour = (104, 140, 120) if line.lstrip().startswith("#") else (150, 158, 188)
                if line.lstrip().startswith("def "):
                    colour = (200, 184, 150)
                if n != hot:
                    dr.text((92, y), line[:84], font=self.font, fill=colour)
            out = np.asarray(im, np.float32) + bloom(lit, 6, 1.1) + np.asarray(lit, np.float32)
            self.cache = {(first, hot): np.clip(out, 0, 255).astype(np.uint8)}
        return self.cache[(first, hot)]

    def readouts(self, art, info):
        # text goes on its own black layer so it can be blurred for the glow
        layer = Image.new("RGB", (W, ART_H), (0, 0, 0))
        dr = ImageDraw.Draw(layer)
        dim, hi = (150, 158, 200), (236, 238, 255)
        dr.text((122, 80), f"Fl W 5s 20m   brg {info['bearing']:03.0f}", font=self.hud, fill=dim)
        dr.text((W - 122, 80), "ascii.in.motion", font=self.hud, fill=hi, anchor="ra")
        boat = "vessels 0"
        if info["found"]:
            boat = f"vessels 1   pitch {info['pitch']:+03.0f}   heave {info['heave']:+.1f}m"
        dr.text((120, ART_H - 150), boat, font=self.hud, fill=hi if info["found"] else dim)
        dr.text((120, ART_H - 120), f"letters {info['letters']}   sparks {info['sparks']}", font=self.hud, fill=dim)
        back = art.astype(np.float32)
        back[ART_H - 162:ART_H - 86, 106:660] *= 0.5    # cant read text over the sea otherwise. 0.3 looked like a black box
        out = back + bloom(layer, 7, 1.6) + bloom(layer, 2, 0.6) + np.asarray(layer, np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def compose(self, art, info, t):
        return np.concatenate([self.tube(self.readouts(art, info)), self.code(t)], 0)


_piece = None


def _work(i):
    global _piece
    if _piece is None:
        _piece = Lighthouse()
    return _piece.frame(i / FPS)


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("need ffmpeg: install it or pip install imageio-ffmpeg")

def fade(art, before):
    # old screens dont go dark straight away, bright things leave a trail
    if before is None:
        return art.copy()
    return np.maximum(art, (before * PERSIST).astype(np.uint8))


def render(out, workers):
    total = round(LOOP * FPS)
    cmd = [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    panel = Panel()
    # the trails mean frame 0 depends on the frames before it. so render the last
    # WARM_UP frames first and throw them away, then the loop doesnt pop
    order = [(i - WARM_UP) % total for i in range(WARM_UP)] + list(range(total))
    glow = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc, Pool(workers) as pool:
        for n, (data, info) in enumerate(pool.imap(_work, order)):
            glow = fade(np.frombuffer(data, np.uint8), glow)
            i = n - WARM_UP
            if i < 0:
                continue
            #print(i, info)
            enc.stdin.write(panel.compose(glow.reshape(ART_H, W, 3), info, i / FPS).tobytes())
            if i % 30 == 0:
                print(f"{i}/{total}", flush=True)
        enc.stdin.close()
        if enc.wait():
            raise SystemExit("ffmpeg failed")


def still(out, t):
    piece, panel, glow = Lighthouse(), Panel(), None
    for k in range(6, -1, -1):
        data, info = piece.frame((t - k / FPS) % LOOP)
        glow = fade(np.frombuffer(data, np.uint8), glow)
    Image.fromarray(panel.compose(glow.reshape(ART_H, W, 3), info, t)).save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, help="seconds, write one frame instead of the video")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("-o", "--out", type=Path)
    args = ap.parse_args()
    if args.still is not None:
        out = args.out or HERE / "lighthouse.png"
        still(out, args.still)
    else:
        out = args.out or HERE / "lighthouse.mp4"
        render(out, args.workers)
    print(out)
