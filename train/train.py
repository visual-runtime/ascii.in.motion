# train.py
# (c) 2026 visual-runtime. personal use only, see LICENSE.txt
#
#   python train.py               -> train.mp4
#   python train.py --still 6.5   -> one frame at 6.5s
#
# looking out of a train at sunset. near stuff goes past fast, far stuff slow,
# a pole every now and then. camera held in hand so it never sits still
# all dots, 108 across

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import argparse, shutil, subprocess
from pathlib import Path
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
W, H, FPS, LOOP = 1080, 1920, 30, 20.0
ART_H = 1242      # picture on top, code under it
SIDE = 108        # instagram cuts the sides on tall phones
AW = W - 2*SIDE   # the bit that has to stay in view. the dots still go right across
CELL = 8
CC, CR = W//CELL, ART_H//CELL      # 135 x 155 dots
FS = 3            # each dot is the average of 3x3 samples
FW, FH = CC*FS, CR*FS
COLOURS = 56
TAU = 2*np.pi

# window corners as fractions of the picture. we're looking at it from the side so the top slopes
WIN = [(0.13, 0.265), (0.87, 0.165), (0.895, 0.785), (0.115, 0.775)]
HORIZON = 0.60

def c(*v): return np.array(v, np.float32)

BLUE      = c(0.14, 0.36, 0.46)
LAVENDER  = c(0.78, 0.80, 0.87)
GREYBLUE  = c(0.41, 0.51, 0.56)
PEACH     = c(0.95, 0.79, 0.57)
SUN       = c(0.93, 0.95, 0.90)
GLOWY     = c(1.00, 0.92, 0.74)
ORANGE    = c(0.96, 0.70, 0.44)
PINK      = c(0.99, 0.50, 0.42)
REDPINK   = c(0.93, 0.38, 0.37)
LOW       = c(0.98, 0.47, 0.30)     # right down at the horizon
FAR       = c(0.40, 0.17, 0.14)
GROUND    = c(0.36, 0.16, 0.12)
DIRT      = c(0.16, 0.09, 0.09)
WALL      = c(0.20, 0.13, 0.14)
FRAME     = c(0.11, 0.07, 0.08)
WARM      = c(0.62, 0.26, 0.14)
LIGHT     = c(1.00, 0.62, 0.34)
GAP       = c(0.025, 0.018, 0.02)

rng = np.random.default_rng(11)


def smooth(a, b, x):
    k = np.clip((x - a)/(b - a), 0, 1)
    return k*k*(3 - 2*k)

def mix(a, b, k):
    k = np.asarray(k)[..., None] if np.ndim(k) else k
    return a + (b - a)*k


def hash2(ix, iy, seed):
    h = np.sin(ix*127.1 + iy*311.7 + seed*74.7)*43758.5453
    return h - np.floor(h)

def noise(x, y, seed=0):
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx*fx*(3 - 2*fx), fy*fy*(3 - 2*fy)
    a, b = hash2(ix, iy, seed), hash2(ix + 1, iy, seed)
    cc, d = hash2(ix, iy + 1, seed), hash2(ix + 1, iy + 1, seed)
    return a + (b - a)*fx + (cc - a)*fy + (a - b - cc + d)*fx*fy

def fbm(x, y, n=5, seed=0):
    t, amp, tot = 0, 0.5, 0
    for i in range(n):
        t = t + amp*noise(x, y, seed + i)
        tot += amp
        x, y = x*2.03 + 1.7, y*2.03 - 0.9
        amp *= 0.5
    return t/tot


yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float64) + 0.5
U, V = (xx/FW*W - SIDE)/AW, yy/FH     # U is 0..1 across the middle part, a bit past that at the sides


def window():
    # how far outside the glass each sample is (negative = inside). corners rounded off
    pts = [((SIDE + a*AW)/W*FW, b*FH) for a, b in WIN]
    ds = []
    for i in range(4):
        (ax, ay), (bx, by) = pts[i], pts[(i + 1) % 4]
        nx, ny = by - ay, -(bx - ax)
        ds.append(((xx - ax)*nx + (yy - ay)*ny)/np.hypot(nx, ny))
    k = 6.0
    return k*np.log(sum(np.exp(d/k) for d in ds))

EDGE = window()
GLASS = smooth(1.2, -1.2, EDGE)


def sky():
    top = WIN[0][1] + (WIN[1][1] - WIN[0][1])*(U - WIN[0][0])/(WIN[1][0] - WIN[0][0])
    s = np.clip((V - top)/(HORIZON - top), 0, 1)        # 0 top of the glass, 1 at the horizon
    # plain sky first. lavender up left, deep blue up right, warm going down to the horizon
    col = mix(LAVENDER, BLUE, smooth(0.30, 0.85, U*0.95 + (1 - s)*0.30))
    col = mix(col, PEACH, smooth(0.50, 0.95, s)*(1 - 0.65*U))
    col = mix(col, LOW, smooth(0.86, 1.0, s)*(1 - 0.5*U))
    # where the sun's gone down, low on the left
    g = np.exp(-((U - 0.30)/0.20)**2 - ((s - 0.70)/0.28)**2)
    col = mix(col, SUN, g*0.55)
    # clouds. lumps of noise, bunched along a band from top left down to the right, with gaps
    d = (U - 0.30)*0.85 - (s - 0.18)*0.55
    wx, wy = fbm(U*2.5, s*2.5, 3, seed=11), fbm(U*2.5 + 4, s*2.5, 3, seed=12)     # warp it so its less blobby
    n = fbm(U*4.0 + wx*1.2, s*3.2 + wy*1.2, 6, seed=3)
    cl = smooth(0.50, 0.62, n + 0.22*np.exp(-(d/0.20)**2) - 0.10)
    # lit from the sun: white gold near it, orange and pink further out, grey blue on the side facing away
    lit = np.exp(-np.hypot((U - 0.30)/0.45, (s - 0.70)/0.55)**2)
    warm = smooth(0.0, 0.9, 1 - U*0.75 + s*0.35)
    cloud = mix(GREYBLUE, PINK, warm)
    cloud = mix(cloud, ORANGE, smooth(0.3, 0.7, lit))
    cloud = mix(cloud, GLOWY, smooth(0.6, 0.95, lit))
    edge = 4*cl*(1 - cl)       # thin edges catch the most light
    cloud = cloud + GLOWY*(edge*lit*0.25)[..., None]
    col = mix(col, cloud, cl*0.95)
    # the little pink one on the right
    puff = np.exp(-((U - 0.83)/0.075)**2 - ((s - 0.80)/0.10)**2)
    puff = smooth(0.30, 0.55, puff*fbm(U*14, s*10, 4, seed=9)*2.2)
    col = mix(col, REDPINK, puff)
    # thin streaky ones low down
    wisp = smooth(0.58, 0.78, fbm(U*2.5, s*24, 4, seed=5))*smooth(0.6, 0.9, s)
    col = mix(col, col*c(0.86, 0.78, 0.84), wisp*0.6)
    return col


def inside():
    # the carriage. dark wall, the window frame, a bit of the sunset on everything near the glass
    vig = 1 - 0.35*smooth(0.3, 0.75, np.hypot(U - 0.5, (V - 0.48)*0.8))
    col = WALL*vig[..., None]*(1 - 0.12*V[..., None])
    out = np.maximum(EDGE, 0)
    col = col + WARM*(0.16*np.exp(-out/30))[..., None]
    ring = smooth(-1, 1, EDGE)*smooth(13, 10, EDGE)
    col = mix(col, FRAME, ring*0.8)
    # rim light on the inside edge of the frame, strongest at the bottom where the low sun hits
    rim = np.exp(-np.maximum(EDGE, 0)/2.0)*smooth(-1, 0.5, EDGE)
    col = col + WARM*(rim*(0.35 + 0.6*smooth(0.55, 0.8, V)))[..., None]
    # luggage rack above the window, catching a little light. dashed bc the light comes through in bits
    a, b = WIN[0], WIN[1]
    top = (a[1] + (b[1] - a[1])*(U - a[0])/(b[0] - a[0]))*FH
    for off, k in ((-26, 0.5), (-34, 0.35), (-48, 0.25)):
        line = np.exp(-((yy - top - off)/1.1)**2)*smooth(0.15, 0.25, U)*smooth(0.75, 0.6, U)
        dash = smooth(0.45, 0.6, noise(U*18 + off, 0.5, seed=7))
        col = col + WARM*(line*dash*k)[..., None]
    # the sill under the window glowing
    sill = np.exp(-((EDGE - 18)/4)**2)*(V > 0.7)*smooth(0.15, 0.3, U)*smooth(0.75, 0.55, U)
    col = col + WARM*(sill*0.55)[..., None]
    return col


STILL_PART = mix(inside(), sky(), GLASS).astype(np.float32)

# ---- outside, the bit that moves ----
TOP_ROW, BOT_ROW = int((HORIZON - 0.012)*FH), int(0.80*FH)
ROWS = np.arange(TOP_ROW, BOT_ROW)
RV = ROWS/FH
LAND_TOP = HORIZON + 0.014      # far land above this line, near ground below

def speed(v):
    near = np.clip((v - LAND_TOP)/(0.79 - LAND_TOP), 0, 1)
    return np.where(v < LAND_TOP, 13.0, 105 + 420*near**1.4)    # samples a second

SPD = speed(RV)

# the ground, before anything goes past on it
base = mix(GROUND, DIRT, smooth(LAND_TOP, 0.79, RV))
base = base + LOW*(0.35*np.exp(-(RV - HORIZON)/0.012))[:, None]
GROUND_ROWS = np.repeat(base[:, None, :], FW, axis=1).astype(np.float32)


def things(n, v0, v1, kind):
    return [dict(v=rng.uniform(v0, v1), u=rng.uniform(), kind=kind,
                 thick=rng.uniform(1.6, 3.4) if kind == "light" else rng.uniform(1.5, 4.5),
                 length=rng.uniform(35, 150) if kind == "light" else rng.uniform(18, 75),
                 amt=rng.uniform(0.5, 1.0)) for _ in range(n)]

STUFF = things(60, LAND_TOP + 0.003, 0.70, "light") + things(30, 0.69, 0.79, "light") + things(420, LAND_TOP, 0.79, "dark")
#STUFF = things(260, ...)   way too many, looked like a lake of light

far_k = np.arange(1, 40)
far_a = rng.uniform(0, 1, len(far_k))/far_k**0.9
far_p = rng.uniform(0, TAU, len(far_k))

POLES = [2.4, 7.1, 11.8, 15.3, 18.6]


def land(t):
    img = GROUND_ROWS.copy()
    x = np.arange(FW, dtype=np.float32)
    # far trees and fields along the horizon, drifting slowly
    ph = (x + 13.0*t)/(13.0*LOOP)*TAU
    sky_line = (far_a*np.sin(far_k*ph[:, None] + far_p)).sum(axis=1)
    top = (HORIZON + 0.0035 + 0.006*sky_line/np.abs(sky_line).max())*FH
    far = smooth(top - 1, top + 1, ROWS[:, None].astype(np.float32))*(RV < LAND_TOP + 0.01)[:, None]
    img = mix(img, FAR, far*0.85)
    # lights and darker smears, each moving at its row's speed. every row comes round once a loop
    for s in STUFF:
        y = s["v"]*FH
        reach = 4 if s["kind"] == "light" else 2.5
        r0, r1 = max(int(y - s["thick"]*reach) - TOP_ROW, 0), min(int(y + s["thick"]*reach) + 1 - TOP_ROW, len(ROWS))
        if r0 >= r1:
            continue
        v = SPD[r0:r1]
        per = v*LOOP
        x0 = (s["u"]*per - v*t) % per - 120
        d = x[None, :] - x0[:, None]
        along = smooth(-2, 0, d)*(1 - smooth(s["length"]*0.35, s["length"], d))
        dy = (ROWS[r0:r1] - y)/s["thick"]
        a = (along*np.exp(-dy**2)[:, None]*s["amt"])[..., None]
        if s["kind"] == "light":
            hot = LIGHT + (1 - LIGHT)*np.clip(a*1.5 - 0.8, 0, 1)
            halo = (along*np.exp(-(dy/3)**2)[:, None]*s["amt"])[..., None]
            img[r0:r1] += hot*a*1.1 + LIGHT*halo*0.22
        else:
            img[r0:r1] *= 1 - a*0.55
    return img


def poles(img, t):
    for p in POLES:
        k = (t - p)/0.16
        if -0.2 < k < 1.2:
            x = (0.92 - k*0.84)*FW        # right to left like everything else, just faster
            bar = np.exp(-((xx - x)/4.5)**2)*GLASS
            img = img*(1 - bar[..., None]*0.8)
            img = img*(1 - 0.08*np.exp(-((k - 0.5)/0.4)**2))
    return img


def wobble(t, cycles, amps, seed):
    ph = np.random.default_rng(seed).uniform(0, TAU, len(cycles))
    return sum(a*np.sin(TAU*n*t/LOOP + p) for n, a, p in zip(cycles, amps, ph))

def shake(t):
    # rails: a sway and a little jolt at every joint
    sway = 1.6*np.sin(TAU*11*t/LOOP) + 0.7*np.sin(TAU*27*t/LOOP + 1.3)
    j = (t*22/LOOP) % 1.0
    jolt = 2.2*np.exp(-j*9)*np.sin(j*40)
    # hand holding the camera
    hx = wobble(t, (2, 3, 5, 8, 31, 47), (5.0, 3.5, 2.2, 1.4, 0.5, 0.35), 3)
    hy = wobble(t, (2, 4, 6, 9, 37, 53), (4.0, 3.0, 1.8, 1.1, 0.45, 0.3), 4)
    tilt = wobble(t, (2, 3, 7), (0.0030, 0.0018, 0.0009), 5) + 0.0012*np.sin(TAU*7*t/LOOP)
    return hx, sway + jolt + hy, tilt      # px of the final picture, radians


def scene(t):
    img = STILL_PART.copy()
    g = GLASS[TOP_ROW:BOT_ROW, :, None]
    fade = smooth(HORIZON - 0.012, HORIZON + 0.004, RV)[:, None, None]
    img[TOP_ROW:BOT_ROW] = img[TOP_ROW:BOT_ROW]*(1 - g*fade) + land(t)*g*fade
    img = poles(img, t)
    # move the whole thing under the dots
    im = Image.fromarray((np.clip(img, 0, 1)*255).astype(np.uint8))
    im = im.transform((FW, FH), Image.AFFINE, camera(t), Image.BICUBIC)
    return np.asarray(im, np.float32)/255


def camera(t):
    # the shake as the 6 numbers pil wants: for each spot on screen, where in the scene to look (in samples).
    # a hair zoomed in so the edges never show
    dx, dy, rot = shake(t)
    dx, dy = dx*FS/CELL, dy*FS/CELL
    z = 1/1.012
    a, b = z*np.cos(rot), z*np.sin(rot)
    cx, cy = FW/2, FH/2
    return (a, b, cx - a*cx - b*cy + dx, -b, a, cy + b*cx - a*cy + dy)

def on_screen(x, y, t):
    # where a spot of the scene (picture px) ends up on screen after the shake. the camera() sum backwards
    a, b, c1, d, e, c2 = camera(t)
    k = FS/CELL
    px, py = x*k - c1, y*k - c2
    det = a*e - b*d
    return (e*px - b*py)/det/k, (-d*px + a*py)/det/k


# ---- dots ----
yy8, xx8 = np.mgrid[0:CELL, 0:CELL].astype(np.float32) + 0.5
DOT = (1 - smooth(0.70, 0.92, np.hypot(yy8 - CELL/2, xx8 - CELL/2)/(CELL/2)))[..., None]
TILE = np.tile(DOT, (CR, CC, 1))
PALETTE = None

def cells(t):
    return scene(t).reshape(CR, FS, CC, FS, 3).mean(axis=(1, 3))

def pick(px, n):
    q = Image.fromarray((px[None]*255).astype(np.uint8)).quantize(colors=n, method=Image.Quantize.MEDIANCUT)
    return np.array(q.getpalette()[:n*3], np.float32).reshape(-1, 3)/255

def dots(t):
    global PALETTE
    if PALETTE is None:
        # the glass and the carriage get their own colours, else the dark carriage eats most of them
        cl = cells(0.0)
        g = GLASS.reshape(CR, FS, CC, FS).mean(axis=(1, 3)) > 0.5
        PALETTE = np.concatenate([pick(cl[g], 40), pick(cl[~g], COLOURS - 40)])
    cl = cells(t)
    near = ((cl[:, :, None, :] - PALETTE[None, None])**2).sum(axis=3).argmin(axis=2)
    col = PALETTE[near]
    fr = np.random.default_rng(1000 + round(t*FPS))     # own seed per frame so any core can do any frame
    lum = col.mean(axis=2, keepdims=True)
    col = col*(1 + fr.normal(0, 0.035, (CR, CC, 1)))
    col = col + (fr.random((CR, CC, 1)) > 0.9985)*lum*0.8    # twinkle
    out = np.repeat(np.repeat(col, CELL, axis=0), CELL, axis=1)
    out = GAP + (out - GAP)*TILE
    hot = Image.fromarray((np.clip(col - 0.55, 0, 1)*255).astype(np.uint8))
    out = out + np.asarray(hot.filter(ImageFilter.GaussianBlur(1.6)).resize((CC*CELL, CR*CELL), Image.BILINEAR), np.float32)/255*0.7
    art = np.zeros((ART_H, W, 3), np.float32) + GAP
    art[:CR*CELL] = out
    return np.clip(art*255, 0, 255).astype(np.uint8)


# ---- readouts and the code underneath ----
def small_font(size):
    for name in ("lucon.ttf", "consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()

def bloom(im, radius, gain):
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), np.float32)*gain

# which bit of code is lit up when: (from, the def it's in, lines to step through)
PANEL = [
    (0.0,  "def sky", ["plain sky first", "where the sun", "lumps of noise", "less blobby", "lit from the sun", "catch the most", "little pink", "streaky"]),
    (3.5,  "def inside", ["vig =", "ring =", "rim light", "luggage rack", "sill"]),
    (6.5,  "def land", ["far trees", "sky_line", "every row comes", "per = v*LOOP", "along =", "hot ="]),
    (11.0, "def poles", ["k = (t - p)", "right to left", "bar ="]),
    (13.0, "def shake", ["rails", "jolt = 2.2", "hand holding", "hx =", "hy =", "tilt"]),
    (16.5, "def dots", ["their own colours", "argmin", "own seed", "twinkle", "TILE", "GaussianBlur"]),
]


class Panel:
    def __init__(self):
        self.src = Path(__file__).read_text(encoding="utf-8").splitlines()
        self.font = small_font(19)
        self.hud = small_font(21)
        self.cache = {}

    def code(self, t):
        k = max(i for i, sec in enumerate(PANEL) if sec[0] <= t)
        start, marker, keys = PANEL[k]
        end = PANEL[k + 1][0] if k + 1 < len(PANEL) else LOOP
        which = min(int((t - start)/(end - start)*len(keys)), len(keys) - 1)
        top = next(i for i, line in enumerate(self.src) if line.lstrip().startswith(marker))
        hot = next(i for i in range(top, len(self.src)) if keys[which] in self.src[i])
        first = max(top - 1, hot - 9)
        if (first, hot) not in self.cache:
            im = Image.new("RGB", (W, H - ART_H), (12, 9, 10))
            dr = ImageDraw.Draw(im)
            dr.line((0, 0, W, 0), fill=(70, 46, 42))
            dr.text((SIDE + 4, 14), "train.py", font=self.font, fill=(170, 130, 120))
            lit = Image.new("RGB", im.size, (0, 0, 0))
            fits = int((W - SIDE - 62 - SIDE)/self.font.getlength("m"))
            for row in range(23):
                n = first + row
                if n >= len(self.src):
                    break
                line, y = self.src[n], 52 + row*27
                if n == hot:
                    dr.rectangle((0, y - 4, W, y + 22), fill=(48, 30, 30))
                    dr.text((SIDE - 20, y), ">", font=self.font, fill=(255, 196, 140))
                    ImageDraw.Draw(lit).text((SIDE + 62, y), line[:fits], font=self.font, fill=(255, 196, 140))
                dr.text((SIDE - 6, y), f"{n + 1:4d}", font=self.font, fill=(100, 74, 70))
                colour = (150, 120, 110) if line.lstrip().startswith("#") else (196, 170, 166)
                if line.lstrip().startswith("def "):
                    colour = (230, 170, 120)
                if n != hot:
                    dr.text((SIDE + 62, y), line[:fits], font=self.font, fill=colour)
            out = np.asarray(im, np.float32) + bloom(lit, 6, 1.1) + np.asarray(lit, np.float32)
            self.cache = {(first, hot): np.clip(out, 0, 255).astype(np.uint8)}
        return self.cache[(first, hot)]

    def readouts(self, art, t):
        layer = Image.new("RGB", (W, ART_H), (0, 0, 0))
        dr = ImageDraw.Draw(layer)
        dim, hi = (190, 150, 140), (255, 236, 226)
        dx, dy, _ = shake(t)
        kmh = 96 + 3*np.sin(TAU*2*t/LOOP)
        # these two sit along the top of the window, tilted with it, and shake with everything else
        self.along_window(layer, f"{kmh:3.0f} km/h   dusk", 0.06, dim, t)
        self.along_window(layer, "ascii.in.motion", 0.94, hi, t, right=True)
        passed = sum(1 for p in POLES if p < t)
        dr.text((SIDE + 40, ART_H - 70), f"poles {passed}   sway {dy:+.1f}", font=self.hud, fill=dim)
        out = art.astype(np.float32) + bloom(layer, 7, 1.4) + bloom(layer, 2, 0.5) + np.asarray(layer, np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def along_window(self, layer, text, at, colour, t, right=False):
        (u0, v0), (u1, v1) = WIN[0], WIN[1]
        x0, y0, x1, y1 = SIDE + u0*AW, v0*ART_H, SIDE + u1*AW, v1*ART_H
        ang = np.arctan2(y1 - y0, x1 - x0)
        w = self.hud.getlength(text)
        # middle of the text, a little way along the top edge and lifted off it
        k = at + (-1 if right else 1)*(w/2)/np.hypot(x1 - x0, y1 - y0)
        cx, cy = x0 + (x1 - x0)*k, y0 + (y1 - y0)*k
        lift = 44
        cx, cy = cx + np.sin(ang)*lift, cy - np.cos(ang)*lift
        # then wherever the shake has put that bit of the window right now, at the angle it's at now
        sx, sy = on_screen(cx, cy, t)
        ax, ay = on_screen(x0, y0, t)
        bx, by = on_screen(x1, y1, t)
        ang = np.arctan2(by - ay, bx - ax)
        tile = Image.new("RGB", (int(w) + 8, 34), (0, 0, 0))
        ImageDraw.Draw(tile).text((4, 4), text, font=self.hud, fill=colour)
        tile = tile.rotate(-np.degrees(ang), resample=Image.BICUBIC, expand=True)
        layer.paste(tile, (int(round(sx - tile.width/2)), int(round(sy - tile.height/2))))

    def compose(self, t):
        art = self.readouts(dots(t), t)
        return np.concatenate([art, self.code(t)], 0)


_panel = None

def _work(i):
    global _panel
    if _panel is None:
        _panel = Panel()
    return _panel.compose(i/FPS).tobytes()


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("need ffmpeg: install it or pip install imageio-ffmpeg")


def render(out, workers):
    total = round(LOOP*FPS)
    cmd = [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc, Pool(workers) as pool:
        for i, data in enumerate(pool.imap(_work, range(total), chunksize=4)):
            enc.stdin.write(data)
            if i % 60 == 0:
                print(f"{i}/{total}", flush=True)
        enc.stdin.close()
        if enc.wait():
            raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, help="seconds, write one frame instead of the video")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("-o", "--out", type=Path)
    args = ap.parse_args()
    if args.still is not None:
        out = args.out or HERE/"train.png"
        Image.fromarray(Panel().compose(args.still)).save(out)
    else:
        out = args.out or HERE/"train.mp4"
        render(out, args.workers)
    print(out)
