# cat.py
# Copyright (c) 2026 visual-runtime (@ascii.in.motion). All rights reserved.
# SPDX-License-Identifier: LicenseRef-Personal-Use-Only
# personal use only: run it, read it, learn from it.
# not allowed without written permission: reposting the code or its videos,
# commercial use, or using AI tools to copy, rewrite or adapt it. full terms in LICENSE.txt
#
#   python cat.py               -> cat.mp4
#   python cat.py --still 2.5   -> one frame at 2.5s
#
# a cat at the window on christmas eve, waiting. there's a tree down in the square
# and it's snowing. no picture to load and no 3d program, its all numpy, opencv and pillow

import argparse, inspect, re
import shutil, subprocess, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
NOTICE = "code Copyright (c) 2026 visual-runtime. All rights reserved. Personal use only, no reposting, no commercial use"
NAME = "ascii.in.motion"
TREE_SIZE = 1.35      # was 1, looked too small

W, H, ART = 1080, 1920, 1242   # picture on top, code under it
FPS, FRAMES = 30, 180
CW, CH = 6, 10
COLS, ROWS = W//CW, ART//CH + 1
TAU = 2*np.pi

# camera, in metres: x right, y up, z into the picture
EYE, FOCAL, HORIZON = 36.0, 2058.0, 176.0
STREET = np.array([-0.168, 0.986])  # town is turned a bit
YY, XX = np.mgrid[0:ART, 0:W].astype(np.float32)

def rgb(*c): return np.array(c, np.float32)


GOLD, ROSE, AMBER, ICE = rgb(1, .60, .20), rgb(1, .34, .34), rgb(1, .42, .10), rgb(.55, .68, 1)
BULB = np.stack([GOLD, ROSE, AMBER, ICE])


def lights(t, glow, slow, fast, a, b):
    drift = np.sin(TAU * (slow * t + a))
    spark = np.sin(TAU * (fast * t + b))
    return glow * (.74 + .26 * drift * (.7 + .3 * spark))


def ear(frame):
    flick = [
        0, 6, 14, 18.5, 15.5, 9.5, 3.5, -1.5, -2.5,
        -.5, 4, 8.5, 9.5, 6.5, 3, .8, -.8, -.4, 0]
    return np.interp(frame - 70, range(19), flick)


def snow(y, sway, wave, start, wind):
    return sway * np.sin(TAU * y / wave + start) + wind * y


def halo(t):
    breath = .07 * np.sin(TAU * t)
    return 1 + breath + .03 * np.sin(TAU * (3 * t + .2))


def step(a, b, x):
    x = np.clip((x - a)/(b - a), 0, 1)
    return x*x*(3 - 2*x)


def blur(a, s):
    k = max(1, int(s/3))
    if k == 1:
        return cv2.GaussianBlur(a, (0, 0), s)
    h, w = a.shape[:2]
    q = cv2.resize(a, (w//k, h//k), interpolation=cv2.INTER_AREA)
    q = cv2.GaussianBlur(q, (0, 0), s/k)
    return cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)


def noise(cx, cy, seed):
    r = np.random.default_rng(seed)
    a = r.normal(size=(int(ART/cy) + 3, int(W/cx) + 3)).astype(np.float32)
    return cv2.resize(cv2.GaussianBlur(a, (0, 0), .8), (W, ART), interpolation=cv2.INTER_CUBIC)


def film(x):
    return (1 - np.exp(-np.maximum(x, 0)))**(1/2.2)


def need(*c):
    c = c[0] if len(c) == 1 else rgb(*c)
    return -np.log(1 - np.clip(c, 0, .97)**2.2)


def project(p):
    p = np.asarray(p, float)
    return W/2 + FOCAL*p[..., 0]/p[..., 2], HORIZON + FOCAL*(EYE - p[..., 1])/p[..., 2]


def town(u, v, y):
    # u across the street, v along it, y up
    s, c = STREET
    return np.stack(np.broadcast_arrays(c*u + s*v, y, -s*u + c*v), -1).astype(float)


def font(size, bold=False):
    # menlo is for macs
    names = ("consolab.ttf", "Menlo.ttc", "DejaVuSansMono-Bold.ttf") if bold else ("consola.ttf", "Menlo.ttc", "DejaVuSansMono.ttf")
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Town:
    def __init__(self):
        self.z = np.full((ART*2, W*2), 1e5, np.float32)
        self.who = np.zeros((ART*2, W*2), np.int32)
        self.normal, self.colour, self.own = [(0, 1, 0)], [(0, 0, 0)], [(0, 0, 0)]

    def face(self, pts, colour, own=(0, 0, 0)):
        pts = np.asarray(pts, float)
        if pts[:, 2].min() < 8:
            return
        x, y = project(pts)
        x, y = x*2, y*2
        x0, x1 = max(int(x.min()), 0), min(int(x.max()) + 2, W*2)
        y0, y1 = max(int(y.min()), 0), min(int(y.max()) + 2, ART*2)
        if x0 >= x1 or y0 >= y1:
            return
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        n /= np.linalg.norm(n) + 1e-9
        eye = pts[0] - (0, EYE, 0)
        if n @ eye > 0:
            n = -n
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        xy = np.clip(np.stack([x - x0, y - y0], -1), -3e4, 3e4)
        cv2.fillConvexPoly(mask, np.round(xy*16).astype(np.int32), 1, cv2.LINE_8, 4)
        rx = (np.arange(x0, x1)/2 - W/2)/FOCAL
        ry = (HORIZON - np.arange(y0, y1)/2)/FOCAL
        down = n[0]*rx[None] + n[1]*ry[:, None] + n[2]
        z = (n @ eye)/np.where(np.abs(down) < 1e-7, 1e-7, down)
        spot = self.z[y0:y1, x0:x1]
        win = (mask > 0) & (z > 0) & (z < spot)
        spot[win] = z[win]
        self.who[y0:y1, x0:x1][win] = len(self.normal)
        self.normal.append(n)
        self.colour.append(colour)
        self.own.append(own)

    def box(self, u0, u1, v0, v1, y0, y1, colour, top=None):
        p = lambda u, v, y: town(u, v, y)
        for a, b in (((u0, v0), (u1, v0)), ((u0, v0), (u0, v1)), ((u1, v0), (u1, v1))):
            self.face([p(*a, y0), p(*b, y0), p(*b, y1), p(*a, y1)], colour)
        self.face([p(u0, v0, y1), p(u1, v0, y1), p(u1, v1, y1), p(u0, v1, y1)],
                  colour if top is None else top)


SNOW = (.86, .84, .93)
WALLS = [(.125, .080, .105), (.165, .095, .110), (.100, .080, .110), (.180, .115, .105), (.130, .105, .130)]


def window_light(r):
    k = r.random()
    c = need(.99, .80, .46) if k < .6 else need(1, .86, .60) if k < .85 else need(.99, .68, .50)
    return c*r.uniform(.45, 1.0)


def windows(p, corner, side, length, height, r, near, lit, out):
    # side runs along the wall, out points away from it
    n, floors = int((length - .8)/2.5), int((height - .6)/3)
    gap = length/max(n, 1)
    up = np.array([0, 1., 0])
    for f in range(floors):
        for i in range(n):
            on = r.random() < lit
            if not on and not near:
                continue
            a = corner + side*(gap*(i + .5)) + up*(height - 2.45 - 3*f) + out*.06
            hw, hh = side*(.52 if near else .62), up*.80
            own = window_light(r) if on else (0, 0, 0)
            if near:
                b = a - out*.03
                p.face([b - hw*1.25 - hh*1.14, b + hw*1.25 - hh*1.14,
                        b + hw*1.25 + hh*1.14, b - hw*1.25 + hh*1.14], (.34, .29, .42))
                s = a - hh*1.2 + out*.25
                p.face([s - hw*1.4, s + hw*1.4, s + hw*1.4 + up*.2, s - hw*1.4 + up*.2], SNOW)
            p.face([a - hw - hh, a + hw - hh, a + hw + hh, a - hw + hh], (.10, .10, .19), own)
            if near and on:
                b = a + out*.03
                for d, e in ((side*.05, hh), (hw, up*.05)):
                    q = b + (up*.2 if e[1] < .1 else 0)
                    p.face([q - d - e, q + d - e, q + d + e, q - d + e], (.14, .09, .10))


def house(p, u, v, wide, long, wall, roof, along, r, lit=.85):
    # along = the ridge follows the street
    mid = town(u, v, 0.)
    if along:
        at = lambda a, b, y: town(u + b, v + a, y)
    else:
        at = lambda a, b, y: town(u + a, v + b, y)
    d = mid[2]
    near, colour = d < 135, np.array(WALLS[r.integers(len(WALLS))]) * r.uniform(.8, 1.2)
    L, B = long / 2, wide / 2
    view = np.array([0, EYE, 0]) - mid
    ends = [e for e in (-1, 1) if (at(e, 0, 0) - at(0, 0, 0)) @ (np.array([0, EYE, 0]) - at(e * L, 0, 0)) > 0]
    sides = [e for e in (-1, 1) if (at(0, e, 0) - at(0, 0, 0)) @ (np.array([0, EYE, 0]) - at(0, e * B, 0)) > 0]
    for e in ends:
        p.face([at(e * L, -B, 0), at(e * L, B, 0), at(e * L, B, wall), at(e * L, 0, wall + roof),
                at(e * L, -B, wall)], colour)
        out = at(e, 0, 0) - at(0, 0, 0)
        windows(p, at(e * L, -B, 0), at(0, 1, 0) - at(0, 0, 0), wide, wall, r, near, lit, out)
        if roof > 3.6 and d < 320:
            windows(p, at(e * L, -1.4, 0), at(0, 1, 0) - at(0, 0, 0), 2.8, wall + 3.1, r, near, lit, out)
    for e in sides:
        p.face([at(-L, e * B, 0), at(L, e * B, 0), at(L, e * B, wall), at(-L, e * B, wall)], colour)
        out = at(0, e, 0) - at(0, 0, 0)
        windows(p, at(-L, e * B, 0), at(1, 0, 0) - at(0, 0, 0), long, wall, r, near, lit, out)

    # the roof, with a thick layer of snow
    o, thick = .55, .55 if d < 200 else .4
    drop = roof * o / B
    for e in (-1, 1):
        low, top = wall - drop, wall + roof
        a0, a1, b = -L - o, L + o, e * (B + o)
        p.face([at(a0, 0, top + thick), at(a1, 0, top + thick), at(a1, b, low + thick), at(a0, b, low + thick)], SNOW)
        p.face([at(a0, b, low), at(a1, b, low), at(a1, b, low + thick), at(a0, b, low + thick)], (.62, .59, .74))
        for a in (a0, a1):
            p.face([at(a, 0, top), at(a, b, low), at(a, b, low + thick), at(a, 0, top + thick)], (.70, .66, .80))
    if d > 420:
        return
    for _ in range(r.integers(1, 3)):
        a, b = r.uniform(-.6, .7) * L, r.uniform(-.35, .35) * B
        q = at(a, b, 0)
        s, c = STREET
        cu, cv = c * q[0] - s * q[2], s * q[0] + c * q[2]
        t = wall + roof + r.uniform(.8, 1.7)
        p.box(cu - .5, cu + .5, cv - .42, cv + .42, wall, t, (.13, .10, .16))
        p.box(cu - .62, cu + .62, cv - .54, cv + .54, t, t + .32, (.70, .67, .82), SNOW)
    if d < 430 and long > 9:
        for e in sides:
            for a in np.linspace(-L, L, int(long / 5.2) + 2)[1:-1]:
                if r.random() < .3:
                    continue
                dormer(p, at, a, e, B, wall, roof, r, lit)


def dormer(p, at, a, e, B, wall, roof, r, lit):
    b, w, k = .66*B, .80, roof/B
    foot = wall + roof - k*b + .4
    top = foot + 1.35
    # its roof runs back until it meets the big one
    back = (wall + roof + .55 - top - .35 - .3*k*b)/(.7*k)
    end = top + .35 + .3*k*(b - back)
    f = lambda da, bb, y: at(a + da, e*bb, y)
    p.face([f(-w, b, foot), f(w, b, foot), f(w, b, top), f(-w, b, top)], (.27, .20, .26))
    own = window_light(r) if r.random() < lit + .1 else (0, 0, 0)
    p.face([f(-.55, b + .05, foot + .25), f(.55, b + .05, foot + .25), f(.55, b + .05, top - .2),
            f(-.55, b + .05, top - .2)], (.1, .1, .19), own)
    for s in (-w, w):
        p.face([f(s, b, foot), f(s, b, top), f(s, back, end - .3)], (.24, .19, .26))
    k = w + .25
    p.face([f(-k, b + .35, top + .35), f(k, b + .35, top + .35), f(k, back, end), f(-k, back, end)], SNOW)
    p.face([f(-k, b + .35, top - .02), f(k, b + .35, top - .02), f(k, b + .35, top + .35),
            f(-k, b + .35, top + .35)], (.66, .63, .78))


def build_town():
    p, r = Town(), np.random.default_rng(24)
    p.face([(-150, 0, 55), (150, 0, 55), (4000, 0, 3000), (-4000, 0, 3000)], (.74, .70, .80))
    # wheel tracks down the street
    for u in (9.2, 10.6, 13.6, 15.0):
        p.face([town(u, 45, .03), town(u + .34, 45, .03), town(u + .34, 128, .03), town(u, 128, .03)], (.40, .35, .47))
    # close ones, placed by hand
    house(p, .6, 55.5, 11.6, 7.5, 6.6, 5.6, True, r)
    house(p, .8, 66.0, 11.8, 9, 7.8, 5.6, True, r)
    house(p, .8, 84.0, 11.8, 16, 13.6, 5.9, True, r, .3)
    house(p, .4, 104, 11.6, 14, 11.0, 5.6, True, r)
    house(p, 24.6, 62, 12.4, 23, 13.2, 6.4, True, r, .65)
    house(p, 24.2, 86, 12.4, 20, 13.8, 6.6, True, r, .65)
    house(p, 23.6, 109, 11.4, 15, 15.6, 6.2, True, r, .5)
    for u in np.arange(-280, 420, 20.5):
        v = 48 + r.uniform(0, 8)
        while v < 950:
            along = r.random() < .5
            wide, long = r.uniform(9.5, 12), r.uniform(10, 19)
            deep = long if along else wide
            c, z = v + deep/2, .986*v
            x = .986*u - .168*c
            v += deep + (r.uniform(.6, 2.2) if r.random() < .85 else 9)
            row = u + r.uniform(-1, 1)
            square = -12 < u < 34 and v - deep < 196
            if square or abs(u - 12) < 9 or abs(x) > .31*z + 14:
                continue
            tall = r.uniform(7, 12.5) if z < 420 else r.uniform(7, 14)
            house(p, row, c, wide, long, tall, r.uniform(4.4, 6.4), along, r, .68 if z < 420 else .5)
    house(p, -5.5, 196, 12, 13, 10.5, 6.0, True, r, .8)
    house(p, 24.5, 194, 13, 14, 11, 6.4, True, r, .85)
    house(p, 38.5, 190, 13, 15, 10, 6.0, False, r, .8)
    church(p)
    return p


def church(p):
    u, v, k = 84.5, 288, 5.4
    p.box(u - k, u + k, v - k, v + k, 0, 34.5, (.17, .15, .27))
    p.box(u - k - .6, u + k + .6, v - k - .6, v + k + .6, 34.5, 35.3, (.7, .66, .82), SNOW)
    tip = town(u, v, 57.)
    q = [town(u + a*k, v + b*k, 35.3) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(4):
        p.face([q[i], q[(i + 1) % 4], tip], (.40, .38, .60))
    warm = need(1, .82, .48)
    for a in (-1.1, 1.1):
        p.face([town(u + a - .75, v - k - .1, 26), town(u + a + .75, v - k - .1, 26),
                town(u + a + .75, v - k - .1, 31), town(u + a - .75, v - k - .1, 31)], WALLS[0], warm)
    p.face([town(u - k - .1, v - 1, 26), town(u - k - .1, v + 1, 26), town(u - k - .1, v + 1, 31),
            town(u - k - .1, v - 1, 31)], WALLS[0], warm)


def tree_place():
    # a bigger tree also stands a bit closer, so it stays under the top of the window
    v = 150/TREE_SIZE**.55
    return town(11.5, v, 0.), 26.5*TREE_SIZE**.45, 8.3*TREE_SIZE**.45


def sky():
    v = YY[:, :1]*np.ones(3, np.float32)
    stops = [0, 60, 118, 165, 215]
    cols = np.stack([need(.27, .27, .60), need(.40, .37, .71), need(.72, .50, .76), need(.93, .60, .70),
                     need(.98, .70, .70)])
    x = np.stack([np.interp(v[:, i], stops, cols[:, i]) for i in range(3)], -1)
    x = np.repeat(x[:, None], W, 1).astype(np.float32)
    X = XX[0]
    for top, bump, c in ((190, 26, need(.53, .41, .67)), (207, 15, need(.45, .37, .63))):
        ridge = top - bump*(np.sin(X/170 + top)*.55 + .45*np.sin(X/83 + 2) + np.exp(-((X - 610)/150)**2))
        x += np.clip(YY - ridge + .5, 0, 1)[..., None]*(c - x)
    return x


def shade(p):
    normal, colour, own = (np.array(a, np.float32)[p.who] for a in (p.normal, p.colour, p.own))
    z = p.z[..., None]
    y, x = np.mgrid[0:ART*2, 0:W*2].astype(np.float32)/2
    pos = np.stack([(x - W/2)/FOCAL*p.z, EYE + (HORIZON - y)/FOCAL*p.z, p.z], -1)
    foot, tall, _ = tree_place()
    to = (foot + (0, tall*.42, 0)).astype(np.float32) - pos
    far = np.sqrt((to**2).sum(-1, keepdims=True))
    facing = (normal*to).sum(-1, keepdims=True)/far
    warm = np.clip((facing + .3)/1.3, 0, 1)/(1 + (far/19)**2)**1.25
    side = np.clip(normal @ rgb(.66, .55, -.20), 0, 1)[..., None]
    sky_light = need(.60, .60, .84)*(.36 + .42*np.maximum(normal[..., 1:2], 0) + .62*side)
    q = 40/np.minimum(p.z, 400)
    shut = np.clip((blur(q, 16) - q)*5, 0, .5) + np.clip((blur(q, 60) - q)*2, 0, .3)
    base = colour*sky_light*(1 - shut)[..., None]*.80
    fog = np.minimum(1 - np.exp(-np.maximum(z - 95, 0)/520), .68)
    low = .5*np.clip((z - 60)/160, 0, 1)*np.exp(-np.clip(pos[..., 1:2], 0, 99)/7)
    keep = (1 - fog)*(1 - low)
    base = base*keep + need(.44, .365, .62)*(1 - keep)
    tree = colour*warm*rgb(1, .45, .17)*4.3*keep
    tree += rgb(1, .52, .26)*np.exp(-far/24)*low*1.4
    own = own*(1 - .6*fog)
    out = [cv2.resize(a, (W, ART), interpolation=cv2.INTER_AREA) for a in (base, tree, own)]
    here = cv2.resize((p.z < 9e4).astype(np.float32), (W, ART), interpolation=cv2.INTER_AREA)[..., None]
    out[0] = out[0]*here + sky()*(1 - here)
    out[1], out[2] = out[1]*here, out[2]*here
    return out


def cone(n, r, tall, wide):
    f, a = np.sqrt(r.uniform(.0006, 1, n)), r.uniform(-1.45, 1.45, n)
    tier = 1 - .24*((f*9.5) % 1 < .12) - .20*(1 - (f*9.5) % 1)
    reach = wide*f**.92*tier
    return reach*np.sin(a), tall*(1 - f*.95), np.cos(a), f


def fir():
    r = np.random.default_rng(5)
    foot, tall, wide = tree_place()
    im, mask = np.zeros((ART*2, W*2, 3), np.uint8), np.zeros((ART*2, W*2), np.uint8)
    px, py = project(foot)
    k = FOCAL/foot[2]*2
    x, y, front, f = cone(int(9000*TREE_SIZE), r, tall, wide)
    for i in np.argsort(front + r.uniform(-.25, .25, len(x))):
        a = (px*2 + x[i]*.80*k, py*2 - (y[i] + .35)*k)
        b = (px*2 + (x[i]*1.04 + r.normal(0, .12))*k, py*2 - (y[i] - r.uniform(.25, .95))*k)
        glow = r.random()**2.2*(.35 + .65*front[i])
        c = rgb(.13, .10, .10)*(1 - glow) + rgb(1, .64, .27)*glow
        a, b = (tuple(int(q*8) for q in e) for e in (a, b))
        t = 2 if r.random() < .5 else 3
        cv2.line(im, a, b, tuple(float(q)*255 for q in c), t, cv2.LINE_AA, 3)
        cv2.line(mask, a, b, 255, t, cv2.LINE_AA, 3)
    im, mask = (cv2.resize(a, (W, ART), interpolation=cv2.INTER_AREA).astype(np.float32)/255 for a in (im, mask))
    return im/np.maximum(mask, .02)[..., None], mask[..., None]


def bulbs(depth):
    r = np.random.default_rng(17)
    foot, tall, wide = tree_place()
    out = []

    def add(p, size, c, much, bias=.4):
        x, y = project(p)
        i, j = int(x), int(y)
        if 3 < i < W - 4 and 3 < j < ART - 4 and depth[j, i] > p[2] - bias:
            out.append((x, y, size, c, much))

    x, y, front, f = cone(int(430*TREE_SIZE), r, tall, wide)
    k = 2.1*TREE_SIZE**.5
    for i in range(len(x)):
        c = r.choice(4, p=[.62, .14, .11, .13])
        add(foot + (x[i], y[i], -.3*wide*front[i]*f[i]), k*r.uniform(.75, 1.25), c, r.uniform(.5, 1.15))
    for v, y0 in ((98, 9.4), (87, 9.2), (76, 9.0), (65, 8.6)):
        for s in np.linspace(0, 1, 20):
            c = r.choice(4, p=[.42, .2, .23, .15])
            add(town(6.6 + 11.4*s, v, y0 - 1.5*(1 - (2*s - 1)**2)), 255/v, c, .95, 2)
    for v in np.arange(51, 117, .95):
        y0 = 12.5 if v < 74 else 13.1 if v < 97 else 14.9
        add(town(17.55, v, y0), 255/v, r.choice(4, p=[.62, .1, .22, .06]), .9, 1.5)
    for u, v in ((17, 120), (4.5, 118), (19.5, 150), (17, 90)):
        add(town(u, v, 5.2), 4.4, 0, 1.5, 1)
    return np.array(out, np.float32)


def star(place):
    x, y, size = place
    a = np.pi * np.arange(10) / 5 - .06
    d = np.where(np.arange(10) % 2, .42, 1.) * size
    m = np.zeros((ART, W), np.uint8)
    pts = np.stack([x + d * np.sin(a), y - d * np.cos(a)], -1)
    cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    far = np.hypot(XX - x, YY - y)[..., None]
    m = cv2.GaussianBlur(m, (0, 0), .7).astype(np.float32)[..., None] / 255
    colour = rgb(1, .80, .42) + rgb(0, .15, .38) * np.exp(-(far / (size * .55)) ** 2)
    glow = .62 * np.exp(-(far / (size * 1.3)) ** 2) + .30 * np.exp(-(far / (size * 3.2)) ** 2)
    return m, colour, glow


def string():
    r = np.random.default_rng(3)
    y = np.arange(1196, 125, -88.)
    left = [(87 + 14*np.sin(q/61), q) for q in y]
    top = [(q, 82 + 24*np.sin(q/74 + .4)) for q in np.arange(118, 905, 84.)]
    right = [(931 + 13*np.sin(q/70), q) for q in np.arange(84, 900, 89.)]
    pts = np.array(left + top + right)
    n = len(pts)
    return np.column_stack([pts, r.uniform(15, 23, n), r.choice(4, n, p=[.46, .17, .24, .13]), r.uniform(.62, 1, n)])


def frame(lamps):
    # wooden bars: x0, x1, y0, y1, how light, and which way the grain runs
    bars = [(0, 74, 0, ART, .55, 1), (74, 120, 0, ART, 1.0, 1), (882, 980, 0, ART, .80, 1),
            (74, W, 53, 120, .95, 0), (900, 962, 0, ART, 1.1, 1), (74, 900, 53, 95, 1.1, 0), (962, W, 66, 97, 1.1, 0)]
    alpha, tone = np.zeros((ART, W, 1), np.float32), np.zeros((ART, W), np.float32)
    grain = [noise(150, 2.2, 1), noise(2.2, 150, 2)]
    for x0, x1, y0, y1, light, up in bars:
        d = (XX - x0)/(x1 - x0) if up else (YY - y0)/(y1 - y0)
        px = d*((x1 - x0) if up else (y1 - y0))
        size = (x1 - x0) if up else (y1 - y0)
        # rounded edges: one catches light, the other loses it
        v = light*(.80 + .34*np.exp(-((px - 3)/3)**2) - .50*step(size - 9, size, px) - .25*step(3, 0, px))
        v = v*(1 + .10*grain[up])
        inside = (XX >= x0) & (XX < x1) & (YY >= y0) & (YY < y1)
        shadow = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 7)
        tone = np.where(inside, v, tone*(1 - .6*shadow))
        alpha[inside] = 1
    warm = np.zeros((ART, W, 3), np.float32)
    for x, y, s, c, much in lamps:
        d2 = (XX - x)**2 + (YY - y)**2
        warm += ((.62/(1 + d2/30**2)**1.5 + .045/(1 + d2/110**2))*much)[..., None]*(.35*BULB[int(c)] + .65*rgb(1, .47, .25))
    dark = need(.115, .085, .115)*tone[..., None]
    return dark, warm*tone[..., None]*.62, alpha


def frost():
    n = .5*noise(90, 90, 7) + .3*noise(34, 34, 8)
    veins = np.abs(np.sin((XX*.55 + YY*.83)*.14 + 4*n))**3
    out = np.zeros((ART, W), np.float32)
    for x0, x1, y0, y1 in ((120, 882, 120, 1330), (980, 1300, 97, 1330), (120, 882, -110, 53)):
        e = np.minimum(XX - x0, x1 - XX)/105 + np.minimum(YY - y0, y1 - YY)/120
        inside = (XX > x0) & (XX < x1) & (YY > y0) & (YY < y1)
        out = np.maximum(out, np.clip(1.1 - e - .5*n, 0, 1)*inside)
    return (out**1.5*(.4 + .6*veins))[..., None]*.42


CX, CY, CS = 470, 690, 3            # its own small canvas, three times finer
CAT_W, CAT_H = 450, ART - CY
HEAD = [(588, 840), (622, 833), (662, 832), (702, 835), (737, 852), (757, 888), (764, 930), (757, 970),
        (735, 1004), (690, 1024), (640, 1028), (604, 1016), (582, 998), (562, 985), (543, 974), (531, 960),
        (527, 943), (531, 926), (541, 908), (549, 888), (557, 862)]
BODY = [(608, 960), (590, 1000), (571, 1040), (558, 1085), (551, 1135), (551, 1190), (556, 1250), (566, 1330),
        (930, 1330), (895, 1262), (868, 1200), (842, 1130), (812, 1062), (782, 1005), (752, 950)]
EAR_L = [(549, 892), (555, 822), (568, 766), (599, 796), (623, 842), (612, 884)]
EAR_R = [(657, 842), (680, 796), (718, 736), (735, 788), (746, 866), (700, 884)]


def curve(pts, corner=()):
    p, out = np.array(pts, float), []
    n = len(p)
    for i in range(n):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        m0 = (c - a) / 2 if i not in corner else (c - b) * .8
        m1 = (d - b) / 2 if (i + 1) % n not in corner else (c - b) * .8
        s = np.linspace(0, 1, 16, endpoint=False)[:, None]
        out.append((2 * s ** 3 - 3 * s ** 2 + 1) * b + (s ** 3 - 2 * s ** 2 + s) * m0
                   + (3 * s ** 2 - 2 * s ** 3) * c + (s ** 3 - s ** 2) * m1)
    return np.concatenate(out)


def fur(im, alpha, pts, corner, flow, soft, seed, count, length):
    # fill it, work out which way it faces, comb it
    r = np.random.default_rng(seed)
    line = (curve(pts, corner) - (CX, CY))*CS
    m = np.zeros(alpha.shape, np.uint8)
    cv2.fillPoly(m, [np.round(line*16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    a = m[..., None]/255.
    im[:] = (im*(1 - a) + rgb(15, 12, 23)*a).astype(np.uint8)
    alpha[:] = np.maximum(alpha, m)

    d = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)/CS
    q = np.clip(d/soft, 0, 1)
    hill = blur(np.sqrt(1 - (1 - q)**2), 7)*soft
    gy, gx = np.gradient(hill, 1/CS)
    up = 1/np.sqrt(1 + gx*gx + gy*gy)
    nx, ny = -gx*up, -gy*up
    edge = np.exp(-d/11)
    y, x = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float32)/CS
    x, y = x + CX, y + CY
    high = step(1230, 900, y)
    warm = np.clip(-.90*nx - .42*ny - .30, 0, 1)**1.6*(.25 + .75*high)*(.35 + .65*edge)
    ey, ex = np.gradient(cv2.GaussianBlur(d, (0, 0), 4))
    size = np.hypot(ex, ey) + 1e-6
    thin = np.exp(-(d/3.2)**2) + .35*np.exp(-d/9)
    warm = 1.6*warm + thin*np.clip((.9*ex + .45*ey)/size - .15, 0, 1)*(.12 + .88*high)
    cold = np.clip(.72*nx - .50*ny - .12, 0, 1)**1.4*.55 + .10*np.clip(-ny, 0, 1) + .5*thin*np.clip((.4*ey - ex)/size, 0, 1)

    # hairs. the ones that start on the edge also make the outline fluffy
    ys, xs = np.nonzero(m[::2, ::2] > 200)
    pick = r.integers(0, len(xs), count)
    root = np.stack([xs[pick], ys[pick]], -1)*2.
    out_x, out_y = np.gradient(cv2.GaussianBlur(d, (0, 0), 6))[::-1]
    rim = np.repeat(line, 8, 0) + r.normal(0, 3, (len(line)*8, 2))
    root = np.concatenate([root, rim])
    for i, (rx, ry) in enumerate(root):
        a, b = min(max(int(rx), 0), m.shape[1] - 1), min(max(int(ry), 0), m.shape[0] - 1)
        way = flow(a/CS + CX, b/CS + CY)
        way = np.array(way)/(np.hypot(*way) + 1e-6)
        k = d[b, a]
        if k < 9:
            away = -np.array([out_x[b, a], out_y[b, a]])
            way = way + away/(np.hypot(*away) + 1e-6)*.28
        way = way/np.hypot(*way)
        way += r.normal(0, .13, 2)
        n = length*CS*r.uniform(.45, 1.1)*(.55 if i >= count else 1)
        bend = np.array([-way[1], way[0]])*r.normal(0, .10)*n
        hair = np.array([(rx, ry), (rx + way[0]*n*.5 + bend[0], ry + way[1]*n*.5 + bend[1]),
                         (rx + way[0]*n, ry + way[1]*n)])
        v = r.random()
        c = rgb(15, 12, 23) + warm[b, a]*rgb(255, 172, 92)*(.25 + 1.1*v**1.5) + cold[b, a]*rgb(84, 80, 128)*v
        c = np.minimum(c + 7*v*v, 250)
        hair = [np.round(hair*16).astype(np.int32)]
        cv2.polylines(im, hair, False, tuple(map(float, c)), 1 + (v < .4), cv2.LINE_AA, 4)
        if k < length:
            cv2.polylines(alpha, hair, False, 255, 1 + (i < count and v < .5), cv2.LINE_AA, 4)


def cat():
    size = (CAT_H*CS, CAT_W*CS)
    layers = []
    body = lambda x, y: (.16 + (x - 690)/330, 1.)
    head = lambda x, y: ((x - 640)/90 - .15, .55 + (y - 880)/130)
    ears = [(EAR_L, lambda x, y: ((x - 580)/60, -1.)), (EAR_R, lambda x, y: ((x - 706)/60, -1.))]
    jobs = [[(pts, (0, 2, 4), flow, 16, 7 + i, 2600, 4)] for i, (pts, flow) in enumerate(ears)]
    jobs.append([(BODY, (), body, 75, 3, 22000, 11), (HEAD, (), head, 62, 4, 15000, 8)])
    for parts in jobs:
        im, alpha = np.zeros(size + (3,), np.uint8), np.zeros(size, np.uint8)
        im[:] = 14
        for part in parts:
            fur(im, alpha, *part)
        a = cv2.resize(alpha, (CAT_W, CAT_H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None]/255
        c = im.astype(np.float32)/255*(alpha[..., None]/np.float32(255))
        layer = np.concatenate([cv2.resize(c, (CAT_W, CAT_H), interpolation=cv2.INTER_AREA), a], -1)
        if len(parts) == 1:
            # ears melt into the fur of the head
            foot = max(y for _, y in parts[0][0]) - CY
            layer = layer*step(foot - 8, foot - 44, np.arange(CAT_H, dtype=np.float32))[:, None, None]
        layers.append(layer)
    return layers


def whiskers():
    m = np.zeros((CAT_H*CS, CAT_W*CS), np.uint8)
    for x, y, a, n in ((531, 938, 186, 44), (530, 945, 174, 50), (533, 953, 163, 42), (536, 960, 152, 32)):
        s = np.linspace(0, 1, 14)
        px = x + n*s*np.cos(np.radians(a))
        py = y - n*s*np.sin(np.radians(a)) + 7*s*s
        cv2.polylines(m, [np.round((np.stack([px, py], -1) - (CX, CY))*CS*16).astype(np.int32)], False, 190, 2, cv2.LINE_AA, 4)
    return cv2.resize(m, (CAT_W, CAT_H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None]/255


def put_cat(art, s, t):
    part = art[CY:, CX:CX + CAT_W]
    part += s["whiskers"]*(rgb(.95, .78, .62) - part)*.8
    turn = float(ear(t*FRAMES))
    left, right, rest = s["cat"]
    part[:] = part*(1 - rest[..., 3:]) + rest[..., :3]
    # right ear does the twitch, the left one just goes along with it a bit
    for layer, foot, deg in ((left, (586, 868), -.2*turn), (right, (702, 858), turn)):
        if deg:
            m = cv2.getRotationMatrix2D((foot[0] - CX, foot[1] - CY), -deg, 1 - .004*abs(deg))
            layer = cv2.warpAffine(layer, m, (CAT_W, CAT_H), flags=cv2.INTER_CUBIC)
        part[:] = part*(1 - np.clip(layer[..., 3:], 0, 1)) + np.maximum(layer[..., :3], 0)


def shine(b, t):
    r = np.random.default_rng(29)
    n = len(b)
    v = lights(t, b[:, 4], r.integers(1, 4, n), r.integers(3, 7, n), r.random(n), r.random(n))
    off = (t - r.random(n) + .5) % 1 - .5
    spark = np.exp(-(off/np.where(off < 0, .010, .022))**2)*(r.random(n) < .6)*r.uniform(.4, 1, n)
    return v, spark


def bulb_light(b, t):
    im = np.zeros((ART, W, 3), np.float32)
    for (x, y, size, c, _), v, f in zip(b, *shine(b, t)):
        q = 20 if f > .1 else int(size*4) + 1
        i, j = int(round(x)), int(round(y))
        x0, x1, y0, y1 = max(i - q, 0), min(i + q + 1, W), max(j - q, 0), min(j + q + 1, ART)
        dx, dy = np.arange(x0, x1) - x, np.arange(y0, y1)[:, None] - y
        a = np.exp(-(dx*dx + dy*dy)/(1.25*size*size))*v*(1 + f)
        if f > .1:
            k = 2 + 3*f
            a = a + .7*f*(np.exp(-abs(dx)/k - dy*dy) + np.exp(-abs(dy)/k - dx*dx))
        im[y0:y1, x0:x1] += a[..., None]*BULB[int(c)]
    return im


# how many strands, metres apart, size, strength: far, middle, close to the glass
FLAKES = [(260, 230, 330, 1.0, 1.7, .72), (170, 380, 560, 2.4, 4.6, 1.0), (16, 640, 900, 12, 22, .50)]


def snowfall(t, k):
    # each flake ends up where the next one started, thats why it loops
    count, g0, g1, s0, s1, much = FLAKES[k]
    r = np.random.default_rng(61 + k)
    im = np.zeros((ART, W), np.float32)
    for _ in range(count):
        gap, x0, first = r.uniform(g0, g1), r.uniform(-60, W + 60), r.random()
        sway, wave, start, wind = r.uniform(12, 40)*(1 + k/2), r.uniform(520, 1100), r.random()*TAU, r.uniform(-.05, .1)
        size, a = r.uniform(s0, s1), much*r.uniform(.45, 1)
        for y in np.arange(first + t - 1, ART/gap + 1)*gap:
            x = x0 + snow(y, sway, wave, start, wind)
            q = int(size*1.6) + 2
            i, j = int(round(x)), int(round(y))
            if q <= i < W - q and q <= j < ART - q:
                g = np.arange(-q, q + 1)
                d = np.hypot(g - (x - i), (g - (y - j))[:, None])
                spot = im[j - q:j + q + 1, i - q:i + q + 1]
                np.maximum(spot, a*step(1.25*size + .4, .55*size - .3, d), out=spot)
    return im[..., None]


def bokeh(lamps, t):
    im = np.zeros((ART, W, 4), np.float32)
    r = np.random.default_rng(33)
    for x, y, s, c, much in lamps:
        v = lights(t, much, r.integers(1, 4), r.integers(3, 6), r.random(), r.random())
        d = np.hypot(XX - x, YY - y)
        disc = np.clip((s - d)/4 + .5, 0, 1)*(.74 + .26*np.clip(d/s, 0, 1)**3)
        im[..., :3] += (disc*v)[..., None]*BULB[int(c)]**.55
        im[..., 3] += disc*v
    return im


CHARS = " .:-~=+*!/\\<>|iLTYJCVUXZIOQDNAKHEFGSPR0#%8@MWB$"
SHAKE = np.random.default_rng(9).random((ROWS*COLS, len(CHARS)), np.float32)*.16


def glyphs():
    out, f = [], font(12, True)
    for c in CHARS:
        im = Image.new("L", (CW, CH))
        l, _, q, _ = f.getbbox(c, anchor="ls")
        ImageDraw.Draw(im).text(((CW - l - q)/2, CH - 1), c, fill=255, font=f, anchor="ls")
        out.append(np.asarray(im, np.float32)/255)
    return np.stack(out)


GLYPH = glyphs()
SMALL = np.stack([cv2.resize(g, (3, 5), interpolation=cv2.INTER_AREA).ravel() for g in GLYPH])
INK = SMALL.mean(1)


def cost(d):
    # lower is better. mostly brightness, shape only counts a little
    d = cv2.copyMakeBorder(d, 0, ROWS*CH - ART, 0, 0, cv2.BORDER_REPLICATE)
    a = cv2.resize(d, (COLS*3, ROWS*5), interpolation=cv2.INTER_AREA) @ rgb(.36, .40, .24)
    soft = cv2.GaussianBlur(a, (0, 0), 1.6)
    v = np.clip(.10 + .50*soft + 1.0*(a - soft), 0, .62)
    v = v.reshape(ROWS, 5, COLS, 3).transpose(0, 2, 1, 3).reshape(ROWS*COLS, -1)
    shape = (v**2).sum(1)[:, None] - 2*v @ SMALL.T + (SMALL**2).sum(1)[None]
    return .15*shape + 9*(v.mean(1)[:, None] - INK[None])**2 + SHAKE


def letters(d, held):
    # more contrast around small things or the letters eat them
    top = d.max(-1)
    more = np.clip(top + .55 * (top - blur(top, 11)), .02, .96)
    d = d * (more / np.maximum(top, .02))[..., None]
    c = cost(d)
    now, i = c.argmin(1), np.arange(ROWS * COLS)
    if held is not None:
        # flickers like mad without this
        now = np.where(c[i, held] - c[i, now] > .04, now, held)
    ink = GLYPH[now.reshape(ROWS, COLS)].transpose(0, 2, 1, 3).reshape(ROWS * CH, W)[:ART, :, None]
    d = cv2.copyMakeBorder(d, 0, ROWS * CH - ART, 0, 0, cv2.BORDER_REPLICATE)
    c = cv2.resize(d, (COLS, ROWS), interpolation=cv2.INTER_AREA)
    grey = c.mean(-1, keepdims=True)
    c = np.clip(grey + (c - grey) * 1.12, 0, 1)
    c = np.repeat(np.repeat(c, CH, 0), CW, 1)[:ART]
    c = np.clip(c + 0.45 * (c - .42) * np.clip(1.4 - c, 0, 1), 0, 1)
    # .26 was .46, everything went grey
    return c * 0.26 + ink * np.clip(c * 1.18 + .03, 0, 1) * 0.9, now


def build():
    clock = time.time()
    p = build_town()
    base, tree, own = shade(p)
    depth = cv2.resize(p.z, (W, ART), interpolation=cv2.INTER_NEAREST)
    green, mask = fir()
    foot, tall, wide = tree_place()
    mask = mask*(depth > foot[2] - wide - 1)[..., None]
    base = base*(1 - mask) + need(green)*mask
    tree, own = tree*(1 - mask), own*(1 - mask)
    lamps = string()
    x, y = project(foot + (0, tall, 0))
    dark, warm, wood = frame(lamps)
    bank = 1212 - 26*np.exp(-((XX - 120)/80)**2) - 14*np.exp(-((XX - 980)/70)**2) + 8*np.sin(XX/95)
    bank = np.clip((YY - bank)/2, 0, 1)[..., None]
    base = base*(1 - bank) + need(.66, .60, .80)*bank
    tree, own = tree*(1 - bank), own*(1 - bank)
    s = dict(base=base, tree=tree, own=own, dark=dark, warm=warm, wood=wood, frost=frost(), lamps=lamps,
             bulbs=bulbs(depth), star=(float(x), float(y) - 14, 33*TREE_SIZE**.6), cat=cat(),
             whiskers=whiskers(), sign=sign(), held=None)
    s["held"] = letters(view(s, 0)[0], None)[1]
    print(f"built in {time.time() - clock:.1f}s, {len(p.normal)} faces, {len(s['bulbs'])} bulbs")
    return s


def view(s, t):
    air = halo(t)
    small = bulb_light(s["bulbs"], t)*(1 - s["wood"])
    glow = .7*blur(small, 5) + .7*blur(small, 16) + 1.0*air*blur(small, 48) + 1.0*air*blur(small, 130)
    x = s["base"] + s["tree"]*air + s["own"] + glow + .12*blur(s["own"], 6) + .20*blur(s["own"], 26)
    x = x + (need(.80, .78, .95) - x)*s["frost"]
    wood = .35*s["dark"] + .9*s["warm"]*(1 + .05*np.sin(TAU*(2*t + .3)))
    return film(x*(1 - s["wood"]) + wood*s["wood"]), small


def picture(s, t, plain=False):
    d, small = view(s, t)
    art = d if plain else letters(d, s["held"])[0]
    if not plain:
        art = art + .20*blur(art, 2.5) + .16*blur(art, 14)
    outside = 1 - s["wood"]
    peak = small.max(-1, keepdims=True)
    a = np.clip(peak*1.7, 0, 1)
    hue = (small/np.maximum(peak, 1e-3))**.6 + np.clip(peak - .60, 0, 1)*.75
    art = art*(1 - a) + hue*a + .75*blur(small, 6)
    m, colour, glow = star(s["star"])
    beat = 1 + .06*np.sin(TAU*(2*t + .1))
    glow = np.clip(glow*beat, 0, 1)*outside
    art = art + (rgb(1, .74, .42)*(.55 + .5*art.mean(-1, keepdims=True)) - art)*glow
    art = art*(1 - m) + colour*beat*m
    for k in range(3):
        f = snowfall(t, k)*outside
        art = art + (rgb(.95, .92, 1) - art)*f
    b = bokeh(s["lamps"], t)
    art = art*(1 - .80*np.clip(b[..., 3:], 0, 1)) + .80*b[..., :3] + .30*blur(b[..., :3], 18)
    # too bright turns pale instead of flat
    top = np.maximum(art.max(-1, keepdims=True), 1)
    art = .4*art/top + .6*np.minimum(art, 1)
    art = art + (1 - art)*np.clip((top - 1)*.35, 0, .6)
    put_cat(art, s, t)
    a, c = s["sign"]
    art[:200] = art[:200]*(1 - a) + c
    return np.clip(art, 0, 1)


def sign():
    k, x0, y0, x1, y1 = 3, 352, 134, 672, 186
    im = Image.new("RGBA", (W * k, 200 * k))
    d = ImageDraw.Draw(im)
    for x in (x0 + 42, x1 - 42):
        d.line((x * k, 108 * k, x * k, (y0 + 6) * k), fill=(40, 26, 30, 255), width=3 * k)
    d.rounded_rectangle((x0 * k, y0 * k, x1 * k, y1 * k), 9 * k, fill=(38, 25, 32, 255), outline=(150, 104, 74, 255), width=2 * k)
    d.text(((x0 + x1) / 2 * k, (y0 + y1) / 2 * k - k), NAME, font=font(33 * k, True), fill=(255, 208, 138, 255), anchor="mm")
    a = np.asarray(im.resize((W, 200), Image.LANCZOS), np.float32) / 255
    return a[..., 3:], a[..., :3] * a[..., 3:]


TOKEN = re.compile(r"(\bdef\b|\breturn\b)|(?<![\w.])(\d*\.?\d+)|(\b(?:lights|ear|snow|halo)\b)|([^\W\d]\w*|\s+|.)")


def panel():
    code = "\n\n".join(inspect.getsource(f).strip() for f in (lights, ear, snow, halo)).splitlines()
    row, left, back = 34, 128, (14, 11, 24)
    im = Image.new("RGB", (W, H - ART), back)
    d, f = ImageDraw.Draw(im), font(26)
    wide = d.textlength("0", font=f)
    for i, text in enumerate(code):
        y, x = 72 + i * row, left
        hot = "drift =" in text or "spark =" in text
        if hot:
            d.rectangle((0, y - 4, W, y + row - 5), fill=(66, 42, 40))
            d.rectangle((40, y - 4, 47, y + row - 5), fill=(255, 206, 128))
        d.text((left - 24, y), str(i + 1), font=f, fill=(255, 206, 128) if hot else (98, 88, 122), anchor="ra")
        for m in TOKEN.finditer(text):
            c = (188, 160, 255) if m[1] else (255, 196, 112) if m[2] else (255, 164, 178) if m[3] else (214, 206, 228)
            d.text((x, y), m[0], font=f, fill=c)
            x += wide * len(m[0])
    d.text((left, 22), "cat.py", font=font(26, True), fill=(255, 206, 128))
    d.text((915, 22), NAME, font=font(26, True), fill=(236, 178, 120), anchor="ra")
    d.line((0, 0, W, 0), fill=(150, 106, 78), width=3)
    return np.asarray(im)


def full(s, t, plain=False):
    art = (picture(s, t, plain)*255 + .5).astype(np.uint8)
    return np.concatenate([art, s["panel"]])


def start(s):
    global SCENE
    SCENE = s
    cv2.setNumThreads(2)


def one(i):
    return full(SCENE, i/FRAMES).tobytes()


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("need ffmpeg: install it or pip install imageio-ffmpeg")


def loop(s, out, workers):
    cmd = [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "12",
           "-pix_fmt", "yuv420p", "-metadata", f"copyright={NOTICE}",
           "-movflags", "+faststart", str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc, Pool(workers, start, (s,)) as pool:
        for i, a in enumerate(pool.imap(one, range(FRAMES))):
            enc.stdin.write(a)
            if i % 30 == 0:
                print(f"{i}/{FRAMES}", flush=True)
        enc.stdin.close()
        if enc.wait():
            raise SystemExit("ffmpeg failed")


def main():
    global TREE_SIZE
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, help="seconds, write one frame instead of the video")
    ap.add_argument("--plain", action="store_true", help="no letters, only with --still")
    ap.add_argument("--tree", type=float, default=TREE_SIZE, help="size of the tree")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("-o", "--out", type=Path)
    o = ap.parse_args()
    print(NOTICE)
    TREE_SIZE = o.tree
    s = build()
    s["panel"] = panel()
    if o.still is not None:
        out = o.out or HERE / "cat.png"
        Image.fromarray(full(s, o.still * FPS / FRAMES % 1, o.plain)).save(out)
    else:
        out = o.out or HERE / "cat.mp4"
        loop(s, out, o.workers)
    print(out)


if __name__ == "__main__":
    main()
