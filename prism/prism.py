# prism.py
# fan art of the cover of The Dark Side of the Moon by Pink Floyd, redrawn in letters and set moving.
# cover design by Hipgnosis / Storm Thorgerson, art by George Hardie. the cover is theirs, not for selling
#
# Copyright (c) 2026 visual-runtime. All rights reserved. (that's the code, not the cover)
# SPDX-License-Identifier: LicenseRef-Personal-Use-Only
# personal use only: run it, read it, learn from it.
# not allowed without written permission: reposting the code or its videos,
# commercial use, or using AI tools to copy, rewrite or adapt it. full terms in LICENSE.txt
#
#   pip install numpy pillow moderngl imageio-ffmpeg
#   python prism.py               -> prism.mp4
#   python prism.py --still 6.5   -> one frame at 6.5s
#
# starts on the cover, swings round onto the white beam, rides it into the glass, comes out with the
# colours and pulls back to the cover. then the light gets whipped like a rope a few times.
# the light is real: snell's law for 60 colours, so the spectrum opens up by itself

import argparse, math, os
import subprocess
from collections import deque
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

NOTICE = "code Copyright (c) 2026 visual-runtime. All rights reserved. Personal use only, no reposting, no commercial use"

HERE = Path(__file__).resolve().parent
W, H, FPS = 1080, 1242, 30
PW, PH = W*2, H*2          # the 3d is drawn at twice the size
CW, CH = 6, 10             # one letter
COLS, ROWS = W//CW, H//CH
TAU = 2*math.pi

# when things happen, in seconds. mostly on a beat (129.3 bpm)
LIFT, ON_RAY = 0.463, 2.338
GLASS = 4.108              # into the prism
BURST = 5.964              # and out the other side
BACK, HOME, END = 6.494, 8.793, 13.133
HITS = np.array([6.494, 7.423, 8.352, 10.14])
SLAMS = np.array([1.0, 0.8, 0.65, 0.75])


def vec(*v): return np.array(v, float)

def unit(v): return v/np.linalg.norm(v)

def ease(u):
    u = min(max(u, 0), 1)
    return u*u*u*(u*(6*u - 15) + 10)


LAMS = np.linspace(405, 695, 60)
KNOTS = [380, 440, 490, 510, 580, 645, 700]
TINT = np.column_stack([np.interp(LAMS, KNOTS, [0.5, 0, 0, 0, 1, 1, 0.8]),
                        np.interp(LAMS, KNOTS, [0, 0, 1, 1, 1, 0, 0]),
                        np.interp(LAMS, KNOTS, [1, 1, 1, 0, 0, 0, 0])])
TINT = TINT/TINT.mean(axis=0)         # all 60 together come to white
GREEN = 30                            # the one the camera follows

def index(lam): return 1.412 + 33250.7/lam**2      # a lot more spread than real glass

N = index(LAMS)

# the prism, sides 2 long, the middle of it at 0,0. left side first
CORNERS = np.array([[math.cos(a), math.sin(a)] for a in np.radians([90, 210, 330])])*2/math.sqrt(3)
SIDES = np.array([[math.cos(a), math.sin(a)] for a in np.radians([150, 270, 30])])     # which way each one faces
DEEP = 1/math.sqrt(3)                 # middle to a side
PIN = CORNERS[1] + (CORNERS[0] - CORNERS[1])*0.35                # where the beam goes in
_up = math.asin(index(589)*0.5) - math.pi/6                      # yellow goes straight across
IN = vec(math.cos(_up), math.sin(_up))
ACROSS = vec(-IN[1], IN[0])


def bend(d, n, n1, n2):
    # snell, and fresnel for how much of it gets through (the two polarisations)
    ci = -(d*n).sum(-1)
    eta = np.asarray(n1/n2)
    ct = np.sqrt(np.maximum(1 - eta*eta*(1 - ci*ci), 0))
    rs = (n1*ci - n2*ct)/(n1*ci + n2*ct)
    rp = (n2*ci - n1*ct)/(n2*ci + n1*ct)
    return d*eta[..., None] + n*(eta*ci - ct)[..., None], 1 - rs*rs, 1 - rp*rp

def leaves(p, d):
    # from inside: how far to the side it hits, and which way that side faces
    k = d @ SIDES.T
    s = np.where(k > 1e-9, (DEEP - p @ SIDES.T)/np.maximum(k, 1e-9), np.inf)
    return s.min(-1), SIDES[s.argmin(-1)]

def through(p, d):
    # all 60 colours through the glass
    a, ts, tp = bend(d, SIDES[0], 1, N)
    s, n = leaves(p, a)
    b, ts2, tp2 = bend(a, -n, N, 1)
    return a, s, p + a*s[..., None], b, 0.5*(ts*ts2 + tp*tp2)

A, LEN, OUT, B, POWER = through(PIN, IN)         # with the beam sitting still
L = LEN[GREEN]


# the rope. each slam sends a wave down the beam, timed to reach the glass on the beat
SPEED, WHIP, RISE, SETTLE, SIZE = 2.2, TAU*0.8, 0.3, 0.351, -0.31

def swing(t, x):
    # how far it's swung sideways, x past the glass (minus is before it)
    tau = np.maximum(np.asarray(t)[..., None] - HITS - x/SPEED, 0)
    return (SIZE*SLAMS*(1 - np.exp(-(tau/RISE)**2))*np.exp(-tau/SETTLE)*np.sin(WHIP*tau)).sum(-1)

PAST0, STEP, STEPS = 5.11, 1/240, 2050

def history():
    # where every colour went at every moment. light further out left the glass earlier, so the
    # shaders look up what the glass was doing to it back then
    t = PAST0 + np.arange(STEPS)*STEP
    y, lean = swing(t, 0)[:, None], (swing(t, 1e-3) - swing(t, -1e-3))[:, None]/2e-3
    d = IN + ACROSS*lean
    d = d/np.linalg.norm(d, axis=1, keepdims=True)
    p = PIN + ACROSS*y
    p = p + d*((DEEP - p @ SIDES[0])/(d @ SIDES[0]))[:, None]
    a, s, q, b, power = through(p[:, None], d[:, None])
    out = np.zeros((121, STEPS, 4), np.float32)
    out[0:120:2] = np.concatenate([a, s[..., None], (power/POWER)[..., None]], -1).swapaxes(0, 1)
    out[1:120:2] = np.concatenate([q, b], -1).swapaxes(0, 1)
    out[120, :, :2] = p
    return out


def lehmer(seed):
    while True:
        seed = seed*16807 % 2147483647
        yield seed/2147483647

def strands(rnd, wide, core):
    # a beam is 16 thin lines side by side, brighter in the middle
    z = np.array([wide*(2*(i + next(rnd))/16 - 1) for i in range(16)])
    w = np.exp(-(z/(core*wide))**2)
    return list(zip(z, w/w.sum()))

def strip(p, d, length, step, kind, k, tint, ribbon=((0, 1),)):
    s = np.linspace(0, length, math.ceil(length/step) + 1)
    if kind == 3:
        s = np.append(s, 14)          # one long piece on the end, hardly ever on screen
    m = len(s) - 1
    q = p + d*s[:, None]
    w = np.column_stack([s, s/length, np.clip((8 - s)/2, 0, 1) if kind == 3 else np.ones(m + 1)])
    return np.vstack([np.hstack([q[:-1], np.full((m, 1), z), q[1:], np.full((m, 1), z), np.tile(np.multiply(tint, g), (m, 1)),
                                 w[:-1], w[1:], np.tile([kind, k], (m, 1))]) for z, g in ribbon])

def beams():
    rnd = lehmer(11)
    rib = [strands(rnd, 0.32, 0.608) for _ in LAMS]
    c = TINT/60
    lines = [strip(PIN, -IN, 14, 0.015, 1, 0, [6]*3, strands(rnd, 0.12, 0.5)),
             np.vstack([strip(PIN, A[k], LEN[k], 0.04, 2, k, c[k]*3.84, rib[k]) for k in range(60)]),
             np.vstack([strip(OUT[k], B[k], 8, 0.015, 3, k, c[k]*9.6, rib[k]) for k in range(60)])]
    sheets = [strip(PIN, -IN, 14, 0.015, 1, 0, [0.02]*3),
              np.vstack([strip(PIN, A[k], LEN[k], 0.04, 2, k, c[k]) for k in range(60)]),
              np.vstack([strip(OUT[k], B[k], 8, 0.015, 3, k, c[k]) for k in range(60)])]
    return lines, sheets

def ghosts():
    # every bounce off the inside of the glass too, till it's too faint to see
    out = []
    for n, c in zip(N, TINT/60):
        todo = [(PIN - IN, IN, False, 0.5, 0.5, "")]
        while todo:
            p, d, inside, ps, pp, way = todo.pop()
            if inside:
                s, side = leaves(p, d)
                q, side = p + d*s, -side
            else:
                q, side = (p + d*14, None) if way else (PIN, SIDES[0])
            if way not in ("", "t", "tt"):
                for z in (-0.12, 0.04, 0.17):
                    out.append([*p, z, *q, z, *(c*0.015*(ps + pp)*(0.4 if inside else 1))])
            if (way and not inside) or len(way) > 23:
                continue
            on, ts, tp = bend(d, side, n, 1) if inside else bend(d, side, 1, n)
            if ps*ts + pp*tp > 0.01:
                todo.append((q, on, not inside, ps*ts, pp*tp, way + "t"))
            if ps*(1 - ts) + pp*(1 - tp) > 0.01:
                todo.append((q, d - 2*side*(d @ side), inside, ps*(1 - ts), pp*(1 - tp), way + "r"))
    return np.array(out)

def glass():
    edges, faces = [], []
    blue = vec(0.55, 0.6, 0.75)
    for j in range(3):
        a, b = CORNERS[j], CORNERS[(j + 1) % 3]
        edges += [[*a, 0.5, *b, 0.5, *blue], [*a, -0.5, *b, -0.5, *blue*0.3], [*a, -0.5, *a, 0.5, *blue*0.55]]
        quad = [(*a, -0.5), (*b, -0.5), (*b, 0.5), (*a, 0.5)]
        faces += [[*quad[i], *SIDES[j], 0] for i in (0, 1, 2, 0, 2, 3)]
    faces += [[*p, z, 0, 0, z*2] for z in (0.5, -0.5) for p in CORNERS]
    return np.array(edges), np.array(faces)

def along(s):
    # s along the light, 0 where it goes into the glass
    if s < 0:
        return PIN + IN*s
    return PIN + A[GREEN]*s if s < L else OUT[GREEN] + B[GREEN]*(s - L)

def dust():
    # specks to fly past, lit by whatever colour they're in. and some stuck on the glass
    rnd = lehmer(7)
    angles = np.arctan2(B[:, 1], B[:, 0])
    out = []
    for _ in range(6000):
        outside = next(rnd) < 0.4
        c = along(L + 0.05 + 4.5*next(rnd) if outside else -0.05 - 8*next(rnd)**0.8)
        r = 0.02 + 0.55*next(rnd)**1.6
        a = next(rnd)*TAU
        p = vec(c[0] - math.sin(a)*r*0.6, c[1] + math.sin(a)*r)
        if (SIDES @ p < DEEP).all():
            continue
        tint = np.ones(3)
        if outside:
            q = p - OUT[GREEN]
            tint = TINT[min(np.searchsorted(angles, math.atan2(q[1], q[0])), 59)]
        out.append([*p, math.cos(a)*r, *(0.3 + 0.7*np.minimum(tint, 1.4)), next(rnd), next(rnd), 1])
    for j in range(3):
        a, b = CORNERS[j], CORNERS[(j + 1) % 3]
        for _ in range(500):
            out.append([*(a + (b - a)*next(rnd)), next(rnd) - 0.5, 0.8, 0.85, 1, next(rnd), next(rnd), 0])
    return np.array(out)


# a pose is what it's looking at, which way it's turned, log distance and log of how wide the lens is.
# the cover is seen from 1000 away through a very long lens, so it's flat like the print
COVER = vec(0, 0.12, 0), np.eye(3), math.log(1000), math.log(4.7*H/W/2/1000)
CLOSE = 1.5, math.tan(math.radians(37))

V = L/(BURST - GLASS)
KEYS = np.array([(LIFT, -5.2), (ON_RAY + 0.2, -2.0), (GLASS - 0.5, -0.6107), (GLASS - 0.12, -0.1466), (GLASS + 0.15, 0.15*V),
                 (BURST - 0.15, L - 0.15*V), (BURST + 0.2, L + 0.16), (BACK, L + 0.75), (HOME, L + 1.6), (END + 1, L + 1.7)])

def glide(t):
    # smooth through the keys, never overshooting one
    x, y = KEYS.T
    h = np.diff(x)
    m = np.diff(y)/h
    w1, w2 = 2*h[1:] + h[:-1], h[1:] + 2*h[:-1]
    v = np.concatenate([m[:1], (w1 + w2)/(w1/m[:-1] + w2/m[1:]), m[-1:]])
    t = min(max(t, x[0]), x[-1])
    i = min(np.searchsorted(x, t, "right") - 1, len(h) - 1)
    u = (t - x[i])/h[i]
    return (y[i]*(1 + 2*u)*(1 - u)**2 + y[i + 1]*u*u*(3 - 2*u)
            + h[i]*u*(1 - u)*(v[i]*(1 - u) - v[i + 1]*u))

def look(v):
    z = -unit(v)
    x = unit(np.cross((0, 1, 0), z))
    return np.column_stack([x, np.cross(z, x), z])

def riding(t):
    # beside the beam and a bit above, closing in on it as it gets to the glass. looks at the prism
    # till then, after that down the light
    s = glide(t)
    short = max(-s, 0)
    p, down = along(s), along(s + 0.3)
    v = unit(down - p)
    p = p + vec(-v[1], v[0])*0.14*min(short/0.5, 1)*(1 - ease((t - GLASS + 0.6)/0.7))
    p = vec(*p, 0.84*short*short/(short + 0.6))
    turn = ease((s + 0.9)/0.8)
    v = unit(vec(*(PIN*0.7*(1 - turn) + down*turn), 0) - p)
    return p + v*CLOSE[0], look(v), math.log(CLOSE[0]), math.log(CLOSE[1])

def pose(t):
    if t < LIFT or t >= HOME:
        return COVER
    if ON_RAY <= t < BACK:
        return riding(t)
    u = ease((t - LIFT)/(ON_RAY - LIFT)) if t < ON_RAY else 1 - ease((t - BACK)/(HOME - BACK))
    a, b = COVER, riding(t)
    f = a[1][:, 2]*(1 - u) + b[1][:, 2]*u
    return a[0] + (b[0] - a[0])*u, look(-f), a[2] + (b[2] - a[2])*u, a[3] + (b[3] - a[3])*u

def blurs(t):
    # how many moments to average for this frame, more when it's moving fast
    a, b = pose(t - 0.5/FPS), pose(t + 0.5/FPS)
    turn = math.degrees(math.acos(min(max(((a[1]*b[1]).sum() - 1)/2, -1), 1)))
    go = np.linalg.norm(a[0] - b[0])/math.exp(min(a[2], b[2]))
    n = min(max(math.ceil((turn*3 + go*60 + abs(a[2] - b[2])*40)*1.5), 4), 24)
    return max(n, 10) if abs(t - BURST - 0.05) < 0.3 else n


ROPE = """#version 330
uniform float uT, uRide;
uniform vec2 uPin, uIn, uAcross;
const float SPEED = %f, WHIP = %f, RISE = %f, SETTLE = %f, SIZE = %f;
uniform float uHits[4], uSlams[4];
// x = how far it's swung, y = how much it's moving at all
vec2 rope(float x) {
    vec2 o = vec2(0.0);
    for (int i = 0; i < 4; i++) {
        float tau = max(uT - uHits[i] - x / SPEED, 0.0);
        float g = uSlams[i] * (1.0 - exp(-tau * tau / (RISE * RISE))) * exp(-tau / SETTLE);
        o += g * vec2(SIZE * sin(WHIP * tau), 1.0);
    }
    return o;
}
""" % (SPEED, WHIP, RISE, SETTLE, SIZE)

# run.x: 0 stays put, 1 the white beam, 2 inside the glass, 3 the colours after it
PLACE = ROPE + """
uniform mat4 view, proj;
uniform float uPast0, uStep, uSteps, uLen[60];
uniform sampler2D uPast;
in vec3 a, b, tint, wa, wb;
in vec2 run;
vec4 past(float t, int row) {
    float f = clamp((t - uPast0) / uStep, 0.0, uSteps - 1.001);
    int i = int(f);
    return mix(texelFetch(uPast, ivec2(i, row), 0), texelFetch(uPast, ivec2(i + 1, row), 0), f - float(i));
}
vec3 place(vec3 p, vec3 w, out vec2 lit) {
    lit = vec2(0.0, 1.0);
    if (run.x < 0.5) return p;
    int k = int(run.y + 0.5);
    vec2 at;
    if (run.x < 1.5) {
        vec2 r = rope(-min(w.x, 2.6));
        vec2 meet = past(uT, 120).xy - uPin - uAcross * rope(0.0).x;
        at = uPin - uIn * w.x + uAcross * r.x + meet * max(1.0 - w.x / 0.3, 0.0);
        lit.x = r.y;
    } else if (run.x < 2.5) {
        float then = uT - w.x / SPEED;
        vec4 r = past(then, 2 * k);
        at = past(then, 120).xy + r.xy * r.z * w.y;
        lit = vec2(rope(w.x).y, r.w);
    } else {
        float x = uLen[k] + w.x;
        vec4 r = past(uT - x / SPEED, 2 * k + 1);
        at = r.xy + r.zw * w.x;
        lit = vec2(rope(x).y * w.z, past(uT - x / SPEED, 2 * k).w);
    }
    // right up at the lens it stays where it was
    float near = smoothstep(0.0, 1.5, length((view * vec4(at, p.z, 1.0)).xyz));
    return vec3(mix(p.xy, at, uRide * near), p.z);
}
"""

LINE_VERT = PLACE + """
uniform float uHalf, uNear;
const vec2 PX = vec2(1080.0, 1242.0);
out vec3 vTint;
out vec2 vLit;
out float vDepth, vFrom;
noperspective out vec2 vAt;
flat out float vLong, vRound;
void main() {
    vec2 la, lb;
    vec4 p = view * vec4(place(a, wa, la), 1.0), q = view * vec4(place(b, wb, lb), 1.0);
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    if (min(p.z, q.z) > -uNear) return;
    // cut off whatever's behind the camera
    if (p.z > -uNear) p = mix(p, q, (p.z + uNear) / (p.z - q.z));
    if (q.z > -uNear) q = mix(q, p, (q.z + uNear) / (q.z - p.z));
    vec4 cp = proj * p, cq = proj * q;
    vec2 d = (cq.xy / cq.w - cp.xy / cp.w) * PX;
    vLong = length(d);
    d /= vLong;
    bool end = gl_VertexID > 1;
    float side = gl_VertexID % 2 == 0 ? -uHalf : uHalf;
    vRound = run.x < 0.5 ? uHalf : 0.0;
    float more = run.x < 0.5 ? uHalf : 0.125;
    gl_Position = end ? cq : cp;
    gl_Position.xy += (d * (end ? more : -more) + vec2(-d.y, d.x) * side) / PX * gl_Position.w;
    vAt = vec2(end ? vLong + more : -more, side);
    vTint = tint;
    vLit = end ? lb : la;
    vFrom = end ? wb.x : wa.x;
    vDepth = gl_Position.w;
}
"""

LINE_FRAG = """#version 330
uniform float uGain, uFog, uFade, uApex;
in vec3 vTint;
in vec2 vLit;
in float vDepth, vFrom;
noperspective in vec2 vAt;
flat in float vLong, vRound;
out vec4 colour;
void main() {
    float past = max(-vAt.x, vAt.x - vLong);
    if (vRound > 0.0 && past > 0.0 && length(vec2(past, vAt.y)) > vRound) discard;
    float far = exp(-vDepth / uFog) * smoothstep(0.0, max(uFade, 1e-6), vDepth - 0.002);
    float apex = smoothstep(0.0, max(uApex, 1e-6), vFrom + 1e-5);
    colour = vec4(vTint * uGain * far * apex * vLit.y * (1.0 + 0.3 * vLit.x), 1.0);
}
"""

# the soft sheet of light between the lines, you only really see it from the side
SHEET_VERT = PLACE + """
uniform float uWide;
out vec3 vTint, vPos;
out vec2 vLit;
out float vAcross, vFrom;
flat out vec2 vFacing;
void main() {
    bool end = gl_VertexID > 1;
    vAcross = gl_VertexID % 2 == 0 ? -1.0 : 1.0;
    vPos = place(vec3(end ? b.xy : a.xy, vAcross * uWide), end ? wb : wa, vLit);
    vFrom = end ? wb.x : wa.x;
    vFacing = normalize(vec2(a.y - b.y, b.x - a.x));
    vTint = tint;
    gl_Position = proj * view * vec4(vPos, 1.0);
}
"""

SHEET_FRAG = """#version 330
uniform float uGain, uFog, uSheet, uApex;
uniform vec3 uEye;
in vec3 vTint, vPos;
in vec2 vLit;
in float vAcross, vFrom;
flat in vec2 vFacing;
out vec4 colour;
void main() {
    vec3 v = uEye - vPos;
    float r = length(v);
    float k = exp(-r / uFog) * smoothstep(0.004, uSheet, r) * smoothstep(0.0, max(uApex, 1e-6), vFrom + 1e-5);
    k *= 0.25 / max(abs(dot(vFacing, v.xy / r)), 0.25) * exp(-vAcross * vAcross * 2.5);
    k *= 0.15 + 1.7 * pow(0.5 + 0.5 * sin(vAcross * 97.0 + sin(vAcross * 23.0) * 3.0), 4.0);
    colour = vec4(vTint * uGain * k * vLit.y * (1.0 + 0.3 * vLit.x), 1.0);
}
"""

FACE_VERT = """#version 330
uniform mat4 view, proj;
in vec3 position, normal;
out vec3 vN, vPos;
void main() {
    vN = normal;
    vPos = position;
    gl_Position = proj * view * vec4(position, 1.0);
}
"""

FACE_FRAG = """#version 330
uniform float uFaces;
uniform vec3 uEye;
in vec3 vN, vPos;
out vec4 colour;
void main() {
    float c = abs(dot(normalize(vN), normalize(uEye - vPos)));
    float f = 0.04 + 0.96 * pow(1.0 - c, 5.0);
    float close = smoothstep(0.15, 1.2, distance(uEye, vPos));
    colour = vec4(vec3(0.5, 0.55, 0.7) * 0.05 * f * (0.4 + 0.6 * c) * close * uFaces, 1.0);
}
"""

DUST_VERT = """#version 330
uniform mat4 view, proj;
uniform float uW, uFlash;
in vec3 position, tint, drift;
out vec3 vTint;
void main() {
    float k = drift.z, a = drift.x * 6.2832, b = drift.y * 6.2832;
    vec3 p = position + k * 0.035 * vec3(sin(2.0 * uW + a), sin(3.0 * uW + b), sin(2.0 * uW + a + b));
    vec4 v = view * vec4(p, 1.0);
    float r = -v.z, f = uFlash * (1.0 - k);
    vTint = tint * (1.0 - smoothstep(0.3, 4.0, r)) * smoothstep(0.006, 0.04, r) * 0.55 * (1.0 + 5.0 * f);
    gl_PointSize = 2.0 * clamp(2.4 * (1.0 + f) / r, 1.0, 12.0);
    gl_Position = proj * v;
}
"""

DUST_FRAG = """#version 330
in vec3 vTint;
out vec4 colour;
void main() {
    vec2 c = gl_PointCoord - 0.5;
    colour = vec4(vTint * exp(-dot(c, c) * 12.0), 1.0);
}
"""

FULL_VERT = """#version 330
in vec2 corner;
out vec2 vUv;
void main() {
    vUv = corner * 0.5 + 0.5;
    gl_Position = vec4(corner, 0.0, 1.0);
}
"""

# thin lumpy air, lit up by the same beam and colours. 40 steps along each ray
HAZE_FRAG = ROPE + """
uniform float uHaze, uFog, uFadeX, uWhite, uNear;
uniform vec3 uDrift, uWhiteTint, uEye, uTint[60];
uniform vec2 uTan, uHit, uExit, uSides[3];
uniform mat3 uTurn;
uniform float uThIn[60], uThOut[60];
in vec2 vUv;
out vec4 colour;

// triple32
uint scramble(uint x) {
    x = (x ^ (x >> 17)) * 0xed5ad4bbu;
    x = (x ^ (x >> 11)) * 0xac4c1b51u;
    x = (x ^ (x >> 15)) * 0x31848babu;
    return x ^ (x >> 14);
}
float lump(vec3 p) {
    vec3 i = floor(p), f = p - i, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float s = 0.0;
    for (int n = 0; n < 8; n++) {
        ivec3 c = ivec3(n & 1, (n >> 1) & 1, n >> 2), q = ivec3(i) + c;
        uint h = scramble(uint(q.x) ^ scramble(uint(q.y) ^ scramble(uint(q.z) + 0x9e3779b9u)));
        vec3 g = vec3(h & 2047u, (h >> 11) & 2047u, h >> 22) / vec3(1023.5, 1023.5, 511.5) - 1.0;
        vec3 w = mix(1.0 - u, u, vec3(c));
        s += w.x * w.y * w.z * dot(normalize(g + 1e-4), f - vec3(c));
    }
    return s;
}
float air(vec3 p) {
    p = (p - uDrift) * 1.4;
    float n = 0.8 * lump(p);
    p = p * 2.0 + vec3(31.7, 7.9, 3.1);
    n += 0.4 * lump(p);
    n += 0.2 * lump(p * 2.0 + vec3(31.7, 7.9, 3.1));
    return 0.55 + 0.45 * smoothstep(0.25, 0.8, n * 0.5 + 0.5);
}
// which colour is at this angle
vec3 fan(vec2 q, float th[60], float spill) {
    float x = atan(q.y, q.x);
    if (x < th[0] - spill || x > th[59] + spill) return vec3(0.0);
    int lo = 0, hi = 59;
    while (hi - lo > 1) {
        int m = (lo + hi) / 2;
        if (th[m] < x) lo = m; else hi = m;
    }
    float f = clamp((x - th[lo]) / max(th[hi] - th[lo], 1e-6), 0.0, 1.0);
    return mix(uTint[lo], uTint[hi], f) * smoothstep(th[0] - spill, th[0], x) * (1.0 - smoothstep(th[59], th[59] + spill, x));
}
vec3 light(vec3 p, out vec2 dir) {
    dir = uIn;
    float d = dot(uPin - p.xy, uIn), zz = p.z * p.z;
    if (d > 0.0 && d < 14.0) {
        float off = length(p.xy - uPin + d * uIn - uAcross * rope(-min(d, 2.6)).x);
        return 0.5 * uWhite * uWhiteTint * exp(-off * off / 0.01 - zz / 0.02);
    }
    bool inside = true;
    for (int j = 0; j < 3; j++) if (dot(uSides[j], p.xy) > 0.57735) inside = false;
    if (!inside && (p.x < uExit.x - 0.3 || p.x > uFadeX)) return vec3(0.0);
    vec2 q = p.xy - (inside ? uHit : uExit);
    float r = length(q), k = 0.012 * exp(-zz / 0.04);
    dir = q / max(r, 1e-5);
    if (inside) return fan(q, uThIn, 0.004) * k * 0.4 / (r + 0.08);
    return fan(q, uThOut, 0.01) * k / (r + 0.15) * (1.0 - smoothstep(uFadeX - 2.0, uFadeX, p.x));
}
void main() {
    vec3 ray = uTurn * vec3((vUv * 2.0 - 1.0) * uTan, -1.0);
    vec3 ro = uEye + ray * uNear, rd = normalize(ray);
    colour = vec4(0.0, 0.0, 0.0, 1.0);
    // the light's only near z = 0, so just go through a slab round it
    if (abs(rd.z) < 1e-6) rd.z = 1e-6;
    float t0 = (-0.55 - ro.z) / rd.z, t1 = (0.55 - ro.z) / rd.z;
    if (t0 > t1) { float k = t0; t0 = t1; t1 = k; }
    t0 = max(t0, 0.0);
    t1 = min(t1, t0 + 10.0);
    if (t1 <= t0) return;
    float ds = (t1 - t0) / 40.0;
    uvec2 px = uvec2(gl_FragCoord.xy);
    float j = float(scramble(px.x * 7919u ^ scramble(px.y))) / 4294967295.0;
    for (int i = 0; i < 40; i++) {
        float s = t0 + (float(i) + j) * ds;
        vec3 p = ro + rd * s;
        vec2 dir;
        vec3 l = light(p, dir);
        if (dot(l, l) < 1e-8) continue;
        // scatters mostly forwards (henyey-greenstein, g = 0.35)
        float hg = 0.0698292 / pow(1.1225 - 0.7 * dot(rd.xy, dir), 1.5);
        colour.rgb += air(p) * l * hg * ds * exp(-s / uFog) * uHaze;
    }
}
"""

ADD_FRAG = """#version 330
uniform sampler2D uShot, uAir;
uniform float uK;
in vec2 vUv;
out vec4 colour;
void main() { colour = vec4((texture(uShot, vUv).rgb + texture(uAir, vUv).rgb) * uK, 1.0); }
"""

# bright stuff keeps its colour instead of going white
TONE_FRAG = """#version 330
uniform sampler2D uSum;
uniform float uExposure;
in vec2 vUv;
out vec4 colour;
void main() {
    vec3 c = texture(uSum, vUv).rgb * uExposure;
    float m = max(max(c.r, c.g), c.b);
    c = c / max(m, 1e-5) * (1.0 - exp(-1.3 * m)) + max(m - 1.6, 0.0) * 0.12;
    colour = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""


def opengl():
    os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")      # laptops with two gpus, use the nvidia one
    import moderngl
    for kw in ({}, {"backend": "egl"}):          # egl for linux with no screen
        try:
            return moderngl.create_context(standalone=True, require=330, **kw)
        except Exception as e:
            why = e
    raise SystemExit(f"couldn't get opengl 3.3 going, this needs a graphics card (or mesa) that has it: {why}")


def put(prog, **kw):
    for name, v in kw.items():
        if name in prog:
            prog[name].write(np.asarray(v, np.float32).tobytes())


class Ride:
    def __init__(self):
        self.ctx = ctx = opengl()
        ctx.enable(ctx.PROGRAM_POINT_SIZE)
        ctx.blend_func = ctx.ONE, ctx.ONE
        buf = lambda a: ctx.buffer(np.asarray(a, np.float32).tobytes())
        self.line = ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
        self.sheet = ctx.program(vertex_shader=SHEET_VERT, fragment_shader=SHEET_FRAG)
        self.face = ctx.program(vertex_shader=FACE_VERT, fragment_shader=FACE_FRAG)
        self.speck = ctx.program(vertex_shader=DUST_VERT, fragment_shader=DUST_FRAG)
        self.haze, self.add, self.tone = (ctx.program(vertex_shader=FULL_VERT, fragment_shader=f)
                                          for f in (HAZE_FRAG, ADD_FRAG, TONE_FRAG))
        self.add["uAir"] = 1

        def strips(prog, rows):
            rows = np.pad(rows, ((0, 0), (0, 17 - rows.shape[1])))
            return ctx.vertex_array(prog, [(buf(rows), "3f 3f 3f 3f 3f 2f/i", "a", "b", "tint", "wa", "wb", "run")]), len(rows)

        edges, faces = glass()
        lines, sheets = beams()
        self.lines = [strips(self.line, r) for r in (*lines, ghosts(), edges)]
        self.sheets = [strips(self.sheet, r) for r in sheets]
        self.faces = ctx.vertex_array(self.face, [(buf(faces), "3f 3f", "position", "normal")])
        self.specks = ctx.vertex_array(self.speck, [(buf(dust()), "3f 3f 3f", "position", "tint", "drift")])
        tri = buf([-1, -1, 3, -1, -1, 3])
        self.full = {p: ctx.vertex_array(p, [(tri, "2f", "corner")]) for p in (self.haze, self.add, self.tone)}

        self.old = history()
        self.past = ctx.texture((STEPS, 121), 4, self.old.tobytes(), dtype="f4")
        self.past.filter = ctx.NEAREST, ctx.NEAREST
        self.shot = ctx.framebuffer([ctx.renderbuffer((PW, PH), 4, samples=4, dtype="f2")])
        self.flat, self.air, self.sum = (ctx.framebuffer([ctx.texture(s, 4, dtype="f2")]) for s in ((PW, PH), (W, H), (PW, PH)))
        self.out = ctx.framebuffer([ctx.renderbuffer((PW, PH), 4)])

        air = TINT*((LAMS[GREEN]/LAMS)**1.3)[:, None]           # blue scatters more
        for p in (self.line, self.sheet, self.haze):
            put(p, uPin=PIN, uIn=IN, uAcross=ACROSS, uHits=HITS, uSlams=SLAMS, uPast0=PAST0, uStep=STEP, uSteps=STEPS, uLen=LEN,
                uSides=SIDES, uTint=air, uWhiteTint=air.mean(axis=0), uFadeX=OUT[GREEN, 0] + 7)

    def then(self, t):
        f = min(max((t - PAST0)/STEP, 0), STEPS - 1.001)
        i = int(f)
        return self.old[:, i]*(1 - (f - i)) + self.old[:, i + 1]*(f - i)

    def scene(self, t):
        ctx = self.ctx
        focus, turn, ld, lens = pose(t)
        d = math.exp(ld)
        eye = focus + turn[:, 2]*d
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = turn.T, -turn.T @ eye
        n, f = d - 40 if d > 60 else 0.002, d + 200
        ty = math.exp(lens)
        tx = ty*W/H
        proj = np.array([[1/tx, 0, 0, 0], [0, 1/ty, 0, 0], [0, 0, -(f + n)/(f - n), -2*f*n/(f - n)], [0, 0, -1, 0]])
        near = (COVER[2] - ld)/(COVER[2] - math.log(CLOSE[0]))           # 0 on the cover, 1 riding

        # in the glass the beam behind you goes, and the colours outside get held back so they don't burn out
        white = 1 - ease((t - GLASS + 0.6)/0.5)*(1 - ease((t - BURST)/0.4))
        outside = 1 - 0.75*ease((t - GLASS + 0.1)/0.6)*(1 - ease((t - BURST + 0.3)/0.5))
        leaving = ease((t - BACK + 0.05)/0.5)*(1 - ease((t - HOME + 0.8)/0.6))
        burst, entering = math.exp(-((t - BURST)/0.3)**2), math.exp(-((t - GLASS)/0.35)**2)
        fog = d/1.5*(3.0 - 1.8*ease((t - GLASS + 0.7)/1.0)*(1 - ease((t - BACK)/1.2)))
        fade = 0.3*max(burst, leaving)
        w = 0.36673*t + 1.46692
        for p in (self.line, self.sheet, self.face, self.speck, self.haze):
            put(p, view=view.T, proj=proj.T, uEye=eye, uNear=n, uFog=fog, uT=t, uRide=1 - 0.5*near, uW=w,
                uFlash=0.08*math.exp(-((t - BURST - 0.05)/0.15)**2), uFaces=1 - 0.85*near,
                uSheet=0.06 + max(0.8*entering, 0.5*burst) + 1.2*leaving)

        self.past.use(0)
        self.shot.use()
        self.shot.clear(0, 0, 0, 1)
        ctx.enable(ctx.BLEND)
        fades = (0.45, max(0.5*entering, fade), fade, 0, 0)
        for i, (vao, count) in enumerate(self.lines):
            put(self.line, uHalf=(4.4, 4.0, 4.0, 3.2, 3.6)[i], uFade=fades[i], uGain=(white, 1, outside, 1, 1)[i],
                uApex=0.6*entering if i == 1 else 0)
            vao.render(ctx.TRIANGLE_STRIP, vertices=4, instances=count)
        for i, (vao, count) in enumerate(self.sheets):
            put(self.sheet, uWide=(0.12, 0.32, 0.32)[i], uGain=(white, 1, outside)[i], uApex=0.6*entering if i == 1 else 0)
            vao.render(ctx.TRIANGLE_STRIP, vertices=4, instances=count)
        self.faces.render()
        self.specks.render(ctx.POINTS)
        ctx.copy_framebuffer(self.flat, self.shot)

        ctx.disable(ctx.BLEND)
        a, b = self.then(t - 0.3/SPEED), self.then(t - (L + 1)/SPEED)
        a, hit, b = a[0:120:2], a[120, :2], b[1:120:2]
        put(self.haze, uHaze=3*(0.05 + 0.95*near)*(outside*0.5 + 0.5), uWhite=white, uHit=hit, uExit=b[GREEN, :2],
            uDrift=(0.3*math.cos(w) - 0.3, 0.12*math.sin(w), 0.1*math.sin(2*w)), uTurn=turn.T, uTan=(tx, ty),
            uThIn=np.arctan2(a[:, 1], a[:, 0]), uThOut=np.arctan2(b[:, 3], b[:, 2]))
        self.air.use()
        self.full[self.haze].render()

    def frame(self, t):
        ctx = self.ctx
        n = blurs(t)
        self.sum.clear(0, 0, 0, 1)
        for i in range(n):
            self.scene(t + ((i + 0.5)/n - 0.5)*0.75/FPS)
            self.sum.use()
            ctx.enable(ctx.BLEND)
            self.flat.color_attachments[0].use(0)
            self.air.color_attachments[0].use(1)
            put(self.add, uK=1/n)
            self.full[self.add].render()
        ctx.disable(ctx.BLEND)
        self.out.use()
        self.sum.color_attachments[0].use(0)
        put(self.tone, uExposure=1 + 1.2*ease((t - GLASS + 0.3)/0.8)*(1 - ease((t - BURST + 0.45)/0.6)))    # dark in there
        self.full[self.tone].render()
        im = Image.frombytes("RGB", (PW, PH), self.out.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return np.asarray(im.resize((W, H), Image.Resampling.BOX))


# a clear line through a cell gets the stroke that leans its way, flat ones sit high, middle or low.
# everything else goes by brightness
RAMP = " .:+*#"
CHARS = RAMP + "-\\|/_¯"
FLAT, BACKSLASH, UPRIGHT, SLASH, LOW, HIGH = range(6, 12)
SEED = 756867280617

def mono(size):
    for name in ("lucon.ttf", "consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)

def glyphs():
    out = []
    for i, ch in enumerate(CHARS):
        im = Image.new("L", (CW, CH))
        ImageDraw.Draw(im).text((CW/2, CH/2), "_" if ch == "¯" else ch, font=mono(9 if i < 6 else 13), fill=255, anchor="mm")
        g = np.asarray(im, np.float32)/255
        if ch == "¯":
            g = np.roll(g, -8, axis=0)       # the real one sits too low in most fonts
        g[:, 1:] = np.maximum(g[:, 1:], g[:, :-1]*0.85)       # a bit bolder
        out.append(g)
    return np.stack(out)

def far():
    # a few specks way off in the dark, they stay put
    rng = np.random.default_rng(SEED)
    out = []
    while len(out) < 12:
        y, x = rng.integers(5, 108), rng.integers(6, 174)
        dark = not 44 < x < 122 if y < 58 else y > 88 and (x < 38 or 104 < x < 160)
        if dark and all(abs(y - a) + abs(x - b) > 14 for a, b, _ in out):
            out.append((y, x, rng.integers(2, 6)))
    return np.array(out).T

def handle():
    # goes over the top, bottom right, with the picture held back behind it so it always reads
    im = Image.new("L", (W, H))
    ImageDraw.Draw(im).text((W - 72, H - 46), "ascii.in.motion", font=mono(20), fill=255, anchor="rs")
    ink = np.asarray(im, np.float32)/255
    ink[:, 1:] = np.maximum(ink[:, 1:], ink[:, :-1]*0.85)
    back = np.clip(blur(np.asarray(im.filter(ImageFilter.MaxFilter(15)), np.float32)/255, 7)*1.3, 0, 1)
    return ink[..., None]*np.array([0.43, 0.43, 0.50], np.float32), 1 - 0.9*back[..., None]

GLYPH = None


def blur(a, r):
    im = Image.fromarray(np.clip(a*255, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), np.float32)/255

def soft(a):
    k = np.exp(-0.5*(np.arange(-3, 4)/0.806)**2)
    k /= k.sum()
    p = np.pad(a, 3, mode="edge")
    p = sum(k[i]*p[:, i:i + a.shape[1]] for i in range(7))
    return sum(k[i]*p[i:i + a.shape[0]] for i in range(7))

def cell(a): return a.reshape(ROWS, 5, COLS, 3, *a.shape[2:]).mean(axis=(1, 3))

def moved(a, dy, dx):
    p = np.pad(a, 1, mode="edge")
    return p[1 + dy:1 + dy + ROWS, 1 + dx:1 + dx + COLS]


def letters(rgb):
    # 3 x 5 samples in each cell
    s = (rgb[:ROWS*CH]/np.float32(255)).reshape(ROWS*5, 2, COLS*3, 2, 3).mean(axis=(1, 3))
    lum = s @ np.array([0.30, 0.55, 0.15], np.float32)
    gy, gx = np.gradient(soft(np.sqrt(lum)))             # sqrt so faint lines count too
    jxx, jyy, jxy = (0.4*j + 0.6*sum(moved(j, y, x) for y in (-1, 0, 1) for x in (-1, 0, 1))/9
                     for j in (cell(gx*gx), cell(gy*gy), cell(gx*gy)))
    power = jxx + jyy
    sure = np.sqrt((jxx - jyy)**2 + 4*jxy**2)/np.maximum(power, 1e-9)
    power = np.sqrt(power)
    ang = (0.5*np.degrees(np.arctan2(2*jxy, jxx - jyy)) + 90) % 180
    pick = np.array([FLAT, BACKSLASH, UPRIGHT, SLASH, FLAT])[np.digitize(ang, [22.5, 67.5, 112.5, 157.5])]
    level = pick == FLAT
    l4 = lum.reshape(ROWS, 5, COLS, 3).sum(axis=3)
    yc = (l4*np.arange(5)[:, None]).sum(axis=1)/np.maximum(l4.sum(axis=1), 1e-9)/4
    pick[level & (yc < 0.3)] = HIGH
    pick[level & (yc > 0.7)] = LOW

    col = cell(s)
    peak = col.max(axis=2)
    l = cell(0.5*lum + 0.5*s.max(axis=2))
    lc = np.clip(l + 1.2*(l - blur(l, 3)), 0, 1)
    grain = np.random.default_rng(SEED).random((ROWS, COLS)) - 0.5
    fill = np.clip((lc**0.9*6.2 + 0.7*grain + 0.35).astype(int), 0, 5)

    broad = (l > 0.12) & (power > np.where(level, 0.012, 0.0006)) & (sure > 0.45)
    # only the brightest cell across a line gets the stroke, or every line comes out three thick
    top = np.zeros_like(level)
    for on, dy, dx, k in ((level, 1, 0, 1.0), (pick == UPRIGHT, 0, 1, 0.92), (pick == BACKSLASH, -1, 1, 0.92), (pick == SLASH, 1, 1, 0.92)):
        top |= on & (l >= k*np.maximum(moved(l, dy, dx), moved(l, -dy, -dx)))
    lined = (((power > 0.0357) & (sure > 0.6) & top) | broad) & (peak > 0.05)
    pick = np.where(lined, pick, fill)
    return pick, col/np.maximum(peak, 1e-3)[..., None]*np.clip(peak**0.7*1.25 + 0.06, 0, 1)[..., None]


def picture(rgb):
    global GLYPH, FAR, NAME
    if GLYPH is None:
        GLYPH, FAR, NAME = glyphs(), far(), handle()
    pick, col = letters(rgb)
    y, x, ch = FAR
    empty = pick[y, x] == 0
    pick[y, x] = np.where(empty, ch, pick[y, x])
    col[y, x] = np.where(empty[:, None], 0.08, col[y, x])
    art = np.zeros((H, W, 3), np.float32)
    art[:ROWS*CH] = (GLYPH[pick][..., None]*col[:, :, None, None]).transpose(0, 2, 1, 3, 4).reshape(ROWS*CH, W, 3)*1.5
    hot = np.clip(art - 0.35, 0, 1)
    art = art + blur(hot, 3)*0.7 + blur(hot, 10)*0.45 + blur(hot, 28)*0.3
    art = art*NAME[1] + NAME[0]
    return np.clip(art*255, 0, 255).astype(np.uint8)


def render(out, workers):
    import imageio_ffmpeg
    total = round(END*FPS)
    ride = Ride()
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-metadata", f"copyright={NOTICE}", "-movflags", "+faststart", str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc, Pool(workers) as pool:
        # the 3d has to stay in this process, the letters go out to the others
        waiting = deque()
        for i in range(total):
            waiting.append(pool.apply_async(picture, (ride.frame(i/FPS),)))
            if len(waiting) > workers*2:
                enc.stdin.write(waiting.popleft().get().tobytes())
            if i % 30 == 0:
                print(f"{i}/{total}", flush=True)
        for job in waiting:
            enc.stdin.write(job.get().tobytes())
        enc.stdin.close()
        if enc.wait():
            raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", type=float, help="seconds, write one frame instead of the video")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 14))
    ap.add_argument("-o", "--out", type=Path)
    args = ap.parse_args()
    print(NOTICE)
    if args.still is not None:
        out = args.out or HERE/"prism.png"
        Image.fromarray(picture(Ride().frame(args.still))).save(out)
    else:
        out = args.out or HERE/"prism.mp4"
        render(out, args.workers)
    print(out)
