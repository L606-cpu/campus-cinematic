"""Parametric architecture, landscaping and terrain. All coordinates in metres."""

import random
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin

import numpy as np
from flight import rot, validate

stone = "eadcc1"
trim = "fff0d6"
roof = "415968"
brass = "ba7e43"
dark = "394753"
glass = "568698"


@lru_cache(maxsize=512)
def rgb(color):
    if isinstance(color, tuple):
        return color
    return tuple(bytes.fromhex(color.lstrip("#")))


class Model:
    def __init__(self, seed):
        self.rand = random.Random(seed)
        self.groups = {}
        self.group("Ground")

    def group(self, name, xy=(0, 0), rotation=0):
        self.flush()
        self.name = name
        self.origin = xy
        self.R = rot(rotation)
        self.verts = []
        self.colors = []

    def flush(self):
        if not getattr(self, "verts", None):
            return
        p = np.array(self.verts, "f4").reshape(-1, 3, 3)
        p[:, :, :2] = p[:, :, :2] @ self.R.T + self.origin
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        lengths = np.linalg.norm(n, axis=1)
        n /= np.maximum(lengths, 1e-9)[:, None]
        c = np.array(self.colors, "f4")
        c[:, :3] /= 255
        arr = np.empty((len(p), 3, 10), "f4")
        arr[:, :, :3] = p
        arr[:, :, 3:6] = n[:, None, :]
        arr[:, :, 6:] = c[:, None, :]
        self.groups[self.name] = arr[lengths > 1.0e-7]
        self.verts = []
        self.colors = []

    def tri(self, a, b, c, color, tag=0):
        self.verts.extend((a, b, c))
        self.colors.append((*rgb(color), tag))

    def quad(self, a, b, c, d, color, tag=0):
        self.tri(a, b, c, color, tag)
        self.tri(a, c, d, color, tag)

    def box(self, x, y, z, w, d, h, col, tag=0, angle=0):
        # bottom center, angle in radians
        c, s = cos(angle), sin(angle)
        q = [
            (x + a * c - b * s, y + b * c + a * s, z)
            for a, b in (
                (-w / 2, -d / 2),
                (w / 2, -d / 2),
                (w / 2, d / 2),
                (-w / 2, d / 2),
            )
        ]
        r = [(a, b, z + h) for a, b, _ in q]
        self.quad(*r, col, tag)
        if h > 0:
            self.quad(*q[::-1], col, tag)
            for i in range(4):
                self.quad(q[i - 1], q[i], r[i], r[i - 1], col, tag)

    def cyl(self, x, y, z, r, h, col, tag=0, n=12, top=None):
        if top is None:
            top = r

        def ring(k, Z):
            return [
                (x + k * cos(i * 2 * pi / n), y + k * sin(i * 2 * pi / n), Z)
                for i in range(n)
            ]

        a, b = ring(r, z), ring(top, z + h)
        for i in range(n):
            self.quad(a[i - 1], a[i], b[i], b[i - 1], col, tag)
            if top:
                self.tri((x, y, z + h), b[i - 1], b[i], col, tag)

    def line(self, a, b, width, z, color, tag=0, h=0):
        x, y = a
        u, v = b
        self.box(
            (x + u) / 2,
            (y + v) / 2,
            z,
            hypot(u - x, v - y),
            width,
            h,
            color,
            tag,
            atan2(v - y, u - x),
        )

    def hipped(self, x, y, z, w, d, h):
        x0, x1 = x - w / 2, x + w / 2
        y0, y1 = y - d / 2, y + d / 2
        a, b, c, e = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
        p, q = (x - w * 0.31, y, z + h), (x + w * 0.31, y, z + h)
        self.quad(a, b, q, p, roof, 10)
        self.quad(c, e, p, q, roof, 10)
        self.tri(b, c, q, roof, 10)
        self.tri(e, a, p, roof, 10)
        self.box(x, y, z + h, w * 0.63, 0.24, 0.15, dark)
        self.box(x, y, z - 0.27, w, d, 0.29, roof)

    def gate(self, s):
        w, d, h = s["size"]
        modern = s.get("style") == "modern"
        c = s.get("tone", stone if modern else "a6523c")
        for sign in [-1, 1]:
            x = sign * 0.375 * w
            self.box(x, 0, 0.04, 0.175 * w, d * 0.8, h * 0.78, c, 0 if modern else 6)
            self.box(x, 0, 0.06, 0.2 * w, d, 0.62, dark)
            for j in range(-2, 3):
                self.box(
                    x + j * w * 0.03,
                    -d * 0.411,
                    0.68,
                    w * 0.017,
                    0.19,
                    h * 0.62,
                    stone if not modern else brass,
                )
            self.box(x, 0, h * 0.57, w * 0.205, d * 0.95, h * 0.11, stone)
            self.box(x, 0, h * 0.61, w * 0.222, d, h * 0.025, brass)
            self.box(sign * w * 0.347, 0, 0.08, w * 0.051, d * 0.93, h * 0.63, trim)
        self.box(0, 0, h * 0.66, w * 0.955, d, h * (0.34 if modern else 0.2), stone)
        self.box(0, 0, h * 0.669, w, d + 0.44, 0.23, brass)
        self.box(0, 0, h * 0.694, w * 0.558, d + 0.1, h * 0.164, "214454")
        # Sign surface has its own UVs, recovered from site-local coordinates.
        self.box(0, -d / 2 - 0.075, h * 0.698, w * 0.55, 0.01, h * 0.155, trim, 5)
        if modern:
            self.box(0, 0, h * 0.89, w * 1.03, d + 0.76, h * 0.11, roof)
            for i in range(-13, 14):
                self.box(
                    i * w * 0.035, -d / 2 - 0.12, h * 0.86, 0.13, 0.24, h * 0.096, brass
                )
        else:
            self.hipped(0, 0, h * 0.87, w * 1.045, d + 2, h * 0.13)

    def block(self, x, y, z, w, d, h, c, modern=False):
        if min(w, d, h) < 3:
            self.box(x, y, z, w, d, h, c)
            return
        floors = max(1, round(h / 3.85))
        floor = h / floors
        self.box(x, y, z, w, d, h, c, 0 if modern else 6)
        self.box(x, y, z, w + 0.26, d + 0.26, 0.65, dark)
        self.box(x, y, z + h - 0.47, w + 0.6, d + 0.6, 0.44, stone)
        # windows, lintels, sills, projecting ribs on each elevation
        for edge in range(4):
            a = edge * pi / 2
            width, depth = (w, d) if edge % 2 == 0 else (d, w)

            def pane(u, offset, base, W, D, H, color, tag=0):
                self.box(
                    x + u * cos(a) + (depth / 2 + offset) * sin(a),
                    y + u * sin(a) - (depth / 2 + offset) * cos(a),
                    z + base,
                    W,
                    D,
                    H,
                    color,
                    tag,
                    a,
                )

            spans = max(1, round(width / (2.9 if modern else 3.45)))
            step = width / spans
            for j in range(floors):
                height = floor * (0.79 if modern else 0.55)
                base = (j + (0.1 if modern else 0.26)) * floor
                pane(0, 0.08, base - 0.19, width + 0.24, 0.31, 0.17, stone)
                if not modern:
                    pane(0, 0.035, (j + 0.94) * floor, width, 0.17, 0.12, trim)
                for i in range(spans):
                    u = (i + 0.5) * step - width / 2
                    win = step * (0.958 if modern else 0.64)
                    if not modern:
                        pane(
                            u, 0.05, base - 0.09, win + 0.26, 0.23, height + 0.25, trim
                        )
                    pane(
                        u,
                        0.133,
                        base,
                        win,
                        0.12,
                        height,
                        self.rand.choice([glass, "497383", "86a7ae", "598394"]),
                        1,
                    )
                    pane(u, 0.205, base, 0.075, 0.063, height, dark)
                    if j < 2:
                        pane(u, 0.20, base + height * 0.67, win, 0.065, 0.074, dark)
            if modern:
                for i in range(spans + 1):
                    pane(
                        i * step - width / 2,
                        0.25,
                        0.14,
                        0.19,
                        0.64,
                        h - 0.16,
                        trim if i % 4 == 0 else brass,
                    )
        if modern:
            self.box(x, y, z + h, w + 0.96, d + 0.96, 0.34, stone)
            self.box(x, y, z + h + 0.32, w - 0.57, d - 0.57, 0.05, "76858b")
            for j in (-1, 1):
                self.box(
                    x + w * 0.33 * j, y, z + h + 0.39, w * 0.17, d * 0.26, 0.56, dark
                )
        else:
            self.hipped(x, y, z + h, w + 1.2, d + 1.2, min(2.9, h * 0.16))

    def building(self, s):
        w, d, h = s["size"]
        c = s.get("tone", "c47758")
        kind = s["type"]
        if kind == "facade":
            # Local -Y is the front. Keep facade artwork on a separate face.
            self.box(0, 0, 0, w, d, h, c, 6)
            self.box(0, 0, h - 0.18, w + 0.4, d + 0.4, 0.2, trim)
            self.quad(
                (-w / 2, -d / 2 - 0.04, 0),
                (w / 2, -d / 2 - 0.04, 0),
                (w / 2, -d / 2 - 0.04, h),
                (-w / 2, -d / 2 - 0.04, h),
                "ffffff",
                15,
            )
            return
        if kind == "parts":
            for _, x, y, z, a, b, e in s["parts"]:
                self.block(x, y, z, a, b, e, c, s.get("style") == "modern")
            return
        if kind != "library":
            self.block(
                0, 0, 0, w, d, h - 0.98 if kind == "lab" else h * 0.87, c, kind == "lab"
            )
            if kind == "lab" and w >= 21 and h > 8:
                for k in (-1, 1):
                    self.box(
                        k * w * 0.172, -d / 2 - 0.67, 0.03, 0.76, 1.58, h * 0.98, stone
                    )
                    self.box(
                        k * w * 0.165, -d / 2 - 1.5, 0.03, 0.14, 0.12, h * 0.97, brass
                    )
                self.box(0, -d * 0.5 - 0.65, h * 0.91, w * 0.36, 1.64, h * 0.085, stone)
                for i in range(-4, 5):
                    self.box(
                        i * w * 0.031,
                        -d / 2 - 0.67,
                        h * 0.19,
                        0.26,
                        0.79,
                        h * 0.72,
                        brass,
                    )
                self.box(0, -d / 2 - 1.6, h * 0.18, w * 0.371, 3.76, 0.48, stone)
                for i in range(3):
                    self.box(
                        0,
                        -d * 0.5 - 1.1 - i * 0.84,
                        0.065,
                        w * 0.42,
                        1.21,
                        0.68 - i * 0.21,
                        stone,
                    )
            else:
                self.box(0, -d / 2 - 0.9, 3.2, min(12, w * 0.6), 2.6, 0.38, stone)
            self.box(0, -d / 2 - 0.28, 0.1, min(8, w * 0.6), 0.35, 3.1, dark, 1)
            return
        self.block(0, 0, 0, w, d * 0.79, h * 0.44, c)
        tw = min(w * 0.24, d * 0.76, h * 0.39)
        self.box(0, -0.05 * d, 0, tw, tw, h * 0.82, c, 6)
        for i in [-1, 1]:
            for j in [-1, 1]:
                self.box(
                    i * tw * 0.465,
                    j * tw * 0.465 - 0.05 * d,
                    0,
                    tw * 0.103,
                    tw * 0.103,
                    0.82 * h,
                    stone,
                )
        for v in [0.52, 0.79, 0.815]:
            self.box(0, -0.05 * d, h * v, tw * 1.12, tw * 1.12, 0.48, trim)
        self.hipped(0, -0.05 * d, h * 0.84, tw * 1.21, tw * 1.21, h * 0.126)
        self.cyl(0, -0.05 * d, h * 0.96, 0.38, h * 0.04, brass, top=0.05)
        # Four clock faces, using an orthonormal vertical plane.
        for k in range(4):
            a = k * pi / 2

            def face(X, Y, D):
                return (
                    X * cos(a) + (tw / 2 + D) * sin(a),
                    -0.05 * d + X * sin(a) - (tw / 2 + D) * cos(a),
                    h * 0.661 + Y,
                )

            r = min(0.106 * h, tw * 0.353)
            for j, col in enumerate([brass, dark, trim]):
                rad = r * (1 - 0.1 * j)

                def point(t):
                    return face(rad * cos(t), rad * sin(t), 0.13 + j * 0.05)

                for i in range(48):
                    self.tri(
                        face(0, 0, 0.13 + j * 0.05),
                        point(i * pi / 24),
                        point((i + 1) * pi / 24),
                        col,
                        4 if j == 2 else 0,
                    )
            for i in range(14):
                t = (i if i < 12 else (2 if i == 12 else 5)) * pi / 6

                def point2(R, A):
                    return face(
                        r * R * cos(t) - A * sin(t), r * R * sin(t) + A * cos(t), 0.27
                    )

                lo, hi = (0.61, 0.75) if i < 12 else (0, 0.55 if i == 12 else 0.37)
                self.quad(
                    point2(lo, -0.085),
                    point2(hi, -0.085),
                    point2(hi, 0.085),
                    point2(lo, 0.085),
                    dark,
                )
        self.box(0, -d * 0.432, 0, tw * 1.49, 1.4, h * 0.33, dark, 1)
        for j in range(6):
            x = (j - 2.5) * tw * 0.245
            self.cyl(x, -d * 0.512, 0, 0.49, h * 0.34, trim, top=0.4)
            self.cyl(x, -d * 0.512, h * 0.32, 0.65, 0.6, stone)
        self.box(0, -d * 0.49, h * 0.334, tw * 1.54, d * 0.155, 0.97, trim)
        for j in range(4):
            self.box(
                0, -d * 0.561 - j * 0.39, 0.06, tw * 1.6, 0.82, 0.87 - 0.2 * j, stone
            )

    def field(self, s):
        w, d, _ = s["size"]
        r = w * 0.48
        a = (d - w) / 2

        def ring(R):
            return [
                (cos(i * pi / 48) * R, sin(i * pi / 48) * R + q, 0.13)
                for q, j in [(a, 0), (-a, 48)]
                for i in range(j, j + 49)
            ]

        def stripe(R, r, col):
            outer, inner = ring(R), ring(r)
            for i in range(len(outer)):
                self.quad(outer[i - 1], outer[i], inner[i], inner[i - 1], col)

        lane = r * 0.032
        for j in range(8):
            stripe(r - lane * j, r - lane * j - 0.14, trim)
            stripe(r - lane * j - 0.14, r - lane * (j + 1), "c75743")
        points = ring(r - 8 * lane)
        for i, p in enumerate(points):
            self.tri((0, 0, 0.13), points[i - 1], p, "6aa55f")
        ww, hh = r * 1.14, a * 2 + 0.61 * r
        for i in range(12):
            self.box(
                0,
                hh * ((i + 0.5) / 12 - 0.5),
                0.15,
                ww,
                hh / 12,
                0,
                "65a567" if i % 2 else "72ac6a",
                7,
            )
        for sign in (-1, 1):
            self.box(ww * 0.5 * sign, 0, 0.18, 0.16, hh, 0, trim)
            self.box(0, hh * 0.5 * sign, 0.18, ww, 0.16, 0, trim)
            self.box(0, hh * 0.36 * sign, 0.18, ww * 0.58, 0.16, 0, trim)
            for x in (-1, 1):
                self.box(
                    ww * 0.29 * x, hh * 0.43 * sign, 0.18, 0.16, hh * 0.14, 0, trim
                )
                self.box(3.65 * x, hh * 0.5 * sign, 0.19, 0.15, 0.16, 2.4, trim)
            self.box(0, hh * 0.5 * sign, 2.57, 7.4, 0.16, 0.15, trim)
        self.box(0, 0, 0.18, ww, 0.17, 0, trim)
        for i in range(40):

            def pt(j):
                return (ww * 0.164 * cos(j * pi / 20), ww * 0.164 * sin(j * pi / 20))

            self.line(pt(i), pt(i + 1), 0.18, 0.18, trim)

    def lake(self, s):
        w, d, _ = s["size"]
        for j, c in enumerate(["c5be9b", "429696"]):

            def p(i):
                t = i * pi / 60
                k = 0.47 + 0.026 * sin(6 * t) + 0.031 * cos(3 * t) - 0.02 * j
                return (cos(t) * w * k, sin(t) * d * k, 0.07 + 0.03 * j)

            for i in range(120):
                self.tri((0, 0, 0.07 + 0.03 * j), p(i), p(i + 1), c, 3 * j)
        for i in range(18):
            self.box(
                w * (-0.44 + i * 0.01), d * 0.073, 0.12, w * 0.0098, 3, 0.44, "ba8953"
            )
        for i in [-1, 1]:
            self.box(-w * 0.355, d * 0.073 + 1.46 * i, 0.56, w * 0.18, 0.1, 0.65, dark)

    def tree(self, x, y, h, far=False):
        rng = self.rand
        self.cyl(x, y, 0.05, h * 0.032, h * 0.68, "624639", n=6, top=0.065)
        # Irregular lobes, bright tops and darker inner foliage.
        count = 1 if far else 5
        for k in range(count):
            a = k * 1.57 + rng.random() * 0.5
            rad = (0.198 if k else 0) * h
            X, Y = x + rad * cos(a), y + rad * sin(a)
            Z = (rng.uniform(0.52, 0.75) if k else 0.79) * h
            width = rng.uniform(0.168, 0.245) * h * (1.43 if far else 1)
            H = width * rng.uniform(0.97, 1.51)
            c = rng.choice(["427747", "659847", "87ad4e", "537f3d", "669351", "619854"])
            prev = None
            for m in range(4 if not far else 3):
                theta = pi * (0.17 + 0.67 * m / (3 if not far else 2))
                r = width * sin(theta)
                ring = []
                for i in range(7):
                    angle = i * pi * 2 / 7 + a + m * 0.31
                    rr = r * rng.uniform(0.86, 1.21)
                    ring.append(
                        (
                            X + rr * cos(angle),
                            Y + rr * sin(angle),
                            Z - H * cos(theta) + 0.16 * H * rng.random(),
                        )
                    )
                for i in range(7):
                    if prev:
                        self.quad(prev[i - 1], prev[i], ring[i], ring[i - 1], c, 2)
                    else:
                        self.tri((X, Y, Z - H), ring[i], ring[i - 1], c, 2)
                prev = ring
            for i in range(7):
                self.tri((X, Y, Z + H), prev[i - 1], prev[i], c, 2)

    def lamp(self, x, y):
        self.cyl(x, y, 0, 0.13, 4.4, dark, n=8, top=0.075)
        self.cyl(x, y, 4.42, 0.32, 0.57, "ffe9ae", 4, n=8, top=0.45)
        self.cyl(x, y, 4.98, 0.51, 0.27, dark, n=8, top=0.06)

    def road(self, road):
        w = road["width"]
        pts = np.array(road["path"], float)
        for a, b in zip(pts, pts[1:]):
            L = np.linalg.norm(b - a)
            validate(L > 0.1 and w > 0, "invalid road")
            fwd = (b - a) / L
            side = np.array([fwd[1], -fwd[0]])
            avenue = road.get("avenue")
            self.line(a, b, w + 3, 0.034, stone, 8)
            self.line(
                a, b, w, 0.06, "c5b89e" if avenue else "858889", 8 if avenue else 9
            )
            for sign in [-1, 1]:
                e = sign * side * (w * 0.5 - 0.34)
                self.line(a + e, b + e, 0.144, 0.088, "fbebc7")
                if avenue:
                    for i in np.arange(3, L, 11.5):
                        p = a + fwd * i + sign * side * (w * 0.5 + 1.0)
                        if self.available(*p, 1.0):
                            self.lamp(*p)
                            self.box(*p, 0, 1, 1, 0.45, stone)
                        u = a + fwd * (i + 4) + sign * side * (w * 0.5 + 4)
                        if self.available(*u, 2.6):
                            self.tree(*u, self.rand.uniform(7, 11))
                            for j in [-1, 1]:
                                e = u + fwd * 2.1 * j
                                if self.available(*e, 1):
                                    self.box(
                                        *e,
                                        0.08,
                                        3.0,
                                        1.5,
                                        0.64,
                                        "597933",
                                        2,
                                        atan2(fwd[1], fwd[0]),
                                    )
            if not avenue and w > 7:
                for i in np.arange(0, L - 3, 6):
                    self.line(a + i * fwd, a + (i + 3) * fwd, 0.17, 0.093, "f4dfb1")
            if avenue:
                for i in np.arange(2, L, 3):
                    p = a + i * fwd
                    self.line(
                        p - side * w * 0.5, p + side * w * 0.5, 0.055, 0.079, "a1907f"
                    )

    def available(self, x, y, r):
        for cx, cy, ca, sa, w, d in self.protected:
            dx = x - cx
            dy = y - cy
            if abs(ca * dx + sa * dy) < w + r and abs(ca * dy - sa * dx) < d + r:
                return False
        return True


def build(data, sites, shots):
    m = Model(data.get("seed", 1))
    positions = np.array([s["xy"] for s in sites.values()])
    center = (positions.max(0) + positions.min(0)) * 0.5
    radius = max(120, np.linalg.norm(positions - center, axis=1).max() + 68)
    m.center = center
    m.radius = radius
    m.box(*center, 0, 5500, 5500, 0, "8fab68", 7)
    m.protected = []
    for s in sites.values():
        w, d, h = s["size"]
        m.protected.append((*s["xy"], *s["R"][:, 0], w * 0.5 + 1.4, d * 0.5 + 1.4))
    for shot in shots:
        for x, y, z in shot["path"][:: max(1, data["fps"] // 8), :3]:
            if z < 21:
                m.protected.append((x, y, 1, 0, 2.7, 2.7))
    m.group("Avenues")
    roads = data.get("roads", [])
    for road in roads:
        m.road(road)
    for road in roads:
        pts = np.array(road["path"], float)
        for a, b in zip(pts, pts[1:]):
            delta = b - a
            L = np.linalg.norm(delta)
            m.protected.append(
                (*(0.5 * (a + b)), *(delta / L), L * 0.5, road["width"] * 0.5 + 1.8)
            )
    for key, s in sites.items():
        m.group("Site." + key, s["xy"], s.get("rotation", 0))
        typ = s["type"]
        w, d, h = s["size"]
        if typ not in ["track", "lake", "gate", "parts"]:
            m.box(0, 0, 0.024, w + 6, d + 7, 0, "d7cdb3", 8)
        if typ == "gate":
            m.gate(s)
        elif typ == "track":
            m.field(s)
        elif typ == "lake":
            m.lake(s)
        else:
            m.building(s)
    rng = m.rand
    m.group("Gardens")
    for i in range(data.get("trees", 550)):
        x, y = center + np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)]) * radius
        h = rng.uniform(4, 12)
        if m.available(x, y, h * 0.36):
            m.tree(x, y, h, far=i % 3 != 0)
    m.group("Horizon")
    if data.get("surroundings", True):
        for i in range(520):
            angle = rng.random() * 2 * pi
            x, y = center + rng.uniform(1.16, 1.88) * radius * np.array(
                [cos(angle), sin(angle)]
            )
            if not m.available(x, y, 10):
                continue
            if i % 4 == 0:
                height = rng.uniform(9, 45)
                m.box(
                    x,
                    y,
                    0,
                    rng.uniform(11, 25),
                    rng.uniform(10, 23),
                    height,
                    rng.choice(["c9bfb2", "9ab4b9", "f0dcc5", "c3d1d3"]),
                    12,
                )
            else:
                m.tree(x, y, rng.uniform(10, 21), True)
        # Concentric ridge strips stay outside the campus even for small sites.
        for layer in range(3):
            previous = None
            phase = rng.uniform(-4, 4)
            for j in range(7):
                ring = []
                for i in range(256):
                    a = i * 2 * pi / 256
                    wave = (
                        0.50
                        + 0.18 * sin(4 * a + phase)
                        + 0.103 * cos(8 * a - phase)
                        + 0.062 * sin(17 * a)
                        + 0.022 * sin(55 * a + phase)
                    )
                    rad = (
                        radius * 1.64
                        + layer * 228
                        + j * 65
                        + 32 * sin(8 * a + phase)
                        + rng.uniform(-12, 12)
                    )
                    height = (
                        wave * (85 + layer * 68 + radius * 0.12) * sin(pi * j / 6)
                        + rng.uniform(-5, 5)
                        - 6
                    )
                    ring.append(
                        (center[0] + rad * cos(a), center[1] + rad * sin(a), height)
                    )
                if previous:
                    for i in range(len(ring)):
                        m.quad(
                            previous[i - 1],
                            ring[i - 1],
                            ring[i],
                            previous[i],
                            "497b78",
                            14,
                        )
                previous = ring
    m.flush()
    return m
