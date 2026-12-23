"""Metric site normalization, beat-aware timeline and collision-tested camera."""

import math

import numpy as np

SEASONS = ("spring", "summer", "autumn", "winter")
LIGHTS = ("morning", "day", "sunset", "dusk")


def rot(degrees):
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def xyz(site, x, y, z):
    return [*(site["R"] @ [x, y] + site["xy"]), z]


def validate(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_sites(data):
    validate(
        isinstance(data.get("seed", 1), int) and data.get("seed", 1) >= 0,
        "seed must be a nonnegative integer",
    )
    validate(
        isinstance(data.get("trees", 550), int) and data.get("trees", 550) >= 0,
        "trees must be a nonnegative integer",
    )
    sites = {}
    for s in data["sites"]:
        key = s["id"]
        validate(
            isinstance(key, str) and key and key not in sites,
            f"duplicate or missing id: {key}",
        )
        if "xy" not in s:
            lo, la = data["origin"]
            x, y = s["lonlat"]
            s["xy"] = [
                math.radians(x - lo) * 6378137 * math.cos(math.radians(la)),
                math.radians(y - la) * 6378137,
            ]
        s["R"] = rot(s.get("rotation", 0))
        if "parts" in s:
            s.setdefault("type", "parts")
            if s["type"] == "parts":
                bounds = np.array([p[1:] for p in s["parts"]], float)
                validate(
                    bounds.ndim == 2
                    and bounds.shape[1] == 6
                    and np.all(bounds[:, 3:] > 0),
                    f"{key}: invalid parts",
                )
                s["size"] = [
                    *np.max(2 * abs(bounds[:, :2]) + bounds[:, 3:5], axis=0),
                    max(bounds[:, 2] + bounds[:, 5]),
                ]
        t = s["type"]
        validate(
            t in ["library", "gate", "hall", "lab", "track", "lake", "parts", "facade"],
            f"{key}: unknown type {t}",
        )
        w, d, h = s["size"]
        validate(
            len(s["xy"]) == 2
            and min(w, d, h) > 0
            and np.isfinite([*s["xy"], w, d, h, *s["R"].flatten()]).all(),
            f"{key}: invalid location or dimensions",
        )
        if t == "gate":
            validate(w >= 8 and h >= 5, "gate needs width >= 8 and height >= 5 m")
        if t == "track":
            validate(d > w, "track needs depth > width")
        if t in ("hall", "lab", "library"):
            validate(
                min(w, d, h) >= 4,
                f"{key}: buildings need dimensions >= 4 m; use parts for smaller objects",
            )
        sites[key] = s
    validate(sites, "no buildings")
    for road in data.get("roads", []):
        points = np.asarray(road["path"], float)
        validate(
            points.ndim == 2
            and points.shape[1] == 2
            and len(points) > 1
            and np.isfinite(points).all()
            and np.all(np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.1)
            and road["width"] > 0,
            "invalid road",
        )
    return sites


def bounds(s):
    w, d, h = s["size"]
    if s["type"] == "gate":
        for sign in [-1, 1]:
            yield sign * w * 0.39, 0, 0, w * 0.22, d, h
        yield 0, 0, h * 0.66, w, d + 0.9, h * 0.34
    elif s["type"] == "parts":
        for p in s["parts"]:
            x, y, z, w, d, h = p[1:]
            yield x, y, z, w + 1.3, d + 1.3, h + min(2.9, h * 0.16) + 0.2
    elif s["type"] not in ("track", "lake"):
        yield 0, 0, 0, w + 2, d + 8, h + 1


def hits(path, sites, margin=0.6):
    """Closed segment vs expanded oriented boxes, including between-frame sweeps."""
    problems = []
    for s in sites.values():
        local = np.column_stack(((path[:, :2] - s["xy"]) @ s["R"], path[:, 2]))
        a = local[:-1]
        delta = np.diff(local, axis=0)
        safe = np.where(abs(delta) < 1e-10, 1e-10, delta)
        for x, y, z, w, d, h in bounds(s):
            center = np.array([x, y, z + h / 2])
            half = np.array([w, d, h]) / 2 + margin
            u = (center - half - a) / safe
            v = (center + half - a) / safe
            near = np.maximum(0, np.min([u, v], axis=0).max(axis=1))
            far = np.minimum(1, np.max([u, v], axis=0).min(axis=1))
            indices = np.where(near <= far)[0]
            if len(indices):
                problems.append((s["id"], int(indices[0]), z + h))
    return problems


def key_path(move, count):
    """Shape-preserving cubic interpolation for positional and look-at keys."""
    keys = np.asarray(move["keys"], float)
    validate(
        keys.ndim == 2
        and keys.shape[1] == 9
        and len(keys) >= 2
        and keys[0, 0] == 0
        and keys[-1, 0] == 1
        and np.all(np.diff(keys[:, 0]) > 0),
        "keys need [u, x,y,z, tx,ty,tz, fov,roll] from 0 to 1",
    )
    times = keys[:, 0]
    values = keys[:, 1:]
    loop = move.get("loop", False)
    if loop:
        validate(
            np.allclose(values[0], values[-1], atol=1e-7, rtol=0),
            "loop requires identical starting and ending poses",
        )
    u = np.linspace(0, 1, count, endpoint=not loop)
    if not move.get("smooth", True):
        return np.column_stack([np.interp(u, times, y) for y in values.T])
    delta = np.diff(times)
    velocity = np.diff(values, axis=0) / delta[:, None]
    slopes = np.zeros_like(values)
    # Limit the common tangent where two adjacent intervals change sign.
    for i in range(0 if loop else 1, len(values) - 1):
        left = velocity[i - 1]
        right = velocity[i]
        same = left * right > 0
        w1 = 2 * delta[i] + delta[i - 1]
        w2 = delta[i] + 2 * delta[i - 1]
        slopes[i, same] = (w1 + w2) / (w1 / left[same] + w2 / right[same])
    if loop:
        slopes[-1] = slopes[0]
    else:
        slopes[0], slopes[-1] = velocity[0], velocity[-1]
    ix = np.clip(np.searchsorted(times, u, side="right") - 1, 0, len(values) - 2)
    dt = delta[ix, None]
    f = (u - times[ix])[:, None] / dt
    return (
        values[ix]
        + f * f * (3 - 2 * f) * (values[ix + 1] - values[ix])
        + dt * f * (1 - f) * ((1 - f) * slopes[ix] - f * slopes[ix + 1])
    )


def pose(s, move, u, sites):
    # fov is measured across the shorter side of the frame.
    k = move["move"]
    v = 0.66 * u + 0.34 * u * u * (3 - 2 * u)
    w, d, h = s["size"]
    sign = move.get("side", 1)
    if k == "pass":
        validate(s["type"] == "gate", "pass requires a gate")
        y = w * (-1.32 + 2.28 * v)
        pos = xyz(
            s,
            sign * w * 0.055 * math.sin(2 * math.pi * v),
            y,
            h * (0.31 + 0.42 * (1 - v) ** 3 + 0.56 * v**5),
        )
        target = xyz(s, 0, y + max(23, w), h * (0.48 + 0.5 * v**4))
        if "toward" in move:
            dest = sites[move["toward"]]
            t = np.clip((v - 0.36) * 2, 0, 1)
            q = np.array([*dest["xy"], dest["size"][2] * 0.51])
            target = np.array(target) * (1 - t * t * (3 - 2 * t)) + q * t * t * (
                3 - 2 * t
            )
        fov = move.get("fov", 54)
        bank = sign * 2 * math.sin(2 * math.pi * v)
    elif k == "orbit":
        a, b = move.get("angles", [-34, 34])
        theta = math.radians(a + (b - a) * v)
        r = move.get("distance", max(w, d, h) * 0.97)
        flat = s["type"] in ("track", "lake")
        z1, z2 = move.get(
            "height", [r * 0.25, r * 0.86] if flat else [h * 0.33, h * 0.99]
        )
        pos = xyz(s, r * math.sin(theta), -r * math.cos(theta), z1 + (z2 - z1) * v)
        target = xyz(s, 0, 0, move.get("aim", h * 0.49))
        fov = move.get("fov", 46)
        bank = 2.4 * math.sin(math.pi * v) * np.sign(b - a)
    elif k == "rise":
        radius = max(
            np.linalg.norm(np.subtract(a["xy"], s["xy"])) + max(a["size"][:2]) * 0.5
            for a in sites.values()
        )
        radius = max(70, radius)
        angle = math.radians(move.get("angle", 0) + sign * (v - 0.35) * 31)
        r = max(d, w * 0.45, 20) + radius * (0.1 + 0.66 * v)
        z = max(12, h * 0.94) + radius * (0.01 + 0.77 * v)
        pos = xyz(s, r * math.sin(angle), -r * math.cos(angle), z)
        target = xyz(s, 0, 0, h * 0.64 * (1 - v))
        bank = -sign * 1.5 * math.sin(math.pi * v)
        fov = move.get("fov", 47)
    else:
        raise ValueError(f"unknown camera move {k}")
    return [*pos, *target, fov, bank]


def plan(data, sites, peaks=None):
    fps = data["fps"]
    n = round(data["duration"] * fps)
    w, h = data["size"]
    validate(
        isinstance(fps, int)
        and 1 <= fps <= 120
        and all(type(j) == int and j >= 64 and j % 2 == 0 for j in (w, h)),
        "invalid fps or size (even pixels >=64)",
    )
    moves = data.get("shots")
    if not moves:
        gate = next((s["id"] for s in sites.values() if s["type"] == "gate"), None)
        top = max(sites, key=lambda k: sites[k]["size"][2])
        moves = ([{"move": "pass", "at": gate}] if gate else []) + [
            {"move": "orbit", "at": top},
            {"move": "rise", "at": top},
        ]
    weights = np.array([m.get("weight", 1) for m in moves], float)
    validate(
        np.all(weights > 0) and n >= len(weights) * 2,
        "increase duration or check shot weights",
    )
    cuts = np.rint(n * np.cumsum(weights) / weights.sum()).astype(int)
    if peaks is not None:
        for j in range(len(cuts) - 1):
            window = min(
                0.28 * fps,
                0.3 * min(cuts[j] - (cuts[j - 1] if j else 0), cuts[j + 1] - cuts[j]),
            )
            candidates = [
                (power * (1 - abs(frame - cuts[j]) / (window + 1)), frame)
                for frame, power in peaks
                if abs(frame - cuts[j]) <= window
            ]
            if candidates:
                cuts[j] = max(candidates)[1]
    start = 0
    result = []
    for move, end in zip(moves, cuts):
        validate(end - start >= 2, "each shot needs at least 2 frames")
        validate(not move.get("loop") or move["move"] == "keys", "loop requires keys")
        s = None if move["move"] == "keys" else sites[move["at"]]
        if move["move"] == "keys":
            path = key_path(move, end - start)
        else:
            path = np.array(
                [pose(s, move, float(u), sites) for u in np.linspace(0, 1, end - start)]
            )
        swept = np.vstack((path, path[:1])) if move.get("loop") else path
        validate(
            np.isfinite(path).all()
            and path[:, 2].min() > 0.35
            and path[:, 6].min() > 5
            and path[:, 6].max() < 120,
            "invalid camera coordinates, height or field of view",
        )
        lift = 0.0
        for _ in range(len(sites) + 1):
            problems = hits(swept, sites)
            if not problems:
                break
            if move["move"] not in ("orbit", "rise") or move.get("lock"):
                key, i, _ = problems[0]
                raise ValueError(
                    f"shot {len(result) + 1}, frame {start + i + 1}: collision with {key}, change path"
                )
            up = max(p[2] for p in problems) + 1.5 - path[:, 2].min()
            path[:, 2] += up
            lift += up
        validate(not hits(swept, sites), "cannot clear camera path")
        validate(
            np.linalg.norm(path[:, :2] - path[:, 3:5], axis=1).min() > 0.02,
            "camera direction is vertical or degenerate",
        )
        season = move.get("season", data.get("season", "summer"))
        light = move.get("light", data.get("light", "morning"))
        validate(season in SEASONS and light in LIGHTS, "unknown season or light")
        result.append(
            dict(
                start=start,
                stop=int(end),
                season=season,
                light=light,
                lift=float(lift),
                move=move,
                path=path,
            )
        )
        start = int(end)
    return result


def basis(p):
    d = p[3:6] - p[:3]
    d = d / np.linalg.norm(d)
    x = np.cross(d, [0, 0, 1])
    x /= np.linalg.norm(x)
    y = np.cross(x, d)
    a = math.radians(p[7])
    return np.array(
        [x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a), -d]
    )
