"""Offscreen rasterizer. Depth shadows, reflected scenery and native portrait optics."""

import math
import os
from pathlib import Path

import moderngl as gl
import numpy as np
from flight import SEASONS, basis
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
VERT = """#version 330
uniform mat4 vp;
in vec3 position,face,tint;
in float mat;
in vec2 tex;
out vec3 world,normal,base;
flat out float kind;
out vec2 st;
void main(){
 world=position;normal=face;base=tint;kind=mat;st=tex;
 gl_Position=vp*vec4(position,1.);
}"""
TRI = """#version 330
out vec2 uv;
void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);}"""
SKY = """#version 330
uniform mat4 inv;
uniform vec3 eye;
out vec3 world,normal,base;
flat out float kind;
out vec2 st;
void main(){
 vec2 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 gl_Position=vec4(uv*2.-1.,.999999,1.);
 vec4 p=inv*vec4(gl_Position.xy,.5,1.);
 world=p.xyz/p.w;normal=vec3(1.);base=vec3(0.);kind=-1.;st=vec2(0.);
}"""
LIGHTS = {
    # sun vector, zenith, horizon, directional, sky fill, lamp, mist
    "morning": (
        (0.78, -0.46, 0.48),
        (0.20, 0.53, 0.78),
        (1.0, 0.87, 0.70),
        (1.07, 0.87, 0.66),
        (0.57, 0.63, 0.74),
        0.07,
        0.00235,
    ),
    "day": (
        (-0.46, -0.65, 0.93),
        (0.12, 0.47, 0.81),
        (0.89, 0.94, 0.99),
        (0.94, 0.91, 0.83),
        (0.52, 0.61, 0.73),
        0.01,
        0.00186,
    ),
    "sunset": (
        (-0.48, 0.94, 0.32),
        (0.25, 0.34, 0.59),
        (1.0, 0.68, 0.39),
        (1.48, 0.89, 0.43),
        (0.63, 0.53, 0.57),
        0.61,
        0.00287,
    ),
    "dusk": (
        (-0.64, -0.13, 0.34),
        (0.103, 0.173, 0.341),
        (0.98, 0.62, 0.53),
        (1.03, 0.56, 0.39),
        (0.41, 0.51, 0.69),
        1.0,
        0.00266,
    ),
}


def font(size, serif=True):
    folder = Path("/usr/share/fonts/opentype/noto")
    path = os.getenv("CAMPUS_FONT") or str(
        folder / ("NotoSerifCJK-Bold.ttc" if serif else "NotoSansCJK-Regular.ttc")
    )
    return ImageFont.truetype(
        path, max(6, int(size)), index=0 if os.getenv("CAMPUS_FONT") else 2
    )


def centered(draw, xy, text, size, fill, limit, tracking=0.1, serif=True):
    if not text:
        return
    f = font(size, serif)
    actual = sum(f.getlength(c) for c in text) + (len(text) - 1) * size * tracking
    if actual > limit:
        size *= limit / actual
        f = font(size, serif)
    x = (
        xy[0]
        - (sum(f.getlength(c) for c in text) + (len(text) - 1) * size * tracking) / 2
    )
    for c in text:
        draw.text((x, xy[1]), c, font=f, fill=fill, anchor="lm")
        x += f.getlength(c) + size * tracking


def sign_image(data):
    im = Image.new("L", (2048, 176))
    centered(ImageDraw.Draw(im), (1024, 81), data["name"], 142, 255, 1860, 0.48)
    return im


def sign_coords(points, s):
    w, d, h = s["size"]
    a = ((points[:, :2] - s["xy"]) @ s["R"])[:, 0] / (0.55 * w) + 0.5
    b = (points[:, 2] / h - 0.698) / 0.155
    return np.column_stack([a, 1 - b])


def wall_coords(points, s):
    x = ((points[:, :2] - s["xy"]) @ s["R"])[:, 0]
    return np.column_stack([x / s["size"][0] + 0.5, 1 - points[:, 2] / s["size"][2]])


def caption(w, h, data):
    im = Image.new("RGBA", (w, h))
    dr = ImageDraw.Draw(im)
    unit = min(w, h)
    y = h * 0.775
    for i in range(math.ceil(0.48 * h), h):
        dr.line(
            (0, i, w, i), fill=(9, 20, 32, int(162 * ((i / h - 0.48) / 0.52) ** 0.89))
        )
    fg = (255, 248, 219, 255)
    head = Image.new("RGBA", im.size)
    draw = ImageDraw.Draw(head)
    centered(draw, (w * 0.5, y), data["name"], 0.091 * unit, fg, w * 0.85, 0.165)
    centered(
        draw,
        (w * 0.5, y + 0.094 * unit),
        data.get("subtitle", ""),
        0.021 * unit,
        fg,
        w * 0.77,
        0.19,
        False,
    )
    Y = y - unit * 0.095
    for j in [-1, 1]:
        draw.line(
            (w * 0.5 + j * 0.024 * unit, Y, w * 0.5 + j * 0.11 * unit, Y),
            fill=fg,
            width=max(1, round(unit * 0.0016)),
        )
    draw.polygon(
        [
            (
                w * 0.5 + unit * 0.009 * math.cos(i * math.pi / 2),
                Y + unit * 0.009 * math.sin(i * math.pi / 2),
            )
            for i in range(4)
        ],
        fill=fg,
    )
    shade = Image.new("RGBA", im.size, (24, 13, 7, 0))
    shade.putalpha(head.getchannel("A").filter(ImageFilter.GaussianBlur(unit * 0.007)))
    return Image.alpha_composite(Image.alpha_composite(im, shade), head)


def near_plane(p):
    return float(min(6, max(0.22, (p[2] - 18) * 0.117)))


def projection(p, w, h):
    v = np.eye(4)
    v[:3, :3] = basis(p)
    v[:3, 3] = -v[:3, :3] @ p[:3]
    near, far = near_plane(p), 3500
    scale = min(w, h) / math.tan(math.radians(p[6] * 0.5))
    P = np.array(
        [
            [scale / w, 0, 0, 0],
            [0, scale / h, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0],
        ]
    )
    return P @ v


def mat(shader, name, matrix):
    if name in shader:
        shader[name].write(np.array(matrix.T, "f4").tobytes())


def uniform(shader, **kw):
    for k, v in kw.items():
        if k in shader:
            shader[k].value = v


def context():
    nvidia = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if Path("/dev/nvidia0").exists() and nvidia.exists():
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(nvidia))
    try:
        return gl.create_standalone_context(backend="egl", require=330)
    except Exception:
        return gl.create_standalone_context(require=330)


class Renderer:
    def __init__(self, data, sites, model, ss=1):
        self.ctx = c = context()
        self.device = c.info["GL_RENDERER"]
        print("GPU:", self.device, flush=True)
        w, h = self.w, self.h = data["size"]
        self.fps = data["fps"]
        self.center = model.center
        self.radius = model.radius
        self.water = any(s["type"] == "lake" for s in sites.values())
        self.titles = data.get("titles", True)
        self.total = round(data["duration"] * self.fps)
        facades = [key for key, s in sites.items() if s["type"] == "facade"]
        count = max(1, len(facades))
        cols = math.ceil(math.sqrt(count))
        side = min(1024, c.info["GL_MAX_TEXTURE_SIZE"] // cols, 8192 // cols)
        atlas = (
            Image.new("RGB", (side * cols, side * math.ceil(count / cols)))
            if facades
            else Image.new("RGB", (1, 1))
        )
        geom = []
        for name, group in model.groups.items():
            p = group.reshape(-1, 10)
            uv = np.zeros((len(p), 2), "f4")
            mask = p[:, 9] == 5
            if mask.any():
                uv[mask] = sign_coords(p[mask, :3], sites[name[5:]])
            wall = p[:, 9] == 15
            if wall.any():
                key = name[5:]
                j = facades.index(key)
                corner = ((j % cols) * side, (j // cols) * side)
                with Image.open(sites[key]["image"]) as im:
                    atlas.paste(
                        im.convert("RGB").resize(
                            (side, side), Image.Resampling.LANCZOS
                        ),
                        corner,
                    )
                uv[wall] = (
                    np.array(corner)
                    + 1
                    + wall_coords(p[wall, :3], sites[key]) * (side - 2)
                ) / atlas.size
            geom.append(np.column_stack((p, uv)))
        buf = c.buffer(np.concatenate(geom).tobytes())
        code = (HERE / "world.glsl").read_text()
        self.scene = c.program(vertex_shader=VERT, fragment_shader=code)
        self.back = c.program(vertex_shader=SKY, fragment_shader=code)
        self.post = c.program(
            vertex_shader=TRI, fragment_shader=(HERE / "post.glsl").read_text()
        )
        self.light = c.program(
            vertex_shader="#version 330\nuniform mat4 m;in vec3 position;void main(){gl_Position=m*vec4(position,1.);}",
            fragment_shader="#version 330\nvoid main(){}",
        )
        self.objects = c.vertex_array(
            self.scene,
            [(buf, "3f 3f 3f 1f 2f", "position", "face", "tint", "mat", "tex")],
        )
        self.sky = c.vertex_array(self.back, [])
        self.finish = c.vertex_array(self.post, [])
        self.casters = c.vertex_array(self.light, [(buf, "3f 36x", "position")])

        def texture(im):
            t = c.texture(im.size, len(im.getbands()), im.tobytes())
            t.build_mipmaps()
            t.repeat_x = t.repeat_y = False
            return t

        self.sign = texture(sign_image(data))
        self.title = texture(caption(w, h, data))
        self.facade = texture(atlas)
        self.facade_bytes = atlas.tobytes()
        self.shadow = c.depth_texture((4096, 4096))
        self.shadow.compare_func = "<="
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.map = c.framebuffer(depth_attachment=self.shadow)

        def target(size):
            a = c.texture(size, 4, dtype="f2")
            b = c.depth_texture(size)
            b.compare_func = ""
            a.repeat_x = a.repeat_y = b.repeat_x = b.repeat_y = False
            return c.framebuffer([a], b)

        self.main = target((round(w * ss), round(h * ss)))
        self.ref = target((w // 2, h // 2))
        self.out = c.framebuffer([c.renderbuffer((w, h))])
        self.light_id = None
        for shader in [self.scene, self.back]:
            uniform(shader, shadow=0, letters=1, reflection=2, facades=3)
        uniform(self.post, picture=0, depthmap=1, caption=2, aspect=w / h)

    def lighting(self, light):
        if self.light_id == light:
            return
        sun, sky, horizon, key, fill, night, mist = LIGHTS[light]
        z = np.array(sun) / np.linalg.norm(sun)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, :3] = np.array([x, y, -z]) / np.array([[1.1], [1.1], [3.0]]) / self.radius
        m[:3, 3] = -m[:3, :3] @ np.array([*self.center, 10])
        mat(self.light, "m", m)
        self.map.use()
        self.map.clear(depth=1)
        self.casters.render()
        for shader in [self.scene, self.back]:
            uniform(
                shader,
                sun=tuple(z),
                zenith=sky,
                horizon=horizon,
                key=key,
                fill=fill,
                night=night,
                mist=mist,
            )
            mat(shader, "lightvp", m)
        self.light_id = light

    def frame(self, shot, i):
        p = shot["path"][i - shot["start"]]
        VP = projection(p, self.w, self.h)
        c = self.ctx
        c.enable_only(gl.DEPTH_TEST)
        self.lighting(shot["light"])
        self.shadow.use(0)
        self.sign.use(1)
        self.facade.use(3)
        season = SEASONS.index(shot["season"])
        for mirror in [True, False] if self.water else [False]:
            matrix = VP.copy()
            eye = p[:3].copy()
            if mirror:
                matrix[:, 3] += 0.2 * VP[:, 2]
                matrix[:, 2] *= -1
                eye[2] = 0.2 - eye[2]
                self.sign.use(2)
                target = self.ref
            else:
                self.ref.color_attachments[0].use(2)
                target = self.main
            target.use()
            target.clear()
            for shader in [self.scene, self.back]:
                uniform(
                    shader,
                    eye=tuple(eye),
                    time=i / self.fps,
                    season=season,
                    mirror=mirror,
                )
            mat(self.back, "inv", np.linalg.inv(matrix))
            mat(self.scene, "vp", matrix)
            self.sky.render(vertices=3)
            self.objects.render()
        c.disable(gl.DEPTH_TEST)
        self.out.use()
        self.main.color_attachments[0].use(0)
        self.main.depth_attachment.use(1)
        self.title.use(2)
        t = i / self.fps
        fade = max(0, min(1, (i - self.total + 2.35 * self.fps) / (0.59 * self.fps)))
        uniform(
            self.post,
            clipNear=near_plane(p),
            season=season,
            time=t,
            overlay=self.titles and fade > 0,
            opacity=float(fade),
        )
        self.finish.render(vertices=3)
        return self.out.read(components=3, alignment=1)
