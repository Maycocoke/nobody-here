"""Build the opaque banana GLB using only the Python standard library."""

import json
import math
from pathlib import Path
import struct
import zlib


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "app/src/main/assets/SpatialML/banana/banana.glb"
PROFILE = (
    (0, 0), (.012, .041), (.045, .072), (.11, .119), (.23, .165),
    (.40, .191), (.57, .193), (.72, .170), (.82, .135), (.89, .092),
    (.93, .053), (.97, .048), (.991, .050), (1, 0),
)


def mix(a, b, amount):
    return a + (b - a) * amount


def smooth(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def radius(t):
    for i, ((a, ra), (b, rb)) in enumerate(zip(PROFILE, PROFILE[1:])):
        if t <= b:
            prev, following = PROFILE[max(0, i - 1)], PROFILE[min(len(PROFILE) - 1, i + 2)]
            m0 = (rb - prev[1]) / (b - prev[0])
            m1 = (following[1] - ra) / (following[0] - a)
            u = (t - a) / (b - a)
            return mix(ra, rb, smooth(u)) + u * (1 - u) * (b - a) * (m0 * (1 - u) - m1 * u)
    return 0


def position(t, angle):
    x = .50 * (2 * t - 1) ** 2 - .22 + .10 * t
    y = 1.80 * t - .90
    z = .09 * math.sin(math.pi * t) - .03 * t
    slope = (2 * (2 * t - 1) + .10) / 1.80
    r = radius(t) * (1 + .045 * math.cos(5 * angle + .3 * t))
    lateral = r * math.cos(angle) / math.hypot(1, slope)
    return x + lateral, y - slope * lateral, z + .94 * r * math.sin(angle)


def normal(t, angle):
    # Avoid evaluating the derivative at the two collapsed tip rings.
    t = min(.9995, max(.0005, t))
    a, b = position(t - .0002, angle), position(t + .0002, angle)
    c, d = position(t, angle - .001), position(t, angle + .001)
    x, y, z = (v - u for u, v in zip(a, b))
    i, j, k = (v - u for u, v in zip(c, d))
    nx, ny, nz = y * k - z * j, z * i - x * k, x * j - y * i
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / length, ny / length, nz / length


def peel_texture(width=256, height=512):
    pixels = bytearray()
    for y in range(height):
        t = (y + .5) / height
        pixels.append(0)  # PNG filter: none
        for x in range(width):
            angle = math.tau * (x + .5) / width
            nx, ny, nz = normal(t, angle)
            diffuse = max(0, -.56 * nx + .40 * ny + .72 * nz)
            rim = max(0, .83 * nx + .28 * ny - .45 * nz)
            light = .64 + .35 * diffuse + .11 * rim
            sheen = max(0, -.28 * nx + .24 * ny + .93 * nz) ** 20
            ridge = math.cos(5 * angle + .3 * t)
            green = smooth((t - .82) / .12) * .92
            dry = max(1 - smooth(t / .027), smooth((t - .976) / .019))
            seed = ((x * 73856093) ^ (y * 19349663)) & 0xffffffff
            seed = ((seed ^ (seed >> 13)) * 1274126177) & 0xffffffff
            speckle = -10 if seed % 157 < 2 else (seed % 7 - 3) * .5
            for gold, stalk, tip in zip((255, 205, 58), (118, 147, 48), (84, 55, 27)):
                base = mix(mix(gold, stalk, green), tip, dry)
                value = base * (light + .026 * ridge) + 25 * sheen + speckle
                pixels.append(round(min(255, max(0, value))))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(pixels, 9)) + chunk(b"IEND", b""))


def build():
    binary = bytearray()
    views = []
    accessors = []

    def add_view(data, target=None):
        while len(binary) % 4:
            binary.append(0)
        view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target:
            view["target"] = target
        binary.extend(data)
        views.append(view)
        return len(views) - 1

    def add_vertices(values, kind):
        data = b"".join(struct.pack("<" + "f" * len(value), *value) for value in values)
        accessors.append({"bufferView": add_view(data, 34962), "componentType": 5126,
                          "count": len(values), "type": kind})
        return accessors[-1]

    segments, rings = 36, 64
    vertices, normals, uv, indices = [], [], [], []
    for i in range(rings + 1):
        for j in range(segments + 1):
            t, u = i / rings, j / segments
            vertices.append(position(t, math.tau * u))
            normals.append(normal(t, math.tau * u))
            uv.append((u, t))
    for i in range(rings):
        for j in range(segments):
            a = i * (segments + 1) + j
            b = a + segments + 1
            if i > 0:
                indices.extend((a, b, a + 1))
            if i < rings - 1:
                indices.extend((a + 1, b, b + 1))
    pos = add_vertices(vertices, "VEC3")
    pos["min"] = [min(axis) for axis in zip(*vertices)]
    pos["max"] = [max(axis) for axis in zip(*vertices)]
    add_vertices(normals, "VEC3")
    add_vertices(uv, "VEC2")
    index_view = add_view(struct.pack(f"<{len(indices)}H", *indices), 34963)
    accessors.append({"bufferView": index_view, "componentType": 5123,
                      "count": len(indices), "type": "SCALAR"})
    texture_view = add_view(peel_texture())
    doc = {
        "asset": {"version": "2.0", "generator": "BananaMR tools/generate_banana.py"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Banana", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                    "indices": 3, "material": 0}]}],
        "materials": [{"name": "Peel with baked shading", "extensions": {"KHR_materials_unlit": {}},
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}}],
        "images": [{"bufferView": texture_view, "mimeType": "image/png"}],
        "samplers": [{"wrapS": 10497, "wrapT": 33071, "minFilter": 9987, "magFilter": 9729}],
        "textures": [{"sampler": 0, "source": 0}],
        "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": accessors,
    }
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    header = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary))
    OUTPUT.write_bytes(header + struct.pack("<I4s", len(text), b"JSON") + text +
                       struct.pack("<I4s", len(binary), b"BIN\0") + binary)


if __name__ == "__main__":
    build()
