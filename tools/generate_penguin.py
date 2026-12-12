"""Build a 4-part articulated, outward-CCW cartoon penguin rig (body, head, left/right flippers).

Local part origins (unscaled rig coordinates, Y-up, +Z facing viewer):
- penguin_body.glb: origin (0, 0, 0) at torso center; height y in [-0.90, +0.41]
- penguin_head.glb: origin (0, 0, 0) at neck pivot (attach at (0, +0.34, 0) on body)
- penguin_flipper_left.glb: origin (0, 0, 0) at penguin's anatomical left shoulder (+X side),
  attach at (+0.36, +0.28, +0.02), extending -0.66m along -Y.
- penguin_flipper_right.glb: origin (0, 0, 0) at penguin's anatomical right shoulder (-X side),
  attach at (-0.36, +0.28, +0.02), extending -0.66m along -Y.
"""

import json
import math
from pathlib import Path
import struct
import zlib


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "app/src/main/assets/SpatialML/banana"
LEGACY_OUTPUT = ASSET_DIR / "penguin.glb"
NECK_PIVOT = (0.0, 0.34, 0.0)
LEFT_SHOULDER_PIVOT = (0.36, 0.28, 0.02)   # Anatomical left (+X when facing +Z)
RIGHT_SHOULDER_PIVOT = (-0.36, 0.28, 0.02)  # Anatomical right (-X when facing +Z)


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def mix(a, b, t):
    return a + (b - a) * t


def smoothstep(edge0, edge1, x):
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vnorm(a):
    length = math.sqrt(vdot(a, a)) or 1.0
    return (a[0] / length, a[1] / length, a[2] / length)


def ensure_outward_ccw(vertices, normals, indices, start_index):
    """Flip any triangle whose geometric normal opposes its outward vertex normals."""
    for k in range(start_index, len(indices), 3):
        i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
        v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
        fn = vcross(vsub(v1, v0), vsub(v2, v0))
        vn = (
            normals[i0][0] + normals[i1][0] + normals[i2][0],
            normals[i0][1] + normals[i1][1] + normals[i2][1],
            normals[i0][2] + normals[i1][2] + normals[i2][2],
        )
        if vdot(fn, vn) < 0.0:
            indices[k + 1], indices[k + 2] = i2, i1


def body_radii(t):
    """Smooth chubby pear/egg silhouette (y in [-0.82, +0.90]) with slight neck tuck."""
    profile = (
        (0.00, 0.000, 0.000),
        (0.02, 0.210, 0.175),
        (0.08, 0.345, 0.285),
        (0.18, 0.425, 0.345),
        (0.32, 0.445, 0.365),
        (0.46, 0.425, 0.350),
        (0.60, 0.370, 0.310),
        (0.68, 0.340, 0.295),  # gentle neck waist for scarf
        (0.76, 0.352, 0.310),  # plump cheeks
        (0.86, 0.328, 0.295),
        (0.94, 0.235, 0.215),
        (0.985, 0.115, 0.105),
        (1.00, 0.000, 0.000),
    )
    for (t0, rx0, rz0), (t1, rx1, rz1) in zip(profile, profile[1:]):
        if t <= t1:
            u = smoothstep(t0, t1, t)
            return mix(rx0, rx1, u), mix(rz0, rz1, u)
    return 0.0, 0.0


def add_ellipsoid(
    vertices, normals, uvs, indices,
    center, radii, u_rect, v_rect,
    rings=24, segs=32, rot_x=0.0, rot_y=0.0, rot_z=0.0,
    taper_top=1.0, bend_x=0.0,
):
    cx, cy, cz = center
    rx, ry, rz = radii
    cxr, sxr = math.cos(rot_x), math.sin(rot_x)
    cyr, syr = math.cos(rot_y), math.sin(rot_y)
    czr, szr = math.cos(rot_z), math.sin(rot_z)
    base = len(vertices)
    idx_start = len(indices)

    def xform(px, py, pz):
        x1 = px * czr - py * szr
        y1 = px * szr + py * czr
        z1 = pz
        y2 = y1 * cxr - z1 * sxr
        z2 = y1 * sxr + z1 * cxr
        x3 = x1 * cyr + z2 * syr
        z3 = -x1 * syr + z2 * cyr
        return x3 + cx, y2 + cy, z3 + cz

    def xform_n(nx, ny, nz):
        x1 = nx * czr - ny * szr
        y1 = nx * szr + ny * czr
        z1 = nz
        y2 = y1 * cxr - z1 * sxr
        z2 = y1 * sxr + z1 * cxr
        x3 = x1 * cyr + z2 * syr
        z3 = -x1 * syr + z2 * cyr
        return vnorm((x3, y2, z3))

    for i in range(rings + 1):
        phi = math.pi * i / rings
        sp, cp = math.sin(phi), math.cos(phi)
        scale_t = mix(1.0, taper_top, 0.5 * (1.0 + cp))
        v = mix(v_rect[0], v_rect[1], i / rings)
        for j in range(segs + 1):
            theta = math.tau * j / segs - math.pi
            st, ct = math.sin(theta), math.cos(theta)
            u = mix(u_rect[0], u_rect[1], j / segs)
            lx = rx * scale_t * sp * st + bend_x * (1.0 - cp * cp)
            ly = ry * cp
            lz = rz * scale_t * sp * ct
            nx = sp * st / (rx * scale_t or 1.0)
            ny = cp / (ry or 1.0)
            nz = sp * ct / (rz * scale_t or 1.0)
            vertices.append(xform(lx, ly, lz))
            normals.append(xform_n(nx, ny, nz))
            uvs.append((u, v))

    for i in range(rings):
        for j in range(segs):
            a = base + i * (segs + 1) + j
            b = a + segs + 1
            if i > 0:
                indices.extend((a, a + 1, b))
            if i < rings - 1:
                indices.extend((a + 1, b + 1, b))

    ensure_outward_ccw(vertices, normals, indices, idx_start)


def add_torus(vertices, normals, uvs, indices, center, major_rx, major_rz, minor_r, u_rect, v_rect, rings=24, segs=48):
    cx, cy, cz = center
    base = len(vertices)
    idx_start = len(indices)
    for i in range(rings + 1):
        phi = math.tau * i / rings
        cp, sp = math.cos(phi), math.sin(phi)
        v = mix(v_rect[0], v_rect[1], i / rings)
        for j in range(segs + 1):
            theta = math.tau * j / segs - math.pi
            st, ct = math.sin(theta), math.cos(theta)
            u = mix(u_rect[0], u_rect[1], j / segs)
            rx_local = major_rx + minor_r * cp
            rz_local = major_rz + minor_r * cp
            px = cx + rx_local * st
            py = cy + minor_r * 0.88 * sp
            pz = cz + rz_local * ct
            nx, ny, nz = vnorm((cp * st, sp, cp * ct))
            vertices.append((px, py, pz))
            normals.append((nx, ny, nz))
            uvs.append((u, v))

    for i in range(rings):
        for j in range(segs):
            a = base + i * (segs + 1) + j
            b = a + segs + 1
            indices.extend((a, a + 1, b))
            indices.extend((a + 1, b + 1, b))

    ensure_outward_ccw(vertices, normals, indices, idx_start)


def add_beak(vertices, normals, uvs, indices, center, radii, u_rect, v_rect, droop=-0.018, rings=16, segs=24):
    cx, cy, cz = center
    rx, ry, rz = radii
    base = len(vertices)
    idx_start = len(indices)
    for i in range(rings + 1):
        s = i / rings
        profile = math.sqrt(max(0.0, 1.0 - s * s * 0.88)) * (1.0 - 0.12 * s)
        z = cz + rz * s
        y_off = cy + droop * s * s
        v = mix(v_rect[0], v_rect[1], s)
        for j in range(segs + 1):
            ang = math.tau * j / segs
            ca, sa = math.cos(ang), math.sin(ang)
            u = mix(u_rect[0], u_rect[1], j / segs)
            px = cx + rx * profile * ca
            py = y_off + ry * profile * sa
            nx, ny, nz = vnorm((ca * 0.65, sa * 0.65, 0.72))
            vertices.append((px, py, z))
            normals.append((nx, ny, nz))
            uvs.append((u, v))

    for i in range(rings):
        for j in range(segs):
            a = base + i * (segs + 1) + j
            b = a + segs + 1
            indices.extend((a, a + 1, b))
            if i < rings - 1:
                indices.extend((a + 1, b + 1, b))

    ensure_outward_ccw(vertices, normals, indices, idx_start)


def add_lathe_section(vertices, normals, uvs, indices, t_values, cap_bottom=None, cap_top=None, segs=64):
    """Build an outward-CCW revolution mesh from profile parameter samples t_values in [0, 1]."""
    ring_specs = []
    if cap_bottom is not None:
        ring_specs.append((cap_bottom[0], cap_bottom[1], 0.0, 0.0, -1.0))
    for t in t_values:
        y = mix(-0.82, 0.90, t)
        rx, rz = body_radii(t)
        ny_bias = 0.25 * (t - 0.5)
        ring_specs.append((t, y, rx, rz, ny_bias))
    if cap_top is not None:
        ring_specs.append((cap_top[0], cap_top[1], 0.0, 0.0, 1.0))

    base = len(vertices)
    idx_start = len(indices)
    for t, y, rx, rz, ny_bias in ring_specs:
        v = 1.0 - t
        for j in range(segs + 1):
            theta = math.tau * j / segs - math.pi
            st, ct = math.sin(theta), math.cos(theta)
            u = (j / segs) * 0.495
            x = rx * st
            z = rz * ct
            if rx == 0.0 and rz == 0.0:
                nx, ny, nz = (0.0, 1.0 if ny_bias > 0 else -1.0, 0.0)
            else:
                nx, ny, nz = vnorm((st, ny_bias, ct))
            vertices.append((x, y, z))
            normals.append((nx, ny, nz))
            uvs.append((u, v))

    rings = len(ring_specs) - 1
    for i in range(rings):
        r0_pole = ring_specs[i][2] == 0.0 and ring_specs[i][3] == 0.0
        r1_pole = ring_specs[i + 1][2] == 0.0 and ring_specs[i + 1][3] == 0.0
        for j in range(segs):
            a = base + i * (segs + 1) + j
            b = a + segs + 1
            if not r0_pole:
                indices.extend((a, a + 1, b))
            if not r1_pole:
                indices.extend((a + 1, b + 1, b))

    ensure_outward_ccw(vertices, normals, indices, idx_start)


def atlas_texture(size=1024):
    """Bake a crisp 1024x1024 RGB PNG UV atlas with studio lighting and zero bleed."""
    pixels = bytearray()
    for py in range(size):
        v = (py + 0.5) / size
        pixels.append(0)
        for px in range(size):
            u = (px + 0.5) / size

            if u < 0.5:
                theta = (u / 0.5) * math.tau - math.pi
                t = 1.0 - v
                st, ct = math.sin(theta), math.cos(theta)
                ny = (t - 0.45) * 1.35
                nx, ny, nz = vnorm((st, ny, ct))

                key = max(0.0, 0.26 * nx + 0.48 * ny + 0.84 * nz)
                fill = max(0.0, -0.55 * nx + 0.35 * ny + 0.35 * nz)
                rim = max(0.0, -0.60 * nx + 0.45 * ny - 0.66 * nz)
                ao = 0.78 + 0.22 * smoothstep(0.0, 0.18, t)
                light = ao * (0.64 + 0.30 * key + 0.10 * fill + 0.14 * rim)

                belly_width = 1.20 * math.sin(math.pi * clamp((t - 0.04) / 0.68, 0.0, 1.0)) ** 0.52
                belly_mask = 1.0 - smoothstep(belly_width - 0.06, belly_width + 0.03, abs(theta))
                belly_mask *= smoothstep(0.04, 0.09, t) * (1.0 - smoothstep(0.67, 0.72, t))

                lobe_l = math.hypot((theta + 0.34) / 0.52, (t - 0.785) / 0.11)
                lobe_r = math.hypot((theta - 0.34) / 0.52, (t - 0.785) / 0.11)
                face_mask = 1.0 - smoothstep(0.87, 0.99, min(lobe_l, lobe_r))
                bridge = math.hypot(theta / 0.40, (t - 0.725) / 0.09)
                face_mask = max(face_mask, 1.0 - smoothstep(0.86, 0.99, bridge))
                white_mask = max(belly_mask, face_mask)

                cheek_d = min(
                    math.hypot((theta + 0.59) / 0.17, (t - 0.73) / 0.044),
                    math.hypot((theta - 0.59) / 0.17, (t - 0.73) / 0.044),
                )
                blush = (1.0 - smoothstep(0.28, 1.0, cheek_d)) * 0.62

                navy = (28, 42, 72)
                snow = (248, 250, 255)
                pink = (255, 138, 168)
                r = mix(navy[0], mix(snow[0], pink[0], blush), white_mask) * light
                g = mix(navy[1], mix(snow[1], pink[1], blush), white_mask) * light
                b = mix(navy[2], mix(snow[2], pink[2], blush), white_mask) * light

            elif v < 0.5:
                if u < 0.75:
                    fu = (u - 0.5) / 0.25
                    fv = v / 0.5
                    shade = 0.74 + 0.26 * math.sin(math.pi * fv) * (0.75 + 0.25 * math.sin(math.pi * fu))
                    r, g, b = 33 * shade, 49 * shade, 82 * shade
                else:
                    su = (u - 0.75) / 0.25
                    sv = v / 0.5
                    stripe = 1.0 if (0.14 < sv < 0.22 or 0.78 < sv < 0.86) else 0.0
                    rib = 0.94 + 0.06 * math.sin(su * math.pi * 16.0)
                    shade = (0.80 + 0.24 * math.sin(math.pi * sv)) * rib
                    r = mix(228.0, 255.0, stripe) * shade
                    g = mix(68.0, 232.0, stripe) * shade
                    b = mix(62.0, 178.0, stripe) * shade

            elif u < 0.75:
                ou = (u - 0.5) / 0.25
                ov = (v - 0.5) / 0.5
                shade = 0.82 + 0.24 * (1.0 - 0.55 * ov) + 0.06 * math.sin(math.pi * ou)
                r, g, b = 255 * shade, 152 * shade, 26 * shade

            else:
                eu = (u - 0.75) / 0.25
                ev = (v - 0.5) / 0.5
                spot1 = math.hypot((eu - 0.58) / 0.11, (ev - 0.36) / 0.11)
                spot2 = math.hypot((eu - 0.40) / 0.055, (ev - 0.58) / 0.055)
                spec = max(1.0 - smoothstep(0.55, 1.0, spot1), 0.75 * (1.0 - smoothstep(0.5, 1.0, spot2)))
                r = mix(18.0, 255.0, spec)
                g = mix(22.0, 255.0, spec)
                b = mix(34.0, 255.0, spec)

            pixels.append(round(clamp(r, 0.0, 255.0)))
            pixels.append(round(clamp(g, 0.0, 255.0)))
            pixels.append(round(clamp(b, 0.0, 255.0)))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels, 9))
        + chunk(b"IEND", b"")
    )


def verify_and_write_glb(output_path: Path, node_name: str, vertices, normals, uvs, indices, texture_png: bytes, pivot=(0.0, 0.0, 0.0)):
    px, py, pz = pivot
    if px != 0.0 or py != 0.0 or pz != 0.0:
        vertices = [(x - px, y - py, z - pz) for x, y, z in vertices]

    inverted = 0
    for k in range(0, len(indices), 3):
        i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
        v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
        fn = vcross(vsub(v1, v0), vsub(v2, v0))
        vn = (
            normals[i0][0] + normals[i1][0] + normals[i2][0],
            normals[i0][1] + normals[i1][1] + normals[i2][1],
            normals[i0][2] + normals[i1][2] + normals[i2][2],
        )
        if vdot(fn, vn) < 0.0:
            inverted += 1
    assert inverted == 0, f"{output_path.name}: found {inverted} inverted triangles!"
    assert len(vertices) < 65535, f"{output_path.name}: too many vertices ({len(vertices)})"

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

    pos = add_vertices(vertices, "VEC3")
    pos_min = [min(axis) for axis in zip(*vertices)]
    pos_max = [max(axis) for axis in zip(*vertices)]
    pos["min"] = pos_min
    pos["max"] = pos_max
    add_vertices(normals, "VEC3")
    add_vertices(uvs, "VEC2")
    index_view = add_view(struct.pack(f"<{len(indices)}H", *indices), 34963)
    accessors.append({"bufferView": index_view, "componentType": 5123,
                      "count": len(indices), "type": "SCALAR"})
    texture_view = add_view(texture_png)

    doc = {
        "asset": {"version": "2.0", "generator": "BananaMR tools/generate_penguin.py"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": node_name, "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                    "indices": 3, "material": 0}]}],
        "materials": [{"name": "Cartoon Penguin Unlit", "extensions": {"KHR_materials_unlit": {}},
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}}],
        "images": [{"bufferView": texture_view, "mimeType": "image/png"}],
        "samplers": [{"wrapS": 33071, "wrapT": 33071, "minFilter": 9987, "magFilter": 9729}],
        "textures": [{"sampler": 0, "source": 0}],
        "buffers": [{"byteLength": len(binary)}], "bufferViews": views, "accessors": accessors,
    }
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    header = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary))
    output_path.write_bytes(
        header + struct.pack("<I4s", len(text), b"JSON") + text
        + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    )
    extents = [mx - mn for mn, mx in zip(pos_min, pos_max)]
    print(f"Wrote {output_path.name} ({output_path.stat().st_size / 1024:.1f} KB), verts={len(vertices)}, tris={len(indices) // 3}, inverted={inverted}")
    print(f"  Bounds min={[round(v, 3) for v in pos_min]}, max={[round(v, 3) for v in pos_max]}, size={[round(v, 3) for v in extents]}")


def build_body(texture_png: bytes):
    vertices, normals, uvs, indices = [], [], [], []

    # Torso from bottom t=0.00 (-0.82) up to neck waist t=0.70 (+0.384), capped smoothly inside scarf
    torso_ts = [i / 40.0 * 0.70 for i in range(41)]
    add_lathe_section(vertices, normals, uvs, indices, torso_ts, cap_top=(0.70, 0.39), segs=64)

    # Tail on -Z
    add_ellipsoid(
        vertices, normals, uvs, indices,
        center=(0.0, -0.60, -0.31),
        radii=(0.11, 0.08, 0.13),
        u_rect=(0.52, 0.73), v_rect=(0.02, 0.48),
        rings=14, segs=20, rot_x=0.35,
    )

    # Cozy coral-red neck scarf + draped front scarf end
    add_torus(
        vertices, normals, uvs, indices,
        center=(0.0, 0.34, 0.01),
        major_rx=0.345, major_rz=0.305, minor_r=0.068,
        u_rect=(0.76, 0.99), v_rect=(0.02, 0.48),
        rings=22, segs=48,
    )
    add_ellipsoid(
        vertices, normals, uvs, indices,
        center=(0.16, 0.17, 0.37),
        radii=(0.085, 0.19, 0.042),
        u_rect=(0.76, 0.99), v_rect=(0.02, 0.48),
        rings=16, segs=24, rot_z=0.14, rot_x=-0.12,
    )

    # Three-toed plump orange webbed feet resting at y=-0.90
    for foot_x in (-0.19, 0.19):
        for toe_dx, toe_yaw, toe_len in ((-0.065, -0.26, 0.18), (0.0, 0.0, 0.21), (0.065, 0.26, 0.18)):
            add_ellipsoid(
                vertices, normals, uvs, indices,
                center=(foot_x + toe_dx, -0.835, 0.15),
                radii=(0.055, 0.065, toe_len),
                u_rect=(0.52, 0.73), v_rect=(0.52, 0.98),
                rings=14, segs=18, rot_y=toe_yaw,
            )

    verify_and_write_glb(ASSET_DIR / "penguin_body.glb", "PenguinBody", vertices, normals, uvs, indices, texture_png)


def build_head(texture_png: bytes):
    vertices, normals, uvs, indices = [], [], [], []

    # Head from neck socket t=0.65 (y=0.298, inside scarf) up to crown t=1.00 (y=0.90), capped underneath
    head_ts = [0.65 + (i / 24.0) * 0.35 for i in range(25)]
    add_lathe_section(vertices, normals, uvs, indices, head_ts, cap_bottom=(0.65, 0.28), segs=64)

    # Two-part smiling cartoon orange beak on +Z
    add_beak(
        vertices, normals, uvs, indices,
        center=(0.0, 0.495, 0.275),
        radii=(0.092, 0.048, 0.185),
        u_rect=(0.52, 0.73), v_rect=(0.52, 0.98),
        droop=-0.020,
    )
    add_beak(
        vertices, normals, uvs, indices,
        center=(0.0, 0.455, 0.270),
        radii=(0.072, 0.032, 0.145),
        u_rect=(0.52, 0.73), v_rect=(0.52, 0.98),
        droop=-0.008,
    )

    # Glossy cartoon eyes on +Z face mask
    for eye_x in (-0.130, 0.130):
        add_ellipsoid(
            vertices, normals, uvs, indices,
            center=(eye_x, 0.605, 0.285),
            radii=(0.050, 0.058, 0.038),
            u_rect=(0.76, 0.99), v_rect=(0.52, 0.98),
            rings=16, segs=22,
        )

    # Crown feather tufts on top of head
    add_ellipsoid(
        vertices, normals, uvs, indices,
        center=(-0.03, 0.91, -0.01),
        radii=(0.032, 0.065, 0.035),
        u_rect=(0.52, 0.73), v_rect=(0.02, 0.48),
        rings=10, segs=16, rot_z=0.30,
    )
    add_ellipsoid(
        vertices, normals, uvs, indices,
        center=(0.03, 0.90, 0.02),
        radii=(0.028, 0.055, 0.032),
        u_rect=(0.52, 0.73), v_rect=(0.02, 0.48),
        rings=10, segs=16, rot_z=-0.35,
    )

    verify_and_write_glb(
        ASSET_DIR / "penguin_head.glb", "PenguinHead",
        vertices, normals, uvs, indices, texture_png, pivot=NECK_PIVOT,
    )


def build_flipper(filename: str, node_name: str, sign_x: float, texture_png: bytes):
    """Build a flipper pivoted at shoulder origin (0,0,0), extending -0.66m along -Y."""
    vertices, normals, uvs, indices = [], [], [], []
    # Origin at shoulder joint (0,0,0); rounded shoulder cap extends slightly above y=+0.05
    # and flipper tip reaches y=-0.66 so shoulder-to-elbow+wrist rotations never detach from torso.
    add_ellipsoid(
        vertices, normals, uvs, indices,
        center=(sign_x * 0.04, -0.29, 0.0),
        radii=(0.105, 0.365, 0.16),
        u_rect=(0.52, 0.73), v_rect=(0.02, 0.48),
        rings=24, segs=28, rot_z=0.0, rot_x=0.06, taper_top=1.18, bend_x=sign_x * 0.03,
    )
    verify_and_write_glb(ASSET_DIR / filename, node_name, vertices, normals, uvs, indices, texture_png)


def build():
    texture_png = atlas_texture()
    build_body(texture_png)
    build_head(texture_png)
    build_flipper("penguin_flipper_left.glb", "PenguinFlipperLeft", sign_x=1.0, texture_png=texture_png)
    build_flipper("penguin_flipper_right.glb", "PenguinFlipperRight", sign_x=-1.0, texture_png=texture_png)
    if LEGACY_OUTPUT.exists():
        LEGACY_OUTPUT.unlink()
        print(f"Removed obsolete {LEGACY_OUTPUT.name}")


if __name__ == "__main__":
    build()
