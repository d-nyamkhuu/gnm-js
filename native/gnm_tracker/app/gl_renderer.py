"""
Shared ModernGL OpenGL 3.3 PBR Avatar Renderer.

Works both inside Qt `QOpenGLWidget` (using `ctx.detect_framebuffer()`) AND in
standalone headless contexts (`moderngl.create_standalone_context()`) for
automated visual verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import moderngl
import numpy as np

from .glb_avatar import GlbAvatar, GltfMaterial, GltfPrimitive, OpenXRAvatarDriver
from .gnm_head_mesh import GnmHeadMeshDriver
from .math3d import mat4_look_at, mat4_perspective

_BG_VERT = """
#version 330 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.9999, 1.0);
}
"""

_BG_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
void main() {
    vec2 p = v_uv - vec2(0.5, 0.54);
    float d = length(p * vec2(1.15, 1.0));
    vec3 center = vec3(0.115, 0.135, 0.185);
    vec3 edge   = vec3(0.035, 0.040, 0.058);
    vec3 col = mix(center, edge, smoothstep(0.0, 0.85, d));
    fragColor = vec4(col, 1.0);
}
"""

_PBR_VERT = """
#version 330 core
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_vp;
uniform mat3 u_nrm_mat;

out vec3 v_world_pos;
out vec3 v_world_nrm;
out vec3 v_col;
out vec2 v_uv;

void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_nrm = normalize(u_nrm_mat * in_nrm);
    v_col = in_col;
    v_uv = in_uv;
    gl_Position = u_vp * wp;
}
"""

_PBR_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_nrm;
in vec3 v_col;
in vec2 v_uv;

uniform vec3 u_cam_pos;
uniform vec4 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform vec3 u_emissive;
uniform int u_use_tex;
uniform int u_uv_is_material;  // uv: (roughness, 0), (1 + across, along) for fur, (-1.2 - x, y) for old skin; see gnm_head_santa.py
uniform int u_double_sided;
uniform sampler2D u_tex;

out vec4 fragColor;

const float PI = 3.14159265359;

float distGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

float geomSchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geomSmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geomSchlickGGX(max(dot(N, V), 0.0), roughness) *
           geomSchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 evalLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NDF = distGGX(N, H, roughness);
    float G = geomSmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * NdotL;
}

vec3 acesToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

float strands(vec2 p) {
    p.x += 0.0016 * sin(p.y * 170.0) + 0.0012 * noise(p * vec2(140.0, 60.0));
    return 0.60 * noise(p * vec2(900.0, 38.0)) + 0.40 * noise(p * vec2(2100.0, 70.0) + 17.0);
}

float crease(float d, float width) {
    return exp(-d * d / (width * width));
}

// Height of old skin in metres, at rest position p on the GNM face: wrinkles, bags and pores
float skinHeight(vec2 p) {
    vec2 q = p + 0.0022 * (vec2(noise(p * 85.0), noise(p * 85.0 + 40.0)) - 0.5);
    float ax = abs(q.x), h = 0.0;
    float brow = 1.0 - smoothstep(0.030, 0.056, ax);
    for (int i = 0; i < 4; i++) {
        float line = 0.3365 + 0.0068 * float(i) + 0.0025 * cos(q.x * 62.0) - 6.0 * q.x * q.x;
        h -= 0.00050 * brow * (0.35 + 0.9 * noise(vec2(q.x * 70.0, float(i) * 7.3))) * crease(q.y - line, 0.0011);
    }
    // Frown lines, crow's feet, bags under the eyes, laugh lines
    h -= 0.00016 * crease(ax - 0.0058, 0.0012) * smoothstep(0.309, 0.315, q.y) * (1.0 - smoothstep(0.325, 0.333, q.y));
    vec2 c = vec2(ax - 0.0465, q.y - 0.3005);
    float r = length(c), a = atan(c.y, max(c.x, 1e-5));
    float rays = pow(0.5 + 0.5 * cos(a * 11.0 + 0.6), 5.0) * smoothstep(-0.95, -0.6, a) * (1.0 - smoothstep(0.55, 0.9, a));
    h -= 0.00042 * rays * step(0.0, c.x) * smoothstep(0.004, 0.008, r) * (1.0 - smoothstep(0.013, 0.024, r));
    vec2 e = vec2((ax - 0.0315) / 1.45, q.y - 0.3035);
    float d = length(e), under = smoothstep(0.35, 0.85, -e.y / max(d, 1e-5));
    h -= under * (0.00034 * crease(d - 0.0118, 0.0009) + 0.00055 * crease(d - 0.0172, 0.0016) + 0.00020 * crease(d - 0.0215, 0.0010));
    float t = clamp((0.264 - q.y) / 0.030, 0.0, 1.0);
    h -= 0.00090 * crease(ax - 0.0200 - 0.0175 * pow(t, 0.8), 0.0023) * smoothstep(0.0, 0.15, t) * (1.0 - smoothstep(0.85, 1.0, t));
    // Fine lines and pores
    h += 0.00007 * noise(p * vec2(420.0, 900.0)) + 0.00005 * noise(p * 1500.0) + 0.00009 * noise(p * 230.0);
    return h;
}

void main() {
    vec3 N = normalize(v_world_nrm);
    if (u_double_sided == 1 && !gl_FrontFacing) {
        N = -N;
    }
    vec3 V = normalize(u_cam_pos - v_world_pos);

    vec3 albedo = u_base_color.rgb * v_col;
    if (u_use_tex == 1) {
        vec4 tex_srgb = texture(u_tex, v_uv);
        albedo *= pow(tex_srgb.rgb, vec3(2.2));
    }

    float rough = clamp(u_roughness, 0.08, 1.0);
    if (u_uv_is_material == 1 && v_uv.x >= 0.999) {
        // Fur: shade fine strands by tilting the normal across them
        vec2 p = vec2(v_uv.x - 1.0, v_uv.y);
        vec3 px = dFdx(v_world_pos), py = dFdy(v_world_pos);
        vec2 ux = dFdx(v_uv), uy = dFdy(v_uv);
        vec3 T = cross(py, N) * ux.x + cross(N, px) * uy.x;
        float fade = 1.0 - smoothstep(0.35, 1.3, fwidth(v_uv.x) * 900.0);
        float h = strands(p), slope = strands(p + vec2(0.00035, 0.0)) - h;
        if (dot(T, T) > 1e-20) N = normalize(N + normalize(T) * slope * 1.5 * fade);
        albedo *= mix(1.0, 0.62 + 0.62 * h, 0.35 + 0.65 * fade);
        rough = 0.88;
    } else if (u_uv_is_material == 1 && v_uv.x < -0.5) {
        // Old skin: tilt the normal along the slope of the wrinkles, and redden and darken it unevenly
        vec2 p = vec2(-1.2 - v_uv.x, v_uv.y);
        vec3 px = dFdx(v_world_pos), py = dFdy(v_world_pos);
        vec2 ux = dFdx(p), uy = dFdy(p);
        vec3 r1 = cross(py, N), r2 = cross(N, px);
        float det = dot(px, r1), h = skinHeight(p), e = max(0.00022, 0.6 * length(vec2(ux.x, uy.x)));
        vec2 slope = vec2(skinHeight(p + vec2(e, 0.0)), skinHeight(p + vec2(0.0, e))) - h;
        if (abs(det) > 1e-14) {
            vec3 grad = ((r1 * ux.x + r2 * uy.x) * slope.x + (r1 * ux.y + r2 * uy.y) * slope.y) / (det * e);
            N = normalize(N - grad * min(1.0, 1.6 / max(length(grad), 1e-5)));
        }
        float patches = 0.6 * noise(p * 130.0) + 0.4 * noise(p * 420.0);
        albedo *= mix(vec3(1.05, 1.03, 1.01), vec3(0.98, 0.80, 0.75), smoothstep(0.35, 0.85, patches));
        albedo *= mix(vec3(1.0), vec3(0.72, 0.50, 0.44), clamp(-h / 0.0007, 0.0, 1.0) * 0.75);
        rough = 0.50;
    } else if (u_uv_is_material == 1 && v_uv.x > 0.0) {
        rough = v_uv.x;
    }
    float metal = clamp(u_metallic, 0.0, 1.0);
    vec3 F0 = mix(vec3(0.04), albedo, metal);

    // 3-point studio lighting (key + cool fill + rim)
    vec3 Lo = vec3(0.0);
    Lo += evalLight(N, V, normalize(vec3(0.55, 0.65, 0.85)), vec3(3.1, 2.98, 2.86), albedo, metal, rough, F0);
    Lo += evalLight(N, V, normalize(vec3(-0.75, 0.25, 0.55)), vec3(1.1, 1.25, 1.55), albedo, metal, rough, F0);
    Lo += evalLight(N, V, normalize(vec3(-0.2, 0.55, -0.85)), vec3(1.6, 1.75, 2.0), albedo, metal, rough, F0);

    // Hemisphere ambient fill + subtle Fresnel sheen for stylized charm
    float hemi = 0.5 + 0.5 * N.y;
    vec3 amb = mix(vec3(0.08, 0.09, 0.12), vec3(0.26, 0.30, 0.36), hemi) * albedo * (1.0 - metal * 0.5);
    float rim = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.2);
    vec3 col = amb + Lo + u_emissive * 1.4 + vec3(0.06, 0.08, 0.12) * rim;

    col = acesToneMap(col);
    col = pow(col, vec3(1.0 / 2.2));
    fragColor = vec4(col, 1.0);
}
"""


@dataclass
class _GpuPrim:
    prim: GltfPrimitive
    node_index: int
    vbo_pos: moderngl.Buffer
    vbo_nrm: moderngl.Buffer
    vbo_col: moderngl.Buffer
    vbo_uv: moderngl.Buffer
    ibo: moderngl.Buffer
    vao: moderngl.VertexArray
    material: GltfMaterial
    skinned: bool


class ModernGLAvatarRenderer:
    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self._bg_prog = ctx.program(vertex_shader=_BG_VERT, fragment_shader=_BG_FRAG)
        self._bg_vao = ctx.vertex_array(self._bg_prog, [])
        self._prog = ctx.program(vertex_shader=_PBR_VERT, fragment_shader=_PBR_FRAG)
        self._prog["u_tex"].value = 0

        self._gpu_prims: list[_GpuPrim] = []
        self._textures: list[moderngl.Texture] = []
        self._avatar: GlbAvatar | None = None
        self._driver: OpenXRAvatarDriver | None = None
        self._gnm_driver: GnmHeadMeshDriver | None = None
        self._gnm_vbo_pos: moderngl.Buffer | None = None
        self._gnm_vbo_nrm: moderngl.Buffer | None = None
        self._gnm_vbo_col: moderngl.Buffer | None = None
        self._gnm_vbo_uv: moderngl.Buffer | None = None
        self._gnm_ibo: moderngl.Buffer | None = None
        self._gnm_vao: moderngl.VertexArray | None = None
        self._gnm_mirror_ibo: bool | None = None

        # Orbit camera defaults framed nicely on stylized head & shoulders
        self.cam_yaw = 0.0
        self.cam_pitch = 0.06
        self.cam_distance = 0.86
        self.target_y = 1.47

    def reset_camera(self) -> None:
        self.cam_yaw = 0.0
        self.cam_pitch = 0.06
        if self._gnm_driver is not None:
            self.cam_distance = self._gnm_driver.model.default_distance
            self.target_y = self._gnm_driver.model.target_y
        else:
            self.cam_distance = 0.86
            if self._avatar is not None:
                self.target_y = float(self._avatar.extras.get("gnm_target_z", 1.47))

    def set_avatar(self, avatar: GlbAvatar, driver: OpenXRAvatarDriver) -> None:
        self._clear_gpu_resources()
        self._avatar = avatar
        self._driver = driver
        self._gnm_driver = None
        self.cam_distance = 0.86
        self.target_y = float(avatar.extras.get("gnm_target_z", 1.47))

        # Upload embedded textures (glTF UV origin is top-left, matching PIL row order)
        for rgba in avatar.textures_rgba:
            h, w, _ = rgba.shape
            tex = self.ctx.texture((w, h), 4, np.ascontiguousarray(rgba).tobytes())
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.repeat_x = True
            tex.repeat_y = False
            self._textures.append(tex)

        # Build GPU buffers per mesh instance node
        for node in avatar.nodes:
            if node.mesh_index is None:
                continue
            mesh = avatar.meshes[node.mesh_index]
            for prim in mesh.primitives:
                mat = avatar.materials[prim.material_index] if prim.material_index < len(avatar.materials) else GltfMaterial("default")
                pos_src = prim.cur_positions if prim.cur_positions is not None else prim.positions
                nrm_src = prim.cur_normals if prim.cur_normals is not None else prim.normals
                skinned = avatar.is_skinned(node, prim)
                is_dyn = prim.cur_positions is not None or skinned

                vbo_pos = self.ctx.buffer(np.ascontiguousarray(pos_src, dtype=np.float32).tobytes(), dynamic=is_dyn)
                vbo_nrm = self.ctx.buffer(np.ascontiguousarray(nrm_src, dtype=np.float32).tobytes(), dynamic=prim.cur_normals is not None or skinned)
                vbo_col = self.ctx.buffer(np.ascontiguousarray(prim.colors, dtype=np.float32).tobytes())
                vbo_uv = self.ctx.buffer(np.ascontiguousarray(prim.uvs, dtype=np.float32).tobytes())
                ibo = self.ctx.buffer(np.ascontiguousarray(prim.indices, dtype=np.uint32).tobytes())

                vao = self.ctx.vertex_array(
                    self._prog,
                    [
                        (vbo_pos, "3f", "in_pos"),
                        (vbo_nrm, "3f", "in_nrm"),
                        (vbo_col, "3f", "in_col"),
                        (vbo_uv, "2f", "in_uv"),
                    ],
                    index_buffer=ibo,
                )
                self._gpu_prims.append(
                    _GpuPrim(
                        prim=prim,
                        node_index=node.index,
                        vbo_pos=vbo_pos,
                        vbo_nrm=vbo_nrm,
                        vbo_col=vbo_col,
                        vbo_uv=vbo_uv,
                        ibo=ibo,
                        vao=vao,
                        material=mat,
                        skinned=skinned,
                    )
                )

    def set_gnm_head(self, driver: GnmHeadMeshDriver) -> None:
        self._clear_gpu_resources()
        self._avatar = None
        self._driver = None
        self._gnm_driver = driver
        self.target_y = driver.model.target_y
        self.cam_distance = driver.model.default_distance
        self.cam_yaw = 0.0
        self.cam_pitch = 0.04

        m = driver.model
        self._gnm_vbo_pos = self.ctx.buffer(np.ascontiguousarray(driver.cur_positions, dtype=np.float32).tobytes(), dynamic=True)
        self._gnm_vbo_nrm = self.ctx.buffer(np.ascontiguousarray(driver.cur_normals, dtype=np.float32).tobytes(), dynamic=True)
        self._gnm_vbo_col = self.ctx.buffer(np.ascontiguousarray(m.colors, dtype=np.float32).tobytes())
        self._gnm_vbo_uv = self.ctx.buffer(np.ascontiguousarray(m.uvs, dtype=np.float32).tobytes())
        self._gnm_ibo = self.ctx.buffer(np.ascontiguousarray(driver.indices_flat, dtype=np.uint32).tobytes(), dynamic=True)
        self._gnm_mirror_ibo = driver.mirror

        self._gnm_vao = self.ctx.vertex_array(
            self._prog,
            [
                (self._gnm_vbo_pos, "3f", "in_pos"),
                (self._gnm_vbo_nrm, "3f", "in_nrm"),
                (self._gnm_vbo_col, "3f", "in_col"),
                (self._gnm_vbo_uv, "2f", "in_uv"),
            ],
            index_buffer=self._gnm_ibo,
        )

    def _clear_gpu_resources(self) -> None:
        for gp in self._gpu_prims:
            gp.vao.release()
            gp.vbo_pos.release()
            gp.vbo_nrm.release()
            gp.vbo_col.release()
            gp.vbo_uv.release()
            gp.ibo.release()
        self._gpu_prims.clear()
        for t in self._textures:
            t.release()
        self._textures.clear()
        for obj in (
            self._gnm_vao,
            self._gnm_vbo_pos,
            self._gnm_vbo_nrm,
            self._gnm_vbo_col,
            self._gnm_vbo_uv,
            self._gnm_ibo,
        ):
            if obj is not None:
                obj.release()
        self._gnm_vao = None
        self._gnm_vbo_pos = None
        self._gnm_vbo_nrm = None
        self._gnm_vbo_col = None
        self._gnm_vbo_uv = None
        self._gnm_ibo = None
        self._gnm_mirror_ibo = None

    def _upload_camera(self, width: int, height: int) -> None:
        aspect = float(max(1, width)) / float(max(1, height))
        cp = math.cos(self.cam_pitch)
        cam_pos = np.array(
            [
                self.cam_distance * cp * math.sin(self.cam_yaw),
                self.target_y + self.cam_distance * math.sin(self.cam_pitch),
                self.cam_distance * cp * math.cos(self.cam_yaw),
            ],
            dtype=np.float32,
        )
        target = np.array([0.0, self.target_y, 0.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        proj = mat4_perspective(32.0, aspect, 0.05, 30.0)
        view = mat4_look_at(cam_pos, target, up)
        vp = proj @ view

        self._prog["u_vp"].write(np.ascontiguousarray(vp.T).tobytes())
        self._prog["u_cam_pos"].value = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))

    def render(self, width: int, height: int, fbo: moderngl.Framebuffer | None = None) -> None:
        if fbo is None:
            fbo = self.ctx.detect_framebuffer()
        fbo.use()
        self.ctx.viewport = (0, 0, max(1, width), max(1, height))
        self.ctx.clear(0.05, 0.06, 0.08, 1.0, depth=1.0)

        # 1. Studio radial backdrop quad (no depth write)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self._bg_vao.render(moderngl.TRIANGLES, vertices=3)

        if self._gnm_driver is not None and self._gnm_vao is not None:
            gd = self._gnm_driver
            if gd.dirty and self._gnm_vbo_pos is not None and self._gnm_vbo_nrm is not None:
                # Parts at the end that never move are only sent again when the mirroring changes
                n = gd.model.num_verts if self._gnm_mirror_ibo != gd.mirror else gd.model.num_moving_verts
                self._gnm_vbo_pos.write(gd.cur_positions[:n])
                self._gnm_vbo_nrm.write(gd.cur_normals[:n])
                if self._gnm_mirror_ibo != gd.mirror and self._gnm_ibo is not None:
                    self._gnm_ibo.write(np.ascontiguousarray(gd.indices_flat, dtype=np.uint32).tobytes())
                    self._gnm_mirror_ibo = gd.mirror
                gd.dirty = False

            self._upload_camera(width, height)
            ident4 = np.eye(4, dtype=np.float32)
            ident3 = np.eye(3, dtype=np.float32)
            self._prog["u_model"].write(ident4.tobytes())
            self._prog["u_nrm_mat"].write(ident3.tobytes())
            self._prog["u_base_color"].value = (1.0, 1.0, 1.0, 1.0)
            self._prog["u_metallic"].value = 0.0
            self._prog["u_roughness"].value = 0.52
            self._prog["u_emissive"].value = (0.0, 0.0, 0.0)
            self._prog["u_double_sided"].value = 0
            self._prog["u_use_tex"].value = 0
            self._prog["u_uv_is_material"].value = 1

            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.enable(moderngl.CULL_FACE)
            self.ctx.cull_face = "back"
            self.ctx.front_face = "ccw"
            self._gnm_vao.render(moderngl.TRIANGLES)
            return

        if self._avatar is None or self._driver is None:
            return

        # 2. Upload updated morph vertex buffers if dirty
        if self._driver.morph_dirty:
            for gp in self._gpu_prims:
                if gp.skinned:
                    pos, nrm = self._avatar.skin_vertices(self._avatar.nodes[gp.node_index], gp.prim)
                    gp.vbo_pos.write(np.ascontiguousarray(pos).tobytes())
                    gp.vbo_nrm.write(np.ascontiguousarray(nrm).tobytes())
                    continue
                if gp.prim.cur_positions is not None:
                    gp.vbo_pos.write(np.ascontiguousarray(gp.prim.cur_positions, dtype=np.float32).tobytes())
                if gp.prim.cur_normals is not None:
                    gp.vbo_nrm.write(np.ascontiguousarray(gp.prim.cur_normals, dtype=np.float32).tobytes())
            self._driver.morph_dirty = False

        self._prog["u_uv_is_material"].value = 0

        # 3. Camera matrices
        self._upload_camera(width, height)

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.front_face = "ccw"

        for gp in self._gpu_prims:
            # Skinned vertices are already in world space
            world_m = np.eye(4, dtype=np.float32) if gp.skinned else self._avatar.nodes[gp.node_index].world_matrix
            m3 = world_m[:3, :3]
            try:
                nrm_m = np.linalg.inv(m3).T.astype(np.float32)
            except np.linalg.LinAlgError:
                nrm_m = np.eye(3, dtype=np.float32)

            self._prog["u_model"].write(np.ascontiguousarray(world_m.T).tobytes())
            # Note: normal matrix is inverse-transpose of model 3x3; transpose for GLSL column-major
            self._prog["u_nrm_mat"].write(np.ascontiguousarray(nrm_m.T).tobytes())

            mat = gp.material
            self._prog["u_base_color"].value = mat.base_color
            self._prog["u_metallic"].value = mat.metallic
            self._prog["u_roughness"].value = mat.roughness
            self._prog["u_emissive"].value = mat.emissive
            self._prog["u_double_sided"].value = 1 if mat.double_sided else 0

            if mat.double_sided:
                self.ctx.disable(moderngl.CULL_FACE)
            else:
                self.ctx.enable(moderngl.CULL_FACE)
                self.ctx.cull_face = "back"

            if mat.texture_index is not None and 0 <= mat.texture_index < len(self._textures):
                self._textures[mat.texture_index].use(0)
                self._prog["u_use_tex"].value = 1
            else:
                self._prog["u_use_tex"].value = 0

            gp.vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        self._clear_gpu_resources()
        self._bg_vao.release()
        self._bg_prog.release()
        self._prog.release()
