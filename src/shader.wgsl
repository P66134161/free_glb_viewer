struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    // x = shading_mode (0:Auto, 1:Lit, 2:Clay, 3:LOD Debug, 4:Normals), y = exposure, z,w = unused
    params: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
};

struct MaterialUniforms {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    // x = metallic, y = roughness, z = alpha_cutoff, w = is_unlit
    pbr_flags: vec4<f32>,
};

struct DrawUniforms {
    model: mat4x4<f32>,
    lod_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(1) @binding(0) var<uniform> mat: MaterialUniforms;
@group(1) @binding(1) var base_tex: texture_2d<f32>;
@group(1) @binding(2) var base_sampler: sampler;
@group(2) @binding(0) var<uniform> draw: DrawUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) color: vec4<f32>,
    @location(4) has_normal: f32,
};

fn oct_decode(packed: u32) -> vec3<f32> {
    let ix = i32((packed & 0xFFFFu) << 16u) >> 16;
    let iy = i32(packed & 0xFFFF0000u) >> 16;
    var f = vec2<f32>(f32(ix) / 32767.0, f32(iy) / 32767.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn unpack_rgba8(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu) / 255.0,
        f32((packed >> 8u) & 0xFFu) / 255.0,
        f32((packed >> 16u) & 0xFFu) / 255.0,
        f32((packed >> 24u) & 0xFFu) / 255.0,
    );
}

@vertex
fn vs_compact(
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
) -> VsOut {
    var out: VsOut;
    let wp = (draw.model * vec4<f32>(pos, 1.0)).xyz;
    out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.uv = uv;
    out.normal = vec3<f32>(0.0, 1.0, 0.0);
    out.color = vec4<f32>(1.0);
    out.has_normal = 0.0;
    return out;
}

@vertex
fn vs_full(
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal_oct: u32,
    @location(3) color_rgba8: u32,
) -> VsOut {
    var out: VsOut;
    let wp = (draw.model * vec4<f32>(pos, 1.0)).xyz;
    out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.uv = uv;
    if normal_oct != 0u {
        let local_n = oct_decode(normal_oct);
        out.normal = normalize((draw.model * vec4<f32>(local_n, 0.0)).xyz);
        out.has_normal = 1.0;
    } else {
        out.normal = vec3<f32>(0.0, 1.0, 0.0);
        out.has_normal = 0.0;
    }
    out.color = unpack_rgba8(color_rgba8);
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(
    in: VsOut,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let tex_sample = textureSample(base_tex, base_sampler, in.uv);
    let albedo_rgba = tex_sample * mat.base_color * in.color;

    if mat.pbr_flags.z > 0.0 && albedo_rgba.a < mat.pbr_flags.z {
        discard;
    }

    let mode = i32(frame.params.x + 0.5);
    let exposure = frame.params.y;

    // Mode 0 = Auto: honor KHR_materials_unlit directly without washing out photogrammetry.
    if mode == 0 && mat.pbr_flags.w > 0.5 {
        let unlit_rgb = (albedo_rgba.rgb + mat.emissive.rgb) * exposure;
        return vec4<f32>(unlit_rgb, albedo_rgba.a);
    }

    // Compute geometric normal if vertex normal wasn't supplied.
    var n: vec3<f32>;
    if in.has_normal > 0.5 {
        n = normalize(in.normal);
    } else {
        let dx = dpdx(in.world_pos);
        let dy = dpdy(in.world_pos);
        let c = cross(dy, dx);
        let len2 = dot(c, c);
        n = select(vec3<f32>(0.0, 1.0, 0.0), c * inverseSqrt(len2), len2 > 1e-12);
    }
    if !front_facing {
        n = -n;
    }

    if mode == 4 {
        return vec4<f32>(n * 0.5 + 0.5, albedo_rgba.a);
    }

    let base_rgb = select(albedo_rgba.rgb, vec3<f32>(0.70, 0.72, 0.76), mode == 2);

    let l = normalize(frame.sun_dir.xyz);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);

    let ndotl = max(dot(n, l), 0.0);
    let ndoth = max(dot(n, h), 0.0);
    let ndotv = max(dot(n, v), 0.0);

    let rough = clamp(mat.pbr_flags.y, 0.08, 1.0);
    let metallic = clamp(mat.pbr_flags.x, 0.0, 1.0);
    let spec_pow = mix(128.0, 4.0, rough * rough);
    let spec_strength = mix(0.04, 0.5, metallic) * (1.0 - rough * 0.7);
    let spec = pow(ndoth, spec_pow) * spec_strength * ndotl;

    // Subtle Fresnel rim highlight to separate silhouettes cleanly.
    let rim = pow(1.0 - ndotv, 3.0) * 0.16 * (1.0 - rough * 0.5);

    // Hemisphere sky/ground ambient + directional sun + emissive.
    let hemi = n.y * 0.5 + 0.5;
    let ambient = mix(vec3<f32>(0.14, 0.14, 0.16), vec3<f32>(0.36, 0.40, 0.46), hemi);
    let sun_col = vec3<f32>(1.15, 1.12, 1.05);

    var lit = base_rgb * (ambient + sun_col * ndotl + vec3<f32>(rim)) + sun_col * spec + mat.emissive.rgb;
    lit = aces_tonemap(lit * exposure);

    if mode == 3 {
        lit = mix(lit, draw.lod_color.rgb, 0.48);
    }

    return vec4<f32>(lit, albedo_rgba.a);
}

struct BgVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> BgVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: BgVsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = p * 0.5 + vec2<f32>(0.5, 0.5);
    return out;
}

@fragment
fn fs_bg(in: BgVsOut) -> @location(0) vec4<f32> {
    let t = clamp(in.uv.y, 0.0, 1.0);
    let grad = mix(frame.bg_bottom.rgb, frame.bg_top.rgb, smoothstep(0.0, 1.0, t));
    let d = length(in.uv - vec2<f32>(0.5, 0.45));
    let vignette = 1.0 - clamp(d * 0.35, 0.0, 0.25);
    return vec4<f32>(grad * vignette, 1.0);
}

struct LineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
) -> LineVsOut {
    var out: LineVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(pos, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_line(in: LineVsOut) -> @location(0) vec4<f32> {
    return in.color;
}
