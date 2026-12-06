use glam::{DMat4, DQuat, DVec3};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

#[derive(Debug, Clone)]
pub struct MaterialDesc {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub alpha_cutoff: f32,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub unlit: bool,
    pub wrap_clamp: bool,
    pub base_color_image: Option<usize>,
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.85,
            emissive: [0.0, 0.0, 0.0],
            alpha_cutoff: 0.5,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            unlit: false,
            wrap_clamp: false,
            base_color_image: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImageDesc {
    pub buffer_view: Option<usize>,
    pub uri: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PrimitiveInstance {
    pub world_matrix: DMat4,
    pub pos_accessor: usize,
    pub normal_accessor: Option<usize>,
    pub uv_accessor: Option<usize>,
    pub color_accessor: Option<usize>,
    pub indices_accessor: Option<usize>,
    pub material_idx: Option<usize>,
    pub local_min: [f32; 3],
    pub local_max: [f32; 3],
    pub world_min: DVec3,
    pub world_max: DVec3,
}

pub enum BinarySource {
    GlbMmap {
        _file: File,
        mmap: Mmap,
        bin_offset: usize,
        bin_len: usize,
    },
    Buffers(Vec<Vec<u8>>),
}

impl BinarySource {
    pub fn buffer_slice(&self, buffer_idx: usize) -> Option<&[u8]> {
        match self {
            BinarySource::GlbMmap {
                mmap,
                bin_offset,
                bin_len,
                ..
            } => {
                if buffer_idx == 0 {
                    let end = (*bin_offset).saturating_add(*bin_len).min(mmap.len());
                    Some(&mmap[*bin_offset..end])
                } else {
                    None
                }
            }
            BinarySource::Buffers(bufs) => bufs.get(buffer_idx).map(|v| v.as_slice()),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct GltfRoot {
    #[serde(default)]
    pub scene: Option<usize>,
    #[serde(default)]
    pub scenes: Vec<GltfScene>,
    #[serde(default)]
    pub nodes: Vec<GltfNode>,
    #[serde(default)]
    pub meshes: Vec<GltfMesh>,
    #[serde(default)]
    pub accessors: Vec<GltfAccessor>,
    #[serde(default, rename = "bufferViews")]
    pub buffer_views: Vec<GltfBufferView>,
    #[serde(default)]
    pub buffers: Vec<GltfBuffer>,
    #[serde(default)]
    pub materials: Vec<GltfMaterial>,
    #[serde(default)]
    pub textures: Vec<GltfTexture>,
    #[serde(default)]
    pub images: Vec<GltfImage>,
    #[serde(default)]
    pub samplers: Vec<GltfSampler>,
}

#[derive(Debug, Deserialize)]
pub struct GltfScene {
    #[serde(default)]
    pub nodes: Vec<usize>,
}

#[derive(Debug, Deserialize)]
pub struct GltfNode {
    #[serde(default)]
    pub children: Vec<usize>,
    pub mesh: Option<usize>,
    pub matrix: Option<[f64; 16]>,
    pub translation: Option<[f64; 3]>,
    pub rotation: Option<[f64; 4]>,
    pub scale: Option<[f64; 3]>,
}

#[derive(Debug, Deserialize)]
pub struct GltfMesh {
    #[serde(default)]
    pub primitives: Vec<GltfPrimitive>,
}

#[derive(Debug, Deserialize)]
pub struct GltfPrimitive {
    pub attributes: HashMap<String, usize>,
    pub indices: Option<usize>,
    pub material: Option<usize>,
    pub mode: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct GltfAccessor {
    #[serde(rename = "bufferView")]
    pub buffer_view: Option<usize>,
    #[serde(default, rename = "byteOffset")]
    pub byte_offset: usize,
    #[serde(rename = "componentType")]
    pub component_type: u32,
    pub count: usize,
    #[serde(rename = "type")]
    pub accessor_type: String,
    pub min: Option<Vec<f64>>,
    pub max: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
pub struct GltfBufferView {
    pub buffer: usize,
    #[serde(default, rename = "byteOffset")]
    pub byte_offset: usize,
    #[serde(rename = "byteLength")]
    pub byte_length: usize,
    #[serde(rename = "byteStride")]
    pub byte_stride: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct GltfBuffer {
    pub uri: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct GltfMaterial {
    #[serde(rename = "pbrMetallicRoughness")]
    pub pbr: Option<GltfPbr>,
    #[serde(rename = "emissiveFactor")]
    pub emissive_factor: Option<[f32; 3]>,
    #[serde(rename = "alphaMode")]
    pub alpha_mode: Option<String>,
    #[serde(rename = "alphaCutoff")]
    pub alpha_cutoff: Option<f32>,
    #[serde(default, rename = "doubleSided")]
    pub double_sided: bool,
    pub extensions: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct GltfPbr {
    #[serde(rename = "baseColorFactor")]
    pub base_color_factor: Option<[f32; 4]>,
    #[serde(rename = "baseColorTexture")]
    pub base_color_texture: Option<GltfTextureInfo>,
    #[serde(rename = "metallicFactor")]
    pub metallic_factor: Option<f32>,
    #[serde(rename = "roughnessFactor")]
    pub roughness_factor: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub struct GltfTextureInfo {
    pub index: usize,
}

#[derive(Debug, Deserialize)]
pub struct GltfTexture {
    pub sampler: Option<usize>,
    pub source: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct GltfSampler {
    #[serde(rename = "wrapS")]
    pub wrap_s: Option<u32>,
    #[serde(rename = "wrapT")]
    pub wrap_t: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct GltfImage {
    #[serde(rename = "bufferView")]
    pub buffer_view: Option<usize>,
    pub uri: Option<String>,
}

pub struct ParsedModel {
    pub file_size_bytes: u64,
    pub base_dir: PathBuf,
    pub root: GltfRoot,
    pub binary: Arc<BinarySource>,
    pub primitives: Vec<PrimitiveInstance>,
    pub materials: Vec<MaterialDesc>,
    pub images: Vec<ImageDesc>,
    pub scene_min: DVec3,
    pub scene_max: DVec3,
    pub scene_center: DVec3,
    pub total_triangles: u64,
    pub total_vertices: u64,
}

impl ParsedModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("Failed to stat {}: {}", path.display(), e))?;
        let file_size_bytes = meta.len();
        let base_dir = path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."));

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let (root, binary): (GltfRoot, BinarySource) = if ext == "glb" {
            let file = File::open(path)
                .map_err(|e| format!("Failed to open {}: {}", path.display(), e))?;
            // Safety: read-only mapping of an immutable model file during load.
            let mmap = unsafe {
                Mmap::map(&file).map_err(|e| format!("Failed to mmap {}: {}", path.display(), e))?
            };
            parse_glb_header_and_json(&mmap).map(|(r, bin_off, bin_len)| {
                (
                    r,
                    BinarySource::GlbMmap {
                        _file: file,
                        mmap,
                        bin_offset: bin_off,
                        bin_len,
                    },
                )
            })?
        } else {
            let json_bytes = std::fs::read(path)
                .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
            let root: GltfRoot = serde_json::from_slice(&json_bytes)
                .map_err(|e| format!("Invalid glTF JSON: {}", e))?;
            let mut bufs = Vec::with_capacity(root.buffers.len());
            for b in &root.buffers {
                if let Some(uri) = &b.uri {
                    if let Some(data) = decode_data_uri(uri) {
                        bufs.push(data);
                    } else {
                        let buf_path = base_dir.join(uri);
                        let bytes = std::fs::read(&buf_path).map_err(|e| {
                            format!("Failed to read external buffer {}: {}", buf_path.display(), e)
                        })?;
                        bufs.push(bytes);
                    }
                } else {
                    bufs.push(Vec::new());
                }
            }
            (root, BinarySource::Buffers(bufs))
        };

        let binary = Arc::new(binary);

        let images: Vec<ImageDesc> = root
            .images
            .iter()
            .map(|img| ImageDesc {
                buffer_view: img.buffer_view,
                uri: img.uri.clone(),
            })
            .collect();

        let materials: Vec<MaterialDesc> = root
            .materials
            .iter()
            .map(|m| {
                let mut desc = MaterialDesc::default();
                if let Some(pbr) = &m.pbr {
                    if let Some(cf) = pbr.base_color_factor {
                        desc.base_color = cf;
                    }
                    if let Some(mf) = pbr.metallic_factor {
                        desc.metallic = mf;
                    }
                    if let Some(rf) = pbr.roughness_factor {
                        desc.roughness = rf;
                    }
                    if let Some(tex) = &pbr.base_color_texture {
                        if let Some(t) = root.textures.get(tex.index) {
                            desc.base_color_image = t.source;
                            if let Some(samp_idx) = t.sampler {
                                if let Some(s) = root.samplers.get(samp_idx) {
                                    desc.wrap_clamp = s.wrap_s == Some(33071) && s.wrap_t == Some(33071);
                                }
                            }
                        }
                    }
                }
                if let Some(em) = m.emissive_factor {
                    desc.emissive = em;
                }
                desc.double_sided = m.double_sided;
                desc.alpha_cutoff = m.alpha_cutoff.unwrap_or(0.5);
                desc.alpha_mode = match m.alpha_mode.as_deref() {
                    Some("MASK") => AlphaMode::Mask,
                    Some("BLEND") => AlphaMode::Blend,
                    _ => AlphaMode::Opaque,
                };
                if let Some(exts) = &m.extensions {
                    if exts.get("KHR_materials_unlit").is_some() {
                        desc.unlit = true;
                    }
                }
                desc
            })
            .collect();

        // Traverse scene graph to gather primitives + world transforms.
        let mut primitives = Vec::new();
        let mut scene_min = DVec3::splat(f64::INFINITY);
        let mut scene_max = DVec3::splat(f64::NEG_INFINITY);
        let mut total_triangles = 0u64;
        let mut total_vertices = 0u64;

        let root_nodes: Vec<usize> = if !root.scenes.is_empty() {
            let s_idx = root.scene.unwrap_or(0).min(root.scenes.len() - 1);
            root.scenes[s_idx].nodes.clone()
        } else {
            (0..root.nodes.len()).collect()
        };

        let mut stack: Vec<(usize, DMat4)> =
            root_nodes.into_iter().rev().map(|n| (n, DMat4::IDENTITY)).collect();

        while let Some((node_idx, parent_mat)) = stack.pop() {
            let Some(node) = root.nodes.get(node_idx) else {
                continue;
            };
            let local_mat = node_local_matrix(node);
            let world_mat = parent_mat * local_mat;

            if let Some(mesh_idx) = node.mesh {
                if let Some(mesh) = root.meshes.get(mesh_idx) {
                    for prim in &mesh.primitives {
                        let mode = prim.mode.unwrap_or(4);
                        if mode != 4 {
                            continue;
                        }
                        let Some(&pos_acc_idx) = prim.attributes.get("POSITION") else {
                            continue;
                        };
                        let Some(pos_acc) = root.accessors.get(pos_acc_idx) else {
                            continue;
                        };

                        let (lmin, lmax) = if let (Some(mn), Some(mx)) =
                            (&pos_acc.min, &pos_acc.max)
                        {
                            if mn.len() >= 3 && mx.len() >= 3 {
                                (
                                    [mn[0] as f32, mn[1] as f32, mn[2] as f32],
                                    [mx[0] as f32, mx[1] as f32, mx[2] as f32],
                                )
                            } else {
                                compute_pos_aabb(&root, &binary, pos_acc_idx)
                            }
                        } else {
                            compute_pos_aabb(&root, &binary, pos_acc_idx)
                        };

                        let (wmin, wmax) = transform_aabb(world_mat, lmin, lmax);
                        scene_min = scene_min.min(wmin);
                        scene_max = scene_max.max(wmax);

                        let vert_count = pos_acc.count as u32;
                        let tri_count = if let Some(idx_acc) = prim.indices {
                            root.accessors
                                .get(idx_acc)
                                .map(|a| (a.count / 3) as u32)
                                .unwrap_or(0)
                        } else {
                            vert_count / 3
                        };

                        total_vertices += vert_count as u64;
                        total_triangles += tri_count as u64;

                        primitives.push(PrimitiveInstance {
                            world_matrix: world_mat,
                            pos_accessor: pos_acc_idx,
                            normal_accessor: prim.attributes.get("NORMAL").copied(),
                            uv_accessor: prim.attributes.get("TEXCOORD_0").copied(),
                            color_accessor: prim.attributes.get("COLOR_0").copied(),
                            indices_accessor: prim.indices,
                            material_idx: prim.material,
                            local_min: lmin,
                            local_max: lmax,
                            world_min: wmin,
                            world_max: wmax,
                        });
                    }
                }
            }

            for &child in node.children.iter().rev() {
                stack.push((child, world_mat));
            }
        }

        if !scene_min.is_finite() || !scene_max.is_finite() {
            scene_min = DVec3::splat(-1.0);
            scene_max = DVec3::splat(1.0);
        }

        let scene_center = (scene_min + scene_max) * 0.5;

        Ok(Self {
            file_size_bytes,
            base_dir,
            root,
            binary,
            primitives,
            materials,
            images,
            scene_min,
            scene_max,
            scene_center,
            total_triangles,
            total_vertices,
        })
    }

    pub fn read_image_bytes(&self, image_idx: usize) -> Option<Vec<u8>> {
        let img = self.images.get(image_idx)?;
        if let Some(bv_idx) = img.buffer_view {
            let bv = self.root.buffer_views.get(bv_idx)?;
            let buf = self.binary.buffer_slice(bv.buffer)?;
            let end = bv.byte_offset.checked_add(bv.byte_length)?;
            if end <= buf.len() {
                return Some(buf[bv.byte_offset..end].to_vec());
            }
        }
        if let Some(uri) = &img.uri {
            if let Some(data) = decode_data_uri(uri) {
                return Some(data);
            }
            let p = self.base_dir.join(uri);
            if let Ok(bytes) = std::fs::read(p) {
                return Some(bytes);
            }
        }
        None
    }
}

pub fn parse_glb_header_and_json(bytes: &[u8]) -> Result<(GltfRoot, usize, usize), String> {
    if bytes.len() < 20 {
        return Err("File too small to be a valid GLB".into());
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let _total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap());

    if magic != 0x4654_6C67 {
        return Err(format!("Invalid GLB magic: 0x{magic:08X}"));
    }
    if version != 2 {
        return Err(format!("Unsupported GLB version: {version}"));
    }

    let mut offset = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_offset = 0usize;
    let mut bin_len = 0usize;

    while offset + 8 <= bytes.len() {
        let chunk_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let chunk_type = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
        offset += 8;
        let end = offset.saturating_add(chunk_len).min(bytes.len());
        match chunk_type {
            0x4E4F_534A => {
                if json_slice.is_none() {
                    json_slice = Some(&bytes[offset..end]);
                }
            }
            0x004E_4942 => {
                if bin_len == 0 {
                    bin_offset = offset;
                    bin_len = end - offset;
                }
            }
            _ => {}
        }
        offset = end;
    }

    let json_bytes = json_slice.ok_or_else(|| "GLB missing JSON chunk".to_string())?;
    let root: GltfRoot = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("Failed to parse GLB JSON chunk: {}", e))?;

    Ok((root, bin_offset, bin_len))
}

fn decode_data_uri(uri: &str) -> Option<Vec<u8>> {
    if !uri.starts_with("data:") {
        return None;
    }
    let comma = uri.find(',')?;
    let meta = &uri[5..comma];
    let payload = &uri[comma + 1..];
    if meta.ends_with(";base64") {
        base64_decode(payload)
    } else {
        None
    }
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((s.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in s.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn node_local_matrix(node: &GltfNode) -> DMat4 {
    if let Some(m) = node.matrix {
        return DMat4::from_cols_array(&m);
    }
    let t = node
        .translation
        .map(DVec3::from_array)
        .unwrap_or(DVec3::ZERO);
    let r = node
        .rotation
        .map(|q| DQuat::from_xyzw(q[0], q[1], q[2], q[3]))
        .unwrap_or(DQuat::IDENTITY);
    let s = node.scale.map(DVec3::from_array).unwrap_or(DVec3::ONE);
    DMat4::from_scale_rotation_translation(s, r, t)
}

pub fn transform_aabb(m: DMat4, min: [f32; 3], max: [f32; 3]) -> (DVec3, DVec3) {
    let mut out_min = DVec3::splat(f64::INFINITY);
    let mut out_max = DVec3::splat(f64::NEG_INFINITY);
    for ix in 0..2 {
        let x = if ix == 0 { min[0] } else { max[0] } as f64;
        for iy in 0..2 {
            let y = if iy == 0 { min[1] } else { max[1] } as f64;
            for iz in 0..2 {
                let z = if iz == 0 { min[2] } else { max[2] } as f64;
                let p = m.transform_point3(DVec3::new(x, y, z));
                out_min = out_min.min(p);
                out_max = out_max.max(p);
            }
        }
    }
    (out_min, out_max)
}

fn component_size(component_type: u32) -> usize {
    match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => 4,
    }
}

fn type_components(acc_type: &str) -> usize {
    match acc_type {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" | "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => 1,
    }
}

fn accessor_slice<'a>(
    root: &'a GltfRoot,
    binary: &'a BinarySource,
    acc_idx: usize,
) -> Option<(&'a [u8], usize, usize, &'a GltfAccessor)> {
    let acc = root.accessors.get(acc_idx)?;
    let bv_idx = acc.buffer_view?;
    let bv = root.buffer_views.get(bv_idx)?;
    let buf = binary.buffer_slice(bv.buffer)?;
    let comp_sz = component_size(acc.component_type);
    let num_comp = type_components(&acc.accessor_type);
    let elem_size = comp_sz * num_comp;
    let stride = bv.byte_stride.unwrap_or(elem_size).max(elem_size);
    let start = bv.byte_offset.checked_add(acc.byte_offset)?;
    if acc.count == 0 {
        return Some((&[], elem_size, stride, acc));
    }
    let last_end = start + (acc.count - 1) * stride + elem_size;
    if last_end > buf.len() {
        return None;
    }
    Some((&buf[start..last_end], elem_size, stride, acc))
}

fn compute_pos_aabb(root: &GltfRoot, binary: &BinarySource, acc_idx: usize) -> ([f32; 3], [f32; 3]) {
    let pos = read_positions(root, binary, acc_idx);
    if pos.is_empty() {
        return ([-1.0; 3], [1.0; 3]);
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in pos {
        for i in 0..3 {
            if p[i] < mn[i] { mn[i] = p[i]; }
            if p[i] > mx[i] { mx[i] = p[i]; }
        }
    }
    (mn, mx)
}

pub fn read_positions(root: &GltfRoot, binary: &BinarySource, acc_idx: usize) -> Vec<[f32; 3]> {
    let Some((data, elem_size, stride, acc)) = accessor_slice(root, binary, acc_idx) else {
        return Vec::new();
    };
    if acc.count == 0 || acc.component_type != 5126 || elem_size < 12 {
        return Vec::new();
    }
    if stride == 12 {
        let mut out = vec![[0.0f32; 3]; acc.count];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        dst.copy_from_slice(&data[..acc.count * 12]);
        return out;
    }
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = i * stride;
        let x = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let y = f32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
        let z = f32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap());
        out.push([x, y, z]);
    }
    out
}

pub fn read_uvs(
    root: &GltfRoot,
    binary: &BinarySource,
    acc_idx: Option<usize>,
    count: usize,
) -> Vec<[f32; 2]> {
    let Some(idx) = acc_idx else {
        return vec![[0.0, 0.0]; count];
    };
    let Some((data, _elem_size, stride, acc)) = accessor_slice(root, binary, idx) else {
        return vec![[0.0, 0.0]; count];
    };
    if acc.count == 0 {
        return vec![[0.0, 0.0]; count];
    }
    if acc.component_type == 5126 && stride == 8 {
        let mut out = vec![[0.0f32; 2]; acc.count];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        dst.copy_from_slice(&data[..acc.count * 8]);
        return out;
    }
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = i * stride;
        let uv = match acc.component_type {
            5126 => [
                f32::from_le_bytes(data[off..off + 4].try_into().unwrap()),
                f32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()),
            ],
            5121 => [data[off] as f32 / 255.0, data[off + 1] as f32 / 255.0],
            5123 => [
                u16::from_le_bytes(data[off..off + 2].try_into().unwrap()) as f32 / 65535.0,
                u16::from_le_bytes(data[off + 2..off + 4].try_into().unwrap()) as f32 / 65535.0,
            ],
            _ => [0.0, 0.0],
        };
        out.push(uv);
    }
    out
}

#[inline]
pub fn oct_encode_normal(n: [f32; 3]) -> u32 {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len < 1e-8 {
        return 0;
    }
    let nx = n[0] / len;
    let ny = n[1] / len;
    let nz = n[2] / len;
    let l1 = nx.abs() + ny.abs() + nz.abs();
    let (mut ox, mut oy) = (nx / l1, ny / l1);
    if nz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let tx = (1.0 - oy.abs()) * sx;
        let ty = (1.0 - ox.abs()) * sy;
        ox = tx;
        oy = ty;
    }
    let ix = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    let iy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    ix | (iy << 16)
}

pub fn read_normals_oct(
    root: &GltfRoot,
    binary: &BinarySource,
    acc_idx: Option<usize>,
) -> Option<Vec<u32>> {
    let idx = acc_idx?;
    let (data, _elem_size, stride, acc) = accessor_slice(root, binary, idx)?;
    if acc.component_type != 5126 || acc.count == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = i * stride;
        let x = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let y = f32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
        let z = f32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap());
        out.push(oct_encode_normal([x, y, z]));
    }
    Some(out)
}

pub fn read_colors_rgba8(
    root: &GltfRoot,
    binary: &BinarySource,
    acc_idx: Option<usize>,
) -> Option<Vec<u32>> {
    let idx = acc_idx?;
    let (data, _elem_size, stride, acc) = accessor_slice(root, binary, idx)?;
    if acc.count == 0 {
        return None;
    }
    let comps = type_components(&acc.accessor_type);
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let off = i * stride;
        let rgba: [u8; 4] = match acc.component_type {
            5126 => {
                let r = (f32::from_le_bytes(data[off..off + 4].try_into().unwrap()).clamp(0.0, 1.0) * 255.0) as u8;
                let g = (f32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()).clamp(0.0, 1.0) * 255.0) as u8;
                let b = (f32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap()).clamp(0.0, 1.0) * 255.0) as u8;
                let a = if comps >= 4 {
                    (f32::from_le_bytes(data[off + 12..off + 16].try_into().unwrap()).clamp(0.0, 1.0) * 255.0) as u8
                } else {
                    255
                };
                [r, g, b, a]
            }
            5121 => [
                data[off],
                data[off + 1],
                data[off + 2],
                if comps >= 4 { data[off + 3] } else { 255 },
            ],
            5123 => [
                (u16::from_le_bytes(data[off..off + 2].try_into().unwrap()) >> 8) as u8,
                (u16::from_le_bytes(data[off + 2..off + 4].try_into().unwrap()) >> 8) as u8,
                (u16::from_le_bytes(data[off + 4..off + 6].try_into().unwrap()) >> 8) as u8,
                if comps >= 4 {
                    (u16::from_le_bytes(data[off + 6..off + 8].try_into().unwrap()) >> 8) as u8
                } else {
                    255
                },
            ],
            _ => [255, 255, 255, 255],
        };
        out.push(u32::from_le_bytes(rgba));
    }
    Some(out)
}

pub fn read_indices(
    root: &GltfRoot,
    binary: &BinarySource,
    acc_idx: Option<usize>,
    vert_count: usize,
) -> Vec<u32> {
    let Some(idx) = acc_idx else {
        return (0..vert_count as u32).collect();
    };
    let Some((data, _elem_size, stride, acc)) = accessor_slice(root, binary, idx) else {
        return Vec::new();
    };
    if acc.count == 0 {
        return Vec::new();
    }
    match acc.component_type {
        5125 if stride == 4 => {
            let mut out = vec![0u32; acc.count];
            let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
            dst.copy_from_slice(&data[..acc.count * 4]);
            out
        }
        5123 => {
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                let off = i * stride;
                out.push(u16::from_le_bytes(data[off..off + 2].try_into().unwrap()) as u32);
            }
            out
        }
        5121 => {
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                out.push(data[i * stride] as u32);
            }
            out
        }
        5125 => {
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                let off = i * stride;
                out.push(u32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
            }
            out
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_minimal_glb() {
        let mut bin = Vec::new();
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let indices: [u16; 3] = [0, 1, 2];
        bin.extend_from_slice(bytemuck::cast_slice(&positions));
        bin.extend_from_slice(bytemuck::cast_slice(&indices));
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json_str = r#"{
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [2,2,0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 6}
            ],
            "buffers": [{"byteLength": 44}]
        }"#;
        let mut json_bytes = json_str.as_bytes().to_vec();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let (root, bin_off, bin_len) = parse_glb_header_and_json(&glb).unwrap();
        assert_eq!(root.meshes.len(), 1);
        assert_eq!(bin_len, bin.len());
        let src = BinarySource::Buffers(vec![glb[bin_off..bin_off + bin_len].to_vec()]);
        let pos = read_positions(&root, &src, 0);
        assert_eq!(pos.len(), 3);
        assert_eq!(pos[1], [2.0, 0.0, 0.0]);
        let idx = read_indices(&root, &src, Some(1), 3);
        assert_eq!(idx, vec![0, 1, 2]);
    }

    #[test]
    fn test_sampler_wrap_and_emissive_parse() {
        let json_str = r#"{
            "asset": {"version": "2.0"},
            "samplers": [
                {"wrapS": 10497, "wrapT": 10497},
                {"wrapS": 33071, "wrapT": 33071}
            ],
            "textures": [
                {"sampler": 0, "source": 0},
                {"sampler": 1, "source": 0}
            ],
            "materials": [
                {
                    "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                    "emissiveFactor": [0.2, 0.5, 0.8]
                },
                {
                    "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}
                }
            ]
        }"#;
        let root: GltfRoot = serde_json::from_str(json_str).unwrap();
        assert_eq!(root.samplers.len(), 2);
        assert_eq!(root.samplers[1].wrap_s, Some(33071));
        assert_eq!(root.textures[0].sampler, Some(0));
        assert_eq!(root.materials[0].emissive_factor, Some([0.2, 0.5, 0.8]));
        let s0 = root.samplers.get(root.textures[0].sampler.unwrap()).unwrap();
        let s1 = root.samplers.get(root.textures[1].sampler.unwrap()).unwrap();
        assert!(!(s0.wrap_s == Some(33071) && s0.wrap_t == Some(33071)));
        assert!(s1.wrap_s == Some(33071) && s1.wrap_t == Some(33071));
    }
}
