use crate::bc_compress::{prepare_texture, PreparedTexture};
use crate::gltf_parser::{
    read_colors_rgba8, read_indices, read_normals_oct, read_positions, read_uvs, transform_aabb,
    MaterialDesc, ParsedModel,
};
use crate::lod::{generate_lods, LodLevel};
use crossbeam_channel::{bounded, Receiver, Sender};
use glam::{DMat4, DVec3};
use rayon::prelude::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExtraVertexAttr {
    pub normal_oct: u32,
    pub color_rgba8: u32,
}

pub struct SceneMeta {
    pub file_name: String,
    pub file_size_bytes: u64,
    pub num_primitives: usize,
    pub num_textures: usize,
    pub total_triangles: u64,
    pub total_vertices: u64,
    pub scene_min: DVec3,
    pub scene_max: DVec3,
    pub materials: Vec<MaterialDesc>,
    pub parse_ms: f64,
}

pub struct CpuPrimitive {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub extras: Option<Vec<ExtraVertexAttr>>,
    pub lods: Vec<LodLevel>,
    pub model_matrix: [f32; 16],
    pub world_min: [f32; 3],
    pub world_max: [f32; 3],
    pub material_idx: Option<usize>,
}

pub struct CpuTexture {
    pub image_idx: usize,
    pub prepared: PreparedTexture,
}

pub enum LoadEvent {
    Meta(SceneMeta),
    Primitive(CpuPrimitive),
    Texture(CpuTexture),
    Finished {
        parse_ms: f64,
        geom_ms: f64,
        tex_ms: f64,
        total_ms: f64,
    },
    Error(String),
}

pub struct LoadHandle {
    pub rx: Receiver<LoadEvent>,
    pub cancel: Arc<AtomicBool>,
}

impl LoadHandle {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

pub fn start_loading(path: PathBuf, max_tex_dim: u32, use_bc: bool) -> LoadHandle {
    // Bounded channel limits peak RAM during 1GB+ streaming so CPU never races way ahead of GPU upload.
    let (tx, rx): (Sender<LoadEvent>, Receiver<LoadEvent>) = bounded(32);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel);

    std::thread::Builder::new()
        .name("glb-loader".to_string())
        .spawn(move || {
            let total_start = Instant::now();
            let parse_start = Instant::now();
            let model = match ParsedModel::open(&path) {
                Ok(m) => m,
                Err(e) => {
                    let _ = tx.send(LoadEvent::Error(e));
                    return;
                }
            };
            let parse_ms = parse_start.elapsed().as_secs_f64() * 1000.0;

            if cancel_clone.load(Ordering::Relaxed) {
                return;
            }

            let rebased_min = model.scene_min - model.scene_center;
            let rebased_max = model.scene_max - model.scene_center;

            let file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.glb")
                .to_string();

            let meta = SceneMeta {
                file_name,
                file_size_bytes: model.file_size_bytes,
                num_primitives: model.primitives.len(),
                num_textures: model.images.len(),
                total_triangles: model.total_triangles,
                total_vertices: model.total_vertices,
                scene_min: rebased_min,
                scene_max: rebased_max,
                materials: model.materials.clone(),
                parse_ms,
            };

            if tx.send(LoadEvent::Meta(meta)).is_err() {
                return;
            }

            // Stream geometry+LODs and texture decode+BC compression concurrently so CPU cores stay saturated.
            let center_shift = DMat4::from_translation(-model.scene_center);
            let model_ref = &model;
            let num_images = model.images.len();

            let (geom_ms, tex_ms) = rayon::join(
                || {
                    let geom_start = Instant::now();
                    let _ = model_ref.primitives.par_iter().try_for_each(|prim| {
                        if cancel_clone.load(Ordering::Relaxed) {
                            return Err(());
                        }

                        let mut positions = read_positions(&model_ref.root, &model_ref.binary, prim.pos_accessor);
                        let vert_count = positions.len();
                        let uvs = read_uvs(&model_ref.root, &model_ref.binary, prim.uv_accessor, vert_count);
                        let normals = read_normals_oct(&model_ref.root, &model_ref.binary, prim.normal_accessor);
                        let colors = read_colors_rgba8(&model_ref.root, &model_ref.binary, prim.color_accessor);

                        let extras = if normals.is_some() || colors.is_some() {
                            let mut ex = Vec::with_capacity(vert_count);
                            for i in 0..vert_count {
                                ex.push(ExtraVertexAttr {
                                    normal_oct: normals.as_ref().and_then(|n| n.get(i).copied()).unwrap_or(0),
                                    color_rgba8: colors.as_ref().and_then(|c| c.get(i).copied()).unwrap_or(0xFFFF_FFFF),
                                });
                            }
                            Some(ex)
                        } else {
                            None
                        };

                        let indices = read_indices(
                            &model_ref.root,
                            &model_ref.binary,
                            prim.indices_accessor,
                            vert_count,
                        );

                        let lods = generate_lods(&positions, &indices, prim.local_min, prim.local_max);

                        // If raw vertex coords are huge (> 50k), rebase positions around primitive local center
                        // in f64 before casting to f32 so jitter never occurs even for ECEF / UTM coordinates.
                        let max_local_coord = prim
                            .local_min
                            .iter()
                            .chain(prim.local_max.iter())
                            .fold(0.0f32, |acc, &v| acc.max(v.abs()));

                        let (rebased_world_mat, world_min_d, world_max_d) = if max_local_coord > 50_000.0 {
                            let local_center = DVec3::new(
                                (prim.local_min[0] as f64 + prim.local_max[0] as f64) * 0.5,
                                (prim.local_min[1] as f64 + prim.local_max[1] as f64) * 0.5,
                                (prim.local_min[2] as f64 + prim.local_max[2] as f64) * 0.5,
                            );
                            for p in &mut positions {
                                p[0] = (p[0] as f64 - local_center.x) as f32;
                                p[1] = (p[1] as f64 - local_center.y) as f32;
                                p[2] = (p[2] as f64 - local_center.z) as f32;
                            }
                            let mat = center_shift * prim.world_matrix * DMat4::from_translation(local_center);
                            let shifted_min = [
                                (prim.local_min[0] as f64 - local_center.x) as f32,
                                (prim.local_min[1] as f64 - local_center.y) as f32,
                                (prim.local_min[2] as f64 - local_center.z) as f32,
                            ];
                            let shifted_max = [
                                (prim.local_max[0] as f64 - local_center.x) as f32,
                                (prim.local_max[1] as f64 - local_center.y) as f32,
                                (prim.local_max[2] as f64 - local_center.z) as f32,
                            ];
                            let (wmn, wmx) = transform_aabb(mat, shifted_min, shifted_max);
                            (mat, wmn, wmx)
                        } else {
                            let mat = center_shift * prim.world_matrix;
                            let wmn = prim.world_min - model_ref.scene_center;
                            let wmx = prim.world_max - model_ref.scene_center;
                            (mat, wmn, wmx)
                        };

                        let cpu_prim = CpuPrimitive {
                            positions,
                            uvs,
                            extras,
                            lods,
                            model_matrix: rebased_world_mat.as_mat4().to_cols_array(),
                            world_min: [world_min_d.x as f32, world_min_d.y as f32, world_min_d.z as f32],
                            world_max: [world_max_d.x as f32, world_max_d.y as f32, world_max_d.z as f32],
                            material_idx: prim.material_idx,
                        };

                        tx.send(LoadEvent::Primitive(cpu_prim)).map_err(|_| ())
                    });
                    geom_start.elapsed().as_secs_f64() * 1000.0
                },
                || {
                    let tex_start = Instant::now();
                    let _ = (0..num_images).into_par_iter().try_for_each(|img_idx| {
                        if cancel_clone.load(Ordering::Relaxed) {
                            return Err(());
                        }
                        let Some(raw) = model_ref.read_image_bytes(img_idx) else {
                            return Ok(());
                        };
                        let Ok(dyn_img) = image::load_from_memory(&raw) else {
                            return Ok(());
                        };
                        let rgba = dyn_img.to_rgba8();
                        let (w, h) = rgba.dimensions();
                        let prepared = prepare_texture(rgba.as_raw(), w, h, max_tex_dim, use_bc);
                        tx.send(LoadEvent::Texture(CpuTexture {
                            image_idx: img_idx,
                            prepared,
                        }))
                        .map_err(|_| ())
                    });
                    tex_start.elapsed().as_secs_f64() * 1000.0
                },
            );

            if cancel_clone.load(Ordering::Relaxed) {
                return;
            }
            let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
            let _ = tx.send(LoadEvent::Finished {
                parse_ms,
                geom_ms,
                tex_ms,
                total_ms,
            });
        })
        .expect("failed to spawn loader thread");

    LoadHandle { rx, cancel }
}
