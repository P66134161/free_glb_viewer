use crate::bc_compress::{PreparedTexture, TextureFormatKind};
use crate::camera::{Camera, Frustum};
use crate::gltf_parser::{AlphaMode, MaterialDesc};
use crate::loader::{CpuPrimitive, CpuTexture, ExtraVertexAttr, LoadEvent, LoadHandle, SceneMeta};
use glam::{DVec3, Mat4, Vec3};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::window::Window;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadingMode {
    Auto = 0,
    ForceLit = 1,
    Clay = 2,
    LodDebug = 3,
    Normals = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundPreset {
    StudioDark,
    StudioLight,
    Sky,
}

impl BackgroundPreset {
    pub fn colors(self) -> ([f32; 4], [f32; 4]) {
        match self {
            BackgroundPreset::StudioDark => ([0.015, 0.022, 0.036, 1.0], [0.042, 0.052, 0.075, 1.0]),
            BackgroundPreset::StudioLight => ([0.52, 0.56, 0.62, 1.0], [0.76, 0.78, 0.82, 1.0]),
            BackgroundPreset::Sky => ([0.06, 0.16, 0.36, 1.0], [0.42, 0.52, 0.64, 1.0]),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderSettings {
    pub shading_mode: ShadingMode,
    pub bg_preset: BackgroundPreset,
    pub auto_lod: bool,
    pub lod_quality: f32, // 0.3 .. 2.5 (higher = prefers finer LOD0)
    pub frustum_cull: bool,
    pub show_grid: bool,
    pub auto_rotate: bool,
    pub wireframe: bool,
    pub show_aabbs: bool,
    pub vsync: bool,
    pub exposure: f32,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            shading_mode: ShadingMode::Auto,
            bg_preset: BackgroundPreset::StudioDark,
            auto_lod: true,
            lod_quality: 1.0,
            frustum_cull: true,
            show_grid: true,
            auto_rotate: false,
            wireframe: false,
            show_aabbs: false,
            vsync: true,
            exposure: 1.0,
            sun_azimuth_deg: 42.0,
            sun_elevation_deg: 55.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct FrameStats {
    pub fps: f32,
    pub frame_ms: f32,
    pub rendered_tris: u64,
    pub visible_prims: usize,
    pub culled_prims: usize,
    pub lod_counts: [usize; 4],
    pub vram_geom_mb: f64,
    pub vram_tex_mb: f64,
    pub frame_history: VecDeque<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct LoadStatus {
    pub active: bool,
    pub finished: bool,
    pub file_name: String,
    pub file_size_bytes: u64,
    pub total_prims: usize,
    pub loaded_prims: usize,
    pub total_textures: usize,
    pub loaded_textures: usize,
    pub total_triangles: u64,
    pub total_vertices: u64,
    pub parse_ms: f64,
    pub geom_ms: f64,
    pub tex_ms: f64,
    pub total_ms: f64,
    pub error: Option<String>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniforms {
    view_proj: [f32; 16],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    params: [f32; 4],
    bg_top: [f32; 4],
    bg_bottom: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialUniforms {
    base_color: [f32; 4],
    emissive: [f32; 4],
    pbr_flags: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DrawUniforms {
    model: [f32; 16],
    lod_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

struct GpuLod {
    index_buffer: wgpu::Buffer,
    index_format: wgpu::IndexFormat,
    index_count: u32,
    tri_count: u32,
}

struct GpuPrimitive {
    pos_buf: wgpu::Buffer,
    uv_buf: wgpu::Buffer,
    extra_buf: Option<wgpu::Buffer>,
    lods: Vec<GpuLod>,
    model_matrix: [f32; 16],
    world_min: [f32; 3],
    world_max: [f32; 3],
    center: Vec3,
    radius: f32,
    material_idx: Option<usize>,
}

struct GpuMaterial {
    desc: MaterialDesc,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct GpuTexture {
    _texture: wgpu::Texture,
}

#[derive(Clone, Copy)]
struct DrawItem {
    prim_idx: usize,
    lod_idx: usize,
    mat_idx: usize, // usize::MAX -> default material
    dyn_offset: u32,
    pipe_key: u8,
    dist2: f32,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub size: winit::dpi::PhysicalSize<u32>,

    pub adapter_name: String,
    present_modes: Vec<wgpu::PresentMode>,
    pub supports_bc: bool,
    pub supports_wireframe: bool,
    pub max_tex_dim: u32,

    depth_view: wgpu::TextureView,
    sampler_repeat: wgpu::Sampler,
    sampler_clamp: wgpu::Sampler,
    default_tex_view: wgpu::TextureView,

    mat_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,

    frame_buf: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,

    draw_buf: wgpu::Buffer,
    draw_bg: wgpu::BindGroup,
    draw_stride: u32,
    draw_capacity: usize,
    draw_staging: Vec<u8>,

    default_mat_bg: wgpu::BindGroup,

    pipe_bg: wgpu::RenderPipeline,
    pipe_compact_cull: wgpu::RenderPipeline,
    pipe_compact_double: wgpu::RenderPipeline,
    pipe_full_cull: wgpu::RenderPipeline,
    pipe_full_double: wgpu::RenderPipeline,
    pipe_blend_compact: wgpu::RenderPipeline,
    pipe_blend_full: wgpu::RenderPipeline,
    pipe_wire_compact: Option<wgpu::RenderPipeline>,
    pipe_wire_full: Option<wgpu::RenderPipeline>,
    pipe_lines: wgpu::RenderPipeline,

    aabb_line_buf: Option<wgpu::Buffer>,
    aabb_line_count: u32,
    aabb_dirty: bool,
    grid_line_buf: Option<wgpu::Buffer>,
    grid_line_count: u32,

    primitives: Vec<GpuPrimitive>,
    materials: Vec<GpuMaterial>,
    textures: HashMap<usize, GpuTexture>,
    image_to_materials: HashMap<usize, Vec<usize>>,
    opaque_items: Vec<DrawItem>,
    blend_items: Vec<DrawItem>,

    geom_bytes: usize,
    tex_bytes: usize,

    pub egui_renderer: egui_wgpu::Renderer,
    pub load_handle: Option<LoadHandle>,
    pub load_status: LoadStatus,
    pub stats: FrameStats,
    pub pending_fit: bool,
    pub scene_bounds: Option<(glam::DVec3, glam::DVec3)>,

    last_frame_time: Instant,
    fps_accum_time: f32,
    fps_accum_frames: u32,
}

impl Renderer {
    pub fn new(window: Arc<Window>, vsync: bool) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create wgpu surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("Failed to find a suitable GPU adapter");

        let adapter_name = adapter.get_info().name;
        let adapter_features = adapter.features();
        let supports_bc = adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let supports_wireframe = adapter_features.contains(wgpu::Features::POLYGON_MODE_LINE);

        let mut required_features = wgpu::Features::empty();
        if supports_bc {
            required_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }
        if supports_wireframe {
            required_features |= wgpu::Features::POLYGON_MODE_LINE;
        }

        let limits = adapter.limits();
        let max_tex_dim = limits.max_texture_dimension_2d.min(2048);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("glb-viewer-device"),
                required_features,
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create wgpu device");

        let caps = surface.get_capabilities(&adapter);
        let present_modes = caps.present_modes.clone();
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let present_mode = Self::pick_present_mode(&present_modes, vsync);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let depth_view = Self::create_depth_view(&device, config.width, config.height);

        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aniso-sampler-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let sampler_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aniso-sampler-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let default_tex_view = Self::create_white_texture(&device, &queue);

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mat-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let draw_stride = limits
            .min_uniform_buffer_offset_alignment
            .max(std::mem::size_of::<DrawUniforms>() as u32)
            .next_power_of_two();

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("draw-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<DrawUniforms>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let (bg_top, bg_bottom) = BackgroundPreset::StudioDark.colors();
        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("frame-uniforms"),
            contents: bytemuck::bytes_of(&FrameUniforms {
                view_proj: Mat4::IDENTITY.to_cols_array(),
                camera_pos: [0.0; 4],
                sun_dir: [0.4, 0.8, 0.4, 0.0],
                params: [0.0, 1.0, 0.0, 0.0],
                bg_top,
                bg_bottom,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame-bg"),
            layout: &frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        let draw_capacity = 1024usize;
        let (draw_buf, draw_bg) =
            Self::create_draw_buffer(&device, &draw_bgl, draw_stride, draw_capacity);

        let default_mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("default-mat-buf"),
            contents: bytemuck::bytes_of(&MaterialUniforms {
                base_color: [0.85, 0.85, 0.85, 1.0],
                emissive: [0.0; 4],
                pbr_flags: [0.0, 0.85, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let default_mat_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("default-mat-bg"),
            layout: &mat_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: default_mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&default_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler_repeat),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("main-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main-pipeline-layout"),
            bind_group_layouts: &[&frame_bgl, &mat_bgl, &draw_bgl],
            push_constant_ranges: &[],
        });

        let line_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line-pipeline-layout"),
            bind_group_layouts: &[&frame_bgl],
            push_constant_ranges: &[],
        });

        let pipe_compact_cull = Self::create_mesh_pipeline(
            &device,
            &pipeline_layout,
            &shader,
            surface_format,
            false,
            Some(wgpu::Face::Back),
            false,
            wgpu::PolygonMode::Fill,
        );
        let pipe_compact_double = Self::create_mesh_pipeline(
            &device,
            &pipeline_layout,
            &shader,
            surface_format,
            false,
            None,
            false,
            wgpu::PolygonMode::Fill,
        );
        let pipe_full_cull = Self::create_mesh_pipeline(
            &device,
            &pipeline_layout,
            &shader,
            surface_format,
            true,
            Some(wgpu::Face::Back),
            false,
            wgpu::PolygonMode::Fill,
        );
        let pipe_full_double = Self::create_mesh_pipeline(
            &device,
            &pipeline_layout,
            &shader,
            surface_format,
            true,
            None,
            false,
            wgpu::PolygonMode::Fill,
        );
        let pipe_blend_compact = Self::create_mesh_pipeline(
            &device,
            &pipeline_layout,
            &shader,
            surface_format,
            false,
            None,
            true,
            wgpu::PolygonMode::Fill,
        );
        let pipe_blend_full = Self::create_mesh_pipeline(
            &device,
            &pipeline_layout,
            &shader,
            surface_format,
            true,
            None,
            true,
            wgpu::PolygonMode::Fill,
        );

        let (pipe_wire_compact, pipe_wire_full) = if supports_wireframe {
            (
                Some(Self::create_mesh_pipeline(
                    &device,
                    &pipeline_layout,
                    &shader,
                    surface_format,
                    false,
                    None,
                    false,
                    wgpu::PolygonMode::Line,
                )),
                Some(Self::create_mesh_pipeline(
                    &device,
                    &pipeline_layout,
                    &shader,
                    surface_format,
                    true,
                    None,
                    false,
                    wgpu::PolygonMode::Line,
                )),
            )
        } else {
            (None, None)
        };

        let pipe_bg = Self::create_bg_pipeline(
            &device,
            &line_pipeline_layout,
            &shader,
            surface_format,
        );

        let pipe_lines = Self::create_line_pipeline(
            &device,
            &line_pipeline_layout,
            &shader,
            surface_format,
        );

        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);

        Self {
            device,
            queue,
            surface,
            config,
            size,
            adapter_name,
            present_modes,
            supports_bc,
            supports_wireframe,
            max_tex_dim,
            depth_view,
            sampler_repeat,
            sampler_clamp,
            default_tex_view,
            mat_bgl,
            draw_bgl,
            frame_buf,
            frame_bg,
            draw_buf,
            draw_bg,
            draw_stride,
            draw_capacity,
            draw_staging: Vec::new(),
            default_mat_bg,
            pipe_bg,
            pipe_compact_cull,
            pipe_compact_double,
            pipe_full_cull,
            pipe_full_double,
            pipe_blend_compact,
            pipe_blend_full,
            pipe_wire_compact,
            pipe_wire_full,
            pipe_lines,
            aabb_line_buf: None,
            aabb_line_count: 0,
            aabb_dirty: false,
            grid_line_buf: None,
            grid_line_count: 0,
            primitives: Vec::new(),
            materials: Vec::new(),
            textures: HashMap::new(),
            image_to_materials: HashMap::new(),
            opaque_items: Vec::new(),
            blend_items: Vec::new(),
            geom_bytes: 0,
            tex_bytes: 0,
            egui_renderer,
            load_handle: None,
            load_status: LoadStatus::default(),
            stats: FrameStats::default(),
            pending_fit: false,
            scene_bounds: None,
            last_frame_time: Instant::now(),
            fps_accum_time: 0.0,
            fps_accum_frames: 0,
        }
    }

    fn pick_present_mode(modes: &[wgpu::PresentMode], vsync: bool) -> wgpu::PresentMode {
        if vsync {
            wgpu::PresentMode::Fifo
        } else if modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::Fifo
        }
    }

    pub fn set_vsync(&mut self, vsync: bool) {
        let new_mode = Self::pick_present_mode(&self.present_modes, vsync);
        if self.config.present_mode != new_mode {
            self.config.present_mode = new_mode;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn create_depth_view(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth-tex"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn create_white_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("default-white-tex"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn create_draw_buffer(
        device: &wgpu::Device,
        draw_bgl: &wgpu::BindGroupLayout,
        stride: u32,
        capacity: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let size = (stride as usize * capacity.max(1)) as u64;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("draw-dynamic-buf"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("draw-bg"),
            layout: draw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniforms>() as u64),
                }),
            }],
        });
        (buf, bg)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_mesh_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        color_format: wgpu::TextureFormat,
        full_vertex: bool,
        cull_mode: Option<wgpu::Face>,
        alpha_blend: bool,
        polygon_mode: wgpu::PolygonMode,
    ) -> wgpu::RenderPipeline {
        let pos_layout = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            }],
        };
        let uv_layout = wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x2,
            }],
        };
        let extra_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ExtraVertexAttr>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32,
                },
                wgpu::VertexAttribute {
                    offset: 4,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        };

        let mut buffers = vec![pos_layout, uv_layout];
        if full_vertex {
            buffers.push(extra_layout);
        }

        let blend = if alpha_blend {
            Some(wgpu::BlendState::ALPHA_BLENDING)
        } else {
            Some(wgpu::BlendState::REPLACE)
        };

        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(if full_vertex { "vs_full" } else { "vs_compact" }),
                buffers: &buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                polygon_mode,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: !alpha_blend,
                depth_compare: wgpu::CompareFunction::GreaterEqual, // Reverse-Z
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    fn create_bg_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        color_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bg-pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    fn create_line_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        color_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let vlayout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line-pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_line"),
                buffers: &[vlayout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    pub fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
            self.depth_view = Self::create_depth_view(&self.device, new_size.width, new_size.height);
        }
    }

    pub fn load_file(&mut self, path: &Path) {
        if let Some(prev) = self.load_handle.take() {
            prev.cancel();
        }
        self.primitives.clear();
        self.materials.clear();
        self.textures.clear();
        self.image_to_materials.clear();
        self.aabb_line_buf = None;
        self.aabb_line_count = 0;
        self.aabb_dirty = false;
        self.grid_line_buf = None;
        self.grid_line_count = 0;
        self.opaque_items.clear();
        self.blend_items.clear();
        self.geom_bytes = 0;
        self.tex_bytes = 0;
        self.scene_bounds = None;
        self.pending_fit = false;

        self.load_status = LoadStatus {
            active: true,
            finished: false,
            file_name: path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string(),
            ..Default::default()
        };

        let handle = crate::loader::start_loading(
            path.to_path_buf(),
            self.max_tex_dim,
            self.supports_bc,
        );
        self.load_handle = Some(handle);
    }

    /// Drains pending events from the background loader within `budget_ms` so the UI remains responsive.
    pub fn pump_loader(&mut self, budget_ms: f64) {
        let Some(handle) = self.load_handle.take() else {
            return;
        };

        let start = Instant::now();
        let mut keep_handle = true;

        while let Ok(ev) = handle.rx.try_recv() {
            match ev {
                LoadEvent::Meta(meta) => {
                    self.apply_meta(meta);
                }
                LoadEvent::Primitive(prim) => {
                    self.upload_primitive(prim);
                    self.load_status.loaded_prims += 1;
                    self.aabb_dirty = true;
                }
                LoadEvent::Texture(tex) => {
                    self.upload_texture(tex);
                    self.load_status.loaded_textures += 1;
                }
                LoadEvent::Finished {
                    parse_ms,
                    geom_ms,
                    tex_ms,
                    total_ms,
                } => {
                    self.load_status.active = false;
                    self.load_status.finished = true;
                    self.load_status.parse_ms = parse_ms;
                    self.load_status.geom_ms = geom_ms;
                    self.load_status.tex_ms = tex_ms;
                    self.load_status.total_ms = total_ms;
                    keep_handle = false;
                    break;
                }
                LoadEvent::Error(err) => {
                    self.load_status.active = false;
                    self.load_status.finished = true;
                    self.load_status.error = Some(err);
                    keep_handle = false;
                    break;
                }
            }

            if start.elapsed().as_secs_f64() * 1000.0 >= budget_ms {
                break;
            }
        }

        if keep_handle {
            self.load_handle = Some(handle);
        }

        self.stats.vram_geom_mb = self.geom_bytes as f64 / (1024.0 * 1024.0);
        self.stats.vram_tex_mb = self.tex_bytes as f64 / (1024.0 * 1024.0);
    }

    fn apply_meta(&mut self, meta: SceneMeta) {
        self.load_status.file_name = meta.file_name;
        self.load_status.file_size_bytes = meta.file_size_bytes;
        self.load_status.total_prims = meta.num_primitives;
        self.load_status.total_textures = meta.num_textures;
        self.load_status.total_triangles = meta.total_triangles;
        self.load_status.total_vertices = meta.total_vertices;
        self.load_status.parse_ms = meta.parse_ms;
        self.scene_bounds = Some((meta.scene_min, meta.scene_max));
        self.pending_fit = true;
        self.rebuild_grid_lines(meta.scene_min, meta.scene_max);

        self.materials.clear();
        self.image_to_materials.clear();
        for (mat_idx, desc) in meta.materials.into_iter().enumerate() {
            if let Some(img_idx) = desc.base_color_image {
                self.image_to_materials
                    .entry(img_idx)
                    .or_default()
                    .push(mat_idx);
            }
            let uniform_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mat-uniform"),
                contents: bytemuck::bytes_of(&MaterialUniforms {
                    base_color: desc.base_color,
                    emissive: [desc.emissive[0], desc.emissive[1], desc.emissive[2], 0.0],
                    pbr_flags: [
                        desc.metallic,
                        desc.roughness,
                        if desc.alpha_mode == AlphaMode::Mask {
                            desc.alpha_cutoff
                        } else {
                            0.0
                        },
                        if desc.unlit { 1.0 } else { 0.0 },
                    ],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let sampler = if desc.wrap_clamp {
                &self.sampler_clamp
            } else {
                &self.sampler_repeat
            };
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mat-bg"),
                layout: &self.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.default_tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            });
            self.materials.push(GpuMaterial {
                desc,
                uniform_buf,
                bind_group,
            });
        }
    }

    fn upload_primitive(&mut self, cpu: CpuPrimitive) {
        let pos_bytes = bytemuck::cast_slice(&cpu.positions);
        let uv_bytes = bytemuck::cast_slice(&cpu.uvs);

        let pos_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prim-pos"),
            contents: pos_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let uv_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prim-uv"),
            contents: uv_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });

        self.geom_bytes += pos_bytes.len() + uv_bytes.len();

        let extra_buf = cpu.extras.as_ref().map(|ex| {
            let bytes = bytemuck::cast_slice(ex);
            self.geom_bytes += bytes.len();
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("prim-extra"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });

        let mut lods = Vec::with_capacity(cpu.lods.len());
        for lvl in cpu.lods {
            let bytes = lvl.indices.as_bytes();
            self.geom_bytes += bytes.len();
            let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prim-idx"),
                contents: bytes,
                usage: wgpu::BufferUsages::INDEX,
            });
            lods.push(GpuLod {
                index_buffer,
                index_format: lvl.indices.index_format(),
                index_count: lvl.indices.count(),
                tri_count: lvl.tri_count,
            });
        }

        let mn = Vec3::from_array(cpu.world_min);
        let mx = Vec3::from_array(cpu.world_max);
        let center = (mn + mx) * 0.5;
        let radius = ((mx - mn) * 0.5).length().max(0.01);

        self.primitives.push(GpuPrimitive {
            pos_buf,
            uv_buf,
            extra_buf,
            lods,
            model_matrix: cpu.model_matrix,
            world_min: cpu.world_min,
            world_max: cpu.world_max,
            center,
            radius,
            material_idx: cpu.material_idx,
        });
    }

    fn upload_texture(&mut self, cpu: CpuTexture) {
        let prep: PreparedTexture = cpu.prepared;
        let tex_format = prep.format.to_wgpu();
        let mip_count = prep.mips.len() as u32;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gltf-tex"),
            size: wgpu::Extent3d {
                width: prep.width,
                height: prep.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: tex_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let mut mw = prep.width;
        let mut mh = prep.height;
        for (mip_idx, data) in prep.mips.iter().enumerate() {
            let bytes_per_row = match prep.format {
                TextureFormatKind::Bc1Srgb => (mw / 4) * 8,
                TextureFormatKind::Bc3Srgb => (mw / 4) * 16,
                TextureFormatKind::Rgba8Srgb => mw * 4,
            };
            let rows_per_image = if prep.format.is_compressed() {
                mh / 4
            } else {
                mh
            };

            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip_idx as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(rows_per_image),
                },
                wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
            );
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }

        let total_bytes = prep.total_bytes();
        self.tex_bytes += total_bytes;
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        if let Some(mat_indices) = self.image_to_materials.get(&cpu.image_idx) {
            for &mat_idx in mat_indices {
                if let Some(mat) = self.materials.get_mut(mat_idx) {
                    let sampler = if mat.desc.wrap_clamp {
                        &self.sampler_clamp
                    } else {
                        &self.sampler_repeat
                    };
                    mat.bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mat-bg-textured"),
                        layout: &self.mat_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: mat.uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                        ],
                    });
                }
            }
        }

        self.textures
            .insert(cpu.image_idx, GpuTexture { _texture: texture });
    }

    fn rebuild_grid_lines(&mut self, min: DVec3, max: DVec3) {
        let extent = max - min;
        let span = extent.x.max(extent.z).max(extent.length() * 0.5).max(1.0);
        let step_raw = (span * 1.6) / 16.0;
        let exp10 = 10.0f64.powf(step_raw.log10().floor());
        let frac = step_raw / exp10;
        let step = if frac <= 1.5 {
            exp10
        } else if frac <= 3.5 {
            2.0 * exp10
        } else if frac <= 7.5 {
            5.0 * exp10
        } else {
            10.0 * exp10
        };

        let half_lines = 10i32;
        let half_extent = (half_lines as f64 * step) as f32;
        let y = min.y as f32;
        let minor_col = [0.38, 0.44, 0.54, 0.22];
        let major_col = [0.46, 0.54, 0.66, 0.36];

        let mut verts = Vec::with_capacity(((half_lines * 2 + 1) as usize) * 4 + 6);
        for i in -half_lines..=half_lines {
            let offset = (i as f64 * step) as f32;
            let col = if i == 0 {
                continue;
            } else if i % 5 == 0 {
                major_col
            } else {
                minor_col
            };
            verts.push(LineVertex { pos: [-half_extent, y, offset], color: col });
            verts.push(LineVertex { pos: [half_extent, y, offset], color: col });
            verts.push(LineVertex { pos: [offset, y, -half_extent], color: col });
            verts.push(LineVertex { pos: [offset, y, half_extent], color: col });
        }

        // X (red), Z (blue), and subtle Y (green) origin axes
        let axis_y_h = (step as f32 * 3.0).min(half_extent * 0.35);
        verts.push(LineVertex { pos: [-half_extent, y, 0.0], color: [0.85, 0.28, 0.32, 0.55] });
        verts.push(LineVertex { pos: [half_extent, y, 0.0], color: [0.95, 0.35, 0.38, 0.80] });
        verts.push(LineVertex { pos: [0.0, y, -half_extent], color: [0.28, 0.55, 0.92, 0.55] });
        verts.push(LineVertex { pos: [0.0, y, half_extent], color: [0.35, 0.65, 0.98, 0.80] });
        verts.push(LineVertex { pos: [0.0, y, 0.0], color: [0.35, 0.85, 0.45, 0.70] });
        verts.push(LineVertex { pos: [0.0, y + axis_y_h, 0.0], color: [0.35, 0.85, 0.45, 0.70] });

        self.grid_line_count = verts.len() as u32;
        self.grid_line_buf = Some(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("grid-lines"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            },
        ));
    }

    fn rebuild_aabb_lines(&mut self) {
        if !self.aabb_dirty {
            return;
        }
        self.aabb_dirty = false;
        if self.primitives.is_empty() {
            self.aabb_line_buf = None;
            self.aabb_line_count = 0;
            return;
        }
        let col = [0.25, 0.85, 1.0, 0.45];
        let mut verts = Vec::with_capacity(self.primitives.len() * 24);
        for p in &self.primitives {
            let mn = p.world_min;
            let mx = p.world_max;
            let c = [
                [mn[0], mn[1], mn[2]],
                [mx[0], mn[1], mn[2]],
                [mx[0], mx[1], mn[2]],
                [mn[0], mx[1], mn[2]],
                [mn[0], mn[1], mx[2]],
                [mx[0], mn[1], mx[2]],
                [mx[0], mx[1], mx[2]],
                [mn[0], mx[1], mx[2]],
            ];
            let edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ];
            for (a, b) in edges {
                verts.push(LineVertex { pos: c[a], color: col });
                verts.push(LineVertex { pos: c[b], color: col });
            }
        }
        self.aabb_line_count = verts.len() as u32;
        self.aabb_line_buf = Some(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("aabb-lines"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            },
        ));
    }

    fn prepare_scene_pass(
        &mut self,
        camera: &Camera,
        settings: &RenderSettings,
        width: u32,
        height: u32,
    ) {
        let aspect = (width.max(1) as f64) / (height.max(1) as f64);
        let vp_d = camera.view_proj_matrix(aspect);
        let frustum = Frustum::from_view_proj(vp_d);

        let az = settings.sun_azimuth_deg.to_radians();
        let el = settings.sun_elevation_deg.to_radians();
        let sun_dir = Vec3::new(
            el.cos() * az.cos(),
            el.sin(),
            el.cos() * az.sin(),
        )
        .normalize();

        let eye = camera.eye_position().as_vec3();
        let (bg_top, bg_bottom) = settings.bg_preset.colors();
        let frame_u = FrameUniforms {
            view_proj: vp_d.as_mat4().to_cols_array(),
            camera_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            params: [settings.shading_mode as u32 as f32, settings.exposure, 0.0, 0.0],
            bg_top,
            bg_bottom,
        };
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_u));

        let lod_colors: [[f32; 4]; 4] = [
            [0.2, 0.95, 0.35, 1.0],  // LOD0: green
            [0.95, 0.85, 0.2, 1.0],  // LOD1: yellow
            [0.98, 0.48, 0.15, 1.0], // LOD2: orange
            [0.95, 0.2, 0.25, 1.0],  // LOD3: red
        ];

        self.opaque_items.clear();
        self.blend_items.clear();
        let mut culled = 0usize;
        let mut rendered_tris = 0u64;
        let mut lod_counts = [0usize; 4];

        let vh = height.max(1) as f32;
        let qual = settings.lod_quality.max(0.15);

        let mut draw_count = 0usize;
        for (prim_idx, prim) in self.primitives.iter().enumerate() {
            if prim.lods.is_empty() {
                continue;
            }
            if settings.frustum_cull && !frustum.intersects_aabb(prim.world_min, prim.world_max) {
                culled += 1;
                continue;
            }

            let lod_idx = if !settings.auto_lod || prim.lods.len() == 1 {
                0
            } else {
                let px = camera.project_diameter_px(prim.center, prim.radius, vh) * qual;
                let desired = if px >= 320.0 {
                    0
                } else if px >= 135.0 {
                    1
                } else if px >= 55.0 {
                    2
                } else {
                    3
                };
                desired.min(prim.lods.len() - 1)
            };

            lod_counts[lod_idx.min(3)] += 1;
            rendered_tris += prim.lods[lod_idx].tri_count as u64;

            let mat_idx = prim.material_idx.unwrap_or(usize::MAX);
            let (is_blend, double_sided) = self
                .materials
                .get(mat_idx)
                .map(|m| (m.desc.alpha_mode == AlphaMode::Blend, m.desc.double_sided))
                .unwrap_or((false, false));

            let has_extra = prim.extra_buf.is_some();
            let pipe_key = if is_blend {
                if has_extra { 7 } else { 6 }
            } else if settings.wireframe {
                if has_extra { 5 } else { 4 }
            } else if has_extra {
                if double_sided { 3 } else { 2 }
            } else if double_sided {
                1
            } else {
                0
            };

            let dyn_offset = (draw_count as u32) * self.draw_stride;
            draw_count += 1;

            let item = DrawItem {
                prim_idx,
                lod_idx,
                mat_idx,
                dyn_offset,
                pipe_key,
                dist2: (prim.center - eye).length_squared(),
            };
            if is_blend {
                self.blend_items.push(item);
            } else {
                self.opaque_items.push(item);
            }
        }

        // Sort opaque draws by pipeline & material to minimize GPU state changes,
        // and blend draws back-to-front for correct alpha compositing.
        self.opaque_items
            .sort_unstable_by_key(|it| (it.pipe_key, it.mat_idx));
        self.blend_items
            .sort_unstable_by(|a, b| b.dist2.total_cmp(&a.dist2));

        if draw_count > self.draw_capacity {
            let new_cap = draw_count.next_power_of_two();
            let (buf, bg) =
                Self::create_draw_buffer(&self.device, &self.draw_bgl, self.draw_stride, new_cap);
            self.draw_buf = buf;
            self.draw_bg = bg;
            self.draw_capacity = new_cap;
        }

        if draw_count > 0 {
            let needed = draw_count * self.draw_stride as usize;
            if self.draw_staging.len() < needed {
                self.draw_staging.resize(needed, 0);
            }
            for item in self.opaque_items.iter().chain(self.blend_items.iter()) {
                let prim = &self.primitives[item.prim_idx];
                let du = DrawUniforms {
                    model: prim.model_matrix,
                    lod_color: lod_colors[item.lod_idx.min(3)],
                };
                let off = item.dyn_offset as usize;
                let bytes = bytemuck::bytes_of(&du);
                self.draw_staging[off..off + bytes.len()].copy_from_slice(bytes);
            }
            self.queue
                .write_buffer(&self.draw_buf, 0, &self.draw_staging[..needed]);
        }

        if settings.show_aabbs {
            self.rebuild_aabb_lines();
        }

        self.stats.rendered_tris = rendered_tris;
        self.stats.visible_prims = draw_count;
        self.stats.culled_prims = culled;
        self.stats.lod_counts = lod_counts;
    }

    fn pipeline_for_key(&self, key: u8) -> &wgpu::RenderPipeline {
        match key {
            0 => &self.pipe_compact_cull,
            1 => &self.pipe_compact_double,
            2 => &self.pipe_full_cull,
            3 => &self.pipe_full_double,
            4 => self.pipe_wire_compact.as_ref().unwrap_or(&self.pipe_compact_double),
            5 => self.pipe_wire_full.as_ref().unwrap_or(&self.pipe_full_double),
            6 => &self.pipe_blend_compact,
            _ => &self.pipe_blend_full,
        }
    }

    fn encode_scene_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        settings: &RenderSettings,
    ) {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.04,
                        g: 0.05,
                        b: 0.07,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0), // Reverse-Z clear to far=0.0
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        rpass.set_bind_group(0, &self.frame_bg, &[]);

        // Studio background gradient
        rpass.set_pipeline(&self.pipe_bg);
        rpass.draw(0..3, 0..1);

        let mut last_pipe: Option<u8> = None;
        let mut last_mat: Option<usize> = None;

        for item in &self.opaque_items {
            let prim = &self.primitives[item.prim_idx];
            let lod = &prim.lods[item.lod_idx];

            if last_pipe != Some(item.pipe_key) {
                rpass.set_pipeline(self.pipeline_for_key(item.pipe_key));
                last_pipe = Some(item.pipe_key);
            }
            if last_mat != Some(item.mat_idx) {
                let mat_bg = self
                    .materials
                    .get(item.mat_idx)
                    .map(|m| &m.bind_group)
                    .unwrap_or(&self.default_mat_bg);
                rpass.set_bind_group(1, mat_bg, &[]);
                last_mat = Some(item.mat_idx);
            }

            rpass.set_bind_group(2, &self.draw_bg, &[item.dyn_offset]);
            rpass.set_vertex_buffer(0, prim.pos_buf.slice(..));
            rpass.set_vertex_buffer(1, prim.uv_buf.slice(..));
            if let Some(ex) = &prim.extra_buf {
                rpass.set_vertex_buffer(2, ex.slice(..));
            }
            rpass.set_index_buffer(lod.index_buffer.slice(..), lod.index_format);
            rpass.draw_indexed(0..lod.index_count, 0, 0..1);
        }

        if settings.show_grid {
            if let Some(buf) = &self.grid_line_buf {
                if self.grid_line_count > 0 {
                    rpass.set_pipeline(&self.pipe_lines);
                    rpass.set_bind_group(0, &self.frame_bg, &[]);
                    rpass.set_vertex_buffer(0, buf.slice(..));
                    rpass.draw(0..self.grid_line_count, 0..1);
                    last_pipe = None;
                }
            }
        }

        for item in &self.blend_items {
            let prim = &self.primitives[item.prim_idx];
            let lod = &prim.lods[item.lod_idx];

            if last_pipe != Some(item.pipe_key) {
                rpass.set_pipeline(self.pipeline_for_key(item.pipe_key));
                last_pipe = Some(item.pipe_key);
            }
            if last_mat != Some(item.mat_idx) {
                let mat_bg = self
                    .materials
                    .get(item.mat_idx)
                    .map(|m| &m.bind_group)
                    .unwrap_or(&self.default_mat_bg);
                rpass.set_bind_group(1, mat_bg, &[]);
                last_mat = Some(item.mat_idx);
            }

            rpass.set_bind_group(2, &self.draw_bg, &[item.dyn_offset]);
            rpass.set_vertex_buffer(0, prim.pos_buf.slice(..));
            rpass.set_vertex_buffer(1, prim.uv_buf.slice(..));
            if let Some(ex) = &prim.extra_buf {
                rpass.set_vertex_buffer(2, ex.slice(..));
            }
            rpass.set_index_buffer(lod.index_buffer.slice(..), lod.index_format);
            rpass.draw_indexed(0..lod.index_count, 0, 0..1);
        }

        if settings.show_aabbs {
            if let Some(buf) = &self.aabb_line_buf {
                if self.aabb_line_count > 0 {
                    rpass.set_pipeline(&self.pipe_lines);
                    rpass.set_bind_group(0, &self.frame_bg, &[]);
                    rpass.set_vertex_buffer(0, buf.slice(..));
                    rpass.draw(0..self.aabb_line_count, 0..1);
                }
            }
        }
    }

    pub fn render(
        &mut self,
        camera: &Camera,
        settings: &RenderSettings,
        egui_ctx: &egui::Context,
        egui_output: egui::FullOutput,
        window: &Window,
    ) -> Result<(), wgpu::SurfaceError> {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame_time).as_secs_f32();
        self.last_frame_time = now;
        if self.stats.frame_history.len() >= 90 {
            self.stats.frame_history.pop_front();
        }
        self.stats.frame_history.push_back((dt * 1000.0).min(100.0));

        self.fps_accum_time += dt;
        self.fps_accum_frames += 1;
        if self.fps_accum_time >= 0.25 {
            self.stats.fps = (self.fps_accum_frames as f32) / self.fps_accum_time;
            self.stats.frame_ms = (self.fps_accum_time * 1000.0) / (self.fps_accum_frames as f32);
            self.fps_accum_time = 0.0;
            self.fps_accum_frames = 0;
        }

        let output = self.surface.get_current_texture()?;
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        self.prepare_scene_pass(camera, settings, self.config.width, self.config.height);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("main-encoder"),
            });

        self.encode_scene_pass(&mut encoder, &view, &self.depth_view, settings);

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: window.scale_factor() as f32,
        };

        let paint_jobs = egui_ctx.tessellate(egui_output.shapes, egui_output.pixels_per_point);
        for (id, delta) in &egui_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_desc,
        );

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            self.egui_renderer
                .render(&mut rpass_static, &paint_jobs, &screen_desc);
        }

        for id in &egui_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
    }

    fn create_offscreen_target(&self, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("screenshot-color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = Self::create_depth_view(&self.device, w, h);
        (color_tex, color_view, depth_view)
    }

    fn finish_offscreen_png(
        &self,
        mut encoder: wgpu::CommandEncoder,
        color_tex: &wgpu::Texture,
        w: u32,
        h: u32,
        path: &Path,
    ) -> Result<(), String> {
        let unpadded_row = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = ((unpadded_row + align - 1) / align) * align;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("screenshot-staging"),
            size: (padded_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = crossbeam_channel::bounded(1);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("{:?}", e))?;

        let mapped = slice.get_mapped_range();
        let is_bgra = matches!(
            self.config.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            let src_row = &mapped[y * padded_row as usize..y * padded_row as usize + unpadded_row as usize];
            let dst_row = &mut rgba[y * unpadded_row as usize..(y + 1) * unpadded_row as usize];
            if is_bgra {
                for x in 0..w as usize {
                    let i = x * 4;
                    dst_row[i] = src_row[i + 2];
                    dst_row[i + 1] = src_row[i + 1];
                    dst_row[i + 2] = src_row[i];
                    dst_row[i + 3] = 255;
                }
            } else {
                dst_row.copy_from_slice(src_row);
                for x in 0..w as usize {
                    dst_row[x * 4 + 3] = 255;
                }
            }
        }
        drop(mapped);
        staging.unmap();

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8)
            .map_err(|e| format!("Failed to save screenshot: {}", e))?;
        Ok(())
    }

    pub fn capture_screenshot(
        &mut self,
        camera: &Camera,
        settings: &RenderSettings,
        path: &Path,
    ) -> Result<(), String> {
        let w = self.config.width.max(1);
        let h = self.config.height.max(1);
        let (color_tex, color_view, depth_view) = self.create_offscreen_target(w, h);
        self.prepare_scene_pass(camera, settings, w, h);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("screenshot-encoder"),
            });
        self.encode_scene_pass(&mut encoder, &color_view, &depth_view, settings);
        self.finish_offscreen_png(encoder, &color_tex, w, h, path)
    }

    /// Captures the 3D scene together with the full egui studio UI overlay into a PNG file.
    pub fn capture_ui_screenshot(
        &mut self,
        camera: &Camera,
        settings: &RenderSettings,
        egui_ctx: &egui::Context,
        egui_output: egui::FullOutput,
        pixels_per_point: f32,
        path: &Path,
    ) -> Result<(), String> {
        let w = self.config.width.max(1);
        let h = self.config.height.max(1);
        let (color_tex, color_view, depth_view) = self.create_offscreen_target(w, h);
        self.prepare_scene_pass(camera, settings, w, h);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ui-screenshot-encoder"),
            });
        self.encode_scene_pass(&mut encoder, &color_view, &depth_view, settings);

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point,
        };
        let paint_jobs = egui_ctx.tessellate(egui_output.shapes, egui_output.pixels_per_point);
        for (id, delta) in &egui_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui-screenshot-egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            self.egui_renderer
                .render(&mut rpass_static, &paint_jobs, &screen_desc);
        }
        for id in &egui_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.finish_offscreen_png(encoder, &color_tex, w, h, path)
    }
}
