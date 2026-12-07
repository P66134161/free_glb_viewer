#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bc_compress;
mod camera;
mod gltf_parser;
mod loader;
mod lod;
mod renderer;
mod ui;

use crate::camera::{Camera, CameraMode};
use crate::renderer::{RenderSettings, Renderer};
use crate::ui::UiAction;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct CliArgs {
    model_path: Option<PathBuf>,
    benchmark_dir: Option<PathBuf>,
    ui_screenshot: Option<PathBuf>,
}

fn parse_cli() -> CliArgs {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path = None;
    let mut benchmark_dir = None;
    let mut ui_screenshot = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--benchmark" && i + 1 < args.len() {
            benchmark_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if args[i] == "--ui-screenshot" && i + 1 < args.len() {
            ui_screenshot = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if model_path.is_none() && !args[i].starts_with("--") {
            model_path = Some(PathBuf::from(&args[i]));
            i += 1;
        } else {
            i += 1;
        }
    }
    CliArgs {
        model_path,
        benchmark_dir,
        ui_screenshot,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchStage {
    WaitingLoad,
    Stage1OverviewAutoLod,
    Stage2CloseupAutoLod,
    Stage3FullLod0,
    Done,
}

struct BenchmarkRunner {
    out_dir: PathBuf,
    stage: BenchStage,
    frame_in_stage: usize,
    stage_start: Instant,
    warmup_frames: usize,
    measure_frames: usize,
}

impl BenchmarkRunner {
    fn new(out_dir: PathBuf) -> Self {
        Self {
            out_dir,
            stage: BenchStage::WaitingLoad,
            frame_in_stage: 0,
            stage_start: Instant::now(),
            warmup_frames: 30,
            measure_frames: 90,
        }
    }
}

struct App {
    cli: CliArgs,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    camera: Camera,
    settings: RenderSettings,
    show_panel: bool,
    current_file: Option<PathBuf>,
    recent_files: Vec<PathBuf>,
    hovered_file: bool,
    status_toast: Option<(String, Instant)>,

    pressed_keys: HashSet<KeyCode>,
    left_drag: bool,
    right_drag: bool,
    last_cursor: Option<(f64, f64)>,
    last_tick: Instant,
    bench: Option<BenchmarkRunner>,
    ui_shot_frames: usize,
}

impl App {
    fn new(cli: CliArgs) -> Self {
        let egui_ctx = egui::Context::default();
        ui::install_cjk_fonts(&egui_ctx);
        ui::apply_studio_theme(&egui_ctx);
        let bench = cli.benchmark_dir.clone().map(BenchmarkRunner::new);
        Self {
            cli,
            window: None,
            renderer: None,
            egui_ctx,
            egui_state: None,
            camera: Camera::default(),
            settings: RenderSettings::default(),
            show_panel: true,
            current_file: None,
            recent_files: Vec::new(),
            hovered_file: false,
            status_toast: None,
            pressed_keys: HashSet::new(),
            left_drag: false,
            right_drag: false,
            last_cursor: None,
            last_tick: Instant::now(),
            bench,
            ui_shot_frames: 0,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), Instant::now()));
    }

    fn open_model(&mut self, path: PathBuf) {
        if let Some(renderer) = &mut self.renderer {
            self.status_toast = None;
            self.current_file = Some(path.clone());
            self.recent_files.retain(|p| p != &path);
            self.recent_files.insert(0, path.clone());
            self.recent_files.truncate(5);
            if let Some(window) = &self.window {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model");
                window.set_title(&format!("Free GLB Viewer — {name}"));
            }
            renderer.load_file(&path);
        }
    }

    fn quick_screenshot_path() -> PathBuf {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        PathBuf::from(format!("screenshot_{ts}.png"))
    }

    fn handle_ui_action(&mut self, action: UiAction) {
        match action {
            UiAction::None => {}
            UiAction::OpenFileDialog => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("glTF / GLB", &["glb", "gltf"])
                    .pick_file()
                {
                    self.open_model(path);
                }
            }
            UiAction::OpenPath(path) => {
                self.open_model(path);
            }
            UiAction::ReloadCurrent => {
                if let Some(path) = self.current_file.clone() {
                    self.open_model(path);
                }
            }
            UiAction::FitCamera => {
                if let Some(r) = &self.renderer {
                    if let Some((mn, mx)) = r.scene_bounds {
                        self.camera.fit_bounds(mn, mx);
                    }
                }
            }
            UiAction::PresetTop => self.camera.set_preset_top(),
            UiAction::PresetFront => self.camera.set_preset_front(),
            UiAction::PresetSide => self.camera.set_preset_side(),
            UiAction::PresetIso => self.camera.set_preset_iso(),
            UiAction::ToggleVsync(v) => {
                if let Some(r) = &mut self.renderer {
                    r.set_vsync(v);
                }
            }
            UiAction::QuickScreenshot => {
                let path = Self::quick_screenshot_path();
                self.handle_ui_action(UiAction::SaveScreenshot(path));
            }
            UiAction::SaveScreenshot(path) => {
                if let Some(r) = &mut self.renderer {
                    match r.capture_screenshot(&self.camera, &self.settings, &path) {
                        Ok(()) => {
                            self.set_toast(format!("已儲存截圖: {}", path.display()));
                        }
                        Err(e) => {
                            self.set_toast(format!("截圖失敗: {e}"));
                        }
                    }
                }
            }
        }
    }

    fn step_benchmark(&mut self, event_loop: &ActiveEventLoop) {
        let Some(bench) = self.bench.as_mut() else {
            return;
        };
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };

        match bench.stage {
            BenchStage::WaitingLoad => {
                if renderer.load_status.finished {
                    if let Some(err) = &renderer.load_status.error {
                        eprintln!("BENCHMARK LOAD ERROR: {err}");
                        event_loop.exit();
                        return;
                    }
                    println!("=== BENCHMARK LOAD COMPLETE ===");
                    println!(
                        "File: {} ({:.2} GB)",
                        renderer.load_status.file_name,
                        renderer.load_status.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    println!(
                        "Primitives: {}/{}, Textures: {}/{}, Total Tris: {}, Total Verts: {}",
                        renderer.load_status.loaded_prims,
                        renderer.load_status.total_prims,
                        renderer.load_status.loaded_textures,
                        renderer.load_status.total_textures,
                        renderer.load_status.total_triangles,
                        renderer.load_status.total_vertices
                    );
                    println!(
                        "Load Time: total={:.1} ms (parse={:.1} ms, geom+LOD={:.1} ms, tex+BC={:.1} ms)",
                        renderer.load_status.total_ms,
                        renderer.load_status.parse_ms,
                        renderer.load_status.geom_ms,
                        renderer.load_status.tex_ms
                    );
                    println!(
                        "VRAM Usage: geom={:.1} MB, tex={:.1} MB, total={:.1} MB",
                        renderer.stats.vram_geom_mb,
                        renderer.stats.vram_tex_mb,
                        renderer.stats.vram_geom_mb + renderer.stats.vram_tex_mb
                    );

                    if let Some((mn, mx)) = renderer.scene_bounds {
                        self.camera.fit_bounds(mn, mx);
                        self.camera.snap();
                    }
                    self.settings.auto_lod = true;
                    self.settings.vsync = false;
                    renderer.set_vsync(false);
                    bench.stage = BenchStage::Stage1OverviewAutoLod;
                    bench.frame_in_stage = 0;
                    bench.warmup_frames = 30;
                    bench.measure_frames = 90;
                }
            }
            BenchStage::Stage1OverviewAutoLod => {
                if bench.frame_in_stage == bench.warmup_frames {
                    bench.stage_start = Instant::now();
                }
                bench.frame_in_stage += 1;
                if bench.frame_in_stage >= bench.warmup_frames + bench.measure_frames {
                    let secs = bench.stage_start.elapsed().as_secs_f64();
                    let fps = bench.measure_frames as f64 / secs;
                    println!(
                        "Stage 1 (Overview, Auto LOD ON): {:.1} FPS ({:.2} ms/frame) | Visible={}/{} | RenderedTris={} | LODs={:?}",
                        fps,
                        (secs * 1000.0) / bench.measure_frames as f64,
                        renderer.stats.visible_prims,
                        renderer.load_status.loaded_prims,
                        renderer.stats.rendered_tris,
                        renderer.stats.lod_counts
                    );
                    let shot = bench.out_dir.join("overview.png");
                    if let Err(e) = renderer.capture_screenshot(&self.camera, &self.settings, &shot) {
                        eprintln!("Screenshot overview failed: {e}");
                    } else {
                        println!("Saved screenshot: {}", shot.display());
                    }

                    // Zoom in 8x for closeup
                    self.camera.distance *= 0.12;
                    self.camera.pitch = 0.42;
                    self.camera.desired_distance = self.camera.distance;
                    self.camera.desired_pitch = self.camera.pitch;
                    self.camera.snap();
                    bench.stage = BenchStage::Stage2CloseupAutoLod;
                    bench.frame_in_stage = 0;
                    bench.warmup_frames = 30;
                    bench.measure_frames = 90;
                }
            }
            BenchStage::Stage2CloseupAutoLod => {
                if bench.frame_in_stage == bench.warmup_frames {
                    bench.stage_start = Instant::now();
                }
                bench.frame_in_stage += 1;
                if bench.frame_in_stage >= bench.warmup_frames + bench.measure_frames {
                    let secs = bench.stage_start.elapsed().as_secs_f64();
                    let fps = bench.measure_frames as f64 / secs;
                    println!(
                        "Stage 2 (Close-up 8x, Auto LOD ON): {:.1} FPS ({:.2} ms/frame) | Visible={}/{} | RenderedTris={} | LODs={:?}",
                        fps,
                        (secs * 1000.0) / bench.measure_frames as f64,
                        renderer.stats.visible_prims,
                        renderer.load_status.loaded_prims,
                        renderer.stats.rendered_tris,
                        renderer.stats.lod_counts
                    );
                    let shot = bench.out_dir.join("closeup.png");
                    if let Err(e) = renderer.capture_screenshot(&self.camera, &self.settings, &shot) {
                        eprintln!("Screenshot closeup failed: {e}");
                    } else {
                        println!("Saved screenshot: {}", shot.display());
                    }

                    if let Some((mn, mx)) = renderer.scene_bounds {
                        self.camera.fit_bounds(mn, mx);
                        self.camera.snap();
                    }
                    self.settings.auto_lod = false;
                    bench.stage = BenchStage::Stage3FullLod0;
                    bench.frame_in_stage = 0;
                    bench.warmup_frames = 10;
                    bench.measure_frames = 45;
                }
            }
            BenchStage::Stage3FullLod0 => {
                if bench.frame_in_stage == bench.warmup_frames {
                    bench.stage_start = Instant::now();
                }
                bench.frame_in_stage += 1;
                if bench.frame_in_stage >= bench.warmup_frames + bench.measure_frames {
                    let secs = bench.stage_start.elapsed().as_secs_f64();
                    let fps = bench.measure_frames as f64 / secs;
                    println!(
                        "Stage 3 (Overview, Auto LOD OFF / Full LOD0): {:.1} FPS ({:.2} ms/frame) | Visible={}/{} | RenderedTris={}",
                        fps,
                        (secs * 1000.0) / bench.measure_frames as f64,
                        renderer.stats.visible_prims,
                        renderer.load_status.loaded_prims,
                        renderer.stats.rendered_tris,
                    );
                    bench.stage = BenchStage::Done;
                    event_loop.exit();
                }
            }
            BenchStage::Done => {
                event_loop.exit();
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("Free GLB Viewer — 大型三維模型檢視器")
            .with_inner_size(LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let renderer = Renderer::new(window.clone(), self.settings.vsync);

        self.window = Some(window);
        self.egui_state = Some(egui_state);
        self.renderer = Some(renderer);
        self.last_tick = Instant::now();

        if let Some(path) = self.cli.model_path.clone() {
            self.open_model(path);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let (Some(egui_state), Some(window)) = (self.egui_state.as_mut(), self.window.as_ref()) {
            let resp = egui_state.on_window_event(window, &event);
            if resp.consumed && !matches!(event, WindowEvent::RedrawRequested | WindowEvent::Resized(_)) {
                window.request_redraw();
                return;
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(new_size);
                }
            }
            WindowEvent::HoveredFile(_) => {
                self.hovered_file = true;
            }
            WindowEvent::HoveredFileCancelled => {
                self.hovered_file = false;
            }
            WindowEvent::DroppedFile(path) => {
                self.hovered_file = false;
                self.open_model(path);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let over_ui = self.egui_ctx.wants_pointer_input();
                let pressed = state == ElementState::Pressed && !over_ui;
                if pressed {
                    self.settings.auto_rotate = false;
                }
                match button {
                    MouseButton::Left => self.left_drag = pressed,
                    MouseButton::Right | MouseButton::Middle => self.right_drag = pressed,
                    _ => {}
                }
                if state == ElementState::Released {
                    match button {
                        MouseButton::Left => self.left_drag = false,
                        MouseButton::Right | MouseButton::Middle => self.right_drag = false,
                        _ => {}
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let cur = (position.x, position.y);
                if let Some((px, py)) = self.last_cursor {
                    let dx = cur.0 - px;
                    let dy = cur.1 - py;
                    if !self.egui_ctx.wants_pointer_input() {
                        if self.left_drag {
                            self.camera.orbit_drag(dx, dy);
                        } else if self.right_drag {
                            let vh = self
                                .renderer
                                .as_ref()
                                .map(|r| r.config.height as f64)
                                .unwrap_or(900.0);
                            self.camera.pan_drag(dx, dy, vh);
                        }
                    }
                }
                self.last_cursor = Some(cur);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !self.egui_ctx.wants_pointer_input() {
                    let scroll = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y as f64,
                        MouseScrollDelta::PixelDelta(p) => p.y / 50.0,
                    };
                    self.camera.zoom(scroll);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            if !self.egui_ctx.wants_keyboard_input() {
                                self.pressed_keys.insert(code);
                                match code {
                                    KeyCode::Tab | KeyCode::KeyH => {
                                        self.show_panel = !self.show_panel;
                                    }
                                    KeyCode::KeyF | KeyCode::KeyR => {
                                        if let Some(r) = &self.renderer {
                                            if let Some((mn, mx)) = r.scene_bounds {
                                                self.camera.fit_bounds(mn, mx);
                                            }
                                        }
                                    }
                                    KeyCode::KeyC => {
                                        self.camera.toggle_mode();
                                    }
                                    KeyCode::KeyG => {
                                        self.settings.show_grid = !self.settings.show_grid;
                                    }
                                    KeyCode::KeyB => {
                                        self.settings.show_aabbs = !self.settings.show_aabbs;
                                    }
                                    KeyCode::Space if self.camera.mode == CameraMode::Orbit => {
                                        self.settings.auto_rotate = !self.settings.auto_rotate;
                                    }
                                    KeyCode::Digit1 => self.camera.set_preset_top(),
                                    KeyCode::Digit2 => self.camera.set_preset_front(),
                                    KeyCode::Digit3 => self.camera.set_preset_side(),
                                    KeyCode::Digit4 => self.camera.set_preset_iso(),
                                    KeyCode::F12 => {
                                        let path = Self::quick_screenshot_path();
                                        self.handle_ui_action(UiAction::SaveScreenshot(path));
                                    }
                                    _ => {}
                                }
                            }
                        }
                        ElementState::Released => {
                            self.pressed_keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_tick).as_secs_f64().min(0.1);
                self.last_tick = now;

                // Fly mode movement
                if self.camera.mode == CameraMode::Fly && !self.egui_ctx.wants_keyboard_input() {
                    let mut fwd = 0.0;
                    let mut right = 0.0;
                    let mut up = 0.0;
                    if self.pressed_keys.contains(&KeyCode::KeyW)
                        || self.pressed_keys.contains(&KeyCode::ArrowUp)
                    {
                        fwd += 1.0;
                    }
                    if self.pressed_keys.contains(&KeyCode::KeyS)
                        || self.pressed_keys.contains(&KeyCode::ArrowDown)
                    {
                        fwd -= 1.0;
                    }
                    if self.pressed_keys.contains(&KeyCode::KeyD)
                        || self.pressed_keys.contains(&KeyCode::ArrowRight)
                    {
                        right += 1.0;
                    }
                    if self.pressed_keys.contains(&KeyCode::KeyA)
                        || self.pressed_keys.contains(&KeyCode::ArrowLeft)
                    {
                        right -= 1.0;
                    }
                    if self.pressed_keys.contains(&KeyCode::KeyE)
                        || self.pressed_keys.contains(&KeyCode::Space)
                    {
                        up += 1.0;
                    }
                    if self.pressed_keys.contains(&KeyCode::KeyQ) {
                        up -= 1.0;
                    }
                    let boost = self.pressed_keys.contains(&KeyCode::ShiftLeft)
                        || self.pressed_keys.contains(&KeyCode::ShiftRight);
                    self.camera.fly_step(fwd, right, up, boost, dt);
                }

                self.camera
                    .step_smooth(dt, self.settings.auto_rotate && self.bench.is_none());

                if let Some((_, created)) = &self.status_toast {
                    if created.elapsed().as_secs_f32() > 3.5 {
                        self.status_toast = None;
                    }
                }

                let mut pending_action = UiAction::None;

                if let (Some(window), Some(renderer), Some(egui_state)) = (
                    self.window.as_ref(),
                    self.renderer.as_mut(),
                    self.egui_state.as_mut(),
                ) {
                    // Drain streaming loader queue (larger budget when actively loading)
                    let budget = if self.bench.is_some() || self.cli.ui_screenshot.is_some() {
                        50.0
                    } else {
                        12.0
                    };
                    renderer.pump_loader(budget);

                    if renderer.pending_fit {
                        if let Some((mn, mx)) = renderer.scene_bounds {
                            self.camera.fit_bounds(mn, mx);
                            renderer.pending_fit = false;
                        }
                    }

                    let toast_view = self.status_toast.as_ref().map(|(msg, t)| {
                        let age = t.elapsed().as_secs_f32();
                        let alpha = if age > 2.8 {
                            ((3.5 - age) / 0.7).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        (msg.as_str(), alpha)
                    });

                    let raw_input = egui_state.take_egui_input(window);
                    let full_output = self.egui_ctx.run(raw_input, |ctx| {
                        pending_action = ui::draw_ui(
                            ctx,
                            &mut self.show_panel,
                            &mut self.camera,
                            &mut self.settings,
                            &renderer.stats,
                            &renderer.load_status,
                            renderer.scene_bounds,
                            renderer.supports_bc,
                            renderer.supports_wireframe,
                            &renderer.adapter_name,
                            &self.recent_files,
                            self.current_file.as_ref(),
                            self.hovered_file,
                            toast_view,
                        );
                    });

                    egui_state.handle_platform_output(window, full_output.platform_output.clone());

                    let mut ready_ui_shot: Option<PathBuf> = None;
                    if let Some(out_path) = &self.cli.ui_screenshot {
                        if renderer.load_status.finished {
                            if let Some(err) = &renderer.load_status.error {
                                eprintln!("UI SCREENSHOT LOAD ERROR: {err}");
                                event_loop.exit();
                                return;
                            }
                            if self.ui_shot_frames == 0 {
                                self.camera.snap();
                            }
                            self.ui_shot_frames += 1;
                            if (self.ui_shot_frames >= 60 && renderer.stats.fps > 0.0)
                                || self.ui_shot_frames >= 120
                            {
                                ready_ui_shot = Some(out_path.clone());
                            }
                        }
                    }

                    if let Some(out_path) = ready_ui_shot {
                        match renderer.capture_ui_screenshot(
                            &self.camera,
                            &self.settings,
                            &self.egui_ctx,
                            full_output,
                            window.scale_factor() as f32,
                            &out_path,
                        ) {
                            Ok(()) => println!("Saved UI screenshot: {}", out_path.display()),
                            Err(e) => eprintln!("UI screenshot failed: {e}"),
                        }
                        event_loop.exit();
                    } else {
                        match renderer.render(
                            &self.camera,
                            &self.settings,
                            &self.egui_ctx,
                            full_output,
                            window,
                        ) {
                            Ok(()) => {}
                            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                                renderer.resize(window.inner_size());
                            }
                            Err(e) => {
                                eprintln!("Render error: {e:?}");
                            }
                        }
                    }
                }

                self.handle_ui_action(pending_action);
                self.step_benchmark(event_loop);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn main() {
    let cli = parse_cli();
    let event_loop = EventLoop::new().expect("Failed to create EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(cli);
    event_loop.run_app(&mut app).expect("EventLoop error");
}
