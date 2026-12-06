use crate::camera::{Camera, CameraMode};
use crate::renderer::{BackgroundPreset, FrameStats, LoadStatus, RenderSettings, ShadingMode};
use std::path::PathBuf;

pub enum UiAction {
    None,
    OpenFileDialog,
    OpenPath(PathBuf),
    ReloadCurrent,
    FitCamera,
    PresetTop,
    PresetFront,
    PresetSide,
    PresetIso,
    ToggleVsync(bool),
    SaveScreenshot(PathBuf),
    QuickScreenshot,
}

const ACCENT_CYAN: egui::Color32 = egui::Color32::from_rgb(56, 189, 248);
const ACCENT_CYAN_DIM: egui::Color32 = egui::Color32::from_rgb(2, 132, 199);
const BG_PANEL: egui::Color32 = egui::Color32::from_rgb(17, 22, 31);
const BG_CARD: egui::Color32 = egui::Color32::from_rgb(23, 30, 43);
const BG_EXTREME: egui::Color32 = egui::Color32::from_rgb(11, 15, 22);
const BORDER_SUBTLE: egui::Color32 = egui::Color32::from_rgb(38, 50, 68);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(148, 163, 184);

/// Applies a cohesive dark obsidian/slate studio theme to egui.
pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.window_margin = egui::Margin::same(10);
    style.spacing.slider_width = 148.0;

    let mut v = egui::Visuals::dark();
    v.window_corner_radius = egui::CornerRadius::same(8);
    v.menu_corner_radius = egui::CornerRadius::same(6);
    v.panel_fill = BG_PANEL;
    v.window_fill = BG_CARD;
    v.extreme_bg_color = BG_EXTREME;
    v.faint_bg_color = egui::Color32::from_rgb(26, 34, 48);
    v.window_stroke = egui::Stroke::new(1.0_f32, BORDER_SUBTLE);
    v.selection.bg_fill = ACCENT_CYAN_DIM;
    v.selection.stroke = egui::Stroke::new(1.0_f32, ACCENT_CYAN);

    v.widgets.noninteractive.bg_fill = BG_CARD;
    v.widgets.noninteractive.weak_bg_fill = BG_CARD;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, BORDER_SUBTLE);
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(214, 222, 235));
    v.widgets.noninteractive.corner_radius = egui::CornerRadius::same(6);

    v.widgets.inactive.bg_fill = egui::Color32::from_rgb(31, 41, 58);
    v.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(31, 41, 58);
    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(46, 61, 84));
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(226, 232, 240));
    v.widgets.inactive.corner_radius = egui::CornerRadius::same(6);

    v.widgets.hovered.bg_fill = egui::Color32::from_rgb(42, 56, 79);
    v.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(42, 56, 79);
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT_CYAN);
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    v.widgets.hovered.corner_radius = egui::CornerRadius::same(6);

    v.widgets.active.bg_fill = ACCENT_CYAN_DIM;
    v.widgets.active.weak_bg_fill = ACCENT_CYAN_DIM;
    v.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT_CYAN);
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    v.widgets.active.corner_radius = egui::CornerRadius::same(6);

    style.visuals = v;
    ctx.set_style(style);
}

pub fn install_cjk_fonts(ctx: &egui::Context) {
    let candidates = [
        r"C:\Windows\Fonts\NotoSansTC-VF.ttf",
        r"C:\Windows\Fonts\NotoSansHK-VF.ttf",
        r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
        r"C:\Windows\Fonts\Noto Sans SC (TrueType).otf",
        r"C:\Windows\Fonts\msjh.ttc",
    ];
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts
                .font_data
                .insert("cjk".to_owned(), egui::FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push("cjk".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("cjk".to_owned());
            ctx.set_fonts(fonts);
            return;
        }
    }
}

pub fn format_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(title)
                    .size(12.5)
                    .strong()
                    .color(ACCENT_CYAN),
            );
            ui.add_space(3.0);
            add_contents(ui);
        });
}

fn draw_frame_sparkline(ui: &mut egui::Ui, stats: &FrameStats) {
    let desired = egui::vec2(ui.available_width(), 42.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, egui::CornerRadius::same(5), BG_EXTREME);
    painter.rect_stroke(
        rect,
        egui::CornerRadius::same(5),
        egui::Stroke::new(1.0_f32, BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );

    if stats.frame_history.len() < 2 {
        return;
    }

    let max_ms = stats
        .frame_history
        .iter()
        .copied()
        .fold(25.0f32, f32::max)
        .clamp(20.0, 100.0);

    // 60 FPS (16.67ms) reference line
    let target_y = rect.bottom() - (16.67 / max_ms).clamp(0.0, 1.0) * (rect.height() - 6.0) - 3.0;
    painter.line_segment(
        [egui::pos2(rect.left() + 4.0, target_y), egui::pos2(rect.right() - 4.0, target_y)],
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(52, 211, 153, 80)),
    );

    let count = stats.frame_history.len();
    let dx = (rect.width() - 8.0) / (count.saturating_sub(1).max(1) as f32);
    let mut pts = Vec::with_capacity(count);
    for (i, &ms) in stats.frame_history.iter().enumerate() {
        let x = rect.left() + 4.0 + i as f32 * dx;
        let norm = (ms / max_ms).clamp(0.0, 1.0);
        let y = rect.bottom() - 3.0 - norm * (rect.height() - 6.0);
        pts.push(egui::pos2(x, y));
    }

    let line_col = if stats.fps >= 55.0 {
        egui::Color32::from_rgb(56, 189, 248)
    } else if stats.fps >= 30.0 {
        egui::Color32::from_rgb(251, 191, 36)
    } else {
        egui::Color32::from_rgb(248, 113, 113)
    };
    painter.add(egui::Shape::line(pts, egui::Stroke::new(1.6_f32, line_col)));
}

fn draw_stacked_bar(ui: &mut egui::Ui, segments: &[(f32, egui::Color32)]) {
    let desired = egui::vec2(ui.available_width(), 8.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, egui::CornerRadius::same(4), BG_EXTREME);

    let total: f32 = segments.iter().map(|(v, _)| *v).sum();
    if total <= 1e-6 {
        return;
    }

    let mut x = rect.left();
    let full_w = rect.width();
    for &(val, col) in segments {
        if val <= 0.0 {
            continue;
        }
        let w = (val / total) * full_w;
        let seg_rect = egui::Rect::from_min_max(
            egui::pos2(x, rect.top()),
            egui::pos2((x + w).min(rect.right()), rect.bottom()),
        );
        painter.rect_filled(seg_rect, egui::CornerRadius::same(2), col);
        x += w;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_ui(
    ctx: &egui::Context,
    show_panel: &mut bool,
    camera: &mut Camera,
    settings: &mut RenderSettings,
    stats: &FrameStats,
    load: &LoadStatus,
    scene_bounds: Option<(glam::DVec3, glam::DVec3)>,
    supports_bc: bool,
    supports_wireframe: bool,
    adapter_name: &str,
    recent_files: &[PathBuf],
    current_file: Option<&PathBuf>,
    hovered_file: bool,
    toast: Option<(&str, f32)>,
) -> UiAction {
    let mut action = UiAction::None;

    // Minimal top-left frosted pill when panel is collapsed.
    if !*show_panel {
        egui::Area::new(egui::Id::new("hud-mini"))
            .anchor(egui::Align2::LEFT_TOP, [14.0, 14.0])
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(17, 22, 31, 225))
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.button("☰ 面板 (Tab)").clicked() {
                                *show_panel = true;
                            }
                            let fps_col = if stats.fps >= 55.0 {
                                egui::Color32::from_rgb(74, 222, 128)
                            } else if stats.fps >= 30.0 {
                                egui::Color32::from_rgb(251, 191, 36)
                            } else {
                                egui::Color32::from_rgb(248, 113, 113)
                            };
                            ui.colored_label(fps_col, format!("{:.0} FPS", stats.fps));
                            ui.colored_label(
                                TEXT_MUTED,
                                format!(
                                    "({:.1} ms) · {} Tris",
                                    stats.frame_ms,
                                    format_count(stats.rendered_tris)
                                ),
                            );
                        });
                    });
            });
    }

    if *show_panel {
        egui::SidePanel::left("control-panel")
            .resizable(true)
            .default_width(316.0)
            .min_width(275.0)
            .max_width(430.0)
            .show(ctx, |ui| {
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            egui::RichText::new("Free GLB Viewer")
                                .size(16.0)
                                .strong()
                                .color(egui::Color32::WHITE),
                        );
                        ui.label(
                            egui::RichText::new("高速串流 · LOD · BC1/BC3 檢視器")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("收合 (Tab)").clicked() {
                            *show_panel = false;
                        }
                    });
                });
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(4.0);

                egui::ScrollArea::vertical().show(ui, |ui| {
                    // Model & File Card
                    section_card(ui, "模型檔案", |ui| {
                        ui.horizontal(|ui| {
                            let open_btn = egui::Button::new(
                                egui::RichText::new("📂 開啟模型").strong().color(egui::Color32::WHITE),
                            )
                            .fill(ACCENT_CYAN_DIM);
                            if ui.add(open_btn).clicked() {
                                action = UiAction::OpenFileDialog;
                            }
                            if current_file.is_some() && ui.button("↻ 重載").clicked() {
                                action = UiAction::ReloadCurrent;
                            }
                            if ui.button("📷 截圖").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("PNG Image", &["png"])
                                    .set_file_name("screenshot.png")
                                    .save_file()
                                {
                                    action = UiAction::SaveScreenshot(path);
                                }
                            }
                        });

                        if !load.file_name.is_empty() {
                            let size_gb = load.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                            let size_mb = load.file_size_bytes as f64 / (1024.0 * 1024.0);
                            let size_str = if size_gb >= 1.0 {
                                format!("{:.2} GB", size_gb)
                            } else {
                                format!("{:.1} MB", size_mb)
                            };
                            ui.label(
                                egui::RichText::new(format!("{} ({})", load.file_name, size_str))
                                    .strong(),
                            );
                            ui.label(format!(
                                "三角形: {} | 頂點: {} | 區塊: {}",
                                format_count(load.total_triangles),
                                format_count(load.total_vertices),
                                load.total_prims
                            ));
                            if let Some((mn, mx)) = scene_bounds {
                                let ext = mx - mn;
                                ui.small(
                                    egui::RichText::new(format!(
                                        "包圍盒尺寸: {:.2} × {:.2} × {:.2}",
                                        ext.x, ext.y, ext.z
                                    ))
                                    .color(TEXT_MUTED),
                                );
                            }
                        } else {
                            ui.colored_label(
                                TEXT_MUTED,
                                "可直接拖曳 .glb / .gltf 檔案到視窗中",
                            );
                        }

                        if load.active {
                            let total_items = (load.total_prims + load.total_textures).max(1) as f32;
                            let done_items = (load.loaded_prims + load.loaded_textures) as f32;
                            let prog = (done_items / total_items).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(prog)
                                    .fill(ACCENT_CYAN_DIM)
                                    .show_percentage()
                                    .text(format!(
                                        "串流中: 幾何 {}/{} · 貼圖 {}/{}",
                                        load.loaded_prims,
                                        load.total_prims,
                                        load.loaded_textures,
                                        load.total_textures
                                    )),
                            );
                        } else if load.finished && load.total_ms > 0.0 {
                            ui.colored_label(
                                egui::Color32::from_rgb(74, 222, 128),
                                format!(
                                    "✓ 載入完成 {:.2} s (幾何 {:.2} s · 貼圖 {:.2} s)",
                                    load.total_ms / 1000.0,
                                    load.geom_ms / 1000.0,
                                    load.tex_ms / 1000.0
                                ),
                            );
                        }

                        if let Some(err) = &load.error {
                            ui.colored_label(egui::Color32::LIGHT_RED, format!("錯誤: {err}"));
                        }

                        if !recent_files.is_empty() {
                            ui.add_space(2.0);
                            egui::CollapsingHeader::new(
                                egui::RichText::new("最近開啟").size(11.5).color(TEXT_MUTED),
                            )
                            .default_open(false)
                            .show(ui, |ui| {
                                for path in recent_files {
                                    let label = path
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("model");
                                    if ui
                                        .selectable_label(current_file == Some(path), label)
                                        .on_hover_text(path.display().to_string())
                                        .clicked()
                                    {
                                        action = UiAction::OpenPath(path.clone());
                                    }
                                }
                            });
                        }
                    });

                    ui.add_space(6.0);

                    // Telemetry & Performance Card
                    section_card(ui, "即時效能與資源", |ui| {
                        ui.horizontal(|ui| {
                            let fps_col = if stats.fps >= 55.0 {
                                egui::Color32::from_rgb(74, 222, 128)
                            } else if stats.fps >= 30.0 {
                                egui::Color32::from_rgb(251, 191, 36)
                            } else {
                                egui::Color32::from_rgb(248, 113, 113)
                            };
                            ui.label(
                                egui::RichText::new(format!("{:.1} FPS", stats.fps))
                                    .size(18.0)
                                    .strong()
                                    .color(fps_col),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.colored_label(
                                    TEXT_MUTED,
                                    format!("{:.2} ms/frame", stats.frame_ms),
                                );
                            });
                        });

                        draw_frame_sparkline(ui, stats);

                        ui.label(format!(
                            "繪製三角形: {} / {}  (可見 {} · 剔除 {})",
                            format_count(stats.rendered_tris),
                            format_count(load.total_triangles),
                            stats.visible_prims,
                            stats.culled_prims
                        ));

                        let lod_segs = [
                            (stats.lod_counts[0] as f32, egui::Color32::from_rgb(52, 211, 153)),
                            (stats.lod_counts[1] as f32, egui::Color32::from_rgb(250, 204, 21)),
                            (stats.lod_counts[2] as f32, egui::Color32::from_rgb(251, 146, 60)),
                            (stats.lod_counts[3] as f32, egui::Color32::from_rgb(248, 113, 113)),
                        ];
                        draw_stacked_bar(ui, &lod_segs);
                        ui.small(
                            egui::RichText::new(format!(
                                "LOD: L0={}  L1={}  L2={}  L3={}",
                                stats.lod_counts[0],
                                stats.lod_counts[1],
                                stats.lod_counts[2],
                                stats.lod_counts[3]
                            ))
                            .color(TEXT_MUTED),
                        );

                        let vram_segs = [
                            (stats.vram_geom_mb as f32, ACCENT_CYAN),
                            (stats.vram_tex_mb as f32, egui::Color32::from_rgb(168, 85, 247)),
                        ];
                        draw_stacked_bar(ui, &vram_segs);
                        ui.small(format!(
                            "VRAM: 幾何 {:.0} MB + 貼圖 {:.0} MB = {:.0} MB",
                            stats.vram_geom_mb,
                            stats.vram_tex_mb,
                            stats.vram_geom_mb + stats.vram_tex_mb
                        ));
                        ui.small(
                            egui::RichText::new(format!(
                                "GPU: {} ({})",
                                adapter_name,
                                if supports_bc { "BC1/BC3 壓縮" } else { "RGBA8" }
                            ))
                            .color(TEXT_MUTED),
                        );
                    });

                    ui.add_space(6.0);

                    // Camera Card
                    section_card(ui, "相機導航", |ui| {
                        ui.horizontal(|ui| {
                            let is_orbit = camera.mode == CameraMode::Orbit;
                            if ui.selectable_label(is_orbit, "軌道 (Orbit)").clicked() && !is_orbit {
                                camera.toggle_mode();
                            }
                            if ui.selectable_label(!is_orbit, "自由飛行 (Fly)").clicked() && is_orbit {
                                camera.toggle_mode();
                            }
                            if is_orbit {
                                ui.toggle_value(&mut settings.auto_rotate, "⟳ 旋轉");
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("全覽 (F)").clicked() {
                                action = UiAction::FitCamera;
                            }
                            if ui.button("俯視 (1)").clicked() {
                                action = UiAction::PresetTop;
                            }
                            if ui.button("正視 (2)").clicked() {
                                action = UiAction::PresetFront;
                            }
                            if ui.button("側視 (3)").clicked() {
                                action = UiAction::PresetSide;
                            }
                            if ui.button("等角 (4)").clicked() {
                                action = UiAction::PresetIso;
                            }
                        });
                        ui.add(egui::Slider::new(&mut camera.fov_y_deg, 25.0..=85.0).text("視角 FOV°"));
                        if camera.mode == CameraMode::Fly {
                            let max_spd = (camera.scene_radius * 1.5).max(50.0);
                            ui.add(
                                egui::Slider::new(&mut camera.fly_speed, 1.0..=max_spd)
                                    .logarithmic(true)
                                    .text("飛行速度"),
                            );
                        }
                        let eye = camera.eye_position();
                        ui.small(
                            egui::RichText::new(format!(
                                "座標: ({:.1}, {:.1}, {:.1}) · Near: {:.2}",
                                eye.x,
                                eye.y,
                                eye.z,
                                camera.z_near()
                            ))
                            .color(TEXT_MUTED),
                        );
                    });

                    ui.add_space(6.0);

                    // Rendering Card
                    section_card(ui, "渲染與視覺", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(&mut settings.shading_mode, ShadingMode::Auto, "自動");
                            ui.selectable_value(&mut settings.shading_mode, ShadingMode::ForceLit, "打光");
                            ui.selectable_value(&mut settings.shading_mode, ShadingMode::Clay, "白模");
                            ui.selectable_value(&mut settings.shading_mode, ShadingMode::Normals, "法線");
                            ui.selectable_value(&mut settings.shading_mode, ShadingMode::LodDebug, "LOD");
                        });

                        ui.horizontal(|ui| {
                            ui.label("背景:");
                            ui.selectable_value(&mut settings.bg_preset, BackgroundPreset::StudioDark, "夜藍");
                            ui.selectable_value(&mut settings.bg_preset, BackgroundPreset::StudioLight, "淺灰");
                            ui.selectable_value(&mut settings.bg_preset, BackgroundPreset::Sky, "天空");
                        });

                        ui.checkbox(&mut settings.auto_lod, "動態 LOD 降面 (Auto LOD)");
                        if settings.auto_lod {
                            ui.add(
                                egui::Slider::new(&mut settings.lod_quality, 0.25..=2.5)
                                    .text("LOD 精細度"),
                            );
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.checkbox(&mut settings.frustum_cull, "視錐剔除");
                            ui.checkbox(&mut settings.show_grid, "地面網格 (G)");
                            ui.checkbox(&mut settings.show_aabbs, "包圍盒 (B)");
                        });
                        ui.horizontal_wrapped(|ui| {
                            if supports_wireframe {
                                ui.checkbox(&mut settings.wireframe, "線框模式");
                            }
                            let mut vsync = settings.vsync;
                            if ui.checkbox(&mut vsync, "垂直同步 (VSync)").changed() {
                                settings.vsync = vsync;
                                action = UiAction::ToggleVsync(vsync);
                            }
                        });

                        ui.add(egui::Slider::new(&mut settings.exposure, 0.3..=2.2).text("曝光"));
                        if settings.shading_mode != ShadingMode::Auto
                            && settings.shading_mode != ShadingMode::Normals
                        {
                            ui.add(
                                egui::Slider::new(&mut settings.sun_azimuth_deg, 0.0..=360.0)
                                    .text("太陽方位角"),
                            );
                            ui.add(
                                egui::Slider::new(&mut settings.sun_elevation_deg, 5.0..=89.0)
                                    .text("太陽仰角"),
                            );
                        }
                    });

                    ui.add_space(6.0);

                    // Collapsible shortcuts card
                    egui::Frame::new()
                        .fill(BG_CARD)
                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(egui::CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            egui::CollapsingHeader::new(
                                egui::RichText::new("快捷鍵說明").size(12.5).strong().color(ACCENT_CYAN),
                            )
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.small("• 左鍵拖曳: 旋轉視角 (Orbit / Fly)");
                                ui.small("• 右鍵 / 中鍵拖曳: 平移畫面");
                                ui.small("• 滾輪: 縮放 / 調整飛行速度");
                                ui.small("• WASD + Q/E: 自由飛行移動 (Shift 加速)");
                                ui.small("• F / R: 置中全覽 | 1-4: 視角預設");
                                ui.small("• Space (Orbit): 自動轉台旋轉");
                                ui.small("• C: 切換 Orbit/Fly | G: 網格 | B: 包圍盒");
                                ui.small("• Tab / H: 面板開關 | F12: 快速截圖");
                            });
                        });
                });
            });
    }

    // Bottom-center floating quick-action bar when a model is loaded.
    if !load.file_name.is_empty() && !hovered_file {
        let avail = ctx.available_rect();
        let center_x = avail.center().x - ctx.screen_rect().center().x;
        egui::Area::new(egui::Id::new("quick-toolbar"))
            .anchor(egui::Align2::CENTER_BOTTOM, [center_x, -14.0])
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(17, 22, 31, 225))
                    .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui.button("⌖ 全覽").clicked() {
                                action = UiAction::FitCamera;
                            }
                            let mode_label = if camera.mode == CameraMode::Orbit {
                                "⟳ 軌道"
                            } else {
                                "✈ 飛行"
                            };
                            if ui.button(mode_label).clicked() {
                                camera.toggle_mode();
                            }
                            if camera.mode == CameraMode::Orbit {
                                ui.toggle_value(&mut settings.auto_rotate, "旋轉");
                            }
                            ui.toggle_value(&mut settings.show_grid, "網格");
                            if ui.button("📷 截圖").clicked() {
                                action = UiAction::QuickScreenshot;
                            }
                        });
                    });
            });
    }

    // Auto-fading status toast pill.
    if let Some((msg, alpha)) = toast {
        let a = (alpha.clamp(0.0, 1.0) * 235.0) as u8;
        let avail = ctx.available_rect();
        let center_x = avail.center().x - ctx.screen_rect().center().x;
        egui::Area::new(egui::Id::new("status-toast"))
            .anchor(egui::Align2::CENTER_TOP, [center_x, 16.0])
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(23, 30, 43, a))
                    .stroke(egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(56, 189, 248, a),
                    ))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::symmetric(14, 7))
                    .show(ui, |ui| {
                        ui.colored_label(
                            egui::Color32::from_rgba_unmultiplied(241, 245, 249, a),
                            msg,
                        );
                    });
            });
    }

    // Center welcome dropzone when no file is loaded yet.
    if load.file_name.is_empty() && !load.active && scene_bounds.is_none() && !hovered_file {
        let avail = ctx.available_rect();
        let center_x = avail.center().x - ctx.screen_rect().center().x;
        egui::Area::new(egui::Id::new("welcome-overlay"))
            .anchor(egui::Align2::CENTER_CENTER, [center_x, 0.0])
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(17, 22, 31, 238))
                    .stroke(egui::Stroke::new(1.5_f32, BORDER_SUBTLE))
                    .corner_radius(egui::CornerRadius::same(14))
                    .inner_margin(egui::Margin::same(28))
                    .show(ui, |ui| {
                        ui.set_max_width(420.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                egui::RichText::new("Free GLB Viewer")
                                    .size(22.0)
                                    .strong()
                                    .color(egui::Color32::WHITE),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                egui::RichText::new("將 .glb 或 .gltf 檔案拖曳至此處")
                                    .size(15.0)
                                    .color(ACCENT_CYAN),
                            );
                            ui.add_space(10.0);
                            ui.horizontal_wrapped(|ui| {
                                for badge in ["1GB+ 串流", "BC1/BC3 壓縮", "多層 LOD", "Reverse-Z"] {
                                    egui::Frame::new()
                                        .fill(BG_CARD)
                                        .stroke(egui::Stroke::new(1.0_f32, BORDER_SUBTLE))
                                        .corner_radius(egui::CornerRadius::same(6))
                                        .inner_margin(egui::Margin::symmetric(8, 3))
                                        .show(ui, |ui| {
                                            ui.small(egui::RichText::new(badge).color(TEXT_MUTED));
                                        });
                                }
                            });
                            ui.add_space(14.0);
                            let open_btn = egui::Button::new(
                                egui::RichText::new("  📂 選擇 GLB / glTF 檔案...  ")
                                    .size(14.0)
                                    .strong()
                                    .color(egui::Color32::WHITE),
                            )
                            .fill(ACCENT_CYAN_DIM);
                            if ui.add(open_btn).clicked() {
                                action = UiAction::OpenFileDialog;
                            }
                        });
                    });
            });
    }

    // Drag-and-drop hover overlay.
    if hovered_file {
        let avail = ctx.available_rect();
        let center_x = avail.center().x - ctx.screen_rect().center().x;
        egui::Area::new(egui::Id::new("drop-hover-overlay"))
            .anchor(egui::Align2::CENTER_CENTER, [center_x, 0.0])
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(11, 15, 22, 235))
                    .stroke(egui::Stroke::new(2.0_f32, ACCENT_CYAN))
                    .corner_radius(egui::CornerRadius::same(14))
                    .inner_margin(egui::Margin::same(32))
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.label(
                                egui::RichText::new("放開滑鼠以載入模型")
                                    .size(20.0)
                                    .strong()
                                    .color(ACCENT_CYAN),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                egui::RichText::new("支援 .glb / .gltf 格式")
                                    .color(TEXT_MUTED),
                            );
                        });
                    });
            });
    }

    action
}
