# Free GLB Viewer

A lightweight, high-performance GLB / glTF 2.0 3D model viewer built in Rust with `wgpu`, `egui`, and `winit`. Designed to load and navigate 1GB+ models smoothly with streaming geometry/textures, automatic spatial-grid LODs, and parallel BC1/BC3 GPU texture compression.

## Key Features

- **Streaming Large-Model Loader**: Memory-mapped GLB parsing (`memmap2`), f64 coordinate rebasing (prevents jitter on ECEF/UTM geospatial coordinates), and concurrent geometry + texture streaming (`rayon` + bounded `crossbeam-channel`).
- **Fast Multi-Level LODs & Culling**: Boundary-preserving grid-clustering LOD generator (`LOD0`–`LOD3`), Reverse-Z infinite perspective frustum culling, and draw-call sorting with pipeline/material bind deduplication.
- **Parallel BC1/BC3 Texture Compression**: Pure-Rust mipmap generation and multi-threaded BC1/BC3 compression on the CPU, with sampler wrap-mode support (`Repeat` / `ClampToEdge`).
- **Studio Viewport & UI**:
  - Dark obsidian/slate studio control panel with live FPS & frame-time sparkline, LOD distribution bar, and VRAM breakdown.
  - Smooth damped Orbit navigation, Free-Fly mode (`WASD` + `Q/E`), Turntable auto-rotate (`Space`), and camera presets (`1`–`4`, `F`).
  - Shading modes (`Auto`, `ForceLit`, `Clay`, `Normals`, `LOD Debug`), background presets (`StudioDark`, `StudioLight`, `Sky`), ground reference grid + RGB axes (`G`), AABB visualizer (`B`), wireframe, and PNG screenshots (`F12`).

## Build & Run

```powershell
cargo run --release
```

Or open a model directly from the command line:

```powershell
cargo run --release -- "path\to\model.glb"
```

Run unit tests:

```powershell
cargo test
```

## Controls

| Input | Action |
| --- | --- |
| Left Drag | Orbit / Look |
| Right / Middle Drag | Pan |
| Scroll Wheel | Zoom (Orbit) / Adjust Fly Speed (Fly) |
| `W A S D` + `Q / E` | Move in Fly mode (`Shift` to boost) |
| `F` / `R` | Fit model to view |
| `1` / `2` / `3` / `4` | Top / Front / Side / Isometric preset |
| `Space` | Toggle Turntable auto-rotate (Orbit) / Ascend (Fly) |
| `C` | Toggle Orbit / Fly mode |
| `G` / `B` | Toggle Ground Grid / Primitive AABBs |
| `Tab` / `H` | Show / Hide control panel |
| `F12` | Save PNG screenshot |
