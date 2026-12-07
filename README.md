# Free GLB Viewer

![Free GLB Viewer 介面預覽](docs/cover.png)

高效能 **GLB / glTF 2.0 大型三維模型檢視器**，採用 Rust 與 `wgpu`、`egui`、`winit` 打造。專為 **1 GB 以上大型實景建模與高精度三維模型** 設計，支援記憶體映射串流載入、空間網格多層 LOD 自動降面、CPU 並行 BC1/BC3 紋理壓縮與 Reverse-Z 無限遠透視投影。

---

## 核心特色

- **超大型模型高速串流**：透過 `memmap2` 零拷貝解析 GLB、`f64` 雙精度局部原點重定基（避免大型地理座標／ECEF／UTM 產生頂點抖動），並以 `rayon::join` 併發串流幾何與貼圖。
- **動態多層 LOD 與視錐剔除**：自動建置邊界保真（Watertight）空間網格 `LOD0`–`LOD3` 層級，搭配 Reverse-Z 視錐剔除，以及依 Pipeline 與材質排序、去重繪製。
- **純 Rust 並行 BC1/BC3 壓縮**：多執行緒產生 Mipmap 與 BC1/BC3 硬體壓縮紋理，大幅降低顯存（VRAM）佔用，並支援 glTF `Repeat` / `ClampToEdge` 取樣器模式。
- **工作室級介面與即時監控**：深色工作室主題控制面板，即時顯示 FPS、90 幀幀時間折線圖、LOD 分佈堆疊條、VRAM 幾何／貼圖佔比條與 GPU 型號。

---

## 快速開始

### 1. 直接下載（免安裝環境，Windows x64）

一般使用者無需安裝 Rust 或任何開發環境，請前往 [GitHub Releases 最新版本頁面](https://github.com/P66134161/free_glb_viewer/releases/latest) 下載：

- `Free-GLB-Viewer-*-win64.exe`：單檔免安裝綠色版，下載後雙擊即可直接開啟使用（已靜態連結執行期函式庫，不另彈黑底命令視窗）。
- `Free-GLB-Viewer-*-win64.zip`：包含執行檔與說明文件的壓縮包。

### 2. 從原始碼編譯與執行

若要自行編譯，需安裝 [Rust 工具鏈](https://www.rust-lang.org/)：

```powershell
# 編譯並執行 Release 版本（建議用於大型模型）
cargo run --release
```

或編譯成獨立 Windows x64 執行檔（輸出於 `target\x86_64-pc-windows-msvc\release\glb-viewer.exe`）：

```powershell
cargo build --release --target x86_64-pc-windows-msvc
```

### 3. 開啟模型

支援 `.glb` 與 `.gltf`（含外部 `.bin` 與貼圖檔案），可透過以下任一方式載入：

- **拖曳開啟**：直接將 `.glb` / `.gltf` 檔案拖曳至視窗中放開。
- **按鈕開啟**：點擊介面中的 **「開啟模型」** 選擇檔案（支援透過「最近開啟」快速切換最近 5 筆模型）。
- **命令列開啟**：

```powershell
.\target\release\glb-viewer.exe "path\to\model.glb"
```

---

## 介面與功能導覽

### 左側控制面板（按 `Tab` 或 `H` 可收合／展開）

1. **模型檔案**：
   - 顯示檔名、檔案大小、總三角形數、頂點數、區塊數量與包圍盒尺寸。
   - 串流載入時顯示進度條；完成後顯示總耗時與幾何／貼圖耗時拆解。
   - 提供 **「重載」**（重新讀取當前模型）與 **「截圖」**（另存 PNG）按鈕，以及 **「最近開啟」** 清單。
2. **即時效能與資源**：
   - 顯示即時 FPS 與 `ms/frame`，搭配近 90 幀幀時間曲線（綠色虛線為 60 FPS / 16.67 ms 參考線）。
   - 顯示當前實際繪製三角形數、可見／視錐剔除區塊數、LOD0–LOD3 分佈長條圖與幾何／貼圖 VRAM 估算。
3. **相機導航**：
   - 切換 **軌道模式（Orbit）** 與 **自由飛行（Fly）**；軌道模式下可開啟 **自動轉台旋轉（`Space`）**。
   - 支援 **全覽（`F`）**、**俯視（`1`）**、**正視（`2`）**、**側視（`3`）**、**等角（`4`）** 一鍵視角。
   - 可即時調整 **視角 FOV（25°–85°）** 與自由飛行移動速度。
4. **渲染與視覺**：
   - **著色模式**：`自動`（尊重 `KHR_materials_unlit` 與 PBR 材質）、`打光`（強制太陽與半球環境光）、`白模`（素模檢查幾何）、`法線`（法線方向視覺化）、`LOD`（依 LOD0–LOD3 著色）。
   - **背景預設**：`夜藍`、`淺灰`、`天空` 三種工作室漸層背景。
   - **優化與輔助顯示**：動態 LOD 降面與精細度倍率、視錐剔除、地面參考網格與 RGB 軸線（`G`）、區塊包圍盒 AABB（`B`）、線框模式（依 GPU 支援）、垂直同步（VSync）、曝光與太陽方位／仰角調整。

### 視窗懸浮控制

- 載入模型後，視窗底部提供懸浮快速工具列（**全覽**、**軌道／飛行**、**旋轉**、**網格**、**截圖**）。
- 收合左側面板時，左上角會保留精簡的即時 FPS 與三角面數膠囊列，點擊即可重新展開面板。

---

## 滑鼠與鍵盤快捷鍵

| 操作／按鍵 | 功能說明 |
| --- | --- |
| **左鍵拖曳** | 旋轉視角（Orbit 繞目標旋轉 / Fly 原地環視） |
| **右鍵／中鍵拖曳** | 平移畫面 |
| **滾輪** | 縮放距離（Orbit）／調整飛行速度（Fly） |
| `W` `A` `S` `D` + `Q` / `E` | 自由飛行模式下前／後／左／右／下／上移動 |
| `Shift`（飛行時按住） | 4 倍飛行加速 |
| `F` / `R` | 將模型置中全覽 |
| `1` / `2` / `3` / `4` | 切換至 俯視 / 正視 / 側視 / 等角 視角 |
| `Space` | Orbit 模式切換自動旋轉；Fly 模式向上升空 |
| `C` | 切換 軌道模式（Orbit） / 自由飛行（Fly） |
| `G` | 開關地面參考網格與座標軸 |
| `B` | 開關區塊包圍盒（AABB） |
| `Tab` / `H` | 顯示／隱藏左側控制面板 |
| `F12` | 快速儲存 PNG 截圖（`screenshot_<timestamp>.png`） |

---

## 命令列進階選項

- **輸出完整介面截圖（離屏渲染場景 + Studio UI）**：

```powershell
.\target\release\glb-viewer.exe "model.glb" --ui-screenshot "docs\cover.png"
```

- **自動化效能基準測試（輸出 Overview / Close-up 截圖與 Auto LOD / Full LOD0 FPS 數據）**：

```powershell
.\target\release\glb-viewer.exe "model.glb" --benchmark "bench_out"
```

---

## English Summary

**Free GLB Viewer** is a high-performance Rust (`wgpu` + `egui` + `winit`) viewer built for streaming 1GB+ `.glb` / `.gltf` models smoothly with concurrent geometry/texture loading, spatial-grid multi-level LODs, parallel BC1/BC3 texture compression, Reverse-Z infinite projection, and a dark studio telemetry UI.

- Build & run: `cargo run --release`
- Run unit tests: `cargo test`
