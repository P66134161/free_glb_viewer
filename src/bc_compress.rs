/// Pure-Rust fast BC1/BC3 texture compressor and mipmap generator.
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormatKind {
    Bc1Srgb,
    Bc3Srgb,
    Rgba8Srgb,
}

impl TextureFormatKind {
    pub fn to_wgpu(self) -> wgpu::TextureFormat {
        match self {
            TextureFormatKind::Bc1Srgb => wgpu::TextureFormat::Bc1RgbaUnormSrgb,
            TextureFormatKind::Bc3Srgb => wgpu::TextureFormat::Bc3RgbaUnormSrgb,
            TextureFormatKind::Rgba8Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        }
    }

    pub fn is_compressed(self) -> bool {
        matches!(self, TextureFormatKind::Bc1Srgb | TextureFormatKind::Bc3Srgb)
    }
}

pub struct PreparedTexture {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormatKind,
    pub mips: Vec<Vec<u8>>,
}

impl PreparedTexture {
    pub fn total_bytes(&self) -> usize {
        self.mips.iter().map(|m| m.len()).sum()
    }
}

/// Rounds `dim` to the nearest power of two clamped between `min_dim` and `max_dim`.
pub fn nearest_pow2_clamped(dim: u32, min_dim: u32, max_dim: u32) -> u32 {
    let clamped = dim.clamp(min_dim, max_dim);
    let down = 1u32 << (31 - clamped.leading_zeros());
    let up = if down < max_dim { down << 1 } else { down };
    let chosen = if clamped - down <= up - clamped { down } else { up };
    chosen.clamp(min_dim, max_dim)
}

/// Fast bilinear resize of an RGBA8 image.
pub fn resize_rgba_bilinear(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut dst = vec![0u8; (dst_w * dst_h * 4) as usize];
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return dst;
    }

    let x_ratio = (src_w as f32) / (dst_w as f32);
    let y_ratio = (src_h as f32) / (dst_h as f32);
    let max_x = (src_w - 1) as i32;
    let max_y = (src_h - 1) as i32;
    let src_stride = (src_w * 4) as usize;

    for dy in 0..dst_h {
        let sy = (dy as f32 + 0.5) * y_ratio - 0.5;
        let y0 = (sy.floor() as i32).clamp(0, max_y);
        let y1 = (y0 + 1).min(max_y);
        let wy = (sy - y0 as f32).clamp(0.0, 1.0);
        let wy_i = (wy * 256.0 + 0.5) as u32;
        let iwy_i = 256 - wy_i;

        let row0 = (y0 as usize) * src_stride;
        let row1 = (y1 as usize) * src_stride;
        let dst_row = (dy * dst_w * 4) as usize;

        for dx in 0..dst_w {
            let sx = (dx as f32 + 0.5) * x_ratio - 0.5;
            let x0 = (sx.floor() as i32).clamp(0, max_x);
            let x1 = (x0 + 1).min(max_x);
            let wx = (sx - x0 as f32).clamp(0.0, 1.0);
            let wx_i = (wx * 256.0 + 0.5) as u32;
            let iwx_i = 256 - wx_i;

            let p00 = row0 + (x0 as usize) * 4;
            let p10 = row0 + (x1 as usize) * 4;
            let p01 = row1 + (x0 as usize) * 4;
            let p11 = row1 + (x1 as usize) * 4;

            let w00 = iwx_i * iwy_i;
            let w10 = wx_i * iwy_i;
            let w01 = iwx_i * wy_i;
            let w11 = wx_i * wy_i;

            let out = dst_row + (dx as usize) * 4;
            for c in 0..4 {
                let v = src[p00 + c] as u32 * w00
                    + src[p10 + c] as u32 * w10
                    + src[p01 + c] as u32 * w01
                    + src[p11 + c] as u32 * w11;
                dst[out + c] = ((v + 32768) >> 16) as u8;
            }
        }
    }
    dst
}

/// Downsamples an RGBA8 image by 2x using box filtering.
fn downsample_2x(src: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    let stride = (w * 4) as usize;

    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1) as usize;
        let sy1 = (y * 2 + 1).min(h - 1) as usize;
        let r0 = sy0 * stride;
        let r1 = sy1 * stride;
        let out_row = (y * nw * 4) as usize;

        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1) as usize * 4;
            let sx1 = (x * 2 + 1).min(w - 1) as usize * 4;
            let out = out_row + (x as usize) * 4;

            for c in 0..4 {
                let sum = src[r0 + sx0 + c] as u32
                    + src[r0 + sx1 + c] as u32
                    + src[r1 + sx0 + c] as u32
                    + src[r1 + sx1 + c] as u32;
                dst[out + c] = ((sum + 2) >> 2) as u8;
            }
        }
    }
    (dst, nw, nh)
}

#[inline(always)]
fn rgb_to_565(r: u8, g: u8, b: u8) -> u16 {
    (((r as u16) >> 3) << 11) | (((g as u16) >> 2) << 5) | ((b as u16) >> 3)
}

#[inline(always)]
fn rgb565_to_888(c: u16) -> [i32; 3] {
    let r5 = ((c >> 11) & 31) as i32;
    let g6 = ((c >> 5) & 63) as i32;
    let b5 = (c & 31) as i32;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

/// Encodes a single 4x4 RGBA block into an 8-byte BC1 block using Waveren inset bounding box.
#[inline]
fn encode_bc1_block(block: &[[u8; 4]; 16], out: &mut [u8]) {
    let mut min_r = 255i32;
    let mut min_g = 255i32;
    let mut min_b = 255i32;
    let mut max_r = 0i32;
    let mut max_g = 0i32;
    let mut max_b = 0i32;

    for p in block {
        let r = p[0] as i32;
        let g = p[1] as i32;
        let b = p[2] as i32;
        if r < min_r { min_r = r; }
        if g < min_g { min_g = g; }
        if b < min_b { min_b = b; }
        if r > max_r { max_r = r; }
        if g > max_g { max_g = g; }
        if b > max_b { max_b = b; }
    }

    // Inset bounding box by 1/16 to reduce outlier distortion (Waveren 2006).
    let inset_r = (max_r - min_r) >> 4;
    let inset_g = (max_g - min_g) >> 4;
    let inset_b = (max_b - min_b) >> 4;

    min_r = (min_r + inset_r).clamp(0, 255);
    min_g = (min_g + inset_g).clamp(0, 255);
    min_b = (min_b + inset_b).clamp(0, 255);
    max_r = (max_r - inset_r).clamp(0, 255);
    max_g = (max_g - inset_g).clamp(0, 255);
    max_b = (max_b - inset_b).clamp(0, 255);

    let mut c0 = rgb_to_565(max_r as u8, max_g as u8, max_b as u8);
    let mut c1 = rgb_to_565(min_r as u8, min_g as u8, min_b as u8);

    // Ensure c0 > c1 for 4-color opaque mode (required for BC1 and BC3).
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    } else if c0 == c1 {
        // Constant color block: encode c0 == c1? In BC1, c0 <= c1 enters 3-color + transparent mode,
        // where index 0 still equals c0! To stay strictly opaque in 4-color mode, try nudging c0 up or c1 down,
        // or just emit index 0 for all pixels (which is always color0 and opaque in BC3, and opaque in BC1!).
        out[0..2].copy_from_slice(&c0.to_le_bytes());
        out[2..4].copy_from_slice(&c1.to_le_bytes());
        out[4..8].copy_from_slice(&0u32.to_le_bytes());
        return;
    }

    let p0 = rgb565_to_888(c0);
    let p1 = rgb565_to_888(c1);
    let p2 = [
        (2 * p0[0] + p1[0] + 1) / 3,
        (2 * p0[1] + p1[1] + 1) / 3,
        (2 * p0[2] + p1[2] + 1) / 3,
    ];
    let p3 = [
        (p0[0] + 2 * p1[0] + 1) / 3,
        (p0[1] + 2 * p1[1] + 1) / 3,
        (p0[2] + 2 * p1[2] + 1) / 3,
    ];
    let palette = [p0, p1, p2, p3];

    let mut indices: u32 = 0;
    for (i, px) in block.iter().enumerate() {
        let r = px[0] as i32;
        let g = px[1] as i32;
        let b = px[2] as i32;

        let mut best_idx = 0u32;
        let mut best_err = i32::MAX;
        for (idx, col) in palette.iter().enumerate() {
            let dr = r - col[0];
            let dg = g - col[1];
            let db = b - col[2];
            // Weighted Euclidean distance slightly favoring green luminance.
            let err = dr * dr * 2 + dg * dg * 4 + db * db;
            if err < best_err {
                best_err = err;
                best_idx = idx as u32;
            }
        }
        indices |= best_idx << (i * 2);
    }

    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&indices.to_le_bytes());
}

/// Encodes a 4x4 alpha channel into an 8-byte BC3 alpha block.
#[inline]
fn encode_bc3_alpha_block(block: &[[u8; 4]; 16], out: &mut [u8]) {
    let mut min_a = 255u8;
    let mut max_a = 0u8;
    for p in block {
        if p[3] < min_a { min_a = p[3]; }
        if p[3] > max_a { max_a = p[3]; }
    }

    out[0] = max_a;
    out[1] = min_a;

    if max_a == min_a {
        out[2..8].fill(0);
        return;
    }

    // 8-value alpha ramp (a0 > a1).
    let a0 = max_a as i32;
    let a1 = min_a as i32;
    let ramp = [
        a0,
        a1,
        (6 * a0 + a1 + 3) / 7,
        (5 * a0 + 2 * a1 + 3) / 7,
        (4 * a0 + 3 * a1 + 3) / 7,
        (3 * a0 + 4 * a1 + 3) / 7,
        (2 * a0 + 5 * a1 + 3) / 7,
        (a0 + 6 * a1 + 3) / 7,
    ];

    let mut bits: u64 = 0;
    for (i, p) in block.iter().enumerate() {
        let a = p[3] as i32;
        let mut best_idx = 0u64;
        let mut best_err = i32::MAX;
        for (idx, &rv) in ramp.iter().enumerate() {
            let err = (a - rv).abs();
            if err < best_err {
                best_err = err;
                best_idx = idx as u64;
            }
        }
        bits |= best_idx << (i * 3);
    }

    let le = bits.to_le_bytes();
    out[2..8].copy_from_slice(&le[0..6]);
}

#[inline]
fn encode_bc_row(
    rgba: &[u8],
    stride: usize,
    ty: usize,
    bx: usize,
    block_size: usize,
    with_alpha: bool,
    row_out: &mut [u8],
) {
    let y0 = ty * 4;
    for tx in 0..bx {
        let x0 = tx * 16;
        let mut block = [[0u8; 4]; 16];
        for r in 0..4 {
            let row_off = (y0 + r) * stride + x0;
            for c in 0..4 {
                let idx = row_off + c * 4;
                block[r * 4 + c] = [
                    rgba[idx],
                    rgba[idx + 1],
                    rgba[idx + 2],
                    rgba[idx + 3],
                ];
            }
        }

        let out_off = tx * block_size;
        if with_alpha {
            encode_bc3_alpha_block(&block, &mut row_out[out_off..out_off + 8]);
            encode_bc1_block(&block, &mut row_out[out_off + 8..out_off + 16]);
        } else {
            encode_bc1_block(&block, &mut row_out[out_off..out_off + 8]);
        }
    }
}

/// Compresses an RGBA8 image whose dimensions are multiples of 4 into BC1 or BC3.
pub fn compress_bc(rgba: &[u8], w: u32, h: u32, with_alpha: bool) -> Vec<u8> {
    let bx = (w / 4) as usize;
    let by = (h / 4) as usize;
    let block_size = if with_alpha { 16 } else { 8 };
    let row_bytes = bx * block_size;
    let mut out = vec![0u8; by * row_bytes];
    if row_bytes == 0 || by == 0 {
        return out;
    }
    let stride = (w as usize) * 4;

    if bx * by >= 2048 {
        out.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(ty, row_out)| {
                encode_bc_row(rgba, stride, ty, bx, block_size, with_alpha, row_out);
            });
    } else {
        for (ty, row_out) in out.chunks_mut(row_bytes).enumerate() {
            encode_bc_row(rgba, stride, ty, bx, block_size, with_alpha, row_out);
        }
    }

    out
}

/// Prepares an RGBA8 image for GPU upload with mipmaps and optional BC1/BC3 compression.
pub fn prepare_texture(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    max_dim: u32,
    use_bc: bool,
) -> PreparedTexture {
    if use_bc {
        let dst_w = nearest_pow2_clamped(src_w, 4, max_dim);
        let dst_h = nearest_pow2_clamped(src_h, 4, max_dim);
        let base = resize_rgba_bilinear(rgba, src_w, src_h, dst_w, dst_h);

        let has_alpha = base.chunks_exact(4).any(|px| px[3] < 255);
        let format = if has_alpha {
            TextureFormatKind::Bc3Srgb
        } else {
            TextureFormatKind::Bc1Srgb
        };

        let mut mips = Vec::new();
        let mut cur = base;
        let mut w = dst_w;
        let mut h = dst_h;

        loop {
            mips.push(compress_bc(&cur, w, h, has_alpha));
            if w <= 4 || h <= 4 {
                break;
            }
            let (next, nw, nh) = downsample_2x(&cur, w, h);
            if nw < 4 || nh < 4 {
                break;
            }
            cur = next;
            w = nw;
            h = nh;
        }

        PreparedTexture {
            width: dst_w,
            height: dst_h,
            format,
            mips,
        }
    } else {
        let cap = max_dim.min(512);
        let (dst_w, dst_h) = if src_w > cap || src_h > cap {
            let scale = (cap as f32 / src_w.max(src_h) as f32).min(1.0);
            (
                ((src_w as f32 * scale).round() as u32).max(1),
                ((src_h as f32 * scale).round() as u32).max(1),
            )
        } else {
            (src_w.max(1), src_h.max(1))
        };

        let base = resize_rgba_bilinear(rgba, src_w, src_h, dst_w, dst_h);
        let mut mips = Vec::new();
        let mut cur = base;
        let mut w = dst_w;
        let mut h = dst_h;
        loop {
            mips.push(cur.clone());
            if w == 1 && h == 1 {
                break;
            }
            let (next, nw, nh) = downsample_2x(&cur, w, h);
            cur = next;
            w = nw;
            h = nh;
        }

        PreparedTexture {
            width: dst_w,
            height: dst_h,
            format: TextureFormatKind::Rgba8Srgb,
            mips,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nearest_pow2() {
        assert_eq!(nearest_pow2_clamped(1025, 4, 2048), 1024);
        assert_eq!(nearest_pow2_clamped(953, 4, 2048), 1024);
        assert_eq!(nearest_pow2_clamped(489, 4, 2048), 512);
        assert_eq!(nearest_pow2_clamped(1024, 4, 512), 512);
        assert_eq!(nearest_pow2_clamped(2, 4, 2048), 4);
    }

    #[test]
    fn test_bc1_opaque_mip_sizes() {
        let w = 64u32;
        let h = 32u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = (x * 4) as u8;
                rgba[i + 1] = (y * 8) as u8;
                rgba[i + 2] = 128;
                rgba[i + 3] = 255;
            }
        }
        let prep = prepare_texture(&rgba, w, h, 2048, true);
        assert_eq!(prep.format, TextureFormatKind::Bc1Srgb);
        assert_eq!(prep.width, 64);
        assert_eq!(prep.height, 32);
        // Mips: 64x32, 32x16, 16x8, 8x4 -> 4 levels
        assert_eq!(prep.mips.len(), 4);
        assert_eq!(prep.mips[0].len(), (64 / 4) * (32 / 4) * 8);
        assert_eq!(prep.mips[3].len(), (8 / 4) * (4 / 4) * 8);
    }

    #[test]
    fn test_bc3_alpha_detection() {
        let mut rgba = vec![255u8; 16 * 16 * 4];
        rgba[3] = 120;
        let prep = prepare_texture(&rgba, 16, 16, 2048, true);
        assert_eq!(prep.format, TextureFormatKind::Bc3Srgb);
        assert_eq!(prep.mips.len(), 3); // 16x16, 8x8, 4x4
        assert_eq!(prep.mips[0].len(), 4 * 4 * 16);
    }

    #[test]
    fn test_rgba_fallback() {
        let rgba = vec![200u8; 16 * 16 * 4];
        let prep = prepare_texture(&rgba, 16, 16, 2048, false);
        assert_eq!(prep.format, TextureFormatKind::Rgba8Srgb);
        assert_eq!(prep.mips.len(), 5); // 16, 8, 4, 2, 1
        assert_eq!(prep.mips[0].len(), 16 * 16 * 4);
    }

    #[test]
    fn test_parallel_bc1_compression() {
        let w = 256u32;
        let h = 128u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = (x & 255) as u8;
                rgba[i + 1] = ((y * 2) & 255) as u8;
                rgba[i + 2] = 192;
                rgba[i + 3] = 255;
            }
        }
        let compressed = compress_bc(&rgba, w, h, false);
        assert_eq!(compressed.len(), (w as usize / 4) * (h as usize / 4) * 8);
        assert!(compressed.iter().any(|&b| b != 0));
    }
}
