/// Fast boundary-preserving grid-clustering LOD generator.

#[derive(Debug, Clone)]
pub enum IndexData {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl IndexData {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            IndexData::U16(v) => bytemuck::cast_slice(v),
            IndexData::U32(v) => bytemuck::cast_slice(v),
        }
    }

    pub fn index_format(&self) -> wgpu::IndexFormat {
        match self {
            IndexData::U16(_) => wgpu::IndexFormat::Uint16,
            IndexData::U32(_) => wgpu::IndexFormat::Uint32,
        }
    }

    pub fn count(&self) -> u32 {
        match self {
            IndexData::U16(v) => v.len() as u32,
            IndexData::U32(v) => v.len() as u32,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LodLevel {
    pub indices: IndexData,
    pub tri_count: u32,
}

fn pack_indices(indices: Vec<u32>, vertex_count: usize) -> IndexData {
    if vertex_count <= 65535 {
        let u16s: Vec<u16> = indices.into_iter().map(|i| i as u16).collect();
        IndexData::U16(u16s)
    } else {
        IndexData::U32(indices)
    }
}

/// Generates LOD0 (original) plus up to 3 progressively coarser LODs using
/// boundary-preserving spatial grid vertex clustering.
pub fn generate_lods(
    positions: &[[f32; 3]],
    indices: &[u32],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> Vec<LodLevel> {
    let vert_count = positions.len();
    let orig_tris = (indices.len() / 3) as u32;

    let mut levels = Vec::with_capacity(4);
    levels.push(LodLevel {
        indices: pack_indices(indices.to_vec(), vert_count),
        tri_count: orig_tris,
    });

    if orig_tris < 4096 || vert_count == 0 {
        return levels;
    }

    let ext_x = (aabb_max[0] - aabb_min[0]).max(1e-5);
    let ext_y = (aabb_max[1] - aabb_min[1]).max(1e-5);
    let ext_z = (aabb_max[2] - aabb_min[2]).max(1e-5);
    let max_ext = ext_x.max(ext_y).max(ext_z);
    let boundary_eps = max_ext * 1e-4;

    // Precompute boundary flag per vertex so tile seams stay watertight across LODs.
    let mut is_boundary = vec![false; vert_count];
    for (vi, p) in positions.iter().enumerate() {
        if (p[0] - aabb_min[0]).abs() <= boundary_eps
            || (p[0] - aabb_max[0]).abs() <= boundary_eps
            || (p[1] - aabb_min[1]).abs() <= boundary_eps
            || (p[1] - aabb_max[1]).abs() <= boundary_eps
            || (p[2] - aabb_min[2]).abs() <= boundary_eps
            || (p[2] - aabb_max[2]).abs() <= boundary_eps
        {
            is_boundary[vi] = true;
        }
    }

    let mut prev_tris = orig_tris;
    for &grid_dim in &[96u32, 40u32, 16u32] {
        let cell_size = max_ext / (grid_dim as f32);
        let inv_cell = 1.0 / cell_size.max(1e-9);

        let nx = ((ext_x * inv_cell).ceil() as usize).clamp(1, grid_dim as usize);
        let ny = ((ext_y * inv_cell).ceil() as usize).clamp(1, grid_dim as usize);
        let nz = ((ext_z * inv_cell).ceil() as usize).clamp(1, grid_dim as usize);

        let total_cells = nx * ny * nz;
        // Flat table when small enough (96^3 = 884k -> 3.5MB max, wait: usually one axis like Y is thin).
        // If total_cells <= 262_144, use flat vec; otherwise use a compact open-addressed hash table.
        let mut vert_remap = vec![0u32; vert_count];

        if total_cells <= 262_144 {
            let mut best_vert = vec![u32::MAX; total_cells];
            let mut best_score = vec![f32::INFINITY; total_cells];

            for (vi, p) in positions.iter().enumerate() {
                let cx = (((p[0] - aabb_min[0]) * inv_cell) as usize).min(nx - 1);
                let cy = (((p[1] - aabb_min[1]) * inv_cell) as usize).min(ny - 1);
                let cz = (((p[2] - aabb_min[2]) * inv_cell) as usize).min(nz - 1);
                let cell_idx = (cz * ny + cy) * nx + cx;

                let center_x = aabb_min[0] + (cx as f32 + 0.5) * cell_size;
                let center_y = aabb_min[1] + (cy as f32 + 0.5) * cell_size;
                let center_z = aabb_min[2] + (cz as f32 + 0.5) * cell_size;

                let dx = p[0] - center_x;
                let dy = p[1] - center_y;
                let dz = p[2] - center_z;
                let dist2 = dx * dx + dy * dy + dz * dz;
                // Boundary vertices strictly win over interior vertices inside the same cell.
                let score = if is_boundary[vi] {
                    dist2
                } else {
                    dist2 + cell_size * cell_size * 100.0
                };

                if score < best_score[cell_idx] {
                    best_score[cell_idx] = score;
                    best_vert[cell_idx] = vi as u32;
                }
            }

            for (vi, p) in positions.iter().enumerate() {
                let cx = (((p[0] - aabb_min[0]) * inv_cell) as usize).min(nx - 1);
                let cy = (((p[1] - aabb_min[1]) * inv_cell) as usize).min(ny - 1);
                let cz = (((p[2] - aabb_min[2]) * inv_cell) as usize).min(nz - 1);
                let cell_idx = (cz * ny + cy) * nx + cx;
                vert_remap[vi] = best_vert[cell_idx];
            }
        } else {
            // Open-addressed hash table for large 3D grids.
            let cap = (vert_count * 2).next_power_of_two().max(1024);
            let mask = cap - 1;
            let mut keys = vec![u64::MAX; cap];
            let mut best_vert = vec![u32::MAX; cap];
            let mut best_score = vec![f32::INFINITY; cap];

            #[inline]
            fn hash_key(k: u64) -> usize {
                let mut x = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                x ^= x >> 30;
                x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                (x ^ (x >> 27)) as usize
            }

            for (vi, p) in positions.iter().enumerate() {
                let cx = (((p[0] - aabb_min[0]) * inv_cell) as usize).min(nx - 1) as u64;
                let cy = (((p[1] - aabb_min[1]) * inv_cell) as usize).min(ny - 1) as u64;
                let cz = (((p[2] - aabb_min[2]) * inv_cell) as usize).min(nz - 1) as u64;
                let key = (cz << 40) | (cy << 20) | cx;

                let center_x = aabb_min[0] + (cx as f32 + 0.5) * cell_size;
                let center_y = aabb_min[1] + (cy as f32 + 0.5) * cell_size;
                let center_z = aabb_min[2] + (cz as f32 + 0.5) * cell_size;
                let dx = p[0] - center_x;
                let dy = p[1] - center_y;
                let dz = p[2] - center_z;
                let dist2 = dx * dx + dy * dy + dz * dz;
                let score = if is_boundary[vi] {
                    dist2
                } else {
                    dist2 + cell_size * cell_size * 100.0
                };

                let mut slot = hash_key(key) & mask;
                loop {
                    let k = keys[slot];
                    if k == u64::MAX {
                        keys[slot] = key;
                        best_vert[slot] = vi as u32;
                        best_score[slot] = score;
                        break;
                    } else if k == key {
                        if score < best_score[slot] {
                            best_score[slot] = score;
                            best_vert[slot] = vi as u32;
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }

            for (vi, p) in positions.iter().enumerate() {
                let cx = (((p[0] - aabb_min[0]) * inv_cell) as usize).min(nx - 1) as u64;
                let cy = (((p[1] - aabb_min[1]) * inv_cell) as usize).min(ny - 1) as u64;
                let cz = (((p[2] - aabb_min[2]) * inv_cell) as usize).min(nz - 1) as u64;
                let key = (cz << 40) | (cy << 20) | cx;
                let mut slot = hash_key(key) & mask;
                while keys[slot] != key {
                    slot = (slot + 1) & mask;
                }
                vert_remap[vi] = best_vert[slot];
            }
        }

        let mut lod_indices = Vec::with_capacity(indices.len() / 4);
        for tri in indices.chunks_exact(3) {
            let r0 = vert_remap[tri[0] as usize];
            let r1 = vert_remap[tri[1] as usize];
            let r2 = vert_remap[tri[2] as usize];
            if r0 != r1 && r1 != r2 && r2 != r0 {
                lod_indices.push(r0);
                lod_indices.push(r1);
                lod_indices.push(r2);
            }
        }

        let new_tris = (lod_indices.len() / 3) as u32;
        if new_tris >= 4 && new_tris < (prev_tris * 70) / 100 {
            prev_tris = new_tris;
            levels.push(LodLevel {
                indices: pack_indices(lod_indices, vert_count),
                tri_count: new_tris,
            });
        }
    }

    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lod_generation_grid_mesh() {
        // Create a 100x100 vertex grid -> 99*99*2 = 19,602 triangles.
        let n = 100usize;
        let mut positions = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                positions.push([x as f32, 0.0, y as f32]);
            }
        }
        let mut indices = Vec::with_capacity((n - 1) * (n - 1) * 6);
        for y in 0..(n - 1) {
            for x in 0..(n - 1) {
                let i0 = (y * n + x) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + n as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        let lods = generate_lods(&positions, &indices, [0.0, 0.0, 0.0], [99.0, 0.0, 99.0]);
        assert!(lods.len() >= 2, "expected multiple LODs, got {}", lods.len());
        assert_eq!(lods[0].tri_count, 19602);
        for w in lods.windows(2) {
            assert!(w[1].tri_count < w[0].tri_count);
            assert!(w[1].tri_count >= 4);
        }
        // Check indices are in bounds and non-degenerate.
        for lvl in &lods {
            match &lvl.indices {
                IndexData::U16(v) => {
                    for tri in v.chunks_exact(3) {
                        assert!(tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0]);
                        assert!((tri[0] as usize) < positions.len());
                    }
                }
                IndexData::U32(v) => {
                    for tri in v.chunks_exact(3) {
                        assert!(tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0]);
                        assert!((tri[0] as usize) < positions.len());
                    }
                }
            }
        }
    }
}
