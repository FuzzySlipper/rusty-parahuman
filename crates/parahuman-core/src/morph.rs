//! Pure-Rust MPFB2 macro + detail morph evaluator and Low/Medium LOD mesh builder.

use crate::aspack::{EyeAnchorSpec, LowProxyPack, MeshPack, TargetBank};
use crate::recipe::{CharacterRecipe, Lod};

/// Canonical MPFB2 anatomical region IDs carried in `BodyMeshData::regions`.
pub const REGION_TORSO: u8 = 0;
pub const REGION_HEAD: u8 = 1;
pub const REGION_NECK: u8 = 2;
pub const REGION_ARM_L: u8 = 3;
pub const REGION_ARM_R: u8 = 4;
pub const REGION_HAND_L: u8 = 5;
pub const REGION_HAND_R: u8 = 6;
pub const REGION_LEG_L: u8 = 7;
pub const REGION_LEG_R: u8 = 8;
pub const REGION_FOOT_L: u8 = 9;
pub const REGION_FOOT_R: u8 = 10;

/// Regions culled in headless / first-person (FPS) mode (head + neck).
pub const HEADLESS_EXCLUDED_REGIONS: [u8; 2] = [REGION_HEAD, REGION_NECK];

#[derive(Debug, Clone, Copy)]
pub struct EyePlacement {
    pub center: [f32; 3],
    pub radius: f32,
}

#[derive(Debug, Clone)]
pub struct FaceLandmarks {
    pub crown: [f32; 3],
    pub jaw: [f32; 3],
    pub nose_tip: [f32; 3],
    pub eye_l: EyePlacement,
    pub eye_r: EyePlacement,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub head_size_m: [f32; 3],
}

impl FaceLandmarks {
    /// Rest-space midpoint between `eye_l.center` and `eye_r.center` in Y-up
    /// metres relative to root `(0, 0, 0)`, used to tether a headless FPS body
    /// behind the player camera.
    ///
    /// Ported from Asset Studio `packages/parahuman/src/human.ts::getEyeAnchorRest`.
    pub fn eye_anchor_rest(&self) -> [f32; 3] {
        [
            0.5 * (self.eye_l.center[0] + self.eye_r.center[0]),
            0.5 * (self.eye_l.center[1] + self.eye_r.center[1]),
            0.5 * (self.eye_l.center[2] + self.eye_r.center[2]),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct MorphOutput {
    /// Morphed skin positions in Y-up metres (`skin_verts * 3`), grounded at Y = 0.
    pub skin_positions: Vec<f32>,
    /// Scale factor applied relative to unmorphed base mesh bounds `[sx, sy, sz]`.
    pub scale_xyz: [f32; 3],
    pub landmarks: FaceLandmarks,
    pub gender_scalar: f32,
}

#[derive(Debug, Clone)]
pub struct BodyMeshData {
    pub lod: Lod,
    /// Render-space vertex positions (`render_verts * 3`), Y-up metres.
    pub positions: Vec<f32>,
    /// Smooth per-vertex normals (`render_verts * 3`).
    pub normals: Vec<f32>,
    /// Canonical MPFB2 UV coordinates (`render_verts * 2`).
    pub uvs: Vec<f32>,
    /// Triangle index buffer (`triangles * 3`).
    pub indices: Vec<u32>,
    /// Mapping from render vertex index -> MPFB2 skin vertex index (used for skinning quantization).
    pub uv_map: Vec<u16>,
    /// Per-render-vertex MPFB2 anatomical region ID (for clothing occlusion culling).
    pub regions: Vec<u8>,
}

impl BodyMeshData {
    /// Returns a filtered triangle index buffer keeping every triangle `(a, b, c)`
    /// where none of `self.regions[a|b|c]` is in `excluded`.
    ///
    /// Keeps the exact same vertex, UV, and skinning buffers so filtered views
    /// stay in 1:1 animation lockstep with the full body mesh.
    ///
    /// Ported from Asset Studio `packages/parahuman/src/human.ts::applyHeadlessToMesh`.
    pub fn indices_without_regions(&self, excluded: &[u8]) -> Vec<u32> {
        if excluded.is_empty() || self.regions.is_empty() {
            return self.indices.clone();
        }
        let mut kept = Vec::with_capacity(self.indices.len());
        for tri in self.indices.as_chunks::<3>().0 {
            let ra = self.regions.get(tri[0] as usize).copied().unwrap_or(0);
            let rb = self.regions.get(tri[1] as usize).copied().unwrap_or(0);
            let rc = self.regions.get(tri[2] as usize).copied().unwrap_or(0);
            if excluded.contains(&ra) || excluded.contains(&rb) || excluded.contains(&rc) {
                continue;
            }
            kept.extend_from_slice(tri);
        }
        kept
    }

    /// Returns a headless (FPS) triangle index buffer with head (`1`) and neck (`2`)
    /// regions culled while leaving torso, arms, hands, legs, and feet intact on
    /// the same vertex and skinning buffers.
    pub fn headless_indices(&self) -> Vec<u32> {
        self.indices_without_regions(&HEADLESS_EXCLUDED_REGIONS)
    }

    /// Returns a triangle index buffer keeping only arm and hand triangles
    /// (`regions` in `3 | 4 | 5 | 6`) for floating FPS viewmodel arms.
    pub fn arms_only_indices(&self) -> Vec<u32> {
        if self.regions.is_empty() {
            return Vec::new();
        }
        let is_arm_hand = |r: u8| {
            matches!(
                r,
                REGION_ARM_L | REGION_ARM_R | REGION_HAND_L | REGION_HAND_R
            )
        };
        let mut kept = Vec::new();
        for tri in self.indices.as_chunks::<3>().0 {
            let ra = self.regions.get(tri[0] as usize).copied().unwrap_or(0);
            let rb = self.regions.get(tri[1] as usize).copied().unwrap_or(0);
            let rc = self.regions.get(tri[2] as usize).copied().unwrap_or(0);
            if is_arm_hand(ra) && is_arm_hand(rb) && is_arm_hand(rc) {
                kept.extend_from_slice(tri);
            }
        }
        kept
    }
}

#[inline]
fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// Share of crown-to-collar height the head-size blend spans along the neck
/// (Asset Studio `packages/parahuman/src/kernel/sculpt.ts::HEAD_BLEND_SPAN`).
const HEAD_BLEND_SPAN: f64 = 0.22;

/// Smoothly scales skull and face vertices (`regions` 1 and 2) around the
/// top-of-neck pivot ring so `frame.headSize` changes head size without
/// stretching the neck or shifting the collar ring.
///
/// Ported from Asset Studio `packages/parahuman/src/kernel/morph.ts` +
/// `sculpt.ts::headScaleRig`.
fn apply_head_size_scale(pos: &mut [f64], mesh: &MeshPack, head_scale: f64) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let n = mesh.skin_verts;
    if mesh.regions.len() < n || mesh.base.len() < n * 3 || pos.len() < n * 3 {
        return;
    }
    let in_head = |i: usize| -> bool { matches!(mesh.regions[i], 1 | 2) };

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for tri in mesh.skin_tri.as_chunks::<3>().0 {
        let (a, b, c) = (
            usize::from(tri[0]),
            usize::from(tri[1]),
            usize::from(tri[2]),
        );
        if a < n && b < n && c < n {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                }
                if !adj[v].contains(&u) {
                    adj[v].push(u);
                }
            }
        }
    }

    let mut dist = vec![f64::INFINITY; n];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    let mut crown_y = f64::NEG_INFINITY;
    let mut join_y = f64::INFINITY;
    for i in 0..n {
        if !in_head(i) {
            continue;
        }
        let y = f64::from(mesh.base[i * 3 + 1]);
        crown_y = crown_y.max(y);
        if adj[i].iter().any(|&j| !in_head(j)) {
            dist[i] = 0.0;
            join_y = join_y.min(y);
            heap.push(Reverse((0.0f64.to_bits(), i)));
        }
    }
    if !crown_y.is_finite() {
        return;
    }

    while let Some(Reverse((d_bits, u))) = heap.pop() {
        let d_u = f64::from_bits(d_bits);
        if d_u > dist[u] + 1e-12 {
            continue;
        }
        let pu = [
            f64::from(mesh.base[u * 3]),
            f64::from(mesh.base[u * 3 + 1]),
            f64::from(mesh.base[u * 3 + 2]),
        ];
        for &v in &adj[u] {
            if !in_head(v) {
                continue;
            }
            let dx = f64::from(mesh.base[v * 3]) - pu[0];
            let dy = f64::from(mesh.base[v * 3 + 1]) - pu[1];
            let dz = f64::from(mesh.base[v * 3 + 2]) - pu[2];
            let nd = d_u + (dx * dx + dy * dy + dz * dz).sqrt();
            if nd + 1e-9 < dist[v] {
                dist[v] = nd;
                heap.push(Reverse((nd.to_bits(), v)));
            }
        }
    }

    let band = HEAD_BLEND_SPAN * (crown_y - join_y);
    let banded = band.is_finite() && band > 0.0;
    let mut weight = vec![0.0f64; n];
    let mut pivot = Vec::new();
    for i in 0..n {
        if !in_head(i) {
            continue;
        }
        weight[i] = if banded {
            let t = (dist[i] / band).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        } else {
            1.0
        };
        if banded && dist[i] >= band && dist[i] < band * 1.25 {
            pivot.push(i);
        }
    }

    let pivot_ids: &[usize] = if !pivot.is_empty() {
        &pivot
    } else if let Some(neck) = mesh.landmarks.get("neck") {
        neck.as_slice()
    } else {
        return;
    };
    if pivot_ids.is_empty() {
        return;
    }
    let (mut nx, mut ny, mut nz) = (0.0, 0.0, 0.0);
    let mut count = 0.0;
    for &i in pivot_ids {
        if i < n {
            nx += pos[i * 3];
            ny += pos[i * 3 + 1];
            nz += pos[i * 3 + 2];
            count += 1.0;
        }
    }
    if count <= 0.0 {
        return;
    }
    nx /= count;
    ny /= count;
    nz /= count;

    for (i, &w) in weight.iter().enumerate() {
        if w > 0.0 {
            let s = 1.0 + (head_scale - 1.0) * w;
            pos[i * 3] = nx + (pos[i * 3] - nx) * s;
            pos[i * 3 + 1] = ny + (pos[i * 3 + 1] - ny) * s;
            pos[i * 3 + 2] = nz + (pos[i * 3 + 2] - nz) * s;
        }
    }
}

pub(crate) fn apply_target(pos: &mut [f64], bank: &TargetBank, id: &str, weight: f32) {
    if weight.abs() < 1e-6 {
        return;
    }
    let Some(slice) = bank.targets.get(id) else {
        return;
    };
    let f = f64::from(weight) * f64::from(bank.unit);
    for j in 0..slice.count {
        let off = slice.offset + j;
        let vi = (bank.idx[off] as usize) * 3;
        let di = off * 3;
        if vi + 2 < pos.len() && di + 2 < bank.deltas.len() {
            pos[vi] += f * f64::from(bank.deltas[di]);
            pos[vi + 1] += f * f64::from(bank.deltas[di + 1]);
            pos[vi + 2] += f * f64::from(bank.deltas[di + 2]);
        }
    }
}

fn push_bipolar(out: &mut Vec<(String, f32)>, decr: &str, incr: &str, signed: f32) {
    let s = signed.clamp(-1.25, 1.25);
    if s < -1e-4 {
        out.push((decr.to_owned(), -s));
    } else if s > 1e-4 {
        out.push((incr.to_owned(), s));
    }
}

/// The front-most (largest z) vertex within 1 cm of the midline whose
/// height is between `low` and `high`.
fn front_on_midline(positions: &[f32], low: f32, high: f32) -> Option<[f32; 3]> {
    const MIDLINE: f32 = 0.01;
    positions
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|p| p[0].abs() < MIDLINE && p[1] > low && p[1] < high)
        .max_by(|a, b| a[2].total_cmp(&b[2]))
        .copied()
}

pub(crate) fn centroid_of(pos: &[f32], indices: &[usize]) -> [f32; 3] {
    if indices.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for &idx in indices {
        let o = idx * 3;
        if o + 2 < pos.len() {
            sum[0] += f64::from(pos[o]);
            sum[1] += f64::from(pos[o + 1]);
            sum[2] += f64::from(pos[o + 2]);
            n += 1;
        }
    }
    if n == 0 {
        return [0.0; 3];
    }
    let inv = 1.0 / (n as f64);
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

fn measure_eye(pos: &[f32], spec: &EyeAnchorSpec, scale_y: f32) -> EyePlacement {
    let anchor = centroid_of(pos, &spec.anchors);
    let center = [
        anchor[0] + spec.offset[0] * scale_y,
        anchor[1] + spec.offset[1] * scale_y,
        anchor[2] + spec.offset[2] * scale_y,
    ];
    EyePlacement {
        center,
        radius: (spec.radius * scale_y).max(0.010),
    }
}

/// Read the first numeric value present across `keys` (falling back to
/// `default`), supporting Asset Studio canonical keys (`frame.height`,
/// `body.fat`) alongside `rusty-parahuman` aliases (`body.height`, `body.weight`).
fn param_f32_any(recipe: &CharacterRecipe, keys: &[&str], default: f32) -> f32 {
    for &key in keys {
        if let Some(value) = recipe.params.get(key) {
            if let Some(n) = value.as_f64() {
                return n as f32;
            }
            if let Some(s) = value.as_str().and_then(|s| s.parse::<f32>().ok()) {
                return s;
            }
        }
    }
    default
}

/// Evaluate MPFB2 base + macro + breast + key facial detail morphs in pure Rust.
pub fn evaluate_morph(
    mesh: &MeshPack,
    macro_bank: &TargetBank,
    detail_bank: &TargetBank,
    recipe: &CharacterRecipe,
) -> MorphOutput {
    let mut pos: Vec<f64> = mesh.base.iter().map(|&v| f64::from(v)).collect();

    let g = recipe.gender_scalar();
    let age = clamp01(recipe.param_f32("body.age", 0.35)).max(0.1875);
    let muscle = clamp01(recipe.param_f32("body.muscle", 0.50));
    let weight = clamp01(param_f32_any(recipe, &["body.weight", "body.fat"], 0.45));
    let target_height_m =
        param_f32_any(recipe, &["body.height", "frame.height"], 1.72).clamp(1.35, 2.25);
    let height_ratio = clamp01((target_height_m - 1.45) / 0.55);
    let proportions = clamp01(recipe.param_f32("body.proportions", 0.50));

    let gender_parts = [("female", 1.0 - g), ("male", g)];
    let age_parts: [(&str, f32); 2] = if age < 0.5 {
        let t = (age - 0.1875) / 0.3125;
        [("child", 1.0 - t), ("young", t)]
    } else {
        let t = (age - 0.5) / 0.5;
        [("young", 1.0 - t), ("old", t)]
    };
    let muscle_parts: [(&str, f32); 2] = if muscle < 0.5 {
        [
            ("minmuscle", 1.0 - 2.0 * muscle),
            ("averagemuscle", 2.0 * muscle),
        ]
    } else {
        [
            ("averagemuscle", 2.0 - 2.0 * muscle),
            ("maxmuscle", 2.0 * muscle - 1.0),
        ]
    };
    let weight_parts: [(&str, f32); 2] = if weight < 0.5 {
        [
            ("minweight", 1.0 - 2.0 * weight),
            ("averageweight", 2.0 * weight),
        ]
    } else {
        [
            ("averageweight", 2.0 - 2.0 * weight),
            ("maxweight", 2.0 * weight - 1.0),
        ]
    };
    let height_parts = [
        ("minheight", (1.0 - 2.0 * height_ratio).max(0.0)),
        ("maxheight", (2.0 * height_ratio - 1.0).max(0.0)),
    ];
    let prop_parts = [
        ("uncommonproportions", (1.0 - 2.0 * proportions).max(0.0)),
        ("idealproportions", (2.0 * proportions - 1.0).max(0.0)),
    ];

    for (gn, gw) in gender_parts {
        if gw <= 1e-6 {
            continue;
        }
        for (an, aw) in age_parts {
            if aw <= 1e-6 {
                continue;
            }
            apply_target(&mut pos, macro_bank, &format!("race-{gn}-{an}"), gw * aw);
            for (mn, mw) in muscle_parts {
                if mw <= 1e-6 {
                    continue;
                }
                for (wn, ww) in weight_parts {
                    let b = gw * aw * mw * ww;
                    if b <= 1e-6 {
                        continue;
                    }
                    apply_target(
                        &mut pos,
                        macro_bank,
                        &format!("universal-{gn}-{an}-{mn}-{wn}"),
                        b,
                    );
                    for (hn, hw) in height_parts {
                        if b * hw > 1e-6 {
                            apply_target(
                                &mut pos,
                                macro_bank,
                                &format!("height-{gn}-{an}-{mn}-{wn}-{hn}"),
                                b * hw,
                            );
                        }
                    }
                    for (pn, pw) in prop_parts {
                        if b * pw > 1e-6 {
                            apply_target(
                                &mut pos,
                                macro_bank,
                                &format!("proportions-{gn}-{an}-{mn}-{wn}-{pn}"),
                                b * pw,
                            );
                        }
                    }
                }
            }
        }
    }

    // Female breast targets (strictly gated off for male builds)
    let bust = clamp01(recipe.param_f32("body.chestShape", if g < 0.5 { 0.45 } else { 0.10 }));
    let female_w = (1.0 - g).max(if bust > 0.25 {
        ((bust - 0.25) / 0.45).min(1.0)
    } else {
        0.0
    });
    if female_w > 0.05 && g < 0.5 {
        let cup_parts: [(&str, f32); 2] = if bust < 0.5 {
            [("mincup", 1.0 - 2.0 * bust), ("averagecup", 2.0 * bust)]
        } else {
            [
                ("averagecup", 2.0 - 2.0 * bust),
                ("maxcup", 2.0 * bust - 1.0),
            ]
        };
        let firm = clamp01(recipe.param_f32("body.breastFirmness", 0.55));
        let firm_parts: [(&str, f32); 2] = if firm < 0.5 {
            [
                ("minfirmness", 1.0 - 2.0 * firm),
                ("averagefirmness", 2.0 * firm),
            ]
        } else {
            [
                ("averagefirmness", 2.0 - 2.0 * firm),
                ("maxfirmness", 2.0 * firm - 1.0),
            ]
        };
        for (an, aw) in age_parts {
            if an == "child" || aw <= 1e-6 {
                continue;
            }
            for (mn, mw) in muscle_parts {
                for (wn, ww) in weight_parts {
                    for (cn, cw) in cup_parts {
                        for (fnm, fw) in firm_parts {
                            if cn == "averagecup" && fnm == "averagefirmness" {
                                continue;
                            }
                            let wt = female_w * aw * mw * ww * cw * fw;
                            if wt > 1e-6 {
                                apply_target(
                                    &mut pos,
                                    macro_bank,
                                    &format!("breast-{an}-{mn}-{wn}-{cn}-{fnm}"),
                                    wt,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // Detail facial & body targets
    let mut detail = Vec::new();
    push_bipolar(
        &mut detail,
        "head.jaw.width.decr",
        "head.jaw.width.incr",
        recipe.param_f32("head.jawWidth", 0.0),
    );
    push_bipolar(
        &mut detail,
        "head.cheekbones.decr",
        "head.cheekbones.incr",
        recipe.param_f32("head.cheekbones", 0.0),
    );
    push_bipolar(
        &mut detail,
        "nose.length.decr",
        "nose.length.incr",
        recipe.param_f32("head.noseLength", 0.0),
    );
    push_bipolar(
        &mut detail,
        "nose.width.decr",
        "nose.width.incr",
        recipe.param_f32("head.noseWidth", 0.0),
    );
    push_bipolar(
        &mut detail,
        "mouth.width.decr",
        "mouth.width.incr",
        recipe.param_f32("head.mouthWidth", 0.0),
    );
    push_bipolar(
        &mut detail,
        "eyes.size.decr",
        "eyes.size.incr",
        recipe.param_f32("head.eyeSize", 0.0),
    );
    // Bilateral fingertip claw/talon taper (`packages/parahuman/src/kernel/morph.ts`).
    let hand_claws = clamp01(recipe.param_f32("body.handClaws", 0.0));
    if hand_claws > 1e-4 {
        detail.push(("hand.claws".to_owned(), hand_claws));
    }
    for (id, w) in detail {
        apply_target(&mut pos, detail_bank, &id, w);
    }

    // Smooth head-size scaling around the top-of-neck pivot ring (ported from
    // Asset Studio `packages/parahuman/src/kernel/morph.ts` + `sculpt.ts::headScaleRig`).
    let head_scale = f64::from(recipe.param_f32("frame.headSize", 1.0).clamp(0.84, 1.18));
    if (head_scale - 1.0).abs() > 1e-4 {
        apply_head_size_scale(&mut pos, mesh, head_scale);
    }

    // Measure bounds and ground soles cleanly at Y = 0, scaling height to target_height_m
    let mut min_b = [f64::INFINITY; 3];
    let mut max_b = [f64::NEG_INFINITY; 3];
    for c in pos.as_chunks::<3>().0 {
        for a in 0..3 {
            if c[a] < min_b[a] {
                min_b[a] = c[a];
            }
            if c[a] > max_b[a] {
                max_b[a] = c[a];
            }
        }
    }
    let raw_h = (max_b[1] - min_b[1]).max(0.5);
    let h_scale = f64::from(target_height_m) / raw_h;
    let mut skin_positions = Vec::with_capacity(pos.len());
    for c in pos.as_chunks::<3>().0 {
        skin_positions.push((c[0] * h_scale) as f32);
        skin_positions.push(((c[1] - min_b[1]) * h_scale) as f32);
        skin_positions.push((c[2] * h_scale) as f32);
    }

    let mut base_min = [f32::INFINITY; 3];
    let mut base_max = [f32::NEG_INFINITY; 3];
    for c in mesh.base.as_chunks::<3>().0 {
        for a in 0..3 {
            if c[a] < base_min[a] {
                base_min[a] = c[a];
            }
            if c[a] > base_max[a] {
                base_max[a] = c[a];
            }
        }
    }
    let mut cur_min = [f32::INFINITY; 3];
    let mut cur_max = [f32::NEG_INFINITY; 3];
    for c in skin_positions.as_chunks::<3>().0 {
        for a in 0..3 {
            if c[a] < cur_min[a] {
                cur_min[a] = c[a];
            }
            if c[a] > cur_max[a] {
                cur_max[a] = c[a];
            }
        }
    }
    let scale_xyz = [
        (cur_max[0] - cur_min[0]) / (base_max[0] - base_min[0]).max(1e-4),
        (cur_max[1] - cur_min[1]) / (base_max[1] - base_min[1]).max(1e-4),
        (cur_max[2] - cur_min[2]) / (base_max[2] - base_min[2]).max(1e-4),
    ];

    let crown = mesh
        .landmarks
        .get("crown")
        .map(|ids| centroid_of(&skin_positions, ids))
        .unwrap_or([0.0, cur_max[1], 0.0]);
    let jaw = mesh
        .landmarks
        .get("jaw")
        .map(|ids| centroid_of(&skin_positions, ids))
        .unwrap_or([0.0, cur_max[1] - 0.21, 0.02]);
    let eye_l = measure_eye(&skin_positions, &mesh.eye_l, scale_xyz[1]);
    let eye_r = measure_eye(&skin_positions, &mesh.eye_r, scale_xyz[1]);
    // Asset Studio's exports name no nose tip: it is the face's front-most
    // point on the midline between the jaw and the eyes.
    let nose_tip = mesh
        .landmarks
        .get("noseTip")
        .map(|ids| centroid_of(&skin_positions, ids))
        .or_else(|| {
            let eyes_y = 0.5 * (eye_l.center[1] + eye_r.center[1]);
            front_on_midline(&skin_positions, jaw[1], eyes_y)
        })
        .unwrap_or([0.0, cur_max[1] - 0.13, 0.04]);

    // Measure head bounding dimensions above jaw for wardrobe hair/helmet fitting
    let mut hx = [f32::INFINITY, f32::NEG_INFINITY];
    let mut hy = [f32::INFINITY, f32::NEG_INFINITY];
    let mut hz = [f32::INFINITY, f32::NEG_INFINITY];
    let jaw_cut = jaw[1] - 0.015;
    for c in skin_positions.as_chunks::<3>().0 {
        if c[1] >= jaw_cut {
            hx[0] = hx[0].min(c[0]);
            hx[1] = hx[1].max(c[0]);
            hy[0] = hy[0].min(c[1]);
            hy[1] = hy[1].max(c[1]);
            hz[0] = hz[0].min(c[2]);
            hz[1] = hz[1].max(c[2]);
        }
    }
    let head_size_m = [
        (hx[1] - hx[0]).max(0.14),
        (hy[1] - hy[0]).max(0.18),
        (hz[1] - hz[0]).max(0.16),
    ];

    MorphOutput {
        skin_positions,
        scale_xyz,
        landmarks: FaceLandmarks {
            crown,
            jaw,
            nose_tip,
            eye_l,
            eye_r,
            bounds_min: cur_min,
            bounds_max: cur_max,
            head_size_m,
        },
        gender_scalar: g,
    }
}

/// Measures the natural waist center Y (`centerY`) for 3D belt placement directly
/// from the morphed torso (`region == 0`) skin vertices and MPFB2 landmarks.
///
/// Ported from Asset Studio `packages/parahuman/src/kernel/pattern-garments.ts::detectBodyLandmarks`
/// (continuous torso narrowest-width scan) and `wardrobe-patterns.ts::buildPatternBelt`
/// (`clamp(waistY, crotchY + 0.08 * H, bustY - 0.068 * H)`).
pub fn measure_natural_waist_y(
    skin_positions: &[f32],
    regions: &[u8],
    landmarks: &std::collections::HashMap<String, Vec<usize>>,
    height: f32,
) -> Option<f32> {
    let n_verts = skin_positions.len() / 3;
    if regions.len() != n_verts || n_verts < 32 || height <= 0.2 {
        return None;
    }

    let mut torso_pts: Vec<[f32; 2]> = Vec::new();
    let mut torso_min_y = f32::INFINITY;
    let mut ly = f32::INFINITY;
    for (v, p) in skin_positions.as_chunks::<3>().0.iter().enumerate() {
        if p[1] < ly {
            ly = p[1];
        }
        if regions[v] == 0 {
            torso_pts.push([p[0], p[1]]);
            if p[1] < torso_min_y {
                torso_min_y = p[1];
            }
        }
    }
    if torso_pts.len() < 16 || !torso_min_y.is_finite() {
        return None;
    }

    let landmark_y = |name: &str| -> Option<f32> {
        let idxs = landmarks.get(name)?;
        if idxs.is_empty() {
            return None;
        }
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for &idx in idxs {
            let o = idx * 3 + 1;
            if let Some(&y) = skin_positions.get(o) {
                sum += y;
                count += 1;
            }
        }
        (count > 0).then(|| sum / count as f32)
    };

    let crotch_y = (torso_min_y + 0.017 * height).max(ly + 0.44 * height);
    let shoulder_y = match (landmark_y("shoulderL"), landmark_y("shoulderR")) {
        (Some(l), Some(r)) => 0.5 * (l + r),
        _ => ly + 0.82 * height,
    };
    let armpit_y = shoulder_y - 0.065 * height;
    let bust_y = match (landmark_y("breastL"), landmark_y("breastR")) {
        (Some(l), Some(r)) => 0.5 * (l + r),
        _ => ly + 0.707 * height,
    };

    let scan_lo = crotch_y + 0.12 * height;
    let scan_hi = armpit_y - 0.07 * height;
    let mut waist_y = crotch_y + (armpit_y - crotch_y) * 0.52;
    let mut min_half_w = f32::INFINITY;
    let mut y = scan_lo;
    while y <= scan_hi {
        let mut x_lo = f32::INFINITY;
        let mut x_hi = f32::NEG_INFINITY;
        for &[px, py] in &torso_pts {
            if (py - y).abs() <= 0.015 {
                x_lo = x_lo.min(px);
                x_hi = x_hi.max(px);
            }
        }
        if x_hi > x_lo {
            let half_w = 0.5 * (x_hi - x_lo);
            if half_w < min_half_w {
                min_half_w = half_w;
                waist_y = y;
            }
        }
        y += 0.004;
    }

    let clamp_lo = crotch_y + 0.08 * height;
    let clamp_hi = (bust_y - 0.068 * height).max(clamp_lo);
    Some(waist_y.clamp(clamp_lo, clamp_hi))
}

/// Build GPU-ready render mesh (`positions`, `normals`, `uvs`, `indices`, `uv_map`, `regions`)
/// for either `Lod::Medium` (~26k tris) or `Lod::Low` (~3k tris via `proxy-low.aspack` transfer).
pub fn build_body_mesh(
    mesh: &MeshPack,
    low_proxy: Option<&LowProxyPack>,
    morph: &MorphOutput,
    lod: Lod,
) -> BodyMeshData {
    match (lod, low_proxy) {
        (Lod::Low, Some(lp)) => build_low_lod_mesh(mesh, lp, morph),
        _ => build_medium_lod_mesh(mesh, morph),
    }
}

fn build_medium_lod_mesh(mesh: &MeshPack, morph: &MorphOutput) -> BodyMeshData {
    let mut positions = Vec::with_capacity(mesh.render_verts * 3);
    let mut regions = Vec::with_capacity(mesh.render_verts);
    for &sv in &mesh.uv_map {
        let o = (sv as usize) * 3;
        positions.push(morph.skin_positions[o]);
        positions.push(morph.skin_positions[o + 1]);
        positions.push(morph.skin_positions[o + 2]);
        regions.push(mesh.regions.get(sv as usize).copied().unwrap_or(0));
    }
    let indices: Vec<u32> = mesh.tri.iter().map(|&i| u32::from(i)).collect();
    let normals = compute_smooth_normals(&positions, &indices);
    BodyMeshData {
        lod: Lod::Medium,
        positions,
        normals,
        uvs: mesh.uv.clone(),
        indices,
        uv_map: mesh.uv_map.clone(),
        regions,
    }
}

fn build_low_lod_mesh(mesh: &MeshPack, lp: &LowProxyPack, morph: &MorphOutput) -> BodyMeshData {
    let v = if morph.gender_scalar >= 0.5 {
        &lp.male
    } else {
        &lp.female
    };
    let axis_scale = |spec: (usize, usize, f32), axis: usize| -> f32 {
        let a = spec.0 * 3 + axis;
        let b = spec.1 * 3 + axis;
        let cur = (morph.skin_positions[a] - morph.skin_positions[b]).abs();
        let ref_d = spec.2.max(1e-4);
        (cur / ref_d).clamp(0.6, 1.6)
    };
    let _ = mesh;
    let sx = axis_scale(v.x_scale, 0);
    let sy = axis_scale(v.y_scale, 1);
    let sz = axis_scale(v.z_scale, 2);

    // Barycentric transfer from morphed medium skin vertices to low-LOD skin vertices
    let mut low_skin = vec![0.0f32; v.skin_verts * 3];
    for i in 0..v.skin_verts {
        let base3 = i * 3;
        let mut px = 0.0f32;
        let mut py = 0.0f32;
        let mut pz = 0.0f32;
        for k in 0..3 {
            let sv = (v.src_v[base3 + k] as usize) * 3;
            let w = v.src_w[base3 + k];
            px += morph.skin_positions[sv] * w;
            py += morph.skin_positions[sv + 1] * w;
            pz += morph.skin_positions[sv + 2] * w;
        }
        low_skin[base3] = px + v.offset[base3] * sx;
        low_skin[base3 + 1] = py + v.offset[base3 + 1] * sy;
        low_skin[base3 + 2] = pz + v.offset[base3 + 2] * sz;
    }

    let mut positions = Vec::with_capacity(v.render_verts * 3);
    let mut uv_map_to_mpfb = Vec::with_capacity(v.render_verts);
    let mut regions = Vec::with_capacity(v.render_verts);
    for &lsv in &v.uv_map {
        let o = (lsv as usize) * 3;
        positions.push(low_skin[o]);
        positions.push(low_skin[o + 1]);
        positions.push(low_skin[o + 2]);
        // Pick highest-weight source MPFB skin vertex for clean skin-weight inheritance
        let mut best_sv = v.src_v[o];
        let mut best_w = v.src_w[o];
        for k in 1..3 {
            if v.src_w[o + k] > best_w {
                best_w = v.src_w[o + k];
                best_sv = v.src_v[o + k];
            }
        }
        uv_map_to_mpfb.push(best_sv);
        regions.push(v.regions.get(lsv as usize).copied().unwrap_or(0));
    }

    let indices: Vec<u32> = v.tri.iter().map(|&i| u32::from(i)).collect();
    let normals = compute_smooth_normals(&positions, &indices);
    BodyMeshData {
        lod: Lod::Low,
        positions,
        normals,
        uvs: v.uv.clone(),
        indices,
        uv_map: uv_map_to_mpfb,
        regions,
    }
}

pub fn compute_smooth_normals(positions: &[f32], indices: &[u32]) -> Vec<f32> {
    let mut normals = vec![0.0f32; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let i0 = (tri[0] as usize) * 3;
        let i1 = (tri[1] as usize) * 3;
        let i2 = (tri[2] as usize) * 3;
        if i0 + 2 >= positions.len() || i1 + 2 >= positions.len() || i2 + 2 >= positions.len() {
            continue;
        }
        let ux = positions[i1] - positions[i0];
        let uy = positions[i1 + 1] - positions[i0 + 1];
        let uz = positions[i1 + 2] - positions[i0 + 2];
        let vx = positions[i2] - positions[i0];
        let vy = positions[i2 + 1] - positions[i0 + 1];
        let vz = positions[i2 + 2] - positions[i0 + 2];
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        for idx in [i0, i1, i2] {
            normals[idx] += nx;
            normals[idx + 1] += ny;
            normals[idx + 2] += nz;
        }
    }
    for n in normals.as_chunks_mut::<3>().0 {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-8 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            n[1] = 1.0;
        }
    }
    normals
}

#[cfg(test)]
mod nose_tests {
    use super::front_on_midline;

    #[test]
    fn the_nose_tip_is_the_front_most_midline_point_between_jaw_and_eyes() {
        let face = [
            0.0, 1.60, 0.17, // nose tip
            0.0, 1.57, 0.16, // lips
            0.0, 1.68, 0.18, // a brow above the eyes
            0.03, 1.60, 0.19, // a cheek off the midline
            0.0, 1.50, 0.20, // a chin below the jaw
        ];
        assert_eq!(front_on_midline(&face, 1.53, 1.64), Some([0.0, 1.60, 0.17]));
        assert_eq!(front_on_midline(&face, 1.70, 1.80), None);
    }
}
