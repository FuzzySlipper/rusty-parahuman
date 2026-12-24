//! Anatomical body skin shading and `packs/skin-lines.aspack` compositing.
//!
//! Ported from Asset Studio `packages/parahuman/src/skin/`:
//! - `fields.ts` (`skinTopology`, `smoothField`, `paintPose`, `ambientOcclusion`, `anatomyFields`)
//! - `atlas.ts` (`skinAtlas`)
//! - `noise.ts` (`valueNoise`, `fbm`)
//! - `style.ts` & `default-style.json` (`muscleDefinition`, `SHADE_FEATURES`, `DEFAULT_SKIN_STYLE`)
//! - `paint.ts` (`vertexShade`, `muscleScaleFor`, `paintSkin`, `fillGutters`)
//! - `lines.ts` (`LINE_NEUTRAL`)
//!
//! Intentional runtime departures for `rusty-parahuman`:
//! 1. **Lazy bundle-level precomputation:** Canonical MPFB2 vertex anatomy fields
//!    (`ao`, `light`, `cut`, `mlight`, `mao`, `crease`, `face`, `blush`, `nipple`)
//!    and UV-space rasterized fields + pre-warped `skin-lines.aspack` luminance
//!    ratios are baked once per `(ParahumanBundle, size)` and cached behind a
//!    `RwLock`, keeping per-character `compose_skin` at ~1–2 ms at 512×512.
//! 2. **Hue-preserving tone curve:** Instead of clamping per-channel tint against
//!    a peach RGB ramp (which shifts non-human skin tones toward orange/brown),
//!    we normalize `default-style.json`'s 48-step luminance curve around `1.0` at
//!    the body midtone (`q ≈ 0.60`) with subtle chroma-preserving shadow deepening,
//!    and apply `skin-lines.aspack` as an achromatic luminance ratio so human and
//!    non-human `style.skinTone` hues (crimson, olive, slate, bone) stay true.
//! 3. **No painted underwear:** `underwear` is always omitted so bare-legged,
//!    loincloth, and kilt characters show clean shaded anatomy.
//! 4. **Front-face transition:** Body shading smoothly fades to neutral `1.0` over
//!    the front face (`fields.face`) so modular face layers (`complexion`, `nose`,
//!    `eyes`, `brows`, `lips`) remain crisp with zero neck seam.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use serde_json::Value;

use crate::aspack::{MeshPack, SkinLinesPack, TargetBank};
use crate::morph::{
    apply_target, centroid_of, evaluate_morph, REGION_ARM_L, REGION_ARM_R, REGION_FOOT_L,
    REGION_FOOT_R, REGION_HAND_L, REGION_HAND_R, REGION_HEAD, REGION_LEG_L, REGION_LEG_R,
};
use crate::recipe::{CharacterRecipe, Gender};

// ── Constants from Asset Studio `packages/parahuman/src/skin/default-style.json` ──

const REF_DEFINITION: f32 = 0.3686;
const MUSCLE_GAIN: f32 = 1.0;
const MUSCLE_MAX: f32 = 1.4;
const MOTTLE: f32 = 0.035;
const BLUSH_STRENGTH: f32 = 0.42;
const LINE_GAIN: f32 = 1.7;
const LINE_WARP_PX: f32 = 10.0;
const PAINT_ARM_ANGLE_DEG: f32 = 12.0;

const W_AO: f32 = 0.4357;
const W_LIGHT: f32 = 0.1153;
const W_CUT: f32 = 0.10;
const W_MLIGHT: f32 = 0.40;
const W_MAO: f32 = 0.12;

const SCALE_CREASE: f32 = 0.0062762;
const SCALE_CUT: f32 = 0.0044426;
const SCALE_MLIGHT: f32 = 0.49299;
const SCALE_MAO: f32 = 0.12447;

/// 48 quantile shade edges from Asset Studio `default-style.json::shadeEdges`.
const SHADE_EDGES: [f32; 48] = [
    -0.253937, -0.008257, 0.050086, 0.106609, 0.155716, 0.188248, 0.216348, 0.239678, 0.260355,
    0.279015, 0.295765, 0.30963, 0.322204, 0.333899, 0.345361, 0.357005, 0.368122, 0.37889,
    0.389989, 0.399871, 0.408736, 0.417159, 0.425038, 0.431901, 0.436714, 0.441551, 0.447893,
    0.454252, 0.460006, 0.465619, 0.47123, 0.476876, 0.482353, 0.488071, 0.493555, 0.498783,
    0.504352, 0.510492, 0.517166, 0.524433, 0.532843, 0.5422, 0.552565, 0.56473, 0.579763,
    0.598309, 0.623477, 0.717483,
];

/// Luminance ratios derived from `default-style.json::ramp` (`0.299*r + 0.587*g + 0.114*b`),
/// normalized to exact `1.0` at index 28 (`q ≈ 0.60`, `[214.9, 153.0, 114.8]`, `Y = 167.2243`).
const RAMP_LUMA_RATIOS: [f32; 48] = [
    0.4379, 0.5636, 0.6231, 0.6697, 0.7094, 0.7426, 0.7707, 0.7949, 0.8170, 0.8364, 0.8543, 0.8708,
    0.8856, 0.8990, 0.9108, 0.9212, 0.9310, 0.9400, 0.9486, 0.9562, 0.9636, 0.9700, 0.9760, 0.9814,
    0.9866, 0.9918, 0.9965, 1.0012, 1.0000, 1.0091, 1.0135, 1.0176, 1.0219, 1.0263, 1.0306, 1.0352,
    1.0394, 1.0444, 1.0493, 1.0540, 1.0584, 1.0626, 1.0669, 1.0710, 1.0756, 1.0815, 1.0890, 1.1107,
];

const TONE_LUT_LEN: usize = 2048;

/// Resolved anatomical body-shading parameters extracted from a `CharacterRecipe`.
#[derive(Debug, Clone, Copy)]
pub struct BodyShadeParams {
    pub muscle_scale: f32,
    pub line_rel: f32,
    pub age: f32,
}

/// Read the first numeric value present across `keys` (falling back to `default`).
pub(crate) fn param_f32_any(recipe: &CharacterRecipe, keys: &[&str], default: f32) -> f32 {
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

/// Body muscle slider (`body.muscle`, accepting `body.muscular` alias, default `0.42` for GNM and `0.5` for MPFB2).
pub(crate) fn body_muscle_param(recipe: &CharacterRecipe) -> f32 {
    param_f32_any(
        recipe,
        &["body.muscle", "body.muscular"],
        if recipe.requests_gnm() { 0.42 } else { 0.5 },
    )
}

/// Body fat / weight slider (`body.fat`, accepting `body.weight` alias, default `0.30` for GNM and `0.45` for MPFB2).
pub(crate) fn body_fat_param(recipe: &CharacterRecipe) -> f32 {
    param_f32_any(
        recipe,
        &["body.fat", "body.weight"],
        if recipe.requests_gnm() { 0.30 } else { 0.45 },
    )
    .clamp(0.0, 1.0)
}

/// Compute Asset Studio's `muscleDefinition`, `muscleScale`, `lineRel`, and `age`
/// from `recipe` (`packages/parahuman/src/skin/style.ts::muscleDefinition` +
/// `paint.ts::muscleScaleFor`).
pub fn body_shade_params(recipe: &CharacterRecipe) -> BodyShadeParams {
    let muscle = body_muscle_param(recipe) + 0.6 * recipe.param_f32("body.heroicMuscle", 0.0);
    let fat = body_fat_param(recipe);
    let definition = ((muscle - 0.25) * 1.6).clamp(0.0, 1.3) * (1.0 - 0.75 * fat);
    let muscle_scale = ((MUSCLE_GAIN * definition) / REF_DEFINITION).min(MUSCLE_MAX);
    let line_rel = (definition / REF_DEFINITION).clamp(0.3, 1.5);
    let age = recipe.param_f32("body.age", 0.35).clamp(0.0, 1.0);
    BodyShadeParams {
        muscle_scale,
        line_rel,
        age,
    }
}

/// Per-texel pre-baked anatomical fields in canonical MPFB2 UV space at `size × size`.
struct BakedSkinAtlas {
    size: u32,
    /// `W_AO * ao + W_LIGHT * light` (unscaled base form + cavity occlusion).
    base_shade: Vec<f32>,
    /// `-W_CUT * cut + W_MLIGHT * mlight + W_MAO * mao` (scaled by `muscle_scale`).
    muscle_shade: Vec<f32>,
    /// `|mlight| + cut` (modulates local `skin-lines` weight).
    muscle_activity: Vec<f32>,
    /// Positive small-scale anatomical creases (deepened by `body.age`).
    age_crease: Vec<f32>,
    /// Seeded organic value drift (`fbm`, `[-1, 1]`).
    mottle: Vec<f32>,
    /// Seeded organic line-weight factor (`0.8..1.2`).
    uneven: Vec<f32>,
    /// Seeded joint blush mask (`0..1.25`).
    blush: Vec<f32>,
    /// Pectoral nipple mask (`0..1`).
    nipple: Vec<f32>,
    /// Front-face fade mask (`0` on body/neck, `1` on front face).
    face_fade: Vec<f32>,
    /// Pre-sampled, warped `packs/skin-lines.aspack` achromatic luminance ratio
    /// (`1.0` where neutral or absent).
    line_lum: Vec<f32>,
    /// Fine seeded surface grain multiplier (`~0.988..1.012`).
    grain: Vec<f32>,
}

/// Per-vertex canonical MPFB2 anatomy fields baked once per `ParahumanBundle`.
struct VertexAnatomy {
    nv: usize,
    base_shade: Vec<f32>,
    muscle_shade: Vec<f32>,
    muscle_activity: Vec<f32>,
    age_crease: Vec<f32>,
    mottle: Vec<f32>,
    uneven: Vec<f32>,
    blush: Vec<f32>,
    nipple: Vec<f32>,
    face_fade: Vec<f32>,
    warp_u: Vec<f32>,
    warp_v: Vec<f32>,
    grain: Vec<f32>,
}

/// Thread-safe bundle-level cache of canonical body anatomy fields and per-size
/// UV-baked atlases.
pub struct SkinAnatomyCache {
    vertex: VertexAnatomy,
    tone_lut: Vec<f32>,
    atlases: RwLock<HashMap<u32, Arc<BakedSkinAtlas>>>,
}

impl SkinAnatomyCache {
    /// Builds the canonical MPFB2 vertex anatomy fields from a loaded bundle's
    /// mesh and morph banks. Returns `None` on minimal/synthetic meshes that
    /// lack the MPFB2 anatomical landmarks.
    pub fn build(
        mesh: &MeshPack,
        targets_macro: &TargetBank,
        targets_detail: &TargetBank,
    ) -> Option<Self> {
        let vertex = build_vertex_anatomy(mesh, targets_macro, targets_detail)?;
        let tone_lut = build_tone_lut();
        Some(Self {
            vertex,
            tone_lut,
            atlases: RwLock::new(HashMap::new()),
        })
    }

    /// Paints anatomical body shading and `packs/skin-lines.aspack` onto an
    /// `size × size` RGBA8 buffer in canonical MPFB2 UVs, preserving `base_rgb`'s
    /// hue across human and non-human skin tones.
    pub fn paint_body(
        &self,
        mesh: &MeshPack,
        skin_lines: Option<&SkinLinesPack>,
        base_rgb: [u8; 3],
        params: BodyShadeParams,
        size: u32,
        rgba: &mut [u8],
    ) {
        let atlas = self.atlas_for_size(mesh, skin_lines, size);
        let br = f32::from(base_rgb[0]);
        let bg = f32::from(base_rgb[1]);
        let bb = f32::from(base_rgb[2]);
        let max_c = br.max(bg).max(bb).max(1.0);
        // Subtle chroma-preserving shadow exponents: darkest channel deepens
        // slightly faster in shadow (matches painterly warm shadows on peach skin
        // while keeping crimson, olive, slate, and bone hues pure).
        let exp_r = 1.0 + 0.12 * (1.0 - br / max_c);
        let exp_g = 1.0 + 0.12 * (1.0 - bg / max_c);
        let exp_b = 1.0 + 0.12 * (1.0 - bb / max_c);

        // Warm human-like skin detection (r > g > b) gates warm pink joint blush
        // so non-human slate/olive/bone skins never receive pink knee/elbow spots.
        let human_warmth = if br > bg && bg > bb {
            (((br - bb) / max_c) * 1.6).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let age_old = ((params.age - 0.5) / 0.5).clamp(0.0, 1.0);
        let age_young = ((0.35 - params.age) / 0.35).clamp(0.0, 1.0);
        let ao_boost = 1.0 + 0.14 * age_old - 0.08 * age_young;
        let mottle_amp = MOTTLE * (1.0 + 0.65 * age_old - 0.25 * age_young);
        let age_crease_w = 0.055 * age_old;
        let line_age = 1.0 + 0.18 * age_old - 0.12 * age_young;
        let m_scale = params.muscle_scale;
        let m_local_scale = m_scale.min(1.5);
        let line_base_k = LINE_GAIN * params.line_rel * line_age;

        let e0 = SHADE_EDGES[0];
        let span = SHADE_EDGES[SHADE_EDGES.len() - 1] - e0;
        let inv_span = 1.0 / span;
        let lut = &self.tone_lut;
        let lut_max = TONE_LUT_LEN as f32;

        // Precompute the hue-preserving tone-to-RGB table over the 2049 shade
        // LUT bins once per character (replaces ~786k `powf` calls per 512² skin).
        let mut rgb_lut = vec![[0.0f32; 3]; TONE_LUT_LEN + 1];
        for (idx, &q) in lut.iter().enumerate() {
            let luma_ratio = sample_luma_ratio(q);
            rgb_lut[idx] = if luma_ratio <= 1.0 {
                [
                    br * luma_ratio.powf(exp_r),
                    bg * luma_ratio.powf(exp_g),
                    bb * luma_ratio.powf(exp_b),
                ]
            } else {
                let lift = luma_ratio - 1.0;
                [
                    br * luma_ratio + lift * 12.0 * (1.0 - br / 255.0),
                    bg * luma_ratio + lift * 12.0 * (1.0 - bg / 255.0),
                    bb * luma_ratio + lift * 12.0 * (1.0 - bb / 255.0),
                ]
            };
        }

        let n = (atlas.size as usize) * (atlas.size as usize);
        debug_assert_eq!(rgba.len(), n * 4);

        for i in 0..n {
            let face_fade = atlas.face_fade[i];
            let body_w = 1.0 - face_fade;

            // Combine base cavity/form shading + muscle relief + age creases + mottle.
            let raw_shade = atlas.base_shade[i] * ao_boost + m_scale * atlas.muscle_shade[i]
                - age_crease_w * atlas.age_crease[i]
                + mottle_amp * span * atlas.mottle[i];
            // Neutral reference midtone sits at SHADE_EDGES[28] = 0.460006.
            let shade = raw_shade * body_w + SHADE_EDGES[28] * face_fade;

            let lut_idx = (((shade - e0) * inv_span * lut_max).round() as isize)
                .clamp(0, TONE_LUT_LEN as isize) as usize;
            let [mut r, mut g, mut b] = rgb_lut[lut_idx];

            // Composite `packs/skin-lines.aspack` (achromatic ratio preserves skin hue).
            let line_v = atlas.line_lum[i];
            if (line_v - 1.0).abs() > 1e-4 && body_w > 1e-3 {
                let local =
                    (0.55 + 0.45 * m_local_scale * atlas.muscle_activity[i]).clamp(0.4, 1.3);
                let nip_mask = 1.0 - smoothstep(0.04, 0.25, atlas.nipple[i]);
                let k = line_base_k * local * atlas.uneven[i] * nip_mask * body_w;
                let mult = line_v.powf(k);
                r *= mult;
                g *= mult;
                b *= mult;
            }

            // Joint blush (knees, elbows, knuckles, shoulders): warm on human skin,
            // subtle achromatic joint grounding on non-human skin tones.
            let blush = atlas.blush[i] * BLUSH_STRENGTH * body_w;
            if blush > 1e-4 {
                if human_warmth > 0.05 {
                    let bw = blush * human_warmth;
                    r *= 1.0 - bw + 1.03 * bw;
                    g *= 1.0 - bw + 0.87 * bw;
                    b *= 1.0 - bw + 0.85 * bw;
                } else {
                    let dim = 1.0 - 0.07 * blush;
                    r *= dim;
                    g *= dim;
                    b *= dim;
                }
            }

            // Subtle hue-preserving pectoral areola shading.
            let nip = atlas.nipple[i];
            if nip > 0.06 {
                let areola = 0.52 * smoothstep(0.06, 0.45, nip) * body_w;
                let warm = human_warmth;
                let ar = 1.0 - areola * (0.20 + 0.04 * warm);
                let ag = 1.0 - areola * (0.20 + 0.16 * warm);
                let ab = 1.0 - areola * (0.20 + 0.18 * warm);
                r *= ar;
                g *= ag;
                b *= ab;
            }

            // Fine surface grain (faded out on front face).
            let grain = 1.0 + (atlas.grain[i] - 1.0) * body_w;
            let o = i * 4;
            rgba[o] = (r * grain).round().clamp(0.0, 255.0) as u8;
            rgba[o + 1] = (g * grain).round().clamp(0.0, 255.0) as u8;
            rgba[o + 2] = (b * grain).round().clamp(0.0, 255.0) as u8;
            rgba[o + 3] = 255;
        }
    }

    fn atlas_for_size(
        &self,
        mesh: &MeshPack,
        skin_lines: Option<&SkinLinesPack>,
        size: u32,
    ) -> Arc<BakedSkinAtlas> {
        if let Ok(guard) = self.atlases.read() {
            if let Some(hit) = guard.get(&size) {
                return Arc::clone(hit);
            }
        }
        let baked = Arc::new(bake_skin_atlas(mesh, &self.vertex, skin_lines, size));
        if let Ok(mut guard) = self.atlases.write() {
            guard.insert(size, Arc::clone(&baked));
        }
        baked
    }
}

/// Applies `packs/skin-lines.aspack` directly onto an already-filled RGBA8 buffer
/// when full MPFB2 vertex anatomy fields are unavailable (e.g. minimal/synthetic
/// test bundles).
pub(crate) fn apply_skin_lines_only(
    skin_lines: &SkinLinesPack,
    params: BodyShadeParams,
    size: u32,
    rgba: &mut [u8],
) {
    let age_old = ((params.age - 0.5) / 0.5).clamp(0.0, 1.0);
    let age_young = ((0.35 - params.age) / 0.35).clamp(0.0, 1.0);
    let line_age = 1.0 + 0.18 * age_old - 0.12 * age_young;
    let k = LINE_GAIN * params.line_rel * line_age * 0.75;
    for y in 0..size {
        for x in 0..size {
            let v = sample_skin_lines_lum(skin_lines, x, y, size, 0.0, 0.0);
            if (v - 1.0).abs() <= 1e-4 {
                continue;
            }
            let mult = v.powf(k);
            let o = ((y * size + x) * 4) as usize;
            rgba[o] = (f32::from(rgba[o]) * mult).round().clamp(0.0, 255.0) as u8;
            rgba[o + 1] = (f32::from(rgba[o + 1]) * mult).round().clamp(0.0, 255.0) as u8;
            rgba[o + 2] = (f32::from(rgba[o + 2]) * mult).round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[inline]
fn sample_luma_ratio(q: f32) -> f32 {
    let x = q.clamp(0.0, 1.0) * (RAMP_LUMA_RATIOS.len() - 1) as f32;
    let i = (x.floor() as usize).min(RAMP_LUMA_RATIOS.len() - 2);
    let t = x - i as f32;
    RAMP_LUMA_RATIOS[i] * (1.0 - t) + RAMP_LUMA_RATIOS[i + 1] * t
}

/// Ported from Asset Studio `packages/parahuman/src/skin/paint.ts:130-140`.
fn build_tone_lut() -> Vec<f32> {
    let e0 = SHADE_EDGES[0];
    let span = SHADE_EDGES[SHADE_EDGES.len() - 1] - e0;
    let mut tone = vec![0.0f32; TONE_LUT_LEN + 1];
    let mut j = 0usize;
    for (i, slot) in tone.iter_mut().enumerate() {
        let s = e0 + (span * i as f32) / (TONE_LUT_LEN as f32);
        while j < SHADE_EDGES.len() - 2 && SHADE_EDGES[j + 1] < s {
            j += 1;
        }
        let width = SHADE_EDGES[j + 1] - SHADE_EDGES[j];
        let frac = if width > 0.0 {
            ((s - SHADE_EDGES[j]) / width).clamp(0.0, 1.0)
        } else {
            1.0
        };
        *slot = (j as f32 + frac) / (SHADE_EDGES.len() - 1) as f32;
    }
    tone
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn key_light(n: &[f32], v: usize) -> f32 {
    0.9 * n[v * 3 + 1] + 0.3 * n[v * 3 + 2].abs()
}

// ── Seeded 3D noise (ported from `packages/parahuman/src/skin/noise.ts`) ──

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: i32) -> f32 {
    let mut h = ix
        .wrapping_mul(374_761_393)
        .wrapping_add(iy.wrapping_mul(668_265_263))
        .wrapping_add(iz.wrapping_mul(2_147_483_647))
        .wrapping_add(seed.wrapping_mul(974_711));
    h = (h ^ ((h as u32) >> 13) as i32).wrapping_mul(1_274_126_177);
    let u = ((h ^ ((h as u32) >> 16) as i32) & 0xffff) as f32;
    u / 65535.0
}

fn value_noise(x: f32, y: f32, z: f32, freq: f32, seed: i32) -> f32 {
    let qx = x * freq;
    let qy = y * freq;
    let qz = z * freq;
    let ix = qx.floor() as i32;
    let iy = qy.floor() as i32;
    let iz = qz.floor() as i32;
    let mut tx = qx - ix as f32;
    let mut ty = qy - iy as f32;
    let mut tz = qz - iz as f32;
    tx = tx * tx * (3.0 - 2.0 * tx);
    ty = ty * ty * (3.0 - 2.0 * ty);
    tz = tz * tz * (3.0 - 2.0 * tz);
    let mut out = 0.0f32;
    for dx in 0..2 {
        let wx = if dx == 1 { tx } else { 1.0 - tx };
        for dy in 0..2 {
            let wy = if dy == 1 { ty } else { 1.0 - ty };
            for dz in 0..2 {
                let wz = if dz == 1 { tz } else { 1.0 - tz };
                out += wx * wy * wz * hash3(ix + dx, iy + dy, iz + dz, seed);
            }
        }
    }
    out * 2.0 - 1.0
}

fn fbm(x: f32, y: f32, z: f32, freq: f32, seed: i32, octaves: u32) -> f32 {
    let mut out = 0.0f32;
    let mut amp = 1.0f32;
    let mut total = 0.0f32;
    let mut f = freq;
    for o in 0..octaves {
        out += amp * value_noise(x, y, z, f, seed + 17 * o as i32);
        total += amp;
        amp *= 0.5;
        f *= 2.0;
    }
    out / total
}

// ── Welded skin topology & field helpers (ported from `fields.ts`) ──

struct SkinTopology {
    nv: usize,
    row_start: Vec<usize>,
    cols: Vec<usize>,
}

impl SkinTopology {
    /// Ported from Asset Studio `packages/parahuman/src/skin/fields.ts::skinTopology`.
    fn new(nv: usize, skin_tri: &[u16]) -> Self {
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(skin_tri.len() * 2);
        for tri in skin_tri.as_chunks::<3>().0 {
            let (a, b, c) = (
                usize::from(tri[0]),
                usize::from(tri[1]),
                usize::from(tri[2]),
            );
            if a < nv && b < nv && c < nv {
                pairs.push((a, b));
                pairs.push((b, a));
                pairs.push((b, c));
                pairs.push((c, b));
                pairs.push((c, a));
                pairs.push((a, c));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let mut row_start = vec![0usize; nv + 1];
        let mut cols = Vec::with_capacity(pairs.len());
        for (a, b) in pairs {
            cols.push(b);
            row_start[a + 1] += 1;
        }
        for i in 0..nv {
            row_start[i + 1] += row_start[i];
        }
        Self {
            nv,
            row_start,
            cols,
        }
    }

    /// Ported from Asset Studio `packages/parahuman/src/skin/fields.ts::smoothField`.
    fn smooth_field(&self, x: &[f32], dim: usize, iters: usize, lam: f32) -> Vec<f32> {
        let mut cur = x.to_vec();
        let mut next = vec![0.0f32; x.len()];
        let keep = 1.0 - lam;
        for _ in 0..iters {
            for v in 0..self.nv {
                let r0 = self.row_start[v];
                let r1 = self.row_start[v + 1];
                if r1 > r0 {
                    let inv = 1.0 / (r1 - r0) as f32;
                    for d in 0..dim {
                        let mut sum = 0.0f32;
                        for &nb in &self.cols[r0..r1] {
                            sum += cur[nb * dim + d];
                        }
                        next[v * dim + d] = keep * cur[v * dim + d] + lam * sum * inv;
                    }
                } else {
                    for d in 0..dim {
                        next[v * dim + d] = cur[v * dim + d];
                    }
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur
    }
}

/// Ported from Asset Studio `packages/parahuman/src/skin/fields.ts::vertexNormals`.
fn vertex_normals(nv: usize, skin_tri: &[u16], pos: &[f32]) -> Vec<f32> {
    let mut n = vec![0.0f32; nv * 3];
    for tri in skin_tri.as_chunks::<3>().0 {
        let (ia, ib, ic) = (
            usize::from(tri[0]),
            usize::from(tri[1]),
            usize::from(tri[2]),
        );
        if ia >= nv || ib >= nv || ic >= nv {
            continue;
        }
        let (a, b, c) = (ia * 3, ib * 3, ic * 3);
        let ux = pos[b] - pos[a];
        let uy = pos[b + 1] - pos[a + 1];
        let uz = pos[b + 2] - pos[a + 2];
        let vx = pos[c] - pos[a];
        let vy = pos[c + 1] - pos[a + 1];
        let vz = pos[c + 2] - pos[a + 2];
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        for i in [a, b, c] {
            n[i] += nx;
            n[i + 1] += ny;
            n[i + 2] += nz;
        }
    }
    for c in n.as_chunks_mut::<3>().0 {
        let len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        if len > 1e-12 {
            c[0] /= len;
            c[1] /= len;
            c[2] /= len;
        }
    }
    n
}

/// Ported from Asset Studio `packages/parahuman/src/skin/fields.ts::relief`.
fn relief(topo: &SkinTopology, pos: &[f32], nrm: &[f32], iters: usize) -> Vec<f32> {
    let sm = topo.smooth_field(pos, 3, iters, 0.6);
    let mut out = vec![0.0f32; topo.nv];
    for (v, slot) in out.iter_mut().enumerate() {
        let i = v * 3;
        *slot = (sm[i] - pos[i]) * nrm[i]
            + (sm[i + 1] - pos[i + 1]) * nrm[i + 1]
            + (sm[i + 2] - pos[i + 2]) * nrm[i + 2];
    }
    out
}

struct PaintPose {
    angle: Vec<f32>,
    pivot_x: Vec<f32>,
    pivot_y: Vec<f32>,
    landmarks: HashMap<String, [f32; 3]>,
}

/// Lowers arms from the MPFB2 A-pose to `12°` from vertical so armpit and inner-arm
/// occlusion matches standing anatomy (Asset Studio `fields.ts::paintPose`).
fn paint_pose(
    topo: &SkinTopology,
    regions: &[u8],
    pos: &[f32],
    lm: &HashMap<String, [f32; 3]>,
) -> Option<PaintPose> {
    let nv = topo.nv;
    let mut angle = vec![0.0f32; nv];
    let mut pivot_x = vec![0.0f32; nv];
    let mut pivot_y = vec![0.0f32; nv];
    let mut out_lm = lm.clone();

    for (side, sign, arm_reg, hand_reg) in [
        ("L", 1.0f32, REGION_ARM_L, REGION_HAND_L),
        ("R", -1.0f32, REGION_ARM_R, REGION_HAND_R),
    ] {
        let s = *lm.get(&format!("shoulder{side}"))?;
        let e = *lm.get(&format!("elbow{side}"))?;
        let w = *lm.get(&format!("wrist{side}"))?;
        let current = (w[1] - s[1]).atan2(w[0] - s[0]);
        let target = -std::f32::consts::FRAC_PI_2 + sign * PAINT_ARM_ANGLE_DEG.to_radians();
        let mut turn = target - current;
        while turn > std::f32::consts::PI {
            turn -= std::f32::consts::TAU;
        }
        while turn < -std::f32::consts::PI {
            turn += std::f32::consts::TAU;
        }
        let ax = [e[0] - s[0], e[1] - s[1], e[2] - s[2]];
        let al = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
            .sqrt()
            .max(1e-6);
        let mut weight = vec![0.0f32; nv];
        for v in 0..nv {
            if regions[v] != arm_reg && regions[v] != hand_reg {
                continue;
            }
            let along = ((pos[v * 3] - s[0]) * ax[0]
                + (pos[v * 3 + 1] - s[1]) * ax[1]
                + (pos[v * 3 + 2] - s[2]) * ax[2])
                / al;
            weight[v] = smoothstep(-0.02, 0.10, along);
        }
        let soft = topo.smooth_field(&weight, 1, 12, 0.6);
        for v in 0..nv {
            if soft[v] < 1e-4 || pos[v * 3] * sign <= 0.0 {
                continue;
            }
            angle[v] = turn * soft[v];
            pivot_x[v] = s[0];
            pivot_y[v] = s[1];
        }
        let (c, sn) = (turn.cos(), turn.sin());
        for key in [format!("elbow{side}"), format!("wrist{side}")] {
            if let Some(&p) = lm.get(&key) {
                let dx = p[0] - s[0];
                let dy = p[1] - s[1];
                out_lm.insert(
                    key,
                    [s[0] + dx * c - dy * sn, s[1] + dx * sn + dy * c, p[2]],
                );
            }
        }
    }

    Some(PaintPose {
        angle,
        pivot_x,
        pivot_y,
        landmarks: out_lm,
    })
}

fn apply_pose(pose: &PaintPose, pos: &[f32]) -> Vec<f32> {
    let mut out = pos.to_vec();
    for (v, &a) in pose.angle.iter().enumerate() {
        if a == 0.0 {
            continue;
        }
        let (c, s) = (a.cos(), a.sin());
        let dx = pos[v * 3] - pose.pivot_x[v];
        let dy = pos[v * 3 + 1] - pose.pivot_y[v];
        out[v * 3] = pose.pivot_x[v] + dx * c - dy * s;
        out[v * 3 + 1] = pose.pivot_y[v] + dx * s + dy * c;
    }
    out
}

/// Cosine-weighted hemisphere ambient occlusion from orthographic software depth
/// buffers across Fibonacci-sphere directions (ported from Asset Studio
/// `packages/parahuman/src/skin/fields.ts::ambientOcclusion`).
fn ambient_occlusion(
    nv: usize,
    skin_tri: &[u16],
    pos: &[f32],
    nrm: &[f32],
    directions: usize,
    size: usize,
    bias: f32,
) -> Vec<f32> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for c in pos.as_chunks::<3>().0 {
        for a in 0..3 {
            lo[a] = lo[a].min(c[a]);
            hi[a] = hi[a].max(c[a]);
        }
    }
    let cx = 0.5 * (lo[0] + hi[0]);
    let cy = 0.5 * (lo[1] + hi[1]);
    let cz = 0.5 * (lo[2] + hi[2]);
    let dx_e = hi[0] - lo[0];
    let dy_e = hi[1] - lo[1];
    let dz_e = hi[2] - lo[2];
    let extent = (dx_e * dx_e + dy_e * dy_e + dz_e * dz_e).sqrt().max(1e-4) * 1.02;
    let inv_extent = 1.0 / extent;
    let size_f = size as f32;
    let size_max = (size - 1) as isize;

    let mut px = vec![0.0f32; nv];
    let mut py = vec![0.0f32; nv];
    let mut pz = vec![0.0f32; nv];
    let mut zbuf = vec![-1e9f32; size * size];
    let mut num = vec![0.0f32; nv];
    let mut den = vec![0.0f32; nv];

    let golden = std::f32::consts::PI * (1.0 + 5.0f32.sqrt());
    for d in 0..directions {
        let df = d as f32 + 0.5;
        let phi = (1.0 - (2.0 * df) / directions as f32)
            .clamp(-1.0, 1.0)
            .acos();
        let theta = golden * df;
        let sin_phi = phi.sin();
        let dx = theta.cos() * sin_phi;
        let dy = phi.cos();
        let dz = theta.sin() * sin_phi;

        let (mut rx, mut ry, mut rz) = if dy.abs() < 0.95 {
            (dz, 0.0, -dx)
        } else {
            (0.0, -dz, dy)
        };
        let rl = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-9);
        rx /= rl;
        ry /= rl;
        rz /= rl;
        let ux = dy * rz - dz * ry;
        let uy = dz * rx - dx * rz;
        let uz = dx * ry - dy * rx;

        for v in 0..nv {
            let x = pos[v * 3] - cx;
            let y = pos[v * 3 + 1] - cy;
            let z = pos[v * 3 + 2] - cz;
            px[v] = ((x * rx + y * ry + z * rz) * inv_extent + 0.5) * size_f;
            py[v] = ((x * ux + y * uy + z * uz) * inv_extent + 0.5) * size_f;
            pz[v] = x * dx + y * dy + z * dz;
        }
        zbuf.fill(-1e9);

        for tri in skin_tri.as_chunks::<3>().0 {
            let (a, b, c) = (
                usize::from(tri[0]),
                usize::from(tri[1]),
                usize::from(tri[2]),
            );
            if a >= nv || b >= nv || c >= nv {
                continue;
            }
            let (x0, y0) = (px[a], py[a]);
            let (x1, y1) = (px[b], py[b]);
            let (x2, y2) = (px[c], py[c]);
            let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if area.abs() < 1e-6 {
                continue;
            }
            let inv = 1.0 / area;
            let min_x = (x0.min(x1).min(x2).floor() as isize).clamp(0, size_max) as usize;
            let max_x = (x0.max(x1).max(x2).ceil() as isize).clamp(0, size_max) as usize;
            let min_y = (y0.min(y1).min(y2).floor() as isize).clamp(0, size_max) as usize;
            let max_y = (y0.max(y1).max(y2).ceil() as isize).clamp(0, size_max) as usize;
            let (za, zb, zc) = (pz[a], pz[b], pz[c]);
            for y in min_y..=max_y {
                let yf = y as f32;
                let row = y * size;
                for x in min_x..=max_x {
                    let xf = x as f32;
                    let w0 = ((x1 - xf) * (y2 - yf) - (y1 - yf) * (x2 - xf)) * inv;
                    if w0 < -0.02 {
                        continue;
                    }
                    let w1 = ((x2 - xf) * (y0 - yf) - (y2 - yf) * (x0 - xf)) * inv;
                    if w1 < -0.02 {
                        continue;
                    }
                    let w2 = 1.0 - w0 - w1;
                    if w2 < -0.02 {
                        continue;
                    }
                    let depth = w0 * za + w1 * zb + w2 * zc;
                    let at = row + x;
                    if depth > zbuf[at] {
                        zbuf[at] = depth;
                    }
                }
            }
        }

        for v in 0..nv {
            let cos = nrm[v * 3] * dx + nrm[v * 3 + 1] * dy + nrm[v * 3 + 2] * dz;
            if cos <= 0.0 {
                continue;
            }
            let ix = (px[v].round() as isize).clamp(0, size_max) as usize;
            let iy = (py[v].round() as isize).clamp(0, size_max) as usize;
            den[v] += cos;
            if pz[v] >= zbuf[iy * size + ix] - bias {
                num[v] += cos;
            }
        }
    }

    (0..nv).map(|v| num[v] / den[v].max(1e-9)).collect()
}

/// Evaluates a canonical MPFB2 body plus explicit muscle-detail overrides for
/// the `soft` and `rip` anatomical twins (`fields.ts:441-448`).
fn evaluate_twin(
    mesh: &MeshPack,
    targets_macro: &TargetBank,
    targets_detail: &TargetBank,
    muscle: f32,
    fat: f32,
    muscle_detail: &[(&str, f32)],
) -> Vec<f32> {
    let mut params = BTreeMap::new();
    params.insert("body.gender".to_owned(), Value::from(0.9));
    params.insert("body.muscle".to_owned(), Value::from(f64::from(muscle)));
    params.insert("body.weight".to_owned(), Value::from(f64::from(fat)));
    params.insert("body.age".to_owned(), Value::from(0.35));
    params.insert("body.proportions".to_owned(), Value::from(0.78));
    let recipe = CharacterRecipe {
        gender: Some(Gender::Male),
        params,
        ..Default::default()
    };
    let out = evaluate_morph(mesh, targets_macro, targets_detail, &recipe);
    if muscle_detail.is_empty() {
        return out.skin_positions;
    }
    let mut pos64: Vec<f64> = out.skin_positions.iter().map(|&v| f64::from(v)).collect();
    for &(id, w) in muscle_detail {
        apply_target(&mut pos64, targets_detail, id, w);
    }
    pos64.into_iter().map(|v| v as f32).collect()
}

/// Builds canonical vertex-space anatomy fields once per `ParahumanBundle`.
///
/// Ported from Asset Studio `packages/parahuman/src/skin/fields.ts::anatomyFields`.
fn build_vertex_anatomy(
    mesh: &MeshPack,
    targets_macro: &TargetBank,
    targets_detail: &TargetBank,
) -> Option<VertexAnatomy> {
    let nv = mesh.skin_verts;
    if nv < 100
        || mesh.skin_tri.len() < 3
        || mesh.base.len() < nv * 3
        || mesh.regions.len() < nv
        || mesh.landmarks.is_empty()
    {
        return None;
    }
    for req in [
        "shoulderL",
        "shoulderR",
        "elbowL",
        "elbowR",
        "wristL",
        "wristR",
        "kneeL",
        "kneeR",
        "ankleL",
        "ankleR",
        "neck",
        "jaw",
        "crown",
    ] {
        if !mesh.landmarks.contains_key(req) {
            return None;
        }
    }

    let topo = SkinTopology::new(nv, &mesh.skin_tri);

    // Reference body (`mpfb-merc` from `default-style.json`).
    let ref_pos = evaluate_twin(mesh, targets_macro, targets_detail, 0.53, 0.43, &[]);
    let mut lm: HashMap<String, [f32; 3]> = HashMap::with_capacity(mesh.landmarks.len());
    for (k, idxs) in &mesh.landmarks {
        lm.insert(k.clone(), centroid_of(&ref_pos, idxs));
    }

    let pose = paint_pose(&topo, &mesh.regions, &ref_pos, &lm)?;
    let p = apply_pose(&pose, &ref_pos);
    let n = vertex_normals(nv, &mesh.skin_tri, &p);

    // 96 Fibonacci directions at 192×192 balances crisp cavity detail against
    // ~20 ms one-time lazy setup on the bundle.
    const AO_DIRS: usize = 96;
    const AO_SIZE: usize = 192;
    const AO_BIAS: f32 = 0.008;

    let ao = topo.smooth_field(
        &ambient_occlusion(nv, &mesh.skin_tri, &p, &n, AO_DIRS, AO_SIZE, AO_BIAS),
        1,
        2,
        0.6,
    );
    let raw_crease = relief(&topo, &p, &n, 3);
    let age_crease: Vec<f32> = raw_crease
        .iter()
        .map(|&v| (v / SCALE_CREASE).clamp(0.0, 1.5))
        .collect();
    let light: Vec<f32> = (0..nv)
        .map(|v| (0.5 + 0.5 * key_light(&n, v)).clamp(0.0, 1.0))
        .collect();

    // Soft and ripped twins (`fields.ts:441-479` + `morph.ts:281-294`).
    let soft_detail = [
        ("torso.pectorals.decr", 0.40),
        ("torso.lats.decr", 0.40),
        ("arm.deltoid.decr", 0.40),
        ("arm.upperMuscle.decr", 0.40),
        ("arm.lowerMuscle.decr", 0.40),
        ("leg.upperMuscle.decr", 0.40),
        ("leg.lowerMuscle.decr", 0.40),
        ("torso.stomachTone.decr", 0.40),
    ];
    let rip_detail = [
        ("torso.pectorals.incr", 1.65),
        ("torso.lats.incr", 1.60),
        ("torso.vShape.incr", 0.55),
        ("arm.deltoid.incr", 1.70),
        ("arm.upperMuscle.incr", 1.55),
        ("arm.lowerMuscle.incr", 1.40),
        ("leg.upperMuscle.incr", 1.45),
        ("leg.lowerMuscle.incr", 1.00),
        ("torso.stomachTone.incr", 1.60),
    ];
    let soft_p = apply_pose(
        &pose,
        &evaluate_twin(
            mesh,
            targets_macro,
            targets_detail,
            0.35,
            0.12,
            &soft_detail,
        ),
    );
    let rip_p = apply_pose(
        &pose,
        &evaluate_twin(mesh, targets_macro, targets_detail, 1.0, 0.12, &rip_detail),
    );
    let soft_n = vertex_normals(nv, &mesh.skin_tri, &soft_p);
    let rip_n = vertex_normals(nv, &mesh.skin_tri, &rip_p);

    let rip_crease = relief(&topo, &rip_p, &rip_n, 3);
    let soft_crease = relief(&topo, &soft_p, &soft_n, 3);
    let cut: Vec<f32> = (0..nv)
        .map(|v| ((rip_crease[v] - soft_crease[v]) / SCALE_CUT).clamp(0.0, 1.5))
        .collect();

    let d_light: Vec<f32> = (0..nv)
        .map(|v| key_light(&rip_n, v) - key_light(&soft_n, v))
        .collect();
    let mlight_sm = topo.smooth_field(&d_light, 1, 1, 0.6);
    let mlight: Vec<f32> = mlight_sm
        .iter()
        .map(|&v| (v / SCALE_MLIGHT).clamp(-1.5, 1.5))
        .collect();

    let rip_ao = ambient_occlusion(
        nv,
        &mesh.skin_tri,
        &rip_p,
        &rip_n,
        AO_DIRS,
        AO_SIZE,
        AO_BIAS,
    );
    let soft_ao = ambient_occlusion(
        nv,
        &mesh.skin_tri,
        &soft_p,
        &soft_n,
        AO_DIRS,
        AO_SIZE,
        AO_BIAS,
    );
    let d_ao: Vec<f32> = (0..nv).map(|v| rip_ao[v] - soft_ao[v]).collect();
    let mao_sm = topo.smooth_field(&d_ao, 1, 1, 0.6);
    let mao: Vec<f32> = mao_sm
        .iter()
        .map(|&v| (v / SCALE_MAO).clamp(-1.5, 1.5))
        .collect();

    // Nipple field from `breast.nipplePoint.incr` displacement (`fields.ts:481-496`).
    let mut nip_pos64: Vec<f64> = ref_pos.iter().map(|&v| f64::from(v)).collect();
    apply_target(
        &mut nip_pos64,
        targets_detail,
        "breast.nipplePoint.incr",
        1.0,
    );
    let mut moved = vec![0.0f32; nv];
    let mut moved_max = 0.0f32;
    for (v, slot) in moved.iter_mut().enumerate() {
        let i = v * 3;
        let dx = nip_pos64[i] as f32 - ref_pos[i];
        let dy = nip_pos64[i + 1] as f32 - ref_pos[i + 1];
        let dz = nip_pos64[i + 2] as f32 - ref_pos[i + 2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        *slot = d;
        moved_max = moved_max.max(d);
    }
    let nipple = if moved_max > 1e-5 {
        for m in &mut moved {
            *m = ((*m / moved_max) * 3.0).clamp(0.0, 1.0);
        }
        topo.smooth_field(&moved, 1, 2, 0.6)
    } else {
        vec![0.0f32; nv]
    };

    // Front face mask (`fields.ts:506-513`): smoothly fades body shading toward
    // neutral `style.skinTone` across the face while leaving neck/chin/ears shaded.
    let jaw_y = pose.landmarks["jaw"][1];
    let crown_y = pose.landmarks["crown"][1];
    let hairline = jaw_y + 0.78 * (crown_y - jaw_y);
    let mut face_raw = vec![0.0f32; nv];
    for v in 0..nv {
        if mesh.regions[v] != REGION_HEAD {
            continue;
        }
        let y = p[v * 3 + 1];
        face_raw[v] = smoothstep(0.10, 0.42, n[v * 3 + 2])
            * smoothstep(jaw_y - 0.015, jaw_y + 0.015, y)
            * (1.0 - smoothstep(hairline - 0.02, hairline + 0.01, y));
    }
    let face_fade = topo.smooth_field(&face_raw, 1, 2, 0.6);

    // Joint blush mask (`fields.ts:519-558`).
    let near = |v: usize, c: [f32; 3], sigma: f32| -> f32 {
        let dx = p[v * 3] - c[0];
        let dy = p[v * 3 + 1] - c[1];
        let dz = p[v * 3 + 2] - c[2];
        (-(dx * dx + dy * dy + dz * dz) / (2.0 * sigma * sigma)).exp()
    };
    let unit = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
        [d[0] / l, d[1] / l, d[2] / l]
    };
    let along = |v: usize, origin: [f32; 3], dir: [f32; 3]| -> f32 {
        (p[v * 3] - origin[0]) * dir[0]
            + (p[v * 3 + 1] - origin[1]) * dir[1]
            + (p[v * 3 + 2] - origin[2]) * dir[2]
    };
    let mut blush_raw = vec![0.0f32; nv];
    for (side, hand_reg, foot_reg, leg_reg) in [
        ("L", REGION_HAND_L, REGION_FOOT_L, REGION_LEG_L),
        ("R", REGION_HAND_R, REGION_FOOT_R, REGION_LEG_R),
    ] {
        let knee = pose.landmarks[&format!("knee{side}")];
        let elbow = pose.landmarks[&format!("elbow{side}")];
        let wrist = pose.landmarks[&format!("wrist{side}")];
        let ankle = pose.landmarks[&format!("ankle{side}")];
        let shoulder = pose.landmarks[&format!("shoulder{side}")];
        let knee_front = [knee[0], knee[1], knee[2] + 0.05];
        let shoulder_top = [shoulder[0], shoulder[1] + 0.03, shoulder[2]];
        let fore = unit(elbow, wrist);
        let shin = unit(knee, ankle);
        for v in 0..nv {
            let nz = n[v * 3 + 2];
            let ny = n[v * 3 + 1];
            let mut b = 0.9 * near(v, knee_front, 0.045) * nz.clamp(0.0, 1.0);
            b += 0.8 * near(v, elbow, 0.05) * (0.3 - nz).clamp(0.0, 1.0);
            if mesh.regions[v] == hand_reg {
                b += 0.55 * smoothstep(0.0, 0.09, along(v, wrist, fore));
            }
            if mesh.regions[v] == foot_reg || mesh.regions[v] == leg_reg {
                b += 0.45 * smoothstep(-0.02, 0.05, along(v, ankle, shin));
            }
            b += 0.35 * near(v, shoulder_top, 0.06) * ny.clamp(0.0, 1.0);
            blush_raw[v] += b;
        }
    }

    // Precompute per-vertex shade components and deterministic seed=1 noise
    // matching `packages/editors/src/parahuman-faces.ts:412` (`seed: 1`).
    const SEED: i32 = 1;
    let mut base_shade = vec![0.0f32; nv];
    let mut muscle_shade = vec![0.0f32; nv];
    let mut muscle_activity = vec![0.0f32; nv];
    let mut mottle = vec![0.0f32; nv];
    let mut uneven = vec![0.0f32; nv];
    let mut blush = vec![0.0f32; nv];
    let mut warp_u = vec![0.0f32; nv];
    let mut warp_v = vec![0.0f32; nv];
    let mut grain = vec![1.0f32; nv];

    for v in 0..nv {
        base_shade[v] = W_AO * ao[v] + W_LIGHT * light[v];
        muscle_shade[v] = -W_CUT * cut[v] + W_MLIGHT * mlight[v] + W_MAO * mao[v];
        muscle_activity[v] = mlight[v].abs() + cut[v];

        let x = mesh.base[v * 3];
        let y = mesh.base[v * 3 + 1];
        let z = mesh.base[v * 3 + 2];
        mottle[v] = fbm(x, y, z, 9.0, SEED, 3);
        let u_n = fbm(x, y, z, 6.0, SEED + 211, 2);
        uneven[v] = 0.8 + 0.4 * (0.5 + 0.5 * u_n);
        let b_n = fbm(x, y, z, 5.0, SEED + 101, 2);
        blush[v] = blush_raw[v].clamp(0.0, 1.0) * (0.75 + 0.5 * (0.5 + 0.5 * b_n));
        warp_u[v] = fbm(x, y, z, 14.0, SEED + 301, 2);
        warp_v[v] = fbm(x, y, z, 14.0, SEED + 302, 2);
        grain[v] = 1.0 + 0.012 * value_noise(x, y, z, 900.0, SEED + 3);
    }

    Some(VertexAnatomy {
        nv,
        base_shade,
        muscle_shade,
        muscle_activity,
        age_crease,
        mottle,
        uneven,
        blush,
        nipple,
        face_fade,
        warp_u,
        warp_v,
        grain,
    })
}

/// Area/bilinear luminance ratio sample (`lum / neutral`) from `SkinLinesPack`
/// at target texel `(x, y)` in a `size × size` atlas with UV warp `(wu, wv)`.
fn sample_skin_lines_lum(
    lines: &SkinLinesPack,
    x: u32,
    y: u32,
    size: u32,
    warp_u: f32,
    warp_v: f32,
) -> f32 {
    let ls = lines.size;
    if ls == 0 || size == 0 {
        return 1.0;
    }
    let neutral = f32::from(lines.neutral.max(1));
    let lk = (ls - 1) as f32;
    let line_scale = if size > 1 {
        lk / (size - 1) as f32
    } else {
        0.0
    };
    let line_warp = LINE_WARP_PX * (ls as f32 / 2048.0);
    let cx = (x as f32 * line_scale + line_warp * warp_u).clamp(0.0, lk);
    let cy = (y as f32 * line_scale + line_warp * warp_v).clamp(0.0, lk);

    // When downsampling significantly (e.g. 2048 → 512), average a 2×2 tap footprint
    // around the warped center so thin anatomical lines don't alias or drop out.
    let stride = ls as usize * 3;
    let d = &lines.data;
    let bilinear_lum = |fx: f32, fy: f32| -> f32 {
        let fx = fx.clamp(0.0, lk);
        let fy = fy.clamp(0.0, lk);
        let ix = (fx.floor() as usize).min((ls as usize).saturating_sub(2));
        let iy = (fy.floor() as usize).min((ls as usize).saturating_sub(2));
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        if ls == 1 {
            let l = 0.299 * f32::from(d[0]) + 0.587 * f32::from(d[1]) + 0.114 * f32::from(d[2]);
            return l / neutral;
        }
        let p = iy * stride + ix * 3;
        let r = p + stride;
        let lum_at = |o: usize| -> f32 {
            0.299 * f32::from(d[o]) + 0.587 * f32::from(d[o + 1]) + 0.114 * f32::from(d[o + 2])
        };
        let top = lum_at(p) * (1.0 - tx) + lum_at(p + 3) * tx;
        let bot = lum_at(r) * (1.0 - tx) + lum_at(r + 3) * tx;
        (top * (1.0 - ty) + bot * ty) / neutral
    };

    if ls >= size.saturating_mul(2) {
        let half = 0.25 * line_scale;
        0.25 * (bilinear_lum(cx - half, cy - half)
            + bilinear_lum(cx + half, cy - half)
            + bilinear_lum(cx - half, cy + half)
            + bilinear_lum(cx + half, cy + half))
    } else {
        bilinear_lum(cx, cy)
    }
}

/// Rasterizes canonical vertex anatomy fields into a `size × size` UV atlas with
/// 1-texel seam padding and 16-round gutter dilation (ported from Asset Studio
/// `atlas.ts::skinAtlas` and `paint.ts::fillGutters`).
fn bake_skin_atlas(
    mesh: &MeshPack,
    v: &VertexAnatomy,
    skin_lines: Option<&SkinLinesPack>,
    size: u32,
) -> BakedSkinAtlas {
    let sz = size as usize;
    let n = sz * sz;
    let mut tri_map = vec![-1i32; n];
    let mut w0m = vec![0.0f32; n];
    let mut w1m = vec![0.0f32; n];
    let k = (size.saturating_sub(1)) as f32;
    let sz_max = (sz.saturating_sub(1)) as isize;

    for (t_idx, tri) in mesh.tri.as_chunks::<3>().0.iter().enumerate() {
        let (a, b, c) = (
            usize::from(tri[0]) * 2,
            usize::from(tri[1]) * 2,
            usize::from(tri[2]) * 2,
        );
        if a + 1 >= mesh.uv.len() || b + 1 >= mesh.uv.len() || c + 1 >= mesh.uv.len() {
            continue;
        }
        let (x0, y0) = (mesh.uv[a] * k, mesh.uv[a + 1] * k);
        let (x1, y1) = (mesh.uv[b] * k, mesh.uv[b + 1] * k);
        let (x2, y2) = (mesh.uv[c] * k, mesh.uv[c + 1] * k);
        let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / area;
        let min_x = ((x0.min(x1).min(x2).floor() as isize) - 1).clamp(0, sz_max) as usize;
        let max_x = ((x0.max(x1).max(x2).ceil() as isize) + 1).clamp(0, sz_max) as usize;
        let min_y = ((y0.min(y1).min(y2).floor() as isize) - 1).clamp(0, sz_max) as usize;
        let max_y = ((y0.max(y1).max(y2).ceil() as isize) + 1).clamp(0, sz_max) as usize;
        let idx_i32 = t_idx as i32;
        for y in min_y..=max_y {
            let yf = y as f32;
            let row = y * sz;
            for x in min_x..=max_x {
                let xf = x as f32;
                let w0 = ((x1 - xf) * (y2 - yf) - (y1 - yf) * (x2 - xf)) * inv;
                let w1 = ((x2 - xf) * (y0 - yf) - (y2 - yf) * (x0 - xf)) * inv;
                let w2 = 1.0 - w0 - w1;
                let at = row + x;
                let strict = w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4;
                let pad = !strict && tri_map[at] == -1 && w0 >= -0.6 && w1 >= -0.6 && w2 >= -0.6;
                if !strict && !pad {
                    continue;
                }
                tri_map[at] = if strict { idx_i32 } else { -2 - idx_i32 };
                w0m[at] = w0;
                w1m[at] = w1;
            }
        }
    }

    let mut base_shade = vec![SHADE_EDGES[28]; n];
    let mut muscle_shade = vec![0.0f32; n];
    let mut muscle_activity = vec![0.0f32; n];
    let mut age_crease = vec![0.0f32; n];
    let mut mottle = vec![0.0f32; n];
    let mut uneven = vec![1.0f32; n];
    let mut blush = vec![0.0f32; n];
    let mut nipple = vec![0.0f32; n];
    let mut face_fade = vec![0.0f32; n];
    let mut line_lum = vec![1.0f32; n];
    let mut grain = vec![1.0f32; n];

    let mut filled = vec![0u8; n];
    for y in 0..sz {
        for x in 0..sz {
            let i = y * sz + x;
            let raw = tri_map[i];
            if raw == -1 {
                continue;
            }
            filled[i] = 1;
            let a = w0m[i].clamp(0.0, 1.0);
            let b = w1m[i].clamp(0.0, 1.0);
            let c = (1.0 - a - b).clamp(0.0, 1.0);
            let total = (a + b + c).max(1e-6);
            let (w0, w1, w2) = (a / total, b / total, c / total);

            let t = (if raw >= 0 { raw } else { -2 - raw }) as usize * 3;
            let va = usize::from(mesh.uv_map[usize::from(mesh.tri[t])]).min(v.nv - 1);
            let vb = usize::from(mesh.uv_map[usize::from(mesh.tri[t + 1])]).min(v.nv - 1);
            let vc = usize::from(mesh.uv_map[usize::from(mesh.tri[t + 2])]).min(v.nv - 1);

            let interp = |arr: &[f32]| w0 * arr[va] + w1 * arr[vb] + w2 * arr[vc];
            base_shade[i] = interp(&v.base_shade);
            muscle_shade[i] = interp(&v.muscle_shade);
            muscle_activity[i] = interp(&v.muscle_activity);
            age_crease[i] = interp(&v.age_crease);
            mottle[i] = interp(&v.mottle);
            uneven[i] = interp(&v.uneven);
            blush[i] = interp(&v.blush);
            nipple[i] = interp(&v.nipple);
            face_fade[i] = interp(&v.face_fade);
            grain[i] = interp(&v.grain);
            if let Some(lines) = skin_lines {
                let wu = interp(&v.warp_u);
                let wv = interp(&v.warp_v);
                line_lum[i] = sample_skin_lines_lum(lines, x as u32, y as u32, size, wu, wv);
            }
        }
    }

    // 16-round gutter dilation (`paint.ts::fillGutters`) so UV island seams and
    // mipmaps never bleed neutral/unpainted texels.
    let mut frontier: Vec<usize> = Vec::new();
    for y in 0..sz {
        for x in 0..sz {
            let i = y * sz + x;
            if filled[i] == 0 {
                continue;
            }
            if (x > 0 && filled[i - 1] == 0)
                || (x + 1 < sz && filled[i + 1] == 0)
                || (y > 0 && filled[i - sz] == 0)
                || (y + 1 < sz && filled[i + sz] == 0)
            {
                frontier.push(i);
            }
        }
    }
    let mut next: Vec<usize> = Vec::new();
    for _ in 0..16 {
        if frontier.is_empty() {
            break;
        }
        next.clear();
        for &i in &frontier {
            let x = i % sz;
            let y = i / sz;
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= sz as isize || ny >= sz as isize {
                    continue;
                }
                let j = ny as usize * sz + nx as usize;
                if filled[j] != 0 {
                    continue;
                }
                filled[j] = 1;
                base_shade[j] = base_shade[i];
                muscle_shade[j] = muscle_shade[i];
                muscle_activity[j] = muscle_activity[i];
                age_crease[j] = age_crease[i];
                mottle[j] = mottle[i];
                uneven[j] = uneven[i];
                blush[j] = blush[i];
                nipple[j] = nipple[i];
                face_fade[j] = face_fade[i];
                line_lum[j] = line_lum[i];
                grain[j] = grain[i];
                next.push(j);
            }
        }
        std::mem::swap(&mut frontier, &mut next);
    }

    BakedSkinAtlas {
        size,
        base_shade,
        muscle_shade,
        muscle_activity,
        age_crease,
        mottle,
        uneven,
        blush,
        nipple,
        face_fade,
        line_lum,
        grain,
    }
}
