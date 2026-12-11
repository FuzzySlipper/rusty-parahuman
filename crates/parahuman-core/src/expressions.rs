//! 8 canonical glTF 2.0 facial expression blendshapes (`morphTargets`), deep-throat mouth
//! interior descriptor, beard jaw-follow morph targets, and eye-look clamping matching
//! Asset Studio's Parahuman kernel.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::morph::FaceLandmarks;

pub const EXPRESSION_NAMES: [&str; 8] = [
    "blink_L",
    "blink_R",
    "mouth_open",
    "mouth_oh",
    "mouth_smile",
    "mouth_frown",
    "brow_up",
    "brow_furrow",
];

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct EyeLookState {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
}

impl EyeLookState {
    pub fn clamped(yaw_deg: f32, pitch_deg: f32) -> Self {
        Self {
            yaw_deg: yaw_deg.clamp(-26.0, 26.0),
            pitch_deg: pitch_deg.clamp(-16.0, 16.0),
        }
    }
}

/// Relative position deltas (`delta_xyz` per render vertex) for one named morph target.
#[derive(Debug, Clone)]
pub struct MorphTargetDeltas {
    pub name: &'static str,
    /// Relative XYZ displacement (`render_verts * 3`), ready for glTF 2.0 `targets[i].POSITION`.
    pub deltas: Vec<f32>,
}

/// Deep-throat matte ellipsoid descriptor attached to `mixamorig:Head` to seal MPFB2's rear throat.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MouthInteriorSpec {
    pub center_world: [f32; 3],
    pub radius: [f32; 3],
}

impl MouthInteriorSpec {
    /// The ellipsoid as a closed triangle list: positions, outward normals
    /// and indices.
    pub fn ellipsoid(&self) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        const RINGS: u32 = 8;
        const SEGMENTS: u32 = 12;
        let (c, r) = (self.center_world, self.radius);
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        for ring in 0..=RINGS {
            let polar = std::f32::consts::PI * ring as f32 / RINGS as f32;
            for segment in 0..=SEGMENTS {
                let azimuth = std::f32::consts::TAU * segment as f32 / SEGMENTS as f32;
                let unit = [
                    polar.sin() * azimuth.cos(),
                    polar.cos(),
                    polar.sin() * azimuth.sin(),
                ];
                positions.extend((0..3).map(|a| c[a] + r[a] * unit[a]));
                // An ellipsoid's normal is the unit sphere's scaled by 1/r.
                let n = [unit[0] / r[0], unit[1] / r[1], unit[2] / r[2]];
                let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
                normals.extend(n.map(|v| v / length));
            }
        }
        let row = SEGMENTS + 1;
        let mut indices = Vec::new();
        for ring in 0..RINGS {
            for segment in 0..SEGMENTS {
                let a = ring * row + segment;
                let b = a + row;
                // Each pole's ring of triangles is a fan, one per segment.
                if ring > 0 {
                    indices.extend([a, a + 1, b]);
                }
                if ring + 1 < RINGS {
                    indices.extend([a + 1, b + 1, b]);
                }
            }
        }
        (positions, normals, indices)
    }
}

#[derive(Debug, Clone)]
pub struct ExpressionRigData {
    pub targets: Vec<MorphTargetDeltas>,
    pub mouth_interior: MouthInteriorSpec,
}

#[inline]
fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let denom = if (e1 - e0).abs() < 1e-6 {
        1e-6
    } else {
        e1 - e0
    };
    let t = clamp01((x - e0) / denom);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FaceAnchors {
    pub eye_l: [f32; 3],
    pub eye_r: [f32; 3],
    pub r_eye_l: f32,
    pub r_eye_r: f32,
    pub eye_y: f32,
    pub eye_x: f32,
    pub eye_z: f32,
    pub head_h: f32,
    pub jaw_y: f32,
    pub mouth_slit_y: f32,
    pub mouth_slit_z: f32,
    pub mouth_z: f32,
    pub mouth_half_w: f32,
    pub tmj_y: f32,
    pub tmj_z: f32,
}

pub(crate) fn measure_face_anchors(pos: &[f32], lm: &FaceLandmarks) -> FaceAnchors {
    let eye_l = lm.eye_l.center;
    let eye_r = lm.eye_r.center;
    let r_eye_l = lm.eye_l.radius.max(0.010);
    let r_eye_r = lm.eye_r.radius.max(0.010);
    let eye_y = 0.5 * (eye_l[1] + eye_r[1]);
    let eye_x = (0.5 * (eye_l[0].abs() + eye_r[0].abs())).max(0.024);
    let eye_z = 0.5 * (eye_l[2] + eye_r[2]);
    let jaw_y = lm.jaw[1];
    let head_h = (lm.crown[1] - jaw_y).max(0.18);
    let nose_tip_y = lm.nose_tip[1];

    let y_search_hi = nose_tip_y - 0.012;
    let y_search_lo = (jaw_y + 0.012).max(nose_tip_y - 0.068);
    let mut mid_pts: Vec<(f32, f32)> = Vec::new();
    for c in pos.as_chunks::<3>().0 {
        if c[0].abs() < 0.0055 && c[1] >= y_search_lo && c[1] <= y_search_hi && c[2] > eye_z - 0.018
        {
            mid_pts.push((c[1], c[2]));
        }
    }

    let upper_band_lo = nose_tip_y - 0.032;
    let mut upper_y = nose_tip_y - 0.022;
    let mut upper_z = f32::NEG_INFINITY;
    for &(y, z) in &mid_pts {
        if y >= upper_band_lo && y <= y_search_hi && z > upper_z {
            upper_z = z;
            upper_y = y;
        }
    }

    let mut lower_y = upper_y - 0.016;
    let mut lower_z = f32::NEG_INFINITY;
    for &(y, z) in &mid_pts {
        if y <= upper_y - 0.008 && y >= upper_y - 0.026 && z > lower_z {
            lower_z = z;
            lower_y = y;
        }
    }

    // Front-most surface envelope maxZ(y) valley strictly between upper and lower lip crests
    let mut mouth_slit_y = 0.5 * (upper_y + lower_y);
    let mut mouth_slit_z = if upper_z.is_finite() {
        upper_z - 0.009
    } else {
        eye_z + 0.012
    };
    let mut mouth_z = if upper_z.is_finite() {
        upper_z.max(lower_z)
    } else {
        eye_z + 0.022
    };
    if upper_z.is_finite() && lower_z.is_finite() && upper_y > lower_y + 0.005 {
        let bin_h = 0.0012;
        let mut bins: HashMap<i32, (f32, f32)> = HashMap::new();
        for &(y, z) in &mid_pts {
            if y < upper_y - 0.002 && y > lower_y + 0.002 {
                let b = (y / bin_h).round() as i32;
                bins.entry(b)
                    .and_modify(|e| {
                        if z > e.1 {
                            *e = (y, z);
                        }
                    })
                    .or_insert((y, z));
            }
        }
        let mut min_env_z = f32::INFINITY;
        let mut slit_y = mouth_slit_y;
        for &(y, z) in bins.values() {
            if z < min_env_z {
                min_env_z = z;
                slit_y = y;
            }
        }
        mouth_slit_y = slit_y;
        if min_env_z.is_finite() {
            mouth_slit_z = min_env_z;
        }
        mouth_z = upper_z.max(lower_z);
    }

    FaceAnchors {
        eye_l,
        eye_r,
        r_eye_l,
        r_eye_r,
        eye_y,
        eye_x,
        eye_z,
        head_h,
        jaw_y,
        mouth_slit_y,
        mouth_slit_z,
        mouth_z,
        mouth_half_w: eye_x * 0.84,
        tmj_y: eye_y - 0.13 * head_h,
        tmj_z: eye_z - 0.34 * head_h,
    }
}

fn build_blink(pos: &[f32], a: &FaceAnchors, left: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; pos.len()];
    let (ec, er) = if left {
        (a.eye_l, a.r_eye_l)
    } else {
        (a.eye_r, a.r_eye_r)
    };
    let max_ang = 47.0f32.to_radians();
    let safe_r = er * 1.04 + 0.0018;

    for (i, c) in pos.as_chunks::<3>().0.iter().enumerate() {
        let dx = c[0] - ec[0];
        let dy = c[1] - ec[1];
        let dz = c[2] - ec[2];
        if dx.abs() > er * 1.68 || dy < -er * 0.95 || dy > er * 1.08 || dz < -er * 0.35 {
            continue;
        }
        let ux = (dx / (er * 1.44)).clamp(-1.0, 1.0);
        let wx = (ux * std::f32::consts::FRAC_PI_2).cos();
        let wx2 = wx * wx;
        if wx2 < 1e-4 {
            continue;
        }
        if dy >= -er * 0.04 {
            let rim_peak = er * 0.32;
            let wy = if dy <= rim_peak {
                smoothstep(-er * 0.04, rim_peak * 0.55, dy)
            } else {
                1.0 - smoothstep(rim_peak, er * 1.02, dy)
            };
            let w = wx2 * wy;
            if w < 1e-4 {
                continue;
            }
            let (sa, ca) = (max_ang * w).sin_cos();
            let mut ny = dy * ca - dz * sa;
            let mut nz = dy * sa + dz * ca;
            let rad = (dx * dx + ny * ny + nz * nz).sqrt();
            if rad > 1e-5 && rad < safe_r {
                let push = (safe_r - rad) * w / rad;
                ny += ny * push;
                nz += nz * push;
            }
            out[i * 3 + 1] = (ec[1] + ny) - c[1];
            out[i * 3 + 2] = (ec[2] + nz) - c[2];
        } else {
            let wy = smoothstep(-er * 0.78, -er * 0.32, dy)
                * (1.0 - smoothstep(-er * 0.32, -er * 0.04, dy));
            let w = wx2 * wy;
            if w > 1e-4 {
                out[i * 3 + 1] = 0.0016 * w;
                out[i * 3 + 2] = 0.0005 * w;
            }
        }
    }
    out
}

fn build_mouth_open(pos: &[f32], a: &FaceAnchors, deg: f32, pucker: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; pos.len()];
    let max_ang = deg.to_radians();
    let jaw_span_x = a.eye_x * 2.15;
    let y_floor = a.jaw_y - 0.045;
    let y_slit = a.mouth_slit_y;

    for (i, c) in pos.as_chunks::<3>().0.iter().enumerate() {
        let (x, y, z) = (c[0], c[1], c[2]);
        if y > y_slit + 0.022 || y < y_floor || z < a.tmj_z - 0.01 || x.abs() > jaw_span_x {
            continue;
        }
        let x_norm = (x.abs() / a.mouth_half_w.max(0.012)).clamp(0.0, 1.3);
        let local_slit = y_slit + 0.0014 * x_norm * x_norm;
        let below_slit = smoothstep(local_slit + 0.0008, local_slit - 0.0014, y);
        let above_neck = smoothstep(y_floor, a.jaw_y - 0.008, y);
        let front_mask = smoothstep(a.tmj_z, a.mouth_z - 0.045, z);
        let lat_falloff = 1.0 - smoothstep(a.mouth_half_w * 0.72, jaw_span_x, x.abs());
        let jaw_w = below_slit * above_neck * front_mask * (0.25 + 0.75 * lat_falloff);

        let (mut nx, mut ny, mut nz) = (x, y, z);
        if jaw_w > 1e-4 {
            let (sa, ca) = (max_ang * jaw_w).sin_cos();
            let ry = y - a.tmj_y;
            let rz = z - a.tmj_z;
            ny = a.tmj_y + ry * ca - rz * sa;
            nz = a.tmj_z + ry * sa + rz * ca;
        }

        let inner_bag = (1.0 - smoothstep(a.mouth_slit_z + 0.0002, a.mouth_slit_z + 0.0045, z))
            * (1.0 - smoothstep(0.002, 0.011, (y - local_slit).abs()))
            * (1.0 - smoothstep(a.mouth_half_w * 0.65, a.mouth_half_w * 1.05, x.abs()));
        if inner_bag > 1e-4 {
            nz -= 0.014 * inner_bag;
            if y >= local_slit - 0.0005 {
                ny += 0.0028 * inner_bag;
            }
        }

        let up_lip = smoothstep(local_slit - 0.0004, local_slit + 0.0024, y)
            * (1.0 - smoothstep(local_slit + 0.006, local_slit + 0.017, y))
            * (1.0 - smoothstep(a.mouth_half_w * 0.45, a.mouth_half_w * 1.15, x.abs()))
            * smoothstep(a.mouth_slit_z + 0.001, a.mouth_z - 0.003, z);
        if up_lip > 1e-4 {
            ny += (if pucker { 0.0018 } else { 0.0024 }) * up_lip;
            nz += (if pucker { 0.0038 } else { 0.0012 }) * up_lip;
        }

        if pucker {
            let lip_band = (1.0 - smoothstep(0.004, 0.024, (y - y_slit).abs()))
                * smoothstep(a.mouth_z - 0.036, a.mouth_z - 0.010, z);
            let corner_w = lip_band
                * (1.0 - smoothstep(a.mouth_half_w * 0.55, a.mouth_half_w * 1.65, x.abs()));
            if corner_w > 1e-4 {
                nx = x * (1.0 - 0.26 * corner_w);
                nz += 0.0042 * corner_w * (1.0 - smoothstep(0.0, a.mouth_half_w * 1.1, x.abs()));
            }
        }

        out[i * 3] = nx - x;
        out[i * 3 + 1] = ny - y;
        out[i * 3 + 2] = nz - z;
    }
    out
}

fn build_smile_or_frown(pos: &[f32], a: &FaceAnchors, smile: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; pos.len()];
    let cx = a.mouth_half_w * 1.02;
    let cy = a.mouth_slit_y;
    let cz = a.mouth_z - 0.012;

    for (i, c) in pos.as_chunks::<3>().0.iter().enumerate() {
        let (x, y, z) = (c[0], c[1], c[2]);
        if z < a.eye_z - 0.035 || y > a.eye_y - 0.005 || y < a.jaw_y - 0.01 {
            continue;
        }
        let ax = x.abs();
        let sx = if x >= 0.0 { 1.0 } else { -1.0 };
        let dcx = (ax - cx) / if smile { 0.022 } else { 0.016 };
        let dcy = (y - cy) / if smile { 0.016 } else { 0.014 };
        let dcz = (z - cz) / 0.028;
        let corner_w = (-0.5 * (dcx * dcx + dcy * dcy + dcz * dcz)).exp();

        let (mut dx, mut dy, mut dz) = (0.0, 0.0, 0.0);
        if smile {
            if corner_w > 1e-4 {
                dx += sx * 0.0046 * corner_w;
                dy += 0.0072 * corner_w;
                dz -= 0.0042 * corner_w;
            }
            let chx = (ax - a.eye_x * 1.15) / 0.026;
            let chy = (y - (a.eye_y - 0.028)) / 0.020;
            let chz = (z - (a.eye_z + 0.006)) / 0.028;
            let cheek_w = (-0.5 * (chx * chx + chy * chy + chz * chz)).exp();
            if cheek_w > 1e-4 {
                dy += 0.0032 * cheek_w;
                dz += 0.0018 * cheek_w;
            }
        } else if corner_w > 1e-4 {
            dx -= sx * 0.0018 * corner_w;
            dy -= 0.0062 * corner_w;
            dz += 0.0012 * corner_w;
        }
        out[i * 3] = dx;
        out[i * 3 + 1] = dy;
        out[i * 3 + 2] = dz;
    }
    out
}

fn build_brow(pos: &[f32], a: &FaceAnchors, up: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; pos.len()];
    let brow_y = a.eye_y + 0.105 * a.head_h;
    let brow_z = a.eye_z + 0.006;

    for (i, c) in pos.as_chunks::<3>().0.iter().enumerate() {
        let (x, y, z) = (c[0], c[1], c[2]);
        if z < a.eye_z - 0.025 || y < a.eye_y + 0.004 || y > a.eye_y + 0.24 * a.head_h {
            continue;
        }
        let ax = x.abs();
        let sx = if x >= 0.0 { 1.0 } else { -1.0 };
        if up {
            let bx = (ax - a.eye_x * 0.98) / 0.024;
            let by = (y - brow_y) / 0.015;
            let w =
                (-0.5 * (bx * bx + by * by)).exp() * smoothstep(a.eye_z - 0.022, brow_z - 0.005, z);
            if w > 1e-4 {
                out[i * 3 + 1] = 0.0068 * w;
                out[i * 3 + 2] = 0.0016 * w;
            }
        } else {
            let bx = (ax - a.eye_x * 0.56) / 0.020;
            let by = (y - (brow_y - 0.003)) / 0.014;
            let w =
                (-0.5 * (bx * bx + by * by)).exp() * smoothstep(a.eye_z - 0.022, brow_z - 0.005, z);
            if w > 1e-4 {
                out[i * 3] = -sx * 0.0044 * w;
                out[i * 3 + 1] = -0.0056 * w;
                out[i * 3 + 2] = 0.0018 * w;
            }
        }
    }
    out
}

/// Ported from Asset Studio `packages/parahuman/src/kernel/expressions.ts::attachBeardExpressions`.
///
/// Departs from Asset Studio in two ways verified on `dwarf-braided` at
/// `mouth_open = 1.0`:
/// - `below_slit` transitions across `[local_slit - 0.002, local_slit - 0.016]`
///   instead of `[local_slit + 0.002, local_slit - 0.004]` so a thick 3D
///   mustache straddling the mouth slit is not split vertically across the open
///   mouth;
/// - the TMJ rotation vertical lever arm is clamped at `jaw_y - tmj_y` so long
///   hanging braids below the chin drop smoothly with the chin instead of
///   swinging backward into the chest.
fn build_beard_jaw_delta(pos: &[f32], a: &FaceAnchors, deg: f32, pucker: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; pos.len()];
    let jaw_span_x = a.eye_x * 2.45;
    let y_slit = a.mouth_slit_y;
    let m_half_w = a.mouth_half_w.max(0.012);
    let max_ang = deg.to_radians();
    let min_ry = a.jaw_y - a.tmj_y;

    for (i, c) in pos.as_chunks::<3>().0.iter().enumerate() {
        let (x, y, z) = (c[0], c[1], c[2]);
        let ax = x.abs();
        if y > y_slit + 0.025 || ax > jaw_span_x {
            continue;
        }
        let x_norm = (ax / m_half_w).clamp(0.0, 1.4);
        let local_slit = y_slit + 0.0014 * x_norm * x_norm;
        let below_slit = smoothstep(local_slit - 0.002, local_slit - 0.016, y);
        let front_mask = smoothstep(a.tmj_z, a.mouth_z - 0.055, z);
        let lat_falloff = 1.0 - smoothstep(m_half_w * 0.85, jaw_span_x, ax);
        let jaw_w = below_slit * front_mask * (0.35 + 0.65 * lat_falloff);

        let (mut dx, mut dy, mut dz) = (0.0f32, 0.0f32, 0.0f32);
        if jaw_w > 1e-4 && deg.abs() > 1e-4 {
            let (sa, ca) = (max_ang * jaw_w).sin_cos();
            let ry = (y - a.tmj_y).max(min_ry);
            let rz = z - a.tmj_z;
            let ny = a.tmj_y + ry * ca - rz * sa;
            let nz = a.tmj_z + ry * sa + rz * ca;
            dy = ny - (a.tmj_y + ry);
            dz = nz - z;
        }

        let up_must = smoothstep(local_slit - 0.001, local_slit + 0.003, y)
            * (1.0 - smoothstep(local_slit + 0.008, local_slit + 0.020, y))
            * (1.0 - smoothstep(m_half_w * 0.55, m_half_w * 1.25, ax));
        if up_must > 1e-4 {
            dy += (if pucker { 0.0012 } else { 0.0022 }) * up_must;
            dz += (if pucker { 0.0028 } else { 0.0008 }) * up_must;
        }

        if pucker {
            let ring = (1.0 - smoothstep(0.004, 0.024, (y - local_slit).abs()))
                * (1.0 - smoothstep(m_half_w * 0.55, m_half_w * 1.3, ax));
            if ring > 1e-4 {
                dx += -0.14 * x * ring;
                dz += 0.0038 * ring;
            }
        }

        out[i * 3] = dx;
        out[i * 3 + 1] = dy;
        out[i * 3 + 2] = dz;
    }
    out
}

fn build_beard_smile_or_frown(pos: &[f32], a: &FaceAnchors, smile: bool) -> Vec<f32> {
    let mut out = if smile {
        vec![0.0f32; pos.len()]
    } else {
        build_beard_jaw_delta(pos, a, 2.0, false)
    };
    let m_half_w = a.mouth_half_w.max(0.012);
    let y_slit = a.mouth_slit_y;
    for (i, c) in pos.as_chunks::<3>().0.iter().enumerate() {
        let (x, y) = (c[0], c[1]);
        let ax = x.abs();
        let sx = if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        };
        let cx = (ax - m_half_w * 0.92) / 0.022;
        let cy = (y - y_slit) / 0.018;
        let w = (-0.5 * (cx * cx + cy * cy)).exp();
        if w > 1e-4 {
            out[i * 3] += sx * (if smile { 0.003 } else { -0.0012 }) * w;
            out[i * 3 + 1] += (if smile { 0.0045 } else { -0.004 }) * w;
            out[i * 3 + 2] += (if smile { -0.0015 } else { 0.001 }) * w;
        }
    }
    out
}

/// Build the 8 canonical facial morph targets (`EXPRESSION_NAMES` order) for a fitted 3D beard
/// mesh so jaw-drop (`mouth_open`, `mouth_oh`) and mouth-corner expressions (`mouth_smile`,
/// `mouth_frown`) move the beard in sync with the character's face during portrait speech.
pub fn build_beard_morph_deltas(
    beard_positions: &[f32],
    body_skin_positions: &[f32],
    lm: &FaceLandmarks,
) -> Vec<MorphTargetDeltas> {
    let a = measure_face_anchors(body_skin_positions, lm);
    build_beard_morph_deltas_from_anchors(beard_positions, &a)
}

pub(crate) fn build_beard_morph_deltas_from_anchors(
    beard_positions: &[f32],
    a: &FaceAnchors,
) -> Vec<MorphTargetDeltas> {
    let zero = || vec![0.0f32; beard_positions.len()];
    vec![
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[0],
            deltas: zero(),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[1],
            deltas: zero(),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[2],
            deltas: build_beard_jaw_delta(beard_positions, a, 11.8, false),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[3],
            deltas: build_beard_jaw_delta(beard_positions, a, 8.2, true),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[4],
            deltas: build_beard_smile_or_frown(beard_positions, a, true),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[5],
            deltas: build_beard_smile_or_frown(beard_positions, a, false),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[6],
            deltas: zero(),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[7],
            deltas: zero(),
        },
    ]
}

/// Build all 8 canonical glTF 2.0 facial morph target delta buffers + deep-throat backing spec.
pub fn build_expression_rig(render_positions: &[f32], lm: &FaceLandmarks) -> ExpressionRigData {
    let a = measure_face_anchors(render_positions, lm);
    let targets = vec![
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[0],
            deltas: build_blink(render_positions, &a, true),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[1],
            deltas: build_blink(render_positions, &a, false),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[2],
            deltas: build_mouth_open(render_positions, &a, 11.8, false),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[3],
            deltas: build_mouth_open(render_positions, &a, 8.2, true),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[4],
            deltas: build_smile_or_frown(render_positions, &a, true),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[5],
            deltas: build_smile_or_frown(render_positions, &a, false),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[6],
            deltas: build_brow(render_positions, &a, true),
        },
        MorphTargetDeltas {
            name: EXPRESSION_NAMES[7],
            deltas: build_brow(render_positions, &a, false),
        },
    ];
    let rx = a.mouth_half_w * 1.12;
    let ry = a.head_h * 0.068;
    let rz = a.head_h * 0.045;
    let mouth_interior = MouthInteriorSpec {
        center_world: [0.0, a.mouth_slit_y - 0.005, a.mouth_slit_z - 0.024 - rz],
        radius: [rx, ry, rz],
    };
    ExpressionRigData {
        targets,
        mouth_interior,
    }
}
