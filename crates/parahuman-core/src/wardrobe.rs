//! Wardrobe pieces fitted to a body: boots, pauldrons, bracers, a belt, a
//! helmet, hair, or a 3D beard.
//!
//! Each piece is reshaped on the body's MPFB2 rest (boots meet rings sampled
//! on the leg at the ankle and cuff, bracers fit rings sampled on the forearm,
//! belts hug the measured waist band, beards anchor to face landmarks and carry
//! jaw-follow morph targets, the rest fill boxes about their joint) and then
//! rides its joint rigidly. Boots blend smoothly from the foot to the shin over
//! the ankle so the toe follows the foot.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::catalogs::{
    default_slot_attach_preset, HairPolicy, WardrobeAttachSpec, WardrobeFitSpec, WardrobeIndexEntry,
};
use crate::error::{Error, Result};
use crate::expressions::{
    build_beard_morph_deltas_from_anchors, measure_face_anchors, FaceAnchors, MorphTargetDeltas,
};
use crate::face_compose::parse_hex_rgb_opt;
use crate::morph::{compute_smooth_normals, FaceLandmarks};

/// Asset Studio fits wardrobe to a 1.68 m body and scales by height.
const REFERENCE_HEIGHT_M: f32 = 1.68;
/// The boot's long axis turns this far outward, as a relaxed foot does.
const BOOT_TOE_OUT_DEG: f32 = 8.8;
/// The skin below a boot's cuff, less this much, is hidden under it.
const BOOT_SKIN_OVERLAP_M: f32 = 0.025;
/// Boots blend from the foot to the shin over this height above the ankle.
const BOOT_ANKLE_BLEND_M: f32 = 0.08;

/// A piece's surface, as its GLB's first material describes it.
#[derive(Debug, Clone)]
pub struct PieceMaterial {
    /// Linear RGBA.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub double_sided: bool,
    pub texture: Option<PieceTexture>,
}

/// The base-colour image of a piece, as stored in its GLB.
#[derive(Debug, Clone)]
pub struct PieceTexture {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    /// The GLB samples it with nearest magnification.
    pub nearest: bool,
}

/// A wardrobe piece read from its GLB, in the piece's own frame.
#[derive(Debug, Clone)]
pub struct WardrobePiece {
    pub slot: String,
    pub id: String,
    pub fit: WardrobeFitSpec,
    pub mirror: bool,
    pub attach: Option<WardrobeAttachSpec>,
    /// Whether this piece accepts runtime shadow-preserving dye tinting
    /// (`entry.tintable || entry.fit.tintable`).
    pub tintable: bool,
    /// Optional default hex dye swatch when `tintable` is true and no explicit
    /// recipe tint is supplied.
    pub default_tint: Option<String>,
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub material: PieceMaterial,
}

impl WardrobePiece {
    /// Reads the piece `entry` names from its GLB bytes: every mesh node with
    /// its scene world transform applied, merged, with the first primitive's
    /// material.
    pub fn read(entry: &WardrobeIndexEntry, glb: &[u8]) -> Result<Self> {
        let path = || format!("wardrobe/{}", entry.file);
        let fail = |message: &str| Error::Glb {
            path: path(),
            message: message.to_owned(),
        };
        let (json, bin) = glb_chunks(glb).ok_or_else(|| fail("not a GLB"))?;
        let doc: Value = serde_json::from_slice(json)?;
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let mut material = None;

        let nodes = doc["nodes"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let world_transforms = compute_node_world_transforms(nodes);

        for (node_idx, node) in nodes.iter().enumerate() {
            let Some(mesh) = node["mesh"].as_u64() else {
                continue;
            };
            let world = world_transforms[node_idx];
            let flipped = mat4_det3(&world) < 0.0;
            for primitive in doc["meshes"][mesh as usize]["primitives"]
                .as_array()
                .into_iter()
                .flatten()
            {
                // Real exports contain triangle lists (mode 4) only.
                if primitive["mode"].as_u64().unwrap_or(4) != 4 {
                    continue;
                }
                let base = positions.len() as u32;
                let p = read_accessor_f32(&doc, bin, &primitive["attributes"]["POSITION"])
                    .ok_or_else(|| fail("a primitive has no readable POSITION"))?;
                let count = p.len() / 3;
                let t = read_accessor_f32(&doc, bin, &primitive["attributes"]["TEXCOORD_0"])
                    .unwrap_or_else(|| vec![0.0; count * 2]);
                if t.len() != count * 2 {
                    return Err(fail("TEXCOORD_0 does not match POSITION"));
                }
                for raw_pos in p.as_chunks::<3>().0 {
                    positions.push(mat4_transform_point(&world, *raw_pos));
                }
                uvs.extend(t.as_chunks::<2>().0.iter().copied());

                let raw_indices: Vec<u32> = if primitive["indices"].is_u64() {
                    read_accessor_u32(&doc, bin, &primitive["indices"])
                        .ok_or_else(|| fail("primitive indices could not be read"))?
                } else {
                    (0..count as u32).collect()
                };
                let tri_start = indices.len();
                for tri in raw_indices.as_chunks::<3>().0 {
                    indices.extend([base + tri[0], base + tri[1], base + tri[2]]);
                }
                if flipped {
                    for tri in indices[tri_start..].as_chunks_mut::<3>().0 {
                        tri.swap(1, 2);
                    }
                }
                if material.is_none() {
                    material = Some(read_material(&doc, bin, material_index(&doc, primitive)));
                }
            }
        }
        if indices.is_empty() || indices.iter().any(|&i| i as usize >= positions.len()) {
            return Err(fail("no triangles"));
        }
        let fit = entry.fit.clone().unwrap_or_default();
        Ok(Self {
            slot: entry.slot.clone(),
            id: entry.id.clone(),
            tintable: entry.tintable || fit.tintable,
            default_tint: entry.default_tint.clone(),
            fit,
            mirror: entry.mirror,
            attach: entry.attach.clone(),
            positions,
            uvs,
            indices,
            material: material.expect("a piece with triangles has a primitive"),
        })
    }
}

/// Which side of the body a paired piece sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// Fitted left-forearm frame returned by bracer fitting so long sleeves can
/// tuck cleanly inside bracer cuffs without clipping.
#[derive(Debug, Clone, Copy)]
pub struct BracerFitInfo {
    pub forearm_center: [f32; 3],
    pub frame_x: [f32; 3],
    pub frame_y: [f32; 3],
    pub frame_z: [f32; 3],
    pub target_length_m: f32,
    pub inner_rad_prox_m: f32,
    pub inner_rad_dist_m: f32,
}

/// Fitted waist ring returned by belt fitting so cloth garments (`top`/`bottom`)
/// cinch cleanly inside the belt's inner leather wall without poking through.
#[derive(Debug, Clone, Copy)]
pub struct BeltFitInfo {
    pub center_x: f32,
    pub center_z: f32,
    pub y_min: f32,
    pub y_max: f32,
    pub inner_rx: f32,
    pub inner_rz: f32,
}

/// One fitted piece (one side of a pair) in the body's MPFB2 rest, skinned
/// to the body's joints as the body is.
#[derive(Debug, Clone)]
pub struct WornPart {
    /// The piece's index in the bundle's wardrobe.
    pub piece: usize,
    pub side: Option<Side>,
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
    pub joints_4: Vec<[u16; 4]>,
    pub weights_4: Vec<[f32; 4]>,
    /// Optional runtime sRGB tint for tintable pieces (e.g. neutral-silver beards).
    pub tint_srgb: Option<[u8; 3]>,
    /// Optional facial expression morph targets (`EXPRESSION_NAMES` order) for
    /// head attachments like 3D beards that follow jaw motion.
    pub morph_targets: Vec<MorphTargetDeltas>,
}

/// A body's fitted wardrobe.
#[derive(Debug, Clone, Default)]
pub struct Worn {
    pub parts: Vec<WornPart>,
    /// Body triangles whose centre is below this height are hidden under
    /// boots.
    pub skin_cut_y: Option<f32>,
    /// Left-forearm frame when bracers are equipped (hook for sleeve tucking).
    pub bracer_fit: Option<BracerFitInfo>,
    /// Fitted belt inner waist ring when a belt is equipped (hook for garment waist cinching).
    pub belt_fit: Option<BeltFitInfo>,
}

/// What the fitter reads of a body in its MPFB2 rest.
pub struct BodyRest<'a> {
    /// Skin vertex positions (`skin_verts * 3`), the full-detail surface the
    /// leg, forearm, waist and face rings are sampled on.
    pub skin: &'a [f32],
    pub joint_ids: &'a [String],
    pub joint_rest: &'a [[f32; 3]],
    /// Standing height in metres.
    pub height: f32,
    /// Optional face landmarks for beard anchoring and jaw morph transfer.
    pub landmarks: Option<&'a FaceLandmarks>,
    /// Optional hex color for tintable hair pieces (`style.hairColor`).
    pub hair_color_hex: Option<&'a str>,
    /// Optional hex color for tintable beard pieces (`facialHairColor` / `style.hairColor`).
    pub beard_color_hex: Option<&'a str>,
    /// Optional per-slot hex dye tints (`recipe.wardrobe_tints`) applied to
    /// `"tintable": true` wardrobe pieces (hats, cravats, wigs, beards, etc.).
    pub wardrobe_tints: Option<&'a BTreeMap<String, String>>,
    /// Whether to generate facial morph target deltas for fitted 3D beards.
    pub build_expressions: bool,
    /// Optional outer torso/garment vertices (`verts * 3`) so belts measure
    /// over a cuirass/tunic layer when present.
    pub waist_surface: Option<&'a [f32]>,
    /// Optional natural waist center Y in metres (measured from MPFB2 torso
    /// skin & landmarks matching Asset Studio `buildPatternBelt`).
    pub waist_center_y: Option<f32>,
}

impl BodyRest<'_> {
    fn joint(&self, name: &str) -> Option<(u16, [f32; 3])> {
        let j = crate::bone_map::find_joint(self.joint_ids, name)?;
        Some((j, self.joint_rest[usize::from(j)]))
    }

    fn skin_points(&self) -> impl Iterator<Item = [f32; 3]> + '_ {
        self.skin.as_chunks::<3>().0.iter().copied()
    }
}

/// Measured cranial bounds from `body.skin` so hair, helmets, hats, and
/// eyewear stay seated on the scalp across any `body.proportions` or
/// `frame.headSize`.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::measureSkullBounds`
/// and `workers/py/wardrobe/fit_wardrobe.py::measure_skull_bounds`.
#[derive(Debug, Clone, Copy)]
pub struct SkullBounds {
    pub crown_y: f32,
    pub jaw_y: f32,
    pub eye_y: f32,
    pub head_h: f32,
    pub skull_scale: f32,
    pub skull_cx: f32,
    pub skull_half_x: f32,
    pub skull_back_z: f32,
    pub skull_front_z: f32,
    pub skull_half_z: f32,
    pub skull_origin: [f32; 3],
}

/// Measures cranial bounds directly from `body.skin` around the head joint so
/// headwear never floats or sinks when head size or body proportions vary.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::measureSkullBounds`.
pub fn measure_skull_bounds(body: &BodyRest<'_>, head: [f32; 3], hs: f32) -> SkullBounds {
    let anchors = body.landmarks.map(|lm| measure_face_anchors(body.skin, lm));
    let fallback_head_h = 0.226 * hs;
    let fallback_crown_y = head[1] + 0.185 * hs;

    let y_lo = head[1] - 0.14 * hs;
    let y_hi = head[1] + 0.30 * hs;
    let x_lim = 0.18 * hs;

    let mut crown_y = f32::NEG_INFINITY;
    let mut head_pts: Vec<[f32; 3]> = Vec::new();
    for p in body.skin_points() {
        if p[1] < y_lo || p[1] > y_hi || (p[0] - head[0]).abs() > x_lim {
            continue;
        }
        head_pts.push(p);
        if p[1] > crown_y {
            crown_y = p[1];
        }
    }
    if !crown_y.is_finite() {
        crown_y = fallback_crown_y;
    }

    let eye_y = anchors.map(|a| a.eye_y).unwrap_or(crown_y - 0.104 * hs);
    let eye_z = anchors
        .map(|a| a.mouth_z - 0.02)
        .unwrap_or(head[2] + 0.085 * hs);
    let jaw_y = anchors.map(|a| a.jaw_y).unwrap_or_else(|| {
        let mut best = f32::INFINITY;
        for &[px, py, pz] in &head_pts {
            if (px - head[0]).abs() < 0.025 && py < eye_y - 0.055 && pz > eye_z - 0.035 && py < best
            {
                best = py;
            }
        }
        if best.is_finite() {
            best
        } else {
            eye_y - 0.115 * hs
        }
    });

    let head_h = (crown_y - jaw_y).clamp(0.15, 0.30);
    let skull_scale = if head_pts.is_empty() {
        (fallback_head_h / 0.226).max(0.5)
    } else {
        head_h / 0.226
    };

    let mut cran_x = Vec::new();
    let mut cran_z = Vec::new();
    let mut brow_z = Vec::new();
    for &[px, py, pz] in &head_pts {
        if py >= eye_y - 0.015 * hs {
            cran_x.push(px);
            cran_z.push(pz);
        }
        if py >= eye_y + 0.015 * hs {
            brow_z.push(pz);
        }
    }

    let skull_cx = if cran_x.len() >= 12 {
        let mut xs = cran_x.clone();
        percentile(&mut xs, 0.5).unwrap_or(head[0])
    } else {
        head[0]
    };
    let skull_half_x = if cran_x.len() >= 12 {
        let mut abs_x: Vec<f32> = cran_x.iter().map(|&px| (px - skull_cx).abs()).collect();
        percentile(&mut abs_x, 0.98)
            .unwrap_or(0.084 * skull_scale)
            .clamp(0.055, 0.130)
    } else {
        0.084 * skull_scale
    };
    let skull_back_z = if cran_z.len() >= 12 {
        percentile(&mut cran_z, 0.01).unwrap_or(head[2] - 0.091 * skull_scale)
    } else {
        head[2] - 0.091 * skull_scale
    };
    let skull_front_z = if brow_z.len() >= 8 {
        percentile(&mut brow_z, 0.99).unwrap_or(head[2] + 0.102 * skull_scale)
    } else {
        head[2] + 0.102 * skull_scale
    };
    let skull_half_z = (0.5 * (skull_front_z - skull_back_z)).max(0.070);
    let skull_cz = 0.5 * (skull_back_z + skull_front_z);
    let skull_origin = [skull_cx, crown_y - 0.855 * head_h, skull_cz];

    SkullBounds {
        crown_y,
        jaw_y,
        eye_y,
        head_h,
        skull_scale,
        skull_cx,
        skull_half_x,
        skull_back_z,
        skull_front_z,
        skull_half_z,
        skull_origin,
    }
}

/// Measured face landmarks for fitting spectacles, goggles, and monocles across
/// varying `body.gender`, `body.age`, `frame.headSize`, and stature.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::measureEyewearLandmarks`
/// and `workers/py/wardrobe/fit_wardrobe.py`.
#[derive(Debug, Clone, Copy)]
pub struct EyewearLandmarks {
    pub eye_mid: [f32; 3],
    pub nose_bridge_z: f32,
    pub temple_half_x: f32,
    pub ear_back_z: f32,
    pub skull_scale: f32,
}

/// Measures eye midpoint, upper nose-bridge Z (nasion strictly at eye level),
/// bony temple half-width, and ear-back Z directly from `body.skin` and
/// `body.landmarks`.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::measureEyewearLandmarks`.
pub fn measure_eyewear_landmarks(
    body: &BodyRest<'_>,
    head: [f32; 3],
    sk: &SkullBounds,
) -> EyewearLandmarks {
    let eye_mid = body.landmarks.map_or(
        [sk.skull_cx, sk.eye_y, head[2] + 0.078 * sk.skull_scale],
        FaceLandmarks::eye_anchor_rest,
    );
    let mut nose_bridge_z = eye_mid[2] + 0.018 * sk.skull_scale;
    let mut temple_half_x = (sk.skull_half_x * 0.90).clamp(0.062, 0.092);
    let ear_back_z = sk.skull_origin[2] - 0.038 * sk.skull_scale;

    let band_y = 0.018 * sk.skull_scale;
    let bridge_band_y = 0.006 * sk.skull_scale;
    let z_min_temple = head[2] + 0.015 * sk.skull_scale;
    let z_max_temple = eye_mid[2] - 0.010 * sk.skull_scale;

    let mut max_bridge_z = f32::NEG_INFINITY;
    let mut temple_xs: Vec<f32> = Vec::new();
    for p in body.skin_points() {
        let dy = (p[1] - eye_mid[1]).abs();
        if dy > band_y {
            continue;
        }
        let ax = (p[0] - eye_mid[0]).abs();
        // Strictly measure the upper nose bridge (nasion) right at eye level,
        // NOT the lower nose tip!
        if ax < 0.011 * sk.skull_scale && dy <= bridge_band_y && p[2] > head[2] {
            max_bridge_z = max_bridge_z.max(p[2]);
        }
        if p[2] >= z_min_temple && p[2] <= z_max_temple && ax < 0.14 * sk.skull_scale {
            temple_xs.push(ax);
        }
    }
    if max_bridge_z.is_finite() && max_bridge_z > eye_mid[2] + 0.002 * sk.skull_scale {
        nose_bridge_z = max_bridge_z;
    }
    if temple_xs.len() >= 16 {
        if let Some(p98) = percentile(&mut temple_xs, 0.98) {
            temple_half_x = p98.clamp(0.060, 0.098);
        }
    }

    EyewearLandmarks {
        eye_mid,
        nose_bridge_z,
        temple_half_x,
        ear_back_z,
        skull_scale: sk.skull_scale,
    }
}

/// Fits an eyewear piece (spectacles, goggles, monocles) to measured face
/// landmarks with isotropic lens X:Y scaling, centering the front rim on
/// `eye_mid.y`, seating the bridge flush in front of the nasion, and spanning
/// the temple arms cleanly back over the ears.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::buildFittedEyewearGeoms`.
fn fit_eyewear(piece: &WardrobePiece, lm: &EyewearLandmarks) -> Geometry {
    let mut geom = Geometry {
        positions: piece.positions.clone(),
        uvs: piece.uvs.clone(),
        indices: piece.indices.clone(),
        normals: Vec::new(),
    };
    // Apply rotDeg first, then sourceSide == "R" X-mirror (matching Asset Studio).
    geom.rotate(piece.fit.rot_deg);
    if piece.fit.source_side.as_deref() == Some("R") {
        geom = geom.mirrored();
    }

    let (pmin, pmax) = geom.bounds();
    let pext = sub(pmax, pmin);
    let pctr = scale3(add(pmin, pmax), 0.5);

    // Measure the front-rim (lens) vertical midpoint (front 25% of Z vertices)
    // so lenses center dead-on the pupils even when rear ear hooks drop lower.
    let z_front_cut = pmax[2] - (pext[2] * 0.25).max(1e-4);
    let mut front_y_min = f32::INFINITY;
    let mut front_y_max = f32::NEG_INFINITY;
    for p in &geom.positions {
        if p[2] >= z_front_cut {
            front_y_min = front_y_min.min(p[1]);
            front_y_max = front_y_max.max(p[1]);
        }
    }
    let front_rim_mid_y = if front_y_min.is_finite() {
        0.5 * (front_y_min + front_y_max)
    } else {
        pctr[1]
    };

    let sm = piece.fit.scale_mult.unwrap_or([1.0, 1.0, 1.0]);
    let target_w = 2.0 * lm.temple_half_x * 1.04;
    let front_bridge_z = lm.nose_bridge_z + 0.005 * lm.skull_scale;
    let target_d = (0.085 * lm.skull_scale).max(front_bridge_z - lm.ear_back_z);

    // Preserve natural X:Y lens aspect ratio by scaling Y isotropically with X.
    let sx = (target_w * sm[0]) / pext[0].max(1e-4);
    let sy = sx * (sm[1] / sm[0].max(1e-4));
    let sz = (target_d * sm[2]) / pext[2].max(1e-4);

    let off = piece.fit.offset_m.unwrap_or([0.0, 0.0, 0.0]);
    let ox = off[0] * lm.skull_scale;
    let oy = off[1] * lm.skull_scale;
    let oz = off[2] * lm.skull_scale;

    for p in &mut geom.positions {
        p[0] = lm.eye_mid[0] + (p[0] - pctr[0]) * sx + ox;
        p[1] = lm.eye_mid[1] + (p[1] - front_rim_mid_y) * sy + oy;
        p[2] = front_bridge_z + (p[2] - pmax[2]) * sz + oz;
    }
    geom
}

/// Keep the stock hair fitter's proportions on a Studio Character Study
/// head. Its crown and pupils are measured after editing the face. A high
/// side part can otherwise clear the box while exposing the scalp at the
/// centre, or a deep fringe can fall over both pupils. Keep hats in charge
/// of their own hair policy.
pub(crate) fn seat_fitted_hair(
    worn: &mut Worn,
    pieces: &[WardrobePiece],
    face: &crate::morph::FaceLandmarks,
) {
    if worn
        .parts
        .iter()
        .any(|p| matches!(pieces[p.piece].slot.as_str(), "hat" | "helmet"))
    {
        return;
    }
    let Some(hair) = worn
        .parts
        .iter_mut()
        .find(|p| pieces[p.piece].slot == "hair")
    else {
        return;
    };
    let h = face.crown[1] - face.jaw[1];
    let mut top = f32::NEG_INFINITY;
    let mut fringe = [f32::INFINITY; 2];
    for p in hair.positions.as_chunks::<3>().0 {
        if (p[0] - face.crown[0]).abs() < 0.13 * h && (p[2] - face.crown[2]).abs() < 0.14 * h {
            top = top.max(p[1]);
        }
        for (i, eye) in [face.eye_l, face.eye_r].iter().enumerate() {
            if (p[0] - eye.center[0]).abs() < eye.radius && p[2] > eye.center[2] {
                fringe[i] = fringe[i].min(p[1] - eye.center[1]);
            }
        }
    }
    let mut lift = (0.052 * h - fringe[0].max(fringe[1])).max(0.);
    if top.is_finite() {
        lift = lift.max(face.crown[1] + 0.05 * h - top);
    }
    for p in hair.positions.as_chunks_mut::<3>().0 {
        p[1] += lift.min(0.085 * h);
    }
}

/// Softly tucks hair vertices above `skull_origin.y + tuck_crown_y_m * skull_scale`
/// radially inward and slightly downward so hair remains visible around the
/// ears, cheeks, and nape underneath hats without poking through the crown.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::applyHatCrownTuck`.
pub fn apply_hat_crown_tuck(
    positions: &mut [f32],
    skull_origin: [f32; 3],
    skull_scale: f32,
    tuck_crown_y_m: f32,
    tuck_crown_scale: f32,
) {
    let y_start = skull_origin[1] + tuck_crown_y_m * skull_scale;
    let band_h = 0.048 * skull_scale;
    let clamp_scale = tuck_crown_scale.clamp(0.55, 0.98);
    for p in positions.as_chunks_mut::<3>().0 {
        let vy = p[1];
        if vy <= y_start {
            continue;
        }
        let w = smoothstep(y_start, y_start + band_h, vy);
        let s = 1.0 - (1.0 - clamp_scale) * w;
        let dy = (vy - y_start) * (1.0 - clamp_scale) * 0.45 * w;
        p[0] = skull_origin[0] + (p[0] - skull_origin[0]) * s;
        p[1] = vy - dy;
        p[2] = skull_origin[2] + (p[2] - skull_origin[2]) * s;
    }
}

fn resolve_hair_policy(piece: &WardrobePiece) -> HairPolicy {
    piece
        .attach
        .as_ref()
        .and_then(|a| a.hair_policy)
        .or(piece.fit.hair_policy)
        .or_else(|| default_slot_attach_preset(&piece.slot).and_then(|p| p.hair_policy))
        .unwrap_or(HairPolicy::Keep)
}

fn resolve_attach_joint<'a>(
    body: &'a BodyRest<'_>,
    bone: &str,
) -> Option<(u16, [f32; 3], &'a str)> {
    let (j, pos) = body.joint(bone)?;
    Some((j, pos, body.joint_ids[usize::from(j)].as_str()))
}

fn mirror_mixamo_joint(joint_id: &str) -> Option<String> {
    crate::bone_map::mirror_joint_id(joint_id)
}

/// Returns `true` if `piece` mounts onto the neck joint (`neck` slot or custom
/// open slot whose resolved attach bone is `neck` / `neck_01` / `mixamorig:Neck`)
/// so near-camera headless clearance can suppress scarves/hoods/collars.
pub fn is_neck_mounted_piece(piece: &WardrobePiece) -> bool {
    if piece.slot == "neck" {
        return true;
    }
    if matches!(
        piece.slot.as_str(),
        "hair"
            | "beard"
            | "helmet"
            | "hat"
            | "eyewear"
            | "boots"
            | "bracers"
            | "pauldrons"
            | "belt"
    ) {
        return false;
    }
    let preset = default_slot_attach_preset(&piece.slot);
    let bone = piece
        .attach
        .as_ref()
        .and_then(|a| a.bone.as_deref())
        .or_else(|| preset.as_ref().and_then(|p| p.bone.as_deref()))
        .unwrap_or("chest");
    bone.eq_ignore_ascii_case("neck")
        || bone.eq_ignore_ascii_case("neck_01")
        || bone.eq_ignore_ascii_case("mixamorig:Neck")
}

/// Culls wardrobe triangles encroaching within `radius` metres of `eye` so tall
/// pauldron rims or neck collars cannot slice the first-person near plane.
pub(crate) fn cull_worn_near_eye(worn: &mut Worn, eye: [f32; 3], radius: f32) {
    if radius <= 0.0 {
        return;
    }
    let r2 = radius * radius;
    for part in &mut worn.parts {
        let pos_c = part.positions.as_chunks::<3>().0;
        let mut kept = Vec::with_capacity(part.indices.len());
        for tri in part.indices.as_chunks::<3>().0 {
            let mut inside = false;
            let mut cx = 0.0f32;
            let mut cy = 0.0f32;
            let mut cz = 0.0f32;
            for &vi in tri {
                let Some(&p) = pos_c.get(vi as usize) else {
                    inside = true;
                    break;
                };
                let dx = p[0] - eye[0];
                let dy = p[1] - eye[1];
                let dz = p[2] - eye[2];
                if dx * dx + dy * dy + dz * dz < r2 {
                    inside = true;
                    break;
                }
                cx += p[0];
                cy += p[1];
                cz += p[2];
            }
            if !inside {
                let cdx = cx / 3.0 - eye[0];
                let cdy = cy / 3.0 - eye[1];
                let cdz = cz / 3.0 - eye[2];
                if cdx * cdx + cdy * cdy + cdz * cdz >= r2 {
                    kept.extend_from_slice(tri);
                }
            }
        }
        part.indices = kept;
    }
}

/// Returns `true` if `piece` mounts onto the head joint (`hair`, `beard`,
/// `helmet`, `hat`, `eyewear`, or any custom open slot whose resolved attach
/// bone is `head` / `mixamorig:Head`) and should be hidden in headless FPS mode.
///
/// Ported from Asset Studio `packages/parahuman/src/human.ts::syncHeadlessState`
/// and `packages/editors/src/parahuman-wardrobe.ts`.
pub fn is_head_mounted_piece(piece: &WardrobePiece) -> bool {
    match piece.slot.as_str() {
        "hair" | "beard" | "helmet" | "hat" | "eyewear" => true,
        "boots" | "bracers" | "pauldrons" | "belt" => false,
        _ => {
            let preset = default_slot_attach_preset(&piece.slot);
            let bone = piece
                .attach
                .as_ref()
                .and_then(|a| a.bone.as_deref())
                .or_else(|| preset.as_ref().and_then(|p| p.bone.as_deref()))
                .unwrap_or("chest");
            bone.eq_ignore_ascii_case("head") || bone.eq_ignore_ascii_case("mixamorig:Head")
        }
    }
}

/// Resolves the runtime sRGB dye swatch for a tintable wardrobe piece,
/// matching Asset Studio `packages/editors/src/parahuman-wardrobe.ts::resolveSlotTint`:
/// `wardrobeTints[slot]` -> `hairColor`/`beardColor` (for `hair`/`beard`) ->
/// `piece.default_tint`. Pure white `#ffffff` is treated as an explicit no-op.
fn resolve_slot_tint(piece: &WardrobePiece, body: &BodyRest<'_>) -> Option<[u8; 3]> {
    if !(piece.tintable || piece.fit.tintable) {
        return None;
    }
    let explicit = body
        .wardrobe_tints
        .and_then(|m| m.get(&piece.slot))
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let hex = explicit
        .or(match piece.slot.as_str() {
            "hair" => body.hair_color_hex,
            "beard" => body.beard_color_hex,
            _ => None,
        })
        .or(piece.default_tint.as_deref())?;
    let rgb = parse_hex_rgb_opt(hex)?;
    (rgb != [255, 255, 255]).then_some(rgb)
}

/// Fits `equipped` pieces (indices into `pieces`) to `body`.
///
/// Supports specialized fitters for `boots`, `bracers`, `pauldrons`, `belt`,
/// `helmet`, `hair`, `beard`, and `eyewear`, plus a declarative `bone-box`
/// fitter for open wardrobe slots (`hat`, `neck`, `pack`, `satchel`,
/// `bandolier`, or any product-defined custom slot). Evaluates cross-slot `hides_slots` and
/// headwear `hair_policy` (`hide` / `keep` / `tuck-crown`) before fitting.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::mountWardrobeOnHuman`.
pub fn fit_wardrobe(body: &BodyRest<'_>, pieces: &[WardrobePiece], equipped: &[usize]) -> Worn {
    let hs = body.height / REFERENCE_HEIGHT_M;

    // Pre-pass: evaluate cross-slot suppression (`hides_slots`) and effective
    // headwear `hair_policy` across all equipped pieces.
    let mut suppressed_slots: BTreeSet<String> = BTreeSet::new();
    let mut active_hair_policy = HairPolicy::Keep;
    let mut active_tuck_y_m = 0.095f32;
    let mut active_tuck_scale = 0.78f32;
    for &idx in equipped {
        let piece = &pieces[idx];
        if let Some(attach) = &piece.attach {
            for s in &attach.hides_slots {
                if s != &piece.slot {
                    suppressed_slots.insert(s.clone());
                }
            }
        }
        let has_hair_interaction = piece.slot == "helmet"
            || piece.slot == "hat"
            || piece
                .attach
                .as_ref()
                .is_some_and(|a| a.hair_policy.is_some())
            || piece.fit.hair_policy.is_some();
        if has_hair_interaction {
            let pol = resolve_hair_policy(piece);
            match pol {
                HairPolicy::Hide => active_hair_policy = HairPolicy::Hide,
                HairPolicy::TuckCrown if active_hair_policy != HairPolicy::Hide => {
                    active_hair_policy = HairPolicy::TuckCrown;
                    let preset = default_slot_attach_preset(&piece.slot);
                    active_tuck_y_m = piece
                        .attach
                        .as_ref()
                        .and_then(|a| a.tuck_crown_y_m)
                        .or(piece.fit.tuck_crown_y_m)
                        .or_else(|| preset.as_ref().and_then(|p| p.tuck_crown_y_m))
                        .unwrap_or(active_tuck_y_m);
                    active_tuck_scale = piece
                        .attach
                        .as_ref()
                        .and_then(|a| a.tuck_crown_scale)
                        .or(piece.fit.tuck_crown_scale)
                        .or_else(|| preset.as_ref().and_then(|p| p.tuck_crown_scale))
                        .unwrap_or(active_tuck_scale);
                }
                _ => {}
            }
        }
    }
    if active_hair_policy == HairPolicy::Hide {
        suppressed_slots.insert("hair".to_owned());
    }

    // Lazily measure cranial bounds once when any head-mounted slot is active.
    let mut cached_skull: Option<SkullBounds> = None;
    let mut skull_for = |head_pos: [f32; 3]| -> SkullBounds {
        *cached_skull.get_or_insert_with(|| measure_skull_bounds(body, head_pos, hs))
    };

    let mut worn = Worn::default();
    for &index in equipped {
        let piece = &pieces[index];
        if suppressed_slots.contains(&piece.slot) {
            continue;
        }
        let slot_tint = resolve_slot_tint(piece, body);
        let make_part = |side, mut geometry: Geometry, joint: u16| {
            geometry.finish();
            let count = geometry.positions.len();
            WornPart {
                piece: index,
                side,
                positions: geometry.positions.into_flattened(),
                normals: geometry.normals,
                uvs: geometry.uvs.into_flattened(),
                indices: geometry.indices,
                joints_4: vec![[joint, 0, 0, 0]; count],
                weights_4: vec![[1.0, 0.0, 0.0, 0.0]; count],
                tint_srgb: slot_tint,
                morph_targets: Vec::new(),
            }
        };
        match piece.slot.as_str() {
            "boots" => {
                let (Some(foot), Some(shin), Some(right_foot), Some(right_shin)) = (
                    body.joint("mixamorig:LeftFoot"),
                    body.joint("mixamorig:LeftLeg"),
                    body.joint("mixamorig:RightFoot"),
                    body.joint("mixamorig:RightLeg"),
                ) else {
                    continue;
                };
                let (left, height) = fit_boot(piece, body, hs, foot.1, shin.1);
                let right = left.mirrored();
                worn.skin_cut_y = Some(height - BOOT_SKIN_OVERLAP_M * hs);
                for (side, geometry, (foot, ankle), shin) in [
                    (Side::Left, left, foot, shin.0),
                    (Side::Right, right, right_foot, right_shin.0),
                ] {
                    let blend_top = ankle[1] + BOOT_ANKLE_BLEND_M * hs;
                    let mut part = make_part(Some(side), geometry, foot);
                    for (v, p) in part.positions.as_chunks::<3>().0.iter().enumerate() {
                        let w = smoothstep(ankle[1], blend_top, p[1]);
                        part.joints_4[v] = [foot, shin, 0, 0];
                        part.weights_4[v] = [1.0 - w, w, 0.0, 0.0];
                    }
                    worn.parts.push(part);
                }
            }
            "bracers" => {
                let (Some(elbow), Some(wrist), Some(right_elbow), Some(right_wrist)) = (
                    body.joint("mixamorig:LeftForeArm"),
                    body.joint("mixamorig:LeftHand"),
                    body.joint("mixamorig:RightForeArm"),
                    body.joint("mixamorig:RightHand"),
                ) else {
                    continue;
                };
                let (left, info) = fit_bracer(piece, body, hs, elbow.1, wrist.1);
                let mirrored = left.mirrored();
                worn.bracer_fit = Some(info);
                let twist1_l = body.joint("lowerarm_twist_01_l").map(|(j, _)| j);
                let twist2_l = body.joint("lowerarm_twist_02_l").map(|(j, _)| j);
                let twist1_r = body.joint("lowerarm_twist_01_r").map(|(j, _)| j);
                let twist2_r = body.joint("lowerarm_twist_02_r").map(|(j, _)| j);
                for (side, geometry, fore, hand_p, t1, t2) in [
                    (Side::Left, left, elbow, wrist.1, twist1_l, twist2_l),
                    (
                        Side::Right,
                        mirrored,
                        right_elbow,
                        right_wrist.1,
                        twist1_r,
                        twist2_r,
                    ),
                ] {
                    let mut part = make_part(Some(side), geometry, fore.0);
                    // On FirstPerson rigs with forearm twist bones, blend bracer
                    // vertices smoothly from `lowerarm` -> `lowerarm_twist_01` ->
                    // `lowerarm_twist_02` along elbow->wrist so 70-90 deg wrist
                    // roll turns the distal bracer cleanly with the arm.
                    if let (Some(j_t1), Some(j_t2)) = (t1, t2) {
                        let axis = sub(hand_p, fore.1);
                        let len = length3(axis).max(1e-4);
                        let dir = scale3(axis, 1.0 / len);
                        for (v, p) in part.positions.as_chunks::<3>().0.iter().enumerate() {
                            let s = (dot(sub(*p, fore.1), dir) / len).clamp(0.0, 1.0);
                            if s <= 0.45 {
                                let w = smoothstep(0.05, 0.45, s);
                                part.joints_4[v] = [fore.0, j_t1, 0, 0];
                                part.weights_4[v] = [1.0 - w, w, 0.0, 0.0];
                            } else {
                                let w = smoothstep(0.45, 0.90, s);
                                part.joints_4[v] = [j_t1, j_t2, 0, 0];
                                part.weights_4[v] = [1.0 - w, w, 0.0, 0.0];
                            }
                        }
                    }
                    worn.parts.push(part);
                }
            }
            "pauldrons" => {
                let (Some(arm), Some(right)) = (
                    body.joint("mixamorig:LeftArm"),
                    body.joint("mixamorig:RightArm"),
                ) else {
                    continue;
                };
                let target = joint_box(arm.1, [-0.095, -0.04, -0.095], [0.105, 0.085, 0.095], hs);
                let left = fit_box(piece, target, hs);
                let mirrored = left.mirrored();
                worn.parts.push(make_part(Some(Side::Left), left, arm.0));
                worn.parts
                    .push(make_part(Some(Side::Right), mirrored, right.0));
            }
            "belt" => {
                let Some(hips) = body.joint("mixamorig:Hips") else {
                    continue;
                };
                let target = measure_belt_target_box(body, hips.1, hs);
                let mut fitted = fit_box(piece, target, hs);
                let ring = ensure_belt_clears_skin(&mut fitted, body.skin, hs);
                worn.belt_fit = Some(ring);
                worn.parts.push(make_part(None, fitted, hips.0));
            }
            "helmet" => {
                let Some(head) = body.joint("mixamorig:Head") else {
                    continue;
                };
                let sk = skull_for(head.1);
                let target = (
                    [
                        sk.skull_cx - sk.skull_half_x * 1.25,
                        sk.jaw_y - 0.030 * sk.head_h,
                        sk.skull_back_z - 0.26 * sk.skull_half_z,
                    ],
                    [
                        sk.skull_cx + sk.skull_half_x * 1.25,
                        sk.crown_y - 0.015 * sk.head_h,
                        sk.skull_front_z + 0.14 * sk.skull_half_z,
                    ],
                );
                worn.parts.push(make_part(
                    None,
                    fit_box(piece, target, sk.skull_scale),
                    head.0,
                ));
            }
            "hair" => {
                let Some(head) = body.joint("mixamorig:Head") else {
                    continue;
                };
                let sk = skull_for(head.1);
                let target = (
                    [
                        sk.skull_cx - sk.skull_half_x * 1.33,
                        sk.jaw_y - 0.145 * sk.head_h,
                        sk.skull_back_z - 0.36 * sk.skull_half_z,
                    ],
                    [
                        sk.skull_cx + sk.skull_half_x * 1.33,
                        sk.crown_y + 0.012 * sk.head_h,
                        sk.skull_front_z + 0.10 * sk.skull_half_z,
                    ],
                );
                let mut fitted = fit_box(piece, target, sk.skull_scale);
                if active_hair_policy == HairPolicy::TuckCrown {
                    apply_hat_crown_tuck(
                        fitted.positions.as_flattened_mut(),
                        sk.skull_origin,
                        sk.skull_scale,
                        active_tuck_y_m,
                        active_tuck_scale,
                    );
                }
                worn.parts.push(make_part(None, fitted, head.0));
            }
            "beard" => {
                let Some(head) = body.joint("mixamorig:Head") else {
                    continue;
                };
                let (target, anchors) = measure_beard_target_box(body, head.1, hs);
                let mut part = make_part(None, fit_box(piece, target, hs), head.0);
                if body.build_expressions {
                    if let Some(anchors) = anchors {
                        part.morph_targets =
                            build_beard_morph_deltas_from_anchors(&part.positions, &anchors);
                    }
                }
                worn.parts.push(part);
            }
            "eyewear" => {
                let Some(head) = body.joint("mixamorig:Head") else {
                    continue;
                };
                let sk = skull_for(head.1);
                let lm = measure_eyewear_landmarks(body, head.1, &sk);
                worn.parts
                    .push(make_part(None, fit_eyewear(piece, &lm), head.0));
            }
            _ => {
                // Generic data-driven bone-box fitter for open slots (`hat`,
                // `neck`, `pack`, `satchel`, `bandolier`, `eyewear`, `horns`,
                // `wings`, `tail`, or any product-defined custom slot).
                let preset = default_slot_attach_preset(&piece.slot);
                let bone_name = piece
                    .attach
                    .as_ref()
                    .and_then(|a| a.bone.as_deref())
                    .or_else(|| preset.as_ref().and_then(|p| p.bone.as_deref()))
                    .unwrap_or("chest");
                let Some((joint_idx, anchor_pos, joint_id)) = resolve_attach_joint(body, bone_name)
                else {
                    continue;
                };
                let box_min = piece
                    .attach
                    .as_ref()
                    .and_then(|a| a.box_min_m)
                    .or_else(|| preset.as_ref().and_then(|p| p.box_min_m))
                    .unwrap_or([-0.14, -0.14, -0.14]);
                let box_max = piece
                    .attach
                    .as_ref()
                    .and_then(|a| a.box_max_m)
                    .or_else(|| preset.as_ref().and_then(|p| p.box_max_m))
                    .unwrap_or([0.14, 0.14, 0.14]);
                let (box_origin, box_scale) = if joint_id == "mixamorig:Head" || joint_id == "head"
                {
                    let sk = skull_for(anchor_pos);
                    (sk.skull_origin, sk.skull_scale)
                } else {
                    (anchor_pos, hs)
                };
                let target = joint_box(box_origin, box_min, box_max, box_scale);
                let left = fit_box(piece, target, box_scale);
                if piece.mirror {
                    let right = left.mirrored();
                    let right_joint = mirror_mixamo_joint(joint_id)
                        .and_then(|m| body.joint(&m).map(|(j, _)| j))
                        .unwrap_or(joint_idx);
                    worn.parts
                        .push(make_part(Some(Side::Left), left, joint_idx));
                    worn.parts
                        .push(make_part(Some(Side::Right), right, right_joint));
                } else {
                    worn.parts.push(make_part(None, left, joint_idx));
                }
            }
        }
    }
    worn
}

/// Waist sampling band lower offset relative to belt center Y (scaled by `hs`).
pub const BELT_SAMPLE_Y_LO_M: f32 = -0.025;
/// Waist sampling band upper offset relative to belt center Y (scaled by `hs`).
pub const BELT_SAMPLE_Y_HI_M: f32 = 0.025;
/// Half-height of the canonical Studio `garment.belt` target box as a fraction
/// of standing height (`bandHalfH * 1.24 = 0.013 * 1.24 * H`, matching
/// Asset Studio `wardrobe-patterns.ts::buildPatternBelt` including buckle height).
pub const BELT_TARGET_HALF_H_FRAC: f32 = 0.013 * 1.24;
/// Lower/upper percentiles used when sampling `waist_surface` for belt width/depth.
pub const BELT_SAMPLE_PERCENTILE_LO: f32 = 0.03;
/// Upper percentile used when sampling `waist_surface` for belt width/depth.
pub const BELT_SAMPLE_PERCENTILE_HI: f32 = 0.97;
/// Clearance subtracted from the belt's measured inner leather wall for garment cinching.
pub const BELT_INNER_CLEARANCE_M: f32 = 0.0015;
/// Minimum radial room kept between the bare body skin and the belt's inner leather wall
/// so `bottom` (`>= 6 mm` from skin) and `top` (`6 mm` outside `bottom`) never collapse
/// onto the skin or onto each other when cinched.
pub const BELT_INNER_MIN_SKIN_CLEARANCE_M: f32 = 0.012;

/// Measures the torso waist ring at the natural waist height (`body.waist_center_y`,
/// falling back to `mixamorig:Hips` when absent on synthetic figures) with the
/// slender vertical box span of Asset Studio's procedural `garment.belt`
/// (`wardrobe-patterns.ts::buildPatternBelt` + `parahuman-wardrobe.ts::mountWardrobeOnHuman`).
fn measure_belt_target_box(body: &BodyRest<'_>, hips: [f32; 3], hs: f32) -> ([f32; 3], [f32; 3]) {
    let center_y = body.waist_center_y.unwrap_or(hips[1]);
    let half_h = BELT_TARGET_HALF_H_FRAC * body.height.max(0.5);
    let fallback = (
        [hips[0] - 0.18 * hs, center_y - half_h, hips[2] - 0.13 * hs],
        [hips[0] + 0.18 * hs, center_y + half_h, hips[2] + 0.13 * hs],
    );
    let y_lo = center_y + BELT_SAMPLE_Y_LO_M * hs;
    let y_hi = center_y + BELT_SAMPLE_Y_HI_M * hs;
    let trunk_max_x = fallback.0[0].abs().max(fallback.1[0].abs()) + 0.045 * hs;

    let sample_surface = |verts: &[f32]| -> Option<([f32; 3], [f32; 3])> {
        let mut xs = Vec::new();
        let mut zs = Vec::new();
        for p in verts.as_chunks::<3>().0 {
            if p[1] >= y_lo && p[1] <= y_hi && p[0].abs() <= trunk_max_x {
                xs.push(p[0]);
                zs.push(p[2]);
            }
        }
        if xs.len() < 12 {
            return None;
        }
        let min_x = percentile(&mut xs, BELT_SAMPLE_PERCENTILE_LO)?;
        let max_x = percentile(&mut xs, BELT_SAMPLE_PERCENTILE_HI)?;
        let min_z = percentile(&mut zs, BELT_SAMPLE_PERCENTILE_LO)?;
        let max_z = percentile(&mut zs, BELT_SAMPLE_PERCENTILE_HI)?;
        Some(([min_x, fallback.0[1], min_z], [max_x, fallback.1[1], max_z]))
    };

    body.waist_surface
        .and_then(sample_surface)
        .or_else(|| sample_surface(body.skin))
        .unwrap_or(fallback)
}

/// Ensures the fitted belt's inner leather wall clears bare skin across its
/// vertical span by at least `BELT_INNER_MIN_SKIN_CLEARANCE_M * hs` so
/// layered cloth garments (`top` over `bottom`) always have room inside the
/// belt without pressing onto bare skin, without over-inflating belt width at
/// ribcage corners.
fn ensure_belt_clears_skin(belt: &mut Geometry, skin: &[f32], hs: f32) -> BeltFitInfo {
    let mut ring = measure_fitted_belt_ring(belt, hs);
    let y_lo = ring.y_min - 0.015 * hs;
    let y_hi = ring.y_max + 0.015 * hs;
    let trunk_max_x = ring.inner_rx + 0.08 * hs;
    let mut max_dx = 0.0f32;
    let mut max_dz = 0.0f32;
    for p in skin.as_chunks::<3>().0 {
        if p[1] >= y_lo && p[1] <= y_hi && (p[0] - ring.center_x).abs() <= trunk_max_x {
            max_dx = max_dx.max((p[0] - ring.center_x).abs());
            max_dz = max_dz.max((p[2] - ring.center_z).abs());
        }
    }
    let min_clear = BELT_INNER_MIN_SKIN_CLEARANCE_M * hs;
    let req_rx = max_dx + min_clear;
    let req_rz = max_dz + min_clear;
    let sx = if req_rx > ring.inner_rx && ring.inner_rx > 1e-4 {
        req_rx / ring.inner_rx
    } else {
        1.0
    };
    let sz = if req_rz > ring.inner_rz && ring.inner_rz > 1e-4 {
        req_rz / ring.inner_rz
    } else {
        1.0
    };
    if sx > 1.001 || sz > 1.001 {
        let cx = ring.center_x;
        let cz = ring.center_z;
        for p in &mut belt.positions {
            p[0] = cx + (p[0] - cx) * sx;
            p[2] = cz + (p[2] - cz) * sz;
        }
        ring = measure_fitted_belt_ring(belt, hs);
    }
    ring
}

/// Measures the fitted belt's actual inner elliptical wall separately along
/// its side strap (`inner_rx`) and front/back strap (`inner_rz`) so cloth
/// garments (`top`/`bottom`) press right up against the leather without a
/// hover gap or buckle clipping.
fn measure_fitted_belt_ring(belt: &Geometry, hs: f32) -> BeltFitInfo {
    let (min, max) = belt.bounds();
    let center_x = 0.5 * (min[0] + max[0]);
    let center_z = 0.5 * (min[2] + max[2]);
    let outer_rx = (0.5 * (max[0] - min[0])).max(0.05);
    let outer_rz = (0.5 * (max[2] - min[2])).max(0.04);
    let mut side_x = Vec::new();
    let mut fb_z = Vec::new();
    for p in &belt.positions {
        let dx = (p[0] - center_x).abs();
        let dz = (p[2] - center_z).abs();
        if dz < 0.35 * outer_rz && dx > 0.5 * outer_rx {
            side_x.push(dx);
        }
        if dx < 0.35 * outer_rx && dz > 0.5 * outer_rz {
            fb_z.push(dz);
        }
    }
    let clear = BELT_INNER_CLEARANCE_M * hs;
    let inner_rx = percentile(&mut side_x, 0.08)
        .unwrap_or(outer_rx * 0.90)
        .clamp(outer_rx * 0.78, outer_rx * 0.96)
        - clear;
    let inner_rz = percentile(&mut fb_z, 0.08)
        .unwrap_or(outer_rz * 0.85)
        .clamp(outer_rz * 0.75, outer_rz * 0.95)
        - clear;
    BeltFitInfo {
        center_x,
        center_z,
        y_min: min[1],
        y_max: max[1],
        inner_rx: inner_rx.max(0.04),
        inner_rz: inner_rz.max(0.03),
    }
}

/// Measures chin/jaw/eye/mouth face anchors for 3D beard placement.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::mountWardrobeOnHuman`
/// (`slot === 'beard'`), using `jawHalfW = eyeX * 2.28`.
fn measure_beard_target_box(
    body: &BodyRest<'_>,
    head: [f32; 3],
    hs: f32,
) -> (([f32; 3], [f32; 3]), Option<FaceAnchors>) {
    let anchors = body.landmarks.map(|lm| measure_face_anchors(body.skin, lm));
    let (eye_x, eye_y, jaw_y, mouth_z) = match anchors {
        Some(a) => (a.eye_x, a.eye_y, a.jaw_y, a.mouth_z),
        None => {
            let eye_y = head[1] + 0.042 * hs;
            (0.032 * hs, eye_y, eye_y - 0.115 * hs, head[2] + 0.105 * hs)
        }
    };
    let jaw_half_w = eye_x * 2.28;
    let bmin = [-jaw_half_w * 1.04, jaw_y - 0.028 * hs, head[2] - 0.008 * hs];
    let bmax = [jaw_half_w * 1.04, eye_y - 0.018 * hs, mouth_z + 0.015 * hs];
    ((bmin, bmax), anchors)
}

/// Smoothly tucks long-sleeve garment vertices inside both fitted forearm
/// bracers so draped cuffs never clip through (matching `fit_wardrobe.py`).
pub fn tuck_inside_bracers(positions: &mut [f32], bracer: &BracerFitInfo, height: f32) {
    let hs = height / REFERENCE_HEIGHT_M;
    let half_len = 0.5 * bracer.target_length_m;
    let pad_top = 0.035 * hs;
    let max_catch_r = 0.14 * hs;

    for is_left in [true, false] {
        let (ctr, ex, ey, ez) = if is_left {
            (
                bracer.forearm_center,
                bracer.frame_x,
                bracer.frame_y,
                bracer.frame_z,
            )
        } else {
            let flip = |v: [f32; 3]| [-v[0], v[1], v[2]];
            (
                flip(bracer.forearm_center),
                flip(bracer.frame_x),
                flip(bracer.frame_y),
                flip(bracer.frame_z),
            )
        };
        for p in positions.as_chunks_mut::<3>().0 {
            if (is_left && p[0] <= 0.12 * hs) || (!is_left && p[0] >= -0.12 * hs) {
                continue;
            }
            let rel = sub(*p, ctr);
            let ly = dot(rel, ey);
            let lx = dot(rel, ex);
            let lz = dot(rel, ez);
            let rad = lx.hypot(lz);
            if ly < -half_len - 0.04 * hs || ly > half_len + pad_top || rad >= max_catch_r {
                continue;
            }
            let w_tuck = 1.0 - smoothstep(half_len - 0.020 * hs, half_len + pad_top, ly);
            let t_rad = smoothstep(-half_len * 0.75, half_len * 0.85, ly);
            let rad_lim = bracer.inner_rad_dist_m
                + (bracer.inner_rad_prox_m - bracer.inner_rad_dist_m) * t_rad;
            let scale = if rad > rad_lim {
                rad_lim / rad.max(1e-5)
            } else {
                1.0
            };
            let eff = 1.0 - w_tuck * (1.0 - scale);
            let new_lx = lx * eff;
            let new_lz = lz * eff;
            *p = add(
                add(ctr, scale3(ex, new_lx)),
                add(scale3(ey, ly), scale3(ez, new_lz)),
            );
        }
    }
}

/// Drops the triangles of `indices` whose centre lies below `y`.
pub fn cut_below(indices: &mut Vec<u32>, positions: &[f32], y: f32) {
    let height = |i: u32| positions[i as usize * 3 + 1];
    let mut kept = Vec::with_capacity(indices.len());
    for tri in indices.as_chunks::<3>().0 {
        if (height(tri[0]) + height(tri[1]) + height(tri[2])) / 3.0 >= y {
            kept.extend_from_slice(tri);
        }
    }
    *indices = kept;
}

/// A piece's triangles while it is being fitted.
#[derive(Debug, Clone)]
struct Geometry {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    normals: Vec<f32>,
}

impl Geometry {
    /// The piece, turned to the left side when it was authored on the right.
    fn oriented(piece: &WardrobePiece) -> Self {
        let mut geometry = Self {
            positions: piece.positions.clone(),
            uvs: piece.uvs.clone(),
            indices: piece.indices.clone(),
            normals: Vec::new(),
        };
        if piece.fit.source_side.as_deref() == Some("R") {
            geometry = geometry.mirrored();
        }
        geometry
    }

    fn rotate(&mut self, degrees: [f32; 3]) {
        let rotation = euler_xyz(degrees);
        for p in &mut self.positions {
            *p = mat3_mul(&rotation, *p);
        }
    }

    /// Reflected across x = 0, with its winding turned back outward.
    fn mirrored(&self) -> Self {
        let mut mirrored = self.clone();
        for p in &mut mirrored.positions {
            p[0] = -p[0];
        }
        for tri in mirrored.indices.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
        mirrored
    }

    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in &self.positions {
            for a in 0..3 {
                min[a] = min[a].min(p[a]);
                max[a] = max[a].max(p[a]);
            }
        }
        (min, max)
    }

    fn finish(&mut self) {
        let flat = self.positions.as_flattened();
        self.normals = compute_smooth_normals(flat, &self.indices);
    }
}

/// Asset Studio's `buildFittedBootGeoms` for the left boot.
fn fit_boot(
    piece: &WardrobePiece,
    body: &BodyRest<'_>,
    hs: f32,
    ankle: [f32; 3],
    knee: [f32; 3],
) -> (Geometry, f32) {
    let fit = &piece.fit;
    let mut boot = Geometry::oriented(piece);
    boot.rotate(fit.rot_deg);
    let (min, max) = boot.bounds();
    let extent = sub(max, min);
    let height = fit.target_height_m.unwrap_or(0.375) * hs;
    let width = fit.target_width_m.unwrap_or(0.168) * hs;
    let length = fit.target_length_m.unwrap_or(0.300) * hs;
    let scale = [
        width / extent[0].max(1e-4),
        height / extent[1].max(1e-4),
        length / extent[2].max(1e-4),
    ];
    let (sin, cos) = BOOT_TOE_OUT_DEG.to_radians().sin_cos();

    let mut ankle_band = Centroid::default();
    let mut cuff_band = Centroid::default();
    for p in &mut boot.positions {
        let (x, y, z) = (p[0] * scale[0], (p[1] - min[1]) * scale[1], p[2] * scale[2]);
        *p = [cos * x + sin * z, y, -sin * x + cos * z];
        if (0.16 * height..=0.30 * height).contains(&y) {
            ankle_band.add(p[0], p[2]);
        }
        if (0.80 * height..=height).contains(&y) {
            cuff_band.add(p[0], p[2]);
        }
    }
    let boot_ankle = ankle_band.mean().unwrap_or([0.0, 0.0]);
    let boot_cuff = cuff_band.mean().unwrap_or(boot_ankle);

    let offset = fit.offset_m.unwrap_or([0.0, 0.0005, 0.0]);
    let (ox, oy, oz) = (offset[0] * hs, offset[1], offset[2] * hs);
    let leg_ring = |low: f32, high: f32| {
        let mut ring = Centroid::default();
        for p in body.skin_points() {
            if p[0] > 0.02 && (low..=high).contains(&p[1]) {
                ring.add(p[0], p[2]);
            }
        }
        ring.mean()
    };
    let leg_ankle = leg_ring(0.065 * hs, 0.11 * hs);
    let leg_cuff = leg_ring(height - 0.03 * hs, height + 0.04 * hs);
    let target_ankle = match leg_ankle {
        Some([x, z]) => [x + ox, z + oz],
        None => [ankle[0] + 0.008 * hs + ox, ankle[2] + 0.005 * hs + oz],
    };
    let target_cuff = match leg_cuff {
        Some([x, z]) => [x + ox, z + oz],
        None => {
            let t = ((0.9 * height - ankle[1]) / (knee[1] - ankle[1]).max(1e-4)).clamp(0.0, 1.0);
            [
                ankle[0] + t * (knee[0] - ankle[0]) + ox,
                ankle[2] + t * (knee[2] - ankle[2]) - 0.022 * hs + oz,
            ]
        }
    };
    let ankle_shift = [
        target_ankle[0] - boot_ankle[0],
        target_ankle[1] - boot_ankle[1],
    ];
    let cuff_shift = [
        target_cuff[0] - (boot_cuff[0] + ankle_shift[0]),
        target_cuff[1] - (boot_cuff[1] + ankle_shift[1]),
    ];
    let flare = fit.cuff_flare.unwrap_or(0.14);

    for p in &mut boot.positions {
        let y = p[1] + oy;
        let shear = smoothstep(0.18 * height, 0.90 * height, y);
        let mut x = p[0] + ankle_shift[0] + shear * cuff_shift[0];
        let mut z = p[2] + ankle_shift[1] + shear * cuff_shift[1];
        if flare != 0.0 {
            let cuff = 1.0 + flare * smoothstep(0.54 * height, 0.96 * height, y);
            let axis_x = target_ankle[0] + shear * (target_cuff[0] - target_ankle[0]);
            let axis_z = target_ankle[1] + shear * (target_cuff[1] - target_ankle[1]);
            x = axis_x + (x - axis_x) * cuff;
            z = axis_z + (z - axis_z) * cuff;
        }
        *p = [x, y, z];
    }
    (boot, height)
}

/// Asset Studio's `buildFittedBracerGeoms` for the left bracer.
fn fit_bracer(
    piece: &WardrobePiece,
    body: &BodyRest<'_>,
    hs: f32,
    elbow: [f32; 3],
    wrist: [f32; 3],
) -> (Geometry, BracerFitInfo) {
    let fit = &piece.fit;
    let mut bracer = Geometry::oriented(piece);
    bracer.rotate(fit.rot_deg);
    let (min, max) = bracer.bounds();
    let tall = (max[1] - min[1]).max(1e-4);
    let mid = 0.5 * (min[1] + max[1]);

    // Normalized to unit height, then centred on the tube's own axis.
    let mut low = Centroid::default();
    let mut high = Centroid::default();
    for p in &mut bracer.positions {
        *p = [p[0] / tall, (p[1] - mid) / tall, p[2] / tall];
        if (-0.44..=-0.14).contains(&p[1]) {
            low.add(p[0], p[2]);
        }
        if (0.06..=0.30).contains(&p[1]) {
            high.add(p[0], p[2]);
        }
    }
    let low = low.mean().unwrap_or([0.0, 0.0]);
    let high = high.mean().unwrap_or(low);
    let mut proximal_radii = Vec::new();
    let mut distal_radii = Vec::new();
    for p in &mut bracer.positions {
        let t = smoothstep(-0.32, 0.22, p[1]);
        p[0] -= low[0] + t * (high[0] - low[0]);
        p[2] -= low[1] + t * (high[1] - low[1]);
        let r = p[0].hypot(p[2]);
        if (-0.44..=-0.14).contains(&p[1]) {
            distal_radii.push(r);
        }
        if (0.06..=0.30).contains(&p[1]) {
            proximal_radii.push(r);
        }
    }
    let bracer_proximal = percentile(&mut proximal_radii, 0.75).unwrap_or(0.28);
    let bracer_distal = percentile(&mut distal_radii, 0.75).unwrap_or(bracer_proximal);

    let forearm = sample_forearm(body, elbow, wrist);
    let ey = normalize(sub(forearm.proximal, forearm.distal));
    let hint = [0.85, 0.45, 0.25];
    let ez = normalize(sub(hint, scale3(ey, dot(hint, ey))));
    let ex = normalize(cross(ey, ez));

    let bone = length3(sub(wrist, elbow));
    let scale_mult = fit.scale_mult.unwrap_or([1.0; 3]);
    let long = fit.target_length_m.unwrap_or((0.185 * hs).min(bone * 0.68));
    let clearance = fit.radial_clearance_m.unwrap_or(0.008) * hs;
    let radial = ((forearm.proximal_radius + clearance) / bracer_proximal.max(1e-4))
        .max((forearm.distal_radius + clearance) / bracer_distal.max(1e-4));
    let centre = scale3(add(forearm.proximal, forearm.distal), 0.5);
    let offset = scale3(fit.offset_m.unwrap_or([0.0; 3]), hs);
    let prox_cuff_cap = forearm.proximal_radius + clearance * 0.65;
    let mut fin_prox = Vec::new();
    let mut fin_dist = Vec::new();
    for p in &mut bracer.positions {
        let (mut x, y, mut z) = (
            p[0] * radial * scale_mult[0],
            p[1] * long * scale_mult[1],
            p[2] * radial * scale_mult[2],
        );
        let mut r = x.hypot(z);
        // Gently snug excessive proximal elbow-cuff flare toward the forearm
        // envelope so close-up first-person views aiming forward do not peek
        // inside a wide hollow rigid cuff while keeping positive skin clearance.
        if y > 0.18 * long && r > prox_cuff_cap && r > 1e-5 {
            let t_rim = smoothstep(0.18 * long, 0.50 * long, y);
            let target_r = r + (prox_cuff_cap - r) * (0.65 * t_rim);
            let s = target_r / r;
            x *= s;
            z *= s;
            r = target_r;
        }
        if (0.06 * long..=0.30 * long).contains(&y) {
            fin_prox.push(r);
        } else if (-0.44 * long..=-0.14 * long).contains(&y) {
            fin_dist.push(r);
        }
        *p = add(
            add(
                add(scale3(ex, x), scale3(ey, y)),
                add(scale3(ez, z), centre),
            ),
            offset,
        );
    }
    let fin_r_prox = percentile(&mut fin_prox, 0.75).unwrap_or(forearm.proximal_radius);
    let fin_r_dist = percentile(&mut fin_dist, 0.75).unwrap_or(forearm.distal_radius);
    let info = BracerFitInfo {
        forearm_center: centre,
        frame_x: ex,
        frame_y: ey,
        frame_z: ez,
        target_length_m: long,
        inner_rad_prox_m: fin_r_prox * 0.78,
        inner_rad_dist_m: fin_r_dist * 0.74,
    };
    (bracer, info)
}

struct Forearm {
    proximal: [f32; 3],
    distal: [f32; 3],
    proximal_radius: f32,
    distal_radius: f32,
}

fn sample_forearm(body: &BodyRest<'_>, elbow: [f32; 3], wrist: [f32; 3]) -> Forearm {
    let bone = sub(wrist, elbow);
    let bone_length = length3(bone).max(1e-5);
    let axis = scale3(bone, 1.0 / bone_length);
    let mut proximal = Vec::new();
    let mut distal = Vec::new();
    for p in body.skin_points() {
        if p[0] < 0.05 {
            continue;
        }
        let rel = sub(p, elbow);
        let along = dot(rel, axis);
        let t = along / bone_length;
        if !(0.22..=0.90).contains(&t) {
            continue;
        }
        let radius = length3(sub(rel, scale3(axis, along)));
        if t <= 0.42 && radius < 0.085 {
            proximal.push(p);
        } else if t >= 0.72 && radius < 0.075 {
            distal.push(p);
        }
    }
    let ring = |points: &[[f32; 3]]| {
        if points.len() < 8 {
            return None;
        }
        let centre = scale3(
            points.iter().fold([0.0; 3], |sum, &p| add(sum, p)),
            1.0 / points.len() as f32,
        );
        let mut radii: Vec<f32> = points
            .iter()
            .map(|&p| {
                let rel = sub(p, centre);
                length3(sub(rel, scale3(axis, dot(rel, axis))))
            })
            .collect();
        Some((centre, percentile(&mut radii, 0.9)?))
    };
    let (proximal, proximal_radius) =
        ring(&proximal).unwrap_or((add(elbow, scale3(bone, 0.28)), 0.056));
    let (distal, distal_radius) = ring(&distal).unwrap_or((add(elbow, scale3(bone, 0.82)), 0.039));
    Forearm {
        proximal,
        distal,
        proximal_radius,
        distal_radius,
    }
}

/// Asset Studio's `buildFittedBoxGeoms`: the piece centred, rotated, scaled
/// to fill `target` (times its fit's scale), and moved onto it.
fn fit_box(piece: &WardrobePiece, target: ([f32; 3], [f32; 3]), hs: f32) -> Geometry {
    let fit = &piece.fit;
    let mut geometry = Geometry::oriented(piece);
    let (min, max) = geometry.bounds();
    let centre = scale3(add(min, max), 0.5);
    for p in &mut geometry.positions {
        *p = sub(*p, centre);
    }
    geometry.rotate(fit.rot_deg);
    let (min, max) = geometry.bounds();
    let extent = sub(max, min);
    let target_extent = sub(target.1, target.0);
    let scale_mult = fit.scale_mult.unwrap_or([1.05; 3]);
    let scale: [f32; 3] =
        std::array::from_fn(|a| target_extent[a] * scale_mult[a] / extent[a].max(1e-4));
    for p in &mut geometry.positions {
        *p = [p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]];
    }
    let (min, max) = geometry.bounds();
    let shift = add(
        sub(
            scale3(add(target.0, target.1), 0.5),
            scale3(add(min, max), 0.5),
        ),
        scale3(fit.offset_m.unwrap_or([0.0; 3]), hs),
    );
    for p in &mut geometry.positions {
        *p = add(*p, shift);
    }
    geometry
}

fn joint_box(joint: [f32; 3], low: [f32; 3], high: [f32; 3], hs: f32) -> ([f32; 3], [f32; 3]) {
    (add(joint, scale3(low, hs)), add(joint, scale3(high, hs)))
}

#[derive(Default)]
struct Centroid {
    sum: [f32; 2],
    count: usize,
}

impl Centroid {
    fn add(&mut self, x: f32, z: f32) {
        self.sum[0] += x;
        self.sum[1] += z;
        self.count += 1;
    }

    fn mean(&self) -> Option<[f32; 2]> {
        (self.count >= 6).then(|| {
            [
                self.sum[0] / self.count as f32,
                self.sum[1] / self.count as f32,
            ]
        })
    }
}

fn percentile(values: &mut [f32], fraction: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let at = ((values.len() as f32 * fraction) as usize).min(values.len() - 1);
    Some(values[at])
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// three.js `Euler(x, y, z, 'XYZ')` as a rotation matrix (rows).
fn euler_xyz(degrees: [f32; 3]) -> [[f32; 3]; 3] {
    let (sx, cx) = degrees[0].to_radians().sin_cos();
    let (sy, cy) = degrees[1].to_radians().sin_cos();
    let (sz, cz) = degrees[2].to_radians().sin_cos();
    [
        [cy * cz, -cy * sz, sy],
        [cx * sz + sx * cz * sy, cx * cz - sx * sz * sy, -sx * cy],
        [sx * sz - cx * cz * sy, sx * cz + cx * sz * sy, cx * cy],
    ]
}

fn mat3_mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| dot(m[r], v))
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length3(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let length = length3(a);
    if length > 1e-8 {
        scale3(a, 1.0 / length)
    } else {
        a
    }
}

fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

fn mat4_transform_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn mat4_det3(m: &[f32; 16]) -> f32 {
    let c0 = [m[0], m[1], m[2]];
    let c1 = [m[4], m[5], m[6]];
    let c2 = [m[8], m[9], m[10]];
    dot(c0, cross(c1, c2))
}

fn node_local_matrix(node: &Value) -> [f32; 16] {
    if let Some(arr) = node["matrix"].as_array().filter(|a| a.len() == 16) {
        return std::array::from_fn(|i| arr[i].as_f64().unwrap_or(0.0) as f32);
    }
    let t: [f32; 3] = node["translation"]
        .as_array()
        .filter(|a| a.len() == 3)
        .map_or([0.0; 3], |a| {
            std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0) as f32)
        });
    let r: [f32; 4] = node["rotation"]
        .as_array()
        .filter(|a| a.len() == 4)
        .map_or([0.0, 0.0, 0.0, 1.0], |a| {
            std::array::from_fn(|i| a[i].as_f64().unwrap_or(if i == 3 { 1.0 } else { 0.0 }) as f32)
        });
    let s: [f32; 3] = node["scale"]
        .as_array()
        .filter(|a| a.len() == 3)
        .map_or([1.0; 3], |a| {
            std::array::from_fn(|i| a[i].as_f64().unwrap_or(1.0) as f32)
        });
    let len = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
    let (x, y, z, w) = if len > 1e-12 {
        (r[0] / len, r[1] / len, r[2] / len, r[3] / len)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        (1.0 - 2.0 * (yy + zz)) * s[0],
        (2.0 * (xy + wz)) * s[0],
        (2.0 * (xz - wy)) * s[0],
        0.0,
        (2.0 * (xy - wz)) * s[1],
        (1.0 - 2.0 * (xx + zz)) * s[1],
        (2.0 * (yz + wx)) * s[1],
        0.0,
        (2.0 * (xz + wy)) * s[2],
        (2.0 * (yz - wx)) * s[2],
        (1.0 - 2.0 * (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

fn node_world_matrix(idx: usize, locals: &[[f32; 16]], parents: &[Option<usize>]) -> [f32; 16] {
    match parents[idx] {
        Some(p) => mat4_mul(&node_world_matrix(p, locals, parents), &locals[idx]),
        None => locals[idx],
    }
}

fn compute_node_world_transforms(nodes: &[Value]) -> Vec<[f32; 16]> {
    let n = nodes.len();
    let locals: Vec<[f32; 16]> = nodes.iter().map(node_local_matrix).collect();
    let mut parents = vec![None; n];
    for (p, node) in nodes.iter().enumerate() {
        if let Some(children) = node["children"].as_array() {
            for child in children {
                if let Some(c) = child.as_u64().map(|v| v as usize) {
                    if c < n {
                        parents[c] = Some(p);
                    }
                }
            }
        }
    }
    (0..n)
        .map(|i| node_world_matrix(i, &locals, &parents))
        .collect()
}

/// The JSON and BIN chunks of a GLB (length-bounded without magic-byte checks).
fn glb_chunks(glb: &[u8]) -> Option<(&[u8], &[u8])> {
    let word = |at: usize| Some(u32::from_le_bytes(glb.get(at..at + 4)?.try_into().ok()?));
    let json_length = word(12)? as usize;
    let json = glb.get(20..20 + json_length)?;
    let bin_at = 20 + json_length;
    let bin = match word(bin_at) {
        Some(length) => glb.get(bin_at + 8..bin_at + 8 + length as usize)?,
        None => &[],
    };
    Some((json, bin))
}

/// Reads a `VEC2`/`VEC3`/`SCALAR` float accessor (positions, UVs).
fn read_accessor_f32(doc: &Value, bin: &[u8], accessor: &Value) -> Option<Vec<f32>> {
    let accessor = &doc["accessors"][accessor.as_u64()? as usize];
    let view = &doc["bufferViews"][accessor["bufferView"].as_u64()? as usize];
    let components = match accessor["type"].as_str()? {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        _ => return None,
    };
    let kind = accessor["componentType"].as_u64()?;
    let size = match kind {
        5121 => 1,
        5123 => 2,
        5125 | 5126 => 4,
        _ => return None,
    };
    let count = accessor["count"].as_u64()? as usize;
    let start = view["byteOffset"].as_u64().unwrap_or(0) as usize
        + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"]
        .as_u64()
        .map_or(components * size, |s| s as usize);
    let mut out = Vec::with_capacity(count * components);
    for i in 0..count {
        for c in 0..components {
            let at = start + i * stride + c * size;
            let bytes = bin.get(at..at + size)?;
            out.push(match kind {
                5121 => f32::from(bytes[0]),
                5123 => f32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
                5125 => u32::from_le_bytes(bytes.try_into().ok()?) as f32,
                _ => f32::from_le_bytes(bytes.try_into().ok()?),
            });
        }
    }
    Some(out)
}

/// Reads an integer `SCALAR` index accessor natively (`u8`/`u16`/`u32`) without `f32` precision loss.
fn read_accessor_u32(doc: &Value, bin: &[u8], accessor: &Value) -> Option<Vec<u32>> {
    let accessor = &doc["accessors"][accessor.as_u64()? as usize];
    if accessor["type"].as_str()? != "SCALAR" {
        return None;
    }
    let view = &doc["bufferViews"][accessor["bufferView"].as_u64()? as usize];
    let kind = accessor["componentType"].as_u64()?;
    let size = match kind {
        5121 => 1,
        5123 => 2,
        5125 => 4,
        _ => return None,
    };
    let count = accessor["count"].as_u64()? as usize;
    let start = view["byteOffset"].as_u64().unwrap_or(0) as usize
        + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"].as_u64().map_or(size, |s| s as usize);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = start + i * stride;
        let bytes = bin.get(at..at + size)?;
        out.push(match kind {
            5121 => u32::from(bytes[0]),
            5123 => u32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
            5125 => u32::from_le_bytes(bytes.try_into().ok()?),
            _ => return None,
        });
    }
    Some(out)
}

/// Match Studio's loadWardrobePiece. Several curly hair pieces have UVs and
/// a single painted material but omit the binding on every primitive.
fn material_index(doc: &Value, primitive: &Value) -> Option<u64> {
    primitive["material"].as_u64().or_else(|| {
        let [material] = doc["materials"].as_array()?.as_slice() else {
            return None;
        };
        let unbound = doc["meshes"].as_array()?.iter().all(|mesh| {
            mesh["primitives"]
                .as_array()
                .is_some_and(|parts| parts.iter().all(|p| p.get("material").is_none()))
        });
        (unbound
            && primitive["attributes"]["TEXCOORD_0"].is_u64()
            && material["pbrMetallicRoughness"]["baseColorTexture"]["index"].is_u64())
        .then_some(0)
    })
}

fn read_material(doc: &Value, bin: &[u8], index: Option<u64>) -> PieceMaterial {
    let material = index.map_or(&Value::Null, |m| &doc["materials"][m as usize]);
    let pbr = &material["pbrMetallicRoughness"];
    let factor = |value: &Value, default: f32| value.as_f64().map_or(default, |v| v as f32);
    let base_color = pbr["baseColorFactor"]
        .as_array()
        .filter(|c| c.len() == 4)
        .map_or([1.0; 4], |c| std::array::from_fn(|i| factor(&c[i], 1.0)));
    let texture = pbr["baseColorTexture"]["index"].as_u64().and_then(|t| {
        let texture = &doc["textures"][t as usize];
        let source = texture["extensions"]["EXT_texture_webp"]["source"]
            .as_u64()
            .or_else(|| texture["source"].as_u64())?;
        let image = &doc["images"][source as usize];
        let view = &doc["bufferViews"][image["bufferView"].as_u64()? as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = view["byteLength"].as_u64()? as usize;
        let nearest = texture["sampler"]
            .as_u64()
            .is_some_and(|s| doc["samplers"][s as usize]["magFilter"].as_u64() == Some(9728));
        Some(PieceTexture {
            bytes: bin.get(start..start + length)?.to_vec(),
            mime_type: image["mimeType"].as_str().unwrap_or("image/png").to_owned(),
            nearest,
        })
    });
    PieceMaterial {
        base_color,
        metallic: factor(&pbr["metallicFactor"], 1.0),
        roughness: factor(&pbr["roughnessFactor"], 1.0),
        double_sided: material["doubleSided"].as_bool().unwrap_or(false),
        texture,
    }
}

#[test]
fn only_infer_unambiguous_textured_wardrobe_materials() {
    let p = serde_json::json!({"attributes":{"TEXCOORD_0":2}});
    let textured = serde_json::json!({"pbrMetallicRoughness":{"baseColorTexture":{"index":1}}});
    let mut doc = serde_json::json!({"materials":[textured],"meshes":[{"primitives":[p]}]});
    assert_eq!(material_index(&doc, &p), Some(0));
    assert_eq!(
        material_index(&doc, &serde_json::json!({"attributes":{}})),
        None
    );
    doc["meshes"][0]["primitives"][0]["material"] = 0.into();
    assert_eq!(material_index(&doc, &p), None);
    doc["materials"] = serde_json::json!([textured, textured]);
    assert_eq!(
        material_index(&doc, &serde_json::json!({"material":1})),
        Some(1)
    );
}
