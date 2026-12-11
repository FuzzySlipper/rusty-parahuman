//! Runtime canonical garment shell refitting, rigid-by-default baking,
//! bracer sleeve tucking, waist-band measurement, and opt-in soft-body
//! geometry extraction (Den #11512).
//!
//! Every garment template in `packs/garments.aspack` carries full Mixamo-22
//! skin weights so crowds, `Low` LODs, and products that do not wire cloth
//! simulation receive fully clothed skinned characters by default.
//! Cloth-capable templates (`soft_capable: true`) additionally carry per-vertex
//! `pin_weights` and `pin_joints`; when a caller opts a slot into soft-body
//! simulation (`recipe.soft_slots`), that garment is omitted from the baked
//! rigid list and emitted in [`FittedGarments::soft`] with rest geometry and
//! joint-local attachment offsets for Rusty Engine's `SoftBodies`.

use crate::aspack::{GarmentLodMesh, GarmentTemplate, GarmentsPack, MeshPack};
use crate::bone_map::QuantizedSkinning;
use crate::catalogs::{GarmentTextureEntry, GarmentsIndex};
use crate::face_compose::parse_hex_rgb;
use crate::morph::compute_smooth_normals;
use crate::recipe::{CharacterRecipe, Lod};
use crate::wardrobe::{cut_below, tuck_inside_bracers, BeltFitInfo, BracerFitInfo};

/// Per-vertex region flag: left forearm sleeve (tucked inside left bracer).
pub const FLAG_SLEEVE_L: u8 = 1 << 0;
/// Per-vertex region flag: right forearm sleeve (tucked inside right bracer).
pub const FLAG_SLEEVE_R: u8 = 1 << 1;
/// Per-vertex region flag: waist-band surface (feeds belt fitting over garments/cuirass).
pub const FLAG_WAIST_BAND: u8 = 1 << 2;
/// Per-vertex region flag: outer shell of a solidified garment (e.g. plate cuirass).
pub const FLAG_OUTER_SHELL: u8 = 1 << 3;

/// One garment shell refitted to a morphed body and skinned to Mixamo-22 joints
/// (rigid/skinned baking — the default for every slot).
#[derive(Debug, Clone)]
pub struct FittedGarment {
    /// Template ID in `garments.aspack` (e.g. `"tunic"`, `"tunic:v-neck"`, `"cloak:short"`).
    pub id: String,
    /// Base garment kind matching `garments/index.json` (`"tunic"`, `"trousers"`, `"cuirass"`, `"cloak"`).
    pub garment: String,
    /// Outfit slot (`"bottom"`, `"top"`, `"armor"`, `"cloak"`).
    pub slot: String,
    /// Catalog texture ID, when textured from `garments/index.json`.
    pub texture_id: Option<String>,
    /// Bundle-relative texture path under `garments/` (e.g. `"tunic/amiga-teal-vneck.png"`).
    pub texture_file: Option<String>,
    /// Nearest-neighbor texture sampling (Amiga/pixel garments).
    pub nearest: bool,
    /// sRGB fallback color when untextured (white `[255, 255, 255]` when textured).
    pub color_srgb: [u8; 3],
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
    pub joints_4: Vec<[u16; 4]>,
    pub weights_4: Vec<[f32; 4]>,
    pub flags: Vec<u8>,
    pub soft_capable: bool,
}

/// One pinned vertex attachment on an opted-in soft-body garment, ready for
/// Rusty Engine `SoftBodies` (`SetSoftBodyJointAttachments`).
#[derive(Debug, Clone)]
pub struct SoftJointAttachment {
    /// Vertex index into [`SoftGarmentMesh::positions`].
    pub vertex: u32,
    /// Mixamo joint index in the body's rig.
    pub joint: u16,
    /// Mixamo joint name (e.g. `"mixamorig:Spine2"`).
    pub joint_id: String,
    /// Pin strength in `(0.0, 1.0]`.
    pub pin_weight: f32,
    /// Vertex rest position expressed in `joint`'s local frame (updated by
    /// [`crate::rest::FittedRig::repose_garments`]).
    pub joint_offset: [f32; 3],
}

/// One cloth-capable garment extracted for soft-body simulation instead of
/// rigid baking (only emitted when explicitly opted into `soft_slots`).
#[derive(Debug, Clone)]
pub struct SoftGarmentMesh {
    pub id: String,
    pub garment: String,
    pub slot: String,
    pub texture_id: Option<String>,
    pub texture_file: Option<String>,
    pub nearest: bool,
    pub color_srgb: [u8; 3],
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
    /// Per-vertex pin weight (`0.0` = free cloth, `1.0` = rigidly pinned to joint).
    pub pin_weights: Vec<f32>,
    /// Per-vertex primary Mixamo anchor joint index.
    pub pin_joints: Vec<u16>,
    /// Pinned vertices (`pin_weight > 0.01`) with joint-local attachment offsets.
    pub attachments: Vec<SoftJointAttachment>,
}

/// All garments fitted for one character: rigid-baked shells by default,
/// optional soft-slot meshes for opted-in cloth-capable slots, and the
/// combined waist-band surface for belt fitting.
#[derive(Debug, Clone, Default)]
pub struct FittedGarments {
    pub rigid: Vec<FittedGarment>,
    pub soft: Vec<SoftGarmentMesh>,
    /// Flattened `[x, y, z, ...]` waist-band surface vertices from fitted
    /// bottom/top/cuirass shells so belts wrap outside garments & armor.
    pub waist_surface: Vec<f32>,
}

/// Refit all garments named by `recipe` (via `garment_textures` and/or
/// `params["outfit.*"]`) onto the morphed body `skin_positions`.
///
/// Every garment defaults to rigid-baked Mixamo skinning in
/// [`FittedGarments::rigid`]. Any slot (or garment id/kind) present in
/// `soft_slots` whose template has `soft_capable == true` is omitted from
/// `rigid` and emitted in [`FittedGarments::soft`] with pin weights and
/// joint-local attachment offsets.
#[allow(clippy::too_many_arguments)]
pub fn fit_garments(
    pack: &GarmentsPack,
    catalog: &GarmentsIndex,
    mesh: &MeshPack,
    skin_positions: &[f32],
    skinning: &QuantizedSkinning,
    recipe: &CharacterRecipe,
    lod: Lod,
    soft_slots: &[String],
) -> FittedGarments {
    let mut out = FittedGarments::default();
    if pack.garments.is_empty() || pack.bind_k == 0 {
        return out;
    }

    // Precompute morphed skin vertex normals once if any garment needs clearance.
    let skin_indices: Vec<u32> = mesh.skin_tri.iter().map(|&i| u32::from(i)).collect();
    let skin_normals = compute_smooth_normals(skin_positions, &skin_indices);
    // Tracks the maximum outward offset of already-fitted inner layers
    // (`bottom`, `top`, `armor`) along each skin vertex's normal so outer
    // `cloak` shells clear cuirasses and tunics on the shoulders and upper back
    // without distorting the free-hanging lower skirt.
    let mut layer_height = vec![0.0f32; skin_positions.len() / 3];

    // Process in canonical layering order: bottom -> top -> armor -> cloak.
    for slot in ["bottom", "top", "armor", "cloak"] {
        let Some((template, tex_entry, color_srgb)) =
            resolve_slot_garment(pack, catalog, recipe, slot)
        else {
            continue;
        };

        let lod_mesh = match lod {
            Lod::Low => &template.low,
            Lod::Medium => &template.medium,
        };
        let (positions, normals) = refit_shell_positions(
            lod_mesh,
            pack.bind_k,
            template.skin_clearance,
            template.solidified,
            slot,
            skin_positions,
            &skin_normals,
            if slot == "cloak" {
                Some(&layer_height)
            } else {
                None
            },
        );

        if slot != "cloak" {
            record_layer_height(
                lod_mesh,
                pack.bind_k,
                &positions,
                skin_positions,
                &skin_normals,
                &mut layer_height,
            );
        }

        // Collect waist-band vertices from non-cloak garments for belt fitting.
        if template.slot != "cloak" {
            for (v, &flag) in lod_mesh.flags.iter().enumerate() {
                if (flag & FLAG_WAIST_BAND) != 0 {
                    let o = v * 3;
                    if o + 2 < positions.len() {
                        out.waist_surface.extend_from_slice(&positions[o..o + 3]);
                    }
                }
            }
        }

        let indices: Vec<u32> = lod_mesh.tri.iter().map(|&i| u32::from(i)).collect();
        let texture_id = tex_entry.map(|e| e.id.clone());
        let texture_file = tex_entry.map(|e| e.file.clone());
        let nearest = tex_entry.map_or(recipe.face_layers.nearest, |e| e.pixelated);
        let eff_color = if tex_entry.is_some() {
            [255, 255, 255]
        } else {
            color_srgb
        };

        let wants_soft = template.soft_capable
            && soft_slots.iter().any(|s| {
                s.eq_ignore_ascii_case(slot)
                    || s.eq_ignore_ascii_case(&template.garment)
                    || s.eq_ignore_ascii_case(&template.id)
            });

        if wants_soft {
            let pin_weights = lod_mesh
                .pin_weights
                .clone()
                .unwrap_or_else(|| vec![1.0; lod_mesh.verts]);
            let pin_joints: Vec<u16> = lod_mesh
                .pin_joints
                .as_ref()
                .map(|pj| pj.iter().map(|&j| u16::from(j)).collect())
                .unwrap_or_else(|| {
                    lod_mesh
                        .joints
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|j| u16::from(j[0]))
                        .collect()
                });
            let mut attachments = Vec::new();
            for v in 0..lod_mesh.verts {
                let pw = pin_weights.get(v).copied().unwrap_or(0.0);
                if pw <= 0.01 {
                    continue;
                }
                let j = pin_joints
                    .get(v)
                    .copied()
                    .unwrap_or(0)
                    .min(skinning.joint_ids.len().saturating_sub(1) as u16);
                let j_rest = skinning
                    .joint_rest_positions
                    .get(usize::from(j))
                    .copied()
                    .unwrap_or([0.0; 3]);
                let o = v * 3;
                attachments.push(SoftJointAttachment {
                    vertex: v as u32,
                    joint: j,
                    joint_id: skinning
                        .joint_ids
                        .get(usize::from(j))
                        .cloned()
                        .unwrap_or_default(),
                    pin_weight: pw,
                    joint_offset: [
                        positions[o] - j_rest[0],
                        positions[o + 1] - j_rest[1],
                        positions[o + 2] - j_rest[2],
                    ],
                });
            }
            out.soft.push(SoftGarmentMesh {
                id: template.id.clone(),
                garment: template.garment.clone(),
                slot: template.slot.clone(),
                texture_id,
                texture_file,
                nearest,
                color_srgb: eff_color,
                positions,
                normals,
                uvs: lod_mesh.uv.clone(),
                indices,
                pin_weights,
                pin_joints,
                attachments,
            });
        } else {
            let mut joints_4: Vec<[u16; 4]> = lod_mesh
                .joints
                .as_chunks::<4>()
                .0
                .iter()
                .map(|j| {
                    [
                        u16::from(j[0]),
                        u16::from(j[1]),
                        u16::from(j[2]),
                        u16::from(j[3]),
                    ]
                })
                .collect();
            let mut weights_4: Vec<[f32; 4]> = lod_mesh
                .weights
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| [w[0], w[1], w[2], w[3]])
                .collect();
            // Rigid cloaks must never skin to arm/shoulder/leg joints: lifting
            // arms from A-pose to T-pose (or swinging them in walk clips)
            // otherwise drags the cloak sides outward like wings. Keep only
            // spine/torso joints (`Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`).
            if slot == "cloak" {
                restrict_to_torso_joints(&mut joints_4, &mut weights_4, &skinning.joint_ids);
            }
            out.rigid.push(FittedGarment {
                id: template.id.clone(),
                garment: template.garment.clone(),
                slot: template.slot.clone(),
                texture_id,
                texture_file,
                nearest,
                color_srgb: eff_color,
                positions,
                normals,
                uvs: lod_mesh.uv.clone(),
                indices,
                joints_4,
                weights_4,
                flags: lod_mesh.flags.clone(),
                soft_capable: template.soft_capable,
            });
        }
    }

    out
}

/// Tuck forearm sleeve vertices of fitted top garments smoothly inside
/// equipped forearm bracers, matching Asset Studio's `tuck_inside_bracers`.
pub fn tuck_garment_sleeves(garments: &mut FittedGarments, bracer: &BracerFitInfo, height: f32) {
    for garment in &mut garments.rigid {
        if garment.slot != "top" {
            continue;
        }
        let sleeve_verts: Vec<usize> = garment
            .flags
            .iter()
            .enumerate()
            .filter_map(|(v, &f)| ((f & (FLAG_SLEEVE_L | FLAG_SLEEVE_R)) != 0).then_some(v))
            .collect();
        if sleeve_verts.is_empty() {
            continue;
        }
        let mut sub_pos = Vec::with_capacity(sleeve_verts.len() * 3);
        for &v in &sleeve_verts {
            let o = v * 3;
            sub_pos.extend_from_slice(&garment.positions[o..o + 3]);
        }
        tuck_inside_bracers(&mut sub_pos, bracer, height);
        for (i, &v) in sleeve_verts.iter().enumerate() {
            let o = v * 3;
            garment.positions[o..o + 3].copy_from_slice(&sub_pos[i * 3..i * 3 + 3]);
        }
        garment.normals = compute_smooth_normals(&garment.positions, &garment.indices);
    }
}

/// Smoothly cinches cloth garment (`top`/`bottom`) waist vertices inside a
/// fitted belt's inner elliptical ring so belts sit snugly on the garment with
/// zero cloth folds poking through the strap or buckle. Rigid armor (`cuirass`)
/// and `cloak` shells are left untouched.
pub fn tuck_garment_waist_under_belt(
    garments: &mut FittedGarments,
    belt: &BeltFitInfo,
    height: f32,
) {
    let hs = height / 1.68;
    let pad_below = 0.006 * hs;
    let pad_above = 0.024 * hs;
    let y0 = belt.y_min - pad_below;
    let y1 = belt.y_max + pad_above;
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    for garment in &mut garments.rigid {
        if garment.slot != "top" && garment.slot != "bottom" {
            continue;
        }
        let mut changed = false;
        for p in garment.positions.as_chunks_mut::<3>().0 {
            let y = p[1];
            if y < y0 || y > y1 {
                continue;
            }
            let wy = if y < belt.y_min {
                smoothstep(y0, belt.y_min, y)
            } else if y > belt.y_max {
                1.0 - smoothstep(belt.y_max, y1, y)
            } else {
                1.0
            };
            if wy <= 1e-4 {
                continue;
            }
            let dx = p[0] - belt.center_x;
            let dz = p[2] - belt.center_z;
            let r = (dx / belt.inner_rx).hypot(dz / belt.inner_rz);
            if r > 1.0 {
                let scale = 1.0 + (1.0 / r - 1.0) * wy;
                p[0] = belt.center_x + dx * scale;
                p[2] = belt.center_z + dz * scale;
                changed = true;
            }
        }
        if changed {
            garment.normals = compute_smooth_normals(&garment.positions, &garment.indices);
        }
    }
}

/// Trim lower trouser/breeches triangles below `cut_y` when boots are equipped
/// so pant legs tuck cleanly inside boot shafts without poke-through.
pub fn cut_trousers_under_boots(garments: &mut FittedGarments, cut_y: f32) {
    let trim_y = cut_y - 0.02;
    for garment in &mut garments.rigid {
        if garment.slot == "bottom" && garment.garment == "trousers" {
            cut_below(&mut garment.indices, &garment.positions, trim_y);
        }
    }
}

fn resolve_slot_garment<'a>(
    pack: &'a GarmentsPack,
    catalog: &'a GarmentsIndex,
    recipe: &CharacterRecipe,
    slot: &str,
) -> Option<(
    &'a GarmentTemplate,
    Option<&'a GarmentTextureEntry>,
    [u8; 3],
)> {
    let tex_entry = recipe
        .garment_textures
        .get(slot)
        .filter(|id| !id.is_empty())
        .and_then(|id| {
            catalog
                .textures
                .iter()
                .find(|t| t.id == *id && t.slot == slot)
                .or_else(|| catalog.textures.iter().find(|t| t.id == *id))
        });

    let param_key = match slot {
        "top" => "outfit.top",
        "bottom" => "outfit.bottom",
        "armor" => "outfit.armor",
        "cloak" => "outfit.cloak",
        _ => return None,
    };
    let color_key = match slot {
        "top" => "outfit.topColor",
        "bottom" => "outfit.bottomColor",
        "armor" => "outfit.armorColor",
        "cloak" => "outfit.cloakColor",
        _ => "",
    };
    let default_color = match slot {
        "top" => [70, 86, 106],
        "bottom" => [51, 65, 79],
        "armor" => [154, 163, 175],
        "cloak" => [99, 41, 41],
        _ => [180, 180, 180],
    };
    let color_srgb = parse_hex_rgb(recipe.param_str(color_key, ""), default_color);

    let param_val = recipe.param_str(param_key, "none").trim();
    let mut garment_kind = if let Some(entry) = tex_entry {
        entry.garment.as_str()
    } else if !param_val.is_empty() && param_val != "none" {
        match (slot, param_val) {
            ("armor", "plate") => "cuirass",
            ("cloak", "long" | "short" | "tabard") => "cloak",
            ("bottom", "jeans") => "trousers",
            _ => param_val,
        }
    } else {
        return None;
    };

    // Map explicit breeches style when requested in outfit.bottom
    if slot == "bottom" && param_val == "breeches" {
        garment_kind = "breeches";
    } else if slot == "bottom"
        && tex_entry.is_some_and(|e| e.tags.iter().any(|t| t == "breeches"))
        && param_val == "none"
    {
        // Keep `trousers` UV layout because procedural-post-drape breeches textures
        // share the trousers pattern layout unless breeches was explicitly requested.
    }

    let variant = match slot {
        "top" => {
            let explicit = recipe.param_str("outfit.neckline", "").trim();
            if !explicit.is_empty() && explicit != "crew" {
                explicit
            } else if let Some(entry) = tex_entry {
                if entry.tags.iter().any(|t| t == "v-neck") {
                    "v-neck"
                } else if entry.tags.iter().any(|t| t == "mandarin") {
                    "mandarin"
                } else {
                    "crew"
                }
            } else {
                "crew"
            }
        }
        "cloak" => match param_val {
            "short" => "short",
            "tabard" => "tabard",
            _ => "long",
        },
        _ => "default",
    };

    let template = pack.resolve(garment_kind, variant)?;
    Some((template, tex_entry, color_srgb))
}

/// Strips non-torso joint influences from rigid cloak skinning so arm rest
/// re-posing (A-pose -> T-pose) and arm swing never drag cloak sides outward.
fn restrict_to_torso_joints(
    joints_4: &mut [[u16; 4]],
    weights_4: &mut [[f32; 4]],
    joint_ids: &[String],
) {
    let is_torso = |j: u16| -> bool {
        joint_ids.get(usize::from(j)).is_some_and(|id| {
            matches!(
                id.as_str(),
                "mixamorig:Hips"
                    | "mixamorig:Spine"
                    | "mixamorig:Spine1"
                    | "mixamorig:Spine2"
                    | "mixamorig:Neck"
            )
        })
    };
    let fallback = joint_ids
        .iter()
        .position(|id| id == "mixamorig:Spine2")
        .or_else(|| joint_ids.iter().position(|id| id == "mixamorig:Spine1"))
        .unwrap_or(0) as u16;
    for (js, ws) in joints_4.iter_mut().zip(weights_4.iter_mut()) {
        let mut sum = 0.0f32;
        for k in 0..4 {
            if ws[k] > 0.0 && is_torso(js[k]) {
                sum += ws[k];
            } else {
                js[k] = 0;
                ws[k] = 0.0;
            }
        }
        if sum > 1e-6 {
            for w in ws.iter_mut() {
                *w /= sum;
            }
        } else {
            *js = [fallback, 0, 0, 0];
            *ws = [1.0, 0.0, 0.0, 0.0];
        }
    }
}

/// Records each fitted inner garment vertex's outward height along the nearest
/// skin normal into `layer_height` for its bound skin vertices so outer cloaks
/// clear plate armor and tops over the shoulders, chest, and upper back.
fn record_layer_height(
    lod_mesh: &GarmentLodMesh,
    bind_k: usize,
    positions: &[f32],
    skin_positions: &[f32],
    skin_normals: &[f32],
    layer_height: &mut [f32],
) {
    let nv = lod_mesh.verts;
    for v in 0..nv {
        let base_k = v * bind_k;
        let s0_idx = usize::from(lod_mesh.src_v[base_k]);
        let s0 = s0_idx * 3;
        let o = v * 3;
        if o + 2 >= positions.len()
            || s0 + 2 >= skin_positions.len()
            || s0 + 2 >= skin_normals.len()
        {
            continue;
        }
        let rx = positions[o] - skin_positions[s0];
        let ry = positions[o + 1] - skin_positions[s0 + 1];
        let rz = positions[o + 2] - skin_positions[s0 + 2];
        // Ignore flaring hems far from the torso so they never inflate cloak offset.
        if rx * rx + ry * ry + rz * rz > 0.055 * 0.055 {
            continue;
        }
        let sd = (rx * skin_normals[s0] + ry * skin_normals[s0 + 1] + rz * skin_normals[s0 + 2])
            .clamp(0.0, 0.042);
        if sd <= 0.0 {
            continue;
        }
        for j in 0..bind_k {
            let sv = usize::from(lod_mesh.src_v[base_k + j]);
            if sv < layer_height.len() {
                layer_height[sv] = layer_height[sv].max(sd);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn refit_shell_positions(
    lod_mesh: &GarmentLodMesh,
    bind_k: usize,
    skin_clearance: bool,
    solidified: bool,
    slot: &str,
    skin_positions: &[f32],
    skin_normals: &[f32],
    under_layer_height: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let nv = lod_mesh.verts;
    let mut positions = vec![0.0f32; nv * 3];

    for v in 0..nv {
        let base_k = v * bind_k;
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut sz = 0.0f32;
        for j in 0..bind_k {
            let sv = usize::from(lod_mesh.src_v[base_k + j]) * 3;
            let wt = lod_mesh.src_w[base_k + j];
            if sv + 2 < skin_positions.len() {
                sx += skin_positions[sv] * wt;
                sy += skin_positions[sv + 1] * wt;
                sz += skin_positions[sv + 2] * wt;
            }
        }
        let o = v * 3;
        let mut px = lod_mesh.offset[o] + sx;
        let mut py = lod_mesh.offset[o + 1] + sy;
        let mut pz = lod_mesh.offset[o + 2] + sz;

        if skin_clearance {
            // Layer-ordered skin clearance: solidified plate armor keeps outer
            // >= 5.8 mm and inner >= 2.2 mm; tops sit slightly outside bottoms
            // (`8.5 mm` vs `4.5 mm`) so trouser waistbands never poke through
            // tunics/shirts under morph variations.
            let is_outer = (lod_mesh.flags.get(v).copied().unwrap_or(FLAG_OUTER_SHELL)
                & FLAG_OUTER_SHELL)
                != 0;
            let min_clear = if solidified {
                if is_outer {
                    0.0058
                } else {
                    0.0022
                }
            } else if slot == "top" {
                0.0085
            } else {
                0.0045
            };
            let s0 = usize::from(lod_mesh.src_v[base_k]) * 3;
            if s0 + 2 < skin_positions.len() && s0 + 2 < skin_normals.len() {
                let rx = px - skin_positions[s0];
                let ry = py - skin_positions[s0 + 1];
                let rz = pz - skin_positions[s0 + 2];
                if rx * rx + ry * ry + rz * rz < 0.028 * 0.028 {
                    let nx = skin_normals[s0];
                    let ny = skin_normals[s0 + 1];
                    let nz = skin_normals[s0 + 2];
                    let sd = rx * nx + ry * ny + rz * nz;
                    if sd < min_clear {
                        let push = min_clear - sd;
                        px += nx * push;
                        py += ny * push;
                        pz += nz * push;
                    }
                }
            }
        } else if let Some(layer_h) = under_layer_height {
            // Cloaks drape directly over shoulders/back (or chest for tabards);
            // lift vertices that sit close to the torso cleanly outside any
            // underlying tunic or plate cuirass while leaving free-hanging skirts
            // untouched.
            let s0 = usize::from(lod_mesh.src_v[base_k]) * 3;
            if s0 + 2 < skin_positions.len() && s0 + 2 < skin_normals.len() {
                let rx = px - skin_positions[s0];
                let ry = py - skin_positions[s0 + 1];
                let rz = pz - skin_positions[s0 + 2];
                let r2 = rx * rx + ry * ry + rz * rz;
                if r2 < 0.085 * 0.085 {
                    let mut under = 0.0f32;
                    for j in 0..bind_k {
                        let sv = usize::from(lod_mesh.src_v[base_k + j]);
                        if sv < layer_h.len() {
                            under = under.max(layer_h[sv]);
                        }
                    }
                    let min_clear = if under > 0.0 { under + 0.010 } else { 0.005 };
                    let nx = skin_normals[s0];
                    let ny = skin_normals[s0 + 1];
                    let nz = skin_normals[s0 + 2];
                    let sd = rx * nx + ry * ny + rz * nz;
                    if sd < min_clear {
                        let push = min_clear - sd;
                        px += nx * push;
                        py += ny * push;
                        pz += nz * push;
                    }
                }
            }
        }

        positions[o] = px;
        positions[o + 1] = py;
        positions[o + 2] = pz;
    }

    let indices: Vec<u32> = lod_mesh.tri.iter().map(|&i| u32::from(i)).collect();
    let normals = compute_smooth_normals(&positions, &indices);
    (positions, normals)
}
