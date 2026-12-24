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
use crate::catalogs::{GarmentTextureEntry, GarmentUvBounds, GarmentsIndex};
use crate::face_compose::{parse_hex_rgb, parse_hex_rgb_opt};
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
    /// Optional shadow-preserving sRGB dye tint applied to `"tintable": true`
    /// garment textures (`garmentTints[slot]` -> `outfit.<slot>Color` -> `defaultTint`).
    pub tint_srgb: Option<[u8; 3]>,
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
    pub joints_4: Vec<[u16; 4]>,
    pub weights_4: Vec<[f32; 4]>,
    pub flags: Vec<u8>,
    pub soft_capable: bool,
    /// How far each vertex is held to the pose (1 held, 0 loose), when the
    /// recipe names the garment in `solved_slots`.
    pub held: Option<Vec<f32>>,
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
    /// Optional shadow-preserving sRGB dye tint applied to `"tintable": true`
    /// garment textures (`garmentTints[slot]` -> `outfit.<slot>Color` -> `defaultTint`).
    pub tint_srgb: Option<[u8; 3]>,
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
    fit_garments_with_skin_cage(
        pack,
        catalog,
        mesh,
        skin_positions,
        skinning,
        recipe,
        lod,
        soft_slots,
        None,
        false,
    )
}

/// Like [`fit_garments`], additionally transferring garment skinning weights
/// from `skin_cage_weights` (`(joints_4, weights_4)` indexed by `skin_vert`)
/// via each template's `src_v`/`src_w` bindings when `Some`. Used for
/// [`crate::BoneProfile::FirstPerson`] so long sleeves follow `lowerarm_twist_01/02`
/// and every garment targets the active 57-joint MPFB2 skeleton.
#[allow(clippy::too_many_arguments)]
pub(crate) type SkinCageWeights<'a> = (&'a [[u16; 4]], &'a [[f32; 4]]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_garments_with_skin_cage(
    pack: &GarmentsPack,
    catalog: &GarmentsIndex,
    mesh: &MeshPack,
    skin_positions: &[f32],
    skinning: &QuantizedSkinning,
    recipe: &CharacterRecipe,
    lod: Lod,
    soft_slots: &[String],
    skin_cage_weights: Option<SkinCageWeights<'_>>,
    fitted_cut: bool,
) -> FittedGarments {
    let mut out = FittedGarments::default();
    if pack.garments.is_empty() || pack.bind_k == 0 {
        return out;
    }

    // Precompute morphed skin vertex normals and body height once.
    let skin_indices: Vec<u32> = mesh.skin_tri.iter().map(|&i| u32::from(i)).collect();
    let skin_normals = compute_smooth_normals(skin_positions, &skin_indices);
    let mut skin_y_min = f32::INFINITY;
    let mut skin_y_max = f32::NEG_INFINITY;
    for p in skin_positions.as_chunks::<3>().0 {
        skin_y_min = skin_y_min.min(p[1]);
        skin_y_max = skin_y_max.max(p[1]);
    }
    let body_h = if skin_y_max > skin_y_min {
        skin_y_max - skin_y_min
    } else {
        1.68
    };
    let waist_band_lo = skin_y_min + 0.46 * body_h;
    let waist_band_hi = skin_y_min + 0.72 * body_h;

    // Process in canonical layering order: bottom -> top -> armor (+ greaves) -> cloak.
    for slot in ["bottom", "top", "armor", "cloak"] {
        let mut resolved = Vec::new();
        if let Some(primary) = resolve_slot_garment(pack, catalog, recipe, slot) {
            resolved.push(primary);
        }
        if slot == "armor" && recipe.param_str("outfit.armor", "none").trim() == "plate" {
            if let Some(greaves) = resolve_plate_greaves(pack, catalog, recipe) {
                resolved.push(greaves);
            }
        }

        for (template, tex_entry, color_srgb) in resolved {
            let lod_mesh = match lod {
                Lod::Low => &template.low,
                Lod::Medium => &template.medium,
            };
            let (mut positions, mut normals) = refit_shell_positions(
                lod_mesh,
                pack.bind_k,
                template.skin_clearance && !fitted_cut,
                template.solidified,
                slot,
                skin_positions,
                &skin_normals,
            );
            let mut indices: Vec<u32> = lod_mesh.tri.iter().map(|&i| u32::from(i)).collect();
            if slot == "bottom"
                && template.garment == "skirt"
                && (template.hem == "long"
                    || template.variant == "long"
                    || template.id == "skirt:long")
                && flare_long_skirt_hem(&mut positions)
            {
                normals = compute_smooth_normals(&positions, &indices);
            }
            if !fitted_cut && slot == "top" {
                let has_skirt = out
                    .rigid
                    .iter()
                    .any(|g| g.slot == "bottom" && g.garment == "skirt");
                if template.garment == "shirt" && has_skirt {
                    if tuck_shirt_into_skirt(
                        &mut positions,
                        &mut indices,
                        &lod_mesh.flags,
                        &out.rigid,
                        skin_positions,
                        body_h,
                    ) {
                        normals = compute_smooth_normals(&positions, &indices);
                    }
                } else if clear_top_over_skirt(&mut positions, &normals, &indices, &out.rigid, lod)
                {
                    normals = compute_smooth_normals(&positions, &indices);
                }
            }
            if slot == "armor"
                && clear_armor_over_inner_garments(
                    &template.garment,
                    template.solidified,
                    &mut positions,
                    &normals,
                    &indices,
                    &lod_mesh.flags,
                    &out.rigid,
                    &skinning.joint_ids,
                    lod,
                )
            {
                normals = compute_smooth_normals(&positions, &indices);
            }
            if (!fitted_cut || template.garment == "apron")
                && slot == "cloak"
                && clear_cloak_over_inner_garments(
                    &template.garment,
                    &mut positions,
                    &normals,
                    &indices,
                    &out.rigid,
                    &skinning.joint_ids,
                    lod,
                )
            {
                normals = compute_smooth_normals(&positions, &indices);
            }

            // Collect waist-band vertices from non-cloak torso/armor garments for
            // belt fitting, covering the full natural-waist range (0.46..0.72*H)
            // in addition to FLAG_WAIST_BAND while excluding forearm sleeves.
            if (template.slot != "cloak"
                || (fitted_cut && matches!(template.garment.as_str(), "apron" | "waistcoat")))
                && template.garment != "greaves"
            {
                for (v, &flag) in lod_mesh.flags.iter().enumerate() {
                    if (flag & (FLAG_SLEEVE_L | FLAG_SLEEVE_R)) != 0 {
                        continue;
                    }
                    let o = v * 3;
                    let y = positions[o + 1];
                    if (flag & FLAG_WAIST_BAND) != 0 || (y >= waist_band_lo && y <= waist_band_hi) {
                        out.waist_surface.extend_from_slice(&positions[o..o + 3]);
                    }
                }
            }

            let uvs = resolve_garment_uvs(template, lod_mesh, tex_entry);

            let texture_id = tex_entry.map(|e| e.id.clone());
            let texture_file = tex_entry.map(|e| e.file.clone());
            let nearest = tex_entry.map_or(recipe.face_layers.nearest, |e| e.pixelated);
            let eff_color = if tex_entry.is_some() {
                [255, 255, 255]
            } else {
                color_srgb
            };
            // Resolve runtime shadow-preserving dye tint for `"tintable": true`
            // garment textures, matching Asset Studio `parahuman-editor.ts`:
            // `garmentTints[slot]` -> `outfit.<slot>Color` -> `entry.defaultTint`.
            let tint_srgb = tex_entry
                .filter(|e| e.tintable)
                .and_then(|entry| resolve_garment_tint(recipe, slot, entry));

            let named = |slots: &[String]| {
                template.soft_capable
                    && slots.iter().any(|s| {
                        s.eq_ignore_ascii_case(slot)
                            || s.eq_ignore_ascii_case(&template.garment)
                            || s.eq_ignore_ascii_case(&template.id)
                    })
            };
            let wants_soft = named(soft_slots);

            if wants_soft {
                let pin_weights = lod_mesh
                    .pin_weights
                    .clone()
                    .unwrap_or_else(|| vec![1.0; lod_mesh.verts]);
                let pin_joints: Vec<u16> = if let Some((sc_j, sc_w)) = skin_cage_weights {
                    let (tj, _) = transfer_skin_cage_weights(
                        lod_mesh,
                        pack.bind_k,
                        sc_j,
                        sc_w,
                        skinning.joint_ids.len(),
                    );
                    tj.into_iter().map(|j| j[0]).collect()
                } else {
                    lod_mesh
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
                        })
                };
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
                    tint_srgb,
                    positions,
                    normals,
                    uvs,
                    indices,
                    pin_weights,
                    pin_joints,
                    attachments,
                });
            } else {
                let (mut joints_4, mut weights_4) = if let Some((sc_j, sc_w)) = skin_cage_weights {
                    transfer_skin_cage_weights(
                        lod_mesh,
                        pack.bind_k,
                        sc_j,
                        sc_w,
                        skinning.joint_ids.len(),
                    )
                } else {
                    let j4: Vec<[u16; 4]> = lod_mesh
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
                    let w4: Vec<[f32; 4]> = lod_mesh
                        .weights
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| [w[0], w[1], w[2], w[3]])
                        .collect();
                    (j4, w4)
                };
                // Flowing cape/tabard/apron cloaks (`cloak`, `cloak:short`,
                // `cloak:tabard`, `cloak:apron`) must never skin to arm/shoulder/leg
                // joints: lifting arms from A-pose to T-pose (or swinging them in walk
                // clips) otherwise drags the sides outward like wings. Fitted coats
                // (`cloak:coat`), waistcoats (`cloak:waistcoat`), and shoulder-draping
                // ponchos (`cloak:poncho`) keep their packed upper-body/deltoid weights
                // so coat sleeves, waistcoat shoulder straps, and poncho shoulder caps
                // follow the upper arms cleanly in T-pose and walk cycles.
                if slot == "cloak"
                    && template.garment != "coat"
                    && template.garment != "waistcoat"
                    && template.garment != "poncho"
                {
                    restrict_to_torso_joints(&mut joints_4, &mut weights_4, &skinning.joint_ids);
                } else if slot == "cloak" && template.garment == "coat" {
                    stabilize_coat_collar_weights(
                        &positions,
                        &mut joints_4,
                        &mut weights_4,
                        &skinning.joint_ids,
                        &skinning.joint_rest_positions,
                        body_h,
                    );
                    sync_welded_seam_weights(
                        &positions,
                        &normals,
                        &mut joints_4,
                        &mut weights_4,
                        skinning.joint_ids.len(),
                    );
                }
                if fitted_cut && template.garment == "coat" {
                    crate::gnm::blend_coat_back(
                        &positions,
                        &mut joints_4,
                        &mut weights_4,
                        &skinning.joint_ids,
                        body_h,
                    );
                }
                out.rigid.push(FittedGarment {
                    id: template.id.clone(),
                    garment: template.garment.clone(),
                    slot: template.slot.clone(),
                    texture_id,
                    texture_file,
                    nearest,
                    color_srgb: eff_color,
                    tint_srgb,
                    positions,
                    normals,
                    uvs,
                    indices,
                    joints_4,
                    weights_4,
                    flags: lod_mesh.flags.clone(),
                    soft_capable: template.soft_capable,
                    held: lod_mesh
                        .pin_weights
                        .clone()
                        .filter(|_| named(&recipe.solved_slots)),
                });
            }
        }
    }

    // Studio already settled the full stack together. Refitting the generic
    // sleeve and shoulder clearance here adds a second layer of ease.
    if fitted_cut {
        return out;
    }

    // Sleeved coats (`cloak:coat`) cover inner `top` sleeves: tuck covered
    // inner sleeves smoothly inside the coat sleeve (outside bare skin) and
    // guarantee positive coat sleeve clearance on both `Low` and `Medium` LODs.
    clear_coat_sleeves_over_tops(
        &mut out.rigid,
        skin_positions,
        &mesh.regions,
        &skinning.joint_ids,
        &skinning.joint_rest_positions,
        body_h,
        lod,
    );

    // When `cloak:coat` is worn without plate armor underneath, settle its
    // boxy upper-shoulder / upper-back shelf and oversized deltoid cap
    // smoothly down into the natural shoulder slope while strictly preserving
    // clearance over inner tops/skin.
    if !out.rigid.iter().any(|g| g.slot == "armor") {
        soften_coat_shoulder_shelf(
            &mut out.rigid,
            skin_positions,
            &mesh.regions,
            &skinning.joint_ids,
            &skinning.joint_rest_positions,
            body_h,
            lod,
        );
    }

    // Unfold self-overlapping underarm gusset pleats on `cloak:coat` so lifting
    // the arms from A-pose to T-pose produces a continuous underarm join with
    // no inverted or jagged triangular flaps beneath the sleeve/torso seam.
    smooth_coat_underarm_folds(
        &mut out.rigid,
        skin_positions,
        &mesh.regions,
        &skinning.joint_ids,
        &skinning.joint_rest_positions,
        body_h,
        lod,
    );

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

/// Radial inset of `bottom` (trousers/skirts) inside `top` (tunics/shirts)
/// when cinching both under a fitted belt so layer order (`top` > `bottom` > `skin`)
/// is preserved throughout the belt band and its vertical transitions.
pub const BELT_CINCH_BOTTOM_INSET_M: f32 = 0.006;
/// Vertical ease-out below / above the belt for `top` garments (scaled by `hs`).
pub const BELT_CINCH_TOP_PAD_BELOW_M: f32 = 0.014;
pub const BELT_CINCH_TOP_PAD_ABOVE_M: f32 = 0.020;
/// Wider vertical ease-out below / above the belt for `bottom` garments so
/// trouser triangles bridging the belt rim stay strictly inside the tunic.
pub const BELT_CINCH_BOTTOM_PAD_BELOW_M: f32 = 0.032;
pub const BELT_CINCH_BOTTOM_PAD_ABOVE_M: f32 = 0.036;

/// Smoothly cinches cloth garment (`top`/`bottom`) waist vertices inside a
/// fitted belt's inner elliptical ring while preserving garment layer order
/// (`bottom` sits `BELT_CINCH_BOTTOM_INSET_M` inside `top`, both outside bare
/// skin guaranteed by belt skin clearance). Rigid armor (`cuirass`) and `cloak`
/// shells are left untouched.
pub fn tuck_garment_waist_under_belt(
    garments: &mut FittedGarments,
    belt: &BeltFitInfo,
    height: f32,
) {
    let hs = height / 1.68;
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let shirt_tucked_in_skirt = garments
        .rigid
        .iter()
        .any(|g| g.slot == "top" && g.garment == "shirt")
        && garments
            .rigid
            .iter()
            .any(|g| g.slot == "bottom" && g.garment == "skirt");
    for garment in &mut garments.rigid {
        let (target_rx, target_rz, pad_below, pad_above) = match garment.slot.as_str() {
            "top" if shirt_tucked_in_skirt && garment.garment == "shirt" => (
                (belt.inner_rx - BELT_CINCH_BOTTOM_INSET_M * hs).max(0.03),
                (belt.inner_rz - BELT_CINCH_BOTTOM_INSET_M * hs).max(0.025),
                BELT_CINCH_TOP_PAD_BELOW_M * hs,
                BELT_CINCH_TOP_PAD_ABOVE_M * hs,
            ),
            "top" => (
                belt.inner_rx,
                belt.inner_rz,
                BELT_CINCH_TOP_PAD_BELOW_M * hs,
                BELT_CINCH_TOP_PAD_ABOVE_M * hs,
            ),
            "bottom" if shirt_tucked_in_skirt && garment.garment == "skirt" => (
                belt.inner_rx,
                belt.inner_rz,
                BELT_CINCH_BOTTOM_PAD_BELOW_M * hs,
                BELT_CINCH_BOTTOM_PAD_ABOVE_M * hs,
            ),
            "bottom" => (
                (belt.inner_rx - BELT_CINCH_BOTTOM_INSET_M * hs).max(0.03),
                (belt.inner_rz - BELT_CINCH_BOTTOM_INSET_M * hs).max(0.025),
                BELT_CINCH_BOTTOM_PAD_BELOW_M * hs,
                BELT_CINCH_BOTTOM_PAD_ABOVE_M * hs,
            ),
            _ => continue,
        };
        let y0 = belt.y_min - pad_below;
        let y1 = belt.y_max + pad_above;
        let arm_x_gate = target_rx + 0.08 * hs;
        let mut changed = false;
        for (v, p) in garment
            .positions
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
        {
            // Never cinch arm/forearm sleeve vertices that hang down to natural
            // waist height in MPFB2 A-pose.
            if (garment.flags.get(v).copied().unwrap_or(0) & (FLAG_SLEEVE_L | FLAG_SLEEVE_R)) != 0 {
                continue;
            }
            let y = p[1];
            if y < y0 || y > y1 {
                continue;
            }
            let dx = p[0] - belt.center_x;
            if dx.abs() > arm_x_gate {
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
            let dz = p[2] - belt.center_z;
            let r = (dx / target_rx).hypot(dz / target_rz);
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

/// Ensures no `top` or `bottom` garment vertex inside the belt cinch band
/// dipped inside the bare torso skin (e.g. where the lower ribcage flares
/// slightly above the narrow waist belt), pushing any encroaching vertex
/// radially outward so snug belts never cause ribcage skin poke-through.
/// Ensures cinched cloth `top`/`bottom` waist vertices never dip inside bare
/// torso skin after `tuck_garment_waist_under_belt`, without inflating the belt.
pub fn ensure_garment_waist_clears_skin(
    garments: &mut FittedGarments,
    belt: &BeltFitInfo,
    skin_positions: &[f32],
    skin_regions: &[u8],
    height: f32,
) {
    let hs = height / 1.68;
    let y_lo = belt.y_min - BELT_CINCH_BOTTOM_PAD_BELOW_M * hs - 0.015 * hs;
    let y_hi = belt.y_max + BELT_CINCH_BOTTOM_PAD_ABOVE_M * hs + 0.015 * hs;
    let trunk_max_x = belt.inner_rx + 0.10 * hs;
    let has_regions = skin_regions.len() == skin_positions.len() / 3;

    // Collect bare torso/hip skin points in the waist cinch band.
    let mut band_skin: Vec<[f32; 3]> = Vec::new();
    for (v, &p) in skin_positions.as_chunks::<3>().0.iter().enumerate() {
        if has_regions && !matches!(skin_regions[v], 0 | 7 | 8) {
            continue;
        }
        if p[1] >= y_lo && p[1] <= y_hi && (p[0] - belt.center_x).abs() <= trunk_max_x {
            band_skin.push(p);
        }
    }
    if band_skin.len() < 8 {
        return;
    }

    for garment in &mut garments.rigid {
        let min_clear = match garment.slot.as_str() {
            "top" => 0.007 * hs,
            "bottom" => 0.0035 * hs,
            _ => continue,
        };
        let mut changed = false;
        let arm_x_gate = belt.inner_rx + 0.08 * hs;
        for (v, p) in garment
            .positions
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
        {
            if (garment.flags.get(v).copied().unwrap_or(0) & (FLAG_SLEEVE_L | FLAG_SLEEVE_R)) != 0 {
                continue;
            }
            if p[1] < y_lo || p[1] > y_hi || (p[0] - belt.center_x).abs() > arm_x_gate {
                continue;
            }
            let dx = p[0] - belt.center_x;
            let dz = p[2] - belt.center_z;
            let r_g = dx.hypot(dz);
            if r_g < 1e-4 {
                continue;
            }
            let dir_x = dx / r_g;
            let dir_z = dz / r_g;
            let mut max_skin_r = 0.0f32;
            for s in &band_skin {
                if (s[1] - p[1]).abs() > 0.022 * hs {
                    continue;
                }
                let sdx = s[0] - belt.center_x;
                let sdz = s[2] - belt.center_z;
                let s_r = sdx.hypot(sdz);
                if s_r < 1e-4 {
                    continue;
                }
                // Only compare skin points within ~18 deg azimuth of this garment vertex.
                let cos_a = (sdx * dir_x + sdz * dir_z) / s_r;
                if cos_a > 0.95 {
                    let proj = sdx * dir_x + sdz * dir_z;
                    if proj > max_skin_r {
                        max_skin_r = proj;
                    }
                }
            }
            let req_r = max_skin_r + min_clear;
            if max_skin_r > 0.0 && r_g < req_r {
                p[0] = belt.center_x + dir_x * req_r;
                p[2] = belt.center_z + dir_z * req_r;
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

/// Resolves the sRGB dye swatch for a `"tintable": true` garment texture in
/// Asset Studio's precedence order (`garmentTints[slot]` -> `outfit.<slot>Color`
/// -> `entry.default_tint`), treating `#ffffff` as an explicit no-op.
fn resolve_garment_tint(
    recipe: &CharacterRecipe,
    slot: &str,
    entry: &GarmentTextureEntry,
) -> Option<[u8; 3]> {
    let color_key = match slot {
        "top" => "outfit.topColor",
        "bottom" => "outfit.bottomColor",
        "armor" => "outfit.armorColor",
        "cloak" => "outfit.cloakColor",
        _ => "",
    };
    let candidates = [
        recipe.garment_tints.get(slot).map(String::as_str),
        (!color_key.is_empty()).then(|| recipe.param_str(color_key, "")),
        entry.default_tint.as_deref(),
    ];
    for hex in candidates.into_iter().flatten() {
        let trimmed = hex.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rgb) = parse_hex_rgb_opt(trimmed) {
            return (rgb != [255, 255, 255]).then_some(rgb);
        }
    }
    None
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
    let has_explicit_param = !param_val.is_empty() && param_val != "none";
    let mut garment_kind = if has_explicit_param {
        match (slot, param_val) {
            ("armor", "plate") => "cuirass",
            ("cloak", "long" | "short" | "tabard" | "poncho" | "coat" | "waistcoat" | "apron") => {
                "cloak"
            }
            ("bottom", "jeans") => "trousers",
            ("bottom", "long-skirt") => "skirt",
            _ => param_val,
        }
    } else {
        let entry = tex_entry?;
        match (slot, entry.garment.as_str()) {
            ("cloak", "poncho" | "coat" | "waistcoat" | "apron") => "cloak",
            (_, g) => g,
        }
    };

    // Map explicit breeches / long-skirt styles when requested in outfit.bottom
    if slot == "bottom" && param_val == "breeches" {
        garment_kind = "breeches";
    } else if slot == "bottom" && param_val == "long-skirt" {
        garment_kind = "skirt";
    } else if slot == "bottom"
        && tex_entry.is_some_and(|e| e.tags.iter().any(|t| t == "breeches"))
        && param_val == "none"
    {
        // Keep `trousers` UV layout because procedural-post-drape breeches textures
        // share the trousers pattern layout unless breeches was explicitly requested.
    }

    let explicit_neckline = recipe.param_str("outfit.neckline", "").trim();
    let variant = match slot {
        "top" => {
            if !explicit_neckline.is_empty() && explicit_neckline != "crew" {
                explicit_neckline
            } else if let Some(entry) = tex_entry {
                if entry.tags.iter().any(|t| t == "v-neck") {
                    "v-neck"
                } else if entry.tags.iter().any(|t| t == "mandarin") {
                    "mandarin"
                } else if entry.tags.iter().any(|t| t == "folded") {
                    "folded"
                } else if entry.tags.iter().any(|t| t == "scoop") {
                    "scoop"
                } else {
                    "crew"
                }
            } else {
                "crew"
            }
        }
        "bottom"
            if garment_kind == "skirt"
                && (param_val == "long-skirt"
                    || recipe.param_f32("outfit.hemLength", 0.0) >= 0.14) =>
        {
            "long"
        }
        "cloak" => match param_val {
            "short" => "short",
            "tabard" => "tabard",
            "poncho" => "poncho",
            "coat" => "coat",
            "waistcoat" => "waistcoat",
            "apron" => "apron",
            _ => match tex_entry.map(|e| e.garment.as_str()) {
                Some("poncho") => "poncho",
                Some("coat") => "coat",
                Some("waistcoat") => "waistcoat",
                Some("apron") => "apron",
                _ => "long",
            },
        },
        _ => "default",
    };

    let sleeve_opt = if slot == "top" {
        if recipe.params.contains_key("outfit.sleeveLength") {
            let slv_param = recipe.param_f32("outfit.sleeveLength", 1.0);
            if slv_param > 1.02 {
                Some("long")
            } else {
                Some("short")
            }
        } else {
            tex_entry.and_then(|e| e.sleeve.as_deref())
        }
    } else {
        None
    };

    let hem_opt = if slot == "top" && garment_kind == "robe" {
        (recipe.param_f32("outfit.hemLength", 0.0) <= -0.10).then_some("calf")
    } else if slot == "bottom" && garment_kind == "skirt" && variant == "long" {
        Some("long")
    } else {
        None
    };

    // Honor `tex_entry.shell` only when its garment matches the resolved
    // `garment_kind` and the recipe did not explicitly override the slot's
    // neckline, sleeve length, skirt length, or cloak silhouette.
    let shell_hint = tex_entry.and_then(|e| e.shell.as_deref()).filter(|sh| {
        let matches_kind = *sh == garment_kind || sh.starts_with(&format!("{garment_kind}:"));
        if !matches_kind {
            return false;
        }
        match slot {
            "top" => {
                let neck_ok = explicit_neckline.is_empty()
                    || explicit_neckline == "crew"
                    || sh.contains(explicit_neckline);
                let sleeve_ok = if recipe.params.contains_key("outfit.sleeveLength") {
                    let want_long = sleeve_opt == Some("long");
                    sh.ends_with(":long") == want_long || garment_kind == "shirt"
                } else {
                    true
                };
                neck_ok && sleeve_ok
            }
            "bottom" => !(variant == "long" && *sh != "skirt:long"),
            "cloak" => !has_explicit_param,
            _ => true,
        }
    });

    let template =
        pack.resolve_with_options(shell_hint, garment_kind, variant, sleeve_opt, hem_opt)?;
    Some((template, tex_entry, color_srgb))
}

/// Resolves the plate shin greaves shell (`"greaves"`) alongside `cuirass`
/// when `outfit.armor == "plate"`, matching Asset Studio's `drapeFullWardrobe`
/// (which applies the shared `armor` material texture to both `cuirass` and `greaves`).
fn resolve_plate_greaves<'a>(
    pack: &'a GarmentsPack,
    catalog: &'a GarmentsIndex,
    recipe: &CharacterRecipe,
) -> Option<(
    &'a GarmentTemplate,
    Option<&'a GarmentTextureEntry>,
    [u8; 3],
)> {
    let template = pack.garments.get("greaves")?;
    let tex_entry = recipe
        .garment_textures
        .get("greaves")
        .or_else(|| recipe.garment_textures.get("armor"))
        .filter(|id| !id.is_empty())
        .and_then(|id| catalog.textures.iter().find(|t| t.id == *id));
    let color_srgb = parse_hex_rgb(recipe.param_str("outfit.armorColor", ""), [154, 163, 175]);
    Some((template, tex_entry, color_srgb))
}

/// Smoothly lifts a `top` garment's lower hem/peplum outside a layered `skirt`
/// bottom so tunics drape cleanly over flared skirts instead of interpenetrating.
fn clear_top_over_skirt(
    top_positions: &mut [f32],
    top_normals: &[f32],
    top_indices: &[u32],
    inner_garments: &[FittedGarment],
    lod: Lod,
) -> bool {
    let mut skirt_pts: Vec<([f32; 3], [f32; 3])> = Vec::new();
    for g in inner_garments {
        if g.slot != "bottom" || g.garment != "skirt" {
            continue;
        }
        let pos_c = g.positions.as_chunks::<3>().0;
        let nrm_c = g.normals.as_chunks::<3>().0;
        for (&p, &n) in pos_c.iter().zip(nrm_c.iter()) {
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if nl >= 1e-5 {
                skirt_pts.push((p, [n[0] / nl, n[1] / nl, n[2] / nl]));
            }
        }
    }
    if skirt_pts.len() < 4 {
        return false;
    }
    clear_cloak_over_points(
        top_positions,
        top_normals,
        top_indices,
        &skirt_pts,
        lod,
        0.010,
        0.010,
        false,
    )
}

/// Smoothly lifts solidified `cuirass` shells over fitted inner torso `top`
/// garments (excluding arm/sleeve vertices) so quilted tunics never poke
/// through plate breastplates without flaring the armpit corners outward,
/// matching Asset Studio `track2-fitter.ts::buildCuirassMesh`.
#[allow(clippy::too_many_arguments)]
fn clear_armor_over_inner_garments(
    garment_kind: &str,
    solidified: bool,
    armor_positions: &mut [f32],
    armor_normals: &[f32],
    armor_indices: &[u32],
    armor_flags: &[u8],
    inner_garments: &[FittedGarment],
    joint_ids: &[String],
    lod: Lod,
) -> bool {
    if garment_kind != "cuirass" {
        return false;
    }
    let is_arm = |j: u16| -> bool {
        joint_ids
            .get(usize::from(j))
            .is_some_and(|id| crate::bone_map::is_arm_joint(id))
    };
    let mut inner_pts: Vec<([f32; 3], [f32; 3])> = Vec::new();
    for g in inner_garments {
        if g.slot != "top" {
            continue;
        }
        let pos_c = g.positions.as_chunks::<3>().0;
        let nrm_c = g.normals.as_chunks::<3>().0;
        for (v, (&p, &n)) in pos_c.iter().zip(nrm_c.iter()).enumerate() {
            if (g.flags.get(v).copied().unwrap_or(0) & (FLAG_SLEEVE_L | FLAG_SLEEVE_R)) != 0 {
                continue;
            }
            // Exclude upper-arm / short-sleeve vertices weighted to arm joints
            // so sleeves never flare the cuirass's lateral armpit edges outward.
            let arm_w: f32 = (0..4)
                .filter(|&k| is_arm(g.joints_4[v][k]))
                .map(|k| g.weights_4[v][k])
                .sum();
            if arm_w >= 0.15 {
                continue;
            }
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if nl >= 1e-5 {
                inner_pts.push((p, [n[0] / nl, n[1] / nl, n[2] / nl]));
            }
        }
    }
    if inner_pts.len() < 4 {
        return false;
    }
    // Flip inner-face normals outward on solidified plate armor so inner and
    // outer faces lift together without collapsing plate thickness.
    let mut outward_normals = armor_normals.to_vec();
    if solidified {
        for (v, &flag) in armor_flags.iter().enumerate() {
            if (flag & FLAG_OUTER_SHELL) == 0 {
                let o = v * 3;
                outward_normals[o] = -outward_normals[o];
                outward_normals[o + 1] = -outward_normals[o + 1];
                outward_normals[o + 2] = -outward_normals[o + 2];
            }
        }
    }
    clear_cloak_over_points(
        armor_positions,
        &outward_normals,
        armor_indices,
        &inner_pts,
        lod,
        0.005,
        0.006,
        false,
    )
}

/// Returns final single `TEXCOORD_0` UV coordinates for a fitted garment:
/// - If the texture declares `uvLayout: "v2"` (or no texture is bound), uses
///   the shell's primary `uv` buffer (`packTwoPanelsV2` on v2 shells).
/// - If the texture declares `uvLayout: "v1"` (or omits `uvLayout`), selects
///   `lod_mesh.uv_v1` when present (falling back to `lod_mesh.uv`), and applies
///   the linear CPU V-remap when `uvBounds` (`vMin..vMax`) is declared.
fn resolve_garment_uvs(
    template: &GarmentTemplate,
    lod_mesh: &GarmentLodMesh,
    tex_entry: Option<&GarmentTextureEntry>,
) -> Vec<f32> {
    let Some(entry) = tex_entry else {
        return lod_mesh.uv.clone();
    };
    let tex_layout = entry.uv_layout.as_deref().unwrap_or("v1");
    if tex_layout != "v1" {
        return lod_mesh.uv.clone();
    }
    let has_v1_uvs = lod_mesh.uv_v1.is_some() || template.uv_layout == "v1";
    let base_uv = lod_mesh.uv_v1.as_deref().unwrap_or(&lod_mesh.uv);
    if let Some(bounds) = entry.uv_bounds.filter(|_| has_v1_uvs) {
        return remap_v1_uvs_to_bounds(base_uv, bounds);
    }
    base_uv.to_vec()
}

/// Linearly maps vertex V coordinates from `[shell_v_min, shell_v_max]` into
/// `[bounds.v_min, bounds.v_max]` so legacy `"v1"` textures baked with varied
/// `packTwoPanels` scales align cleanly on canonical shells while keeping
/// single `TEXCOORD_0` and cuff U endpoints intact.
pub fn remap_v1_uvs_to_bounds(uvs: &[f32], bounds: GarmentUvBounds) -> Vec<f32> {
    let dst_span = bounds.v_max - bounds.v_min;
    if dst_span <= 1e-4 || uvs.len() < 2 {
        return uvs.to_vec();
    }
    let mut src_min = f32::INFINITY;
    let mut src_max = f32::NEG_INFINITY;
    for pair in uvs.as_chunks::<2>().0 {
        src_min = src_min.min(pair[1]);
        src_max = src_max.max(pair[1]);
    }
    let src_span = src_max - src_min;
    if src_span <= 1e-4 {
        return uvs.to_vec();
    }
    let scale = dst_span / src_span;
    let mut out = uvs.to_vec();
    for pair in out.as_chunks_mut::<2>().0 {
        pair[1] = bounds.v_min + (pair[1] - src_min) * scale;
    }
    out
}

/// Strips non-torso joint influences from rigid cloak skinning so arm rest
/// re-posing (A-pose -> T-pose) and arm swing never drag cloak sides outward.
fn restrict_to_torso_joints(
    joints_4: &mut [[u16; 4]],
    weights_4: &mut [[f32; 4]],
    joint_ids: &[String],
) {
    let is_torso = |j: u16| -> bool {
        joint_ids
            .get(usize::from(j))
            .is_some_and(|id| crate::bone_map::is_torso_joint(id))
    };
    let fallback = crate::bone_map::find_joint(joint_ids, "mixamorig:Spine2")
        .or_else(|| crate::bone_map::find_joint(joint_ids, "mixamorig:Spine1"))
        .unwrap_or(0);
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

/// Stabilize `cloak:coat` collar and inner-shoulder skinning weights so Mixamo
/// idle shoulder lifts and head turns do not hunch the coat collar up around
/// jaw/ear level.
///
/// Strips `mixamorig:Head` influence (redirecting to `mixamorig:Spine2`), caps
/// `mixamorig:Neck` influence to `<= 0.15`, and smoothly damps
/// `LeftShoulder`/`RightShoulder` influence on high collar vertices medial to
/// the shoulder cap (`|x - spine2_x| < 0.16 * hs`) back into `Spine2`, while
/// leaving the outer shoulder cap and arm sleeves untouched.
fn stabilize_coat_collar_weights(
    positions: &[f32],
    joints_4: &mut [[u16; 4]],
    weights_4: &mut [[f32; 4]],
    joint_ids: &[String],
    joint_rest_positions: &[[f32; 3]],
    body_h: f32,
) {
    let find = |name: &str| -> Option<u16> { crate::bone_map::find_joint(joint_ids, name) };
    let Some(spine2) = find("mixamorig:Spine2").or_else(|| find("mixamorig:Spine1")) else {
        return;
    };
    let head = find("mixamorig:Head");
    let neck = find("mixamorig:Neck");
    let left_sh = find("mixamorig:LeftShoulder");
    let right_sh = find("mixamorig:RightShoulder");

    let hs = (body_h / 1.68).max(0.5);
    let spine2_x = joint_rest_positions
        .get(usize::from(spine2))
        .map_or(0.0, |p| p[0]);
    let neck_y = neck
        .and_then(|j| joint_rest_positions.get(usize::from(j)))
        .map(|p| p[1])
        .unwrap_or(0.84 * body_h);

    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let n_joints = joint_ids.len();
    let mut accum = vec![0.0f32; n_joints];

    for (v, (js, ws)) in joints_4.iter_mut().zip(weights_4.iter_mut()).enumerate() {
        let o = v * 3;
        let px = positions[o];
        let py = positions[o + 1];

        let ty = smoothstep(neck_y - 0.030 * hs, neck_y + 0.015 * hs, py);
        let tx = 1.0 - smoothstep(0.125 * hs, 0.175 * hs, (px - spine2_x).abs());
        let collar_t = ty * tx;
        let max_sh = 1.0 - 0.78 * collar_t; // 1.0 on armhole -> 0.22 at high inner collar

        let mut sh_total = 0.0f32;
        let mut needs_rewrite = false;
        for k in 0..4 {
            if ws[k] <= 1e-6 {
                continue;
            }
            let j = js[k];
            if Some(j) == left_sh || Some(j) == right_sh {
                sh_total += ws[k];
            }
            if Some(j) == head || (Some(j) == neck && ws[k] > 0.15) {
                needs_rewrite = true;
            }
        }
        if sh_total > max_sh + 1e-4 {
            needs_rewrite = true;
        }
        if !needs_rewrite {
            continue;
        }
        let sh_scale = if sh_total > max_sh + 1e-4 {
            max_sh / sh_total
        } else {
            1.0
        };

        accum.fill(0.0);
        for k in 0..4 {
            let w = ws[k];
            if w <= 1e-6 {
                continue;
            }
            let j = js[k];
            let ji = usize::from(j);
            if ji >= n_joints {
                continue;
            }
            if Some(j) == head {
                accum[usize::from(spine2)] += w;
            } else if Some(j) == neck {
                let keep = w.min(0.15);
                accum[ji] += keep;
                accum[usize::from(spine2)] += w - keep;
            } else if sh_scale < 1.0 && (Some(j) == left_sh || Some(j) == right_sh) {
                let keep = w * sh_scale;
                accum[ji] += keep;
                accum[usize::from(spine2)] += w - keep;
            } else {
                accum[ji] += w;
            }
        }

        let mut top_j = [0u16; 4];
        let mut top_w = [0.0f32; 4];
        for (ji, &w) in accum.iter().enumerate() {
            if w <= 1e-6 {
                continue;
            }
            if let Some(s) = top_w.iter().position(|&tw| w > tw) {
                for shift in (s + 1..4).rev() {
                    top_j[shift] = top_j[shift - 1];
                    top_w[shift] = top_w[shift - 1];
                }
                top_j[s] = ji as u16;
                top_w[s] = w;
            }
        }
        let sum: f32 = top_w.iter().sum();
        if sum > 1e-6 {
            for w in &mut top_w {
                *w /= sum;
            }
            *js = top_j;
            *ws = top_w;
        } else {
            *js = [spine2, 0, 0, 0];
            *ws = [1.0, 0.0, 0.0, 0.0];
        }
    }
}

/// Clear sleeved `cloak:coat` sleeves over inner `top` garment sleeves across
/// both `Lod::Low` and `Lod::Medium`:
/// 1. Smoothly tucks covered inner `top` upper-arm and forearm sleeve vertices
///    radially inward inside the coat sleeve envelope (clamped safely outside
///    bare skin, easing out before the coat cuff).
/// 2. Gently expands any tight `cloak:coat` sleeve rings radially outward around
///    the arm centerline so coat sleeves keep positive clearance over tucked
///    inner sleeves even on coarse `Lod::Low` meshes.
fn clear_coat_sleeves_over_tops(
    rigid: &mut [FittedGarment],
    skin_positions: &[f32],
    skin_regions: &[u8],
    joint_ids: &[String],
    joint_rest_positions: &[[f32; 3]],
    body_h: f32,
    lod: Lod,
) {
    const N_BINS: usize = 16;
    const N_SECTORS: usize = 8;

    let Some(coat_idx) = rigid
        .iter()
        .position(|g| g.slot == "cloak" && g.garment == "coat")
    else {
        return;
    };
    if !rigid.iter().any(|g| g.slot == "top") {
        return;
    }

    let find = |name: &str| -> Option<u16> { crate::bone_map::find_joint(joint_ids, name) };
    let hs = (body_h / 1.68).max(0.5);
    let tuck_margin = match lod {
        Lod::Low => 0.014 * hs,
        Lod::Medium => 0.010 * hs,
    };
    let push_margin = match lod {
        Lod::Low => 0.010 * hs,
        Lod::Medium => 0.007 * hs,
    };
    let skin_pad = 0.0045 * hs;
    let has_regions = skin_regions.len() == skin_positions.len() / 3;

    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    // Project `p` onto the two-segment arm centerline `(arm -> forearm -> hand)`,
    // returning `(s, total_len, closest_pt, r, sector_idx)` where `sector_idx`
    // bins the azimuth around the local segment axis into `N_SECTORS` wedges.
    let project_arm = |p: [f32; 3],
                       arm: [f32; 3],
                       forearm: [f32; 3],
                       hand: [f32; 3]|
     -> Option<(f32, f32, [f32; 3], f32, usize)> {
        let u1 = [
            forearm[0] - arm[0],
            forearm[1] - arm[1],
            forearm[2] - arm[2],
        ];
        let l1 = (u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]).sqrt();
        let u2 = [
            hand[0] - forearm[0],
            hand[1] - forearm[1],
            hand[2] - forearm[2],
        ];
        let l2 = (u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]).sqrt();
        if l1 < 1e-4 || l2 < 1e-4 {
            return None;
        }
        let d1_raw =
            ((p[0] - arm[0]) * u1[0] + (p[1] - arm[1]) * u1[1] + (p[2] - arm[2]) * u1[2]) / l1;
        if d1_raw < -0.045 * hs {
            return None;
        }
        let t1 = (d1_raw / l1).clamp(0.0, 1.0);
        let c1 = [
            arm[0] + t1 * u1[0],
            arm[1] + t1 * u1[1],
            arm[2] + t1 * u1[2],
        ];
        let r1_v = [p[0] - c1[0], p[1] - c1[1], p[2] - c1[2]];
        let r1_sq = r1_v[0] * r1_v[0] + r1_v[1] * r1_v[1] + r1_v[2] * r1_v[2];

        let d2_raw = ((p[0] - forearm[0]) * u2[0]
            + (p[1] - forearm[1]) * u2[1]
            + (p[2] - forearm[2]) * u2[2])
            / l2;
        let t2 = (d2_raw / l2).clamp(0.0, 1.0);
        let c2 = [
            forearm[0] + t2 * u2[0],
            forearm[1] + t2 * u2[1],
            forearm[2] + t2 * u2[2],
        ];
        let r2_v = [p[0] - c2[0], p[1] - c2[1], p[2] - c2[2]];
        let r2_sq = r2_v[0] * r2_v[0] + r2_v[1] * r2_v[1] + r2_v[2] * r2_v[2];

        let (s, closest, rv, r, axis) = if r1_sq <= r2_sq {
            (
                t1 * l1,
                c1,
                r1_v,
                r1_sq.sqrt(),
                [u1[0] / l1, u1[1] / l1, u1[2] / l1],
            )
        } else {
            (
                l1 + t2 * l2,
                c2,
                r2_v,
                r2_sq.sqrt(),
                [u2[0] / l2, u2[1] / l2, u2[2] / l2],
            )
        };
        // Orthonormal frame perpendicular to `axis` using world +Z as reference.
        let e1 = [axis[1], -axis[0], 0.0]; // cross(axis, +Z)
        let e1_len = (e1[0] * e1[0] + e1[1] * e1[1]).sqrt();
        let e1 = if e1_len > 1e-4 {
            [e1[0] / e1_len, e1[1] / e1_len, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e2 = [
            axis[1] * e1[2] - axis[2] * e1[1],
            axis[2] * e1[0] - axis[0] * e1[2],
            axis[0] * e1[1] - axis[1] * e1[0],
        ];
        let px = rv[0] * e1[0] + rv[1] * e1[1] + rv[2] * e1[2];
        let py = rv[0] * e2[0] + rv[1] * e2[1] + rv[2] * e2[2];
        let ang = py.atan2(px); // [-PI, PI]
        let frac = (ang + std::f32::consts::PI) / std::f32::consts::TAU;
        let sector = ((frac * N_SECTORS as f32).floor() as usize) % N_SECTORS;
        Some((s, l1 + l2, closest, r, sector))
    };

    let sample_bin = |bins: &[f32; N_BINS], s: f32, total: f32| -> f32 {
        let u = (s / total).clamp(0.0, 1.0) * (N_BINS - 1) as f32;
        let i0 = (u.floor() as usize).min(N_BINS - 1);
        let i1 = (i0 + 1).min(N_BINS - 1);
        let f = u - i0 as f32;
        bins[i0] * (1.0 - f) + bins[i1] * f
    };

    let sides = [
        (
            "mixamorig:LeftArm",
            "mixamorig:LeftForeArm",
            "mixamorig:LeftHand",
            FLAG_SLEEVE_L,
            crate::morph::REGION_ARM_L,
            crate::morph::REGION_HAND_L,
        ),
        (
            "mixamorig:RightArm",
            "mixamorig:RightForeArm",
            "mixamorig:RightHand",
            FLAG_SLEEVE_R,
            crate::morph::REGION_ARM_R,
            crate::morph::REGION_HAND_R,
        ),
    ];

    for (arm_name, fore_name, hand_name, sleeve_flag, arm_region, hand_region) in sides {
        let (Some(arm_j), Some(fore_j), Some(hand_j)) =
            (find(arm_name), find(fore_name), find(hand_name))
        else {
            continue;
        };
        let (Some(&arm_p), Some(&fore_p), Some(&hand_p)) = (
            joint_rest_positions.get(usize::from(arm_j)),
            joint_rest_positions.get(usize::from(fore_j)),
            joint_rest_positions.get(usize::from(hand_j)),
        ) else {
            continue;
        };
        let is_left = sleeve_flag == FLAG_SLEEVE_L;
        let side_arm_weight = |js: [u16; 4], ws: [f32; 4]| -> f32 {
            (0..4)
                .filter(|&k| {
                    joint_ids
                        .get(usize::from(js[k]))
                        .is_some_and(|id| crate::bone_map::is_side_arm_joint(id, is_left))
                })
                .map(|k| ws[k])
                .sum()
        };

        // 1. Measure bare arm skin max radius per (axial bin, angular sector)
        //    along this arm, restricted to arm/hand body regions so nearby
        //    chest/back torso vertices never inflate the deltoid sleeve radius.
        let mut skin_sector_r = [[0.0f32; N_SECTORS]; N_BINS];
        let side_sign = arm_p[0].signum();
        for (v, &p) in skin_positions.as_chunks::<3>().0.iter().enumerate() {
            if has_regions {
                let reg = skin_regions[v];
                if reg != arm_region && reg != hand_region {
                    continue;
                }
            } else if p[0] * side_sign < arm_p[0].abs() - 0.02 * hs {
                continue;
            }
            let Some((s, total, _, r, sec)) = project_arm(p, arm_p, fore_p, hand_p) else {
                continue;
            };
            if r > 0.078 * hs {
                continue;
            }
            let b = (((s / total).clamp(0.0, 1.0) * (N_BINS - 1) as f32).round() as usize)
                .min(N_BINS - 1);
            skin_sector_r[b][sec] = skin_sector_r[b][sec].max(r);
        }
        for row in &mut skin_sector_r {
            let row_max = row.iter().copied().fold(0.0f32, f32::max);
            if row_max > 0.0 {
                for cell in row.iter_mut() {
                    if *cell == 0.0 {
                        *cell = row_max;
                    }
                }
            }
        }
        for b in 1..N_BINS {
            let prev = skin_sector_r[b - 1];
            for (cell, &p_val) in skin_sector_r[b].iter_mut().zip(prev.iter()) {
                if *cell == 0.0 {
                    *cell = p_val;
                }
            }
        }
        for b in (0..N_BINS - 1).rev() {
            let next = skin_sector_r[b + 1];
            for (cell, &n_val) in skin_sector_r[b].iter_mut().zip(next.iter()) {
                if *cell == 0.0 {
                    *cell = n_val;
                }
            }
        }

        // 2. Measure the coat sleeve's minimum radius per (bin, sector) and reach.
        let mut coat_min_r = [f32::INFINITY; N_BINS];
        let mut coat_max_s = 0.0f32;
        {
            let coat = &rigid[coat_idx];
            for (v, &p) in coat.positions.as_chunks::<3>().0.iter().enumerate() {
                let aw = side_arm_weight(coat.joints_4[v], coat.weights_4[v]);
                let flagged = (coat.flags.get(v).copied().unwrap_or(0) & sleeve_flag) != 0;
                if aw < 0.30 && !flagged {
                    continue;
                }
                let Some((s, total, _, r, _)) = project_arm(p, arm_p, fore_p, hand_p) else {
                    continue;
                };
                if r < 0.020 * hs || r > 0.145 * hs {
                    continue;
                }
                coat_max_s = coat_max_s.max(s);
                let b = (((s / total).clamp(0.0, 1.0) * (N_BINS - 1) as f32).round() as usize)
                    .min(N_BINS - 1);
                coat_min_r[b] = coat_min_r[b].min(r);
            }
        }
        if coat_max_s < 0.08 * hs {
            continue;
        }
        for b in 1..N_BINS {
            if !coat_min_r[b].is_finite() {
                coat_min_r[b] = coat_min_r[b - 1];
            }
        }
        for b in (0..N_BINS - 1).rev() {
            if !coat_min_r[b].is_finite() {
                coat_min_r[b] = coat_min_r[b + 1];
            }
        }

        // 3. Tuck covered inner `top` garment sleeves smoothly inside the coat
        //    sleeve while staying safely outside bare skin. Track per-(bin, sector)
        //    max tucked radius strictly along the cylindrical sleeve (`s >= 0.06*hs`).
        let mut top_sector_r = [[0.0f32; N_SECTORS]; N_BINS];
        for (gi, garment) in rigid.iter_mut().enumerate() {
            if gi == coat_idx || garment.slot != "top" {
                continue;
            }
            let mut changed = false;
            for (v, p) in garment
                .positions
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .enumerate()
            {
                let aw = side_arm_weight(garment.joints_4[v], garment.weights_4[v]);
                let flagged = (garment.flags.get(v).copied().unwrap_or(0) & sleeve_flag) != 0;
                if aw < 0.08 && !flagged {
                    continue;
                }
                let Some((s, total, closest, r, sec)) = project_arm(*p, arm_p, fore_p, hand_p)
                else {
                    continue;
                };
                if r < 1e-4 || s > coat_max_s + 0.02 * hs {
                    continue;
                }
                let w_arm = if flagged {
                    1.0
                } else {
                    smoothstep(0.08, 0.25, aw)
                };
                let w_cuff = 1.0 - smoothstep(coat_max_s - 0.03 * hs, coat_max_s + 0.01 * hs, s);
                let blend = w_arm * w_cuff;
                let coat_r = sample_bin(&coat_min_r, s, total);
                let b_skin = (((s / total).clamp(0.0, 1.0) * (N_BINS - 1) as f32).round() as usize)
                    .min(N_BINS - 1);
                // Use the exact sector's bare arm radius (blended lightly with
                // immediate angular neighbors) so wider front/back biceps
                // sectors do not inflate the top deltoid tuck cap.
                let s_prev = (sec + N_SECTORS - 1) % N_SECTORS;
                let s_next = (sec + 1) % N_SECTORS;
                let nb_skin_r = skin_sector_r[b_skin][s_prev].max(skin_sector_r[b_skin][s_next]);
                let skin_r = skin_sector_r[b_skin][sec]
                    .max(0.75 * skin_sector_r[b_skin][sec] + 0.25 * nb_skin_r);
                // Keep hidden inner `top` sleeves snug around the arm (within
                // `skin_pad..skin_pad+1.5mm` of bare arm skin) where covered by
                // a coat sleeve so baggy blouse/tunic fabric never blocks
                // tailored coat shoulder/deltoid shaping or pokes through.
                let snug_r = skin_r + skin_pad + 0.0015 * hs;
                let cap_r = (coat_r - tuck_margin).min(snug_r).max(skin_r + skin_pad);
                let mut new_r = r;
                if blend > 1e-4 && coat_r.is_finite() && r > cap_r {
                    new_r = r + (cap_r - r) * blend;
                    let scale = new_r / r;
                    p[0] = closest[0] + (p[0] - closest[0]) * scale;
                    p[1] = closest[1] + (p[1] - closest[1]) * scale;
                    p[2] = closest[2] + (p[2] - closest[2]) * scale;
                    changed = true;
                }
                if s >= 0.05 * hs
                    && s <= coat_max_s
                    && new_r <= 0.105 * hs
                    && (aw >= 0.25 || flagged)
                {
                    let b = (((s / total).clamp(0.0, 1.0) * (N_BINS - 1) as f32).round() as usize)
                        .min(N_BINS - 1);
                    top_sector_r[b][sec] = top_sector_r[b][sec].max(new_r);
                }
            }
            if changed {
                garment.normals = compute_smooth_normals(&garment.positions, &garment.indices);
            }
        }

        // 4. Only expand tight coat sleeve vertices along the cylindrical arm
        //    tube (`s >= 0.055 * hs`, never the deltoid cap!) where a tucked inner
        //    shirt vertex in the same axial bin & angular neighborhood is closer
        //    than `push_margin`. Group by welded UV-seam representatives so
        //    adjacent sleeve/armhole panels expand identically together without
        //    cracking UV seams open.
        let coat = &mut rigid[coat_idx];
        let coat_rep = build_weld_groups(&coat.positions, &coat.normals, 0.0025, false);
        let nv_coat = coat.positions.len() / 3;
        let mut rep_disp = vec![[0.0f32; 3]; nv_coat];
        let mut rep_disp_len = vec![0.0f32; nv_coat];
        let mut coat_changed = false;
        for (v, &p) in coat.positions.as_chunks::<3>().0.iter().enumerate() {
            let aw = side_arm_weight(coat.joints_4[v], coat.weights_4[v]);
            let flagged = (coat.flags.get(v).copied().unwrap_or(0) & sleeve_flag) != 0;
            if aw < 0.30 && !flagged {
                continue;
            }
            let Some((s, total, closest, r, sec)) = project_arm(p, arm_p, fore_p, hand_p) else {
                continue;
            };
            if r < 1e-4 || s < 0.055 * hs || s > coat_max_s {
                continue;
            }
            let b = (((s / total).clamp(0.0, 1.0) * (N_BINS - 1) as f32).round() as usize)
                .min(N_BINS - 1);
            let s_prev = (sec + N_SECTORS - 1) % N_SECTORS;
            let s_next = (sec + 1) % N_SECTORS;
            // Avoid bleeding the wider proximal deltoid bin (`b - 1`) outward
            // onto the upper-arm sleeve transition (`b < 4`), which otherwise
            // creates an angular shoulder-cap step down into the sleeve.
            let b_lo = if b >= 4 { b - 1 } else { b };
            let b_hi = (b + 1).min(N_BINS - 1);
            let mut inner_r = 0.0f32;
            for row in &top_sector_r[b_lo..=b_hi] {
                inner_r = inner_r.max(row[s_prev]).max(row[sec]).max(row[s_next]);
            }
            if inner_r <= 1e-4 {
                continue;
            }
            let target_r = inner_r + push_margin;
            if r < target_r {
                let w_s = smoothstep(0.055 * hs, 0.080 * hs, s);
                let w_a = if flagged {
                    1.0
                } else {
                    smoothstep(0.30, 0.50, aw)
                };
                let delta = (target_r - r) * (w_s * w_a);
                let rep = coat_rep[v];
                if delta > rep_disp_len[rep] {
                    let inv_r = 1.0 / r;
                    rep_disp[rep] = [
                        (p[0] - closest[0]) * inv_r * delta,
                        (p[1] - closest[1]) * inv_r * delta,
                        (p[2] - closest[2]) * inv_r * delta,
                    ];
                    rep_disp_len[rep] = delta;
                    coat_changed = true;
                }
            }
        }
        if coat_changed {
            for (v, p) in coat.positions.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let rep = coat_rep[v];
                if rep_disp_len[rep] > 0.0 {
                    let d = rep_disp[rep];
                    p[0] += d[0];
                    p[1] += d[1];
                    p[2] += d[2];
                }
            }
            coat.normals = compute_smooth_normals(&coat.positions, &coat.indices);
        }
    }
}

/// Smoothly lifts rigid cloak shells over fitted `belt` wardrobe geometry so
/// belt straps/pouches never poke through deep cloak waist pleats.
pub(crate) fn clear_cloak_over_belt(
    garments: &mut FittedGarments,
    wardrobe: &crate::wardrobe::Worn,
    pieces: &[crate::wardrobe::WardrobePiece],
    lod: Lod,
) {
    let mut belt_pts: Vec<([f32; 3], [f32; 3])> = Vec::new();
    for part in &wardrobe.parts {
        if pieces.get(part.piece).is_some_and(|p| p.slot == "belt") {
            let pos_c = part.positions.as_chunks::<3>().0;
            let nrm_c = part.normals.as_chunks::<3>().0;
            for (&p, &n) in pos_c.iter().zip(nrm_c.iter()) {
                let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if nl >= 1e-5 {
                    belt_pts.push((p, [n[0] / nl, n[1] / nl, n[2] / nl]));
                }
            }
        }
    }
    if belt_pts.len() < 4 {
        return;
    }
    for garment in &mut garments.rigid {
        if garment.slot != "cloak" {
            continue;
        }
        if clear_cloak_over_points(
            &mut garment.positions,
            &garment.normals,
            &garment.indices,
            &belt_pts,
            lod,
            0.012,
            0.012,
            true,
        ) {
            garment.normals = compute_smooth_normals(&garment.positions, &garment.indices);
        }
    }
}

/// Smoothly lifts plate shin `greaves` over fitted `boots` wardrobe geometry
/// so boot shafts/cuffs never poke through the front of the greaves, matching
/// Asset Studio `track2-fitter.ts` (where greaves clear boots & trousers).
pub(crate) fn clear_greaves_over_boots(
    garments: &mut FittedGarments,
    wardrobe: &crate::wardrobe::Worn,
    pieces: &[crate::wardrobe::WardrobePiece],
    lod: Lod,
) {
    let mut boot_pts: Vec<([f32; 3], [f32; 3])> = Vec::new();
    for part in &wardrobe.parts {
        if pieces.get(part.piece).is_some_and(|p| p.slot == "boots") {
            let pos_c = part.positions.as_chunks::<3>().0;
            let nrm_c = part.normals.as_chunks::<3>().0;
            for (&p, &n) in pos_c.iter().zip(nrm_c.iter()) {
                let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if nl >= 1e-5 {
                    boot_pts.push((p, [n[0] / nl, n[1] / nl, n[2] / nl]));
                }
            }
        }
    }
    if boot_pts.len() < 4 {
        return;
    }
    for garment in &mut garments.rigid {
        if garment.garment != "greaves" {
            continue;
        }
        // Solidified greaves have outward normals on FLAG_OUTER_SHELL and inward
        // normals on the inner face; flip inner normals so both faces lift outward
        // together while preserving plate thickness.
        let mut outward_normals = garment.normals.clone();
        for (v, &flag) in garment.flags.iter().enumerate() {
            if (flag & FLAG_OUTER_SHELL) == 0 {
                let o = v * 3;
                outward_normals[o] = -outward_normals[o];
                outward_normals[o + 1] = -outward_normals[o + 1];
                outward_normals[o + 2] = -outward_normals[o + 2];
            }
        }
        if clear_cloak_over_points(
            &mut garment.positions,
            &outward_normals,
            &garment.indices,
            &boot_pts,
            lod,
            0.008,
            0.008,
            false,
        ) {
            garment.normals = compute_smooth_normals(&garment.positions, &garment.indices);
        }
    }
}

/// Smoothly lifts cloak vertices along their own smoothed outward surface
/// normals wherever fitted inner torso garments (`top` and `armor`, excluding
/// forearm sleeves) protrude through the cloak. Uses continuous normal-projected
/// penetration with mesh-graph ramp propagation and clamped Laplacian relaxation
/// so the cloak stays one smooth draped surface (no cell stepping, shoulder
/// balloons, or collar slivers) while clearing breastplates, backplates, and
/// tunic shoulders across both `Low` and `Medium` LODs.
fn clear_cloak_over_inner_garments(
    cloak_garment: &str,
    cloak_positions: &mut [f32],
    cloak_normals: &[f32],
    cloak_indices: &[u32],
    inner_garments: &[FittedGarment],
    joint_ids: &[String],
    lod: Lod,
) -> bool {
    let is_arm_joint = |j: u16| -> bool {
        joint_ids
            .get(usize::from(j))
            .is_some_and(|id| crate::bone_map::is_arm_joint(id))
    };

    let mut inner_pts: Vec<([f32; 3], [f32; 3])> = Vec::new();
    for g in inner_garments {
        if g.slot != "top" && g.slot != "armor" {
            continue;
        }
        let pos_c = g.positions.as_chunks::<3>().0;
        let nrm_c = g.normals.as_chunks::<3>().0;
        for (v, (&p, &n)) in pos_c.iter().zip(nrm_c.iter()).enumerate() {
            if (g.flags[v] & (FLAG_SLEEVE_L | FLAG_SLEEVE_R)) != 0 {
                continue;
            }
            // Exclude upper-arm / short-sleeve vertices weighted to arm joints
            // so sleeves never push the cloak's outer shoulder edges sideways.
            let arm_w: f32 = (0..4)
                .filter(|&k| is_arm_joint(g.joints_4[v][k]))
                .map(|k| g.weights_4[v][k])
                .sum();
            if arm_w >= 0.15 {
                continue;
            }
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if nl < 1e-5 {
                continue;
            }
            inner_pts.push((p, [n[0] / nl, n[1] / nl, n[2] / nl]));
        }
    }
    let has_armor = inner_garments.iter().any(|g| g.slot == "armor");
    // Fitted coats (`cloak:coat`) are already draped over cloth shirts in the
    // bundle pack: when no plate armor is worn underneath, use a tailored cloth
    // margin instead of plate-armor shoulder padding so coat shoulders and
    // collars do not float upward by >2 cm.
    let (base_margin, shoulder_margin) = if cloak_garment == "coat" && !has_armor {
        match lod {
            Lod::Medium => (0.006f32, 0.008f32),
            Lod::Low => (0.007f32, 0.010f32),
        }
    } else {
        match lod {
            Lod::Medium => (0.015f32, 0.021f32),
            Lod::Low => (0.016f32, 0.023f32),
        }
    };
    clear_cloak_over_points(
        cloak_positions,
        cloak_normals,
        cloak_indices,
        &inner_pts,
        lod,
        base_margin,
        shoulder_margin,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn clear_cloak_over_points(
    cloak_positions: &mut [f32],
    cloak_normals: &[f32],
    cloak_indices: &[u32],
    inner_pts: &[([f32; 3], [f32; 3])],
    lod: Lod,
    base_margin: f32,
    shoulder_margin: f32,
    clamp_front_inward_x: bool,
) -> bool {
    const BUCKETS: usize = 16;
    const H_MAX: f32 = 0.068;

    let mut y_min = f32::INFINITY;
    let mut y_max = f32::NEG_INFINITY;
    let mut cx = 0.0f32;
    let mut cz = 0.0f32;
    for &(p, _) in inner_pts {
        y_min = y_min.min(p[1]);
        y_max = y_max.max(p[1]);
        cx += p[0];
        cz += p[2];
    }
    if inner_pts.len() < 4 || y_max <= y_min + 1e-3 {
        return false;
    }
    cx /= inner_pts.len() as f32;
    cz /= inner_pts.len() as f32;

    // Partition inner vertices into Y slices so each cloak vertex visits only
    // nearby heights.
    let y_span = y_max - y_min;
    let bucket_of = |y: f32| -> usize {
        let t = ((y - y_min) / y_span).clamp(0.0, 1.0);
        (t * (BUCKETS - 1) as f32).floor() as usize
    };
    let mut buckets: [Vec<([f32; 3], [f32; 3])>; BUCKETS] = std::array::from_fn(|_| Vec::new());
    for &pt in inner_pts {
        buckets[bucket_of(pt.0[1])].push(pt);
    }

    let nv = cloak_positions.len() / 3;
    let pos_chunks = cloak_positions.as_chunks::<3>().0;
    let nrm_chunks = cloak_normals.as_chunks::<3>().0;

    // Weld coincident same-side vertices across UV/pattern seams (within 2.5 mm)
    // so adjacent garment panels (e.g. coat torso and sleeves across the armhole
    // seam) share welded adjacency, smoothed normals, and identical displacements
    // instead of tearing open along UV seams.
    let rep = build_weld_groups(cloak_positions, cloak_normals, 0.0025, true);

    // Build 1-ring welded adjacency so push directions and displacement
    // magnitudes propagate smoothly across both interior edges and UV seams.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut add_edge = |a: usize, b: usize| {
        let ra = rep[a];
        let rb = rep[b];
        if ra != rb {
            if !adj[ra].contains(&rb) {
                adj[ra].push(rb);
            }
            if !adj[rb].contains(&ra) {
                adj[rb].push(ra);
            }
        }
    };
    for tri in cloak_indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        add_edge(a, b);
        add_edge(b, c);
        add_edge(c, a);
    }

    // Accumulate welded initial normals across coincident seam vertices, then
    // smooth push directions across 2 rings BEFORE measuring penetration so
    // folded hem/collar/armhole seam normals align smoothly across panels.
    let mut dirs = vec![[0.0f32; 3]; nv];
    for (v, &n) in nrm_chunks.iter().enumerate() {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-5 {
            let r = rep[v];
            dirs[r][0] += n[0] / len;
            dirs[r][1] += n[1] / len;
            dirs[r][2] += n[2] / len;
        }
    }
    for (v, d) in dirs.iter_mut().enumerate() {
        if rep[v] != v {
            continue;
        }
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len > 1e-5 {
            d[0] /= len;
            d[1] /= len;
            d[2] /= len;
        } else {
            *d = [0.0, 0.0, 0.0];
        }
    }
    let mut dirs_next = vec![[0.0f32; 3]; nv];
    for _ in 0..2 {
        for v in 0..nv {
            if rep[v] != v {
                continue;
            }
            let mut sx = dirs[v][0];
            let mut sy = dirs[v][1];
            let mut sz = dirs[v][2];
            for &nb in &adj[v] {
                sx += dirs[nb][0];
                sy += dirs[nb][1];
                sz += dirs[nb][2];
            }
            let len = (sx * sx + sy * sy + sz * sz).sqrt();
            dirs_next[v] = if len > 1e-5 {
                [sx / len, sy / len, sz / len]
            } else {
                dirs[v]
            };
        }
        std::mem::swap(&mut dirs, &mut dirs_next);
    }

    // Prevent open-front coat/waistcoat lapels (whose edge normals curl inward
    // toward the torso centerline) from being pushed sideways across the chest
    // opening; push them forward (+Z) out over the inner shirt instead.
    if clamp_front_inward_x {
        for v in 0..nv {
            if rep[v] != v {
                continue;
            }
            let rx = pos_chunks[v][0] - cx;
            let rz = pos_chunks[v][2] - cz;
            if rz > 0.02 && rx.abs() > 0.025 && rx * dirs[v][0] < 0.0 {
                let d = [0.0, dirs[v][1], dirs[v][2].max(0.0)];
                let len = (d[1] * d[1] + d[2] * d[2]).sqrt();
                if len > 1e-4 {
                    dirs[v] = [0.0, d[1] / len, d[2] / len];
                } else {
                    dirs[v] = [0.0, 0.0, 1.0];
                }
            }
        }
    }

    let (r_core, r_outer) = match lod {
        Lod::Medium => (0.024f32, 0.074f32),
        Lod::Low => (0.040f32, 0.088f32),
    };
    let r_outer_sq = r_outer * r_outer;
    let inv_falloff = 1.0 / (r_outer - r_core).max(1e-4);
    let shoulder_y0 = y_max - 0.20;
    let shoulder_y1 = y_max - 0.10;
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let mut raw_push = vec![0.0f32; nv];
    let mut any_push = false;

    for v in 0..nv {
        let r = rep[v];
        let p = pos_chunks[v];
        if p[1] < y_min - r_outer || p[1] > y_max + r_outer {
            continue;
        }
        let n = dirs[r];
        if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 0.25 {
            continue;
        }
        // Skip inward-curled edge vertices whose normal faces back across the
        // torso rather than outward (prevents back-cape folds from grabbing the
        // chest/breastplate and blowing outward through the armpit).
        let rx = p[0] - cx;
        let rz = p[2] - cz;
        let r_len = (rx * rx + rz * rz).sqrt();
        if r_len > 1e-3 {
            let r_dot = (rx * n[0] + rz * n[2]) / r_len;
            if r_dot < 0.20 && n[1] < 0.45 {
                continue;
            }
        }
        let margin = base_margin
            + (shoulder_margin - base_margin) * smoothstep(shoulder_y0, shoulder_y1, p[1]);
        let b_lo = bucket_of(p[1] - r_outer);
        let b_hi = bucket_of(p[1] + r_outer);
        let mut need = 0.0f32;
        for bucket in &buckets[b_lo..=b_hi] {
            for &(q, qn) in bucket {
                // Only clear inner faces oriented on the same side of the body
                // (ignores solidified plate inner shells and opposite-side walls
                // while keeping curved shoulder-ridge faces).
                if n[0] * qn[0] + n[1] * qn[1] + n[2] * qn[2] < 0.05 {
                    continue;
                }
                let dx = q[0] - p[0];
                let dy = q[1] - p[1];
                let dz = q[2] - p[2];
                let h = dx * n[0] + dy * n[1] + dz * n[2];
                if h <= -margin || h > H_MAX {
                    continue;
                }
                let d2 = dx * dx + dy * dy + dz * dz;
                let t2 = (d2 - h * h).max(0.0);
                if t2 >= r_outer_sq {
                    continue;
                }
                let wt = if t2 <= r_core * r_core {
                    1.0
                } else {
                    let u = ((t2.sqrt() - r_core) * inv_falloff).clamp(0.0, 1.0);
                    1.0 - u * u * (3.0 - 2.0 * u)
                };
                need = need.max((h + margin) * wt);
            }
        }
        if need > raw_push[r] {
            raw_push[r] = need;
            any_push = true;
        }
    }
    if !any_push {
        return false;
    }

    // Propagate and relax the scalar push field on the welded graph while
    // preserving >= raw_push[r] everywhere: 4 ramp passes spread lifts smoothly
    // into adjacent skirt/collar/sleeve rings, followed by 4 clamped Laplacian
    // passes for smooth curvature.
    let mut push = raw_push.clone();
    let mut push_next = vec![0.0f32; nv];
    for _ in 0..4 {
        for v in 0..nv {
            if rep[v] != v {
                continue;
            }
            if adj[v].is_empty() {
                push_next[v] = push[v];
            } else {
                let avg = adj[v].iter().map(|&nb| push[nb]).sum::<f32>() / adj[v].len() as f32;
                push_next[v] = push[v].max(avg * 0.85);
            }
        }
        std::mem::swap(&mut push, &mut push_next);
    }
    for _ in 0..4 {
        for v in 0..nv {
            if rep[v] != v {
                continue;
            }
            if adj[v].is_empty() {
                push_next[v] = push[v];
            } else {
                let avg = adj[v].iter().map(|&nb| push[nb]).sum::<f32>() / adj[v].len() as f32;
                push_next[v] = (0.5 * push[v] + 0.5 * avg).max(raw_push[v]);
            }
        }
        std::mem::swap(&mut push, &mut push_next);
    }

    for (v, p) in cloak_positions
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        let r = rep[v];
        let amt = push[r];
        if amt > 0.0 {
            let d = dirs[r];
            p[0] += d[0] * amt;
            p[1] += d[1] * amt;
            p[2] += d[2] * amt;
        }
    }
    true
}

/// Compute smooth vertex normals averaged across coincident UV/pattern seam
/// vertices (within `tol` meters) so split cloth panels shade seamlessly across
/// seams after re-posing into T-pose.
pub(crate) fn compute_welded_smooth_normals(
    positions: &[f32],
    indices: &[u32],
    tol: f32,
) -> Vec<f32> {
    let nv = positions.len() / 3;
    let empty_nrm: Vec<f32> = Vec::new();
    let rep = build_weld_groups(positions, &empty_nrm, tol, false);
    let mut accum = vec![[0.0f32; 3]; nv];
    let pos_c = positions.as_chunks::<3>().0;
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= nv || b >= nv || c >= nv {
            continue;
        }
        let pa = pos_c[a];
        let pb = pos_c[b];
        let pc = pos_c[c];
        let ux = pb[0] - pa[0];
        let uy = pb[1] - pa[1];
        let uz = pb[2] - pa[2];
        let vx = pc[0] - pa[0];
        let vy = pc[1] - pa[1];
        let vz = pc[2] - pa[2];
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        for &vi in &[a, b, c] {
            let r = rep[vi];
            accum[r][0] += nx;
            accum[r][1] += ny;
            accum[r][2] += nz;
        }
    }
    let mut out = vec![0.0f32; positions.len()];
    for (v, n_out) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let n = accum[rep[v]];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-8 {
            *n_out = [n[0] / len, n[1] / len, n[2] / len];
        } else {
            *n_out = [0.0, 1.0, 0.0];
        }
    }
    out
}

/// Group coincident vertices (within `tol` meters, and optionally normal dot
/// `> -0.25` when `check_normals` is true) into deterministic equivalence
/// classes `rep[v]` using a spatial hash grid (`O(N)`). Prevents UV/pattern
/// seam tearing across garment panels while keeping back-to-back solidified
/// plate walls distinct when `check_normals` is enabled.
fn build_weld_groups(
    positions: &[f32],
    normals: &[f32],
    tol: f32,
    check_normals: bool,
) -> Vec<usize> {
    use std::collections::HashMap;
    let nv = positions.len() / 3;
    let mut parent: Vec<usize> = (0..nv).collect();
    if nv == 0 || tol <= 0.0 {
        return parent;
    }
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let pos_c = positions.as_chunks::<3>().0;
    let nrm_c = normals.as_chunks::<3>().0;
    let inv_cell = 1.0 / tol;
    let tol_sq = tol * tol;
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(nv);

    for (v, &p) in pos_c.iter().enumerate() {
        let cx = (p[0] * inv_cell).floor() as i32;
        let cy = (p[1] * inv_cell).floor() as i32;
        let cz = (p[2] * inv_cell).floor() as i32;
        let nv_v = nrm_c.get(v).copied().unwrap_or([0.0; 3]);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &u in bucket {
                            let q = pos_c[u];
                            let d2 = (p[0] - q[0]).powi(2)
                                + (p[1] - q[1]).powi(2)
                                + (p[2] - q[2]).powi(2);
                            if d2 > tol_sq {
                                continue;
                            }
                            if check_normals {
                                let nv_u = nrm_c.get(u).copied().unwrap_or([0.0; 3]);
                                let dot = nv_v[0] * nv_u[0] + nv_v[1] * nv_u[1] + nv_v[2] * nv_u[2];
                                let len_v =
                                    nv_v[0] * nv_v[0] + nv_v[1] * nv_v[1] + nv_v[2] * nv_v[2];
                                let len_u =
                                    nv_u[0] * nv_u[0] + nv_u[1] * nv_u[1] + nv_u[2] * nv_u[2];
                                if len_v > 1e-6
                                    && len_u > 1e-6
                                    && dot < -0.25 * (len_v * len_u).sqrt()
                                {
                                    continue;
                                }
                            }
                            let ru = find(&mut parent, u);
                            let rv = find(&mut parent, v);
                            if ru != rv {
                                if ru < rv {
                                    parent[rv] = ru;
                                } else {
                                    parent[ru] = rv;
                                }
                            }
                        }
                    }
                }
            }
        }
        grid.entry((cx, cy, cz)).or_default().push(v);
    }
    for v in 0..nv {
        parent[v] = find(&mut parent, v);
    }
    parent
}

/// Unify skinning weights across coincident UV/pattern seam vertices (within
/// `2.5 mm`) on fitted coats so re-posing from A-pose to T-pose and Mixamo
/// animations move both sides of every armhole and shoulder seam identically.
fn sync_welded_seam_weights(
    positions: &[f32],
    normals: &[f32],
    joints_4: &mut [[u16; 4]],
    weights_4: &mut [[f32; 4]],
    n_joints: usize,
) {
    let rep = build_weld_groups(positions, normals, 0.0025, false);
    let nv = joints_4.len();
    let mut group_counts = vec![0usize; nv];
    for &r in &rep {
        group_counts[r] += 1;
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (v, &r) in rep.iter().enumerate() {
        if group_counts[r] > 1 {
            members[r].push(v);
        }
    }
    let mut accum = vec![0.0f32; n_joints];
    for grp in &members {
        if grp.len() < 2 {
            continue;
        }
        // Skip groups whose weights already match identically.
        let first_j = joints_4[grp[0]];
        let first_w = weights_4[grp[0]];
        let all_same = grp[1..].iter().all(|&v| {
            joints_4[v] == first_j && (0..4).all(|k| (weights_4[v][k] - first_w[k]).abs() < 1e-4)
        });
        if all_same {
            continue;
        }
        accum.fill(0.0);
        for &v in grp {
            for k in 0..4 {
                let w = weights_4[v][k];
                let ji = usize::from(joints_4[v][k]);
                if w > 1e-6 && ji < n_joints {
                    accum[ji] += w;
                }
            }
        }
        let mut top_j = [0u16; 4];
        let mut top_w = [0.0f32; 4];
        for (ji, &w) in accum.iter().enumerate() {
            if w <= 1e-6 {
                continue;
            }
            if let Some(s) = top_w.iter().position(|&tw| w > tw) {
                for shift in (s + 1..4).rev() {
                    top_j[shift] = top_j[shift - 1];
                    top_w[shift] = top_w[shift - 1];
                }
                top_j[s] = ji as u16;
                top_w[s] = w;
            }
        }
        let sum: f32 = top_w.iter().sum();
        if sum > 1e-6 {
            for w in &mut top_w {
                *w /= sum;
            }
            for &v in grp {
                joints_4[v] = top_j;
                weights_4[v] = top_w;
            }
        }
    }
}

/// Give `skirt:long` a gentle outward A-line hem flare below the upper hip so
/// long skirts drape softly outward at the ankles instead of tapering inward
/// like a narrow barrel/tube below the knees.
fn flare_long_skirt_hem(positions: &mut [f32]) -> bool {
    let pts = positions.as_chunks::<3>().0;
    if pts.len() < 8 {
        return false;
    }
    let mut y_min = f32::INFINITY;
    let mut y_max = f32::NEG_INFINITY;
    for p in pts {
        y_min = y_min.min(p[1]);
        y_max = y_max.max(p[1]);
    }
    let span = y_max - y_min;
    if span < 0.35 {
        return false;
    }
    // Center XZ from the upper waist/hip band so asymmetric walk/drape hems
    // flare symmetrically around the body axis.
    let mut cx = 0.0f32;
    let mut cz = 0.0f32;
    let mut n = 0usize;
    let upper_cut = y_max - 0.25 * span;
    for p in pts {
        if p[1] >= upper_cut {
            cx += p[0];
            cz += p[2];
            n += 1;
        }
    }
    if n == 0 {
        return false;
    }
    cx /= n as f32;
    cz /= n as f32;

    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut changed = false;
    for p in positions.as_chunks_mut::<3>().0.iter_mut() {
        let drop = ((y_max - p[1]) / span).clamp(0.0, 1.0);
        if drop <= 0.40 {
            continue;
        }
        let f = smoothstep(0.40, 1.0, drop);
        let scale = 1.0 + 0.26 * f.powf(1.30);
        p[0] = cx + (p[0] - cx) * scale;
        p[2] = cz + (p[2] - cz) * scale;
        changed = true;
    }
    changed
}

/// Tuck a fitted `shirt` (blouse/bodice) cleanly inside a layered `skirt`
/// waistband below the waist instead of lifting its lower hem outside the
/// skirt: pulls the waist transition ring smoothly inside the skirt waistband
/// (clamped outside bare skin), culls lower shirt-tail triangles strictly below
/// the tuck flange (`skirt_top_y - 0.035 * hs`), and clamps surviving border
/// vertices to the tuck flange so no untucked smock panel hangs below the belt.
fn tuck_shirt_into_skirt(
    shirt_positions: &mut [f32],
    shirt_indices: &mut Vec<u32>,
    shirt_flags: &[u8],
    inner_garments: &[FittedGarment],
    skin_positions: &[f32],
    body_h: f32,
) -> bool {
    let Some(skirt) = inner_garments
        .iter()
        .find(|g| g.slot == "bottom" && g.garment == "skirt")
    else {
        return false;
    };
    let skirt_pts = skirt.positions.as_chunks::<3>().0;
    if skirt_pts.len() < 4 {
        return false;
    }
    let hs = (body_h / 1.68).max(0.5);
    let mut skirt_top_y = f32::NEG_INFINITY;
    for p in skirt_pts {
        skirt_top_y = skirt_top_y.max(p[1]);
    }
    let band_lo = skirt_top_y - 0.08 * hs;
    let mut cx = 0.0f32;
    let mut cz = 0.0f32;
    let mut n = 0usize;
    for p in skirt_pts {
        if p[1] >= band_lo {
            cx += p[0];
            cz += p[2];
            n += 1;
        }
    }
    if n == 0 {
        return false;
    }
    cx /= n as f32;
    cz /= n as f32;

    // Measure skirt waistband inner radius and bare skin max radius per 16
    // angular sectors around `(cx, cz)` near `skirt_top_y`.
    const N_SEC: usize = 16;
    let mut skirt_min_r = [f32::INFINITY; N_SEC];
    let mut skin_max_r = [0.0f32; N_SEC];
    let sector_of = |dx: f32, dz: f32| -> usize {
        let frac = (dz.atan2(dx) + std::f32::consts::PI) / std::f32::consts::TAU;
        ((frac * N_SEC as f32).floor() as usize) % N_SEC
    };
    for p in skirt_pts {
        if p[1] >= band_lo {
            let dx = p[0] - cx;
            let dz = p[2] - cz;
            let r = (dx * dx + dz * dz).sqrt();
            if r > 0.02 {
                let s = sector_of(dx, dz);
                skirt_min_r[s] = skirt_min_r[s].min(r);
            }
        }
    }
    let avg_skirt_r = {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for &r in &skirt_min_r {
            if r.is_finite() {
                sum += r;
                cnt += 1;
            }
        }
        if cnt > 0 {
            sum / cnt as f32
        } else {
            0.12 * hs
        }
    };
    for r in &mut skirt_min_r {
        if !r.is_finite() {
            *r = avg_skirt_r;
        }
    }
    for p in skin_positions.as_chunks::<3>().0 {
        if p[1] >= skirt_top_y - 0.08 * hs && p[1] <= skirt_top_y + 0.04 * hs {
            let dx = p[0] - cx;
            let dz = p[2] - cz;
            if dx.abs() < 0.24 * hs {
                let r = (dx * dx + dz * dz).sqrt();
                let s = sector_of(dx, dz);
                skin_max_r[s] = skin_max_r[s].max(r);
            }
        }
    }

    let tuck_y = skirt_top_y - 0.035 * hs;
    let ease_hi = skirt_top_y + 0.028 * hs;
    let arm_x_gate = 0.23 * hs;
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let nv = shirt_positions.len() / 3;
    let mut is_torso_below = vec![false; nv];
    let mut changed = false;

    for (v, p) in shirt_positions
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        let flagged_sleeve =
            (shirt_flags.get(v).copied().unwrap_or(0) & (FLAG_SLEEVE_L | FLAG_SLEEVE_R)) != 0;
        if flagged_sleeve {
            continue;
        }
        let dx = p[0] - cx;
        if dx.abs() > arm_x_gate {
            continue;
        }
        if p[1] < tuck_y {
            is_torso_below[v] = true;
        }
        if p[1] <= ease_hi {
            let dz = p[2] - cz;
            let r = (dx * dx + dz * dz).sqrt();
            if r > 1e-4 {
                let s = sector_of(dx, dz);
                let target_r = (skirt_min_r[s] - 0.009 * hs).max(skin_max_r[s] + 0.002 * hs);
                if r > target_r {
                    let w = 1.0 - smoothstep(skirt_top_y - 0.012 * hs, ease_hi, p[1]);
                    let new_r = r + (target_r - r) * w;
                    let scale = new_r / r;
                    p[0] = cx + dx * scale;
                    p[2] = cz + dz * scale;
                    changed = true;
                }
            }
        }
    }

    // Cull triangles whose vertices are all non-sleeve torso vertices strictly
    // below the tucked waistband flange, then lift any remaining below-flange
    // border vertices up to `tuck_y` so coarse Low-LOD triangles never dangle
    // out below the skirt waistband.
    let mut kept = Vec::with_capacity(shirt_indices.len());
    for tri in shirt_indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if is_torso_below[a] && is_torso_below[b] && is_torso_below[c] {
            changed = true;
            continue;
        }
        kept.extend_from_slice(tri);
    }
    if kept.len() != shirt_indices.len() {
        *shirt_indices = kept;
    }
    for &idx in shirt_indices.iter() {
        let v = idx as usize;
        if is_torso_below[v] {
            let o = v * 3;
            if shirt_positions[o + 1] < tuck_y {
                shirt_positions[o + 1] = tuck_y;
                changed = true;
            }
        }
    }
    changed
}

/// Soften `cloak:coat`'s boxy upper-shoulder shelf, protruding upper-back yoke,
/// and oversized deltoid/upper-arm cap when worn without plate armor underneath:
/// 1. Gently settles covered outer-shoulder loft on hidden inner `top` shells
///    toward bare skin (`+5.5 mm`) so baggy inner blouses never prop up the
///    coat's outer shoulder corners while staying safely clear of bare skin.
/// 2. Pulls excessive baggy radial loft on the spherical deltoid cap and
///    upper-arm sleeve (`s in [-0.048 * hs, 0.92 * l1]`) smoothly inward
///    toward a tailored clearance over arm-only bare skin and tucked inner
///    `top` sleeves (eliminating the square shoulder-pad protrusion and angular
///    step down into the sleeve when arms hang down in idle/walk poses).
/// 3. Settles excessive upper-shoulder loft (`-up`) and height-local protruding
///    upper-back / rear-collar ledge (`+front`) in the spine's anatomical
///    `(right, up, back)` frame so MPFB2's A-pose spine lean never rotates a
///    forward pull upward or a shoulder drop backward when `fit_rest` re-poses
///    into Mixamo T-pose. Welded UV-seam vertices move identically together.
fn soften_coat_shoulder_shelf(
    rigid: &mut [FittedGarment],
    skin_positions: &[f32],
    skin_regions: &[u8],
    joint_ids: &[String],
    joint_rest_positions: &[[f32; 3]],
    body_h: f32,
    lod: Lod,
) -> bool {
    let Some(coat_idx) = rigid
        .iter()
        .position(|g| g.slot == "cloak" && g.garment == "coat")
    else {
        return false;
    };
    let find_idx = |name: &str| -> Option<u16> { crate::bone_map::find_joint(joint_ids, name) };
    let find_pos = |name: &str| -> Option<[f32; 3]> {
        let idx = usize::from(crate::bone_map::find_joint(joint_ids, name)?);
        joint_rest_positions.get(idx).copied()
    };
    let (Some(spine2), Some(neck), Some(l_arm), Some(r_arm)) = (
        find_pos("mixamorig:Spine2"),
        find_pos("mixamorig:Neck"),
        find_pos("mixamorig:LeftArm"),
        find_pos("mixamorig:RightArm"),
    ) else {
        return false;
    };
    let hs = (body_h / 1.68).max(0.5);
    let has_regions = skin_regions.len() == skin_positions.len() / 3;
    let arm_y = 0.5 * (l_arm[1] + r_arm[1]);
    let arm_x = 0.5 * (l_arm[0].abs() + r_arm[0].abs());
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    // Build spine-aligned anatomical torso frame `(right, up, back)` where
    // `up = normalize(neck - spine2)` and `back` points posteriorly perpendicular
    // to `up` and `right`, making upper-shoulder and upper-back settling
    // invariant to MPFB2 A-pose spine tilt before `fit_rest`.
    let up_raw = [
        neck[0] - spine2[0],
        neck[1] - spine2[1],
        neck[2] - spine2[2],
    ];
    let up_len = (up_raw[0] * up_raw[0] + up_raw[1] * up_raw[1] + up_raw[2] * up_raw[2]).sqrt();
    let up = if up_len > 1e-4 {
        [up_raw[0] / up_len, up_raw[1] / up_len, up_raw[2] / up_len]
    } else {
        [0.0, 1.0, 0.0]
    };
    // `right = +X` orthogonalized against `up`; `front = cross(right, up) ≈ +Z`.
    let rx_dot = up[0];
    let r_raw = [1.0 - rx_dot * up[0], -rx_dot * up[1], -rx_dot * up[2]];
    let r_len = (r_raw[0] * r_raw[0] + r_raw[1] * r_raw[1] + r_raw[2] * r_raw[2]).sqrt();
    let right = if r_len > 1e-4 {
        [r_raw[0] / r_len, r_raw[1] / r_len, r_raw[2] / r_len]
    } else {
        [1.0, 0.0, 0.0]
    };
    // `front = cross(right, up)` -> `(1,0,0) x (0,1,0) = (0,0,1)`, so `back = -front`.
    let front = [
        right[1] * up[2] - right[2] * up[1],
        right[2] * up[0] - right[0] * up[2],
        right[0] * up[1] - right[1] * up[0],
    ];
    let back = [-front[0], -front[1], -front[2]];
    let to_torso = |p: [f32; 3]| -> (f32, f32, f32) {
        let d = [p[0] - spine2[0], p[1] - spine2[1], p[2] - spine2[2]];
        let lat = d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
        let u = d[0] * up[0] + d[1] * up[1] + d[2] * up[2];
        let b = d[0] * back[0] + d[1] * back[1] + d[2] * back[2];
        (lat, u, b)
    };
    let (_, neck_u, _) = to_torso(neck);
    let (_, arm_u_l, _) = to_torso(l_arm);
    let (_, arm_u_r, _) = to_torso(r_arm);
    let arm_u = 0.5 * (arm_u_l + arm_u_r);

    let mut any_changed = false;

    // --- Pass 0: Settle covered outer-shoulder loft on hidden inner `top` ---
    // Only touches vertices covered by the coat shoulder yoke (`|lat| >= 0.105 * hs`),
    // never the open front chest neckline, pulling excess blouse shoulder puffiness
    // down to `skin_u + 5.5 mm` so the coat can drape close to the natural shoulder.
    const N_X: usize = 14;
    const N_U: usize = 8;
    let x_lo = 0.0f32;
    let x_hi = (arm_x + 0.12 * hs).max(0.30 * hs);
    let u_lo = arm_u - 0.11 * hs;
    let u_hi = neck_u + 0.12 * hs;
    let x_bin = |ax: f32| -> usize {
        (((ax - x_lo) / (x_hi - x_lo)).clamp(0.0, 1.0) * (N_X - 1) as f32).round() as usize
    };
    let u_bin = |u: f32| -> usize {
        (((u - u_lo) / (u_hi - u_lo)).clamp(0.0, 1.0) * (N_U - 1) as f32).round() as usize
    };
    let mut skin_u_max = [f32::NEG_INFINITY; N_X];
    for (v, &p) in skin_positions.as_chunks::<3>().0.iter().enumerate() {
        if has_regions
            && matches!(
                skin_regions[v],
                crate::morph::REGION_HEAD | crate::morph::REGION_NECK
            )
        {
            continue;
        }
        let (lat, u, _) = to_torso(p);
        let ax = lat.abs();
        if ax > x_hi || u < u_lo || u > u_hi {
            continue;
        }
        if !has_regions && ax < 0.115 * hs && u > neck_u + 0.015 * hs {
            continue;
        }
        let bx = x_bin(ax);
        skin_u_max[bx] = skin_u_max[bx].max(u);
    }
    for bx in 1..N_X {
        if !skin_u_max[bx].is_finite() {
            skin_u_max[bx] = skin_u_max[bx - 1];
        }
    }
    for bx in (0..N_X - 1).rev() {
        if !skin_u_max[bx].is_finite() {
            skin_u_max[bx] = skin_u_max[bx + 1];
        }
    }
    for (gi, g) in rigid.iter_mut().enumerate() {
        if gi == coat_idx || g.slot != "top" {
            continue;
        }
        let mut top_changed = false;
        for p in g.positions.as_chunks_mut::<3>().0.iter_mut() {
            let (lat, u, _) = to_torso(*p);
            let ax = lat.abs();
            if ax < 0.095 * hs || ax > arm_x + 0.14 * hs {
                continue;
            }
            let ceiling = skin_u_max[x_bin(ax)];
            let target_u = ceiling + 0.0040 * hs;
            if ceiling.is_finite() && u > target_u {
                let w_x = smoothstep(0.095 * hs, 0.130 * hs, ax)
                    * (1.0 - smoothstep(arm_x + 0.08 * hs, arm_x + 0.14 * hs, ax));
                let w_u = smoothstep(arm_u - 0.020 * hs, arm_u + 0.020 * hs, u);
                let du = (u - target_u).min(0.028 * hs) * (0.95 * w_x * w_u);
                if du > 1e-4 {
                    p[0] -= up[0] * du;
                    p[1] -= up[1] * du;
                    p[2] -= up[2] * du;
                    top_changed = true;
                }
            }
        }
        if top_changed {
            g.normals = compute_smooth_normals(&g.positions, &g.indices);
        }
    }

    // --- Pass A: Tailor oversized spherical deltoid cap & upper-arm sleeve radially ---
    // Covers `s in [-0.048 * hs, 0.92 * l1]` along each arm so both the top of
    // the A-pose deltoid (`s < 0`, projecting radially onto `arm_p` like a
    // spherical cap) and the upper-arm sleeve tube (`s > 0`) hug cleanly within
    // `10-13 mm` of arm-only bare skin and tucked inner `top` sleeves.
    const A_BINS: usize = 10;
    const A_SECS: usize = 8;
    let sleeve_cap_margin = match lod {
        Lod::Low => 0.0105 * hs,
        Lod::Medium => 0.0085 * hs,
    };
    for (arm_n, fore_n, hand_n, arm_region, hand_region) in [
        (
            "mixamorig:LeftArm",
            "mixamorig:LeftForeArm",
            "mixamorig:LeftHand",
            crate::morph::REGION_ARM_L,
            crate::morph::REGION_HAND_L,
        ),
        (
            "mixamorig:RightArm",
            "mixamorig:RightForeArm",
            "mixamorig:RightHand",
            crate::morph::REGION_ARM_R,
            crate::morph::REGION_HAND_R,
        ),
    ] {
        let is_left = arm_region == crate::morph::REGION_ARM_L;
        let side_aw = |js: [u16; 4], ws: [f32; 4]| -> f32 {
            (0..4)
                .filter(|&k| {
                    joint_ids
                        .get(usize::from(js[k]))
                        .is_some_and(|id| crate::bone_map::is_side_arm_joint(id, is_left))
                })
                .map(|k| ws[k])
                .sum()
        };
        let (Some(arm_j), Some(fore_j), Some(_hand_j)) =
            (find_idx(arm_n), find_idx(fore_n), find_idx(hand_n))
        else {
            continue;
        };
        let (Some(&arm_p), Some(&fore_p)) = (
            joint_rest_positions.get(usize::from(arm_j)),
            joint_rest_positions.get(usize::from(fore_j)),
        ) else {
            continue;
        };
        let u_arm = [
            fore_p[0] - arm_p[0],
            fore_p[1] - arm_p[1],
            fore_p[2] - arm_p[2],
        ];
        let l1 = (u_arm[0] * u_arm[0] + u_arm[1] * u_arm[1] + u_arm[2] * u_arm[2]).sqrt();
        if l1 < 0.08 * hs {
            continue;
        }
        let ax_v = [u_arm[0] / l1, u_arm[1] / l1, u_arm[2] / l1];
        let e1_r = [ax_v[1], -ax_v[0], 0.0];
        let e1_l = (e1_r[0] * e1_r[0] + e1_r[1] * e1_r[1]).sqrt();
        let e1 = if e1_l > 1e-4 {
            [e1_r[0] / e1_l, e1_r[1] / e1_l, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e2 = [
            ax_v[1] * e1[2] - ax_v[2] * e1[1],
            ax_v[2] * e1[0] - ax_v[0] * e1[2],
            ax_v[0] * e1[1] - ax_v[1] * e1[0],
        ];
        let side_sign = arm_p[0].signum();
        let proj = |p: [f32; 3]| -> Option<(f32, [f32; 3], f32, usize, usize)> {
            if p[0] * side_sign < (arm_x - 0.065 * hs).max(0.09 * hs) {
                return None;
            }
            let v = [p[0] - arm_p[0], p[1] - arm_p[1], p[2] - arm_p[2]];
            let s = v[0] * ax_v[0] + v[1] * ax_v[1] + v[2] * ax_v[2];
            if s < -0.050 * hs || s > l1 {
                return None;
            }
            let s_clamped = s.clamp(0.0, l1);
            let closest = [
                arm_p[0] + s_clamped * ax_v[0],
                arm_p[1] + s_clamped * ax_v[1],
                arm_p[2] + s_clamped * ax_v[2],
            ];
            let rv = [p[0] - closest[0], p[1] - closest[1], p[2] - closest[2]];
            let r = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt();
            if r < 1e-4 || r > 0.145 * hs {
                return None;
            }
            let px = rv[0] * e1[0] + rv[1] * e1[1] + rv[2] * e1[2];
            let py = rv[0] * e2[0] + rv[1] * e2[1] + rv[2] * e2[2];
            let b = ((s_clamped / l1 * (A_BINS - 1) as f32).round() as usize).min(A_BINS - 1);
            let frac = (py.atan2(px) + std::f32::consts::PI) / std::f32::consts::TAU;
            let sec = ((frac * A_SECS as f32).floor() as usize) % A_SECS;
            Some((s, closest, r, b, sec))
        };

        // Measure arm-only bare skin + tucked `top` sleeve max radius per (bin, sector).
        let mut inner_r = [[0.0f32; A_SECS]; A_BINS];
        for (v, &p) in skin_positions.as_chunks::<3>().0.iter().enumerate() {
            if has_regions {
                let reg = skin_regions[v];
                if reg != arm_region && reg != hand_region {
                    continue;
                }
            } else if p[0] * side_sign < arm_p[0].abs() - 0.02 * hs {
                continue;
            }
            if let Some((_, _, r, b, sec)) = proj(p) {
                if r <= 0.078 * hs {
                    inner_r[b][sec] = inner_r[b][sec].max(r);
                }
            }
        }
        for (gi, g) in rigid.iter().enumerate() {
            if gi == coat_idx || g.slot != "top" {
                continue;
            }
            for (v, &p) in g.positions.as_chunks::<3>().0.iter().enumerate() {
                let aw = side_aw(g.joints_4[v], g.weights_4[v]);
                let is_outer_sh =
                    p[0] * side_sign >= arm_x - 0.03 * hs && p[1] >= arm_y - 0.01 * hs;
                if aw < 0.20 && !is_outer_sh {
                    continue;
                }
                if let Some((_, _, r, b, sec)) = proj(p) {
                    if r <= 0.088 * hs {
                        inner_r[b][sec] = inner_r[b][sec].max(r);
                    }
                }
            }
        }
        for row in &mut inner_r {
            let row_max = row.iter().copied().fold(0.0f32, f32::max);
            if row_max > 0.0 {
                for cell in row.iter_mut() {
                    if *cell == 0.0 {
                        *cell = row_max;
                    }
                }
            }
        }
        for b in 1..A_BINS {
            let prev = inner_r[b - 1];
            for (cell, &p_val) in inner_r[b].iter_mut().zip(prev.iter()) {
                if *cell == 0.0 {
                    *cell = p_val;
                }
            }
        }
        for b in (0..A_BINS - 1).rev() {
            let next = inner_r[b + 1];
            for (cell, &n_val) in inner_r[b].iter_mut().zip(next.iter()) {
                if *cell == 0.0 {
                    *cell = n_val;
                }
            }
        }

        let coat = &mut rigid[coat_idx];
        let rep = build_weld_groups(&coat.positions, &coat.normals, 0.0025, false);
        let nv = coat.positions.len() / 3;
        let mut pull = vec![[0.0f32; 3]; nv];
        let mut pull_len = vec![0.0f32; nv];
        let mut side_changed = false;

        for (v, &p) in coat.positions.as_chunks::<3>().0.iter().enumerate() {
            let aw = side_aw(coat.joints_4[v], coat.weights_4[v]);
            let is_deltoid_cap =
                p[0] * side_sign >= arm_x - 0.055 * hs && p[1] >= arm_y - 0.015 * hs;
            if aw < 0.14 && !is_deltoid_cap {
                continue;
            }
            let Some((s, closest, r, b, sec)) = proj(p) else {
                continue;
            };
            if s > 0.94 * l1 {
                continue;
            }
            // Skip only the deep lower armpit crease so underarm drape stays roomy.
            let rv_up = (p[0] - closest[0]) * up[0]
                + (p[1] - closest[1]) * up[1]
                + (p[2] - closest[2]) * up[2];
            if rv_up < -0.025 * hs {
                continue;
            }
            let s_prev = (sec + A_SECS - 1) % A_SECS;
            let s_next = (sec + 1) % A_SECS;
            // Weight the exact sector strongly so wider front/back biceps
            // sectors do not keep the top deltoid cap inflated.
            let nb_inner = inner_r[b][s_prev].max(inner_r[b][s_next]);
            let local_inner = inner_r[b][sec].max(0.70 * inner_r[b][sec] + 0.30 * nb_inner);
            if local_inner <= 1e-4 {
                continue;
            }
            let cap_r = local_inner + sleeve_cap_margin;
            if r > cap_r {
                let w_s = smoothstep(-0.055 * hs, -0.010 * hs, s)
                    * (1.0 - smoothstep(0.65 * l1, 0.94 * l1, s));
                let w_a = if is_deltoid_cap {
                    smoothstep(arm_x - 0.055 * hs, arm_x - 0.015 * hs, p[0] * side_sign)
                        .max(smoothstep(0.14, 0.35, aw))
                } else {
                    smoothstep(0.14, 0.35, aw)
                };
                let w_y = smoothstep(-0.025 * hs, 0.010 * hs, rv_up);
                let excess = (r - cap_r).min(0.045 * hs);
                let delta = excess * 0.96 * w_s * w_a * w_y;
                let g = rep[v];
                if delta > pull_len[g] {
                    let inv_r = 1.0 / r;
                    pull[g] = [
                        -(p[0] - closest[0]) * inv_r * delta,
                        -(p[1] - closest[1]) * inv_r * delta,
                        -(p[2] - closest[2]) * inv_r * delta,
                    ];
                    pull_len[g] = delta;
                    side_changed = true;
                }
            }
        }
        if side_changed {
            for (v, p) in coat.positions.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let g = rep[v];
                if pull_len[g] > 0.0 {
                    let d = pull[g];
                    p[0] += d[0];
                    p[1] += d[1];
                    p[2] += d[2];
                }
            }
            any_changed = true;
        }
    }

    // --- Pass B: Settle upper-shoulder (`-up`) and upper-back (`+front`) shelf ---
    // Measured and displaced strictly in the spine's anatomical `(right, up, back)`
    // frame so `fit_rest` never tilts a forward pull upward or a shoulder drop backward.
    let mut inner_u_max = [f32::NEG_INFINITY; N_X];
    let mut inner_b_max = [[f32::NEG_INFINITY; N_U]; N_X];
    let mut record_inner = |pts: &[f32], is_skin: bool| {
        for (v, &p) in pts.as_chunks::<3>().0.iter().enumerate() {
            if is_skin
                && has_regions
                && matches!(
                    skin_regions[v],
                    crate::morph::REGION_HEAD | crate::morph::REGION_NECK
                )
            {
                continue;
            }
            let (lat, u, b) = to_torso(p);
            let ax = lat.abs();
            if ax > x_hi || u < u_lo || u > u_hi {
                continue;
            }
            if is_skin && !has_regions && ax < 0.115 * hs && u > neck_u + 0.015 * hs {
                continue;
            }
            let bx = x_bin(ax);
            let bu = u_bin(u);
            inner_u_max[bx] = inner_u_max[bx].max(u);
            inner_b_max[bx][bu] = inner_b_max[bx][bu].max(b);
        }
    };
    record_inner(skin_positions, true);
    for (gi, g) in rigid.iter().enumerate() {
        if gi != coat_idx && g.slot == "top" {
            record_inner(&g.positions, false);
        }
    }
    for bx in 1..N_X {
        if !inner_u_max[bx].is_finite() {
            inner_u_max[bx] = inner_u_max[bx - 1];
        }
    }
    for bx in (0..N_X - 1).rev() {
        if !inner_u_max[bx].is_finite() {
            inner_u_max[bx] = inner_u_max[bx + 1];
        }
    }
    for row in &mut inner_b_max {
        for bu in 1..N_U {
            if !row[bu].is_finite() {
                row[bu] = row[bu - 1];
            }
        }
        for bu in (0..N_U - 1).rev() {
            if !row[bu].is_finite() {
                row[bu] = row[bu + 1];
            }
        }
    }
    for bx in 1..N_X {
        let prev = inner_b_max[bx - 1];
        for (cell, &p_val) in inner_b_max[bx].iter_mut().zip(prev.iter()) {
            if !cell.is_finite() {
                *cell = p_val;
            }
        }
    }
    for bx in (0..N_X - 1).rev() {
        let next = inner_b_max[bx + 1];
        for (cell, &n_val) in inner_b_max[bx].iter_mut().zip(next.iter()) {
            if !cell.is_finite() {
                *cell = n_val;
            }
        }
    }

    let coat = &mut rigid[coat_idx];
    let rep = build_weld_groups(&coat.positions, &coat.normals, 0.0025, false);
    let nv = coat.positions.len() / 3;

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for tri in coat.indices.as_chunks::<3>().0 {
        let (ra, rb, rc) = (
            rep[tri[0] as usize],
            rep[tri[1] as usize],
            rep[tri[2] as usize],
        );
        for (u, v) in [(ra, rb), (rb, rc), (rc, ra)] {
            if u != v {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                }
                if !adj[v].contains(&u) {
                    adj[v].push(u);
                }
            }
        }
    }

    // Store anatomical scalar displacements `(du <= 0 along up, db <= 0 along back)`.
    let mut disp_ub = vec![[0.0f32; 2]; nv];
    let mut pass_b_changed = false;
    let shoulder_u_margin = match lod {
        Lod::Low => 0.0105 * hs,
        Lod::Medium => 0.0090 * hs,
    };
    let back_margin = match lod {
        Lod::Low => 0.0130 * hs,
        Lod::Medium => 0.0120 * hs,
    };

    for (v, &p) in coat.positions.as_chunks::<3>().0.iter().enumerate() {
        let r = rep[v];
        if r != v {
            continue;
        }
        let (lat, u, b) = to_torso(p);
        let ax = lat.abs();
        if ax > x_hi {
            continue;
        }
        let bx = x_bin(ax);
        let bu = u_bin(u);

        // 1. Settle excessive upper-shoulder loft (`-up`) across the shoulder
        //    slope from outer collar base to outer deltoid (`ax >= 0.050 * hs`).
        let ceiling = inner_u_max[bx];
        if ceiling.is_finite() && ax >= 0.050 * hs {
            let target_u = ceiling + shoulder_u_margin;
            if u > target_u {
                let w_x = smoothstep(0.050 * hs, 0.095 * hs, ax)
                    * (1.0 - smoothstep(arm_x + 0.045 * hs, x_hi, ax));
                let w_u = smoothstep(arm_u - 0.020 * hs, arm_u + 0.025 * hs, u);
                let excess = (u - target_u).min(0.048 * hs);
                let du = -excess * 0.95 * w_x * w_u;
                if du.abs() > 1e-4 {
                    disp_ub[r][0] = du;
                    pass_b_changed = true;
                }
            }
        }

        // 2. Pull the height-local protruding upper-back / rear-collar ledge
        //    smoothly forward (`-back`) toward the inner upper-back surface.
        let back_lim = inner_b_max[bx][bu];
        if back_lim.is_finite() && b > 0.020 * hs {
            let target_b = back_lim + back_margin;
            if b > target_b {
                let w_u = smoothstep(arm_u - 0.09 * hs, arm_u + 0.01 * hs, u);
                let w_x = 1.0 - smoothstep(arm_x - 0.005 * hs, arm_x + 0.08 * hs, ax);
                let excess = (b - target_b).min(0.048 * hs);
                let db = -excess * 0.94 * w_u * w_x;
                if db.abs() > 1e-4 {
                    disp_ub[r][1] = db;
                    pass_b_changed = true;
                }
            }
        }
    }

    if pass_b_changed {
        let mut disp_next = vec![[0.0f32; 2]; nv];
        for _ in 0..2 {
            for v in 0..nv {
                if rep[v] != v {
                    continue;
                }
                if adj[v].is_empty() {
                    disp_next[v] = disp_ub[v];
                } else {
                    let n = adj[v].len() as f32;
                    let mut su = 0.0f32;
                    let mut sb = 0.0f32;
                    for &nb in &adj[v] {
                        su += disp_ub[nb][0];
                        sb += disp_ub[nb][1];
                    }
                    // Gentle 20% neighbor smoothing feathers transitions while
                    // never pushing a vertex deeper than its own settled bound.
                    let au = 0.80 * disp_ub[v][0] + 0.20 * (su / n);
                    let ab = 0.80 * disp_ub[v][1] + 0.20 * (sb / n);
                    disp_next[v] = [au.max(disp_ub[v][0]), ab.max(disp_ub[v][1])];
                }
            }
            std::mem::swap(&mut disp_ub, &mut disp_next);
        }
        for (v, p) in coat.positions.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let [du, db] = disp_ub[rep[v]];
            if du != 0.0 || db != 0.0 {
                p[0] += up[0] * du + back[0] * db;
                p[1] += up[1] * du + back[1] * db;
                p[2] += up[2] * du + back[2] * db;
            }
        }
        any_changed = true;
    }

    if any_changed {
        coat.normals = compute_smooth_normals(&coat.positions, &coat.indices);
    }
    any_changed
}

/// Unfold self-overlapping underarm gusset Z-folds on `cloak:coat` beneath the
/// proximal sleeve/torso join so re-posing into T-pose yields a continuous,
/// outward-facing underarm silhouette without protruding triangular flaps.
///
/// Operates on welded UV-seam groups (`build_weld_groups`) so panel boundaries
/// stay tightly sealed: pulls extreme hanging underarm pockets (`r > inner + 18mm`)
/// inward toward the sleeve capsule, runs weighted Laplacian relaxation across
/// the underarm crease, and clamps every relaxed vertex outside the measured
/// arm-only bare skin and tucked inner `top` envelope.
fn smooth_coat_underarm_folds(
    rigid: &mut [FittedGarment],
    skin_positions: &[f32],
    skin_regions: &[u8],
    joint_ids: &[String],
    joint_rest_positions: &[[f32; 3]],
    body_h: f32,
    lod: Lod,
) -> bool {
    const U_BINS: usize = 10;
    const U_SECS: usize = 8;

    let Some(coat_idx) = rigid
        .iter()
        .position(|g| g.slot == "cloak" && g.garment == "coat")
    else {
        return false;
    };
    let find_idx = |name: &str| -> Option<u16> { crate::bone_map::find_joint(joint_ids, name) };
    let find_pos = |name: &str| -> Option<[f32; 3]> {
        let idx = usize::from(crate::bone_map::find_joint(joint_ids, name)?);
        joint_rest_positions.get(idx).copied()
    };
    let (Some(spine2), Some(neck)) = (find_pos("mixamorig:Spine2"), find_pos("mixamorig:Neck"))
    else {
        return false;
    };
    let up_raw = [
        neck[0] - spine2[0],
        neck[1] - spine2[1],
        neck[2] - spine2[2],
    ];
    let up_len = (up_raw[0] * up_raw[0] + up_raw[1] * up_raw[1] + up_raw[2] * up_raw[2]).sqrt();
    let up = if up_len > 1e-4 {
        [up_raw[0] / up_len, up_raw[1] / up_len, up_raw[2] / up_len]
    } else {
        [0.0, 1.0, 0.0]
    };

    let hs = (body_h / 1.68).max(0.5);
    let has_regions = skin_regions.len() == skin_positions.len() / 3;
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let min_clear = match lod {
        Lod::Low => 0.014 * hs,
        Lod::Medium => 0.012 * hs,
    };
    let max_underarm_loft = match lod {
        Lod::Low => 0.024 * hs,
        Lod::Medium => 0.020 * hs,
    };

    let mut any_changed = false;

    for (arm_n, fore_n, hand_n, arm_region, hand_region) in [
        (
            "mixamorig:LeftArm",
            "mixamorig:LeftForeArm",
            "mixamorig:LeftHand",
            crate::morph::REGION_ARM_L,
            crate::morph::REGION_HAND_L,
        ),
        (
            "mixamorig:RightArm",
            "mixamorig:RightForeArm",
            "mixamorig:RightHand",
            crate::morph::REGION_ARM_R,
            crate::morph::REGION_HAND_R,
        ),
    ] {
        let is_left = arm_region == crate::morph::REGION_ARM_L;
        let side_aw = |js: [u16; 4], ws: [f32; 4]| -> f32 {
            (0..4)
                .filter(|&k| {
                    joint_ids
                        .get(usize::from(js[k]))
                        .is_some_and(|id| crate::bone_map::is_side_arm_joint(id, is_left))
                })
                .map(|k| ws[k])
                .sum()
        };
        let (Some(arm_j), Some(fore_j), Some(_hand_j)) =
            (find_idx(arm_n), find_idx(fore_n), find_idx(hand_n))
        else {
            continue;
        };
        let (Some(&arm_p), Some(&fore_p)) = (
            joint_rest_positions.get(usize::from(arm_j)),
            joint_rest_positions.get(usize::from(fore_j)),
        ) else {
            continue;
        };
        let u_arm = [
            fore_p[0] - arm_p[0],
            fore_p[1] - arm_p[1],
            fore_p[2] - arm_p[2],
        ];
        let l1 = (u_arm[0] * u_arm[0] + u_arm[1] * u_arm[1] + u_arm[2] * u_arm[2]).sqrt();
        if l1 < 0.08 * hs {
            continue;
        }
        let ax_v = [u_arm[0] / l1, u_arm[1] / l1, u_arm[2] / l1];
        let e1_r = [ax_v[1], -ax_v[0], 0.0];
        let e1_l = (e1_r[0] * e1_r[0] + e1_r[1] * e1_r[1]).sqrt();
        let e1 = if e1_l > 1e-4 {
            [e1_r[0] / e1_l, e1_r[1] / e1_l, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e2 = [
            ax_v[1] * e1[2] - ax_v[2] * e1[1],
            ax_v[2] * e1[0] - ax_v[0] * e1[2],
            ax_v[0] * e1[1] - ax_v[1] * e1[0],
        ];
        let side_sign = arm_p[0].signum();
        let proj = |p: [f32; 3]| -> Option<(f32, [f32; 3], f32, usize, usize)> {
            if p[0] * side_sign < 0.08 * hs {
                return None;
            }
            let v = [p[0] - arm_p[0], p[1] - arm_p[1], p[2] - arm_p[2]];
            let s = v[0] * ax_v[0] + v[1] * ax_v[1] + v[2] * ax_v[2];
            if s < -0.02 * hs || s > l1 {
                return None;
            }
            let s_clamped = s.clamp(0.0, l1);
            let closest = [
                arm_p[0] + s_clamped * ax_v[0],
                arm_p[1] + s_clamped * ax_v[1],
                arm_p[2] + s_clamped * ax_v[2],
            ];
            let rv = [p[0] - closest[0], p[1] - closest[1], p[2] - closest[2]];
            let r = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt();
            if r < 1e-4 || r > 0.165 * hs {
                return None;
            }
            let px = rv[0] * e1[0] + rv[1] * e1[1] + rv[2] * e1[2];
            let py = rv[0] * e2[0] + rv[1] * e2[1] + rv[2] * e2[2];
            let b = ((s_clamped / l1 * (U_BINS - 1) as f32).round() as usize).min(U_BINS - 1);
            let frac = (py.atan2(px) + std::f32::consts::PI) / std::f32::consts::TAU;
            let sec = ((frac * U_SECS as f32).floor() as usize) % U_SECS;
            Some((s, closest, r, b, sec))
        };

        // Measure inner arm skin + tucked inner `top` max radius per (bin, sector).
        let mut inner_r = [[0.0f32; U_SECS]; U_BINS];
        for (v, &p) in skin_positions.as_chunks::<3>().0.iter().enumerate() {
            if has_regions {
                let reg = skin_regions[v];
                if reg != arm_region && reg != hand_region {
                    continue;
                }
            } else if p[0] * side_sign < arm_p[0].abs() - 0.02 * hs {
                continue;
            }
            if let Some((_, _, r, b, sec)) = proj(p) {
                if r <= 0.080 * hs {
                    inner_r[b][sec] = inner_r[b][sec].max(r);
                }
            }
        }
        for (gi, g) in rigid.iter().enumerate() {
            if gi == coat_idx || g.slot != "top" {
                continue;
            }
            for (v, &p) in g.positions.as_chunks::<3>().0.iter().enumerate() {
                let aw = side_aw(g.joints_4[v], g.weights_4[v]);
                if aw < 0.25 {
                    continue;
                }
                if let Some((_, _, r, b, sec)) = proj(p) {
                    if r <= 0.090 * hs {
                        inner_r[b][sec] = inner_r[b][sec].max(r);
                    }
                }
            }
        }
        for row in &mut inner_r {
            let row_max = row.iter().copied().fold(0.0f32, f32::max);
            if row_max > 0.0 {
                for cell in row.iter_mut() {
                    if *cell == 0.0 {
                        *cell = row_max;
                    }
                }
            }
        }
        for b in 1..U_BINS {
            let prev = inner_r[b - 1];
            for (cell, &p_val) in inner_r[b].iter_mut().zip(prev.iter()) {
                if *cell == 0.0 {
                    *cell = p_val;
                }
            }
        }
        for b in (0..U_BINS - 1).rev() {
            let next = inner_r[b + 1];
            for (cell, &n_val) in inner_r[b].iter_mut().zip(next.iter()) {
                if *cell == 0.0 {
                    *cell = n_val;
                }
            }
        }

        let coat = &mut rigid[coat_idx];
        let rep = build_weld_groups(&coat.positions, &coat.normals, 0.0025, false);
        let nv = coat.positions.len() / 3;

        // Build welded adjacency graph so relaxation unfolds seams smoothly
        // without ever tearing UV panel boundaries apart.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for tri in coat.indices.as_chunks::<3>().0 {
            let (ra, rb, rc) = (
                rep[tri[0] as usize],
                rep[tri[1] as usize],
                rep[tri[2] as usize],
            );
            for (u, v) in [(ra, rb), (rb, rc), (rc, ra)] {
                if u != v {
                    if !adj[u].contains(&v) {
                        adj[u].push(v);
                    }
                    if !adj[v].contains(&u) {
                        adj[v].push(u);
                    }
                }
            }
        }

        // Compute per-representative underarm fold mask `mask[r] in [0, 1]`
        // and store current welded representative positions.
        let mut rep_pos: Vec<[f32; 3]> = coat.positions.as_chunks::<3>().0.to_vec();
        let mut mask = vec![0.0f32; nv];
        let mut any_masked = false;
        for (v, &p) in coat.positions.as_chunks::<3>().0.iter().enumerate() {
            let aw = side_aw(coat.joints_4[v], coat.weights_4[v]);
            if aw < 0.30 {
                continue;
            }
            let Some((s, closest, _, _, _)) = proj(p) else {
                continue;
            };
            if s < 0.015 * hs || s > 0.85 * l1 {
                continue;
            }
            let rv_up = (p[0] - closest[0]) * up[0]
                + (p[1] - closest[1]) * up[1]
                + (p[2] - closest[2]) * up[2];
            if rv_up > 0.015 * hs {
                continue;
            }
            let w_s =
                smoothstep(0.015 * hs, 0.055 * hs, s) * (1.0 - smoothstep(0.55 * l1, 0.85 * l1, s));
            let w_a = smoothstep(0.30, 0.55, aw);
            let w_u = 1.0 - smoothstep(-0.020 * hs, 0.015 * hs, rv_up);
            let w = w_s * w_a * w_u;
            if w > 1e-4 {
                let g = rep[v];
                if w > mask[g] {
                    mask[g] = w;
                    any_masked = true;
                }
            }
        }
        if !any_masked {
            continue;
        }

        // 1. Pull extreme hanging underarm pockets (`r > inner + max_underarm_loft`)
        //    inward toward the sleeve capsule before relaxing.
        for r_idx in 0..nv {
            if rep[r_idx] != r_idx || mask[r_idx] <= 1e-4 {
                continue;
            }
            let p = rep_pos[r_idx];
            let Some((_, closest, r, b, sec)) = proj(p) else {
                continue;
            };
            let s_prev = (sec + U_SECS - 1) % U_SECS;
            let s_next = (sec + 1) % U_SECS;
            let local_inner = inner_r[b][sec]
                .max(inner_r[b][s_prev])
                .max(inner_r[b][s_next]);
            if local_inner <= 1e-4 {
                continue;
            }
            let cap_r = local_inner + max_underarm_loft;
            if r > cap_r {
                let target_r = r + (cap_r - r) * (0.90 * mask[r_idx]);
                let scale = target_r / r;
                rep_pos[r_idx] = [
                    closest[0] + (p[0] - closest[0]) * scale,
                    closest[1] + (p[1] - closest[1]) * scale,
                    closest[2] + (p[2] - closest[2]) * scale,
                ];
            }
        }

        // 2. Unfold Z-folded underarm pleats with 8 passes of weighted welded
        //    Laplacian relaxation, clamping each step strictly outside the
        //    inner sleeve/skin envelope (`local_inner + min_clear`).
        let mut next_pos = rep_pos.clone();
        for _ in 0..8 {
            for r_idx in 0..nv {
                if rep[r_idx] != r_idx {
                    continue;
                }
                let w = mask[r_idx];
                if w <= 1e-4 || adj[r_idx].is_empty() {
                    next_pos[r_idx] = rep_pos[r_idx];
                    continue;
                }
                let n = adj[r_idx].len() as f32;
                let mut sx = 0.0f32;
                let mut sy = 0.0f32;
                let mut sz = 0.0f32;
                for &nb in &adj[r_idx] {
                    sx += rep_pos[nb][0];
                    sy += rep_pos[nb][1];
                    sz += rep_pos[nb][2];
                }
                let alpha = 0.55 * w;
                let mut np = [
                    rep_pos[r_idx][0] * (1.0 - alpha) + (sx / n) * alpha,
                    rep_pos[r_idx][1] * (1.0 - alpha) + (sy / n) * alpha,
                    rep_pos[r_idx][2] * (1.0 - alpha) + (sz / n) * alpha,
                ];
                // Keep relaxed underarm sleeve strictly outside inner arm/top.
                if let Some((_, closest, r, b, sec)) = proj(np) {
                    let s_prev = (sec + U_SECS - 1) % U_SECS;
                    let s_next = (sec + 1) % U_SECS;
                    let local_inner = inner_r[b][sec]
                        .max(inner_r[b][s_prev])
                        .max(inner_r[b][s_next]);
                    let floor_r = local_inner + min_clear;
                    if local_inner > 1e-4 && r < floor_r && r > 1e-4 {
                        let scale = floor_r / r;
                        np = [
                            closest[0] + (np[0] - closest[0]) * scale,
                            closest[1] + (np[1] - closest[1]) * scale,
                            closest[2] + (np[2] - closest[2]) * scale,
                        ];
                    }
                }
                next_pos[r_idx] = np;
            }
            std::mem::swap(&mut rep_pos, &mut next_pos);
        }

        for (v, p) in coat.positions.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let g = rep[v];
            if mask[g] > 1e-4 {
                *p = rep_pos[g];
            }
        }
        any_changed = true;
    }

    if any_changed {
        let coat = &mut rigid[coat_idx];
        coat.normals = compute_smooth_normals(&coat.positions, &coat.indices);
    }
    any_changed
}

/// Transfers skinning weights from the body's skin-cage vertices onto a
/// garment template using its `bind_k` `(src_v, src_w)` bindings, re-quantizing
/// to top-4 normalized joints on the active [`crate::BoneMap`].
fn transfer_skin_cage_weights(
    lod_mesh: &GarmentLodMesh,
    bind_k: usize,
    skin_cage_j: &[[u16; 4]],
    skin_cage_w: &[[f32; 4]],
    n_joints: usize,
) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let nv = lod_mesh.verts;
    let mut joints_4 = Vec::with_capacity(nv);
    let mut weights_4 = Vec::with_capacity(nv);
    let mut accum = vec![0.0f32; n_joints];

    for v in 0..nv {
        accum.fill(0.0);
        let base_k = v * bind_k;
        for b in 0..bind_k {
            let sv = usize::from(lod_mesh.src_v[base_k + b]);
            let bw = lod_mesh.src_w[base_k + b];
            if bw <= 1e-6 || sv >= skin_cage_j.len() {
                continue;
            }
            let sj = skin_cage_j[sv];
            let sw = skin_cage_w[sv];
            for s in 0..4 {
                let w = bw * sw[s];
                let ji = usize::from(sj[s]);
                if w > 1e-6 && ji < n_joints {
                    accum[ji] += w;
                }
            }
        }
        let mut top_j = [0u16; 4];
        let mut top_w = [0.0f32; 4];
        for (ji, &w) in accum.iter().enumerate() {
            if w <= 1e-6 {
                continue;
            }
            if let Some(slot) = top_w.iter().position(|&tw| w > tw) {
                for shift in (slot + 1..4).rev() {
                    top_j[shift] = top_j[shift - 1];
                    top_w[shift] = top_w[shift - 1];
                }
                top_j[slot] = ji as u16;
                top_w[slot] = w;
            }
        }
        let sum: f32 = top_w.iter().sum();
        if sum > 1e-6 {
            for w in &mut top_w {
                *w /= sum;
            }
        } else {
            top_j = [0, 0, 0, 0];
            top_w = [1.0, 0.0, 0.0, 0.0];
        }
        joints_4.push(top_j);
        weights_4.push(top_w);
    }
    (joints_4, weights_4)
}

/// Culls garment triangles whose vertices encroach within `radius` metres of
/// `eye` so tall collars (`shirt:folded`), hoods, or high cloak rims never
/// clip the first-person near plane in headless mode.
pub(crate) fn cull_garments_near_eye(garments: &mut FittedGarments, eye: [f32; 3], radius: f32) {
    if radius <= 0.0 {
        return;
    }
    let r2 = radius * radius;
    let keep_tri = |positions: &[f32], tri: &[u32; 3]| -> bool {
        let pos_c = positions.as_chunks::<3>().0;
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        let mut cz = 0.0f32;
        for &vi in tri {
            let Some(&p) = pos_c.get(vi as usize) else {
                return false;
            };
            let dx = p[0] - eye[0];
            let dy = p[1] - eye[1];
            let dz = p[2] - eye[2];
            if dx * dx + dy * dy + dz * dz < r2 {
                return false;
            }
            cx += p[0];
            cy += p[1];
            cz += p[2];
        }
        let cdx = cx / 3.0 - eye[0];
        let cdy = cy / 3.0 - eye[1];
        let cdz = cz / 3.0 - eye[2];
        cdx * cdx + cdy * cdy + cdz * cdz >= r2
    };
    for g in &mut garments.rigid {
        let mut kept = Vec::with_capacity(g.indices.len());
        for tri in g.indices.as_chunks::<3>().0 {
            if keep_tri(&g.positions, tri) {
                kept.extend_from_slice(tri);
            }
        }
        g.indices = kept;
    }
    for s in &mut garments.soft {
        let mut kept = Vec::with_capacity(s.indices.len());
        for tri in s.indices.as_chunks::<3>().0 {
            if keep_tri(&s.positions, tri) {
                kept.extend_from_slice(tri);
            }
        }
        s.indices = kept;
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
            sx += skin_positions[sv] * wt;
            sy += skin_positions[sv + 1] * wt;
            sz += skin_positions[sv + 2] * wt;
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
            let is_outer = (lod_mesh.flags[v] & FLAG_OUTER_SHELL) != 0;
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

        positions[o] = px;
        positions[o + 1] = py;
        positions[o + 2] = pz;
    }

    let indices: Vec<u32> = lod_mesh.tri.iter().map(|&i| u32::from(i)).collect();
    let normals = compute_smooth_normals(&positions, &indices);
    (positions, normals)
}
