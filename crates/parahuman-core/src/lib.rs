#![forbid(unsafe_code)]
//! Parametric humanoid characters from `parahuman-data/1` bundles.
//!
//! Asset Studio exports a bundle (`studio export-parahuman-data`): MPFB2 body
//! packs, morph target banks, a bone map onto the Mixamo body joints, face
//! layers, garments and wardrobe. A `parahuman/1` recipe (about 1 KB of JSON)
//! names a character in it. [`ParahumanBundle::assemble`] builds the
//! character's mesh and Mixamo skinning and fits its wardrobe;
//! [`rest::fit_rest`] fits it to the rest of the clips it will play;
//! [`glb::write_body_glb`] writes it as a skinned glTF 2.0 binary.

pub mod aspack;
pub mod bone_map;
pub mod bundle;
pub mod catalogs;
pub mod crunch;
pub mod error;
pub mod expressions;
pub mod eyes;
pub mod face_compose;
pub mod garments;
pub mod glb;
mod gnm;
mod knuckles;
pub mod morph;
mod outside;
pub mod portrait;
pub mod recipe;
pub mod rest;
pub mod skin_anatomy;
#[cfg(feature = "synthetic")]
pub mod synthetic;
pub mod tint;
pub mod wardrobe;

pub use aspack::{GarmentsPack, SkinLinesPack, SKIN_LINE_NEUTRAL};
pub use bone_map::{BoneMap, BoneProfile, EyeLookLimitsDeg, JointRegions, QuantizedSkinning};
pub use bundle::{
    AssembleOptions, AssembledCharacter, BundleManifest, FirstPersonAnchors, HandGripFrame,
    ParahumanBundle,
};
pub use catalogs::{
    canonical_face_slot, default_slot_attach_preset, FacesIndex, GarmentUvBounds, GarmentsIndex,
    HairPolicy, WardrobeAttachSpec, WardrobeFitSpec, WardrobeIndex,
};
pub use error::{Error, Result};
pub use expressions::{
    build_beard_morph_deltas, build_expression_rig, ExpressionRigData, EyeLookState,
    MorphTargetDeltas, MouthInteriorSpec, EXPRESSION_NAMES,
};
pub use eyes::{build_eyeballs, EyeballMesh, Eyeballs, LEFT_EYE_JOINT, RIGHT_EYE_JOINT};
pub use face_compose::{
    compose_iris_texture, compose_skin_texture, compose_skin_texture_with_body, iris_texture_key,
    skin_texture_key, RgbaTexture,
};
pub use garments::{
    cut_trousers_under_boots, fit_garments, tuck_garment_sleeves, tuck_garment_waist_under_belt,
    FittedGarment, FittedGarments, SoftGarmentMesh, SoftJointAttachment, FLAG_OUTER_SHELL,
    FLAG_SLEEVE_L, FLAG_SLEEVE_R, FLAG_WAIST_BAND,
};
pub use glb::{
    build_character_glb, worn_material_pieces, write_body_glb, BodySurface, BuiltGlb,
    CharacterGlbOptions, GlbMaterialKind, GlbMaterialSlot, WornMaterialEntry,
};
pub use morph::{
    BodyMeshData, FaceLandmarks, HEADLESS_EXCLUDED_REGIONS, REGION_ARM_L, REGION_ARM_R,
    REGION_FOOT_L, REGION_FOOT_R, REGION_HAND_L, REGION_HAND_R, REGION_HEAD, REGION_LEG_L,
    REGION_LEG_R, REGION_NECK, REGION_TORSO,
};
pub use portrait::{PortraitAnimController, PortraitFrame, PortraitMood};
pub use recipe::{generate_npc, CharacterRecipe, FaceLayerSelection, Gender, Lod, NpcArchetype};
pub use rest::{fit_rest, EyeGaze, Face, FacePart, FittedRig, TargetJoint};
pub use skin_anatomy::{body_shade_params, BodyShadeParams, SkinAnatomyCache};
pub use tint::{dye_tint_png, dye_tint_rgb01, dye_tint_rgba};
pub use wardrobe::{
    apply_hat_crown_tuck, is_head_mounted_piece, is_neck_mounted_piece, measure_eyewear_landmarks,
    measure_skull_bounds, BeltFitInfo, BracerFitInfo, EyewearLandmarks, Side, SkullBounds,
    WardrobePiece, Worn, WornPart,
};
