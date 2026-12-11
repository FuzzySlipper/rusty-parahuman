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
pub mod error;
pub mod expressions;
pub mod face_compose;
pub mod glb;
pub mod morph;
pub mod portrait;
pub mod recipe;
pub mod rest;
#[cfg(feature = "synthetic")]
pub mod synthetic;
pub mod wardrobe;

pub use bone_map::{BoneMap, JointRegions, QuantizedSkinning};
pub use bundle::{AssembleOptions, AssembledCharacter, BundleManifest, ParahumanBundle};
pub use catalogs::{FacesIndex, GarmentsIndex, WardrobeFitSpec, WardrobeIndex};
pub use error::{Error, Result};
pub use expressions::{
    build_beard_morph_deltas, build_expression_rig, ExpressionRigData, EyeLookState,
    MorphTargetDeltas, MouthInteriorSpec, EXPRESSION_NAMES,
};
pub use face_compose::{compose_skin_texture, skin_texture_key, RgbaTexture};
pub use glb::{worn_material_pieces, write_body_glb, BodySurface, WornMaterialEntry};
pub use morph::{BodyMeshData, FaceLandmarks};
pub use portrait::{PortraitAnimController, PortraitFrame, PortraitMood};
pub use recipe::{generate_npc, CharacterRecipe, FaceLayerSelection, Gender, Lod, NpcArchetype};
pub use rest::{fit_rest, Face, FacePart, FittedRig, TargetJoint};
pub use wardrobe::{Side, WardrobePiece, Worn, WornPart};
