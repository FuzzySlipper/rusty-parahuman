//! `parahuman-core` — Pure-Rust runtime parametric humanoid builder for `rusty-engine`.
//!
//! Consumes read-only `parahuman-data/1` bundles exported by Asset Studio
//! (`studio export-parahuman-data`) and turns ~1 KB `parahuman/1` character DNA recipes
//! into Mixamo-22 skinned meshes, 8 canonical glTF facial blendshapes, composited
//! canonical-UV face/skin textures, and fitted wardrobe mounts.

pub mod aspack;
pub mod bone_map;
pub mod bundle;
pub mod catalogs;
pub mod error;
pub mod expressions;
pub mod face_compose;
pub mod morph;
pub mod portrait;
pub mod recipe;

pub use bone_map::{BoneMap, QuantizedSkinning};
pub use bundle::{AssembleOptions, AssembledCharacter, BundleManifest, ParahumanBundle};
pub use catalogs::{FacesIndex, GarmentsIndex, WardrobeIndex, WardrobeMount};
pub use error::{Error, Result};
pub use expressions::{
    build_expression_rig, ExpressionRigData, EyeLookState, MorphTargetDeltas, MouthInteriorSpec,
    EXPRESSION_NAMES,
};
pub use face_compose::{compose_skin_texture, RgbaTexture};
pub use morph::{BodyMeshData, FaceLandmarks};
pub use portrait::{PortraitAnimController, PortraitFrame, PortraitMood};
pub use recipe::{generate_npc, CharacterRecipe, FaceLayerSelection, Gender, Lod, NpcArchetype};
