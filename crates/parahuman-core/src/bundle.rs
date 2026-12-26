//! A loaded `parahuman-data/1` bundle and the characters assembled from it.

use std::collections::BTreeMap;
#[cfg(feature = "fs")]
use std::path::Path;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::aspack::{
    GarmentsPack, LowProxyPack, MeshPack, SkeletonPack, SkinLinesPack, TargetBank,
};
use crate::bone_map::{find_joint, BoneMap, BoneProfile, JointRegions, QuantizedSkinning};
use crate::catalogs::{canonical_face_slot, FacesIndex, GarmentsIndex, WardrobeIndex};
use crate::error::{Error, Result};
use crate::expressions::{build_expression_rig, ExpressionRigData};
use crate::eyes::{build_eyeballs, Eyeballs};
use crate::face_compose::{
    compose_iris_texture, compose_skin_texture_with_body, FaceLayerCache, RgbaTexture,
};
use crate::garments::{
    cut_trousers_under_boots, fit_garments_with_skin_cage, tuck_garment_sleeves,
    tuck_garment_waist_under_belt, FittedGarments,
};
use crate::knuckles::fit_knuckles;
use crate::morph::{
    build_body_mesh, evaluate_morph, measure_natural_waist_y, BodyMeshData, FaceLandmarks,
};
use crate::recipe::{generate_npc, CharacterRecipe, Gender, Lod, NpcArchetype};
use crate::skin_anatomy::SkinAnatomyCache;
use crate::wardrobe::{
    cut_below, fit_wardrobe, is_head_mounted_piece, is_neck_mounted_piece, BodyRest, WardrobePiece,
    Worn,
};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ManifestFileEntry {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub kind: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BundleManifest {
    pub schema: String,
    #[serde(rename = "exportedAt", default)]
    pub exported_at: String,
    #[serde(rename = "boneMap", default)]
    pub bone_map: String,
    #[serde(rename = "packsDir", default)]
    pub packs_dir: String,
    #[serde(rename = "garmentsPack", default)]
    pub garments_pack: Option<String>,
    #[serde(rename = "skinLinesPack", default)]
    pub skin_lines_pack: Option<String>,
    #[serde(rename = "facesIndex", default)]
    pub faces_index: Option<String>,
    #[serde(rename = "garmentsIndex", default)]
    pub garments_index: Option<String>,
    #[serde(rename = "wardrobeIndex", default)]
    pub wardrobe_index: Option<String>,
    #[serde(rename = "totalBytes", default)]
    pub total_bytes: u64,
    #[serde(rename = "fileCount", default)]
    pub file_count: usize,
    #[serde(default)]
    pub files: Vec<ManifestFileEntry>,
}

/// Canonical right-handed orthonormal palm/grip frame for one hand in
/// character space (`+Y` up, `+Z` forward, `+X` character's left).
///
/// Derived from `hand`, `index_01`, `middle_01`, and `pinky_01` matching Motion
/// Studio's `parahuman-mpfb-123-v1` `handFrame` convention (falling back to the
/// forearm-to-hand axis on 22-joint rigs without finger bones):
/// - `forward`: unit vector pointing distally along the fingers (`hand -> middle_01`)
/// - `up`: unit palm normal pointing inward out of the palm
/// - `right`: `normalize(cross(up, forward))` completing a right-handed basis
/// - `origin`: palm grip pocket center (`wrist + palm_offset`)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HandGripFrame {
    pub origin: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub forward: [f32; 3],
    pub wrist: [f32; 3],
    pub palm_offset: [f32; 3],
}

/// Rest-space calibration anchors for first-person camera tethering and
/// weapon/prop mounting across any body height or proportion morph.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonAnchors {
    /// Eye midpoint `0.5 * (eye_l.center + eye_r.center)` in character space.
    pub eye_rest: [f32; 3],
    /// Left upper-arm joint (`upperarm_l` / `mixamorig:LeftArm`) in character space.
    pub shoulder_l_rest: [f32; 3],
    /// Right upper-arm joint (`upperarm_r` / `mixamorig:RightArm`) in character space.
    pub shoulder_r_rest: [f32; 3],
    /// Canonical left-hand palm/grip frame.
    pub palm_l: HandGripFrame,
    /// Canonical right-hand palm/grip frame.
    pub palm_r: HandGripFrame,
}

/// A character assembled from a `parahuman/1` recipe, in MPFB2's rest pose.
#[derive(Debug, Clone)]
pub struct AssembledCharacter {
    pub recipe_hash: u64,
    pub body: BodyMeshData,
    pub skinning: QuantizedSkinning,
    pub landmarks: FaceLandmarks,
    /// Rest-space eye, shoulder, and palm/grip calibration anchors for FPS use.
    pub first_person_anchors: FirstPersonAnchors,
    /// The 8 facial blendshapes and the mouth backing, when requested.
    pub expressions: Option<ExpressionRigData>,
    /// The composited skin and face texture, when requested.
    pub skin_texture: Option<RgbaTexture>,
    /// Procedural UV-mapped eyeballs skinned 100% to `mixamorig:LeftEye` / `RightEye`.
    pub eyes: Eyeballs,
    /// The composited tinted iris texture (128x128 RGBA8), when requested.
    pub iris_texture: Option<RgbaTexture>,
    /// Fitted canonical garment shells (rigid-baked by default; opted-in cloth
    /// slots extracted into `garments.soft`).
    pub garments: FittedGarments,
    /// The recipe's wardrobe, fitted to the body and skinned to its joints.
    /// The body's triangles under boots are already cut.
    pub wardrobe: Worn,
    /// Non-fatal warnings recorded while assembling this character.
    pub warnings: Vec<String>,
}

impl AssembledCharacter {
    /// Rest-space eye midpoint `0.5 * (eye_l.center + eye_r.center)` in Y-up
    /// metres relative to root `(0, 0, 0)`, for tethering a headless FPS body
    /// behind the player camera.
    pub fn eye_anchor_rest(&self) -> [f32; 3] {
        self.landmarks.eye_anchor_rest()
    }

    /// Rest-space eye, shoulder, and palm/grip calibration anchors for FPS
    /// camera tethering and weapon/prop mounting.
    pub fn first_person_anchors(&self) -> FirstPersonAnchors {
        self.first_person_anchors
    }

    /// Returns a headless (head + neck culled) body triangle index buffer
    /// sharing `self.body`'s vertex and skinning buffers, so an engine can
    /// assemble once with `headless: false` and upload two index buffers for
    /// dual-view FPS + shadow/inventory rendering.
    pub fn headless_body_indices(&self) -> Vec<u32> {
        self.body.headless_indices()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AssembleOptions {
    pub lod: Lod,
    pub build_expressions: bool,
    pub compose_skin_size: Option<u32>,
    /// Assemble in headless / first-person (FPS) mode: cull head & neck skin
    /// regions (`1` and `2`), omit eyeballs and facial expressions/mouth
    /// backing, and skip head-mounted wardrobe slots (`hair`, `beard`,
    /// `helmet`, `hat`, and custom slots attached to `Head`), while keeping
    /// the vertex buffer, skeleton, garments, and torso/limb wardrobe intact.
    pub headless: bool,
    /// Target runtime skeleton profile (`Standard` 24-joint Mixamo default or
    /// `FirstPerson` 57-joint MPFB2 hero rig with fingers & forearm twist).
    pub bone_profile: BoneProfile,
    /// Optional near-camera clearance radius in metres around `eye_anchor_rest`
    /// applied when `headless: true`: suppresses `neck`-mounted wardrobe pieces
    /// (scarves/hoods/collars) and culls garment/wardrobe triangles encroaching
    /// inside this sphere so tall collars or pauldron rims never clip the near
    /// plane. `None` preserves existing headless behavior.
    pub eye_clearance_m: Option<f32>,
}

impl Default for AssembleOptions {
    fn default() -> Self {
        Self {
            lod: Lod::Medium,
            build_expressions: true,
            compose_skin_size: Some(512),
            headless: false,
            bone_profile: BoneProfile::Standard,
            eye_clearance_m: None,
        }
    }
}

/// Lazily initialized 57-joint MPFB2 first-person bone map, joint regions, and
/// skin-cage weight tables for [`BoneProfile::FirstPerson`].
pub(crate) struct FirstPersonRigCache {
    bone_map: BoneMap,
    joint_regions: JointRegions,
    skin_cage_joints: Vec<[u16; 4]>,
    skin_cage_weights: Vec<[f32; 4]>,
}

/// A read-only `parahuman-data/1` bundle, shared by every character built
/// from it.
pub struct ParahumanBundle {
    pub manifest: BundleManifest,
    bases: BTreeMap<String, crate::gnm::Basis>,
    pub bone_map: BoneMap,
    pub mesh: MeshPack,
    pub low_proxy: Option<LowProxyPack>,
    pub skeleton: SkeletonPack,
    pub targets_macro: TargetBank,
    pub targets_detail: TargetBank,
    /// Canonical garment shell templates (`packs/garments.aspack`), when present.
    pub garments_pack: Option<GarmentsPack>,
    /// Drawn anatomical body line/highlight overlay (`packs/skin-lines.aspack`), when present.
    pub skin_lines: Option<SkinLinesPack>,
    pub faces: FacesIndex,
    pub garments: GarmentsIndex,
    pub wardrobe: WardrobeIndex,
    /// The wardrobe's pieces, in `wardrobe.pieces` order.
    pub wardrobe_pieces: Vec<WardrobePiece>,
    joint_regions: JointRegions,
    /// Lazily built 57-joint MPFB2 first-person bone map, joint regions, and
    /// skin-cage weight tables for [`BoneProfile::FirstPerson`].
    first_person_cache: OnceLock<FirstPersonRigCache>,
    /// Lazily built canonical MPFB2 body anatomy fields & per-size UV-baked
    /// shading cache (`packs/skin-lines.aspack` + muscle/clavicle/cavity shading).
    skin_anatomy: OnceLock<Option<SkinAnatomyCache>>,
    /// Face layer PNGs by their faces-index `file`.
    face_layers: BTreeMap<String, Vec<u8>>,
    /// Garment texture PNGs by their garments-index `file`.
    garment_textures: BTreeMap<String, Vec<u8>>,
    face_layer_cache: FaceLayerCache,
    /// Non-fatal warnings recorded while loading this bundle (unexpected
    /// schema strings, missing optional files listed by the manifest/indexes).
    pub warnings: Vec<String>,
}

impl FirstPersonRigCache {
    fn new(map: &BoneMap, skeleton: &SkeletonPack) -> Self {
        let bone_map = map.first_person();
        let joint_regions = JointRegions::new(&bone_map, skeleton);
        let (skin_cage_joints, skin_cage_weights) = bone_map.quantize_skin_cage_weights(skeleton);
        FirstPersonRigCache {
            bone_map,
            joint_regions,
            skin_cage_joints,
            skin_cage_weights,
        }
    }
}

impl ParahumanBundle {
    /// Opens a bundle from a directory on disk (`fs` feature).
    #[cfg(feature = "fs")]
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let root = dir.as_ref();
        Self::load(|rel| std::fs::read(root.join(rel)).ok())
    }

    /// Opens a base `parahuman-data/1` bundle on disk and merges zero or more
    /// `parahuman-overlay/1` product overlay directories in order (later overlay
    /// wins on matching `(slot, id)`).
    #[cfg(feature = "fs")]
    pub fn open_with_overlays(
        base: impl AsRef<Path>,
        overlays: &[impl AsRef<Path>],
    ) -> Result<Self> {
        let mut bundle = Self::open_dir(base)?;
        for overlay in overlays {
            bundle.extend_from_dir(overlay)?;
        }
        Ok(bundle)
    }

    /// Merges a `parahuman-overlay/1` product overlay directory on disk into
    /// this bundle (`fs` feature). Later overlays win on matching `(slot, id)`.
    #[cfg(feature = "fs")]
    pub fn extend_from_dir(&mut self, dir: impl AsRef<Path>) -> Result<()> {
        let root = dir.as_ref();
        self.extend_with_overlay(|rel| std::fs::read(root.join(rel)).ok())
    }

    /// Merges a `parahuman-overlay/1` product overlay through `read` (pure-bytes,
    /// no filesystem dependency). An overlay supplies only whichever of
    /// `wardrobe/`, `garments/`, and `faces/` the product ships — no
    /// `bone-map.json` or base `.aspack` packs are required. Later overlays win
    /// on matching `(slot, id)`.
    ///
    /// Ported from Asset Studio `internal/parahumansync/parahumansync.go` and
    /// `internal/wardrobe/wardrobe.go::LoadMergedIndex`.
    pub fn extend_with_overlay<B: AsRef<[u8]>>(
        &mut self,
        mut read: impl FnMut(&str) -> Option<B>,
    ) -> Result<()> {
        let (wardrobe_index, garments_index, faces_index) = match read("manifest.json") {
            Some(raw) => {
                let manifest: BundleManifest = serde_json::from_slice(raw.as_ref())?;
                self.bases.extend(crate::gnm::Basis::load(
                    &manifest,
                    &mut read,
                    &self.bone_map,
                    &mut self.warnings,
                )?);
                if manifest.schema != "parahuman-overlay/1" && manifest.schema != "parahuman-data/1"
                {
                    self.warnings.push(format!(
                        "overlay manifest.json: unexpected schema {:?} (expected \"parahuman-overlay/1\")",
                        manifest.schema
                    ));
                }
                (
                    manifest
                        .wardrobe_index
                        .or_else(|| Some("wardrobe/index.json".to_owned())),
                    manifest
                        .garments_index
                        .or_else(|| Some("garments/index.json".to_owned())),
                    manifest
                        .faces_index
                        .or_else(|| Some("faces/index.json".to_owned())),
                )
            }
            None => (
                Some("wardrobe/index.json".to_owned()),
                Some("garments/index.json".to_owned()),
                Some("faces/index.json".to_owned()),
            ),
        };

        if let Some(index) = wardrobe_index {
            if let Some(raw) = read(&index) {
                let raw_vec = raw.as_ref().to_vec();
                let dir = parent(&index).to_owned();
                let overlay = WardrobeIndex::from_bytes(&raw_vec, |meta| read(&join(&dir, meta)))?;
                for entry in overlay.pieces {
                    let rel = join(&dir, &entry.file);
                    let glb = read(&rel).ok_or_else(|| Error::MissingFile(rel.clone()))?;
                    let piece = WardrobePiece::read(&entry, glb.as_ref())?;
                    if let Some(pos) = self
                        .wardrobe
                        .pieces
                        .iter()
                        .position(|p| p.slot == entry.slot && p.id == entry.id)
                    {
                        self.wardrobe.pieces[pos] = entry;
                        self.wardrobe_pieces[pos] = piece;
                    } else {
                        self.wardrobe.pieces.push(entry);
                        self.wardrobe_pieces.push(piece);
                    }
                }
            }
        }

        if let Some(index) = garments_index {
            if let Some(raw) = read(&index) {
                let overlay = GarmentsIndex::from_bytes(raw.as_ref())?;
                let dir = parent(&index);
                for tex in overlay.textures {
                    let rel = join(dir, &tex.file);
                    match read(&rel) {
                        Some(bytes) => {
                            self.garment_textures
                                .insert(tex.file.clone(), bytes.as_ref().to_vec());
                        }
                        None => {
                            self.warnings.push(format!(
                                "overlay garment texture {:?} ({}) listed in {index:?} is missing ({rel:?})",
                                tex.id, tex.slot
                            ));
                        }
                    }
                    if let Some(pos) = self
                        .garments
                        .textures
                        .iter()
                        .position(|t| t.slot == tex.slot && t.id == tex.id)
                    {
                        self.garments.textures[pos] = tex;
                    } else {
                        self.garments.textures.push(tex);
                    }
                }
            }
        }

        if let Some(index) = faces_index {
            if let Some(raw) = read(&index) {
                let overlay = FacesIndex::from_bytes(raw.as_ref())?;
                let dir = parent(&index);
                for layer in overlay.layers {
                    let rel = join(dir, &layer.file);
                    match read(&rel) {
                        Some(bytes) => {
                            self.face_layers
                                .insert(layer.file.clone(), bytes.as_ref().to_vec());
                            self.face_layer_cache.invalidate(&layer.file);
                        }
                        None => {
                            self.warnings.push(format!(
                                "overlay face layer {:?} ({}) listed in {index:?} is missing ({rel:?})",
                                layer.id, layer.slot
                            ));
                        }
                    }
                    if let Some(pos) = self.faces.layers.iter().position(|l| {
                        canonical_face_slot(&l.slot) == canonical_face_slot(&layer.slot)
                            && l.id == layer.id
                    }) {
                        self.faces.layers[pos] = layer;
                    } else {
                        self.faces.layers.push(layer);
                    }
                }
            }
        }

        Ok(())
    }

    /// Reads a bundle through `read`, which returns a file's bytes by its
    /// bundle-relative path (`manifest.json`, `packs/mesh.aspack`, ...).
    pub fn load<B: AsRef<[u8]>>(mut read: impl FnMut(&str) -> Option<B>) -> Result<Self> {
        let mut warnings = Vec::new();
        let mut file = |path: &str| read(path).ok_or_else(|| Error::MissingFile(path.to_owned()));
        let manifest: BundleManifest = serde_json::from_slice(file("manifest.json")?.as_ref())?;
        if manifest.schema != "parahuman-data/1" {
            warnings.push(format!(
                "manifest.json: unexpected schema {:?} (expected \"parahuman-data/1\")",
                manifest.schema
            ));
        }
        let bone_map =
            BoneMap::from_bytes_with_warnings(file(&manifest.bone_map)?.as_ref(), &mut warnings)?;
        let pack = |name: &str| join(&manifest.packs_dir, name);
        let mesh = MeshPack::from_bytes(file(&pack("mesh.aspack"))?.as_ref())?;
        let low_proxy = match file(&pack("proxy-low.aspack")) {
            Ok(bytes) => Some(LowProxyPack::from_bytes(bytes.as_ref())?),
            Err(_) => None,
        };
        let skeleton = SkeletonPack::from_bytes(file(&pack("skeleton.aspack"))?.as_ref())?;
        let targets_macro = TargetBank::from_bytes(file(&pack("targets-macro.aspack"))?.as_ref())?;
        let targets_detail =
            TargetBank::from_bytes(file(&pack("targets-detail.aspack"))?.as_ref())?;
        let garments_pack = match &manifest.garments_pack {
            Some(path) => match file(path) {
                Ok(bytes) => Some(GarmentsPack::from_bytes_with_warnings(
                    bytes.as_ref(),
                    &mut warnings,
                )?),
                Err(_) => {
                    warnings.push(format!(
                        "manifest.json names garmentsPack {path:?}, but the file is missing from the bundle"
                    ));
                    None
                }
            },
            None => match file(&pack("garments.aspack")) {
                Ok(bytes) => Some(GarmentsPack::from_bytes_with_warnings(
                    bytes.as_ref(),
                    &mut warnings,
                )?),
                Err(_) => None,
            },
        };
        let skin_lines = match &manifest.skin_lines_pack {
            Some(path) => match file(path) {
                Ok(bytes) => Some(SkinLinesPack::from_bytes_with_warnings(
                    bytes.as_ref(),
                    &mut warnings,
                )?),
                Err(_) => {
                    warnings.push(format!(
                        "manifest.json names skinLinesPack {path:?}, but the file is missing from the bundle"
                    ));
                    None
                }
            },
            None => match file(&pack("skin-lines.aspack")) {
                Ok(bytes) => Some(SkinLinesPack::from_bytes_with_warnings(
                    bytes.as_ref(),
                    &mut warnings,
                )?),
                Err(_) => None,
            },
        };

        let (faces, face_layers) = match &manifest.faces_index {
            Some(index) => {
                let faces = FacesIndex::from_bytes(file(index)?.as_ref())?;
                let dir = parent(index);
                let mut layers = BTreeMap::new();
                for layer in &faces.layers {
                    let rel = join(dir, &layer.file);
                    match file(&rel) {
                        Ok(bytes) => {
                            layers.insert(layer.file.clone(), bytes.as_ref().to_vec());
                        }
                        Err(_) => {
                            warnings.push(format!(
                                "face layer {:?} ({}) listed in {index:?} is missing ({rel:?})",
                                layer.id, layer.slot
                            ));
                        }
                    }
                }
                (faces, layers)
            }
            None => (FacesIndex::default(), BTreeMap::new()),
        };
        let (garments, garment_textures) = match &manifest.garments_index {
            Some(index) => {
                let garments = GarmentsIndex::from_bytes(file(index)?.as_ref())?;
                let dir = parent(index);
                let mut textures = BTreeMap::new();
                for tex in &garments.textures {
                    let rel = join(dir, &tex.file);
                    match file(&rel) {
                        Ok(bytes) => {
                            textures.insert(tex.file.clone(), bytes.as_ref().to_vec());
                        }
                        Err(_) => {
                            warnings.push(format!(
                                "garment texture {:?} ({}) listed in {index:?} is missing ({rel:?})",
                                tex.id, tex.slot
                            ));
                        }
                    }
                }
                (garments, textures)
            }
            None => (GarmentsIndex::default(), BTreeMap::new()),
        };
        let (wardrobe, wardrobe_pieces) = match &manifest.wardrobe_index {
            Some(index) => {
                let raw = file(index)?.as_ref().to_vec();
                let dir = parent(index).to_owned();
                let wardrobe =
                    WardrobeIndex::from_bytes(&raw, |meta| file(&join(&dir, meta)).ok())?;
                let pieces = wardrobe
                    .pieces
                    .iter()
                    .map(|entry| {
                        WardrobePiece::read(entry, file(&join(&dir, &entry.file))?.as_ref())
                    })
                    .collect::<Result<Vec<_>>>()?;
                (wardrobe, pieces)
            }
            None => (WardrobeIndex::default(), Vec::new()),
        };
        let joint_regions = JointRegions::new(&bone_map, &skeleton);

        let bases = crate::gnm::Basis::load(&manifest, &mut read, &bone_map, &mut warnings)?;
        Ok(Self {
            bases,
            manifest,
            bone_map,
            mesh,
            low_proxy,
            skeleton,
            targets_macro,
            targets_detail,
            garments_pack,
            skin_lines,
            faces,
            garments,
            wardrobe,
            wardrobe_pieces,
            joint_regions,
            first_person_cache: OnceLock::new(),
            skin_anatomy: OnceLock::new(),
            face_layers,
            garment_textures,
            face_layer_cache: FaceLayerCache::default(),
            warnings,
        })
    }

    /// Verifies every file listed in `manifest.json` on disk against its SHA-256
    /// checksum (`verify` feature; for CLI/authoring verification, never runtime).
    #[cfg(feature = "verify")]
    pub fn verify_checksums(&self, dir: impl AsRef<Path>) -> Result<usize> {
        use sha2::{Digest, Sha256};
        let root = dir.as_ref();
        let mut count = 0usize;
        for entry in &self.manifest.files {
            let full = root.join(&entry.path);
            let bytes = std::fs::read(&full).map_err(|source| Error::Io { path: full, source })?;
            let actual = format!("{:x}", Sha256::digest(&bytes));
            if actual != entry.sha256 {
                return Err(Error::ChecksumMismatch {
                    path: entry.path.clone(),
                    expected: entry.sha256.clone(),
                    actual,
                });
            }
            count += 1;
        }
        Ok(count)
    }

    /// A seeded NPC recipe drawn from this bundle's catalogs.
    pub fn generate_npc(
        &self,
        seed: u64,
        archetype: NpcArchetype,
        gender: Option<Gender>,
    ) -> CharacterRecipe {
        generate_npc(
            seed,
            archetype,
            gender,
            &self.faces,
            &self.garments,
            &self.wardrobe,
        )
    }

    /// The composited skin and face texture of `recipe` at `size`.
    pub fn compose_skin(&self, recipe: &CharacterRecipe, size: u32) -> Result<RgbaTexture> {
        if let Some(basis) = self.bases.get(recipe.param_str("frame.basis", "mpfb")) {
            return match &basis.surface {
                crate::gnm::Surface::Atlas { size: tile, rgb } => {
                    Ok(crate::face_compose::sample_atlas(*tile, rgb, size))
                }
                crate::gnm::Surface::Gnm(paint) => crate::face_compose::compose_gnm(
                    &self.face_layers,
                    &self.faces,
                    recipe,
                    size,
                    &self.face_layer_cache,
                    paint,
                ),
            };
        }
        let anatomy = if recipe.face_layers.skin_mode == "flat" {
            None
        } else {
            self.skin_anatomy
                .get_or_init(|| {
                    SkinAnatomyCache::build(&self.mesh, &self.targets_macro, &self.targets_detail)
                })
                .as_ref()
        };
        compose_skin_texture_with_body(
            &self.face_layers,
            &self.faces,
            recipe,
            size,
            Some(&self.face_layer_cache),
            Some(&self.mesh),
            anatomy,
            self.skin_lines.as_ref(),
        )
    }

    /// The composited tinted iris texture of `recipe` at `size` (typically 128).
    pub fn compose_iris(&self, recipe: &CharacterRecipe, size: u32) -> Result<RgbaTexture> {
        compose_iris_texture(
            &self.face_layers,
            &self.faces,
            recipe,
            size,
            Some(&self.face_layer_cache),
        )
    }

    /// Raw garment texture bytes by garments-index `file`, when present in the bundle.
    pub fn garment_texture_bytes(&self, file: &str) -> Option<&[u8]> {
        self.garment_textures.get(file).map(Vec::as_slice)
    }

    /// All loaded garment texture PNGs keyed by garments-index `file`.
    pub fn garment_textures(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.garment_textures
    }

    /// Returns the lazily initialized 57-joint MPFB2 first-person bone map
    /// (`mpfb-57-fps`) derived from this bundle's `packs/skeleton.aspack`.
    pub fn first_person_bone_map(&self) -> &BoneMap {
        &self.first_person_data().bone_map
    }

    fn first_person_data(&self) -> &FirstPersonRigCache {
        self.first_person_cache
            .get_or_init(|| FirstPersonRigCache::new(&self.bone_map, &self.skeleton))
    }

    /// Assemble a complete runtime character from a ~1 KB `CharacterRecipe`.
    pub fn assemble(
        &self,
        recipe: &CharacterRecipe,
        opts: AssembleOptions,
    ) -> Result<AssembledCharacter> {
        let id = recipe.param_str("frame.basis", "mpfb");
        let basis = self.bases.get(id);
        let mut warnings = Vec::new();
        if basis.is_none() && recipe.requests_gnm() {
            warnings.push(format!("Missing compiled GNM basis {id}, using MPFB2. Export the runtime and garment packs with Studio pack-gnm."));
        }
        if basis.is_none() && id.starts_with("metahuman-") {
            warnings.push(format!("Missing fitted MetaHuman basis {id}, using MPFB2. Load the matching character overlay."));
        }
        let (mesh, skeleton) =
            basis.map_or((&self.mesh, &self.skeleton), |b| (&b.mesh, &b.skeleton));
        let morph = if let Some(b) = basis {
            b.evaluate(recipe)
        } else {
            evaluate_morph(
                &self.mesh,
                &self.targets_macro,
                &self.targets_detail,
                recipe,
            )
        };
        let mut body = if let Some(b) = basis {
            b.body(&morph, opts.lod)
        } else {
            build_body_mesh(mesh, self.low_proxy.as_ref(), &morph, opts.lod)
        };

        let (active_map, active_regions, skin_cage_weights) = match opts.bone_profile {
            BoneProfile::Standard => (
                &self.bone_map,
                basis.map_or(&self.joint_regions, |b| &b.joints),
                None,
            ),
            BoneProfile::FirstPerson => {
                let fp = if let Some(b) = basis {
                    b.first_person
                        .get_or_init(|| FirstPersonRigCache::new(&self.bone_map, skeleton))
                } else {
                    self.first_person_data()
                };
                (
                    &fp.bone_map,
                    &fp.joint_regions,
                    Some((
                        fp.skin_cage_joints.as_slice(),
                        fp.skin_cage_weights.as_slice(),
                    )),
                )
            }
        };
        let mut joints = active_regions.refit_for_morph(
            &morph.skin_positions,
            &skeleton.points,
            morph.landmarks.eye_l.center,
            morph.landmarks.eye_r.center,
        );
        // The first-person hands close round what they hold, so their joints and
        // weights follow this body's own fingers.
        let first_person = matches!(opts.bone_profile, BoneProfile::FirstPerson);
        let joint_ids: Vec<String> = active_map.joints.iter().map(|j| j.id.clone()).collect();
        let hands = first_person
            .then(|| {
                fit_knuckles(
                    skeleton,
                    &joint_ids,
                    &mut joints,
                    &morph.skin_positions,
                    &mesh.skin_tri,
                    (body.lod == Lod::Low).then_some(&body),
                )
            })
            .flatten();
        let skinning = active_map.quantize_skin_weights(
            hands.as_ref().unwrap_or(skeleton),
            &body.uv_map,
            joints,
        );

        let build_expressions = !opts.headless && opts.build_expressions;
        let expressions = build_expressions.then(|| {
            if let Some(b) = basis {
                b.expressions(&morph, &body)
            } else {
                build_expression_rig(&body.positions, &morph.landmarks)
            }
        });
        let skin_texture = match opts.compose_skin_size {
            Some(size) if size > 0 => Some(self.compose_skin(recipe, size)?),
            _ => None,
        };
        let eyes = if opts.headless {
            Eyeballs::empty(&skinning)
        } else {
            build_eyeballs(&morph.landmarks, &skinning, opts.lod)
        }
        .with_skin_mode(&recipe.face_layers.skin_mode);
        let iris_texture = if opts.headless {
            None
        } else {
            match opts.compose_skin_size {
                Some(size) if size > 0 => Some(self.compose_iris(recipe, 128)?),
                _ => None,
            }
        };
        let fitted_cut = basis.is_some() && id != "gnm";
        if basis.is_some() && !recipe.face_layers.body_skin.is_empty() {
            warnings.push(format!(
                "bodySkin uses the MPFB2 atlas. Skipped this overlay on {id}."
            ));
        }
        let mut garments = match basis.map_or(self.garments_pack.as_ref(), |b| Some(&b.garments)) {
            Some(pack) => fit_garments_with_skin_cage(
                pack,
                &self.garments,
                mesh,
                &morph.skin_positions,
                &skinning,
                recipe,
                opts.lod,
                &recipe.soft_slots,
                skin_cage_weights,
                fitted_cut,
            ),
            None => FittedGarments::default(),
        };
        if basis.is_some() {
            for slot in ["bottom", "top", "cloak", "armor"] {
                if recipe.param_str(&format!("outfit.{slot}"), "none") != "none"
                    && !garments.rigid.iter().any(|g| g.slot == slot)
                    && !garments.soft.iter().any(|g| g.slot == slot)
                {
                    warnings.push(format!("No matching {slot} shell in garment pack {id}"));
                }
            }
        }
        let suppress_neck = opts.headless && opts.eye_clearance_m.is_some_and(|r| r > 0.0);
        let equipped: Vec<usize> = recipe
            .wardrobe
            .iter()
            .filter_map(|(slot, id)| {
                let found = self
                    .wardrobe
                    .pieces
                    .iter()
                    .position(|piece| &piece.slot == slot && &piece.id == id);
                if found.is_none() && !id.is_empty() {
                    warnings.push(format!(
                        "wardrobe piece {slot}/{id} requested by recipe is not in bundle"
                    ));
                }
                found
            })
            .filter(|&idx| {
                let piece = &self.wardrobe_pieces[idx];
                if opts.headless && is_head_mounted_piece(piece) {
                    return false;
                }
                if suppress_neck && is_neck_mounted_piece(piece) {
                    return false;
                }
                true
            })
            .collect();
        let height = morph.landmarks.bounds_max[1] - morph.landmarks.bounds_min[1];
        let waist_center_y = measure_natural_waist_y(
            &morph.skin_positions,
            &mesh.regions,
            &mesh.landmarks,
            height,
        );
        let mut wardrobe = fit_wardrobe(
            &BodyRest {
                skin: &morph.skin_positions,
                joint_ids: &skinning.joint_ids,
                joint_rest: &skinning.joint_rest_positions,
                height,
                landmarks: Some(&morph.landmarks),
                hair_color_hex: recipe.hair_color_hex(),
                beard_color_hex: recipe.beard_color_hex(),
                wardrobe_tints: (!recipe.wardrobe_tints.is_empty())
                    .then_some(&recipe.wardrobe_tints),
                build_expressions,
                waist_surface: (!garments.waist_surface.is_empty())
                    .then_some(&garments.waist_surface),
                waist_center_y,
            },
            &self.wardrobe_pieces,
            &equipped,
        );
        if let Some(crate::gnm::Surface::Atlas { .. }) = basis.map(|b| &b.surface) {
            crate::wardrobe::seat_fitted_hair(
                &mut wardrobe,
                &self.wardrobe_pieces,
                &morph.landmarks,
            );
        }
        if let Some(bracer) = &wardrobe.bracer_fit {
            tuck_garment_sleeves(&mut garments, bracer, height);
        }
        if fitted_cut {
            crate::gnm::follow_smock(&mut garments);
            crate::gnm::wrap_belt(
                &mut wardrobe,
                &self.wardrobe_pieces,
                &garments,
                &skinning.joint_ids,
            );
            if garments.rigid.iter().any(|g| g.garment == "coat") {
                crate::garments::clear_cloak_over_belt(
                    &mut garments,
                    &wardrobe,
                    &self.wardrobe_pieces,
                    opts.lod,
                );
            }
        } else if let Some(belt) = &wardrobe.belt_fit {
            tuck_garment_waist_under_belt(&mut garments, belt, height);
            crate::garments::ensure_garment_waist_clears_skin(
                &mut garments,
                belt,
                &morph.skin_positions,
                &mesh.regions,
                height,
            );
            crate::garments::clear_cloak_over_belt(
                &mut garments,
                &wardrobe,
                &self.wardrobe_pieces,
                opts.lod,
            );
        }
        if let Some(y) = wardrobe.skin_cut_y {
            cut_below(&mut body.indices, &body.positions, y);
            cut_trousers_under_boots(&mut garments, y);
        }
        if opts.headless {
            body.indices = body.headless_indices();
        }
        crate::garments::clear_greaves_over_boots(
            &mut garments,
            &wardrobe,
            &self.wardrobe_pieces,
            opts.lod,
        );
        if opts.headless {
            if let Some(clear_r) = opts.eye_clearance_m.filter(|&r| r > 0.0) {
                let eye = morph.landmarks.eye_anchor_rest();
                crate::garments::cull_garments_near_eye(&mut garments, eye, clear_r);
                crate::wardrobe::cull_worn_near_eye(&mut wardrobe, eye, clear_r);
            }
        }
        let first_person_anchors =
            compute_first_person_anchors(&skinning, morph.landmarks.eye_anchor_rest(), height);

        Ok(AssembledCharacter {
            recipe_hash: recipe.cache_key(),
            body,
            skinning,
            landmarks: morph.landmarks,
            first_person_anchors,
            expressions,
            skin_texture,
            eyes,
            iris_texture,
            garments,
            wardrobe,
            warnings,
        })
    }
}

fn compute_first_person_anchors(
    skinning: &QuantizedSkinning,
    eye_rest: [f32; 3],
    height_m: f32,
) -> FirstPersonAnchors {
    let hs = (height_m / 1.68).max(0.5);
    let jpos = |name: &str| -> Option<[f32; 3]> {
        let idx = usize::from(find_joint(&skinning.joint_ids, name)?);
        skinning.joint_rest_positions.get(idx).copied()
    };
    let shoulder_l_rest = jpos("upperarm_l").unwrap_or([0.17 * hs, eye_rest[1] - 0.22 * hs, 0.0]);
    let shoulder_r_rest = jpos("upperarm_r").unwrap_or([-0.17 * hs, eye_rest[1] - 0.22 * hs, 0.0]);

    let sub3 = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let add3 = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let scale3 = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
    let cross3 = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let norm3 = |v: [f32; 3], fallback: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-6 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            fallback
        }
    };

    let build_palm = |is_left: bool| -> HandGripFrame {
        let (hand_n, fore_n, idx_n, mid_n, pnk_n) = if is_left {
            (
                "hand_l",
                "lowerarm_l",
                "index_01_l",
                "middle_01_l",
                "pinky_01_l",
            )
        } else {
            (
                "hand_r",
                "lowerarm_r",
                "index_01_r",
                "middle_01_r",
                "pinky_01_r",
            )
        };
        let wrist = jpos(hand_n).unwrap_or(if is_left {
            shoulder_l_rest
        } else {
            shoulder_r_rest
        });
        let palm_inward_fallback = if is_left {
            [-1.0, 0.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        if let (Some(idx), Some(mid), Some(pnk)) = (jpos(idx_n), jpos(mid_n), jpos(pnk_n)) {
            let hand_vec = sub3(mid, wrist);
            let forward = norm3(hand_vec, [0.0, -1.0, 0.0]);
            let knuckle = sub3(idx, pnk);
            // Left: cross(forward, index - pinky) points inward out of the palm;
            // Right: cross(index - pinky, forward) points inward out of the palm.
            let raw_up = if is_left {
                cross3(forward, knuckle)
            } else {
                cross3(knuckle, forward)
            };
            let up = norm3(raw_up, palm_inward_fallback);
            let right = norm3(cross3(up, forward), [0.0, 0.0, 1.0]);
            let up = norm3(cross3(forward, right), up);
            let palm_offset = add3(scale3(hand_vec, 0.55), scale3(up, 0.014 * hs));
            let origin = add3(wrist, palm_offset);
            HandGripFrame {
                origin,
                right,
                up,
                forward,
                wrist,
                palm_offset,
            }
        } else {
            let fore = jpos(fore_n).unwrap_or(add3(wrist, [0.0, 0.25 * hs, 0.0]));
            let forward = norm3(sub3(wrist, fore), [0.0, -1.0, 0.0]);
            let right = norm3(cross3(palm_inward_fallback, forward), [0.0, 0.0, 1.0]);
            let up = norm3(cross3(forward, right), palm_inward_fallback);
            let palm_offset = add3(scale3(forward, 0.055 * hs), scale3(up, 0.014 * hs));
            let origin = add3(wrist, palm_offset);
            HandGripFrame {
                origin,
                right,
                up,
                forward,
                wrist,
                palm_offset,
            }
        }
    };

    FirstPersonAnchors {
        eye_rest,
        shoulder_l_rest,
        shoulder_r_rest,
        palm_l: build_palm(true),
        palm_r: build_palm(false),
    }
}

fn join(dir: &str, name: &str) -> String {
    let dir = dir.trim_end_matches('/');
    if dir.is_empty() || dir == "." {
        name.to_owned()
    } else {
        format!("{dir}/{name}")
    }
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(dir, _)| dir)
}
