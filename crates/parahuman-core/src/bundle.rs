//! A loaded `parahuman-data/1` bundle and the characters assembled from it.

use std::collections::BTreeMap;
#[cfg(feature = "fs")]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::aspack::{GarmentsPack, LowProxyPack, MeshPack, SkeletonPack, TargetBank};
use crate::bone_map::{BoneMap, JointRegions, QuantizedSkinning};
use crate::catalogs::{FacesIndex, GarmentsIndex, WardrobeIndex};
use crate::error::{Error, Result};
use crate::expressions::{build_expression_rig, ExpressionRigData};
use crate::eyes::{build_eyeballs, Eyeballs};
use crate::face_compose::{
    compose_iris_texture, compose_skin_texture, FaceLayerCache, RgbaTexture,
};
use crate::garments::{
    cut_trousers_under_boots, fit_garments, tuck_garment_sleeves, tuck_garment_waist_under_belt,
    FittedGarments,
};
use crate::morph::{build_body_mesh, evaluate_morph, BodyMeshData, FaceLandmarks};
use crate::recipe::{generate_npc, CharacterRecipe, Gender, Lod, NpcArchetype};
use crate::wardrobe::{cut_below, fit_wardrobe, BodyRest, WardrobePiece, Worn};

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
    #[serde(rename = "exportedAt")]
    pub exported_at: String,
    #[serde(rename = "boneMap")]
    pub bone_map: String,
    #[serde(rename = "packsDir")]
    pub packs_dir: String,
    #[serde(rename = "garmentsPack")]
    pub garments_pack: Option<String>,
    #[serde(rename = "facesIndex")]
    pub faces_index: Option<String>,
    #[serde(rename = "garmentsIndex")]
    pub garments_index: Option<String>,
    #[serde(rename = "wardrobeIndex")]
    pub wardrobe_index: Option<String>,
    #[serde(rename = "totalBytes")]
    pub total_bytes: u64,
    #[serde(rename = "fileCount")]
    pub file_count: usize,
    pub files: Vec<ManifestFileEntry>,
}

/// A character assembled from a `parahuman/1` recipe, in MPFB2's rest pose.
#[derive(Debug, Clone)]
pub struct AssembledCharacter {
    pub recipe_hash: u64,
    pub body: BodyMeshData,
    pub skinning: QuantizedSkinning,
    pub landmarks: FaceLandmarks,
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

#[derive(Debug, Clone, Copy)]
pub struct AssembleOptions {
    pub lod: Lod,
    pub build_expressions: bool,
    pub compose_skin_size: Option<u32>,
}

impl Default for AssembleOptions {
    fn default() -> Self {
        Self {
            lod: Lod::Medium,
            build_expressions: true,
            compose_skin_size: Some(512),
        }
    }
}

/// A read-only `parahuman-data/1` bundle, shared by every character built
/// from it.
pub struct ParahumanBundle {
    pub manifest: BundleManifest,
    pub bone_map: BoneMap,
    pub mesh: MeshPack,
    pub low_proxy: Option<LowProxyPack>,
    pub skeleton: SkeletonPack,
    pub targets_macro: TargetBank,
    pub targets_detail: TargetBank,
    /// Canonical garment shell templates (`packs/garments.aspack`), when present.
    pub garments_pack: Option<GarmentsPack>,
    pub faces: FacesIndex,
    pub garments: GarmentsIndex,
    pub wardrobe: WardrobeIndex,
    /// The wardrobe's pieces, in `wardrobe.pieces` order.
    pub wardrobe_pieces: Vec<WardrobePiece>,
    joint_regions: JointRegions,
    /// Face layer PNGs by their faces-index `file`.
    face_layers: BTreeMap<String, Vec<u8>>,
    /// Garment texture PNGs by their garments-index `file`.
    garment_textures: BTreeMap<String, Vec<u8>>,
    face_layer_cache: FaceLayerCache,
    /// Non-fatal warnings recorded while loading this bundle (unexpected
    /// schema strings, missing optional files listed by the manifest/indexes).
    pub warnings: Vec<String>,
}

impl ParahumanBundle {
    /// Opens a bundle from a directory on disk (`fs` feature).
    #[cfg(feature = "fs")]
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let root = dir.as_ref();
        Self::load(|rel| std::fs::read(root.join(rel)).ok())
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

        Ok(Self {
            manifest,
            bone_map,
            mesh,
            low_proxy,
            skeleton,
            targets_macro,
            targets_detail,
            garments_pack,
            faces,
            garments,
            wardrobe,
            wardrobe_pieces,
            joint_regions,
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
        compose_skin_texture(
            &self.face_layers,
            &self.faces,
            recipe,
            size,
            Some(&self.face_layer_cache),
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

    /// Assemble a complete runtime character from a ~1 KB `CharacterRecipe`.
    pub fn assemble(
        &self,
        recipe: &CharacterRecipe,
        opts: AssembleOptions,
    ) -> Result<AssembledCharacter> {
        let morph = evaluate_morph(
            &self.mesh,
            &self.targets_macro,
            &self.targets_detail,
            recipe,
        );
        let mut body = build_body_mesh(&self.mesh, self.low_proxy.as_ref(), &morph, opts.lod);
        let joints = self.joint_regions.refit_for_morph(
            &morph.skin_positions,
            &self.skeleton.points,
            morph.landmarks.eye_l.center,
            morph.landmarks.eye_r.center,
        );
        let skinning = self
            .bone_map
            .quantize_skin_weights(&self.skeleton, &body.uv_map, joints);

        let expressions = opts
            .build_expressions
            .then(|| build_expression_rig(&body.positions, &morph.landmarks));
        let skin_texture = match opts.compose_skin_size {
            Some(size) if size > 0 => Some(self.compose_skin(recipe, size)?),
            _ => None,
        };
        let eyes = build_eyeballs(&morph.landmarks, &skinning, opts.lod);
        let iris_texture = match opts.compose_skin_size {
            Some(size) if size > 0 => Some(self.compose_iris(recipe, 128)?),
            _ => None,
        };
        let mut garments = match &self.garments_pack {
            Some(pack) => fit_garments(
                pack,
                &self.garments,
                &self.mesh,
                &morph.skin_positions,
                &skinning,
                recipe,
                opts.lod,
                &recipe.soft_slots,
            ),
            None => FittedGarments::default(),
        };
        let mut warnings = Vec::new();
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
            .collect();
        let height = morph.landmarks.bounds_max[1] - morph.landmarks.bounds_min[1];
        let wardrobe = fit_wardrobe(
            &BodyRest {
                skin: &morph.skin_positions,
                joint_ids: &skinning.joint_ids,
                joint_rest: &skinning.joint_rest_positions,
                height,
                landmarks: Some(&morph.landmarks),
                beard_color_hex: recipe.beard_color_hex(),
                build_expressions: opts.build_expressions,
                waist_surface: (!garments.waist_surface.is_empty())
                    .then_some(&garments.waist_surface),
            },
            &self.wardrobe_pieces,
            &equipped,
        );
        if let Some(bracer) = &wardrobe.bracer_fit {
            tuck_garment_sleeves(&mut garments, bracer, height);
        }
        if let Some(belt) = &wardrobe.belt_fit {
            tuck_garment_waist_under_belt(&mut garments, belt, height);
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

        Ok(AssembledCharacter {
            recipe_hash: recipe.cache_key(),
            body,
            skinning,
            landmarks: morph.landmarks,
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
