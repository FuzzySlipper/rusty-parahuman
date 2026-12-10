//! High-level `ParahumanBundle` loader, SHA-256 integrity verifier, and character assembler.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::aspack::{LowProxyPack, MeshPack, SkeletonPack, TargetBank};
use crate::bone_map::{BoneMap, QuantizedSkinning};
use crate::catalogs::{
    resolve_wardrobe_mounts, FacesIndex, GarmentsIndex, WardrobeIndex, WardrobeMount,
};
use crate::error::{Error, Result};
use crate::expressions::{build_expression_rig, ExpressionRigData};
use crate::face_compose::{compose_skin_texture_cached, FaceLayerCache, RgbaTexture};
use crate::morph::{build_body_mesh, evaluate_morph, BodyMeshData, FaceLandmarks};
use crate::recipe::{CharacterRecipe, Lod};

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

/// Complete, GPU-ready assembled character produced from a `parahuman/1` DNA recipe.
#[derive(Debug, Clone)]
pub struct AssembledCharacter {
    pub recipe_hash: u64,
    pub body: BodyMeshData,
    pub skinning: QuantizedSkinning,
    pub landmarks: FaceLandmarks,
    /// Optional 8 glTF facial blendshapes + deep-throat backing (populated for `Lod::Medium`, or when requested).
    pub expressions: Option<ExpressionRigData>,
    /// Optional composited canonical skin+face RGBA8 texture.
    pub skin_texture: Option<RgbaTexture>,
    /// Fitted Mixamo-22 wardrobe mount descriptors.
    pub wardrobe_mounts: Vec<WardrobeMount>,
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

/// Loaded read-only `parahuman-data/1` bundle ready for fast multi-character runtime assembly.
pub struct ParahumanBundle {
    pub root: PathBuf,
    pub manifest: BundleManifest,
    pub bone_map: BoneMap,
    pub mesh: MeshPack,
    pub low_proxy: Option<LowProxyPack>,
    pub skeleton: SkeletonPack,
    pub targets_macro: TargetBank,
    pub targets_detail: TargetBank,
    pub faces: FacesIndex,
    pub garments: GarmentsIndex,
    pub wardrobe: WardrobeIndex,
    face_layer_cache: FaceLayerCache,
}

impl ParahumanBundle {
    /// Load a `parahuman-data/1` bundle exported by `studio export-parahuman-data`.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let root = dir.as_ref().to_path_buf();
        let manifest_path = root.join("manifest.json");
        let raw_manifest = std::fs::read(&manifest_path).map_err(|source| Error::Io {
            path: manifest_path,
            source,
        })?;
        let manifest: BundleManifest = serde_json::from_slice(&raw_manifest)?;
        if manifest.schema != "parahuman-data/1" {
            return Err(Error::InvalidManifest(format!(
                "expected schema \"parahuman-data/1\", got {:?}",
                manifest.schema
            )));
        }

        let bone_map = BoneMap::from_file(&root.join(&manifest.bone_map))?;
        let packs_dir = root.join(&manifest.packs_dir);
        let mesh = MeshPack::from_file(&packs_dir.join("mesh.aspack"))?;
        let low_proxy_path = packs_dir.join("proxy-low.aspack");
        let low_proxy = if low_proxy_path.exists() {
            Some(LowProxyPack::from_file(&low_proxy_path)?)
        } else {
            None
        };
        let skeleton = SkeletonPack::from_file(&packs_dir.join("skeleton.aspack"))?;
        let targets_macro = TargetBank::from_file(&packs_dir.join("targets-macro.aspack"))?;
        let targets_detail = TargetBank::from_file(&packs_dir.join("targets-detail.aspack"))?;

        let faces = match &manifest.faces_index {
            Some(rel) => FacesIndex::from_file(&root.join(rel))?,
            None => FacesIndex::default(),
        };
        let garments = match &manifest.garments_index {
            Some(rel) => GarmentsIndex::from_file(&root.join(rel))?,
            None => GarmentsIndex::default(),
        };
        let wardrobe = match &manifest.wardrobe_index {
            Some(rel) => WardrobeIndex::from_file(&root.join(rel))?,
            None => WardrobeIndex::default(),
        };

        Ok(Self {
            root,
            manifest,
            bone_map,
            mesh,
            low_proxy,
            skeleton,
            targets_macro,
            targets_detail,
            faces,
            garments,
            wardrobe,
            face_layer_cache: FaceLayerCache::default(),
        })
    }

    /// Verify SHA-256 checksums for every file listed in `manifest.json`.
    pub fn verify_checksums(&self) -> Result<usize> {
        for entry in &self.manifest.files {
            let p = self.root.join(&entry.path);
            let bytes = std::fs::read(&p).map_err(|source| Error::Io { path: p, source })?;
            let actual = hex_sha256(&bytes);
            if actual != entry.sha256 {
                return Err(Error::ChecksumMismatch {
                    path: entry.path.clone(),
                    expected: entry.sha256.clone(),
                    actual,
                });
            }
        }
        Ok(self.manifest.files.len())
    }

    /// Assemble a complete runtime character from a ~1 KB `CharacterRecipe`.
    pub fn assemble(
        &self,
        recipe: &CharacterRecipe,
        opts: AssembleOptions,
    ) -> Result<AssembledCharacter> {
        let morph = evaluate_morph(&self.mesh, &self.targets_macro, &self.targets_detail, recipe);
        let body = build_body_mesh(&self.mesh, self.low_proxy.as_ref(), &morph, opts.lod);
        let skinning = self
            .bone_map
            .quantize_skin_weights(&self.skeleton, &body.uv_map, morph.scale_xyz);

        let expressions = if opts.build_expressions {
            Some(build_expression_rig(&body.positions, &morph.landmarks))
        } else {
            None
        };

        let skin_texture = match opts.compose_skin_size {
            Some(sz) if sz > 0 => Some(compose_skin_texture_cached(
                &self.root.join("faces"),
                &self.faces,
                recipe,
                sz,
                Some(&self.face_layer_cache),
            )?),
            _ => None,
        };

        let wardrobe_mounts =
            resolve_wardrobe_mounts(&recipe.wardrobe, &self.wardrobe, morph.landmarks.head_size_m);

        Ok(AssembledCharacter {
            recipe_hash: recipe.cache_key(),
            body,
            skinning,
            landmarks: morph.landmarks,
            expressions,
            skin_texture,
            wardrobe_mounts,
        })
    }
}

fn hex_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}
