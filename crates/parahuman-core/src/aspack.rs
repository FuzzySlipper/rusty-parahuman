//! Binary `.aspack` v1 reader for MPFB2 mesh, low-LOD proxy, skeleton, and morph target banks.

use std::collections::HashMap;
use std::io::Read;
#[cfg(feature = "fs")]
use std::path::Path;

use flate2::read::ZlibDecoder;
use serde::Deserialize;
use serde_json::Value;

use crate::error::{Error, Result};

#[derive(Debug, Deserialize)]
struct AspackHeader {
    #[allow(dead_code)]
    schema: Option<String>,
    #[serde(rename = "rawBytes")]
    raw_bytes: Option<usize>,
    chunks: HashMap<String, ChunkRef>,
    meta: Value,
}

#[derive(Debug, Clone, Deserialize)]
struct ChunkRef {
    offset: usize,
    length: usize,
}

/// Decoded raw `.aspack` v1 container before domain-specific unpacking.
pub struct ParsedAspack {
    pub meta: Value,
    chunks: HashMap<String, ChunkRef>,
    raw: Vec<u8>,
}

impl ParsedAspack {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 16 {
            return Err(Error::InvalidAspack(
                "file is shorter than the 16-byte .aspack header".to_owned(),
            ));
        }
        let header_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let payload_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if 16 + header_len + payload_len > bytes.len() {
            return Err(Error::InvalidAspack(format!(
                "truncated container (need {} bytes, have {})",
                16 + header_len + payload_len,
                bytes.len()
            )));
        }
        let header: AspackHeader = serde_json::from_slice(&bytes[16..16 + header_len])?;
        let compressed = &bytes[16 + header_len..16 + header_len + payload_len];
        let mut decoder = ZlibDecoder::new(compressed);
        let mut raw = Vec::with_capacity(header.raw_bytes.unwrap_or(0));
        decoder
            .read_to_end(&mut raw)
            .map_err(|e| Error::InvalidAspack(format!("zlib inflate failed: {e}")))?;
        Ok(Self {
            meta: header.meta,
            chunks: header.chunks,
            raw,
        })
    }

    fn chunk_bytes(&self, key: &str) -> Result<&[u8]> {
        let r = self
            .chunks
            .get(key)
            .ok_or_else(|| Error::MissingChunk(key.to_owned()))?;
        self.raw
            .get(r.offset..r.offset + r.length)
            .ok_or_else(|| Error::InvalidAspack(format!("chunk {key:?} out of bounds")))
    }

    pub fn read_u8(&self, key: &str) -> Result<Vec<u8>> {
        Ok(self.chunk_bytes(key)?.to_vec())
    }

    pub fn read_u16(&self, key: &str) -> Result<Vec<u16>> {
        let b = self.chunk_bytes(key)?;
        if !b.len().is_multiple_of(2) {
            return Err(Error::InvalidAspack(format!("chunk {key:?} unaligned u16")));
        }
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    pub fn read_i16(&self, key: &str) -> Result<Vec<i16>> {
        let b = self.chunk_bytes(key)?;
        if !b.len().is_multiple_of(2) {
            return Err(Error::InvalidAspack(format!("chunk {key:?} unaligned i16")));
        }
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    pub fn read_f32(&self, key: &str) -> Result<Vec<f32>> {
        let b = self.chunk_bytes(key)?;
        if !b.len().is_multiple_of(4) {
            return Err(Error::InvalidAspack(format!("chunk {key:?} unaligned f32")));
        }
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct EyeAnchorSpec {
    pub center: [f32; 3],
    pub radius: f32,
    pub anchors: Vec<usize>,
    pub offset: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct MeshPack {
    pub skin_verts: usize,
    pub render_verts: usize,
    pub triangles: usize,
    pub base: Vec<f32>,
    pub uv_map: Vec<u16>,
    pub uv: Vec<f32>,
    pub tri: Vec<u16>,
    pub skin_tri: Vec<u16>,
    pub regions: Vec<u8>,
    pub eye_l: EyeAnchorSpec,
    pub eye_r: EyeAnchorSpec,
    pub landmarks: HashMap<String, Vec<usize>>,
}

#[derive(Debug, Deserialize)]
struct MeshMeta {
    #[serde(rename = "skinVerts")]
    skin_verts: usize,
    #[serde(rename = "renderVerts")]
    render_verts: usize,
    triangles: usize,
    #[serde(rename = "eyeL")]
    eye_l: EyeAnchorSpec,
    #[serde(rename = "eyeR")]
    eye_r: EyeAnchorSpec,
    landmarks: HashMap<String, Vec<usize>>,
}

impl MeshPack {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let pack = ParsedAspack::from_bytes(bytes)?;
        let meta: MeshMeta = serde_json::from_value(pack.meta.clone())?;
        Ok(Self {
            skin_verts: meta.skin_verts,
            render_verts: meta.render_verts,
            triangles: meta.triangles,
            base: pack.read_f32("base")?,
            uv_map: pack.read_u16("uvMap")?,
            uv: pack.read_f32("uv")?,
            tri: pack.read_u16("tri")?,
            skin_tri: pack.read_u16("skinTri")?,
            regions: pack.read_u8("regions")?,
            eye_l: meta.eye_l,
            eye_r: meta.eye_r,
            landmarks: meta.landmarks,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TargetSlice {
    pub offset: usize,
    pub count: usize,
}

#[derive(Debug, Clone)]
pub struct TargetBank {
    pub unit: f32,
    pub idx: Vec<u16>,
    pub deltas: Vec<i16>,
    pub targets: HashMap<String, TargetSlice>,
}

#[derive(Debug, Deserialize)]
struct TargetBankMeta {
    unit: f32,
    targets: Vec<(String, usize)>,
}

impl TargetBank {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let pack = ParsedAspack::from_bytes(bytes)?;
        let meta: TargetBankMeta = serde_json::from_value(pack.meta.clone())?;
        let mut targets = HashMap::with_capacity(meta.targets.len());
        let mut offset = 0usize;
        for (name, count) in meta.targets {
            targets.insert(name, TargetSlice { offset, count });
            offset += count;
        }
        Ok(Self {
            unit: meta.unit,
            idx: pack.read_u16("idx")?,
            deltas: pack.read_i16("d")?,
            targets,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawBoneSpec {
    pub name: String,
    pub parent: i32,
    pub kind: String,
    pub world: [f32; 16],
}

#[derive(Debug, Clone)]
pub struct SkeletonPack {
    pub bones: Vec<RawBoneSpec>,
    pub k: usize,
    /// Skin bone indices per skin vertex (`skin_verts * k`).
    pub idx: Vec<u16>,
    /// Normalized skin weights per skin vertex (`skin_verts * k`).
    pub weights: Vec<f32>,
    pub points: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct SkeletonMeta {
    bones: Vec<RawBoneSpec>,
    k: usize,
}

impl SkeletonPack {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let pack = ParsedAspack::from_bytes(bytes)?;
        let meta: SkeletonMeta = serde_json::from_value(pack.meta.clone())?;
        let idx_u8 = pack.read_u8("idx")?;
        let w_u16 = pack.read_u16("w")?;
        let idx = idx_u8.into_iter().map(u16::from).collect();
        let weights = w_u16.into_iter().map(|v| f32::from(v) / 65535.0).collect();
        Ok(Self {
            bones: meta.bones,
            k: meta.k,
            idx,
            weights,
            points: pack.read_f32("points")?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct LowProxyVariant {
    pub id: String,
    pub skin_verts: usize,
    pub render_verts: usize,
    pub triangles: usize,
    pub x_scale: (usize, usize, f32),
    pub y_scale: (usize, usize, f32),
    pub z_scale: (usize, usize, f32),
    pub uv_map: Vec<u16>,
    pub uv: Vec<f32>,
    pub tri: Vec<u16>,
    pub skin_tri: Vec<u16>,
    pub src_v: Vec<u16>,
    pub src_w: Vec<f32>,
    pub offset: Vec<f32>,
    pub regions: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LowProxyPack {
    pub male: LowProxyVariant,
    pub female: LowProxyVariant,
}

#[derive(Debug, Deserialize)]
struct LowVariantMeta {
    id: String,
    #[serde(rename = "skinVerts")]
    skin_verts: usize,
    #[serde(rename = "renderVerts")]
    render_verts: usize,
    triangles: usize,
    #[serde(rename = "xScale")]
    x_scale: (usize, usize, f32),
    #[serde(rename = "yScale")]
    y_scale: (usize, usize, f32),
    #[serde(rename = "zScale")]
    z_scale: (usize, usize, f32),
}

#[derive(Debug, Deserialize)]
struct LowProxyMeta {
    variants: HashMap<String, LowVariantMeta>,
}

impl LowProxyPack {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let pack = ParsedAspack::from_bytes(bytes)?;
        let meta: LowProxyMeta = serde_json::from_value(pack.meta.clone())?;
        Ok(Self {
            male: unpack_low_variant(&pack, &meta, "male")?,
            female: unpack_low_variant(&pack, &meta, "female")?,
        })
    }
}

fn unpack_low_variant(
    pack: &ParsedAspack,
    meta: &LowProxyMeta,
    key: &str,
) -> Result<LowProxyVariant> {
    let raw = meta
        .variants
        .get(key)
        .ok_or_else(|| Error::InvalidAspack(format!("proxy-low.aspack missing variant {key:?}")))?;
    Ok(LowProxyVariant {
        id: raw.id.clone(),
        skin_verts: raw.skin_verts,
        render_verts: raw.render_verts,
        triangles: raw.triangles,
        x_scale: raw.x_scale,
        y_scale: raw.y_scale,
        z_scale: raw.z_scale,
        uv_map: pack.read_u16(&format!("{key}.uvMap"))?,
        uv: pack.read_f32(&format!("{key}.uv"))?,
        tri: pack.read_u16(&format!("{key}.tri"))?,
        skin_tri: pack.read_u16(&format!("{key}.skinTri"))?,
        src_v: pack.read_u16(&format!("{key}.srcV"))?,
        src_w: pack.read_f32(&format!("{key}.srcW"))?,
        offset: pack.read_f32(&format!("{key}.offset"))?,
        regions: pack.read_u8(&format!("{key}.regions"))?,
    })
}

/// One LOD mesh of a canonical garment template in `packs/garments.aspack`.
#[derive(Debug, Clone)]
pub struct GarmentLodMesh {
    pub verts: usize,
    pub triangles: usize,
    pub outer_verts: usize,
    /// Primary garment texture UV coordinates (`verts * 2`, `flipY = false`).
    /// Holds decoupled semantic UV Atlas `v2` when `template.uv_layout == "v2"`,
    /// or `v1` when `template.uv_layout == "v1"`.
    pub uv: Vec<f32>,
    /// Optional legacy `packTwoPanels` `v1` UV coordinates (`verts * 2`) on the
    /// same vertex buffer, used for legacy `"v1"` textures on `"v2"` shells.
    pub uv_v1: Option<Vec<f32>>,
    /// Triangle index buffer (`triangles * 3`).
    pub tri: Vec<u16>,
    /// Skin-cage source skin vertex indices (`verts * bind_k`).
    pub src_v: Vec<u16>,
    /// Skin-cage normalized weights (`verts * bind_k`).
    pub src_w: Vec<f32>,
    /// Rest-pose offset relative to weighted skin cage (`verts * 3`).
    pub offset: Vec<f32>,
    /// Top-4 Mixamo joint indices (`verts * 4`).
    pub joints: Vec<u8>,
    /// Top-4 normalized Mixamo skin weights (`verts * 4`).
    pub weights: Vec<f32>,
    /// Per-vertex region flags (`SLEEVE_L`, `SLEEVE_R`, `WAIST_BAND`, `OUTER_SHELL`).
    pub flags: Vec<u8>,
    /// Optional per-vertex soft-body pin weights (`0.0..=1.0`, present when `soft_capable`).
    pub pin_weights: Option<Vec<f32>>,
    /// Optional per-vertex soft-body anchor joint index (present when `soft_capable`).
    pub pin_joints: Option<Vec<u8>>,
}

/// One canonical garment style/variant in `packs/garments.aspack`.
#[derive(Debug, Clone)]
pub struct GarmentTemplate {
    pub id: String,
    pub garment: String,
    pub slot: String,
    pub variant: String,
    /// Optional sleeve-length bucket (`"sleeveless"`, `"short"`, `"long"`, or empty).
    pub sleeve: String,
    /// Optional hem-length bucket (`"default"`, `"calf"`, `"long"`, or empty).
    pub hem: String,
    /// UV atlas layout version (`"v1"` or `"v2"`).
    pub uv_layout: String,
    pub skin_clearance: bool,
    pub solidified: bool,
    pub soft_capable: bool,
    pub low: GarmentLodMesh,
    pub medium: GarmentLodMesh,
}

/// Canonical garment shell pack (`packs/garments.aspack`, Den #11512).
#[derive(Debug, Clone, Default)]
pub struct GarmentsPack {
    pub bind_k: usize,
    pub garments: std::collections::BTreeMap<String, GarmentTemplate>,
}

#[derive(Debug, Deserialize)]
struct GarmentLodMeta {
    verts: usize,
    triangles: usize,
    #[serde(rename = "outerVerts")]
    outer_verts: usize,
}

#[derive(Debug, Deserialize)]
struct GarmentTemplateMeta {
    id: String,
    garment: String,
    slot: String,
    variant: String,
    #[serde(default)]
    sleeve: String,
    #[serde(default)]
    hem: String,
    #[serde(rename = "uvLayout", default = "default_uv_layout_meta")]
    uv_layout: String,
    #[serde(rename = "hasUvV1", default)]
    has_uv_v1: bool,
    #[serde(rename = "skinClearance", default = "default_true_meta")]
    skin_clearance: bool,
    #[serde(default)]
    solidified: bool,
    #[serde(rename = "softCapable", default)]
    soft_capable: bool,
    lods: HashMap<String, GarmentLodMeta>,
}

fn default_true_meta() -> bool {
    true
}

fn default_uv_layout_meta() -> String {
    "v1".to_owned()
}

#[derive(Debug, Deserialize)]
struct GarmentsPackMeta {
    schema: String,
    #[serde(rename = "bindK")]
    bind_k: usize,
    garments: std::collections::BTreeMap<String, GarmentTemplateMeta>,
}

impl GarmentsPack {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut ignored = Vec::new();
        Self::from_bytes_with_warnings(bytes, &mut ignored)
    }

    /// Reads `packs/garments.aspack`, recording non-fatal schema mismatches on
    /// `warnings` instead of refusing trusted content.
    pub fn from_bytes_with_warnings(bytes: &[u8], warnings: &mut Vec<String>) -> Result<Self> {
        let pack = ParsedAspack::from_bytes(bytes)?;
        let meta: GarmentsPackMeta = serde_json::from_value(pack.meta.clone())?;
        if meta.schema != "parahuman-garments-pack/1" {
            warnings.push(format!(
                "packs/garments.aspack: unexpected schema {:?} (expected \"parahuman-garments-pack/1\")",
                meta.schema
            ));
        }
        let mut garments = std::collections::BTreeMap::new();
        for (id, gm) in meta.garments {
            let low = unpack_garment_lod(&pack, &id, "low", &gm)?;
            let medium = unpack_garment_lod(&pack, &id, "medium", &gm)?;
            garments.insert(
                id,
                GarmentTemplate {
                    id: gm.id,
                    garment: gm.garment,
                    slot: gm.slot,
                    variant: gm.variant,
                    sleeve: gm.sleeve,
                    hem: gm.hem,
                    uv_layout: gm.uv_layout,
                    skin_clearance: gm.skin_clearance,
                    solidified: gm.solidified,
                    soft_capable: gm.soft_capable,
                    low,
                    medium,
                },
            );
        }
        Ok(Self {
            bind_k: meta.bind_k,
            garments,
        })
    }

    /// Resolve a garment template by `(garment, variant)` (trying `"{garment}:{variant}"`
    /// first, then `garment`).
    pub fn resolve(&self, garment: &str, variant: &str) -> Option<&GarmentTemplate> {
        if !variant.is_empty() && variant != "crew" && variant != "default" {
            let keyed = format!("{garment}:{variant}");
            if let Some(t) = self.garments.get(&keyed) {
                return Some(t);
            }
        }
        self.garments.get(garment)
    }

    /// Resolve a garment template using optional explicit `shell_hint`, `variant`
    /// (neckline/bottom/cloak variant), `sleeve` bucket (`"long"`, `"short"`,
    /// `"sleeveless"`), and `hem` bucket (`"calf"`, `"long"`).
    ///
    /// Falls back gracefully to shorter/default canonical shells when an older
    /// `packs/garments.aspack` does not contain the specialized variant.
    pub fn resolve_with_options(
        &self,
        shell_hint: Option<&str>,
        garment: &str,
        variant: &str,
        sleeve: Option<&str>,
        hem: Option<&str>,
    ) -> Option<&GarmentTemplate> {
        if let Some(id) = shell_hint.filter(|s| !s.is_empty()) {
            if let Some(t) = self.garments.get(id) {
                return Some(t);
            }
        }

        let is_default_variant = variant.is_empty() || variant == "crew" || variant == "default";

        // 1. Metadata match when sleeve/hem buckets are explicitly requested.
        if let Some(slv) = sleeve.filter(|s| !s.is_empty()) {
            if let Some(h) = hem.filter(|s| !s.is_empty()) {
                if let Some(t) = self.garments.values().find(|t| {
                    t.garment == garment
                        && t.sleeve == slv
                        && t.hem == h
                        && (t.variant == variant || (is_default_variant && t.variant == "crew"))
                }) {
                    return Some(t);
                }
            }
            if let Some(t) = self.garments.values().find(|t| {
                t.garment == garment
                    && t.sleeve == slv
                    && (t.variant == variant || (is_default_variant && t.variant == "crew"))
            }) {
                return Some(t);
            }
            // Key-convention fallback (`"{garment}:{variant}:{sleeve}"` or `"{garment}:{sleeve}"`).
            if !is_default_variant {
                let keyed = format!("{garment}:{variant}:{slv}");
                if let Some(t) = self.garments.get(&keyed) {
                    return Some(t);
                }
            }
            let keyed = format!("{garment}:{slv}");
            if let Some(t) = self.garments.get(&keyed) {
                return Some(t);
            }
            // Metadata match for default neckline with the requested sleeve length
            // before dropping back to a short-sleeved shell.
            if let Some(t) = self.garments.values().find(|t| {
                t.garment == garment
                    && t.sleeve == slv
                    && (t.variant == "crew" || t.variant == "default")
            }) {
                return Some(t);
            }
        }

        if let Some(h) = hem.filter(|s| !s.is_empty()) {
            if let Some(t) = self.garments.values().find(|t| {
                t.garment == garment
                    && t.hem == h
                    && (t.variant == variant || (is_default_variant && t.variant == "crew"))
            }) {
                return Some(t);
            }
            let keyed = format!("{garment}:{h}");
            if let Some(t) = self.garments.get(&keyed) {
                return Some(t);
            }
        }

        self.resolve(garment, variant)
    }
}

fn unpack_garment_lod(
    pack: &ParsedAspack,
    id: &str,
    lod_key: &str,
    gm: &GarmentTemplateMeta,
) -> Result<GarmentLodMesh> {
    let lm = gm.lods.get(lod_key).ok_or_else(|| {
        Error::InvalidAspack(format!("missing LOD {lod_key:?} on garment {id:?}"))
    })?;
    let p = format!("{id}.{lod_key}");
    let (pin_weights, pin_joints) = if gm.soft_capable {
        (
            Some(pack.read_f32(&format!("{p}.pinW"))?),
            Some(pack.read_u8(&format!("{p}.pinJ"))?),
        )
    } else {
        (None, None)
    };
    let uv_v1_key = format!("{p}.uv_v1");
    let uv_v1 = if gm.has_uv_v1 || pack.chunks.contains_key(&uv_v1_key) {
        Some(pack.read_f32(&uv_v1_key)?)
    } else {
        None
    };
    Ok(GarmentLodMesh {
        verts: lm.verts,
        triangles: lm.triangles,
        outer_verts: lm.outer_verts,
        uv: pack.read_f32(&format!("{p}.uv"))?,
        uv_v1,
        tri: pack.read_u16(&format!("{p}.tri"))?,
        src_v: pack.read_u16(&format!("{p}.srcV"))?,
        src_w: pack.read_f32(&format!("{p}.srcW"))?,
        offset: pack.read_f32(&format!("{p}.offset"))?,
        joints: pack.read_u8(&format!("{p}.joints"))?,
        weights: pack.read_f32(&format!("{p}.weights"))?,
        flags: pack.read_u8(&format!("{p}.flags"))?,
        pin_weights,
        pin_joints,
    })
}

/// Default neutral byte value in `packs/skin-lines.aspack` (Asset Studio
/// `packages/parahuman/src/skin/lines.ts::LINE_NEUTRAL`).
pub const SKIN_LINE_NEUTRAL: u8 = 128;

/// Drawn anatomical body line/highlight layer (`packs/skin-lines.aspack`) in
/// canonical MPFB2 skin UVs (`neutral` = leave skin alone, darker draws a line,
/// lighter draws a highlight).
///
/// Ported from Asset Studio `packages/parahuman/src/skin/lines.ts::decodeLineSet`.
#[derive(Debug, Clone)]
pub struct SkinLinesPack {
    pub name: String,
    pub size: u32,
    pub neutral: u8,
    /// RGB8 texels (`size * size * 3`), top-to-bottom in canonical MPFB2 UV space.
    pub data: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct SkinLinesMeta {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    name: Option<String>,
    size: u32,
    #[serde(default = "default_skin_line_neutral")]
    neutral: u8,
}

fn default_skin_line_neutral() -> u8 {
    SKIN_LINE_NEUTRAL
}

impl SkinLinesPack {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut ignored = Vec::new();
        Self::from_bytes_with_warnings(bytes, &mut ignored)
    }

    /// Reads `packs/skin-lines.aspack`, recording non-fatal metadata mismatches
    /// on `warnings` instead of refusing trusted content.
    pub fn from_bytes_with_warnings(bytes: &[u8], warnings: &mut Vec<String>) -> Result<Self> {
        let pack = ParsedAspack::from_bytes(bytes)?;
        let meta: SkinLinesMeta = serde_json::from_value(pack.meta.clone())?;
        if meta.kind.as_deref() != Some("skin-lines") {
            warnings.push(format!(
                "packs/skin-lines.aspack: unexpected meta.kind {:?} (expected \"skin-lines\")",
                meta.kind
            ));
        }
        let data = pack.read_u8("lines")?;
        let needed = (meta.size as usize)
            .checked_mul(meta.size as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::InvalidAspack("skin-lines size overflow".to_owned()))?;
        if meta.size == 0 || data.len() < needed {
            return Err(Error::InvalidAspack(format!(
                "packs/skin-lines.aspack: need {needed} bytes for {}x{} RGB, have {}",
                meta.size,
                meta.size,
                data.len()
            )));
        }
        Ok(Self {
            name: meta.name.unwrap_or_else(|| "skin-lines".to_owned()),
            size: meta.size,
            neutral: meta.neutral.max(1),
            data,
        })
    }
}
