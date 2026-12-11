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
        if bytes.len() < 16 || &bytes[0..4] != b"ASPK" || bytes[4] != 1 {
            return Err(Error::InvalidAspack(
                "expected magic \"ASPK\" with version 1".to_owned(),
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
