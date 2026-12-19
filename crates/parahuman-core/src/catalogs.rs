//! Catalogs for modular face layers, canonical garment textures, and fitted wardrobe pieces.

#[cfg(feature = "fs")]
use std::path::Path;

use serde::{Deserialize, Serialize};

#[cfg(feature = "fs")]
use crate::error::Error;
use crate::error::Result;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FaceLayerEntry {
    pub id: String,
    pub slot: String,
    #[serde(default)]
    pub label: String,
    pub file: String,
    #[serde(rename = "blendMode")]
    pub blend_mode: String,
    #[serde(rename = "defaultTint")]
    pub default_tint: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub source: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct FacesIndex {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub layers: Vec<FaceLayerEntry>,
}

/// Normalizes face/skin layer slot aliases so product overlays and recipes can
/// spell full-body skin detail as `"bodySkin"`, `"body_skin"`, `"skinDetail"`,
/// or `"skin_detail"` (and `"facialHair"` / `"facial_hair"`).
pub fn canonical_face_slot(slot: &str) -> &str {
    match slot {
        "bodySkin" | "body_skin" | "skinDetail" | "skin_detail" => "body_skin",
        "facialHair" | "facial_hair" => "facial_hair",
        other => other,
    }
}

impl FacesIndex {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(raw)?)
    }

    pub fn find(&self, slot: &str, id: &str) -> Option<&FaceLayerEntry> {
        let want = canonical_face_slot(slot);
        self.layers
            .iter()
            .find(|l| canonical_face_slot(&l.slot) == want && l.id == id)
    }

    pub fn by_slot(&self, slot: &str) -> Vec<&FaceLayerEntry> {
        let want = canonical_face_slot(slot);
        self.layers
            .iter()
            .filter(|l| canonical_face_slot(&l.slot) == want)
            .collect()
    }
}

/// Measured vertical UV bounds (`[vMin, vMax]`) for legacy `v1` `packTwoPanels`
/// garment textures whose baked sleeve/hem scale differs from the canonical shell.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct GarmentUvBounds {
    #[serde(rename = "vMin")]
    pub v_min: f32,
    #[serde(rename = "vMax")]
    pub v_max: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GarmentTextureEntry {
    pub id: String,
    pub garment: String,
    pub slot: String,
    pub label: Option<String>,
    pub file: String,
    #[serde(default)]
    pub pixelated: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional canonical template ID hint in `packs/garments.aspack` (e.g. `"robe:mandarin:long"`).
    #[serde(default)]
    pub shell: Option<String>,
    /// Optional sleeve-length bucket (`"sleeveless"`, `"short"`, `"long"`).
    #[serde(default)]
    pub sleeve: Option<String>,
    /// Optional UV atlas layout version (`"v1"` or `"v2"`, defaults to `"v1"`).
    #[serde(rename = "uvLayout", default)]
    pub uv_layout: Option<String>,
    /// Optional vertical UV span for remapping legacy `"v1"` textures onto canonical shells.
    #[serde(rename = "uvBounds", default)]
    pub uv_bounds: Option<GarmentUvBounds>,
    /// When `true`, neutral-silver / desaturated garment sheets accept runtime
    /// shadow-preserving dye tinting (`garmentTints[slot]` -> `outfit.<slot>Color` -> `defaultTint`).
    #[serde(default)]
    pub tintable: bool,
    /// Optional default hex dye swatch when `tintable` is `true` and the recipe
    /// provides neither `garmentTints[slot]` nor `outfit.<slot>Color`.
    #[serde(rename = "defaultTint", default)]
    pub default_tint: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct GarmentsIndex {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub textures: Vec<GarmentTextureEntry>,
}

impl GarmentsIndex {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(raw)?)
    }

    pub fn find(&self, slot: &str, id: &str) -> Option<&GarmentTextureEntry> {
        self.textures.iter().find(|t| t.slot == slot && t.id == id)
    }
}

/// How headwear interacts with an equipped `hair` piece.
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::HairPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HairPolicy {
    Hide,
    Keep,
    TuckCrown,
}

/// Declarative bone-box attachment & cross-slot interaction metadata for open
/// wardrobe slots (built-in frontier slots and product-defined custom slots).
///
/// Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::WardrobeAttachSpec`.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WardrobeAttachSpec {
    /// Fitting mode (`"bone-box"` default for generic slots).
    pub mode: Option<String>,
    /// Logical bone (`"head"`, `"neck"`, `"spine"`, `"chest"`, `"hips"`,
    /// `"shoulder.L"`, etc.) or exact Mixamo joint name.
    pub bone: Option<String>,
    /// Target box minimum in metres at 1.68 m height relative to the anchor joint
    /// (or relative to `skull_origin` scaled by `skull_scale` when anchored to `head`).
    pub box_min_m: Option<[f32; 3]>,
    /// Target box maximum in metres at 1.68 m height relative to the anchor joint.
    pub box_max_m: Option<[f32; 3]>,
    /// Other wardrobe slots suppressed when this piece is equipped (e.g. `["hair"]`).
    #[serde(default)]
    pub hides_slots: Vec<String>,
    /// Procedural mesh names suppressed in Asset Studio (preserved for metadata parity).
    #[serde(default)]
    pub hide_procedural: Vec<String>,
    /// Headwear interaction with the `hair` slot (`"hide"`, `"keep"`, `"tuck-crown"`).
    pub hair_policy: Option<HairPolicy>,
    /// Height above `skull_origin.y` (metres at reference skull scale) where
    /// `"tuck-crown"` compression begins (default `0.095`).
    pub tuck_crown_y_m: Option<f32>,
    /// Radial compression factor for `"tuck-crown"` (default `0.78`, clamped `0.55..=0.98`).
    pub tuck_crown_scale: Option<f32>,
}

/// Built-in default attachment presets for standard open slots, matching
/// Asset Studio `packages/editors/src/parahuman-wardrobe.ts::DEFAULT_SLOT_ATTACH_PRESETS`.
pub fn default_slot_attach_preset(slot: &str) -> Option<WardrobeAttachSpec> {
    let spec = match slot {
        "hat" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("head".to_owned()),
            box_min_m: Some([-0.145, 0.075, -0.155]),
            box_max_m: Some([0.145, 0.245, 0.155]),
            hair_policy: Some(HairPolicy::TuckCrown),
            tuck_crown_y_m: Some(0.095),
            tuck_crown_scale: Some(0.78),
            ..Default::default()
        },
        "helmet" => WardrobeAttachSpec {
            hair_policy: Some(HairPolicy::Hide),
            ..Default::default()
        },
        "neck" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("neck".to_owned()),
            box_min_m: Some([-0.110, -0.095, -0.095]),
            box_max_m: Some([0.110, 0.045, 0.115]),
            ..Default::default()
        },
        "pack" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("chest".to_owned()),
            box_min_m: Some([-0.160, -0.220, -0.260]),
            box_max_m: Some([0.160, 0.140, -0.070]),
            ..Default::default()
        },
        "satchel" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("hips".to_owned()),
            box_min_m: Some([0.110, -0.180, -0.110]),
            box_max_m: Some([0.270, 0.040, 0.110]),
            ..Default::default()
        },
        "bandolier" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("chest".to_owned()),
            box_min_m: Some([-0.180, -0.220, -0.150]),
            box_max_m: Some([0.180, 0.180, 0.160]),
            ..Default::default()
        },
        "eyewear" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("head".to_owned()),
            box_min_m: Some([-0.078, 0.068, -0.022]),
            box_max_m: Some([0.078, 0.114, 0.110]),
            ..Default::default()
        },
        "horns" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("head".to_owned()),
            box_min_m: Some([-0.220, 0.085, -0.140]),
            box_max_m: Some([0.220, 0.340, 0.140]),
            hair_policy: Some(HairPolicy::Keep),
            ..Default::default()
        },
        "wings" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("chest".to_owned()),
            box_min_m: Some([-0.680, -0.340, -0.460]),
            box_max_m: Some([0.680, 0.440, -0.080]),
            ..Default::default()
        },
        "tail" => WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("hips".to_owned()),
            box_min_m: Some([-0.140, -0.520, -0.620]),
            box_max_m: Some([0.140, 0.080, -0.070]),
            ..Default::default()
        },
        _ => return None,
    };
    Some(spec)
}

/// How a wardrobe piece is fitted to a body: Asset Studio's piece `fit`.
/// A value left out takes the fitter's default for the piece's slot.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WardrobeFitSpec {
    /// The side the piece was authored for, `"L"` or `"R"`.
    pub source_side: Option<String>,
    /// Euler angles in degrees, three.js `XYZ` order.
    #[serde(default)]
    pub rot_deg: [f32; 3],
    pub scale_mult: Option<[f32; 3]>,
    /// Metres at a 1.68 m body.
    pub offset_m: Option<[f32; 3]>,
    pub target_height_m: Option<f32>,
    pub target_width_m: Option<f32>,
    pub target_length_m: Option<f32>,
    pub cuff_flare: Option<f32>,
    pub radial_clearance_m: Option<f32>,
    /// Maximum trouser-tuck radius inside a boot shaft (metres at 1.68 m height).
    pub tuck_max_rad_m: Option<f32>,
    /// When true (e.g. neutral-silver beards), runtime tinting applies the
    /// character's `facialHairColor` / `style.hairColor`.
    #[serde(default)]
    pub tintable: bool,
    /// Optional shorthand headwear hair policy (used when `attach.hair_policy` is unset).
    pub hair_policy: Option<HairPolicy>,
    pub tuck_crown_y_m: Option<f32>,
    pub tuck_crown_scale: Option<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WardrobeIndexEntry {
    pub id: String,
    pub slot: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub file: String,
    pub meta: Option<String>,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub tris: usize,
    #[serde(default)]
    pub fit: Option<WardrobeFitSpec>,
    #[serde(default)]
    pub attach: Option<WardrobeAttachSpec>,
    /// When `true`, this piece accepts runtime shadow-preserving dye tinting
    /// (`wardrobeTints[slot]` -> hair/beard color -> `defaultTint`).
    #[serde(default)]
    pub tintable: bool,
    /// Optional default hex dye swatch for `tintable` wardrobe pieces (e.g. felt hats, cravats).
    #[serde(rename = "defaultTint", default)]
    pub default_tint: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct WardrobeIndex {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub pieces: Vec<WardrobeIndexEntry>,
}

impl WardrobeIndex {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let dir = path.parent().unwrap_or_else(|| Path::new(""));
        Self::from_bytes(&raw, |meta| std::fs::read(dir.join(meta)).ok())
    }

    /// Reads the index and each piece's optional `fit` and `attach` metadata,
    /// which `meta` returns by its path relative to the index.
    pub fn from_bytes<B: AsRef<[u8]>>(
        raw: &[u8],
        mut meta: impl FnMut(&str) -> Option<B>,
    ) -> Result<Self> {
        let mut idx: Self = serde_json::from_slice(raw)?;
        for p in &mut idx.pieces {
            if let Some(meta_bytes) = p.meta.as_deref().and_then(&mut meta) {
                #[derive(Deserialize)]
                struct PieceMeta {
                    fit: Option<WardrobeFitSpec>,
                    attach: Option<WardrobeAttachSpec>,
                    #[serde(default)]
                    tintable: bool,
                    #[serde(rename = "defaultTint", default)]
                    default_tint: Option<String>,
                }
                if let Ok(pm) = serde_json::from_slice::<PieceMeta>(meta_bytes.as_ref()) {
                    if p.fit.is_none() {
                        p.fit = pm.fit;
                    }
                    if p.attach.is_none() {
                        p.attach = pm.attach;
                    }
                    p.tintable |= pm.tintable;
                    if p.default_tint.is_none() {
                        p.default_tint = pm.default_tint;
                    }
                }
            }
        }
        Ok(idx)
    }

    pub fn find(&self, slot: &str, id: &str) -> Option<&WardrobeIndexEntry> {
        self.pieces.iter().find(|p| p.slot == slot && p.id == id)
    }

    pub fn by_slot(&self, slot: &str) -> Vec<&WardrobeIndexEntry> {
        self.pieces.iter().filter(|p| p.slot == slot).collect()
    }
}
