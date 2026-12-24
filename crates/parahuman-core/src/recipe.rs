//! Compact (~1 KB) `parahuman/1` Character DNA recipe and deterministic seeded NPC generator.

use std::collections::BTreeMap;
#[cfg(feature = "fs")]
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::catalogs::{FacesIndex, GarmentsIndex, WardrobeIndex};
#[cfg(feature = "fs")]
use crate::error::Error;
use crate::error::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Gender {
    Female,
    Male,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lod {
    Low,
    Medium,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceLayerSelection {
    #[serde(rename = "skinMode", default = "default_skin_mode")]
    pub skin_mode: String,
    #[serde(default)]
    pub eyes: String,
    #[serde(default)]
    pub brows: String,
    #[serde(default)]
    pub lips: String,
    #[serde(default)]
    pub nose: String,
    #[serde(default)]
    pub complexion: String,
    #[serde(rename = "facialHair", default)]
    pub facial_hair: String,
    #[serde(default)]
    pub irises: String,
    /// Optional full-body canonical-UV skin detail layer (scales, stone-troll
    /// crags, scars, tattoos, body hair), independent of face `complexion`.
    #[serde(
        rename = "bodySkin",
        alias = "skinDetail",
        alias = "body_skin",
        alias = "skin_detail",
        default
    )]
    pub body_skin: String,
    #[serde(rename = "browColor", default)]
    pub brow_color: String,
    #[serde(rename = "lipColor", default)]
    pub lip_color: String,
    #[serde(rename = "complexionColor", default)]
    pub complexion_color: String,
    #[serde(rename = "facialHairColor", default)]
    pub facial_hair_color: String,
    /// Optional hex tint for `bodySkin` (`tint-alpha` layers).
    #[serde(
        rename = "bodySkinColor",
        alias = "skinDetailColor",
        alias = "body_skin_color",
        alias = "skin_detail_color",
        default
    )]
    pub body_skin_color: String,
    #[serde(default = "default_true")]
    pub nearest: bool,
    /// Optional quantized iris grid resolution in `amiga-pixel` mode (default `18`,
    /// clamped `4..=64`; e.g. `9` for 256px pixel registers).
    #[serde(rename = "irisPx", default)]
    pub iris_px: Option<u32>,
}

fn default_skin_mode() -> String {
    "amiga-pixel".to_owned()
}
fn default_true() -> bool {
    true
}

impl Default for FaceLayerSelection {
    fn default() -> Self {
        Self {
            skin_mode: default_skin_mode(),
            eyes: String::new(),
            brows: String::new(),
            lips: String::new(),
            nose: String::new(),
            complexion: String::new(),
            facial_hair: String::new(),
            irises: String::new(),
            body_skin: String::new(),
            brow_color: String::new(),
            lip_color: String::new(),
            complexion_color: String::new(),
            facial_hair_color: String::new(),
            body_skin_color: String::new(),
            nearest: true,
            iris_px: None,
        }
    }
}

/// Serialized `parahuman/1` character DNA recipe (~1 KB JSON).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterRecipe {
    #[serde(default = "default_schema")]
    pub schema: String,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub gender: Option<Gender>,
    #[serde(default = "default_lod")]
    pub quality: Lod,
    #[serde(rename = "surfaceMode", default = "default_surface")]
    pub surface_mode: String,
    #[serde(default = "default_pose")]
    pub pose: String,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
    #[serde(rename = "faceLayers", default)]
    pub face_layers: FaceLayerSelection,
    #[serde(rename = "garmentTextures", default)]
    pub garment_textures: BTreeMap<String, String>,
    /// Optional per-slot hex dye tints (`"top"`, `"bottom"`, `"armor"`, `"cloak"`)
    /// applied via shadow-preserving dye tinting on `"tintable": true` garment textures.
    #[serde(rename = "garmentTints", default)]
    pub garment_tints: BTreeMap<String, String>,
    #[serde(default)]
    pub wardrobe: BTreeMap<String, String>,
    /// Optional per-slot hex dye tints (`"hat"`, `"neck"`, `"hair"`, `"beard"`, etc.)
    /// applied via shadow-preserving dye tinting on `"tintable": true` wardrobe pieces.
    #[serde(rename = "wardrobeTints", default)]
    pub wardrobe_tints: BTreeMap<String, String>,
    /// Optional cloth-capable slots (`"cloak"`, `"skirt"`, `"robe"`, `"tunic"`)
    /// opted into soft-body simulation instead of rigid Mixamo baking.
    /// Empty by default (every slot bakes rigidly with full Mixamo-22 skinning).
    #[serde(rename = "softSlots", default)]
    pub soft_slots: Vec<String>,
    /// Cloth-capable slots, garments or garment ids whose shells stay in the
    /// body, skinned, and say how far each vertex is held to the pose, so the
    /// renderer can move the loose ones as cloth. Empty by default.
    #[serde(rename = "solvedSlots", default)]
    pub solved_slots: Vec<String>,
}

fn default_schema() -> String {
    "parahuman/1".to_owned()
}
fn default_lod() -> Lod {
    Lod::Medium
}
fn default_surface() -> String {
    "styled".to_owned()
}
fn default_pose() -> String {
    "portrait".to_owned()
}

impl Default for CharacterRecipe {
    fn default() -> Self {
        Self {
            schema: default_schema(),
            preset: Some("mpfb-wayfarer".to_owned()),
            gender: Some(Gender::Female),
            quality: Lod::Medium,
            surface_mode: default_surface(),
            pose: default_pose(),
            seed: Some(1),
            params: BTreeMap::new(),
            face_layers: FaceLayerSelection::default(),
            garment_textures: BTreeMap::new(),
            garment_tints: BTreeMap::new(),
            wardrobe: BTreeMap::new(),
            wardrobe_tints: BTreeMap::new(),
            soft_slots: Vec::new(),
            solved_slots: Vec::new(),
        }
    }
}

impl CharacterRecipe {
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

    pub fn param_f32(&self, key: &str, default: f32) -> f32 {
        self.params
            .get(key)
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(default)
    }

    pub fn param_str<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        self.params
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or(default)
    }

    pub(crate) fn requests_gnm(&self) -> bool {
        let id = self.param_str("frame.basis", "mpfb");
        id == "gnm" || id.starts_with("gnm-fit-")
    }

    /// Resolve binary gender scalar (`0.0` female, `1.0` male) respecting explicit `gender` field.
    pub fn gender_scalar(&self) -> f32 {
        match self.gender {
            Some(Gender::Female) => 0.0,
            Some(Gender::Male) => 1.0,
            None => {
                let raw = self.param_f32("body.gender", 0.5);
                if raw < 0.5 {
                    0.0
                } else {
                    1.0
                }
            }
        }
    }

    /// Effective hex color string for tintable hairpieces (`params["style.hairColor"]`).
    pub fn hair_color_hex(&self) -> Option<&str> {
        let s = self.param_str("style.hairColor", "").trim();
        (!s.is_empty()).then_some(s)
    }

    /// Effective hex color string for tintable beards (`faceLayers.facialHairColor`,
    /// falling back to `params["style.beardColor"]`, then `params["style.hairColor"]`).
    pub fn beard_color_hex(&self) -> Option<&str> {
        let candidates = [
            self.face_layers.facial_hair_color.as_str(),
            self.param_str("style.beardColor", ""),
            self.param_str("style.hairColor", ""),
        ];
        candidates
            .into_iter()
            .map(str::trim)
            .find(|s| !s.is_empty())
    }

    /// Stable FNV-1a 64-bit hash of the canonical recipe JSON for runtime mesh/texture caching.
    pub fn cache_key(&self) -> u64 {
        fnv1a(serde_json::to_string(self).unwrap_or_default().as_bytes())
    }
}

/// FNV-1a 64-bit.
pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Archetype profile constraining random NPC generation for townsfolk, guards, adventurers, etc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NpcArchetype {
    Townsfolk,
    Guard,
    Adventurer,
    Noble,
}

/// Deterministic xorshift64* PRNG for repeatable cross-platform NPC generation.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e3779b97f4a7c15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
    fn pick<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        if slice.is_empty() {
            None
        } else {
            Some(&slice[(self.next_u64() as usize) % slice.len()])
        }
    }
}

const SKIN_TONES: &[&str] = &[
    "#f0cdb4", "#e3b899", "#d8a584", "#c9926f", "#b27956", "#8d5b3e", "#69412c",
];
const HAIR_COLORS: &[&str] = &[
    "#231b18", "#3b281e", "#5a3824", "#8a502b", "#b27a3d", "#c8a96e", "#7c7774",
];
const EYE_COLORS: &[&str] = &[
    "#3a5f7a", "#4b859a", "#4e7a48", "#6d5232", "#473524", "#707b82",
];

/// Generate a deterministic, anatomically coherent `parahuman/1` NPC recipe from a 64-bit seed.
pub fn generate_npc(
    seed: u64,
    archetype: NpcArchetype,
    gender_override: Option<Gender>,
    faces: &FacesIndex,
    garments: &GarmentsIndex,
    wardrobe: &WardrobeIndex,
) -> CharacterRecipe {
    let mut rng = Rng::new(seed);
    let gender = gender_override.unwrap_or_else(|| {
        if rng.f32() < 0.5 {
            Gender::Female
        } else {
            Gender::Male
        }
    });
    let is_male = gender == Gender::Male;

    let (muscle_lo, muscle_hi, weight_lo, weight_hi, age_lo, age_hi) = match archetype {
        NpcArchetype::Townsfolk => (0.22, 0.58, 0.28, 0.72, 0.25, 0.85),
        NpcArchetype::Guard => (0.55, 0.88, 0.35, 0.62, 0.28, 0.65),
        NpcArchetype::Adventurer => (0.42, 0.78, 0.25, 0.52, 0.24, 0.58),
        NpcArchetype::Noble => (0.18, 0.48, 0.24, 0.65, 0.26, 0.78),
    };

    let height = if is_male {
        rng.range(1.68, 1.90)
    } else {
        rng.range(1.56, 1.78)
    };
    let muscle = rng.range(muscle_lo, muscle_hi);
    let weight = rng.range(weight_lo, weight_hi);
    let age = rng.range(age_lo, age_hi);
    let chest_shape = if is_male {
        rng.range(0.04, 0.16)
    } else {
        rng.range(0.28, 0.62)
    };

    let mut params: BTreeMap<String, Value> = BTreeMap::new();
    let put_f = |map: &mut BTreeMap<String, Value>, k: &str, v: f32| {
        map.insert(k.to_owned(), Value::from((v * 1000.0).round() / 1000.0));
    };
    put_f(&mut params, "body.gender", if is_male { 1.0 } else { 0.0 });
    put_f(&mut params, "body.height", height);
    put_f(&mut params, "body.muscle", muscle);
    put_f(&mut params, "body.weight", weight);
    put_f(&mut params, "body.age", age);
    put_f(&mut params, "body.proportions", rng.range(0.35, 0.68));
    put_f(&mut params, "body.chestShape", chest_shape);
    put_f(&mut params, "head.jawWidth", rng.range(-0.35, 0.35));
    put_f(&mut params, "head.cheekbones", rng.range(-0.30, 0.35));
    put_f(&mut params, "head.noseLength", rng.range(-0.30, 0.30));
    put_f(&mut params, "head.noseWidth", rng.range(-0.30, 0.30));

    let skin_tone = *rng.pick(SKIN_TONES).unwrap_or(&"#d8a584");
    let hair_color = *rng.pick(HAIR_COLORS).unwrap_or(&"#5a3824");
    let eye_color = *rng.pick(EYE_COLORS).unwrap_or(&"#4b859a");
    params.insert("style.skinTone".to_owned(), Value::from(skin_tone));
    params.insert("style.hairColor".to_owned(), Value::from(hair_color));
    params.insert("style.eyeColor".to_owned(), Value::from(eye_color));

    // Pick modular face layers from catalog
    let mut face_layers = FaceLayerSelection {
        skin_mode: "amiga-pixel".to_owned(),
        brow_color: hair_color.to_owned(),
        nearest: true,
        ..Default::default()
    };
    if let Some(e) = rng.pick(&faces.by_slot("eyes")) {
        face_layers.eyes = e.id.clone();
    }
    if let Some(b) = rng.pick(&faces.by_slot("brows")) {
        face_layers.brows = b.id.clone();
    }
    if let Some(l) = rng.pick(&faces.by_slot("lips")) {
        face_layers.lips = l.id.clone();
    }
    if let Some(n) = rng.pick(&faces.by_slot("nose")) {
        face_layers.nose = n.id.clone();
    }
    if let Some(c) = rng.pick(&faces.by_slot("complexion")) {
        face_layers.complexion = c.id.clone();
    }
    if let Some(ir) = rng.pick(&faces.by_slot("irises")) {
        face_layers.irises = ir.id.clone();
    }

    // Pick garments + wardrobe pieces appropriate to archetype
    let mut garment_textures = BTreeMap::new();
    let tops: Vec<_> = garments
        .textures
        .iter()
        .filter(|t| t.slot == "top")
        .collect();
    if let Some(t) = rng.pick(&tops) {
        garment_textures.insert("top".to_owned(), t.id.clone());
    }
    let bottoms: Vec<_> = garments
        .textures
        .iter()
        .filter(|t| t.slot == "bottom")
        .collect();
    if let Some(b) = rng.pick(&bottoms) {
        garment_textures.insert("bottom".to_owned(), b.id.clone());
    }

    let mut eq_wardrobe = BTreeMap::new();
    if let Some(h) = rng.pick(&wardrobe.by_slot("hair")) {
        eq_wardrobe.insert("hair".to_owned(), h.id.clone());
    }
    if let Some(b) = rng.pick(&wardrobe.by_slot("boots")) {
        eq_wardrobe.insert("boots".to_owned(), b.id.clone());
    }
    if let Some(bl) = rng.pick(&wardrobe.by_slot("belt")) {
        eq_wardrobe.insert("belt".to_owned(), bl.id.clone());
    }
    if matches!(archetype, NpcArchetype::Guard | NpcArchetype::Adventurer) {
        if let Some(p) = rng.pick(&wardrobe.by_slot("pauldrons")) {
            eq_wardrobe.insert("pauldrons".to_owned(), p.id.clone());
        }
        if let Some(br) = rng.pick(&wardrobe.by_slot("bracers")) {
            eq_wardrobe.insert("bracers".to_owned(), br.id.clone());
        }
    }

    CharacterRecipe {
        schema: "parahuman/1".to_owned(),
        preset: Some(match archetype {
            NpcArchetype::Guard => "mpfb-soldier".to_owned(),
            NpcArchetype::Adventurer => "mpfb-wayfarer".to_owned(),
            NpcArchetype::Townsfolk => "mpfb-wayfarer".to_owned(),
            NpcArchetype::Noble => "mpfb-wayfarer".to_owned(),
        }),
        gender: Some(gender),
        quality: Lod::Medium,
        surface_mode: "styled".to_owned(),
        pose: "portrait".to_owned(),
        seed: Some(seed),
        params,
        face_layers,
        garment_textures,
        garment_tints: BTreeMap::new(),
        wardrobe: eq_wardrobe,
        wardrobe_tints: BTreeMap::new(),
        soft_slots: Vec::new(),
        solved_slots: Vec::new(),
    }
}
