//! Pure-Rust canonical-UV skin and modular face-layer RGBA8 texture compositor.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

use image::imageops::FilterType;

use crate::catalogs::{FaceLayerEntry, FacesIndex};
use crate::error::{Error, Result};
use crate::recipe::CharacterRecipe;

/// Thread-safe decoded RGBA8 pixel cache for canonical face layer PNGs.
#[derive(Default)]
pub struct FaceLayerCache {
    entries: RwLock<HashMap<(String, u32, bool), Arc<Vec<u8>>>>,
}

impl FaceLayerCache {
    pub fn get_or_load(&self, path: &Path, key_file: &str, size: u32, nearest: bool) -> Result<Arc<Vec<u8>>> {
        let key = (key_file.to_owned(), size, nearest);
        if let Ok(guard) = self.entries.read() {
            if let Some(hit) = guard.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }
        let decoded = Arc::new(load_layer_rgba(path, size, nearest)?);
        if let Ok(mut guard) = self.entries.write() {
            guard.insert(key, Arc::clone(&decoded));
        }
        Ok(decoded)
    }
}

/// Ready-to-upload RGBA8 texture buffer (`width * height * 4` bytes).
#[derive(Debug, Clone)]
pub struct RgbaTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub nearest: bool,
}

const BAYER_4X4: [u8; 16] = [
    0, 8, 2, 10,
    12, 4, 14, 6,
    3, 11, 1, 9,
    15, 7, 13, 5,
];

fn parse_hex_rgb(hex: &str, fallback: [u8; 3]) -> [u8; 3] {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return [r, g, b];
        }
    }
    fallback
}

fn load_layer_rgba(path: &Path, size: u32, nearest: bool) -> Result<Vec<u8>> {
    let img = image::open(path).map_err(|e| Error::ImageDecode {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let resized = if img.width() == size && img.height() == size {
        img.to_rgba8()
    } else {
        img.resize_exact(
            size,
            size,
            if nearest { FilterType::Nearest } else { FilterType::Triangle },
        )
        .to_rgba8()
    };
    Ok(resized.into_raw())
}

fn blend_layer(dst: &mut [u8], layer: &[u8], entry: &FaceLayerEntry, tint_hex: &str) {
    let tint = parse_hex_rgb(
        if tint_hex.is_empty() {
            entry.default_tint.as_deref().unwrap_or("#ffffff")
        } else {
            tint_hex
        },
        [255, 255, 255],
    );
    let has_custom = !tint_hex.is_empty() && !tint_hex.eq_ignore_ascii_case("#ffffff");

    for (d, l) in dst.chunks_exact_mut(4).zip(layer.chunks_exact(4)) {
        let la = f32::from(l[3]) / 255.0;
        if la <= 0.002 {
            continue;
        }
        let inv = 1.0 - la;
        let (br, bg, bb) = (f32::from(d[0]), f32::from(d[1]), f32::from(d[2]));
        let (lr, lg, lb) = (f32::from(l[0]), f32::from(l[1]), f32::from(l[2]));

        let (sr, sg, sb) = match entry.blend_mode.as_str() {
            "shade-ratio" => (
                (br * lr / 128.0).clamp(0.0, 255.0),
                (bg * lg / 128.0).clamp(0.0, 255.0),
                (bb * lb / 128.0).clamp(0.0, 255.0),
            ),
            "tint-alpha" => (
                (f32::from(tint[0]) * lr / 255.0).clamp(0.0, 255.0),
                (f32::from(tint[1]) * lg / 255.0).clamp(0.0, 255.0),
                (f32::from(tint[2]) * lb / 255.0).clamp(0.0, 255.0),
            ),
            "lip-blend" if has_custom => (
                (0.55 * f32::from(tint[0]) + 0.45 * lr).clamp(0.0, 255.0),
                (0.55 * f32::from(tint[1]) + 0.45 * lg).clamp(0.0, 255.0),
                (0.55 * f32::from(tint[2]) + 0.45 * lb).clamp(0.0, 255.0),
            ),
            _ => (lr, lg, lb),
        };

        d[0] = (br * inv + sr * la).round().clamp(0.0, 255.0) as u8;
        d[1] = (bg * inv + sg * la).round().clamp(0.0, 255.0) as u8;
        d[2] = (bb * inv + sb * la).round().clamp(0.0, 255.0) as u8;
        d[3] = 255;
    }
}

/// Composite a canonical MPFB2 skin + modular face texture (`size x size` RGBA8) for `recipe`.
pub fn compose_skin_texture(
    faces_dir: &Path,
    faces: &FacesIndex,
    recipe: &CharacterRecipe,
    size: u32,
) -> Result<RgbaTexture> {
    compose_skin_texture_cached(faces_dir, faces, recipe, size, None)
}

/// Composite a canonical MPFB2 skin + modular face texture using an optional decoded-layer cache.
pub fn compose_skin_texture_cached(
    faces_dir: &Path,
    faces: &FacesIndex,
    recipe: &CharacterRecipe,
    size: u32,
    cache: Option<&FaceLayerCache>,
) -> Result<RgbaTexture> {
    let base_rgb = parse_hex_rgb(recipe.param_str("style.skinTone", "#d8a584"), [216, 165, 132]);
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let amiga_step = recipe.face_layers.skin_mode == "amiga-pixel";

    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let mut r = f32::from(base_rgb[0]);
            let mut g = f32::from(base_rgb[1]);
            let mut b = f32::from(base_rgb[2]);
            if amiga_step {
                let dither = (f32::from(BAYER_4X4[((y & 3) * 4 + (x & 3)) as usize]) / 16.0 - 0.5) * 6.0;
                r = ((r + dither) / 6.0).round() * 6.0;
                g = ((g + dither) / 6.0).round() * 6.0;
                b = ((b + dither) / 6.0).round() * 6.0;
            }
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }

    let hair_hex = recipe.param_str("style.hairColor", "#5a3d28");
    let brow_tint = if recipe.face_layers.brow_color.is_empty() {
        hair_hex
    } else {
        recipe.face_layers.brow_color.as_str()
    };

    let ordered_slots: [(&str, &str, &str); 5] = [
        ("complexion", &recipe.face_layers.complexion, &recipe.face_layers.complexion_color),
        ("nose", &recipe.face_layers.nose, ""),
        ("eyes", &recipe.face_layers.eyes, ""),
        ("brows", &recipe.face_layers.brows, brow_tint),
        ("lips", &recipe.face_layers.lips, &recipe.face_layers.lip_color),
    ];

    for (slot, id, tint) in ordered_slots {
        if id.is_empty() {
            continue;
        }
        let Some(entry) = faces.find(slot, id) else {
            continue;
        };
        let layer_path = faces_dir.join(&entry.file);
        if !layer_path.exists() {
            continue;
        }
        if let Some(c) = cache {
            let layer_px = c.get_or_load(&layer_path, &entry.file, size, recipe.face_layers.nearest)?;
            blend_layer(&mut rgba, &layer_px, entry, tint);
        } else {
            let layer_px = load_layer_rgba(&layer_path, size, recipe.face_layers.nearest)?;
            blend_layer(&mut rgba, &layer_px, entry, tint);
        }
    }

    Ok(RgbaTexture {
        width: size,
        height: size,
        rgba,
        nearest: recipe.face_layers.nearest,
    })
}
