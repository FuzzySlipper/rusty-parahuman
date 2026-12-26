//! Pure-Rust canonical-UV skin and modular face-layer RGBA8 texture compositor.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use crate::aspack::{MeshPack, SkinLinesPack};
use crate::catalogs::{FaceLayerEntry, FacesIndex};
use crate::error::{Error, Result};
use crate::recipe::CharacterRecipe;
use crate::skin_anatomy::{
    apply_skin_lines_only, body_fat_param, body_muscle_param, body_shade_params, SkinAnatomyCache,
};

/// A decoded layer's file, size and whether it was sampled nearest.
type LayerKey = (String, u32, bool);

/// Thread-safe decoded RGBA8 pixel cache for canonical face layer PNGs.
#[derive(Default)]
pub struct FaceLayerCache {
    entries: RwLock<HashMap<LayerKey, Arc<Vec<u8>>>>,
}

impl FaceLayerCache {
    pub fn get_or_decode(
        &self,
        file: &str,
        png: &[u8],
        size: u32,
        nearest: bool,
    ) -> Result<Arc<Vec<u8>>> {
        let key = (file.to_owned(), size, nearest);
        if let Ok(guard) = self.entries.read() {
            if let Some(hit) = guard.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }
        let decoded = Arc::new(decode_layer_rgba(file, png, size, nearest)?);
        if let Ok(mut guard) = self.entries.write() {
            guard.insert(key, Arc::clone(&decoded));
        }
        Ok(decoded)
    }

    /// Drops any cached decoded entries for `file` (called when an overlay
    /// overrides a face layer PNG at the same path).
    pub fn invalidate(&self, file: &str) {
        if let Ok(mut guard) = self.entries.write() {
            guard.retain(|k, _| k.0 != file);
        }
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

const BAYER_4X4: [u8; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

pub(crate) fn parse_hex_rgb(hex: &str, fallback: [u8; 3]) -> [u8; 3] {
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

pub(crate) fn parse_hex_rgb_opt(hex: &str) -> Option<[u8; 3]> {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return Some([r, g, b]);
        }
    }
    None
}

/// Decodes a PNG to RGBA8 rows.
pub fn decode_png_rgba(file: &str, png: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let error = |message: String| Error::ImageDecode {
        path: file.to_owned(),
        message,
    };
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| error(e.to_string()))?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| error("png is too large".to_owned()))?;
    let mut pixels = vec![0; size];
    let info = reader
        .next_frame(&mut pixels)
        .map_err(|e| error(e.to_string()))?;
    pixels.truncate(info.buffer_size());
    let expand = |stride: usize, to_rgba: fn(&[u8]) -> [u8; 4]| -> Vec<u8> {
        pixels.chunks_exact(stride).flat_map(to_rgba).collect()
    };
    let rgba = match info.color_type {
        png::ColorType::Rgba => pixels,
        png::ColorType::Rgb => expand(3, |p| [p[0], p[1], p[2], 255]),
        png::ColorType::GrayscaleAlpha => expand(2, |p| [p[0], p[0], p[0], p[1]]),
        png::ColorType::Grayscale => expand(1, |p| [p[0], p[0], p[0], 255]),
        png::ColorType::Indexed => return Err(error("indexed png was not expanded".to_owned())),
    };
    Ok((info.width, info.height, rgba))
}

/// Encodes RGBA8 rows as an sRGB PNG.
pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().expect("png header");
        writer.write_image_data(rgba).expect("png rows");
    }
    bytes
}

fn decode_layer_rgba(file: &str, png: &[u8], size: u32, nearest: bool) -> Result<Vec<u8>> {
    let (width, height, rgba) = decode_png_rgba(file, png)?;
    if width == size && height == size {
        return Ok(rgba);
    }
    Ok(resize_rgba(&rgba, width, height, size, nearest))
}

/// Resamples to `size x size`: the nearest texel, or an alpha-weighted
/// (premultiplied) box average so transparent pixels never bleed dark RGB
/// fringes into sparse scars, tattoos, or face details.
fn resize_rgba(src: &[u8], width: u32, height: u32, size: u32, nearest: bool) -> Vec<u8> {
    let mut out = vec![0u8; (size * size * 4) as usize];
    let (w, h, n) = (u64::from(width), u64::from(height), u64::from(size));
    for y in 0..n {
        let (y0, y1) = ((y * h) / n, (((y + 1) * h) / n).max((y * h) / n + 1));
        for x in 0..n {
            let (x0, x1) = ((x * w) / n, (((x + 1) * w) / n).max((x * w) / n + 1));
            let o = ((y * n + x) * 4) as usize;
            if nearest {
                let (sx, sy) = (((2 * x + 1) * w) / (2 * n), ((2 * y + 1) * h) / (2 * n));
                let i = ((sy * w + sx) * 4) as usize;
                out[o..o + 4].copy_from_slice(&src[i..i + 4]);
                continue;
            }
            let mut rgb_sum = [0u64; 3];
            let mut a_sum = 0u64;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let i = ((sy * w + sx) * 4) as usize;
                    let a = u64::from(src[i + 3]);
                    a_sum += a;
                    if a > 0 {
                        for c in 0..3 {
                            rgb_sum[c] += u64::from(src[i + c]) * a;
                        }
                    }
                }
            }
            let count = (y1 - y0) * (x1 - x0);
            if let Some(a_nz) = std::num::NonZeroU64::new(a_sum) {
                let half = a_nz.get() / 2;
                for c in 0..3 {
                    out[o + c] = ((rgb_sum[c] + half) / a_nz) as u8;
                }
            }
            out[o + 3] = ((a_sum + count / 2) / count) as u8;
        }
    }
    out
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

    for (d, l) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(layer.as_chunks::<4>().0)
    {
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

/// The compositor's inputs for `recipe` at `size`: two recipes with equal
/// keys composite the same texture (including body-shading sliders
/// `body.muscle`, `body.heroicMuscle`, `body.fat`/`body.weight`, `body.age`,
/// `facialHair`, `facialHairColor`, `bodySkin`, and `bodySkinColor`).
pub fn skin_texture_key(recipe: &CharacterRecipe, size: u32) -> u64 {
    // The painter uses f32 values directly. Rounding them here can merge
    // distinct shading ramps even when the difference is below 0.001.
    let inputs = serde_json::json!({
        "size": size,
        "basis": recipe.param_str("frame.basis","mpfb"),
        "skinTone": recipe.param_str("style.skinTone", ""),
        "hairColor": recipe.param_str("style.hairColor", ""),
        "muscle": body_muscle_param(recipe).to_bits(),
        "heroicMuscle": recipe.param_f32("body.heroicMuscle", 0.0).to_bits(),
        "fat": body_fat_param(recipe).to_bits(),
        "age": recipe.param_f32("body.age", 0.35).clamp(0.0, 1.0).to_bits(),
        "faceLayers": recipe.face_layers,
    });
    crate::recipe::fnv1a(inputs.to_string().as_bytes())
}

/// Target quantized iris resolution in `amiga-pixel` mode so eyeball sharpness
/// matches ~512px eyelid skin texels (Asset Studio `parahuman-faces.ts::applyFaceLayersLive`).
pub const AMIGA_IRIS_QUANT_SIZE: u32 = 18;
/// Bayer-dithered per-channel quantization levels for `amiga-pixel` irises.
pub const AMIGA_IRIS_BAYER_LEVELS: u32 = 16;

/// The compositor's inputs for `recipe`'s iris texture at `size`.
pub fn iris_texture_key(recipe: &CharacterRecipe, size: u32) -> u64 {
    let inputs = serde_json::json!({
        "size": size,
        "eyeColor": recipe.param_str("style.eyeColor", "#4d78b0"),
        "irises": recipe.face_layers.irises,
        "skinMode": recipe.face_layers.skin_mode,
        "nearest": recipe.face_layers.nearest,
        "irisPx": recipe.face_layers.iris_px,
    });
    crate::recipe::fnv1a(inputs.to_string().as_bytes())
}

/// Applies Asset Studio's 4×4 ordered Bayer palette quantization (`quantizeBayerAmiga`,
/// `packages/editors/src/parahuman-faces.ts`) to a square `size × size` RGBA buffer.
fn quantize_bayer_amiga(rgba: &mut [u8], size: u32, levels: u32) {
    let step = 255.0 / levels.max(1) as f32;
    for y in 0..size {
        let by = ((y & 3) * 4) as usize;
        for x in 0..size {
            let b = (f32::from(BAYER_4X4[by + (x & 3) as usize]) / 16.0 - 0.5) * step * 0.45;
            let i = ((y * size + x) * 4) as usize;
            for ch in 0..3 {
                let q = ((f32::from(rgba[i + ch]) + b) / step).round() * step;
                rgba[i + ch] = q.clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Downsamples a `size × size` RGBA iris buffer to `q_size²` (default
/// `AMIGA_IRIS_QUANT_SIZE = 18`, overrideable via `faceLayers.irisPx` clamped
/// `4..=64`) via box averaging, applies Bayer-16 quantization, and
/// nearest-upsamples back to `size × size`, matching Asset Studio
/// `packages/editors/src/parahuman-faces.ts::applyFaceLayersLive` and
/// `workers/py/vdtm_math/face_layers.py::compose`.
fn pixelate_iris_amiga(rgba: &mut [u8], size: u32, q_size: u32) {
    let q_size = q_size.clamp(4, 64);
    let mut small = vec![255u8; (q_size * q_size * 4) as usize];
    for sy in 0..q_size {
        let y0 = (sy * size) / q_size;
        let y1 = (((sy + 1) * size) / q_size).max(y0 + 1).min(size);
        for sx in 0..q_size {
            let x0 = (sx * size) / q_size;
            let x1 = (((sx + 1) * size) / q_size).max(x0 + 1).min(size);
            let mut r = 0u32;
            let mut g = 0u32;
            let mut b = 0u32;
            let mut cnt = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = ((y * size + x) * 4) as usize;
                    r += u32::from(rgba[idx]);
                    g += u32::from(rgba[idx + 1]);
                    b += u32::from(rgba[idx + 2]);
                    cnt += 1;
                }
            }
            let si = ((sy * q_size + sx) * 4) as usize;
            let cnt_f = cnt.max(1) as f32;
            small[si] = (r as f32 / cnt_f).round().clamp(0.0, 255.0) as u8;
            small[si + 1] = (g as f32 / cnt_f).round().clamp(0.0, 255.0) as u8;
            small[si + 2] = (b as f32 / cnt_f).round().clamp(0.0, 255.0) as u8;
            small[si + 3] = 255;
        }
    }
    quantize_bayer_amiga(&mut small, q_size, AMIGA_IRIS_BAYER_LEVELS);
    for y in 0..size {
        let sy = ((y * q_size) / size).min(q_size - 1);
        for x in 0..size {
            let sx = ((x * q_size) / size).min(q_size - 1);
            let si = ((sy * q_size + sx) * 4) as usize;
            let di = ((y * size + x) * 4) as usize;
            rgba[di..di + 4].copy_from_slice(&small[si..si + 4]);
        }
    }
}

/// Composite a tinted `size x size` RGBA8 iris texture for the 3D eyeballs
/// (Den #11511), matching Asset Studio's `applyFaceLayersLive` (`parahuman-faces.ts`):
/// - When `recipe.face_layers.irises` resolves in `faces`, decodes that 128²
///   grayscale iris map, preserves pure-white specular glints (`lum > 0.92`),
///   and tints the iris body by `style.eyeColor * 1.35`.
/// - When `irises` is empty or unavailable, synthesizes an equivalent radial
///   iris + limbal ring + pupil + specular glint map in the `(u=0.25, v=0.5)`
///   front-pole UV layout.
pub fn compose_iris_texture(
    layers: &BTreeMap<String, Vec<u8>>,
    faces: &FacesIndex,
    recipe: &CharacterRecipe,
    size: u32,
    cache: Option<&FaceLayerCache>,
) -> Result<RgbaTexture> {
    let size = size.max(16);
    let eye_rgb = parse_hex_rgb(
        recipe.param_str("style.eyeColor", "#4d78b0"),
        [77, 120, 176],
    );
    let amiga_pixel = recipe.face_layers.skin_mode == "amiga-pixel";
    let iris_q_size = recipe
        .face_layers
        .iris_px
        .unwrap_or(AMIGA_IRIS_QUANT_SIZE)
        .clamp(4, 64);
    let nearest = recipe.face_layers.nearest || amiga_pixel;

    let mut rgba = vec![255u8; (size * size * 4) as usize];

    if let Some(entry) = (!recipe.face_layers.irises.is_empty())
        .then(|| faces.find("irises", &recipe.face_layers.irises))
        .flatten()
    {
        if let Some(png) = layers.get(&entry.file) {
            let src = match cache {
                Some(cache) => cache.get_or_decode(&entry.file, png, size, nearest)?,
                None => Arc::new(decode_layer_rgba(&entry.file, png, size, nearest)?),
            };
            for (d, s) in rgba
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
                let lum = (f32::from(s[0]) + f32::from(s[1]) + f32::from(s[2])) / (3.0 * 255.0);
                if lum > 0.92 {
                    *d = [248, 250, 255, 255];
                } else {
                    d[0] = ((f32::from(s[0]) / 255.0) * f32::from(eye_rgb[0]) * 1.35)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    d[1] = ((f32::from(s[1]) / 255.0) * f32::from(eye_rgb[1]) * 1.35)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    d[2] = ((f32::from(s[2]) / 255.0) * f32::from(eye_rgb[2]) * 1.35)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    d[3] = 255;
                }
            }
            if amiga_pixel {
                pixelate_iris_amiga(&mut rgba, size, iris_q_size);
            }
            return Ok(RgbaTexture {
                width: size,
                height: size,
                rgba,
                nearest,
            });
        }
    }

    // Procedural radial iris fallback matching `face_layers.py` front pole (u=0.25, v=0.5).
    let denom = (size - 1).max(1) as f32;
    for y in 0..size {
        let v = y as f32 / denom;
        let lat = (0.5 - v) * std::f32::consts::PI;
        let cos_lat = lat.cos();
        let sin_lat = lat.sin();
        for x in 0..size {
            let u = x as f32 / denom;
            let lon = (u - 0.25) * std::f32::consts::TAU;
            let dx = cos_lat * lon.sin();
            let dy = sin_lat;
            let dz = cos_lat * lon.cos();
            let r_front = (dx * dx + dy * dy).sqrt();
            let ang = dy.atan2(dx);
            let fibers = 0.5 + 0.5 * (ang * 14.0 + (ang * 5.0).sin() * 0.6).cos();
            let base = if dz > 0.0 {
                0.60 + 0.28 * fibers * (1.0 - (r_front - 0.56).abs() * 1.3)
            } else {
                0.22
            };
            let limbal = ((0.92 - r_front) / 0.16).clamp(0.16, 1.0);
            let inner = 0.82 + 0.22 * (-((r_front - 0.44) / 0.14).powi(2)).exp();
            let pupil = ((r_front - 0.24) / 0.06).clamp(0.06, 1.0);
            let val = (base * limbal * inner * pupil).clamp(0.05, 0.90);
            let glint = dz > 0.0
                && (((dx + 0.24).powi(2) + (dy - 0.24).powi(2) < 0.11_f32.powi(2))
                    || ((dx - 0.20).powi(2) + (dy + 0.20).powi(2) < 0.055_f32.powi(2)));
            let o = ((y * size + x) * 4) as usize;
            if glint {
                rgba[o..o + 4].copy_from_slice(&[248, 250, 255, 255]);
            } else {
                rgba[o] = (val * f32::from(eye_rgb[0]) * 1.35)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                rgba[o + 1] = (val * f32::from(eye_rgb[1]) * 1.35)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                rgba[o + 2] = (val * f32::from(eye_rgb[2]) * 1.35)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                rgba[o + 3] = 255;
            }
        }
    }

    if amiga_pixel {
        pixelate_iris_amiga(&mut rgba, size, iris_q_size);
    }

    Ok(RgbaTexture {
        width: size,
        height: size,
        rgba,
        nearest,
    })
}

/// Composite a canonical MPFB2 skin + modular face texture (`size x size`
/// RGBA8) for `recipe`. `layers` holds the face/skin layer PNGs by their index
/// `file`; `cache` keeps decoded layers for later characters.
///
/// Direct callers without a [`ParahumanBundle`] get base `style.skinTone` plus
/// `bodySkin` and modular face layers. Use [`crate::ParahumanBundle::compose_skin`]
/// or [`compose_skin_texture_with_body`] to also composite anatomical body
/// shading and `packs/skin-lines.aspack`.
pub fn compose_skin_texture(
    layers: &BTreeMap<String, Vec<u8>>,
    faces: &FacesIndex,
    recipe: &CharacterRecipe,
    size: u32,
    cache: Option<&FaceLayerCache>,
) -> Result<RgbaTexture> {
    compose_skin_texture_with_body(layers, faces, recipe, size, cache, None, None, None)
}

/// Composite a canonical MPFB2 skin texture (`size x size` RGBA8) with
/// optional anatomical body shading (`anatomy` + `mesh`), `packs/skin-lines.aspack`
/// (`skin_lines`), full-body `bodySkin` detail layer, and the 6 head-region
/// modular face layers (`complexion`, `facial_hair`, `nose`, `eyes`, `brows`, `lips`).
#[allow(clippy::too_many_arguments)]
pub fn compose_skin_texture_with_body(
    layers: &BTreeMap<String, Vec<u8>>,
    faces: &FacesIndex,
    recipe: &CharacterRecipe,
    size: u32,
    cache: Option<&FaceLayerCache>,
    mesh: Option<&MeshPack>,
    anatomy: Option<&SkinAnatomyCache>,
    skin_lines: Option<&SkinLinesPack>,
) -> Result<RgbaTexture> {
    compose(
        layers, faces, recipe, size, cache, mesh, anatomy, skin_lines, None,
    )
}

/// Sample the fitted color tiles from Studio's metahuman-faces/atlas.ts.
/// The requested resolution is per tile. Keep the authored 2:1 aspect.
pub(crate) fn sample_atlas(tile: usize, rgb: &[u8], size: u32) -> RgbaTexture {
    let n = size as usize;
    let mut rgba = Vec::with_capacity(8 * n * n);
    for y in 0..n {
        for x in 0..2 * n {
            let sample = |v: usize| (2 * v + 1) * tile / (2 * n);
            let offset = 3 * (sample(y) * tile * 2 + sample(x));
            rgba.extend_from_slice(&rgb[offset..offset + 3]);
            rgba.push(255);
        }
    }
    RgbaTexture {
        width: size * 2,
        height: size,
        rgba,
        nearest: false,
    }
}

pub(crate) fn compose_gnm(
    layers: &BTreeMap<String, Vec<u8>>,
    faces: &FacesIndex,
    recipe: &CharacterRecipe,
    size: u32,
    cache: &FaceLayerCache,
    paint: &crate::gnm::Paint,
) -> Result<RgbaTexture> {
    compose(
        layers,
        faces,
        recipe,
        size,
        Some(cache),
        None,
        None,
        None,
        Some(paint),
    )
}

#[allow(clippy::too_many_arguments)]
fn compose(
    layers: &BTreeMap<String, Vec<u8>>,
    faces: &FacesIndex,
    recipe: &CharacterRecipe,
    size: u32,
    cache: Option<&FaceLayerCache>,
    mesh: Option<&MeshPack>,
    anatomy: Option<&SkinAnatomyCache>,
    skin_lines: Option<&SkinLinesPack>,
    gnm: Option<&crate::gnm::Paint>,
) -> Result<RgbaTexture> {
    let base_rgb = parse_hex_rgb(
        recipe.param_str("style.skinTone", "#d8a584"),
        [216, 165, 132],
    );
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let flat_mode = recipe.face_layers.skin_mode == "flat";
    let amiga_step = recipe.face_layers.skin_mode == "amiga-pixel";

    if !flat_mode {
        let body_params = body_shade_params(recipe);
        if let Some(paint) = gnm {
            paint.body(recipe, base_rgb, size as usize, &mut rgba);
        } else if let (Some(anat), Some(m)) = (anatomy, mesh) {
            anat.paint_body(m, skin_lines, base_rgb, body_params, size, &mut rgba);
        } else {
            for px in rgba.as_chunks_mut::<4>().0 {
                *px = [base_rgb[0], base_rgb[1], base_rgb[2], 255];
            }
            if let Some(lines) = skin_lines {
                apply_skin_lines_only(lines, body_params, size, &mut rgba);
            }
        }
    } else {
        for px in rgba.as_chunks_mut::<4>().0 {
            *px = [base_rgb[0], base_rgb[1], base_rgb[2], 255];
        }
    }

    if amiga_step {
        for y in 0..size {
            let by = ((y & 3) * 4) as usize;
            for x in 0..size {
                let idx = ((y * size + x) * 4) as usize;
                let dither = (f32::from(BAYER_4X4[by + (x & 3) as usize]) / 16.0 - 0.5) * 6.0;
                for ch in 0..3 {
                    let v = ((f32::from(rgba[idx + ch]) + dither) / 6.0).round() * 6.0;
                    rgba[idx + ch] = v.clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    let hair_hex = recipe.param_str("style.hairColor", "#5a3d28");
    let brow_tint = if recipe.face_layers.brow_color.is_empty() {
        hair_hex
    } else {
        recipe.face_layers.brow_color.as_str()
    };
    let facial_hair_tint = if recipe.face_layers.facial_hair_color.is_empty() {
        brow_tint
    } else {
        recipe.face_layers.facial_hair_color.as_str()
    };

    let ordered_slots: [(&str, &str, &str); 7] = [
        (
            "body_skin",
            &recipe.face_layers.body_skin,
            &recipe.face_layers.body_skin_color,
        ),
        (
            "complexion",
            &recipe.face_layers.complexion,
            &recipe.face_layers.complexion_color,
        ),
        (
            "facial_hair",
            &recipe.face_layers.facial_hair,
            facial_hair_tint,
        ),
        ("nose", &recipe.face_layers.nose, ""),
        ("eyes", &recipe.face_layers.eyes, ""),
        ("brows", &recipe.face_layers.brows, brow_tint),
        (
            "lips",
            &recipe.face_layers.lips,
            &recipe.face_layers.lip_color,
        ),
    ];

    for (slot, id, tint) in ordered_slots {
        if id.is_empty() {
            continue;
        }
        let Some(entry) = faces.find(slot, id) else {
            continue;
        };
        let Some(png) = layers.get(&entry.file) else {
            continue;
        };
        let nearest = recipe.face_layers.nearest;
        // A body overlay painted for HM08 would draw into unrelated GNM islands.
        if gnm.is_some() && slot == "body_skin" {
            continue;
        }
        let source_size = gnm.map_or(size, |p| p.size as u32);
        let layer_px = match cache {
            Some(cache) => cache.get_or_decode(&entry.file, png, source_size, nearest)?,
            None => Arc::new(decode_layer_rgba(&entry.file, png, source_size, nearest)?),
        };
        if let Some(paint) = gnm {
            let mapped = paint.face_layer(size as usize, &layer_px, slot, &entry.blend_mode);
            blend_layer(&mut rgba, &mapped, entry, tint);
        } else {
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
