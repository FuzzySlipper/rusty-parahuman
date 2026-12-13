//! Shadow-preserving runtime dye tinting for neutral-silver / desaturated
//! painted garment textures and wardrobe piece maps (wool, linen, felt hats,
//! cravats, leather, wigs, beards).
//!
//! Ported 1:1 from Asset Studio `packages/editors/src/parahuman-tint.ts::dyeTintRgb01`
//! and `createShadowPreservingTintedTexture`. Unlike flat `material.color * texel`
//! multiplication (which crushes dark creases and painterly linework to muddy
//! black on rich/dark dyes), this remaps neutral-silver midtones (`0.58` pivot)
//! onto the target dye swatch while preserving cool-umber crease depth
//! (`lum <= 0.26`) and protecting high-saturation hardware accents (e.g. brass
//! buckles and buttons).

use crate::face_compose::{decode_png_rgba, encode_png_rgba};

/// Pure per-pixel shadow-preserving dye transform in sRGB `[0.0..=1.0]` space.
///
/// Neutral pivot `0.58` matches neutral-silver (`#949494`–`#b4b4b4`) tintable
/// bases. Ported from Asset Studio `packages/editors/src/parahuman-tint.ts::dyeTintRgb01`.
pub fn dye_tint_rgb01(sr: f32, sg: f32, sb: f32, tr: f32, tg: f32, tb: f32) -> [f32; 3] {
    let max_c = sr.max(sg).max(sb);
    let min_c = sr.min(sg).min(sb);
    let lum = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
    let sat = if max_c > 1e-4 {
        (max_c - min_c) / max_c
    } else {
        0.0
    };

    // Protect high-saturation non-neutral details (e.g. brass buttons, gold trim)
    // on neutral fabric sheets.
    let mut dye_strength = 1.0f32;
    if sat > 0.36 && lum > 0.16 {
        dye_strength = (1.0 - (sat - 0.36) / 0.32).clamp(0.0, 1.0);
    }
    if dye_strength <= 1e-3 {
        return [sr, sg, sb];
    }

    const PIVOT: f32 = 0.58;
    const SHADOW_CEIL: f32 = 0.26;
    // Cool-umber deep crease anchor (blended with a dark version of the dye so
    // dark folds never crush to flat black).
    let sh_r = tr * 0.32 * 0.55 + 0.13 * 0.45;
    let sh_g = tg * 0.32 * 0.55 + 0.11 * 0.45;
    let sh_b = tb * 0.32 * 0.55 + 0.105 * 0.45;

    let (dr, dg, db) = if lum <= SHADOW_CEIL {
        // Deep creases & linework: ramp smoothly from cool-umber anchor down to darkest shadow.
        let u = lum / SHADOW_CEIL;
        let curve = u.powf(0.88);
        (sh_r * curve, sh_g * curve, sh_b * curve)
    } else if lum <= PIVOT {
        // Mid-shadow to midtone: interpolate smoothly from cool-umber shadow anchor up to exact target dye.
        let u = (lum - SHADOW_CEIL) / (PIVOT - SHADOW_CEIL);
        let s = u * u * (3.0 - 2.0 * u);
        (
            sh_r + (tr - sh_r) * s,
            sh_g + (tg - sh_g) * s,
            sh_b + (tb - sh_b) * s,
        )
    } else {
        // Highlights above neutral pivot: soft specular shoulder toward a lightened dye highlight.
        let u = ((lum - PIVOT) / (1.0 - PIVOT)).min(1.0);
        let hi_r = tr + (1.0 - tr) * 0.48;
        let hi_g = tg + (1.0 - tg) * 0.48;
        let hi_b = tb + (1.0 - tb) * 0.48;
        let s = u.powf(0.92);
        (
            tr + (hi_r - tr) * s,
            tg + (hi_g - tg) * s,
            tb + (hi_b - tb) * s,
        )
    };

    [
        (sr + (dr - sr) * dye_strength).clamp(0.0, 1.0),
        (sg + (dg - sg) * dye_strength).clamp(0.0, 1.0),
        (sb + (db - sb) * dye_strength).clamp(0.0, 1.0),
    ]
}

/// Applies [`dye_tint_rgb01`] in-place to an sRGB RGBA8 pixel buffer, skipping
/// fully transparent pixels (`alpha == 0`). Pure white `[255, 255, 255]` is a
/// no-op matching Asset Studio (`tintHex.toLowerCase() !== '#ffffff'`).
pub fn dye_tint_rgba(rgba: &mut [u8], tint_srgb: [u8; 3]) {
    if tint_srgb == [255, 255, 255] {
        return;
    }
    let tr = f32::from(tint_srgb[0]) / 255.0;
    let tg = f32::from(tint_srgb[1]) / 255.0;
    let tb = f32::from(tint_srgb[2]) / 255.0;
    for px in rgba.as_chunks_mut::<4>().0 {
        if px[3] == 0 {
            continue;
        }
        let [r, g, b] = dye_tint_rgb01(
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
            tr,
            tg,
            tb,
        );
        px[0] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
        px[1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
        px[2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

/// Decodes a PNG image to RGBA8, applies [`dye_tint_rgba`], and re-encodes as
/// an sRGB PNG. Returns `None` if `png_bytes` cannot be decoded as PNG.
pub fn dye_tint_png(name: &str, png_bytes: &[u8], tint_srgb: [u8; 3]) -> Option<Vec<u8>> {
    if tint_srgb == [255, 255, 255] {
        return Some(png_bytes.to_vec());
    }
    let (w, h, mut rgba) = decode_png_rgba(name, png_bytes).ok()?;
    dye_tint_rgba(&mut rgba, tint_srgb);
    Some(encode_png_rgba(w, h, &rgba))
}
