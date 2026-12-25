//! Asset Studio relief/surface.ts and bake.ts, applied to the same fitted
//! vertices the caller passes to build_character_glb. Eyes stay independent
//! so a renderer can turn them without baking a second field.
use super::{Field, Frame, UNIT};
use crate::{
    dye_tint_rgba, face_compose::decode_png_rgba, AssembledCharacter, FirstPersonAnchors,
    ParahumanBundle, Result, RgbaTexture,
};
use std::collections::HashMap;

type V = [f32; 3];
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: V, k: f32) -> V {
    a.map(|v| v * k)
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: V) -> V {
    mul(a, 1. / dot(a, a).sqrt().max(1e-12))
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn blend([a, b, c]: [V; 3], [x, y, z]: V) -> V {
    add(add(mul(a, x), mul(b, y)), mul(c, z))
}

// Closest point on a triangle in barycentric coordinates, including edges.
fn closest([a, b, c]: [V; 3], p: V) -> V {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let bp = sub(p, b);
    let cp = sub(p, c);
    let (d1, d2, d3, d4, d5, d6) = (
        dot(ab, ap),
        dot(ac, ap),
        dot(ab, bp),
        dot(ac, bp),
        dot(ab, cp),
        dot(ac, cp),
    );
    if d1 <= 0. && d2 <= 0. {
        return [1., 0., 0.];
    }
    if d3 >= 0. && d4 <= d3 {
        return [0., 1., 0.];
    }
    if d6 >= 0. && d5 <= d6 {
        return [0., 0., 1.];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        let t = d1 / (d1 - d3);
        return [1. - t, t, 0.];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        let t = d2 / (d2 - d6);
        return [1. - t, 0., t];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 >= d3 && d5 >= d6 {
        let t = (d4 - d3) / (d4 - d3 + d5 - d6);
        return [0., 1. - t, t];
    }
    mul([va, vb, vc], 1. / (va + vb + vc))
}

struct Surface<'a> {
    positions: &'a [f32],
    normals: &'a [f32],
    uvs: &'a [f32],
    indices: &'a [u32],
    texture: Option<&'a RgbaTexture>,
    color: V,
    part: u8,
    boot: bool,
}
impl Surface<'_> {
    fn read(&self, uv: V) -> V {
        let Some(t) = self.texture else {
            return self.color;
        };
        let index = |f: f32, size: u32| ((f * size as f32) as u32).min(size - 1);
        let off = 4 * (index(uv[0], t.width) + index(uv[1], t.height) * t.width) as usize;
        std::array::from_fn(|i| self.color[i] * t.rgba[off + i] as f32 / 255.)
    }
}
fn texture(name: &str, bytes: &[u8], tint: Option<[u8; 3]>) -> Result<RgbaTexture> {
    let (width, height, mut rgba) = decode_png_rgba(name, bytes)?;
    if let Some(v) = tint {
        dye_tint_rgba(&mut rgba, v)
    }
    Ok(RgbaTexture {
        width,
        height,
        rgba,
        nearest: true,
    })
}

#[derive(Clone, Copy)]
struct Sample {
    normal: V,
    color: V,
    dist: f32,
    part: u8,
}
struct Cell {
    center: V,
    size: i32,
    hit: Sample,
    lining: Option<Sample>,
}
struct Triangle {
    p: [V; 3],
    n: [V; 3],
    uv: [V; 3],
}
struct Grid {
    anchors: FirstPersonAnchors,
    scale: f32,
    cells: Vec<Cell>,
    ids: HashMap<[i32; 3], usize>,
}
impl Grid {
    fn pitch(&self, block: [i32; 3]) -> i32 {
        let p = block.map(|i| (4 * i + 2) as f32 * UNIT);
        let q = mul(sub(p, self.anchors.eye_rest), 1. / UNIT);
        if q[0].abs() < 24. && q[2] > -12. && q[1] < 16. && q[1] > -34. {
            return 1;
        }
        let waist = self.anchors.eye_rest[1] * 0.63;
        if q[1] > -45.
            || (p[1] - waist).abs() < 0.055 * self.scale
            || (p[1] > waist && p[0].abs() < 0.08 * self.scale && p[2] > 0.035)
            || [self.anchors.palm_l.wrist, self.anchors.palm_r.wrist]
                .iter()
                .any(|&h| {
                    let d = sub(h, p);
                    dot(d, d) < (0.23 * self.scale).powi(2)
                })
        {
            2
        } else {
            4
        }
    }

    fn cover(&mut self, s: &Surface<'_>, triangle: &Triangle, key: [i32; 3], size: i32) {
        let Triangle { p, n, uv } = *triangle;
        let center = key.map(|v| v as f32 + size as f32 * 0.5);
        let w = closest(p, center);
        let q = blend(p, w);
        let d = sub(q, center);
        let dist = dot(d, d);
        if dist > (0.55 * size as f32).powi(2) {
            return;
        }
        let coord = blend(uv, w);
        let mut color = s.read(coord);
        if s.boot {
            for j in 0..3 {
                let off = sub(q, p[j]);
                let t = (0.48 * size as f32 / dot(off, off).sqrt().max(0.001)).min(0.45);
                color = add(color, s.read(add(coord, mul(sub(uv[j], coord), t))));
            }
            color = mul(color, 0.25);
        }
        let hit = Sample {
            normal: norm(blend(n, w)),
            color,
            part: s.part,
            dist,
        };

        self.store(key, center, size, hit, s.boot);
    }
    fn store(&mut self, key: [i32; 3], center: V, size: i32, hit: Sample, boot: bool) {
        let dist = hit.dist;
        if let Some(&idx) = self.ids.get(&key) {
            let c = &mut self.cells[idx];
            let old = c.hit;
            if old.part == 3 && hit.part == 0 {
                return;
            }
            if boot && old.part == 3 && dot(old.normal, hit.normal) < -0.5 {
                if dist <= old.dist {
                    c.lining = Some(old);
                    c.hit = hit
                } else if c.lining.is_none_or(|l| dist < l.dist) {
                    c.lining = Some(hit)
                }
            } else if dist <= old.dist || (old.part == 1 && hit.part == 0) {
                if !boot {
                    c.lining = None
                }
                c.hit = hit;
            }
        } else {
            self.ids.insert(key, self.cells.len());
            self.cells.push(Cell {
                center,
                size,
                hit,
                lining: None,
            });
        }
    }
    fn sample(&mut self, s: Surface<'_>) {
        let points = s.positions.as_chunks::<3>().0;
        let normals = s.normals.as_chunks::<3>().0;
        for tri in s.indices.as_chunks::<3>().0 {
            let ids = tri.map(|v| v as usize);
            let p = ids.map(|i| mul(points[i], 1. / UNIT));
            let n = ids.map(|i| normals[i]);
            let uv = ids.map(|i| [s.uvs[2 * i], s.uvs[2 * i + 1], 0.]);
            let normal = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            if dot(normal, normal) < 1e-12 {
                continue;
            }
            let triangle = Triangle { p, n, uv };
            // 0.55 * pitch coverage extends at most 0.2 units past a brick.
            let range = |i: usize| {
                let a = p[0][i].min(p[1][i]).min(p[2][i]);
                let b = p[0][i].max(p[1][i]).max(p[2][i]);
                ((a - 0.21) / 4.).floor() as i32..=((b + 0.21) / 4.).floor() as i32
            };
            for bz in range(2) {
                for by in range(1) {
                    for bx in range(0) {
                        let size = self.pitch([bx, by, bz]);
                        let cells = |b| (4 * b..4 * b + 4).step_by(size as usize);
                        for z in cells(bz) {
                            for y in cells(by) {
                                for x in cells(bx) {
                                    self.cover(&s, &triangle, [x, y, z], size);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Same 48 golden-angle projections as visibility.ts. The two sides of a
// cuff share a depth sample, but face opposite hemispheres.
fn shade(cells: &[Cell]) -> Vec<[f32; 2]> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for c in cells {
        for i in 0..3 {
            lo[i] = lo[i].min(c.center[i]);
            hi[i] = hi[i].max(c.center[i]);
        }
    }
    let center = mul(add(lo, hi), 0.5);
    let span = sub(hi, lo);
    let width = 2 * ((dot(span, span).sqrt() / 2.).ceil() as i32 + 4);
    let mut depth = vec![f32::NEG_INFINITY; (width * width) as usize];
    let mut marks = vec![(0, 0.); cells.len()];
    let mut sums = vec![[[0f32; 2]; 2]; cells.len()];
    for i in 0..48 {
        let y = 1. - (i as f32 + 0.5) / 24.;
        let r = (1. - y * y).sqrt();
        let (s, c) = (i as f32 * 2.399963).sin_cos();
        let dir = [s * r, y, c * r];
        let u = [c, 0., -s];
        let v = cross(dir, u);
        depth.fill(f32::NEG_INFINITY);
        for (cell, mark) in cells.iter().zip(&mut marks) {
            let q = sub(cell.center, center);
            let pixel = |axis| dot(q, axis).round() as i32 + width / 2;
            let at = pixel(u) + width * pixel(v);
            let h = dot(q, dir);
            *mark = (at, h);
            let half = cell.size / 2;
            for a in -half..=half {
                for b in -half..=half {
                    let z = &mut depth[(at + a + b * width) as usize];
                    *z = z.max(h);
                }
            }
        }
        for ((cell, &(at, h)), sum) in cells.iter().zip(&marks).zip(&mut sums) {
            let visible = depth[at as usize] - h < cell.size as f32 * 1.65;
            for (sample, total) in [Some(cell.hit), cell.lining].into_iter().flatten().zip(sum) {
                let weight = dot(sample.normal, dir).max(0.);
                total[1] += weight;
                if visible {
                    total[0] += weight
                }
            }
        }
    }
    sums.into_iter()
        .map(|pair| pair.map(|[a, b]| 0.32 + 0.68 * a / b.max(1e-6)))
        .collect()
}

/// Bake once after fitting the final rest pose. Supply its matching anchors.
/// Port of bakeRelief. The runtime uses wrist anchors and eye height to
/// estimate the hand, neck and waist detail zones on a retargeted skeleton.
pub fn bake(
    bundle: &ParahumanBundle,
    ch: &AssembledCharacter,
    anchors: FirstPersonAnchors,
) -> Result<Field> {
    let eyes = anchors.eye_rest;
    let mut grid = Grid {
        anchors,
        scale: ch.landmarks.bounds_max[1] / 1.7,
        cells: vec![],
        ids: HashMap::new(),
    };
    let b = &ch.body;
    grid.sample(Surface {
        positions: &b.positions,
        normals: &b.normals,
        uvs: &b.uvs,
        indices: &b.indices,
        texture: ch.skin_texture.as_ref(),
        color: if ch.skin_texture.is_some() {
            [255.; 3]
        } else {
            [234., 215., 196.]
        },
        part: 1,
        boot: false,
    });
    for g in &ch.garments.rigid {
        let tex = if let Some(file) = &g.texture_file {
            let bytes = bundle
                .garment_textures()
                .get(file)
                .ok_or_else(|| crate::Error::MissingFile(file.clone()))?;
            Some(texture(file, bytes, g.tint_srgb)?)
        } else {
            None
        };
        grid.sample(Surface {
            positions: &g.positions,
            normals: &g.normals,
            uvs: &g.uvs,
            indices: &g.indices,
            texture: tex.as_ref(),
            color: g.color_srgb.map(f32::from),
            part: 0,
            boot: false,
        });
    }
    for w in &ch.wardrobe.parts {
        let piece = &bundle.wardrobe_pieces[w.piece];
        let mat = &piece.material;
        let tex = if let Some(image) = &mat.texture {
            if image.mime_type != "image/png" {
                return Err(crate::Error::ImageDecode {
                    path: piece.id.clone(),
                    message: format!("crunch requires RGBA pixels for {}", image.mime_type),
                });
            }
            Some(texture(&piece.id, &image.bytes, w.tint_srgb)?)
        } else {
            None
        };
        let color = if tex.is_some() && w.tint_srgb.is_some() {
            [255.; 3]
        } else if let Some(rgb) = w.tint_srgb {
            rgb.map(f32::from)
        } else {
            std::array::from_fn(|i| 255. * mat.base_color[i].powf(1. / 2.2))
        };
        let part = super::wardrobe_region(&piece.slot) as u8;
        grid.sample(Surface {
            positions: &w.positions,
            normals: &w.normals,
            uvs: &w.uvs,
            indices: &w.indices,
            texture: tex.as_ref(),
            color,
            part,
            boot: piece.slot == "boots",
        });
    }
    let mut rows = Vec::with_capacity(grid.cells.len());
    if !grid.cells.is_empty() {
        let ambient = shade(&grid.cells);
        for (cell, [a, b]) in grid.cells.into_iter().zip(ambient) {
            let (hit, ao) = match cell.lining {
                Some(other) if b > a + 0.1 => (other, b),
                _ => (cell.hit, a),
            };
            let [x, y, z] = cell.center;
            let byte = |x: f32| x.round().clamp(0., 255.);
            let [r, g, b] = hit.color.map(byte);
            let [nx, ny, nz] = hit.normal.map(|v| byte((1. + v) * 127.5));
            rows.push([
                x,
                y,
                z,
                cell.size as f32,
                hit.part as f32,
                r,
                g,
                b,
                byte(ao * 255.),
                nx,
                ny,
                nz,
            ]);
        }
    }
    Ok(Field {
        face: Frame {
            eyes,
            seam: 19. * grid.scale,
        },
        rows,
    })
}
