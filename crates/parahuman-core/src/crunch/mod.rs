//! Opt-in rest-space material data. The consumer owns resources, animation and drawing.
//! Port of Asset Studio packages/parahuman/src/relief.
mod bake;
pub use bake::bake;
use serde::{Deserialize, Serialize};

/// WGSL material functions, without a pipeline or entry points.
pub const WGSL: &str = include_str!("crunch.wgsl");
pub const UNIT: f32 = 0.00375;

fn wardrobe_region(slot: &str) -> u32 {
    if matches!(slot, "hair" | "beard") {
        2
    } else {
        3
    }
}

/// Asset Studio surface.ts partOf, using the builder's material table.
/// Values above 3 use the consumer's regular eye and mouth materials.
pub fn region(kind: &crate::GlbMaterialKind, bundle: &crate::ParahumanBundle) -> u32 {
    use crate::GlbMaterialKind::*;
    match kind {
        Garment { .. } => 0,
        Skin => 1,
        WardrobePiece { piece, .. } => wardrobe_region(&bundle.wardrobe_pieces[*piece].slot),
        EyeSclera => 4,
        Mouth => 5,
        EyeIris => 6,
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Mix {
    pub facets: f32,
    pub planes: f32,
    pub banding: f32,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Settings {
    pub face: Mix,
    pub skin: Mix,
    pub cloth: Mix,
    pub hair: Mix,
    pub leather: Mix,
    pub skin_steps: f32,
    pub outfit_steps: f32,
    pub protection: f32,
    pub tint: f32,
    pub lift: f32,
}
impl Default for Settings {
    /// Asset Studio lighting.ts Balanced, in editor percentages.
    fn default() -> Self {
        let m = |facets, planes, banding| Mix {
            facets,
            planes,
            banding,
        };
        Self {
            face: m(7., 48., 48.),
            skin: m(14., 58., 60.),
            cloth: m(10., 0., 65.),
            hair: m(19., 0., 65.),
            leather: m(24., 0., 68.),
            skin_steps: 5.,
            outfit_steps: 5.,
            protection: 75.,
            tint: 78.,
            lift: 0.82,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Frame {
    pub eyes: [f32; 3],
    pub seam: f32,
}
/// Same lattice rows as Asset Studio's ReliefBake. Extra portrait metadata
/// from the Studio snapshot is not needed for the base material.
#[derive(Debug, Serialize, Deserialize)]
pub struct Field {
    pub face: Frame,
    pub rows: Vec<[f32; 12]>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Snapshot {
    pub settings: Settings,
    pub field: Field,
}

/// GPU storage in unsigned words. The first two words per page are the
/// one-based brick and fallback indices. Each cell has three packed words.
#[derive(Debug, Serialize)]
pub struct Atlas {
    pub size: [u32; 3],
    pub offset: [i32; 3],
    pub pages: Vec<[u32; 2]>,
    pub samples: Vec<u32>,
    pub palette: Vec<u32>,
}
fn brick(row: &[f32; 12]) -> [i32; 3] {
    std::array::from_fn(|i| (row[i] / 4.).floor() as i32)
}
impl Field {
    /// Asset Studio atlas.ts packRelief and bake.ts reliefPalette. Use u32
    /// throughout so changing wardrobes across 65,535 cells needs no rebind.
    pub fn pack(&self) -> Atlas {
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        for row in &self.rows {
            let b = brick(row);
            for i in 0..3 {
                lo[i] = lo[i].min(b[i]);
                hi[i] = hi[i].max(b[i]);
            }
        }
        if self.rows.is_empty() {
            lo = [0; 3];
            hi = lo;
        }
        let offset = lo.map(|n| 2 - n);
        let size = std::array::from_fn(|i| (hi[i] - lo[i] + 5) as u32);
        let mut pages = vec![[0; 2]; size.iter().product::<u32>() as usize];
        let mut costs = vec![f32::INFINITY; pages.len()];
        let mut samples = Vec::new();
        let mut palette = Vec::new();
        let addr = |x: i32, y: i32, z: i32| {
            (x + offset[0] + size[0] as i32 * (y + offset[1] + size[1] as i32 * (z + offset[2])))
                as usize
        };
        for (idx, row) in self.rows.iter().enumerate() {
            let [x, y, z, pitch, part, r, g, b, ao, nx, ny, nz] = *row;
            let [bx, by, bz] = brick(row);
            let q = addr(bx, by, bz);
            let id = idx as u32 + 1;
            if pages[q][0] == 0 {
                pages[q][0] = (samples.len() / 64 + 1) as u32;
                samples.resize(samples.len() + 64, 0);
            }
            let base = (pages[q][0] as usize - 1) * 64;
            let range = |c: f32| (c - pitch / 2.) as i32..(c + pitch / 2.) as i32;
            for k in range(z) {
                for j in range(y) {
                    for i in range(x) {
                        samples[base + ((i & 3) + 4 * (j & 3) + 16 * (k & 3)) as usize] = id;
                    }
                }
            }
            for k in bz - 1..=bz + 1 {
                for j in by - 1..=by + 1 {
                    for i in bx - 1..=bx + 1 {
                        let at = addr(i, j, k);
                        let cost = (x - (4 * i + 2) as f32).powi(2)
                            + (y - (4 * j + 2) as f32).powi(2)
                            + (z - (4 * k + 2) as f32).powi(2);
                        if cost < costs[at] {
                            pages[at][1] = id;
                            costs[at] = cost
                        }
                    }
                }
            }
            let gain = match part as u8 {
                2 => {
                    if ny < 90. || ao < 150. {
                        0.75
                    } else if ny > 152. {
                        1.07
                    } else {
                        0.9
                    }
                }
                0 | 3 => {
                    if ny < 108. || ao < 150. {
                        0.82
                    } else if ny > 158. {
                        1.1
                    } else {
                        1.
                    }
                }
                _ => 1.,
            };
            let pack = |c: [f64; 4]| u32::from_le_bytes(c.map(|v| v.round_ties_even() as u8));
            palette.extend([
                pack([
                    r as f64 * gain + if gain > 1. { 4. } else { 0. },
                    g as f64 * gain,
                    b as f64 * gain + if gain < 1. { 6. } else { 0. },
                    ao as f64,
                ]),
                u32::from_le_bytes([nx as u8, ny as u8, nz as u8, part as u8]),
                u32::from_le_bytes([r as u8, g as u8, b as u8, 0]),
            ]);
        }
        Atlas {
            size,
            offset,
            pages,
            samples,
            palette,
        }
    }
}
impl Atlas {
    /// Ten vec4 uniforms. Changing settings never requires repacking.
    pub fn uniforms(&self, face: &Frame, s: Settings) -> [[f32; 4]; 10] {
        let m = |v: Mix| [v.facets / 100., v.banding / 100., v.planes / 100., 0.];
        let [x, y, z] = face.eyes;
        [
            [
                self.size[0] as f32,
                self.size[1] as f32,
                self.size[2] as f32,
                UNIT,
            ],
            [
                self.offset[0] as f32,
                self.offset[1] as f32,
                self.offset[2] as f32,
                s.lift,
            ],
            [x, y, z, face.seam],
            [
                s.skin_steps,
                s.outfit_steps,
                s.protection / 100.,
                s.tint / 100.,
            ],
            m(s.cloth),
            m(s.skin),
            m(s.hair),
            m(s.leather),
            m(s.face),
            [0.; 4],
        ]
    }
}

impl Settings {
    /// Read the editor's optional setting without changing CharacterRecipe
    /// or the cache identity of the underlying geometry.
    pub fn from_recipe(bytes: &[u8]) -> serde_json::Result<Option<Self>> {
        #[derive(Deserialize)]
        struct Options {
            crunch: Option<Settings>,
        }
        Ok(serde_json::from_slice::<Options>(bytes)?.crunch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn studio_snapshot_preserves_cell_order_and_independent_material_controls() {
        let input = serde_json::json!({
            "settings":Settings::default(),
            "field":{"face":{"eyes":[0,1.54,0.09],"seam":20,"eyeX":8},
            "rows":[[-2.,2.,2.,4,3,100,80,60,210,128,200,128],[0.5,0.5,0.5,1,1,32,56,84,238,128,128,255]]}
        });
        let snapshot: Snapshot = serde_json::from_value(input).unwrap();
        let atlas = snapshot.field.pack();
        assert_eq!(atlas.size, [6, 5, 5]);
        assert_eq!(atlas.offset, [3, 2, 2]);
        assert!(atlas.samples[..64].iter().all(|&i| i == 1));
        assert_eq!(atlas.samples[64], 2);
        assert_eq!(atlas.palette[0].to_le_bytes(), [114, 88, 66, 210]);
        assert_eq!(atlas.palette[2].to_le_bytes(), [100, 80, 60, 0]);
        let mut value = serde_json::json!({"crunch":Settings::default()});
        value["crunch"]["face"]["planes"] = 23.into();
        let settings = Settings::from_recipe(value.to_string().as_bytes())
            .unwrap()
            .unwrap();
        assert_eq!(
            atlas.uniforms(&snapshot.field.face, settings)[8],
            [0.07, 0.48, 0.23, 0.]
        );
        assert!(Settings::from_recipe(b"{}").unwrap().is_none());
    }
}
