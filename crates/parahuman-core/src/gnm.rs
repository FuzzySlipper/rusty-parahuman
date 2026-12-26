//! Native evaluation of Studio's compiled GNM and fixed MetaHuman bases.
//! Logical indices stay stable across a fitted identity, both UV-split LODs,
//! clothing bindings and both runtime bone profiles.
use crate::{
    aspack::{EyeAnchorSpec, GarmentsPack, MeshPack, ParsedAspack, RawBoneSpec, SkeletonPack},
    bone_map::{BoneMap, JointRegions},
    bundle::BundleManifest,
    error::{Error, Result},
    expressions::{ExpressionRigData, MorphTargetDeltas, MouthInteriorSpec, EXPRESSION_NAMES},
    morph::{compute_smooth_normals, BodyMeshData, EyePlacement, FaceLandmarks, MorphOutput},
    recipe::{CharacterRecipe, Lod},
    skin_anatomy::{body_fat_param, body_muscle_param},
};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Axis {
    id: String,
    center: f32,
    end: f32,
}
#[derive(Deserialize)]
struct Meta {
    id: String,
    height: f32,
    bones: Vec<RawBoneSpec>,
    axes: Vec<Axis>,
    size: usize,
    #[serde(default)]
    tone: [f32; 3],
    mouth: Option<MouthInteriorSpec>,
}
struct Target {
    axis: Axis,
    ids: Vec<u16>,
    delta: Vec<i16>,
    face: Vec<f32>,
}
struct Level {
    map: Vec<u16>,
    tri: Vec<u32>,
    uv: Vec<f32>,
    expressions: Vec<Vec<i16>>,
}

pub(crate) struct Paint {
    pub size: usize,
    pub tone: [f32; 3],
    pub soft: Vec<u8>,
    pub defined: Vec<u8>,
    pub donor: Vec<u16>,
    pub fade: Vec<u8>,
}
pub(crate) enum Surface {
    Gnm(Paint),
    /// Side-by-side face and body color tiles from the Character Study.
    Atlas {
        size: usize,
        rgb: Vec<u8>,
    },
}
pub(crate) struct Basis {
    pub first_person: std::sync::OnceLock<crate::bundle::FirstPersonRigCache>,
    pub mesh: MeshPack,
    pub skeleton: SkeletonPack,
    pub joints: JointRegions,
    pub garments: GarmentsPack,
    pub surface: Surface,
    height: f32,
    face: Vec<f32>,
    axes: Vec<Target>,
    mouth: Option<MouthInteriorSpec>,
    medium: Level,
    low: Level,
}

impl Basis {
    pub fn load<B: AsRef<[u8]>>(
        manifest: &BundleManifest,
        read: &mut impl FnMut(&str) -> Option<B>,
        map: &BoneMap,
        warnings: &mut Vec<String>,
    ) -> Result<BTreeMap<String, Self>> {
        let mut bases = BTreeMap::new();
        for entry in &manifest.files {
            let Some(prefix) = entry.path.strip_suffix(".runtime.aspack") else {
                continue;
            };
            let fixed = prefix.contains("/metahuman/");
            if !fixed && !prefix.contains("/gnm/") {
                continue;
            }
            let bytes = read(&entry.path).ok_or_else(|| Error::MissingFile(entry.path.clone()))?;
            let pack = ParsedAspack::from_bytes(bytes.as_ref())?;
            let m: Meta = serde_json::from_value(pack.meta.clone())?;
            let garments = if let Some(bytes) = read(&format!("{prefix}.garments.aspack")) {
                GarmentsPack::from_bytes_with_warnings(bytes.as_ref(), warnings)?
            } else {
                warnings.push(format!("{} has no fitted garment bindings", m.id));
                GarmentsPack::default()
            };
            let base = pack.read_f32("base")?;
            let face = pack.read_f32("face")?;
            let eye = |i| EyeAnchorSpec {
                center: [face[i], face[i + 1], face[i + 2]],
                radius: face[i + 3],
                anchors: vec![],
                offset: [0.; 3],
            };
            let skeleton = SkeletonPack {
                bones: m.bones,
                k: 8,
                idx: pack.read_u16("skinIdx8")?,
                weights: pack.read_f32("skinW8")?,
                points: base.clone(),
            };
            let joints = JointRegions::new(map, &skeleton);
            let level = |key: &str| -> Result<Level> {
                Ok(Level {
                    map: pack.read_u16(&format!("{key}.map"))?,
                    tri: pack
                        .read_u16(&format!("{key}.tri"))?
                        .into_iter()
                        .map(u32::from)
                        .collect(),
                    uv: pack.read_f32(&format!("{key}.uv"))?,
                    expressions: EXPRESSION_NAMES
                        .iter()
                        .take(if fixed { 4 } else { EXPRESSION_NAMES.len() })
                        .map(|name| pack.read_i16(&format!("{key}.{name}")))
                        .collect::<Result<_>>()?,
                })
            };
            let medium = level("medium")?;
            let skin_tri = pack.read_u16("skinTri")?;
            let mesh = MeshPack {
                skin_verts: base.len() / 3,
                render_verts: medium.map.len(),
                triangles: medium.tri.len() / 3,
                base,
                regions: pack.read_u8("regions")?,
                skin_tri,
                eye_l: eye(9),
                eye_r: eye(13),
                landmarks: Default::default(),
                uv: medium.uv.clone(),
                uv_map: medium.map.clone(),
                tri: medium.tri.iter().map(|&x| x as u16).collect(),
            };
            let mut axes = Vec::new();
            for (i, axis) in m.axes.into_iter().enumerate() {
                axes.push(Target {
                    axis,
                    ids: pack.read_u16(&format!("axis{i}.ids"))?,
                    delta: pack.read_i16(&format!("axis{i}.delta"))?,
                    face: pack.read_f32(&format!("axis{i}.face"))?,
                });
            }
            let surface = if fixed {
                let rgb = pack.read_u8("color")?;
                // Each row must contain the face tile followed by the body tile.
                // A shorter buffer would index past the final pixel when sampling.
                if rgb.len() < 6 * m.size * m.size || m.size == 0 {
                    return Err(Error::InvalidAspack(format!(
                        "incomplete {prefix} color atlas"
                    )));
                }
                Surface::Atlas { size: m.size, rgb }
            } else {
                Surface::Gnm(Paint {
                    size: m.size,
                    tone: m.tone,
                    soft: pack.read_u8("paint0")?,
                    defined: pack.read_u8("paint1")?,
                    donor: pack.read_u16("donor")?,
                    fade: pack.read_u8("fade")?,
                })
            };
            bases.insert(
                m.id,
                Self {
                    first_person: Default::default(),
                    mesh,
                    skeleton,
                    joints,
                    garments,
                    surface,
                    height: m.height,
                    face,
                    axes,
                    mouth: m.mouth,
                    medium,
                    low: level("low")?,
                },
            );
        }
        Ok(bases)
    }

    /// Studio external-body-kernel.evaluateMorph, sampled at each control's
    /// endpoints. Combining these offsets is linear, unlike the editor's
    /// full per-vertex deformer. Normalize stature only after all controls.
    pub fn evaluate(&self, recipe: &CharacterRecipe) -> MorphOutput {
        let mut p = self.mesh.base.clone();
        let mut f = self.face.clone();
        for t in &self.axes {
            let Axis { id, center, end } = &t.axis;
            let fallback = match id.as_str() {
                "body.gender"
                    if recipe.gender.is_some() && recipe.param_str("frame.basis", "") == "gnm" =>
                {
                    recipe.gender_scalar()
                }
                "body.fat" => recipe.param_f32("body.weight", *center),
                _ => *center,
            };
            let amount = ((recipe.param_f32(id, fallback) - center) / (end - center)).clamp(0., 1.);
            if amount == 0. {
                continue;
            }
            for (&v, d) in t.ids.iter().zip(t.delta.as_chunks::<3>().0) {
                for c in 0..3 {
                    p[v as usize * 3 + c] += amount * f32::from(d[c]) / 50000.;
                }
            }
            for (x, d) in f.iter_mut().zip(&t.face) {
                *x += amount * d;
            }
        }
        let height = recipe.param_f32("frame.height", recipe.param_f32("body.height", self.height));
        let scale = height / self.height;
        for x in p.iter_mut().chain(f.iter_mut()) {
            *x *= scale;
        }
        let point = |i: usize| [f[i], f[i + 1], f[i + 2]];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut head_lo = lo;
        let mut head_hi = hi;
        for (v, &reg) in p.as_chunks::<3>().0.iter().zip(&self.mesh.regions) {
            for c in 0..3 {
                lo[c] = lo[c].min(v[c]);
                hi[c] = hi[c].max(v[c]);
                if reg == 1 {
                    head_lo[c] = head_lo[c].min(v[c]);
                    head_hi[c] = head_hi[c].max(v[c]);
                }
            }
        }
        MorphOutput {
            skin_positions: p,
            scale_xyz: [scale; 3],
            gender_scalar: recipe.gender_scalar(),
            landmarks: FaceLandmarks {
                crown: point(0),
                jaw: point(3),
                nose_tip: point(6),
                eye_l: EyePlacement {
                    center: point(9),
                    radius: f[12],
                },
                eye_r: EyePlacement {
                    center: point(13),
                    radius: f[16],
                },
                bounds_min: lo,
                bounds_max: hi,
                head_size_m: std::array::from_fn(|i| head_hi[i] - head_lo[i]),
            },
        }
    }
    fn level(&self, lod: Lod) -> &Level {
        match lod {
            Lod::Medium => &self.medium,
            Lod::Low => &self.low,
        }
    }
    pub fn body(&self, m: &MorphOutput, lod: Lod) -> BodyMeshData {
        let level = self.level(lod);
        let tri: Vec<u32> = self.mesh.skin_tri.iter().copied().map(u32::from).collect();
        let normals = compute_smooth_normals(&m.skin_positions, &tri);
        let expand = |values: &[f32]| {
            level
                .map
                .iter()
                .flat_map(|&v| {
                    let i = 3 * v as usize;
                    values[i..i + 3].iter().copied()
                })
                .collect()
        };
        BodyMeshData {
            lod,
            positions: expand(&m.skin_positions),
            normals: expand(&normals),
            uvs: level.uv.clone(),
            indices: level.tri.clone(),
            uv_map: level.map.clone(),
            regions: level
                .map
                .iter()
                .map(|&i| self.mesh.regions[i as usize])
                .collect(),
        }
    }
    pub fn expressions(&self, m: &MorphOutput, body: &BodyMeshData) -> ExpressionRigData {
        let scale = m.scale_xyz[1];
        let targets: Vec<_> = EXPRESSION_NAMES
            .into_iter()
            .zip(&self.level(body.lod).expressions)
            .map(|(name, delta)| MorphTargetDeltas {
                name,
                deltas: delta
                    .iter()
                    .map(|&v| f32::from(v) * scale / 100000.)
                    .collect(),
            })
            .collect();
        let Some(mut mouth_interior) = self.mouth else {
            // Studio game-export.ts::expressions supplies the paired blinks and
            // jaw shapes. Use Parahuman's usual backing, smiles and brow poses.
            let mut face = crate::expressions::build_expression_rig(&body.positions, &m.landmarks);
            for (slot, target) in face.targets.iter_mut().zip(targets) {
                *slot = target;
            }
            return face;
        };
        // Keep the shallow mouth backing at its authored offset from the lip.
        for c in 0..3 {
            let i = 26027 * 3 + c;
            mouth_interior.center_world[c] =
                (mouth_interior.center_world[c] - self.mesh.base[i]) * scale + m.skin_positions[i];
            mouth_interior.radius[c] *= scale;
        }
        ExpressionRigData {
            targets,
            mouth_interior,
        }
    }
}

impl Paint {
    fn pixel(&self, i: usize, size: usize) -> usize {
        let sample = |n| (2 * n + 1) * self.size / (2 * size);
        sample(i / size) * self.size + sample(i % size)
    }
    /// Interpolate Studio's anatomy shading and retone its reference ramp.
    pub fn body(&self, r: &CharacterRecipe, tone: [u8; 3], size: usize, out: &mut [u8]) {
        let muscle = body_muscle_param(r) + 0.6 * r.param_f32("body.heroicMuscle", 0.);
        let fat = body_fat_param(r);
        let mix = ((muscle - 0.25) * 1.6 * (1. - 0.75 * fat) / (0.3686 * 1.4)).clamp(0., 1.);
        for (i, d) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let j = 3 * self.pixel(i, size);
            for c in 0..3 {
                let a = f32::from(self.soft[j + c]);
                let b = f32::from(self.defined[j + c]);
                d[c] = ((a + mix * (b - a)) * (tone[c] as f32 / self.tone[c]).clamp(0.35, 1.5))
                    .round() as u8;
            }
            d[3] = 255;
        }
    }
    /// parahuman-faces.ts applyFaceLayersLive: blend once in GNM UV space,
    /// filtering the donor in premultiplied alpha at fractional coordinates.
    pub fn face_layer(&self, size: usize, layer: &[u8], slot: &str, blend: &str) -> Vec<u8> {
        let strength = match slot {
            "complexion" => 0.46,
            "nose" => 0.50,
            "eyes" if blend == "shade-ratio" => 0.68,
            "lips" => 0.82,
            _ => 1.,
        };
        let mut out = vec![0; size * size * 4];
        for (i, d) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let j = self.pixel(i, size);
            if self.fade[j] == 0 {
                continue;
            }
            let coord = |v: u16| (f32::from(v) * self.size as f32 / 65535. - 0.5).max(0.);
            let x = coord(self.donor[2 * j]);
            let y = coord(self.donor[2 * j + 1]);
            let mut rgb = [0.; 3];
            let mut alpha = 0.;
            for (u, s) in [(0, 1. - x.fract()), (1, x.fract())] {
                for (v, t) in [(0, 1. - y.fract()), (1, y.fract())] {
                    let k = 4
                        * ((y as usize + v).min(self.size - 1) * self.size
                            + (x as usize + u).min(self.size - 1));
                    let w = s * t * f32::from(layer[k + 3]);
                    for c in 0..3 {
                        rgb[c] += f32::from(layer[k + c]) * w;
                    }
                    alpha += w;
                }
            }
            if alpha <= 0. {
                continue;
            }
            let grey = (rgb[0] + rgb[1] + rgb[2]) / 3.;
            for c in 0..3 {
                let value = if slot == "complexion" && blend == "shade-ratio" {
                    grey + 0.64 * (rgb[c] - grey)
                } else {
                    rgb[c]
                };
                d[c] = (value / alpha).round() as u8;
            }
            d[3] = (alpha * strength * f32::from(self.fade[j]) / 255.).round() as u8;
        }
        out
    }
}

/// Studio fitBeltContour: sample the actual dressed section at five heights.
/// Preserve buckle relief by translating both rims the same distance.
pub fn wrap_belt(
    worn: &mut crate::wardrobe::Worn,
    pieces: &[crate::wardrobe::WardrobePiece],
    garments: &crate::garments::FittedGarments,
    joint_ids: &[String],
) {
    let Some(ring) = &worn.belt_fit else { return };
    let Some(belt) = worn
        .parts
        .iter_mut()
        .find(|p| pieces[p.piece].slot == "belt")
    else {
        return;
    };
    let center = (ring.y_min + ring.y_max) * 0.5;
    let h = ((ring.y_max - ring.y_min) * 0.33).min(0.022);
    if h <= 0. {
        return;
    }
    let mut section = Vec::new();
    for g in &garments.rigid {
        if g.slot == "cloak" && !matches!(g.garment.as_str(), "waistcoat" | "apron") {
            continue;
        }
        let p = g.positions.as_chunks::<3>().0;
        for ids in g.indices.as_chunks::<3>().0 {
            if ids.iter().any(|&v| {
                let i = v as usize;
                g.flags[i] & (crate::garments::FLAG_SLEEVE_L | crate::garments::FLAG_SLEEVE_R) != 0
                    || crate::bone_map::is_arm_joint(&joint_ids[g.joints_4[i][0] as usize])
            }) {
                continue;
            }
            for j in 0..3 {
                let a = p[ids[j] as usize];
                let b = p[ids[(j + 1) % 3] as usize];
                if a[1] == b[1] || a[1].min(b[1]) > center + h || a[1].max(b[1]) < center - h {
                    continue;
                }
                for k in -2..=2 {
                    let t = (center + k as f32 * h * 0.5 - a[1]) / (b[1] - a[1]);
                    if (0.0..=1.0).contains(&t) {
                        section.push([
                            a[0] + t * (b[0] - a[0]) - ring.center_x,
                            a[2] + t * (b[2] - a[2]) - ring.center_z,
                        ]);
                    }
                }
            }
        }
    }
    if section.is_empty() {
        return;
    }
    let mut planes = [[0.; 3]; 64];
    for (j, plane) in planes.iter_mut().enumerate() {
        let (x, z) = (j as f32 * std::f32::consts::TAU / 64.).sin_cos();
        let d = section
            .iter()
            .map(|[px, pz]| px * x + pz * z)
            .fold(0., f32::max);
        *plane = [x, z, d + 0.002];
    }
    let radial = |p: &[f32; 3]| {
        let x = p[0] - ring.center_x;
        let z = p[2] - ring.center_z;
        let r = x.hypot(z).max(1e-6);
        [x / r, z / r, r]
    };
    let band: Vec<_> = belt
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .map(radial)
        .collect();
    for (p, &[x, z, r]) in belt.positions.as_chunks_mut::<3>().0.iter_mut().zip(&band) {
        let inside = band
            .iter()
            .filter(|[a, b, _]| x * a + z * b > 0.995)
            .map(|v| v[2])
            .fold(r, f32::min);
        let target = planes
            .iter()
            .filter_map(|[a, b, d]| {
                let dot = x * a + z * b;
                (dot > 0.).then(|| d / dot)
            })
            .fold(f32::INFINITY, f32::min);
        if target.is_finite() {
            p[0] += x * (target - inside);
            p[2] += z * (target - inside);
        }
    }
    belt.normals = compute_smooth_normals(&belt.positions, &belt.indices);
}

/// Give an apron panel the motion of the smock directly beneath it. A rigid
/// pelvis-only panel otherwise cuts through a long smock at the first stride.
pub fn follow_smock(garments: &mut crate::garments::FittedGarments) {
    let Some(index) = garments.rigid.iter().position(|g| g.garment == "apron") else {
        return;
    };
    let (inner, outer) = garments.rigid.split_at_mut(index);
    let apron = &mut outer[0];
    let Some(top) = inner.iter().find(|g| g.slot == "top") else {
        return;
    };
    let points = top.positions.as_chunks::<3>().0;
    let hem = points.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    for (v, p) in apron
        .positions
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        let Some(held) = apron.held.as_ref() else {
            break;
        };
        if held[v] >= 1. {
            continue;
        }
        let mut nearest = None;
        let mut best = 0.10 * 0.10;
        for (i, q) in points.iter().enumerate() {
            if top.flags[i] & 3 != 0 {
                continue;
            }
            let dist =
                (p[0] - q[0]).powi(2) + (p[1].max(hem) - q[1]).powi(2) + (p[2] - q[2]).powi(2);
            if dist < best {
                best = dist;
                nearest = Some(i)
            }
        }
        if let Some(i) = nearest {
            apron.joints_4[v] = top.joints_4[i];
            apron.weights_4[v] = top.weights_4[i];
            if p[1] >= hem && p[2] > 0. && best < 0.025 * 0.025 {
                p[2] = p[2].max(points[i][2] + 0.009);
            }
        }
    }
}

/// Across the back of a long coat the nearest thigh changes abruptly at
/// the centre seam. Share its influence smoothly between the two legs.
/// Keep the separated front panels free to move with their own leg.
pub fn blend_coat_back(
    p: &[f32],
    joints: &mut [[u16; 4]],
    weights: &mut [[f32; 4]],
    ids: &[String],
    height: f32,
) {
    let pair = |id: &str| crate::bone_map::find_joint(ids, id);
    let (Some(l), Some(r), Some(ll), Some(rr)) = (
        pair("mixamorig:LeftUpLeg"),
        pair("mixamorig:RightUpLeg"),
        pair("mixamorig:LeftLeg"),
        pair("mixamorig:RightLeg"),
    ) else {
        return;
    };
    for ((v, j), w) in p.as_chunks::<3>().0.iter().zip(joints).zip(weights) {
        if v[1] > height * 0.48 || v[0].abs() > height * 0.10 || v[2] > 0.0 {
            continue;
        }
        let mut leg = [0.; 2];
        for (&id, &weight) in j.iter().zip(w.iter()) {
            if id == l || id == r {
                leg[0] += weight;
            }
            if id == ll || id == rr {
                leg[1] += weight;
            }
        }
        let total = leg[0] + leg[1];
        if total < 0.98 {
            continue;
        }
        let t = (0.5 + v[0] / (0.20 * height)).clamp(0., 1.);
        let left = t * t * (3. - 2. * t);
        let thigh = leg[0] / total;
        *j = [l, r, ll, rr];
        *w = [
            left * thigh,
            (1. - left) * thigh,
            left * (1. - thigh),
            (1. - left) * (1. - thigh),
        ];
    }
}
