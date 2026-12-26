use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::time::Instant;

use parahuman_core::face_compose::encode_png_rgba;
use parahuman_core::synthetic::t_pose;
use parahuman_core::{
    build_character_glb, fit_rest, AssembleOptions, BodySurface, CharacterGlbOptions,
    CharacterRecipe, Lod, ParahumanBundle, TargetJoint,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
struct VisualCastFile {
    /// Project data directories relative to the cast, like recipe_file.
    #[serde(default)]
    overlays: Vec<String>,
    #[serde(default)]
    expressions: bool,
    characters: Vec<CastEntry>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RecipeOverrides {
    #[serde(default)]
    params: BTreeMap<String, Value>,
    #[serde(default)]
    wardrobe: BTreeMap<String, String>,
    #[serde(default)]
    garment_textures: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct CastEntry {
    id: String,
    #[serde(default)]
    lod: String,
    #[serde(default)]
    overlay: bool,
    recipe_file: Option<String>,
    recipe: Option<CharacterRecipe>,
    #[serde(default)]
    overrides: RecipeOverrides,
}

impl CastEntry {
    fn resolve_recipe(&self, cast_dir: &Path) -> CharacterRecipe {
        let mut recipe = if let Some(rel) = &self.recipe_file {
            let path = cast_dir.join(rel);
            let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
                eprintln!("read recipe {} for {}: {e}", path.display(), self.id);
                std::process::exit(1);
            });
            serde_json::from_str(&raw).unwrap_or_else(|e| {
                eprintln!("parse recipe {} for {}: {e}", path.display(), self.id);
                std::process::exit(1);
            })
        } else if let Some(inline) = &self.recipe {
            inline.clone()
        } else {
            eprintln!("cast entry {} needs `recipe_file` or `recipe`", self.id);
            std::process::exit(1);
        };
        for (k, v) in &self.overrides.params {
            recipe.params.insert(k.clone(), v.clone());
        }
        for (k, v) in &self.overrides.wardrobe {
            if v.is_empty() {
                recipe.wardrobe.remove(k);
            } else {
                recipe.wardrobe.insert(k.clone(), v.clone());
            }
        }
        for (k, v) in &self.overrides.garment_textures {
            if v.is_empty() {
                recipe.garment_textures.remove(k);
            } else {
                recipe.garment_textures.insert(k.clone(), v.clone());
            }
        }
        recipe
    }
}

fn build_glb(positions: &[f32], normals: &[f32], indices: &[u16], base_color: [f32; 4]) -> Vec<u8> {
    let nv = positions.len() / 3;
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in positions.as_chunks::<3>().0 {
        for a in 0..3 {
            min_p[a] = min_p[a].min(p[a]);
            max_p[a] = max_p[a].max(p[a]);
        }
    }
    let mut bin: Vec<u8> = Vec::new();
    let pos_off = 0usize;
    for &f in positions {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let pos_len = bin.len() - pos_off;
    let nrm_off = bin.len();
    for &f in normals {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let nrm_len = bin.len() - nrm_off;
    let idx_off = bin.len();
    for &i in indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let gltf = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [{
            "name": "canary_mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": base_color,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3", "min": min_p, "max": max_p },
            { "bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5123, "count": indices.len(), "type": "SCALAR" }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&gltf).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    glb
}

fn make_canary_hat_glb() -> Vec<u8> {
    let mut positions: Vec<f32> = Vec::new();
    let mut normals: Vec<f32> = Vec::new();
    let mut indices: Vec<u16> = Vec::new();
    let segs: usize = 24;
    let push_ring = |pos: &mut Vec<f32>, nrm: &mut Vec<f32>, r: f32, y: f32, ny: f32| -> u16 {
        let base = (pos.len() / 3) as u16;
        for i in 0..segs {
            let a = (i as f32) * std::f32::consts::TAU / (segs as f32);
            let (s, c) = a.sin_cos();
            pos.extend_from_slice(&[c * r, y, s * r]);
            let nl = (c * c + ny * ny + s * s).sqrt();
            nrm.extend_from_slice(&[c / nl, ny / nl, s / nl]);
        }
        base
    };
    let connect = |idx: &mut Vec<u16>, r0: u16, r1: u16| {
        for i in 0..segs {
            let n = (i + 1) % segs;
            let a = r0 + i as u16;
            let b = r0 + n as u16;
            let c = r1 + i as u16;
            let d = r1 + n as u16;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    };
    let brim_out = push_ring(&mut positions, &mut normals, 0.165, 0.00, 0.4);
    let brim_in = push_ring(&mut positions, &mut normals, 0.118, 0.012, 0.8);
    let crown_mid = push_ring(&mut positions, &mut normals, 0.114, 0.115, 0.1);
    let crown_top = push_ring(&mut positions, &mut normals, 0.104, 0.130, 0.9);
    connect(&mut indices, brim_out, brim_in);
    connect(&mut indices, brim_in, crown_mid);
    connect(&mut indices, crown_mid, crown_top);
    let brim_out_b = push_ring(&mut positions, &mut normals, 0.165, -0.005, -0.9);
    let brim_in_b = push_ring(&mut positions, &mut normals, 0.118, 0.008, -0.9);
    connect(&mut indices, brim_in_b, brim_out_b);
    let cap_center = (positions.len() / 3) as u16;
    positions.extend_from_slice(&[0.0, 0.145, 0.0]);
    normals.extend_from_slice(&[0.0, 1.0, 0.0]);
    for i in 0..segs {
        let n = (i + 1) % segs;
        indices.extend_from_slice(&[crown_top + i as u16, cap_center, crown_top + n as u16]);
    }
    build_glb(&positions, &normals, &indices, [0.16, 0.12, 0.09, 1.0])
}

fn make_canary_holster_glb() -> Vec<u8> {
    // Simple tapered hip pouch/holster box for verifying custom bone-box slots.
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [
                [0.04, -0.09, -0.05],
                [0.04, -0.09, 0.05],
                [0.04, 0.09, 0.05],
                [0.04, 0.09, -0.05],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.04, -0.09, 0.05],
                [-0.04, -0.09, -0.05],
                [-0.04, 0.09, -0.05],
                [-0.04, 0.09, 0.05],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-0.04, 0.09, -0.05],
                [0.04, 0.09, -0.05],
                [0.04, 0.09, 0.05],
                [-0.04, 0.09, 0.05],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-0.04, -0.09, 0.05],
                [0.04, -0.09, 0.05],
                [0.04, -0.09, -0.05],
                [-0.04, -0.09, -0.05],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [-0.04, -0.09, 0.05],
                [-0.04, 0.09, 0.05],
                [0.04, 0.09, 0.05],
                [0.04, -0.09, 0.05],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [0.04, -0.09, -0.05],
                [0.04, 0.09, -0.05],
                [-0.04, 0.09, -0.05],
                [-0.04, -0.09, -0.05],
            ],
        ),
    ];
    let mut positions = Vec::with_capacity(24 * 3);
    let mut normals = Vec::with_capacity(24 * 3);
    let mut indices = Vec::with_capacity(36);
    for (n, quad) in faces {
        let base = (positions.len() / 3) as u16;
        for p in quad {
            positions.extend_from_slice(&p);
            normals.extend_from_slice(&n);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    build_glb(&positions, &normals, &indices, [0.24, 0.14, 0.08, 1.0])
}

fn attach_canary_overlay(bundle: &mut ParahumanBundle) {
    let mut overlay: HashMap<String, Vec<u8>> = HashMap::new();
    overlay.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec(&json!({ "schema": "parahuman-overlay/1" })).unwrap(),
    );
    overlay.insert(
        "wardrobe/index.json".to_owned(),
        serde_json::to_vec(&json!({
            "schema": "parahuman-wardrobe/1",
            "pieces": [
                {
                    "id": "canary-brim-hat",
                    "label": "Canary Brim Hat",
                    "slot": "hat",
                    "file": "hat/canary-brim-hat.glb",
                    "meta": "hat/canary-brim-hat.json",
                    "attach": {
                        "hairPolicy": "tuck-crown",
                        "tuckCrownYM": 0.088,
                        "tuckCrownScale": 0.72
                    }
                },
                {
                    "id": "canary-holster",
                    "label": "Canary Hip Holster",
                    "slot": "holster",
                    "file": "holster/canary-holster.glb",
                    "meta": "holster/canary-holster.json",
                    "attach": {
                        "mode": "bone-box",
                        "bone": "hips",
                        "boxMinM": [-0.24, -0.18, -0.06],
                        "boxMaxM": [-0.14, 0.02, 0.06]
                    }
                }
            ]
        }))
        .unwrap(),
    );
    overlay.insert(
        "wardrobe/hat/canary-brim-hat.json".to_owned(),
        serde_json::to_vec(&json!({
            "id": "canary-brim-hat",
            "slot": "hat",
            "attach": {
                "hairPolicy": "tuck-crown",
                "tuckCrownYM": 0.088,
                "tuckCrownScale": 0.72
            }
        }))
        .unwrap(),
    );
    overlay.insert(
        "wardrobe/hat/canary-brim-hat.glb".to_owned(),
        make_canary_hat_glb(),
    );
    overlay.insert(
        "wardrobe/holster/canary-holster.json".to_owned(),
        serde_json::to_vec(&json!({
            "id": "canary-holster",
            "slot": "holster",
            "attach": {
                "mode": "bone-box",
                "bone": "hips",
                "boxMinM": [-0.24, -0.18, -0.06],
                "boxMaxM": [-0.14, 0.02, 0.06]
            }
        }))
        .unwrap(),
    );
    overlay.insert(
        "wardrobe/holster/canary-holster.glb".to_owned(),
        make_canary_holster_glb(),
    );
    bundle
        .extend_with_overlay(|rel| overlay.get(rel).cloned())
        .unwrap_or_else(|e| {
            eprintln!("canary overlay error: {e}");
            std::process::exit(1);
        });
}

fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

fn mat4_trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> [f32; 16] {
    let [x, y, z, w] = q;
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    [
        (1.0 - (yy + zz)) * s[0],
        (xy + wz) * s[0],
        (xz - wy) * s[0],
        0.0,
        (xy - wz) * s[1],
        (1.0 - (xx + zz)) * s[1],
        (yz + wx) * s[1],
        0.0,
        (xz + wy) * s[2],
        (yz - wx) * s[2],
        (1.0 - (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

fn mat3_to_quat(m: [[f32; 3]; 3]) -> [f32; 4] {
    // Columns m[col][row] -> m_rc = m[c][r]
    let m00 = m[0][0];
    let m11 = m[1][1];
    let m22 = m[2][2];
    let trace = m00 + m11 + m22;
    let (x, y, z, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        (
            (m[1][2] - m[2][1]) / s,
            (m[2][0] - m[0][2]) / s,
            (m[0][1] - m[1][0]) / s,
            0.25 * s,
        )
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        (
            0.25 * s,
            (m[1][0] + m[0][1]) / s,
            (m[2][0] + m[0][2]) / s,
            (m[1][2] - m[2][1]) / s,
        )
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        (
            (m[1][0] + m[0][1]) / s,
            0.25 * s,
            (m[2][1] + m[1][2]) / s,
            (m[2][0] - m[0][2]) / s,
        )
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        (
            (m[2][0] + m[0][2]) / s,
            (m[2][1] + m[1][2]) / s,
            0.25 * s,
            (m[0][1] - m[1][0]) / s,
        )
    };
    let len = (x * x + y * y + z * z + w * w).sqrt().max(1e-8);
    [x / len, y / len, z / len, w / len]
}

/// Decodes model-space [`TargetJoint`] rest transforms from an animated clip
/// pack GLB (matching `rusty-engine`'s `animation_pose::Rig::rest_joints`,
/// absorbing any root Armature wrapper scale/rotation such as Mixamo's cm/Z-up).
pub(crate) fn target_joints_from_clip_glb(path: &Path) -> Vec<TargetJoint> {
    let raw = std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("read clip pack {}: {e}", path.display());
        std::process::exit(1);
    });
    if raw.len() < 20 || &raw[0..4] != b"glTF" {
        eprintln!("clip pack {} is not a GLB", path.display());
        std::process::exit(1);
    }
    let jlen = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let doc: Value = serde_json::from_slice(&raw[20..20 + jlen]).unwrap_or_else(|e| {
        eprintln!("parse clip pack JSON {}: {e}", path.display());
        std::process::exit(1);
    });
    let nodes = doc["nodes"].as_array().expect("GLB nodes");
    let n = nodes.len();
    let mut local =
        vec![[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for (i, node) in nodes.iter().enumerate() {
        if let Some(m) = node.get("matrix").and_then(|v| v.as_array()) {
            if m.len() == 16 {
                for (k, val) in m.iter().enumerate() {
                    local[i][k] = val.as_f64().unwrap_or(0.0) as f32;
                }
            }
        } else {
            let t = node
                .get("translation")
                .and_then(|v| v.as_array())
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(0.0) as f32,
                        a[1].as_f64().unwrap_or(0.0) as f32,
                        a[2].as_f64().unwrap_or(0.0) as f32,
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            let r = node
                .get("rotation")
                .and_then(|v| v.as_array())
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(0.0) as f32,
                        a[1].as_f64().unwrap_or(0.0) as f32,
                        a[2].as_f64().unwrap_or(0.0) as f32,
                        a[3].as_f64().unwrap_or(1.0) as f32,
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let s = node
                .get("scale")
                .and_then(|v| v.as_array())
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(1.0) as f32,
                        a[1].as_f64().unwrap_or(1.0) as f32,
                        a[2].as_f64().unwrap_or(1.0) as f32,
                    ]
                })
                .unwrap_or([1.0, 1.0, 1.0]);
            local[i] = mat4_trs(t, r, s);
        }
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for ch in children {
                if let Some(ci) = ch.as_u64() {
                    if (ci as usize) < n {
                        parent[ci as usize] = Some(i);
                    }
                }
            }
        }
    }

    let mut world: Vec<Option<[f32; 16]>> = vec![None; n];
    fn compute_world(
        i: usize,
        parent: &[Option<usize>],
        local: &[[f32; 16]],
        world: &mut [Option<[f32; 16]>],
    ) -> [f32; 16] {
        if let Some(m) = world[i] {
            return m;
        }
        let m = match parent[i] {
            Some(p) => {
                let pm = compute_world(p, parent, local, world);
                mat4_mul(&pm, &local[i])
            }
            None => local[i],
        };
        world[i] = Some(m);
        m
    }
    for i in 0..n {
        compute_world(i, &parent, &local, &mut world);
    }

    let mut skin_joints: BTreeSet<usize> = BTreeSet::new();
    if let Some(skins) = doc.get("skins").and_then(|v| v.as_array()) {
        for skin in skins {
            if let Some(js) = skin.get("joints").and_then(|v| v.as_array()) {
                for j in js {
                    if let Some(ji) = j.as_u64() {
                        skin_joints.insert(ji as usize);
                    }
                }
            }
        }
    }
    if skin_joints.is_empty() {
        for i in 0..n {
            skin_joints.insert(i);
        }
    }

    let mut seen_names: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for ji in skin_joints {
        let Some(name) = nodes[ji].get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        if !seen_names.insert(name.to_owned()) {
            continue;
        }
        let m = world[ji].unwrap();
        let translation = [m[12], m[13], m[14]];
        let col = |c: usize| -> [f32; 3] {
            let v = [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
            [v[0] / len, v[1] / len, v[2] / len]
        };
        let mut rmat = [col(0), col(1), col(2)];
        // Handle negative determinant (reflection) cleanly.
        let det = rmat[0][0] * (rmat[1][1] * rmat[2][2] - rmat[1][2] * rmat[2][1])
            - rmat[1][0] * (rmat[0][1] * rmat[2][2] - rmat[0][2] * rmat[2][1])
            + rmat[2][0] * (rmat[0][1] * rmat[1][2] - rmat[0][2] * rmat[1][1]);
        if det < 0.0 {
            rmat[0] = [-rmat[0][0], -rmat[0][1], -rmat[0][2]];
        }
        let rotation = mat3_to_quat(rmat);
        out.push(TargetJoint {
            name: name.to_owned(),
            translation,
            rotation,
        });
    }
    out
}

pub fn run(
    bundle_dir: &Path,
    out_dir: &Path,
    cast_path: &Path,
    only: Option<&BTreeSet<String>>,
    clip_pack: Option<&Path>,
    headless: bool,
) {
    let t0 = Instant::now();
    let cast_raw = std::fs::read_to_string(cast_path).unwrap_or_else(|e| {
        eprintln!("read cast {}: {e}", cast_path.display());
        std::process::exit(1);
    });
    let cast: VisualCastFile = serde_json::from_str(&cast_raw).unwrap_or_else(|e| {
        eprintln!("parse cast {}: {e}", cast_path.display());
        std::process::exit(1);
    });

    let mut bundle = ParahumanBundle::open_dir(bundle_dir).unwrap_or_else(|e| {
        eprintln!("load bundle {}: {e}", bundle_dir.display());
        std::process::exit(1);
    });
    if cast.characters.iter().any(|c| c.overlay) {
        attach_canary_overlay(&mut bundle);
    }

    std::fs::create_dir_all(out_dir).unwrap_or_else(|e| {
        eprintln!("create {}: {e}", out_dir.display());
        std::process::exit(1);
    });

    let cast_dir = cast_path.parent().unwrap_or_else(|| Path::new("."));
    for relative in &cast.overlays {
        let dir = cast_dir.join(relative);
        // As with export --overlay, continuing after a missing project pack
        // would write the base character in place of each requested identity.
        bundle.extend_from_dir(&dir).unwrap_or_else(|e| {
            eprintln!("overlay {}: {e}", dir.display());
            std::process::exit(1);
        });
    }
    let target = match clip_pack {
        Some(cp) => {
            let js = target_joints_from_clip_glb(cp);
            println!(
                "visual-cast: fitted target rig from {} ({} joints)",
                cp.display(),
                js.len()
            );
            js
        }
        None => t_pose(),
    };
    let mut exported = 0usize;
    for entry in &cast.characters {
        if let Some(filter) = only {
            if !filter.contains(&entry.id) {
                continue;
            }
        }
        let lod = if entry.lod.eq_ignore_ascii_case("low") {
            Lod::Low
        } else {
            Lod::Medium
        };
        let recipe = entry.resolve_recipe(cast_dir);
        let mut ch = bundle
            .assemble(
                &recipe,
                AssembleOptions {
                    lod,
                    build_expressions: cast.expressions,
                    compose_skin_size: Some(512),
                    headless,
                    ..AssembleOptions::default()
                },
            )
            .unwrap_or_else(|e| {
                eprintln!("assemble {}: {e}", entry.id);
                std::process::exit(1);
            });
        let rig = fit_rest(&mut ch.body, &ch.skinning, &target).unwrap_or_else(|e| {
            eprintln!("fit_rest {}: {e}", entry.id);
            std::process::exit(1);
        });
        rig.repose_worn(&mut ch.wardrobe);
        rig.repose_garments(&mut ch.garments);
        rig.repose_eyeballs(&mut ch.eyes);
        let face = ch.expressions.take().map(|expr| {
            rig.fit_face(expr, &ch.skinning).unwrap_or_else(|e| {
                eprintln!("fit_face {}: {e}", entry.id);
                std::process::exit(1);
            })
        });

        let skin_nearest = ch.skin_texture.as_ref().is_some_and(|t| t.nearest);
        let skin_png = ch
            .skin_texture
            .as_ref()
            .map(|t| encode_png_rgba(t.width, t.height, &t.rgba));
        let iris_png = ch
            .iris_texture
            .as_ref()
            .map(|t| encode_png_rgba(t.width, t.height, &t.rgba));
        let surface = match &skin_png {
            Some(png) => BodySurface::Texture {
                png,
                nearest: skin_nearest,
            },
            None => BodySurface::Color([0.82, 0.68, 0.56, 1.0]),
        };
        let built = build_character_glb(CharacterGlbOptions {
            body: &ch.body,
            skinning: &ch.skinning,
            rig: &rig,
            surface,
            worn: &ch.wardrobe,
            pieces: &bundle.wardrobe_pieces,
            piece_textures: true,
            face: face.as_ref(),
            eyes: Some(&ch.eyes),
            iris_png: iris_png.as_deref(),
            iris_nearest: ch
                .iris_texture
                .as_ref()
                .map_or(recipe.face_layers.nearest, |t| t.nearest),
            garments: Some(&ch.garments),
            garment_textures: Some(bundle.garment_textures()),
        });
        let out_path = out_dir.join(format!("{}.glb", entry.id));
        std::fs::write(&out_path, &built.bytes).unwrap_or_else(|e| {
            eprintln!("write {}: {e}", out_path.display());
            std::process::exit(1);
        });
        let eye_anchor = ch.eye_anchor_rest();
        println!(
            "exported {} ({:?}, {:.1} KB, headless={}, eye_anchor_rest=[{:.4}, {:.4}, {:.4}], {} warnings)",
            entry.id,
            lod,
            built.bytes.len() as f64 / 1024.0,
            headless,
            eye_anchor[0],
            eye_anchor[1],
            eye_anchor[2],
            ch.warnings.len()
        );
        exported += 1;
    }
    println!(
        "visual-cast: exported {exported} GLBs to {} in {:.2}s",
        out_dir.display(),
        t0.elapsed().as_secs_f64()
    );
}
