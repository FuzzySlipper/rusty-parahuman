use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::time::Instant;

use parahuman_core::face_compose::encode_png_rgba;
use parahuman_core::synthetic::t_pose;
use parahuman_core::{
    build_character_glb, fit_rest, AssembleOptions, BodySurface, CharacterGlbOptions,
    CharacterRecipe, Lod, ParahumanBundle,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
struct VisualCastFile {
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
    for p in positions.chunks_exact(3) {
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

pub fn run(bundle_dir: &Path, out_dir: &Path, cast_path: &Path, only: Option<&BTreeSet<String>>) {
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
    let target = t_pose();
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
                    build_expressions: false,
                    compose_skin_size: Some(512),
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
            face: None,
            eyes: Some(&ch.eyes),
            iris_png: iris_png.as_deref(),
            iris_nearest: true,
            garments: Some(&ch.garments),
            garment_textures: Some(bundle.garment_textures()),
        });
        let out_path = out_dir.join(format!("{}.glb", entry.id));
        std::fs::write(&out_path, &built.bytes).unwrap_or_else(|e| {
            eprintln!("write {}: {e}", out_path.display());
            std::process::exit(1);
        });
        println!(
            "exported {} ({:?}, {:.1} KB, {} warnings)",
            entry.id,
            lod,
            built.bytes.len() as f64 / 1024.0,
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
