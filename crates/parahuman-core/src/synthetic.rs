//! A tiny synthetic `parahuman-data/1` bundle built in code, for tests here
//! and in the crates that admit its bodies: a 22-joint stick figure in an
//! A-pose with one skin vertex per joint, and a wardrobe of boxes (boots, a
//! helmet and hair) with a 2x2 texture. No character data is committed.
//! [`overlay_files`] is a `parahuman-overlay/1` pack to layer on it.

use std::collections::BTreeMap;
use std::io::Write;

use serde_json::json;

use crate::TargetJoint;

/// Mixamo-22 joints: name, parent, and A-pose position (metres, +Y up,
/// facing +Z). The arms hang 45 degrees below horizontal.
pub const JOINTS: [(&str, Option<usize>, [f32; 3]); 22] = [
    ("Hips", None, [0.0, 0.95, 0.0]),
    ("Spine", Some(0), [0.0, 1.05, 0.0]),
    ("Spine1", Some(1), [0.0, 1.15, 0.0]),
    ("Spine2", Some(2), [0.0, 1.30, 0.0]),
    ("Neck", Some(3), [0.0, 1.45, 0.0]),
    ("Head", Some(4), [0.0, 1.55, 0.0]),
    ("LeftShoulder", Some(3), [0.05, 1.40, 0.0]),
    ("LeftArm", Some(6), [0.18, 1.40, 0.0]),
    ("LeftForeArm", Some(7), [0.38, 1.20, 0.0]),
    ("LeftHand", Some(8), [0.56, 1.02, 0.0]),
    ("RightShoulder", Some(3), [-0.05, 1.40, 0.0]),
    ("RightArm", Some(10), [-0.18, 1.40, 0.0]),
    ("RightForeArm", Some(11), [-0.38, 1.20, 0.0]),
    ("RightHand", Some(12), [-0.56, 1.02, 0.0]),
    ("LeftUpLeg", Some(0), [0.09, 0.92, 0.0]),
    ("LeftLeg", Some(14), [0.10, 0.50, 0.0]),
    ("LeftFoot", Some(15), [0.10, 0.08, 0.0]),
    ("LeftToeBase", Some(16), [0.10, 0.02, 0.12]),
    ("RightUpLeg", Some(0), [-0.09, 0.92, 0.0]),
    ("RightLeg", Some(18), [-0.10, 0.50, 0.0]),
    ("RightFoot", Some(19), [-0.10, 0.08, 0.0]),
    ("RightToeBase", Some(20), [-0.10, 0.02, 0.12]),
];

pub fn mixamo(name: &str) -> String {
    format!("mixamorig:{name}")
}

/// One `.aspack` v1 container: chunks are concatenated, zlib-compressed.
fn aspack(meta: serde_json::Value, chunks: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut raw = Vec::new();
    let mut refs = serde_json::Map::new();
    for (name, bytes) in chunks {
        refs.insert(
            (*name).to_owned(),
            json!({ "offset": raw.len(), "length": bytes.len() }),
        );
        raw.extend_from_slice(bytes);
    }
    let header = serde_json::to_vec(&json!({
        "schema": "aspack/1",
        "rawBytes": raw.len(),
        "chunks": refs,
        "meta": meta,
    }))
    .unwrap();
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(&raw).unwrap();
    let payload = encoder.finish().unwrap();
    let mut out = b"ASPK".to_vec();
    out.extend_from_slice(&[1, 0, 0, 0]);
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&payload);
    out
}

fn f32s(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn u16s(values: impl IntoIterator<Item = u16>) -> Vec<u8> {
    values.into_iter().flat_map(u16::to_le_bytes).collect()
}

pub fn bundle_files() -> BTreeMap<String, Vec<u8>> {
    let n = JOINTS.len();
    // Each skin vertex sits just in front of its joint; the triangles join
    // each joint to its parent and back a little.
    let base: Vec<f32> = JOINTS
        .iter()
        .flat_map(|(_, _, p)| [p[0], p[1], p[2] + 0.02])
        .collect();
    let mut tri = Vec::new();
    for (j, (_, parent, _)) in JOINTS.iter().enumerate() {
        if let Some(p) = parent {
            tri.extend([*p as u16, j as u16, ((j + 1) % n) as u16]);
        }
    }
    let base_bytes = f32s(base.iter().copied());
    // Assign canonical MPFB2 region IDs to each of the 22 synthetic stick-figure
    // vertices (0 torso, 1 head, 2 neck, 3/4 arms, 5/6 hands, 7/8 legs, 9/10 feet).
    let regions: Vec<u8> = JOINTS
        .iter()
        .map(|(name, _, _)| match *name {
            "Head" => 1,
            "Neck" => 2,
            "LeftShoulder" | "LeftArm" | "LeftForeArm" => 3,
            "RightShoulder" | "RightArm" | "RightForeArm" => 4,
            "LeftHand" => 5,
            "RightHand" => 6,
            "LeftUpLeg" | "LeftLeg" => 7,
            "RightUpLeg" | "RightLeg" => 8,
            "LeftFoot" | "LeftToeBase" => 9,
            "RightFoot" | "RightToeBase" => 10,
            _ => 0,
        })
        .collect();
    let mesh = aspack(
        json!({
            "skinVerts": n,
            "renderVerts": n,
            "triangles": tri.len() / 3,
            "eyeL": { "center": [0.03, 1.6, 0.08], "radius": 0.012, "anchors": [5], "offset": [0.03, 0.05, 0.06] },
            "eyeR": { "center": [-0.03, 1.6, 0.08], "radius": 0.012, "anchors": [5], "offset": [-0.03, 0.05, 0.06] },
            "landmarks": {},
        }),
        &[
            ("base", base_bytes),
            ("uvMap", u16s(0..n as u16)),
            ("uv", f32s((0..n).flat_map(|i| [i as f32 / n as f32, 0.5]))),
            ("tri", u16s(tri.iter().copied())),
            ("skinTri", u16s(tri.iter().copied())),
            ("regions", regions),
        ],
    );
    let mut bones: Vec<_> = JOINTS
        .iter()
        .enumerate()
        .map(|(j, (_, parent, p))| {
            json!({
                "name": format!("mpfb{j}"),
                "parent": parent.map_or(-1, |p| p as i32),
                "kind": "deform",
                "world": [1,0,0,0, 0,1,0,0, 0,0,1,0, p[0],p[1],p[2],1],
            })
        })
        .collect();
    bones.push(json!({
        "name": "eye.L",
        "parent": 5,
        "kind": "eye",
        "world": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0.03, 1.60, 0.08, 1],
    }));
    bones.push(json!({
        "name": "eye.R",
        "parent": 5,
        "kind": "eye",
        "world": [1,0,0,0, 0,1,0,0, 0,0,1,0, -0.03, 1.60, 0.08, 1],
    }));
    let skeleton = aspack(
        json!({ "bones": bones, "k": 1 }),
        &[
            ("idx", (0..n as u8).collect()),
            ("w", u16s(std::iter::repeat_n(u16::MAX, n))),
            ("points", f32s(base.iter().copied())),
        ],
    );
    let empty_targets = aspack(
        json!({ "unit": 0.001, "targets": [] }),
        &[("idx", Vec::new()), ("d", Vec::new())],
    );
    let mut map_joints: Vec<_> = JOINTS
        .iter()
        .enumerate()
        .map(|(j, (name, parent, _))| {
            json!({
                "index": j,
                "id": mixamo(name),
                "parent": parent.map(|p| mixamo(JOINTS[p].0)),
                "mpfb": [format!("mpfb{j}")],
            })
        })
        .collect();
    map_joints.push(json!({
        "index": n,
        "id": "mixamorig:LeftEye",
        "parent": "mixamorig:Head",
        "mpfb": ["eye.L"],
        "optional": true,
    }));
    map_joints.push(json!({
        "index": n + 1,
        "id": "mixamorig:RightEye",
        "parent": "mixamorig:Head",
        "mpfb": ["eye.R"],
        "optional": true,
    }));
    let bone_map = json!({
        "schema": "parahuman-bone-map/1",
        "sourceProfile": "synthetic",
        "targetProfile": "mixamo-22+eyes",
        "maxWeightsPerVertex": 4,
        "joints": map_joints,
        "expressions": [],
        "eyeLookLimitsDeg": { "yawMin": -26.0, "yawMax": 26.0, "pitchMin": -16.0, "pitchMax": 16.0 },
    });
    let garments_pack = synthetic_garments_pack();
    let garments_index = json!({
        "schema": "parahuman-garments-index/1",
        "textures": [
            {
                "id": "synth-tunic",
                "garment": "tunic",
                "slot": "top",
                "label": "Synthetic Tunic",
                "file": "tunic/synth-tunic.png",
                "pixelated": true,
                "tags": ["tunic"],
            },
            {
                "id": "synth-cloak",
                "garment": "cloak",
                "slot": "cloak",
                "label": "Synthetic Cloak",
                "file": "cloak/synth-cloak.png",
                "pixelated": true,
                "tags": ["cloak"],
            },
        ],
    });
    let faces_index = json!({
        "schema": "parahuman-faces-index/1",
        "layers": [
            {
                "id": "synth-iris",
                "slot": "irises",
                "label": "Synthetic Iris",
                "file": "irises/synth-iris.png",
                "blendMode": "iris-tint",
                "defaultTint": "#4d78b0",
            }
        ],
    });
    let wardrobe = json!({
        "schema": "parahuman-wardrobe-index/1",
        "pieces": WARDROBE.iter().map(|(slot, id)| json!({
            "id": id,
            "slot": slot,
            "label": id,
            "file": format!("{slot}/{id}.glb"),
            "meta": null,
            "mirror": *slot == "boots",
            "fit": match *slot {
                "boots" => json!({ "sourceSide": "R" }),
                "beard" => json!({ "tintable": true, "scaleMult": [0.95, 1.0, 1.0] }),
                _ => json!({}),
            },
        })).collect::<Vec<_>>(),
    });
    let manifest = json!({
        "schema": "parahuman-data/1",
        "exportedAt": "2026-12-10T00:00:00Z",
        "boneMap": "bone-map.json",
        "packsDir": "packs",
        "garmentsPack": "packs/garments.aspack",
        "facesIndex": "faces/index.json",
        "garmentsIndex": "garments/index.json",
        "wardrobeIndex": "wardrobe/index.json",
        "totalBytes": 0,
        "fileCount": 0,
        "files": [],
    });
    let tiny_png = solid_png_2x2([140, 160, 180]);
    [
        (
            "manifest.json".to_owned(),
            serde_json::to_vec(&manifest).unwrap(),
        ),
        (
            "bone-map.json".to_owned(),
            serde_json::to_vec(&bone_map).unwrap(),
        ),
        ("packs/mesh.aspack".to_owned(), mesh),
        ("packs/skeleton.aspack".to_owned(), skeleton),
        (
            "packs/targets-macro.aspack".to_owned(),
            empty_targets.clone(),
        ),
        ("packs/targets-detail.aspack".to_owned(), empty_targets),
        ("packs/garments.aspack".to_owned(), garments_pack),
        (
            "faces/index.json".to_owned(),
            serde_json::to_vec(&faces_index).unwrap(),
        ),
        ("faces/irises/synth-iris.png".to_owned(), tiny_png.clone()),
        (
            "garments/index.json".to_owned(),
            serde_json::to_vec(&garments_index).unwrap(),
        ),
        (
            "garments/tunic/synth-tunic.png".to_owned(),
            tiny_png.clone(),
        ),
        ("garments/cloak/synth-cloak.png".to_owned(), tiny_png),
        (
            "wardrobe/index.json".to_owned(),
            serde_json::to_vec(&wardrobe).unwrap(),
        ),
    ]
    .into_iter()
    .chain(
        WARDROBE
            .iter()
            .map(|(slot, id)| (format!("wardrobe/{slot}/{id}.glb"), box_glb())),
    )
    .collect()
}

/// The synthetic wardrobe: slot and piece id.
pub const WARDROBE: [(&str, &str); 4] = [
    ("boots", "box"),
    ("helmet", "box"),
    ("hair", "box"),
    ("beard", "box"),
];

/// A unit cube centred on the origin, as a piece GLB with a 2x2 nearest RGB
/// texture (as Asset Studio's pieces carry).
fn box_glb() -> Vec<u8> {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    for corner in 0..8u32 {
        let bit = |b: u32| if corner >> b & 1 == 1 { 0.5f32 } else { -0.5 };
        positions.extend([bit(0), bit(1), bit(2)]);
        uvs.extend([bit(0) + 0.5, bit(1) + 0.5]);
    }
    let indices: [u16; 36] = [
        0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6,
        1, 3, 5, 3, 7, 5,
    ];
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 2, 2);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[90u8; 12]).unwrap();
    }
    let mut bin = f32s(positions.iter().copied());
    let uv_at = bin.len();
    bin.extend(f32s(uvs.iter().copied()));
    let index_at = bin.len();
    bin.extend(u16s(indices));
    let png_at = bin.len();
    bin.extend(&png);
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let document = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
            "indices": 2,
            "material": 0,
        }] }],
        "materials": [{
            "doubleSided": true,
            "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 }, "metallicFactor": 0.0 },
        }],
        "textures": [{ "source": 0, "sampler": 0 }],
        "samplers": [{ "magFilter": 9728 }],
        "images": [{ "bufferView": 3, "mimeType": "image/png" }],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC2" },
            { "bufferView": 2, "componentType": 5123, "count": 36, "type": "SCALAR" },
        ],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": uv_at },
            { "buffer": 0, "byteOffset": uv_at, "byteLength": index_at - uv_at },
            { "buffer": 0, "byteOffset": index_at, "byteLength": png_at - index_at },
            { "buffer": 0, "byteOffset": png_at, "byteLength": png.len() },
        ],
        "buffers": [{ "byteLength": bin.len() }],
    });
    let mut text = serde_json::to_vec(&document).unwrap();
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let mut glb = Vec::new();
    glb.extend(b"glTF");
    glb.extend(2u32.to_le_bytes());
    glb.extend(((12 + 8 + text.len() + 8 + bin.len()) as u32).to_le_bytes());
    glb.extend((text.len() as u32).to_le_bytes());
    glb.extend(b"JSON");
    glb.extend(text);
    glb.extend((bin.len() as u32).to_le_bytes());
    glb.extend(b"BIN\0");
    glb.extend(bin);
    glb
}

fn solid_png_2x2(rgb: [u8; 3]) -> Vec<u8> {
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, 2, 2);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    let pixels = [
        rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2], rgb[0], rgb[1],
        rgb[2],
    ];
    writer.write_image_data(&pixels).unwrap();
    drop(writer);
    png
}

/// The `skirt:long` shell's primary `uv` (the v2 atlas), per vertex.
pub const SKIRT_UV_V2: [f32; 8] = [0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.5, 0.5];
/// The `skirt:long` shell's `uv_v1` (the v1 atlas), per vertex.
pub const SKIRT_UV_V1: [f32; 8] = [0.5, 0.5, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0];

/// Minimal synthetic `packs/garments.aspack` carrying `tunic` and `cloak`
/// (both `softCapable: true`) and an ankle-length `skirt:long` with both UV
/// sets, at `low` and `medium` LODs. No garments-index texture names the
/// skirt, so generated recipes never wear it; [`overlay_files`] adds one.
fn synthetic_garments_pack() -> Vec<u8> {
    let mut chunks: Vec<(String, Vec<u8>)> = Vec::new();
    let mut garments_meta = serde_json::Map::new();

    // 4-vertex quad bound to torso/spine skin vertices (indices 1, 2, 3)
    for (id, slot, z_off, pin_w, flags) in [
        (
            "tunic",
            "top",
            0.03f32,
            [1.0f32, 1.0, 0.25, 0.0],
            [
                crate::garments::FLAG_WAIST_BAND | crate::garments::FLAG_OUTER_SHELL,
                crate::garments::FLAG_SLEEVE_L | crate::garments::FLAG_OUTER_SHELL,
                crate::garments::FLAG_WAIST_BAND | crate::garments::FLAG_OUTER_SHELL,
                crate::garments::FLAG_OUTER_SHELL,
            ],
        ),
        (
            "cloak",
            "cloak",
            -0.06f32,
            [1.0f32, 1.0, 0.0, 0.0],
            [crate::garments::FLAG_OUTER_SHELL; 4],
        ),
    ] {
        let mut lods = serde_json::Map::new();
        for lod in ["low", "medium"] {
            let p = format!("{id}.{lod}");
            chunks.push((
                format!("{p}.uv"),
                f32s([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            ));
            chunks.push((format!("{p}.tri"), u16s([0, 2, 1, 1, 2, 3])));
            chunks.push((format!("{p}.srcV"), u16s([3, 2, 1, 0])));
            chunks.push((format!("{p}.srcW"), f32s([1.0, 1.0, 1.0, 1.0])));
            chunks.push((
                format!("{p}.offset"),
                f32s([
                    -0.12, 0.0, z_off, 0.12, 0.0, z_off, -0.14, -0.25, z_off, 0.14, -0.25, z_off,
                ]),
            ));
            chunks.push((
                format!("{p}.joints"),
                vec![3, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            ));
            chunks.push((
                format!("{p}.weights"),
                f32s([
                    1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                ]),
            ));
            chunks.push((format!("{p}.flags"), flags.to_vec()));
            chunks.push((format!("{p}.pinW"), f32s(pin_w)));
            chunks.push((format!("{p}.pinJ"), vec![3, 3, 1, 1]));
            lods.insert(
                lod.to_owned(),
                json!({ "verts": 4, "triangles": 2, "outerVerts": 4 }),
            );
        }
        garments_meta.insert(
            id.to_owned(),
            json!({
                "id": id,
                "garment": id,
                "slot": slot,
                "variant": if slot == "cloak" { "long" } else { "crew" },
                "skinClearance": slot != "cloak",
                "solidified": false,
                "softCapable": true,
                "lods": lods,
            }),
        );
    }

    // The skirt hangs from the hips; a texture's `uvLayout` picks its v2
    // `uv` or its `uv_v1`.
    let id = "skirt:long";
    let mut lods = serde_json::Map::new();
    for lod in ["low", "medium"] {
        let p = format!("{id}.{lod}");
        chunks.push((format!("{p}.uv"), f32s(SKIRT_UV_V2)));
        chunks.push((format!("{p}.uv_v1"), f32s(SKIRT_UV_V1)));
        chunks.push((format!("{p}.tri"), u16s([0, 2, 1, 1, 2, 3])));
        chunks.push((format!("{p}.srcV"), u16s([0, 0, 0, 0])));
        chunks.push((format!("{p}.srcW"), f32s([1.0, 1.0, 1.0, 1.0])));
        chunks.push((
            format!("{p}.offset"),
            f32s([
                -0.16, 0.0, 0.04, 0.16, 0.0, 0.04, -0.2, -0.8, 0.04, 0.2, -0.8, 0.04,
            ]),
        ));
        chunks.push((format!("{p}.joints"), vec![0; 16]));
        chunks.push((
            format!("{p}.weights"),
            f32s([
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            ]),
        ));
        chunks.push((
            format!("{p}.flags"),
            vec![
                crate::garments::FLAG_WAIST_BAND | crate::garments::FLAG_OUTER_SHELL,
                crate::garments::FLAG_WAIST_BAND | crate::garments::FLAG_OUTER_SHELL,
                crate::garments::FLAG_OUTER_SHELL,
                crate::garments::FLAG_OUTER_SHELL,
            ],
        ));
        lods.insert(
            lod.to_owned(),
            json!({ "verts": 4, "triangles": 2, "outerVerts": 4 }),
        );
    }
    garments_meta.insert(
        id.to_owned(),
        json!({
            "id": id,
            "garment": "skirt",
            "slot": "bottom",
            "variant": "long",
            "hem": "long",
            "uvLayout": "v2",
            "hasUvV1": true,
            "skinClearance": false,
            "solidified": false,
            "softCapable": false,
            "lods": lods,
        }),
    );

    let chunk_refs: Vec<(&str, Vec<u8>)> = chunks
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    aspack(
        json!({
            "schema": "parahuman-garments-pack/1",
            "bindK": 1,
            "garments": garments_meta,
        }),
        &chunk_refs,
    )
}

/// A `parahuman-overlay/1` pack for [`bundle_files`], by overlay-relative
/// path. Layered on with `ParahumanBundle::extend_with_overlay`, it:
/// - adds a `hat` (`synth-hat`, an open slot) that tucks the hair's crown
///   (`hairPolicy: "tuck-crown"`);
/// - replaces the `hair` piece with a tintable one (`style.hairColor`);
/// - replaces `synth-tunic`'s texture with `tunic/overlay-tunic.png`, a
///   smooth (not pixelated) `uvLayout: "v2"` texture;
/// - adds `synth-skirt`, a pixelated `uvLayout: "v1"` texture for the
///   base pack's `skirt:long` (`outfit.bottom = "long-skirt"`);
/// - replaces the `synth-iris` face layer with `irises/overlay-iris.png`.
pub fn overlay_files() -> BTreeMap<String, Vec<u8>> {
    let manifest = json!({
        "schema": "parahuman-overlay/1",
        "wardrobeIndex": "wardrobe/index.json",
        "garmentsIndex": "garments/index.json",
        "facesIndex": "faces/index.json",
    });
    let wardrobe = json!({
        "schema": "parahuman-wardrobe-index/1",
        "pieces": [
            {
                "id": "synth-hat",
                "slot": "hat",
                "label": "Synthetic Hat",
                "file": "hat/synth-hat.glb",
                "meta": "hat/synth-hat.json",
                "mirror": false,
            },
            {
                "id": "box",
                "slot": "hair",
                "label": "Tintable Hair",
                "file": "hair/box.glb",
                "meta": null,
                "mirror": false,
                "fit": { "tintable": true },
            },
        ],
    });
    let hat = json!({
        "attach": {
            "mode": "bone-box",
            "bone": "head",
            "boxMinM": [-0.11, 0.06, -0.11],
            "boxMaxM": [0.11, 0.16, 0.11],
            "hairPolicy": "tuck-crown",
        }
    });
    let garments = json!({
        "schema": "parahuman-garments-index/1",
        "textures": [
            {
                "id": "synth-tunic",
                "garment": "tunic",
                "slot": "top",
                "label": "Overlay Tunic",
                "file": "tunic/overlay-tunic.png",
                "pixelated": false,
                "uvLayout": "v2",
                "tags": ["tunic"],
            },
            {
                "id": "synth-skirt",
                "garment": "skirt",
                "slot": "bottom",
                "label": "Synthetic Long Skirt",
                "file": "skirt/synth-skirt.png",
                "pixelated": true,
                "uvLayout": "v1",
                "tags": ["skirt"],
            },
        ],
    });
    let faces = json!({
        "schema": "parahuman-faces-index/1",
        "layers": [
            {
                "id": "synth-iris",
                "slot": "irises",
                "label": "Overlay Iris",
                "file": "irises/overlay-iris.png",
                "blendMode": "iris-tint",
                "defaultTint": "#3f8f4a",
            }
        ],
    });
    [
        ("manifest.json", serde_json::to_vec(&manifest).unwrap()),
        (
            "wardrobe/index.json",
            serde_json::to_vec(&wardrobe).unwrap(),
        ),
        (
            "wardrobe/hat/synth-hat.json",
            serde_json::to_vec(&hat).unwrap(),
        ),
        ("wardrobe/hat/synth-hat.glb", box_glb()),
        ("wardrobe/hair/box.glb", box_glb()),
        (
            "garments/index.json",
            serde_json::to_vec(&garments).unwrap(),
        ),
        (
            "garments/tunic/overlay-tunic.png",
            solid_png_2x2([200, 80, 60]),
        ),
        (
            "garments/skirt/synth-skirt.png",
            solid_png_2x2([60, 90, 140]),
        ),
        ("faces/index.json", serde_json::to_vec(&faces).unwrap()),
        (
            "faces/irises/overlay-iris.png",
            solid_png_2x2([90, 160, 90]),
        ),
    ]
    .into_iter()
    .map(|(path, bytes)| (path.to_owned(), bytes))
    .collect()
}

/// A rig resting in a T-pose: the arms straight out along ±X, every joint
/// unrotated.
pub fn t_pose() -> Vec<TargetJoint> {
    JOINTS
        .iter()
        .map(|(name, _, p)| {
            let mut t = *p;
            let arm = |x: f32| x.signum() * (0.18 + (x.abs() - 0.18) * 1.4);
            if name.contains("ForeArm") || name.contains("Hand") {
                t = [arm(p[0]), 1.40, 0.0];
            }
            TargetJoint {
                name: mixamo(name),
                translation: t,
                rotation: [0.0, 0.0, 0.0, 1.0],
            }
        })
        .collect()
}
