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

/// MPFB2 bone names corresponding 1-to-1 with [`JOINTS`].
const MPFB_BASE_NAMES: [&str; 22] = [
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_04",
    "neck_01",
    "head",
    "clavicle_l",
    "upperarm_l",
    "lowerarm_l",
    "hand_l",
    "clavicle_r",
    "upperarm_r",
    "lowerarm_r",
    "hand_r",
    "thigh_l",
    "calf_l",
    "foot_l",
    "ball_l",
    "thigh_r",
    "calf_r",
    "foot_r",
    "ball_r",
];

/// Extra MPFB2 bones (spine_03, forearm twists, and 30 finger phalanges) so the
/// synthetic bundle exercises the full 57-joint [`crate::BoneProfile::FirstPerson`]
/// skeleton in `--no-default-features --features synthetic` tests.
fn extra_mpfb_bones() -> Vec<(String, usize, [f32; 3], u8)> {
    // (bone_name, parent_bone_index_in_skeleton, rest_pos, body_region)
    let mut out = vec![
        ("spine_03".to_owned(), 2, [0.0, 1.225, 0.0], 0u8),
        ("lowerarm_twist_01_l".to_owned(), 8, [0.44, 1.14, 0.0], 3u8),
        ("lowerarm_twist_02_l".to_owned(), 8, [0.50, 1.08, 0.0], 3u8),
        (
            "lowerarm_twist_01_r".to_owned(),
            12,
            [-0.44, 1.14, 0.0],
            4u8,
        ),
        (
            "lowerarm_twist_02_r".to_owned(),
            12,
            [-0.50, 1.08, 0.0],
            4u8,
        ),
    ];
    // Finger bones: parented to hand_l (9) / hand_r (13), extending outward
    // from the wrist (staying above y=1.01 so they never enter the waist belt
    // band) with index more superior/anterior than pinky for a clean palm frame.
    let fingers: [(&str, [f32; 3], f32, f32); 5] = [
        ("middle", [0.080, 0.112, 0.138], 0.000, 0.000),
        ("index", [0.076, 0.106, 0.130], 0.012, 0.025),
        ("ring", [0.076, 0.106, 0.130], -0.004, -0.018),
        ("pinky", [0.066, 0.090, 0.110], -0.008, -0.036),
        ("thumb", [0.038, 0.066, 0.090], 0.018, 0.042),
    ];
    for (is_left, hand_bone, region) in [(true, 9usize, 5u8), (false, 13usize, 6u8)] {
        let side = if is_left { "l" } else { "r" };
        let sx = if is_left { 1.0f32 } else { -1.0f32 };
        let hand_p = JOINTS[hand_bone].2;
        for (finger, lens, y_off, z_off) in fingers {
            let mut parent = hand_bone;
            for (seg, dist) in lens.iter().enumerate() {
                // Bones 0..22 are JOINTS, 22..24 are eye.L/eye.R, 24.. are extra.
                let bone_idx = 24 + out.len();
                let pos = [hand_p[0] + sx * dist, hand_p[1] + y_off, hand_p[2] + z_off];
                out.push((format!("{finger}_0{}_{side}", seg + 1), parent, pos, region));
                parent = bone_idx;
            }
        }
    }
    out
}

pub fn bundle_files() -> BTreeMap<String, Vec<u8>> {
    let extra = extra_mpfb_bones();
    let n_base = JOINTS.len();
    let n = n_base + extra.len();
    // Each skin vertex sits just in front of its joint; vertices 0..22 match
    // JOINTS[0..22] and vertices 22.. match extra_mpfb_bones().
    let mut base: Vec<f32> = JOINTS
        .iter()
        .flat_map(|(_, _, p)| [p[0], p[1], p[2] + 0.02])
        .collect();
    for (_, _, p, _) in &extra {
        base.extend([p[0], p[1], p[2] + 0.02]);
    }
    let mut tri = Vec::new();
    for (j, (_, parent, _)) in JOINTS.iter().enumerate() {
        if let Some(p) = parent {
            tri.extend([*p as u16, j as u16, ((j + 1) % n_base) as u16]);
        }
    }
    for (k, (_, parent_bone, _, _)) in extra.iter().enumerate() {
        let v = (n_base + k) as u16;
        let pv = if *parent_bone < n_base {
            *parent_bone as u16
        } else {
            (*parent_bone - 2) as u16
        };
        tri.extend([pv, v, ((v as usize + 1) % n) as u16]);
    }
    let base_bytes = f32s(base.iter().copied());
    // Assign canonical MPFB2 region IDs to each synthetic stick-figure vertex
    // (0 torso, 1 head, 2 neck, 3/4 arms, 5/6 hands, 7/8 legs, 9/10 feet).
    let mut regions: Vec<u8> = JOINTS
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
    regions.extend(extra.iter().map(|(_, _, _, r)| *r));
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
                "name": MPFB_BASE_NAMES[j],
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
    for (name, parent, p, _) in &extra {
        bones.push(json!({
            "name": name,
            "parent": *parent as i32,
            "kind": "deform",
            "world": [1,0,0,0, 0,1,0,0, 0,0,1,0, p[0],p[1],p[2],1],
        }));
    }
    // Use k = 2 so each of the 22 base joint vertices shares a tiny crease-ring
    // weight (35/65535 ≈ 0.00053) with its parent joint — matching real MPFB2
    // joint seams so `JointRegions` anchors each Mixamo joint to its own vertex
    // rather than averaging rolled-up fingertip vertices.
    let mut bone_idx_per_vert: Vec<u8> = Vec::with_capacity(n * 2);
    let mut bone_w_per_vert: Vec<u16> = Vec::with_capacity(n * 2);
    for (j, (_, parent, _)) in JOINTS.iter().enumerate() {
        if let Some(p) = parent {
            bone_idx_per_vert.push(j as u8);
            bone_idx_per_vert.push(*p as u8);
            bone_w_per_vert.push(u16::MAX - 35);
            bone_w_per_vert.push(35);
        } else {
            bone_idx_per_vert.push(j as u8);
            bone_idx_per_vert.push(j as u8);
            bone_w_per_vert.push(u16::MAX);
            bone_w_per_vert.push(0);
        }
    }
    for k in 0..extra.len() {
        let b = (n_base + 2 + k) as u8;
        bone_idx_per_vert.push(b);
        bone_idx_per_vert.push(b);
        bone_w_per_vert.push(u16::MAX);
        bone_w_per_vert.push(0);
    }
    let skeleton = aspack(
        json!({ "bones": bones, "k": 2 }),
        &[
            ("idx", bone_idx_per_vert),
            ("w", u16s(bone_w_per_vert)),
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
            // Extra child bones (`spine_03`, `lowerarm_twist_*`, fingers) roll
            // up automatically via their parent chain in `build_mpfb_rollup_table`
            // without shifting `JointRegions` rest centroids on Standard rigs.
            json!({
                "index": j,
                "id": mixamo(name),
                "parent": parent.map(|p| mixamo(JOINTS[p].0)),
                "mpfb": [MPFB_BASE_NAMES[j]],
            })
        })
        .collect();
    map_joints.push(json!({
        "index": n_base,
        "id": "mixamorig:LeftEye",
        "parent": "mixamorig:Head",
        "mpfb": ["eye.L"],
        "optional": true,
    }));
    map_joints.push(json!({
        "index": n_base + 1,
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
            // Bind tunic vertex 1 (FLAG_SLEEVE_L) to skin vertex 24 (`lowerarm_twist_02_l`)
            // so `BoneProfile::FirstPerson` exercises sleeve forearm-twist weight transfer.
            let src_v = if id == "tunic" {
                [3u16, 24, 1, 0]
            } else {
                [3u16, 2, 1, 0]
            };
            chunks.push((format!("{p}.srcV"), u16s(src_v)));
            chunks.push((format!("{p}.srcW"), f32s([1.0, 1.0, 1.0, 1.0])));
            chunks.push((
                format!("{p}.offset"),
                f32s([
                    -0.12, 0.0, z_off, 0.12, 0.0, z_off, -0.14, -0.25, z_off, 0.14, -0.25, z_off,
                ]),
            ));
            let joints = if id == "tunic" {
                vec![3u8, 0, 0, 0, 8, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
            } else {
                vec![3u8, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
            };
            chunks.push((format!("{p}.joints"), joints));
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

// The synthetic body is deliberately much smaller than GNM. It exercises
// fixed face anchors without relying on a GNM-specific lip vertex number.
#[test]
fn fixed_character_overlay_uses_baked_skin_and_contact_shapes() {
    use crate::{AssembleOptions, CharacterRecipe, ParahumanBundle};
    let files = bundle_files();
    let mut bundle = ParahumanBundle::load(|p| files.get(p)).unwrap();
    let skeleton = &bundle.skeleton;
    let body = &bundle.mesh;
    let n = body.skin_verts;
    let bones = skeleton
        .bones
        .iter()
        .map(|b| json!({"name":b.name,"parent":b.parent,"kind":b.kind,"world":b.world}))
        .collect::<Vec<_>>();
    let mut chunks = vec![
        ("base".to_owned(), f32s(body.base.clone())),
        ("regions".into(), body.regions.clone()),
        ("skinTri".into(), u16s(body.skin_tri.clone())),
        (
            "face".into(),
            f32s([
                0., 1.75, 0., 0., 1.48, 0.06, 0., 1.55, 0.11, 0.03, 1.6, 0.08, 0.012, -0.03, 1.6,
                0.08, 0.012,
            ]),
        ),
        (
            "skinIdx8".into(),
            u16s((0..8 * n).map(|i| skeleton.idx[i / 8 * skeleton.k])),
        ),
        (
            "skinW8".into(),
            f32s((0..8 * n).map(|i| if i % 8 == 0 { 1. } else { 0. })),
        ),
        ("color".into(), vec![10, 20, 30, 40, 50, 60]),
    ];
    for level in ["medium", "low"] {
        chunks.push((format!("{level}.map"), u16s(body.uv_map.clone())));
        chunks.push((format!("{level}.uv"), f32s(body.uv.clone())));
        chunks.push((format!("{level}.tri"), u16s(body.tri.clone())));
        for (i, name) in crate::expressions::EXPRESSION_NAMES[..4].iter().enumerate() {
            let mut delta = vec![0; 3 * n];
            delta[15 + i] = 100;
            chunks.push((format!("{level}.{name}"), u16s(delta)));
        }
    }
    let pack = aspack(
        json!({"id":"metahuman-demo","size":1,"height":1.75,"axes":[],"bones":bones}),
        &chunks
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect::<Vec<_>>(),
    );
    let file = "packs/metahuman/metahuman-demo.runtime.aspack";
    let manifest = serde_json::to_vec(&json!({
        "schema": "parahuman-overlay/1",
        "files": [{"path": file, "bytes": pack.len(), "kind": "pack", "sha256": ""}]
    }))
    .unwrap();
    bundle
        .extend_with_overlay(|p| match p {
            "manifest.json" => Some(&manifest),
            path if path == file => Some(&pack),
            _ => None,
        })
        .unwrap();
    let mut recipe = CharacterRecipe::default();
    recipe
        .params
        .insert("frame.basis".into(), json!("metahuman-demo"));
    let out = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                compose_skin_size: Some(2),
                build_expressions: true,
                ..Default::default()
            },
        )
        .unwrap();
    let skin = out.skin_texture.unwrap();
    assert_eq!((skin.width, skin.height), (4, 2));
    assert_eq!(
        &skin.rgba[..16],
        &[10, 20, 30, 255, 10, 20, 30, 255, 40, 50, 60, 255, 40, 50, 60, 255]
    );
    let face = out.expressions.unwrap();
    assert_eq!(face.targets.len(), 8);
    for (i, target) in face.targets[..4].iter().enumerate() {
        assert!((target.deltas[15 + i] - 0.001).abs() < 1e-6);
    }
    assert!(face
        .mouth_interior
        .center_world
        .iter()
        .all(|x| x.is_finite()));
}
