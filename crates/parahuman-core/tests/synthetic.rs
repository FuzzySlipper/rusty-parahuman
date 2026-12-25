//! Integration tests covering the synthetic bundle, facial_hair compositing,
//! beard wardrobe fitting + jaw morph transfer, optional eye joints in fit_rest,
//! waist-measured belt fitting, and glTF node transform / native integer index parsing.

use std::collections::BTreeMap;

use parahuman_core::catalogs::{FaceLayerEntry, FacesIndex, WardrobeIndexEntry};
use parahuman_core::face_compose::{compose_skin_texture, encode_png_rgba};
use parahuman_core::synthetic::{bundle_files, t_pose};
use parahuman_core::wardrobe::{fit_wardrobe, BodyRest};
use parahuman_core::{
    fit_rest, skin_texture_key, write_body_glb, AssembleOptions, BodySurface, CharacterRecipe, Lod,
    NpcArchetype, ParahumanBundle, Side, WardrobeFitSpec, WardrobePiece, EXPRESSION_NAMES,
};

fn load() -> ParahumanBundle {
    let files = bundle_files();
    ParahumanBundle::load(|path| files.get(path).cloned()).unwrap()
}

fn options() -> AssembleOptions {
    AssembleOptions {
        lod: Lod::Medium,
        build_expressions: false,
        compose_skin_size: None,
        headless: false,
        ..AssembleOptions::default()
    }
}

#[test]
fn a_bundle_loads_through_its_reader_and_names_a_missing_file() {
    let bundle = load();
    assert_eq!(bundle.bone_map.joints.len(), 24);
    let mut files = bundle_files();
    files.remove("packs/skeleton.aspack");
    let error = ParahumanBundle::load(|path| files.get(path).cloned())
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("packs/skeleton.aspack"),
        "{error}"
    );
}

#[test]
fn joints_follow_the_body_to_its_recipe_height() {
    let bundle = load();
    let mut recipe = CharacterRecipe::default();
    recipe
        .params
        .insert("body.height".to_owned(), serde_json::json!(1.9));
    let body = bundle.assemble(&recipe, options()).unwrap();
    let joints = &body.skinning.joint_rest_positions;
    let head = joints[5];
    assert!((head[1] - 1.9).abs() < 1e-3, "{head:?}");
    assert!(joints[17][1].abs() < 1e-3, "{:?}", joints[17]);
}

#[test]
fn a_fitted_body_rests_its_bones_along_the_target_rig() {
    let bundle = load();
    let mut body = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let before = body.skinning.joint_rest_positions.clone();
    let rig = fit_rest(&mut body.body, &body.skinning, &t_pose()).unwrap();
    let [arm, forearm, hand] = [7, 8, 9].map(|j| rig.world_translations[j]);
    for (from, to) in [(arm, forearm), (forearm, hand)] {
        let d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
        assert!(
            d[0] > 0.0 && d[1].abs() < 1e-4 && d[2].abs() < 1e-4,
            "{d:?}"
        );
    }
    let length = |a: [f32; 3], b: [f32; 3]| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    assert!((length(arm, forearm) - length(before[7], before[8])).abs() < 1e-4);
    let v = &body.body.positions[9 * 3..9 * 3 + 3];
    assert!(
        (v[1] - hand[1]).abs() < 1e-3 && v[0] > hand[0] - 1e-3,
        "{v:?}"
    );
    for (j, m) in rig.inverse_binds.iter().enumerate() {
        let p = rig.world_translations[j];
        let back = [
            m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        ];
        assert!(back.iter().all(|c| c.abs() < 1e-4), "{j}: {back:?}");
    }
}

#[test]
fn fit_rest_allows_optional_eye_joints_absent_from_22_joint_clip_pack() {
    let bundle = load();
    let mut body = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    // Synthetic bundle includes optional mixamorig:LeftEye (22) and RightEye (23)
    // under mixamorig:Head; standard 22-joint target pack has no eye joints.
    let head_idx = body
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:Head")
        .unwrap();
    let head_pos = body.skinning.joint_rest_positions[head_idx];
    let expected_offsets: Vec<[f32; 3]> = [22usize, 23usize]
        .iter()
        .map(|&i| {
            let p = body.skinning.joint_rest_positions[i];
            [p[0] - head_pos[0], p[1] - head_pos[1], p[2] - head_pos[2]]
        })
        .collect();

    let target = t_pose();
    let rig = fit_rest(&mut body.body, &body.skinning, &target)
        .expect("optional eye joints missing from target pack must inherit parent orientation");
    assert_eq!(rig.joint_ids.len(), 24);
    for (k, eye_idx) in [22usize, 23usize].into_iter().enumerate() {
        // Local rotation relative to Head must be identity.
        let r = rig.local_rotations[eye_idx];
        assert!(
            r[0].abs() < 1e-5
                && r[1].abs() < 1e-5
                && r[2].abs() < 1e-5
                && (r[3] - 1.0).abs() < 1e-5,
            "eye {eye_idx} local rotation: {r:?}"
        );
        // Local translation preserves parent-relative offset from Head.
        let t = rig.local_translations[eye_idx];
        let exp = expected_offsets[k];
        assert!(
            (t[0] - exp[0]).abs() < 1e-4
                && (t[1] - exp[1]).abs() < 1e-4
                && (t[2] - exp[2]).abs() < 1e-4,
            "{t:?} vs {exp:?}"
        );
    }
}

#[test]
fn fit_rest_refuses_target_missing_root_joint() {
    let bundle = load();
    let mut body = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let mut target = t_pose();
    target.retain(|joint| joint.name != "mixamorig:Hips");
    let error = fit_rest(&mut body.body, &body.skinning, &target).unwrap_err();
    assert!(error.to_string().contains("mixamorig:Hips"), "{error}");
}

#[test]
fn a_seeded_body_writes_the_same_glb_bytes_every_time() {
    let bundle = load();
    let write = || {
        let recipe = bundle.generate_npc(42, NpcArchetype::Guard, None);
        let mut body = bundle.assemble(&recipe, options()).unwrap();
        let rig = fit_rest(&mut body.body, &body.skinning, &t_pose()).unwrap();
        rig.repose_worn(&mut body.wardrobe);
        write_body_glb(
            &body.body,
            &body.skinning,
            &rig,
            BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
            &body.wardrobe,
            &bundle.wardrobe_pieces,
            true,
            None,
        )
    };
    let glb = write();
    assert_eq!(glb, write());
    assert_eq!(&glb[0..4], b"glTF");
    assert_eq!(
        u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize,
        glb.len()
    );
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let document: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    assert_eq!(document["skins"][0]["joints"].as_array().unwrap().len(), 24);
    assert_eq!(document["nodes"][0]["name"], "mixamorig:Hips");
}

fn wearing(pieces: &[(&str, &str)]) -> CharacterRecipe {
    CharacterRecipe {
        wardrobe: pieces
            .iter()
            .map(|(slot, id)| ((*slot).to_owned(), (*id).to_owned()))
            .collect(),
        ..Default::default()
    }
}

fn joint(bundle: &ParahumanBundle, name: &str) -> u16 {
    let body = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    body.skinning
        .joint_ids
        .iter()
        .position(|id| id == &format!("mixamorig:{name}"))
        .unwrap() as u16
}

#[test]
fn boots_stand_on_the_ground_ride_foot_and_shin_and_hide_the_skin_under_them() {
    let bundle = load();
    let bare = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let shod = bundle
        .assemble(&wearing(&[("boots", "box")]), options())
        .unwrap();
    let parts = &shod.wardrobe.parts;
    assert_eq!(parts.len(), 2);
    let (foot, shin) = (joint(&bundle, "LeftFoot"), joint(&bundle, "LeftLeg"));
    for part in parts {
        let ys = part.positions.chunks(3).map(|p| p[1]);
        let low = ys.clone().fold(f32::INFINITY, f32::min);
        assert!((low - 0.0005).abs() < 1e-4, "sole at {low}");
        let xs = part.positions.chunks(3).map(|p| p[0]);
        let centre = xs.clone().sum::<f32>() / xs.count() as f32;
        assert_eq!(centre > 0.0, part.side == Some(Side::Left), "{centre}");
    }
    let left = parts.iter().find(|p| p.side == Some(Side::Left)).unwrap();
    for (v, p) in left.positions.chunks(3).enumerate() {
        let [j0, j1, ..] = left.joints_4[v];
        assert_eq!((j0, j1), (foot, shin));
        let weights = left.weights_4[v];
        assert!((weights[0] + weights[1] - 1.0).abs() < 1e-6);
        if p[1] < 0.05 {
            assert_eq!(weights[0], 1.0, "a sole vertex rides the foot");
        }
    }
    let cut = shod.wardrobe.skin_cut_y.unwrap();
    assert!(cut > 0.2 && cut < 0.4, "{cut}");
    assert!(shod.body.indices.len() < bare.body.indices.len());
}

#[test]
fn a_helmet_leaves_hair_off_and_rides_the_head() {
    let bundle = load();
    let body = bundle
        .assemble(&wearing(&[("helmet", "box"), ("hair", "box")]), options())
        .unwrap();
    let parts = &body.wardrobe.parts;
    assert_eq!(parts.len(), 1);
    assert_eq!(bundle.wardrobe_pieces[parts[0].piece].slot, "helmet");
    let head = joint(&bundle, "Head");
    assert!(parts[0].joints_4.iter().all(|j| j[0] == head));
    assert_eq!(body.wardrobe.skin_cut_y, None);
}

#[test]
fn beard_fits_head_carries_tint_and_transfers_jaw_morph_deltas() {
    let bundle = load();
    let mut recipe = wearing(&[("beard", "box")]);
    recipe.face_layers.facial_hair_color = "#8a502b".to_owned();
    let mut body = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: true,
                compose_skin_size: None,
                headless: false,
                ..AssembleOptions::default()
            },
        )
        .unwrap();
    assert_eq!(body.wardrobe.parts.len(), 1);
    let beard = &body.wardrobe.parts[0];
    assert_eq!(bundle.wardrobe_pieces[beard.piece].slot, "beard");
    assert_eq!(beard.tint_srgb, Some([0x8a, 0x50, 0x2b]));
    assert_eq!(beard.morph_targets.len(), 8);
    // mouth_open (index 2) and mouth_oh (index 3) must move vertices on the beard.
    let open_moved = beard.morph_targets[2]
        .deltas
        .chunks(3)
        .filter(|d| d[0].abs() + d[1].abs() + d[2].abs() > 1e-6)
        .count();
    let oh_moved = beard.morph_targets[3]
        .deltas
        .chunks(3)
        .filter(|d| d[0].abs() + d[1].abs() + d[2].abs() > 1e-6)
        .count();
    assert!(open_moved > 0, "beard mouth_open deltas must be nonzero");
    assert!(oh_moved > 0, "beard mouth_oh deltas must be nonzero");

    // Re-pose and emit GLB: beard becomes its own morph-target mesh with EXPRESSION_NAMES.
    let expressions = body.expressions.take().unwrap();
    let rig = fit_rest(&mut body.body, &body.skinning, &t_pose()).unwrap();
    rig.repose_worn(&mut body.wardrobe);
    let face = rig.fit_face(expressions, &body.skinning).unwrap();
    let glb = write_body_glb(
        &body.body,
        &body.skinning,
        &rig,
        BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
        &body.wardrobe,
        &bundle.wardrobe_pieces,
        false,
        Some(&face),
    );
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let beard_mesh = doc["meshes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "beard")
        .expect("beard mesh emitted with morph targets");
    assert_eq!(
        beard_mesh["extras"]["targetNames"],
        serde_json::json!(EXPRESSION_NAMES)
    );
    assert_eq!(
        beard_mesh["primitives"][0]["targets"]
            .as_array()
            .unwrap()
            .len(),
        8
    );
}

#[test]
fn facial_hair_layer_composites_with_brow_fallback_and_affects_cache_key() {
    let layer_png = encode_png_rgba(4, 4, &[255u8; 4 * 4 * 4]);
    let layers = BTreeMap::from([("facial_hair/stubble.png".to_owned(), layer_png)]);
    let faces = FacesIndex {
        schema: "parahuman-faces-index/1".to_owned(),
        layers: vec![FaceLayerEntry {
            id: "stubble".to_owned(),
            slot: "facial_hair".to_owned(),
            label: "Stubble".to_owned(),
            file: "facial_hair/stubble.png".to_owned(),
            blend_mode: "tint-alpha".to_owned(),
            default_tint: None,
            tags: vec![],
            source: None,
        }],
    };
    let mut base = CharacterRecipe::default();
    base.face_layers.skin_mode = "smooth".to_owned();
    base.params
        .insert("style.skinTone".to_owned(), serde_json::json!("#d8a584"));
    base.params
        .insert("style.hairColor".to_owned(), serde_json::json!("#204080"));

    let mut with_default_tint = base.clone();
    with_default_tint.face_layers.facial_hair = "stubble".to_owned();
    let tex_default = compose_skin_texture(&layers, &faces, &with_default_tint, 4, None).unwrap();
    assert_eq!(&tex_default.rgba[0..4], &[0x20, 0x40, 0x80, 255]);

    let mut with_custom_tint = with_default_tint.clone();
    with_custom_tint.face_layers.facial_hair_color = "#aa3311".to_owned();
    let tex_custom = compose_skin_texture(&layers, &faces, &with_custom_tint, 4, None).unwrap();
    assert_eq!(&tex_custom.rgba[0..4], &[0xaa, 0x33, 0x11, 255]);

    assert_ne!(
        skin_texture_key(&base, 64),
        skin_texture_key(&with_default_tint, 64)
    );
    assert_ne!(
        skin_texture_key(&with_default_tint, 64),
        skin_texture_key(&with_custom_tint, 64)
    );
}

#[test]
fn wardrobe_glb_reader_applies_node_world_transforms_and_u8_indices() {
    // Build a GLB with a parent node (scale 2, translate [1, 2, 3]) and child mesh node
    // (rotate 90 deg around Y) using UNSIGNED_BYTE (5121) indices.
    let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let uvs: [f32; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let indices: [u8; 3] = [0, 1, 2];

    let mut bin: Vec<u8> = positions.iter().flat_map(|f| f.to_le_bytes()).collect();
    let uv_at = bin.len();
    bin.extend(uvs.iter().flat_map(|f| f.to_le_bytes()));
    let idx_at = bin.len();
    bin.extend_from_slice(&indices);
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "translation": [1.0, 2.0, 3.0], "scale": [2.0, 2.0, 2.0], "children": [1] },
            { "rotation": [0.0, s, 0.0, s], "mesh": 0 }
        ],
        "meshes": [{ "primitives": [{
            "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
            "indices": 2
        }] }],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 2, "componentType": 5121, "count": 3, "type": "SCALAR" }
        ],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": uv_at },
            { "buffer": 0, "byteOffset": uv_at, "byteLength": idx_at - uv_at },
            { "buffer": 0, "byteOffset": idx_at, "byteLength": 3 }
        ],
        "buffers": [{ "byteLength": bin.len() }]
    });
    let mut text = serde_json::to_vec(&doc).unwrap();
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend(b"glTF");
    glb.extend(2u32.to_le_bytes());
    glb.extend((total as u32).to_le_bytes());
    glb.extend((text.len() as u32).to_le_bytes());
    glb.extend(b"JSON");
    glb.extend(text);
    glb.extend((bin.len() as u32).to_le_bytes());
    glb.extend(b"BIN\0");
    glb.extend(bin);

    let entry = WardrobeIndexEntry {
        id: "xform".to_owned(),
        slot: "helmet".to_owned(),
        label: "xform".to_owned(),
        tags: vec![],
        file: "helmet/xform.glb".to_owned(),
        meta: None,
        mirror: false,
        tris: 1,
        fit: None,
        attach: None,
        tintable: false,
        default_tint: None,
    };
    let piece = WardrobePiece::read(&entry, &glb).unwrap();
    assert_eq!(piece.indices, vec![0, 1, 2]);
    // Vertex 0: (0,0,0) -> (1,2,3)
    // Vertex 1: (1,0,0) rotated +90 deg around Y -> (0,0,-1), scaled *2 -> (0,0,-2), + (1,2,3) = (1,2,1)
    // Vertex 2: (0,1,0) -> (1,4,3)
    let approx = |a: [f32; 3], b: [f32; 3]| {
        (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4 && (a[2] - b[2]).abs() < 1e-4
    };
    assert!(
        approx(piece.positions[0], [1.0, 2.0, 3.0]),
        "{:?}",
        piece.positions[0]
    );
    assert!(
        approx(piece.positions[1], [1.0, 2.0, 1.0]),
        "{:?}",
        piece.positions[1]
    );
    assert!(
        approx(piece.positions[2], [1.0, 4.0, 3.0]),
        "{:?}",
        piece.positions[2]
    );
}

#[test]
fn belt_fitting_measures_actual_waist_band() {
    // Build a narrow waist cylinder (radius 0.10 m) vs a wide waist cylinder (radius 0.20 m)
    // around hips y=0.95 and confirm belt width scales to the measured torso rather than hardcoded box.
    let piece = WardrobePiece {
        slot: "belt".to_owned(),
        id: "simple".to_owned(),
        fit: Default::default(),
        mirror: false,
        attach: None,
        tintable: false,
        default_tint: None,
        positions: vec![
            [-0.5, -0.1, -0.5],
            [0.5, -0.1, -0.5],
            [0.5, 0.1, 0.5],
            [-0.5, 0.1, 0.5],
        ],
        uvs: vec![[0.0, 0.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        material: parahuman_core::wardrobe::PieceMaterial {
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.8,
            double_sided: false,
            texture: None,
        },
    };
    let ring = |radius: f32| -> Vec<f32> {
        let mut pts = Vec::new();
        for i in 0..32 {
            let a = std::f32::consts::TAU * i as f32 / 32.0;
            pts.extend([radius * a.cos(), 0.95, radius * 0.7 * a.sin()]);
        }
        pts
    };
    let joints = vec!["mixamorig:Hips".to_owned()];
    let rest = vec![[0.0, 0.95, 0.0]];
    let fit_width = |skin: &[f32]| -> f32 {
        let worn = fit_wardrobe(
            &BodyRest {
                skin,
                joint_ids: &joints,
                joint_rest: &rest,
                height: 1.68,
                landmarks: None,
                hair_color_hex: None,
                beard_color_hex: None,
                wardrobe_tints: None,
                build_expressions: false,
                waist_surface: None,
                waist_center_y: None,
            },
            std::slice::from_ref(&piece),
            &[0],
        );
        let xs = worn.parts[0].positions.chunks(3).map(|p| p[0]);
        let min_x = xs.clone().fold(f32::INFINITY, f32::min);
        let max_x = xs.fold(f32::NEG_INFINITY, f32::max);
        max_x - min_x
    };
    let narrow = fit_width(&ring(0.10));
    let wide = fit_width(&ring(0.20));
    assert!(
        wide > narrow * 1.7,
        "belt should adapt to measured waist: narrow={narrow}, wide={wide}"
    );
}

#[test]
fn worn_pieces_write_their_own_primitives_and_materials() {
    let bundle = load();
    let mut body = bundle
        .assemble(&wearing(&[("boots", "box"), ("hair", "box")]), options())
        .unwrap();
    let rig = fit_rest(&mut body.body, &body.skinning, &t_pose()).unwrap();
    rig.repose_worn(&mut body.wardrobe);
    let document = |piece_textures| {
        let glb = write_body_glb(
            &body.body,
            &body.skinning,
            &rig,
            BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
            &body.wardrobe,
            &bundle.wardrobe_pieces,
            piece_textures,
            None,
        );
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice::<serde_json::Value>(&glb[20..20 + json_len]).unwrap()
    };
    let textured = document(true);
    let materials = |mesh: usize| -> Vec<u64> {
        textured["meshes"][mesh]["primitives"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["material"].as_u64().unwrap())
            .collect()
    };
    assert_eq!(materials(0), [0]);
    assert_eq!(materials(1), [1, 1, 2]);
    assert_eq!(textured["nodes"][rig.joint_ids.len() + 1]["skin"], 0);
    assert_eq!(textured["materials"][1]["name"], "boots/box");
    assert_eq!(textured["images"].as_array().unwrap().len(), 2);
    let plain = document(false);
    assert!(plain.get("images").is_none());
    assert!(plain["materials"][1]["pbrMetallicRoughness"]
        .get("baseColorTexture")
        .is_none());
}

#[test]
fn a_face_turns_its_expressions_with_the_body_and_writes_them_as_named_targets() {
    let bundle = load();
    let mut body = bundle
        .assemble(
            &CharacterRecipe::default(),
            AssembleOptions {
                build_expressions: true,
                ..options()
            },
        )
        .unwrap();
    let expressions = body.expressions.take().unwrap();
    let own_rest = body.body.positions.clone();
    let rig = fit_rest(&mut body.body, &body.skinning, &t_pose()).unwrap();
    let face = rig.fit_face(expressions.clone(), &body.skinning).unwrap();
    let moved: usize = face
        .targets
        .iter()
        .map(|t| t.deltas.chunks(3).filter(|d| d != &[0.0; 3]).count())
        .sum();
    assert!(moved > 0, "the synthetic face moves");
    for (own, fitted) in expressions.targets.iter().zip(&face.targets) {
        let mut lifted: Vec<f32> = own_rest
            .iter()
            .zip(&own.deltas)
            .map(|(p, d)| p + d)
            .collect();
        let mut normals = body.body.normals.clone();
        rig.repose(
            &mut lifted,
            &mut normals,
            &body.skinning.joints_4,
            &body.skinning.weights_4,
        );
        for (v, delta) in fitted.deltas.chunks(3).enumerate() {
            for a in 0..3 {
                let expected = lifted[v * 3 + a] - body.body.positions[v * 3 + a];
                assert!(
                    (expected - delta[a]).abs() < 1e-4,
                    "{} vertex {v}: {expected} vs {}",
                    fitted.name,
                    delta[a]
                );
            }
        }
    }
    let mouth = &face.mouth;
    let p = |i: u32| -> [f32; 3] {
        let i = i as usize * 3;
        [
            mouth.positions[i],
            mouth.positions[i + 1],
            mouth.positions[i + 2],
        ]
    };
    let count = mouth.positions.len() as f32 / 3.0;
    let centre: [f32; 3] =
        std::array::from_fn(|a| mouth.positions.iter().skip(a).step_by(3).sum::<f32>() / count);
    for triangle in mouth.indices.chunks(3) {
        let [a, b, c] = [p(triangle[0]), p(triangle[1]), p(triangle[2])];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let out = [a[0] - centre[0], a[1] - centre[1], a[2] - centre[2]];
        let facing = n[0] * out[0] + n[1] * out[1] + n[2] * out[2];
        assert!(facing > 0.0, "{triangle:?} faces in");
    }

    let glb = write_body_glb(
        &body.body,
        &body.skinning,
        &rig,
        BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
        &body.wardrobe,
        &bundle.wardrobe_pieces,
        false,
        Some(&face),
    );
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let document: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let body_mesh = &document["meshes"][0];
    assert_eq!(
        body_mesh["extras"]["targetNames"],
        serde_json::json!(EXPRESSION_NAMES)
    );
    assert_eq!(
        body_mesh["primitives"][0]["targets"]
            .as_array()
            .unwrap()
            .len(),
        8
    );
    let worn = document["meshes"][1]["primitives"].as_array().unwrap();
    let mouth_material = worn.last().unwrap()["material"].as_u64().unwrap() as usize;
    assert_eq!(document["materials"][mouth_material]["name"], "mouth");
}

#[test]
fn eyeballs_skin_to_optional_eye_joints_and_fit_22_joint_t_pose() {
    let bundle = load();
    assert_eq!(bundle.bone_map.joints.len(), 24);
    assert!(bundle.bone_map.joints[22].optional);
    assert!(bundle.bone_map.joints[23].optional);

    let mut recipe = CharacterRecipe::default();
    recipe.face_layers.irises = "synth-iris".to_owned();
    recipe
        .params
        .insert("style.eyeColor".to_owned(), serde_json::json!("#2b6cb0"));

    let mut body = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: false,
                compose_skin_size: Some(64),
                headless: false,
                ..AssembleOptions::default()
            },
        )
        .unwrap();

    // Eye joints rest at exact morphed eyeball centers
    assert_eq!(
        body.skinning.joint_rest_positions[22],
        body.landmarks.eye_l.center
    );
    assert_eq!(
        body.skinning.joint_rest_positions[23],
        body.landmarks.eye_r.center
    );
    assert_eq!(body.eyes.left_joint, 22);
    assert_eq!(body.eyes.right_joint, 23);
    assert!(body.iris_texture.is_some());

    // Fitting against standard 22-joint t_pose() (NO eye joints) succeeds and
    // preserves eye offsets relative to Head.
    let target = t_pose();
    assert_eq!(target.len(), 22);
    let rig = fit_rest(&mut body.body, &body.skinning, &target).expect("22-joint clip pack fits");
    rig.repose_eyeballs(&mut body.eyes);
    assert_eq!(rig.joint_ids.len(), 24);
    assert_eq!(rig.local_rotations[22], [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(rig.local_rotations[23], [0.0, 0.0, 0.0, 1.0]);

    let iris_tex = body.iris_texture.as_ref().unwrap();
    let iris_png = encode_png_rgba(iris_tex.width, iris_tex.height, &iris_tex.rgba);
    let built = parahuman_core::build_character_glb(parahuman_core::CharacterGlbOptions {
        body: &body.body,
        skinning: &body.skinning,
        rig: &rig,
        surface: BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
        worn: &body.wardrobe,
        pieces: &bundle.wardrobe_pieces,
        piece_textures: false,
        face: None,
        eyes: Some(&body.eyes),
        iris_png: Some(&iris_png),
        iris_nearest: true,
        garments: None,
        garment_textures: None,
    });
    assert!(built
        .materials
        .iter()
        .any(|m| m.name == "eye/sclera" && m.kind == parahuman_core::GlbMaterialKind::EyeSclera));
    assert!(built
        .materials
        .iter()
        .any(|m| m.name == "eye/iris" && m.kind == parahuman_core::GlbMaterialKind::EyeIris));
    assert_eq!(built.joint_ids.len(), 24);
    let glb = &built.bytes;
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let mat_names: Vec<&str> = doc["materials"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    assert!(mat_names.contains(&"eye/sclera"), "materials={mat_names:?}");
    assert!(mat_names.contains(&"eye/iris"), "materials={mat_names:?}");
}

/// `a * b`, `[x, y, z, w]`.
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let p = quat_mul(
        quat_mul(q, [v[0], v[1], v[2], 0.0]),
        [-q[0], -q[1], -q[2], q[3]],
    );
    [p[0], p[1], p[2]]
}

#[test]
fn gaze_turns_the_eye_joints_about_the_bodys_axes_within_the_bundles_limits() {
    let bundle = load();
    let mut body = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    // A head resting turned in the clip rig's frame, as Mixamo packs do:
    // the gaze still turns about the body's own up and side axes.
    let mut target = t_pose();
    let head = target
        .iter_mut()
        .find(|joint| joint.name == "mixamorig:Head")
        .unwrap();
    let (s, c) = (0.5f32.sin(), 0.5f32.cos());
    head.rotation = [s * 0.6, s * 0.8, 0.0, c];
    let rig = fit_rest(&mut body.body, &body.skinning, &target).unwrap();
    let mut limits = bundle.bone_map.eye_look_limits_deg;
    limits.yaw_max = 20.0;
    let gaze = rig.eye_gaze(&limits).expect("the synthetic body has eyes");
    assert_eq!(gaze.joints, [22, 23]);

    // Where an eye looks: its rest orientation turned, applied to the
    // direction the body faces in the eye's own frame.
    let looks = |yaw: f32, pitch: f32| {
        let turns = gaze.turns(parahuman_core::EyeLookState {
            yaw_deg: yaw,
            pitch_deg: pitch,
        });
        gaze.joints.map(|joint| {
            let rest = rig.world_rotations[usize::from(joint)];
            let ahead = quat_rotate([-rest[0], -rest[1], -rest[2], rest[3]], [0.0, 0.0, 1.0]);
            quat_rotate(quat_mul(rest, turns[usize::from(joint == 23)]), ahead)
        })
    };
    let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4);
    for look in looks(0.0, 0.0) {
        assert!(near(look, [0.0, 0.0, 1.0]), "{look:?}");
    }
    let left = 15f32.to_radians();
    for look in looks(15.0, 0.0) {
        assert!(near(look, [left.sin(), 0.0, left.cos()]), "{look:?}");
    }
    let up = 10f32.to_radians();
    for look in looks(0.0, 10.0) {
        assert!(near(look, [0.0, up.sin(), up.cos()]), "{look:?}");
    }
    // Past the limits: held at them.
    let (yaw, pitch) = (20f32.to_radians(), (-16f32).to_radians());
    for look in looks(40.0, -30.0) {
        let expected = [
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            yaw.cos() * pitch.cos(),
        ];
        assert!(near(look, expected), "{look:?}");
    }
    assert_eq!(gaze.clamp(40.0, -30.0).yaw_deg, 20.0);
    assert_eq!(gaze.clamp(-40.0, 30.0).pitch_deg, 16.0);
}

#[test]
fn garments_bake_rigidly_by_default_and_extract_soft_slots_when_opted_in() {
    let bundle = load();
    let mut recipe = CharacterRecipe::default();
    recipe
        .garment_textures
        .insert("top".to_owned(), "synth-tunic".to_owned());
    recipe
        .garment_textures
        .insert("cloak".to_owned(), "synth-cloak".to_owned());

    // Default: rigid-baked for ALL slots (including softCapable cloak)
    let mut rigid_char = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: false,
                compose_skin_size: None,
                headless: false,
                ..AssembleOptions::default()
            },
        )
        .unwrap();
    assert_eq!(rigid_char.garments.rigid.len(), 2);
    assert!(rigid_char.garments.soft.is_empty());
    assert!(!rigid_char.garments.waist_surface.is_empty());

    let rig = fit_rest(&mut rigid_char.body, &rigid_char.skinning, &t_pose()).unwrap();
    rig.repose_garments(&mut rigid_char.garments);
    let built = parahuman_core::build_character_glb(parahuman_core::CharacterGlbOptions {
        body: &rigid_char.body,
        skinning: &rigid_char.skinning,
        rig: &rig,
        surface: BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
        worn: &rigid_char.wardrobe,
        pieces: &bundle.wardrobe_pieces,
        piece_textures: false,
        face: None,
        eyes: Some(&rigid_char.eyes),
        iris_png: None,
        iris_nearest: true,
        garments: Some(&rigid_char.garments),
        garment_textures: Some(bundle.garment_textures()),
    });
    assert!(built.materials.iter().any(|m| m.name == "garment/tunic"));
    assert!(built.materials.iter().any(|m| m.name == "garment/cloak"));
    let glb = &built.bytes;
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let mat_names: Vec<&str> = doc["materials"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    assert!(
        mat_names.contains(&"garment/tunic"),
        "materials={mat_names:?}"
    );
    assert!(
        mat_names.contains(&"garment/cloak"),
        "materials={mat_names:?}"
    );

    // Opt-in: request cloak as a soft slot
    let mut soft_recipe = recipe.clone();
    soft_recipe.soft_slots = vec!["cloak".to_owned()];
    let mut soft_char = bundle
        .assemble(
            &soft_recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: false,
                compose_skin_size: None,
                headless: false,
                ..AssembleOptions::default()
            },
        )
        .unwrap();
    assert_eq!(soft_char.garments.rigid.len(), 1);
    assert_eq!(soft_char.garments.rigid[0].id, "tunic");
    assert_eq!(soft_char.garments.soft.len(), 1);
    let soft_cloak = &soft_char.garments.soft[0];
    assert_eq!(soft_cloak.id, "cloak");
    assert_eq!(soft_cloak.pin_weights.len(), 4);
    assert_eq!(soft_cloak.attachments.len(), 2);
    assert_eq!(soft_cloak.attachments[0].joint_id, "mixamorig:Spine2");

    let rig2 = fit_rest(&mut soft_char.body, &soft_char.skinning, &t_pose()).unwrap();
    rig2.repose_garments(&mut soft_char.garments);
    assert!(soft_char.garments.soft[0].attachments[0]
        .joint_offset
        .iter()
        .all(|v| v.is_finite()));
}

/// A `solvedSlots` garment stays in the body, which says what holds it and
/// what it may rest on; without one, nothing is written.
#[test]
fn a_solved_slot_stays_in_the_body_and_says_what_holds_it() {
    let bundle = load();
    let built = |solved: &[&str]| {
        let mut recipe = CharacterRecipe::default();
        for (slot, texture) in [("top", "synth-tunic"), ("cloak", "synth-cloak")] {
            recipe
                .garment_textures
                .insert(slot.to_owned(), texture.to_owned());
        }
        recipe.solved_slots = solved.iter().map(|&slot| slot.to_owned()).collect();
        let options = AssembleOptions {
            lod: Lod::Medium,
            build_expressions: false,
            compose_skin_size: None,
            ..AssembleOptions::default()
        };
        let mut made = bundle.assemble(&recipe, options).unwrap();
        assert_eq!(made.garments.rigid.len(), 2);
        let rig = fit_rest(&mut made.body, &made.skinning, &t_pose()).unwrap();
        rig.repose_garments(&mut made.garments);
        let glb = parahuman_core::build_character_glb(parahuman_core::CharacterGlbOptions {
            body: &made.body,
            skinning: &made.skinning,
            rig: &rig,
            surface: BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
            worn: &made.wardrobe,
            pieces: &bundle.wardrobe_pieces,
            piece_textures: false,
            face: None,
            eyes: Some(&made.eyes),
            iris_png: None,
            iris_nearest: true,
            garments: Some(&made.garments),
            garment_textures: Some(bundle.garment_textures()),
        })
        .bytes;
        let json = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let document: serde_json::Value = serde_json::from_slice(&glb[20..20 + json]).unwrap();
        let mut attributes = std::collections::BTreeMap::new();
        for mesh in document["meshes"].as_array().unwrap() {
            for primitive in mesh["primitives"].as_array().unwrap() {
                let material = primitive["material"].as_u64().unwrap() as usize;
                let name = document["materials"][material]["name"].as_str().unwrap();
                let has = |name: &str| primitive["attributes"].get(name).is_some();
                attributes.insert(name.to_owned(), (has("_HELD"), has("_OUTSIDE")));
            }
        }
        attributes
    };
    let marked = built(&["cloak"]);
    assert_eq!(marked["garment/cloak"], (true, true));
    assert_eq!(marked["garment/tunic"], (false, true));
    assert_eq!(marked["skin"], (false, true));
    assert_eq!(marked["eye/iris"], (false, false));
    assert!(built(&[]).values().all(|marks| *marks == (false, false)));
}

#[test]
fn unexpected_schemas_and_missing_optional_files_warn_instead_of_refusing() {
    let mut files = bundle_files();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(files.get("manifest.json").unwrap()).unwrap();
    manifest["schema"] = serde_json::json!("parahuman-data/99");
    files.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec(&manifest).unwrap(),
    );
    let mut bmap: serde_json::Value =
        serde_json::from_slice(files.get("bone-map.json").unwrap()).unwrap();
    bmap["schema"] = serde_json::json!("parahuman-bone-map/99");
    files.insert(
        "bone-map.json".to_owned(),
        serde_json::to_vec(&bmap).unwrap(),
    );
    files.remove("packs/garments.aspack");
    files.remove("faces/irises/synth-iris.png");

    let bundle = ParahumanBundle::load(|path| files.get(path).cloned())
        .expect("trusted bundle warns instead of refusing on schema/missing optional files");
    assert!(
        bundle
            .warnings
            .iter()
            .any(|w| w.contains("manifest.json") && w.contains("parahuman-data/99")),
        "warnings={:?}",
        bundle.warnings
    );
    assert!(
        bundle
            .warnings
            .iter()
            .any(|w| w.contains("bone-map.json") && w.contains("parahuman-bone-map/99")),
        "warnings={:?}",
        bundle.warnings
    );
    assert!(
        bundle
            .warnings
            .iter()
            .any(|w| w.contains("garmentsPack") && w.contains("missing")),
        "warnings={:?}",
        bundle.warnings
    );
    assert!(
        bundle
            .warnings
            .iter()
            .any(|w| w.contains("synth-iris") && w.contains("missing")),
        "warnings={:?}",
        bundle.warnings
    );
}

#[test]
fn belt_waist_cinch_keeps_bottom_inside_top_and_both_outside_skin() {
    use parahuman_core::garments::{
        tuck_garment_waist_under_belt, FittedGarment, FittedGarments, BELT_CINCH_BOTTOM_INSET_M,
    };
    use parahuman_core::wardrobe::{fit_wardrobe, BodyRest, WardrobePiece};
    use parahuman_core::WardrobeFitSpec;

    let bundle = load();
    let assembled = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let hips = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:Hips")
        .map(|i| assembled.skinning.joint_rest_positions[i])
        .unwrap();
    let height = assembled.landmarks.bounds_max[1] - assembled.landmarks.bounds_min[1];
    let hs = height / 1.68;

    // Build a hollow cylindrical belt piece matching real belt proportions.
    let segs = 24usize;
    let mut belt_pos = Vec::new();
    let mut belt_uv = Vec::new();
    for &rad in &[0.90f32, 1.0f32] {
        for &y in &[-0.08f32, 0.08f32] {
            for s in 0..segs {
                let a = (s as f32 / segs as f32) * std::f32::consts::TAU;
                belt_pos.push([0.5 * rad * a.cos(), y, 0.38 * rad * a.sin()]);
                belt_uv.push([s as f32 / segs as f32, y + 0.5]);
            }
        }
    }
    let belt_piece = WardrobePiece {
        id: "synth-belt".to_owned(),
        slot: "belt".to_owned(),
        fit: WardrobeFitSpec {
            scale_mult: Some([1.04, 1.08, 1.06]),
            ..Default::default()
        },
        mirror: false,
        attach: None,
        tintable: false,
        default_tint: None,
        positions: belt_pos,
        uvs: belt_uv,
        indices: vec![0, 1, 2],
        material: bundle.wardrobe_pieces[0].material.clone(),
    };

    // Fit belt over bare skin (verifying skin clearance floor) and cinch a top + bottom ring.
    let worn = fit_wardrobe(
        &BodyRest {
            skin: &assembled.body.positions,
            joint_ids: &assembled.skinning.joint_ids,
            joint_rest: &assembled.skinning.joint_rest_positions,
            height,
            landmarks: Some(&assembled.landmarks),
            hair_color_hex: None,
            beard_color_hex: None,
            wardrobe_tints: None,
            build_expressions: false,
            waist_surface: None,
            waist_center_y: None,
        },
        &[belt_piece],
        &[0],
    );
    let belt = worn.belt_fit.expect("belt produces BeltFitInfo");

    // Measure bare skin max radius in the belt band.
    let mut skin_max_r = 0.0f32;
    for p in assembled.body.positions.as_chunks::<3>().0 {
        if p[1] >= belt.y_min && p[1] <= belt.y_max {
            skin_max_r = skin_max_r.max((p[0] - belt.center_x).hypot(p[2] - belt.center_z));
        }
    }

    // Create oversized top & bottom cylinder rings in the belt band so both must cinch.
    let make_ring = |slot: &str, r: f32| -> FittedGarment {
        let mut positions = Vec::new();
        for &dy in &[-0.025f32, 0.0, 0.025] {
            for s in 0..16 {
                let a = (s as f32 / 16.0) * std::f32::consts::TAU;
                positions.extend_from_slice(&[
                    belt.center_x + r * a.cos(),
                    hips[1] + dy,
                    belt.center_z + r * a.sin(),
                ]);
            }
        }
        let nv = positions.len() / 3;
        FittedGarment {
            id: slot.to_owned(),
            garment: slot.to_owned(),
            slot: slot.to_owned(),
            texture_id: None,
            texture_file: None,
            nearest: false,
            color_srgb: [255, 255, 255],
            tint_srgb: None,
            positions,
            normals: vec![0.0; nv * 3],
            uvs: vec![0.0; nv * 2],
            indices: vec![0, 1, 2],
            joints_4: vec![[0, 0, 0, 0]; nv],
            weights_4: vec![[1.0, 0.0, 0.0, 0.0]; nv],
            flags: vec![0; nv],
            soft_capable: false,
            held: None,
        }
    };
    let mut garments = FittedGarments {
        rigid: vec![make_ring("bottom", 0.24), make_ring("top", 0.25)],
        soft: Vec::new(),
        waist_surface: Vec::new(),
    };
    tuck_garment_waist_under_belt(&mut garments, &belt, height);

    let bottom = &garments.rigid[0];
    let top = &garments.rigid[1];
    for (pb, pt) in bottom
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .zip(top.positions.as_chunks::<3>().0.iter())
    {
        if pb[1] >= belt.y_min && pb[1] <= belt.y_max {
            let rb = (pb[0] - belt.center_x).hypot(pb[2] - belt.center_z);
            let rt = (pt[0] - belt.center_x).hypot(pt[2] - belt.center_z);
            assert!(
                rb + BELT_CINCH_BOTTOM_INSET_M * hs * 0.5 < rt,
                "bottom vertex (r={rb:.4}) must stay strictly inside top surface (r={rt:.4}) in belt band"
            );
            assert!(
                rb > skin_max_r,
                "bottom vertex (r={rb:.4}) must stay outside bare skin (r={skin_max_r:.4})"
            );
            assert!(
                rt > skin_max_r,
                "top vertex (r={rt:.4}) must stay outside bare skin (r={skin_max_r:.4})"
            );
        }
    }
}

#[test]
fn cloak_clears_armor_envelope_and_restricts_rigid_weights_to_torso() {
    use parahuman_core::aspack::{GarmentLodMesh, GarmentTemplate, GarmentsPack};
    use parahuman_core::garments::{fit_garments, FLAG_OUTER_SHELL};
    use std::collections::BTreeMap;

    let bundle = load();
    let assembled = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let skin = &assembled.body.positions;
    let torso_y = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:Spine2")
        .map(|i| assembled.skinning.joint_rest_positions[i][1])
        .unwrap();
    let s0 = 1usize; // bound torso skin vertex
    let sx = skin[s0 * 3];
    let sy = skin[s0 * 3 + 1];
    let sz = skin[s0 * 3 + 2];

    let make_cyl = |rad: f32, rows: &[f32], joint: u8| -> GarmentLodMesh {
        let segs = 16usize;
        let mut offset = Vec::new();
        let mut uv = Vec::new();
        let mut src_v = Vec::new();
        let mut src_w = Vec::new();
        let mut joints = Vec::new();
        let mut weights = Vec::new();
        let mut flags = Vec::new();
        for (ri, &y) in rows.iter().enumerate() {
            for s in 0..segs {
                let a = (s as f32 / segs as f32) * std::f32::consts::TAU;
                let px = rad * a.cos();
                let pz = rad * a.sin();
                offset.extend_from_slice(&[px - sx, y - sy, pz - sz]);
                uv.extend_from_slice(&[s as f32 / segs as f32, ri as f32 / rows.len() as f32]);
                src_v.push(s0 as u16);
                src_w.push(1.0);
                // Put arm joint weight on cloak to verify restrict_to_torso_joints strips it.
                joints.extend_from_slice(&[joint, 3, 0, 0]);
                weights.extend_from_slice(&[0.6, 0.4, 0.0, 0.0]);
                flags.push(FLAG_OUTER_SHELL);
            }
        }
        // Full outward-wound cylinder triangulation so smooth normals and
        // mesh-graph adjacency reflect real garment shells.
        let mut tri = Vec::new();
        for ri in 0..rows.len().saturating_sub(1) {
            for s in 0..segs {
                let s_next = (s + 1) % segs;
                let a = (ri * segs + s) as u16;
                let b = (ri * segs + s_next) as u16;
                let c = ((ri + 1) * segs + s) as u16;
                let d = ((ri + 1) * segs + s_next) as u16;
                tri.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        let nv = segs * rows.len();
        GarmentLodMesh {
            verts: nv,
            triangles: tri.len() / 3,
            outer_verts: nv,
            uv,
            uv_v1: None,
            tri,
            src_v,
            src_w,
            offset,
            joints,
            weights,
            flags,
            pin_weights: None,
            pin_joints: None,
        }
    };

    // Armor covers the middle torso at r = 0.22 m; cloak spans beyond the armor
    // top and bottom (collar & lower skirt boundary) starting at r = 0.16 m with
    // non-torso arm weight (LeftArm).
    let arm_joint = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:LeftArm")
        .unwrap() as u8;
    let armor_rows = [torso_y - 0.12, torso_y, torso_y + 0.12];
    let cloak_rows = [
        torso_y - 0.24,
        torso_y - 0.12,
        torso_y,
        torso_y + 0.12,
        torso_y + 0.20,
    ];
    let armor_mesh = make_cyl(0.22, &armor_rows, 3);
    let cloak_mesh = make_cyl(0.16, &cloak_rows, arm_joint);

    let mut garments_map = BTreeMap::new();
    garments_map.insert(
        "cuirass".to_owned(),
        GarmentTemplate {
            id: "cuirass".to_owned(),
            garment: "cuirass".to_owned(),
            slot: "armor".to_owned(),
            variant: "default".to_owned(),
            sleeve: String::new(),
            hem: String::new(),
            uv_layout: "v1".to_owned(),
            skin_clearance: true,
            solidified: true,
            soft_capable: false,
            low: armor_mesh.clone(),
            medium: armor_mesh,
        },
    );
    garments_map.insert(
        "cloak".to_owned(),
        GarmentTemplate {
            id: "cloak".to_owned(),
            garment: "cloak".to_owned(),
            slot: "cloak".to_owned(),
            variant: "long".to_owned(),
            sleeve: String::new(),
            hem: String::new(),
            uv_layout: "v1".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: true,
            low: cloak_mesh.clone(),
            medium: cloak_mesh,
        },
    );
    let pack = GarmentsPack {
        bind_k: 1,
        garments: garments_map,
    };

    let mut cloak_only_recipe = CharacterRecipe::default();
    cloak_only_recipe
        .params
        .insert("outfit.cloak".to_owned(), serde_json::json!("long"));
    let baseline = fit_garments(
        &pack,
        &bundle.garments,
        &bundle.mesh,
        skin,
        &assembled.skinning,
        &cloak_only_recipe,
        Lod::Medium,
        &[],
    );
    let base_cloak = baseline.rigid.iter().find(|g| g.slot == "cloak").unwrap();

    let mut recipe = cloak_only_recipe;
    recipe
        .params
        .insert("outfit.armor".to_owned(), serde_json::json!("plate"));

    let fitted = fit_garments(
        &pack,
        &bundle.garments,
        &bundle.mesh,
        skin,
        &assembled.skinning,
        &recipe,
        Lod::Medium,
        &[],
    );
    let armor = fitted.rigid.iter().find(|g| g.slot == "armor").unwrap();
    let cloak = fitted.rigid.iter().find(|g| g.slot == "cloak").unwrap();

    // Every rigid cloak vertex must be bound strictly to torso joints.
    let torso_names = [
        "mixamorig:Hips",
        "mixamorig:Spine",
        "mixamorig:Spine1",
        "mixamorig:Spine2",
        "mixamorig:Neck",
    ];
    for (js, ws) in cloak.joints_4.iter().zip(cloak.weights_4.iter()) {
        for k in 0..4 {
            if ws[k] > 0.0 {
                let name = &assembled.skinning.joint_ids[usize::from(js[k])];
                assert!(
                    torso_names.contains(&name.as_str()),
                    "rigid cloak retained non-torso joint {name} with weight {}",
                    ws[k]
                );
            }
        }
    }

    // Every cloak vertex in the armor height band must sit strictly outside the armor radius.
    let armor_max_r = armor
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p[0].hypot(p[2]))
        .fold(0.0f32, f32::max);
    for p in cloak.positions.as_chunks::<3>().0 {
        if p[1] >= torso_y - 0.125 && p[1] <= torso_y + 0.125 {
            let r = p[0].hypot(p[2]);
            assert!(
                r > armor_max_r + 0.010,
                "cloak vertex at y={:.3} (r={r:.4}) did not clear armor (max_r={armor_max_r:.4})",
                p[1]
            );
        }
    }

    // Smooth clearance across the collar/hem transition must not rip or stretch
    // any triangle edge abruptly relative to its unpushed fitted length.
    let edge_len = |pos: &[f32], a: u32, b: u32| -> f32 {
        let oa = a as usize * 3;
        let ob = b as usize * 3;
        let dx = pos[oa] - pos[ob];
        let dy = pos[oa + 1] - pos[ob + 1];
        let dz = pos[oa + 2] - pos[ob + 2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let mut max_ratio = 0.0f32;
    for tri in cloak.indices.as_chunks::<3>().0 {
        for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let l0 = edge_len(&base_cloak.positions, a, b);
            let l1 = edge_len(&cloak.positions, a, b);
            if l0 > 1e-4 {
                max_ratio = max_ratio.max(l1 / l0);
            }
        }
    }
    assert!(
        max_ratio < 1.55,
        "cloak clearance stretched an edge by {max_ratio:.3}x across the armor boundary"
    );
}

fn minimal_unit_box_glb(base_color: [f32; 4]) -> Vec<u8> {
    let positions: [[f32; 3]; 8] = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let uvs: [[f32; 2]; 8] = [[0.0, 0.0]; 8];
    let indices: [u16; 12] = [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6];

    let mut bin = Vec::new();
    for p in &positions {
        for c in p {
            bin.extend(c.to_le_bytes());
        }
    }
    let uv_off = bin.len();
    for u in &uvs {
        for c in u {
            bin.extend(c.to_le_bytes());
        }
    }
    let idx_off = bin.len();
    for i in &indices {
        bin.extend(i.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [{
            "name": "mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": base_color,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": uv_off },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": idx_off - uv_off },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": indices.len() * 2 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC2" },
            { "bufferView": 2, "componentType": 5123, "count": 12, "type": "SCALAR" }
        ],
        "buffers": [{ "byteLength": bin.len() }]
    });
    let mut text = serde_json::to_vec(&doc).unwrap();
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend(b"glTF");
    glb.extend(2u32.to_le_bytes());
    glb.extend((total as u32).to_le_bytes());
    glb.extend((text.len() as u32).to_le_bytes());
    glb.extend(b"JSON");
    glb.extend(text);
    glb.extend((bin.len() as u32).to_le_bytes());
    glb.extend(b"BIN\0");
    glb.extend(bin);
    glb
}

fn minimal_rgba_png(rgba: [u8; 4]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut enc = png::Encoder::new(&mut buf, 2, 2);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().unwrap();
    let mut px = Vec::with_capacity(16);
    for _ in 0..4 {
        px.extend_from_slice(&rgba);
    }
    w.write_image_data(&px).unwrap();
    drop(w);
    buf
}

#[test]
fn overlay_extends_and_overrides_wardrobe_garments_and_faces() {
    use parahuman_core::HairPolicy;
    use std::collections::BTreeMap;

    let mut bundle = load();
    let base_piece_count = bundle.wardrobe_pieces.len();
    let base_helmet_id = bundle.wardrobe.by_slot("helmet")[0].id.clone();

    let mut ov_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    ov_files.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-overlay/1",
            "wardrobeIndex": "wardrobe/index.json",
            "garmentsIndex": "garments/index.json",
            "facesIndex": "faces/index.json"
        }))
        .unwrap(),
    );
    ov_files.insert(
        "wardrobe/index.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-wardrobe-index/1",
            "pieces": [
                {
                    "id": base_helmet_id,
                    "slot": "helmet",
                    "label": "Overridden Circlet",
                    "file": "helmet/circlet.glb",
                    "meta": "helmet/circlet.json",
                    "mirror": false,
                    "tris": 4
                },
                {
                    "id": "frontier-holster",
                    "slot": "holster",
                    "label": "Frontier Holster",
                    "file": "holster/frontier-holster.glb",
                    "meta": "holster/frontier-holster.json",
                    "mirror": false,
                    "tris": 4
                }
            ]
        }))
        .unwrap(),
    );
    ov_files.insert(
        "wardrobe/helmet/circlet.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "attach": { "hairPolicy": "keep" }
        }))
        .unwrap(),
    );
    ov_files.insert(
        "wardrobe/helmet/circlet.glb".to_owned(),
        minimal_unit_box_glb([0.9, 0.7, 0.1, 1.0]),
    );
    ov_files.insert(
        "wardrobe/holster/frontier-holster.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "attach": {
                "mode": "bone-box",
                "bone": "hips",
                "boxMinM": [-0.24, -0.22, -0.08],
                "boxMaxM": [-0.12, -0.02, 0.08]
            }
        }))
        .unwrap(),
    );
    ov_files.insert(
        "wardrobe/holster/frontier-holster.glb".to_owned(),
        minimal_unit_box_glb([0.35, 0.2, 0.1, 1.0]),
    );
    ov_files.insert(
        "garments/index.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-garments-index/1",
            "textures": [
                {
                    "id": "1840s-frock-coat",
                    "garment": "coat",
                    "slot": "cloak",
                    "label": "1840s Frock Coat",
                    "file": "coat/1840s-frock-coat.png"
                }
            ]
        }))
        .unwrap(),
    );
    let coat_png = minimal_rgba_png([40, 50, 65, 255]);
    ov_files.insert(
        "garments/coat/1840s-frock-coat.png".to_owned(),
        coat_png.clone(),
    );
    ov_files.insert(
        "faces/index.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-faces-index/1",
            "layers": [
                {
                    "id": "scar-frontier",
                    "slot": "complexion",
                    "label": "Frontier Complexion",
                    "file": "complexion/scar-frontier.png",
                    "blendMode": "normal"
                }
            ]
        }))
        .unwrap(),
    );
    ov_files.insert(
        "faces/complexion/scar-frontier.png".to_owned(),
        minimal_rgba_png([200, 150, 120, 255]),
    );

    bundle
        .extend_with_overlay(|rel| ov_files.get(rel).cloned())
        .expect("merge first overlay");

    // Existing helmet was replaced in-place; new custom holster was appended.
    assert_eq!(bundle.wardrobe_pieces.len(), base_piece_count + 1);
    assert_eq!(bundle.wardrobe.pieces.len(), bundle.wardrobe_pieces.len());
    let helmet_idx = bundle
        .wardrobe
        .pieces
        .iter()
        .position(|p| p.slot == "helmet" && p.id == base_helmet_id)
        .unwrap();
    assert_eq!(
        bundle.wardrobe_pieces[helmet_idx]
            .attach
            .as_ref()
            .and_then(|a| a.hair_policy),
        Some(HairPolicy::Keep)
    );
    assert!(
        (bundle.wardrobe_pieces[helmet_idx].material.base_color[0] - 0.9).abs() < 1e-4,
        "overlay should replace existing piece GLB"
    );
    assert!(bundle
        .wardrobe
        .find("holster", "frontier-holster")
        .is_some());
    assert_eq!(
        bundle.garment_texture_bytes("coat/1840s-frock-coat.png"),
        Some(coat_png.as_slice())
    );
    assert!(bundle.faces.find("complexion", "scar-frontier").is_some());

    // Prime face layer cache, then apply a second overlay overriding the same face PNG.
    let mut recipe = CharacterRecipe::default();
    recipe.face_layers.complexion = "scar-frontier".to_owned();
    let tex1 = bundle.compose_skin(&recipe, 16).unwrap();

    let mut ov2: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    // Minimal manifest omitting `facesIndex` must still fall back to `faces/index.json`.
    ov2.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-overlay/1"
        }))
        .unwrap(),
    );
    ov2.insert(
        "faces/index.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-faces-index/1",
            "layers": [
                {
                    "id": "scar-frontier",
                    "slot": "complexion",
                    "label": "Later Overlay Complexion",
                    "file": "complexion/scar-frontier.png",
                    "blendMode": "normal"
                }
            ]
        }))
        .unwrap(),
    );
    ov2.insert(
        "faces/complexion/scar-frontier.png".to_owned(),
        minimal_rgba_png([50, 180, 90, 255]),
    );
    bundle
        .extend_with_overlay(|rel| ov2.get(rel).cloned())
        .expect("merge second overlay");
    let tex2 = bundle.compose_skin(&recipe, 16).unwrap();
    assert_ne!(
        tex1.rgba, tex2.rgba,
        "later overlay overriding face PNG must invalidate decoded cache"
    );
}

#[test]
fn skull_measured_hair_stays_seated_across_small_and_large_heads() {
    use parahuman_core::wardrobe::{fit_wardrobe, measure_skull_bounds, BodyRest, PieceMaterial};

    let build_skull_skin = |head_y: f32, r_x: f32, r_y: f32, r_z: f32| -> Vec<f32> {
        let mut pts = Vec::new();
        for lat in 0..=16 {
            let phi = -std::f32::consts::FRAC_PI_2 + (lat as f32 / 16.0) * std::f32::consts::PI;
            let (sp, cp) = phi.sin_cos();
            for lon in 0..24 {
                let theta = (lon as f32 / 24.0) * std::f32::consts::TAU;
                let (st, ct) = theta.sin_cos();
                pts.push(r_x * cp * ct);
                pts.push(head_y + r_y * sp);
                pts.push(r_z * cp * st);
            }
        }
        pts
    };

    let hair_piece = WardrobePiece {
        slot: "hair".to_owned(),
        id: "wig".to_owned(),
        fit: WardrobeFitSpec {
            scale_mult: Some([1.0, 1.0, 1.0]),
            ..Default::default()
        },
        mirror: false,
        attach: None,
        tintable: false,
        default_tint: None,
        positions: vec![
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        uvs: vec![[0.0, 0.0]; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        material: PieceMaterial {
            base_color: [0.3, 0.2, 0.1, 1.0],
            metallic: 0.0,
            roughness: 0.8,
            double_sided: false,
            texture: None,
        },
    };
    let joint_ids = vec!["mixamorig:Hips".to_owned(), "mixamorig:Head".to_owned()];

    // Small head (low proportions / 0.86x head) vs large head (1.14x head)
    for (label, head_y, rx, ry, rz) in [
        ("small", 1.50f32, 0.072f32, 0.095f32, 0.082f32),
        ("large", 1.56f32, 0.098f32, 0.130f32, 0.112f32),
    ] {
        let skin = build_skull_skin(head_y, rx, ry, rz);
        let joint_rest = vec![[0.0, 0.92, 0.0], [0.0, head_y - 0.05, 0.0]];
        let body = BodyRest {
            skin: &skin,
            joint_ids: &joint_ids,
            joint_rest: &joint_rest,
            height: 1.68,
            landmarks: None,
            hair_color_hex: None,
            beard_color_hex: None,
            wardrobe_tints: None,
            build_expressions: false,
            waist_surface: None,
            waist_center_y: None,
        };
        let sk = measure_skull_bounds(&body, joint_rest[1], 1.0);
        let worn = fit_wardrobe(&body, std::slice::from_ref(&hair_piece), &[0]);
        assert_eq!(worn.parts.len(), 1);
        let hair_max_y = worn.parts[0]
            .positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        let delta = hair_max_y - sk.crown_y;
        assert!(
            (-0.008..=0.014).contains(&delta),
            "{label} head: hair top ({hair_max_y:.4}) drifted {delta:+.4} m from crown_y ({:.4})",
            sk.crown_y
        );
    }
}

#[test]
fn hat_tuck_crown_keeps_hair_and_compresses_crown_only() {
    use parahuman_core::catalogs::{HairPolicy, WardrobeAttachSpec};
    use parahuman_core::wardrobe::{fit_wardrobe, measure_skull_bounds, BodyRest, PieceMaterial};

    let mut skin = Vec::new();
    for lat in 0..=16 {
        let phi = -std::f32::consts::FRAC_PI_2 + (lat as f32 / 16.0) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for lon in 0..24 {
            let theta = (lon as f32 / 24.0) * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            skin.extend([0.085 * cp * ct, 1.56 + 0.113 * sp, 0.095 * cp * st]);
        }
    }
    let joint_ids = vec!["mixamorig:Hips".to_owned(), "mixamorig:Head".to_owned()];
    let joint_rest = vec![[0.0, 0.92, 0.0], [0.0, 1.48, 0.0]];
    let body = BodyRest {
        skin: &skin,
        joint_ids: &joint_ids,
        joint_rest: &joint_rest,
        height: 1.68,
        landmarks: None,
        hair_color_hex: None,
        beard_color_hex: None,
        wardrobe_tints: None,
        build_expressions: false,
        waist_surface: None,
        waist_center_y: None,
    };

    // Hair spanning ear/neck (-0.5) up to crown (+0.5)
    let mut hair_pos = Vec::new();
    let mut hair_idx = Vec::new();
    for row in 0..=8 {
        let y = -0.5 + (row as f32 / 8.0);
        for s in 0..8 {
            let a = (s as f32 / 8.0) * std::f32::consts::TAU;
            hair_pos.push([0.5 * a.cos(), y, 0.5 * a.sin()]);
        }
    }
    for row in 0..8u32 {
        for s in 0..8u32 {
            let a = row * 8 + s;
            let b = row * 8 + (s + 1) % 8;
            let c = (row + 1) * 8 + s;
            hair_idx.extend([a, b, c]);
        }
    }
    let mat = PieceMaterial {
        base_color: [0.4, 0.25, 0.15, 1.0],
        metallic: 0.0,
        roughness: 0.8,
        double_sided: false,
        texture: None,
    };
    let hair_piece = WardrobePiece {
        slot: "hair".to_owned(),
        id: "bob".to_owned(),
        fit: WardrobeFitSpec {
            scale_mult: Some([1.0, 1.0, 1.0]),
            ..Default::default()
        },
        mirror: false,
        attach: None,
        tintable: false,
        default_tint: None,
        positions: hair_pos.clone(),
        uvs: vec![[0.0, 0.0]; hair_pos.len()],
        indices: hair_idx.clone(),
        material: mat.clone(),
    };
    let hat_piece = WardrobePiece {
        slot: "hat".to_owned(),
        id: "slouch-felt".to_owned(),
        fit: Default::default(),
        mirror: false,
        attach: None, // Uses built-in `hat` preset (`hair_policy: TuckCrown`)
        tintable: false,
        default_tint: None,
        positions: vec![[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.0, 0.5, 0.5]],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        material: mat.clone(),
    };
    let helmet_keep = WardrobePiece {
        slot: "helmet".to_owned(),
        id: "open-circlet".to_owned(),
        fit: Default::default(),
        mirror: false,
        attach: Some(WardrobeAttachSpec {
            hair_policy: Some(HairPolicy::Keep),
            ..Default::default()
        }),
        tintable: false,
        default_tint: None,
        positions: vec![[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.0, 0.5, 0.5]],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        material: mat,
    };

    let pieces = [hair_piece, hat_piece, helmet_keep];
    let bare = fit_wardrobe(&body, &pieces, &[0]);
    let with_hat = fit_wardrobe(&body, &pieces, &[0, 1]);
    assert_eq!(
        with_hat.parts.len(),
        2,
        "hat with tuck-crown must keep hair"
    );

    let sk = measure_skull_bounds(&body, joint_rest[1], 1.0);
    let y_start = sk.skull_origin[1] + 0.095 * sk.skull_scale;
    let bare_pos = bare.parts[0].positions.as_chunks::<3>().0;
    let tuck_pos = with_hat.parts[0].positions.as_chunks::<3>().0;
    let mut checked_below = 0usize;
    let mut checked_above = 0usize;
    for (p0, p1) in bare_pos.iter().zip(tuck_pos.iter()) {
        if p0[1] <= y_start {
            assert_eq!(
                p0, p1,
                "ear/neck vertex below y_start must remain untouched"
            );
            checked_below += 1;
        } else if p0[1] > y_start + 0.05 * sk.skull_scale {
            let r0 = (p0[0] - sk.skull_origin[0]).hypot(p0[2] - sk.skull_origin[2]);
            let r1 = (p1[0] - sk.skull_origin[0]).hypot(p1[2] - sk.skull_origin[2]);
            assert!(
                r1 < r0 * 0.85,
                "crown vertex should tuck radially inward (r0={r0:.4}, r1={r1:.4})"
            );
            assert!(p1[1] < p0[1], "crown vertex should drop slightly in Y");
            checked_above += 1;
        }
    }
    assert!(checked_below > 0 && checked_above > 0);

    // Helmet explicitly overriding hairPolicy="keep" leaves hair intact and unmodified.
    let with_circlet = fit_wardrobe(&body, &pieces, &[0, 2]);
    assert_eq!(with_circlet.parts.len(), 2);
    assert_eq!(with_circlet.parts[0].positions, bare.parts[0].positions);
}

#[test]
fn custom_product_slot_mounts_and_skins_via_declarative_attach() {
    use parahuman_core::catalogs::WardrobeAttachSpec;
    use parahuman_core::wardrobe::{fit_wardrobe, BodyRest, PieceMaterial};

    let bundle = load();
    let assembled = bundle
        .assemble(&CharacterRecipe::default(), AssembleOptions::default())
        .unwrap();
    let height = assembled.landmarks.bounds_max[1] - assembled.landmarks.bounds_min[1];
    let body = BodyRest {
        skin: &assembled.body.positions,
        joint_ids: &assembled.skinning.joint_ids,
        joint_rest: &assembled.skinning.joint_rest_positions,
        height,
        landmarks: Some(&assembled.landmarks),
        hair_color_hex: None,
        beard_color_hex: None,
        wardrobe_tints: None,
        build_expressions: false,
        waist_surface: None,
        waist_center_y: None,
    };

    let mat = PieceMaterial {
        base_color: [0.35, 0.22, 0.12, 1.0],
        metallic: 0.0,
        roughness: 0.8,
        double_sided: false,
        texture: None,
    };
    let holster = WardrobePiece {
        slot: "holster".to_owned(),
        id: "frontier-holster".to_owned(),
        fit: Default::default(),
        mirror: false,
        attach: Some(WardrobeAttachSpec {
            mode: Some("bone-box".to_owned()),
            bone: Some("hips".to_owned()),
            box_min_m: Some([-0.24, -0.22, -0.08]),
            box_max_m: Some([-0.12, -0.02, 0.08]),
            hides_slots: vec!["satchel".to_owned()],
            ..Default::default()
        }),
        tintable: false,
        default_tint: None,
        positions: vec![[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.0, 0.5, 0.5]],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        material: mat.clone(),
    };
    let satchel = WardrobePiece {
        slot: "satchel".to_owned(),
        id: "canvas-satchel".to_owned(),
        fit: Default::default(),
        mirror: false,
        attach: None, // Uses built-in `satchel` preset
        tintable: false,
        default_tint: None,
        positions: vec![[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.0, 0.5, 0.5]],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        material: mat.clone(),
    };
    let armbands = WardrobePiece {
        slot: "armband".to_owned(),
        id: "brass-band".to_owned(),
        fit: Default::default(),
        mirror: true,
        attach: Some(WardrobeAttachSpec {
            bone: Some("upperarm.L".to_owned()),
            box_min_m: Some([-0.06, -0.05, -0.06]),
            box_max_m: Some([0.06, 0.05, 0.06]),
            ..Default::default()
        }),
        tintable: false,
        default_tint: None,
        positions: vec![[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.0, 0.5, 0.5]],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        material: mat,
    };

    let pieces = [holster, satchel, armbands];
    let worn = fit_wardrobe(&body, &pieces, &[0, 1, 2]);
    // holster hides satchel, armbands mirrors into Left + Right -> 3 parts total.
    assert_eq!(worn.parts.len(), 3);
    assert!(worn.parts.iter().all(|p| pieces[p.piece].slot != "satchel"));

    let hips_j = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:Hips")
        .unwrap() as u16;
    let larm_j = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:LeftArm")
        .unwrap() as u16;
    let rarm_j = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:RightArm")
        .unwrap() as u16;

    let holster_part = &worn.parts[0];
    assert!(holster_part.positions.iter().all(|v| v.is_finite()));
    assert!(holster_part.joints_4.iter().all(|j| j[0] == hips_j));
    assert!(holster_part
        .weights_4
        .iter()
        .all(|w| (w[0] - 1.0).abs() < 1e-5));

    assert_eq!(worn.parts[1].side, Some(Side::Left));
    assert!(worn.parts[1].joints_4.iter().all(|j| j[0] == larm_j));
    assert_eq!(worn.parts[2].side, Some(Side::Right));
    assert!(worn.parts[2].joints_4.iter().all(|j| j[0] == rarm_j));
}

#[test]
fn folded_collar_and_coat_waistcoat_apron_garments_resolve_and_refit() {
    use parahuman_core::aspack::{GarmentLodMesh, GarmentTemplate, GarmentsPack};
    use parahuman_core::catalogs::{GarmentTextureEntry, GarmentsIndex};
    use parahuman_core::garments::{fit_garments, tuck_garment_waist_under_belt};
    use parahuman_core::wardrobe::BeltFitInfo;
    use std::collections::BTreeMap;

    let bundle = load();
    let assembled = bundle
        .assemble(&CharacterRecipe::default(), AssembleOptions::default())
        .unwrap();
    let larm_j = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:LeftArm")
        .unwrap() as u8;
    let spine2_j = assembled
        .skinning
        .joint_ids
        .iter()
        .position(|id| id == "mixamorig:Spine2")
        .unwrap() as u8;

    let make_lod = |joint: u8| GarmentLodMesh {
        verts: 3,
        triangles: 1,
        outer_verts: 3,
        tri: vec![0, 1, 2],
        uv: vec![0.0, 0.0, 1.0, 0.0, 0.5, 1.0],
        uv_v1: None,
        src_v: vec![0; 12],
        src_w: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        offset: vec![0.0, 0.95, 0.14, 0.12, 0.95, 0.14, 0.06, 1.15, 0.14],
        joints: vec![joint, 0, 0, 0, joint, 0, 0, 0, spine2_j, 0, 0, 0],
        weights: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        flags: vec![0; 3],
        pin_weights: None,
        pin_joints: None,
    };
    let make_tpl = |id: &str, garment: &str, slot: &str, variant: &str, j: u8| GarmentTemplate {
        id: id.to_owned(),
        garment: garment.to_owned(),
        slot: slot.to_owned(),
        variant: variant.to_owned(),
        sleeve: String::new(),
        hem: String::new(),
        uv_layout: "v1".to_owned(),
        skin_clearance: false,
        solidified: false,
        soft_capable: false,
        low: make_lod(j),
        medium: make_lod(j),
    };

    let mut map = BTreeMap::new();
    for (id, g, s, v, j) in [
        ("tunic:folded", "tunic", "top", "folded", spine2_j),
        ("shirt:folded", "shirt", "top", "folded", spine2_j),
        ("cloak:poncho", "poncho", "cloak", "poncho", larm_j),
        ("cloak:coat", "coat", "cloak", "coat", larm_j),
        ("cloak:waistcoat", "waistcoat", "cloak", "waistcoat", larm_j),
        ("cloak:apron", "apron", "cloak", "apron", larm_j),
    ] {
        map.insert(id.to_owned(), make_tpl(id, g, s, v, j));
    }
    let pack = GarmentsPack {
        bind_k: 4,
        garments: map,
    };
    let catalog = GarmentsIndex {
        schema: "parahuman-garments-index/1".to_owned(),
        textures: vec![
            GarmentTextureEntry {
                id: "frock-coat-wool".to_owned(),
                garment: "coat".to_owned(),
                slot: "cloak".to_owned(),
                label: None,
                file: "coat/frock.png".to_owned(),
                pixelated: false,
                tags: vec![],
                shell: None,
                sleeve: None,
                uv_layout: None,
                uv_bounds: None,
                tintable: false,
                default_tint: None,
            },
            GarmentTextureEntry {
                id: "frontier-serape-poncho".to_owned(),
                garment: "poncho".to_owned(),
                slot: "cloak".to_owned(),
                label: None,
                file: "poncho/serape.png".to_owned(),
                pixelated: false,
                tags: vec![],
                shell: None,
                sleeve: None,
                uv_layout: None,
                uv_bounds: None,
                tintable: false,
                default_tint: None,
            },
        ],
    };

    for (top, cloak_style, expect_top_id, expect_cloak_id, keeps_arm) in [
        ("shirt", "poncho", "shirt:folded", "cloak:poncho", true),
        ("shirt", "coat", "shirt:folded", "cloak:coat", true),
        (
            "tunic",
            "waistcoat",
            "tunic:folded",
            "cloak:waistcoat",
            true,
        ),
        ("shirt", "apron", "shirt:folded", "cloak:apron", false),
    ] {
        let mut r = CharacterRecipe::default();
        r.params.insert("outfit.top".to_owned(), top.into());
        r.params
            .insert("outfit.neckline".to_owned(), "folded".into());
        r.params
            .insert("outfit.cloak".to_owned(), cloak_style.into());
        let mut fitted = fit_garments(
            &pack,
            &catalog,
            &bundle.mesh,
            &assembled.body.positions,
            &assembled.skinning,
            &r,
            Lod::Medium,
            &[],
        );
        assert!(fitted.rigid.iter().any(|g| g.id == expect_top_id));
        let cloak = fitted
            .rigid
            .iter()
            .find(|g| g.id == expect_cloak_id)
            .expect("cloak resolved");
        let has_arm = cloak.joints_4.iter().any(|js| js[0] == u16::from(larm_j));
        assert_eq!(
            has_arm, keeps_arm,
            "{expect_cloak_id} arm skinning mismatch"
        );

        // Belt waist cinch must leave cloak:coat untouched.
        if cloak_style == "coat" {
            let before = cloak.positions.clone();
            tuck_garment_waist_under_belt(
                &mut fitted,
                &BeltFitInfo {
                    center_x: 0.0,
                    center_z: 0.0,
                    y_min: 0.90,
                    y_max: 1.00,
                    inner_rx: 0.10,
                    inner_rz: 0.08,
                },
                1.68,
            );
            let after = fitted
                .rigid
                .iter()
                .find(|g| g.id == "cloak:coat")
                .unwrap()
                .positions
                .clone();
            assert_eq!(
                before, after,
                "tuck_garment_waist_under_belt must skip cloak:coat"
            );
        }
    }

    // Texture-only cloak recipes with garment="coat" or "poncho" resolve their shells
    // and preserve upper-body/deltoid weights.
    for (tex_id, expect_id) in [
        ("frock-coat-wool", "cloak:coat"),
        ("frontier-serape-poncho", "cloak:poncho"),
    ] {
        let mut tex_only = CharacterRecipe::default();
        tex_only
            .garment_textures
            .insert("cloak".to_owned(), tex_id.to_owned());
        let fitted = fit_garments(
            &pack,
            &catalog,
            &bundle.mesh,
            &assembled.body.positions,
            &assembled.skinning,
            &tex_only,
            Lod::Medium,
            &[],
        );
        let cloak = fitted
            .rigid
            .iter()
            .find(|g| g.id == expect_id)
            .unwrap_or_else(|| panic!("{tex_id} should resolve {expect_id}"));
        assert!(
            cloak.joints_4.iter().any(|js| js[0] == u16::from(larm_j)),
            "{expect_id} must keep packed upper-body/deltoid shoulder weights"
        );
    }
}

#[test]
fn skirt_long_and_tintable_hair_and_phase1_shells_resolve_cleanly() {
    use parahuman_core::aspack::{GarmentLodMesh, GarmentTemplate, GarmentsPack};
    use parahuman_core::catalogs::{GarmentTextureEntry, GarmentUvBounds, GarmentsIndex};
    use parahuman_core::garments::fit_garments;
    use parahuman_core::wardrobe::{
        fit_wardrobe, BodyRest, PieceMaterial, BELT_TARGET_HALF_H_FRAC,
    };
    use parahuman_core::WardrobeFitSpec;
    use std::collections::BTreeMap;

    let bundle = load();
    let assembled = bundle
        .assemble(&CharacterRecipe::default(), AssembleOptions::default())
        .unwrap();
    let height = assembled.landmarks.bounds_max[1] - assembled.landmarks.bounds_min[1];

    let make_lod = |y_offset: f32, v_max: f32| GarmentLodMesh {
        verts: 3,
        triangles: 1,
        outer_verts: 3,
        uv: vec![0.1, 0.02, 0.4, 0.02, 0.25, 0.66],
        uv_v1: Some(vec![0.1, 0.015, 0.4, 0.015, 0.25, v_max]),
        tri: vec![0, 1, 2],
        src_v: vec![0; 12],
        src_w: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        offset: vec![
            0.0,
            y_offset,
            0.1,
            0.1,
            y_offset,
            0.1,
            0.0,
            y_offset + 0.2,
            0.1,
        ],
        joints: vec![0; 12],
        weights: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        flags: vec![0; 3],
        pin_weights: None,
        pin_joints: None,
    };
    let make_tpl = |id: &str,
                    garment: &str,
                    slot: &str,
                    variant: &str,
                    sleeve: &str,
                    hem: &str,
                    y: f32,
                    v_max: f32| {
        GarmentTemplate {
            id: id.to_owned(),
            garment: garment.to_owned(),
            slot: slot.to_owned(),
            variant: variant.to_owned(),
            sleeve: sleeve.to_owned(),
            hem: hem.to_owned(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: make_lod(y, v_max),
            medium: make_lod(y, v_max),
        }
    };

    let mut map = BTreeMap::new();
    for tpl in [
        make_tpl(
            "skirt", "skirt", "bottom", "default", "", "default", 0.55, 0.44,
        ),
        make_tpl(
            "skirt:long",
            "skirt",
            "bottom",
            "long",
            "",
            "long",
            0.15,
            0.49,
        ),
        make_tpl(
            "tunic", "tunic", "top", "crew", "short", "default", 0.70, 0.56,
        ),
        make_tpl(
            "tunic:long",
            "tunic",
            "top",
            "crew",
            "long",
            "default",
            0.70,
            0.38,
        ),
        make_tpl(
            "robe:mandarin",
            "robe",
            "top",
            "mandarin",
            "short",
            "default",
            0.20,
            0.64,
        ),
        make_tpl(
            "robe:mandarin:long",
            "robe",
            "top",
            "mandarin",
            "long",
            "calf",
            0.35,
            0.46,
        ),
        make_tpl("cuirass", "cuirass", "armor", "plate", "", "", 1.00, 1.00),
        make_tpl("greaves", "greaves", "armor", "plate", "", "", 0.20, 1.00),
    ] {
        map.insert(tpl.id.clone(), tpl);
    }
    let pack = GarmentsPack {
        bind_k: 4,
        garments: map,
    };
    let catalog = GarmentsIndex {
        schema: "parahuman-garments-index/1".to_owned(),
        textures: vec![
            GarmentTextureEntry {
                id: "ochre-skirt".to_owned(),
                garment: "skirt".to_owned(),
                slot: "bottom".to_owned(),
                label: None,
                file: "skirt/ochre.png".to_owned(),
                pixelated: true,
                tags: vec![],
                shell: None,
                sleeve: None,
                uv_layout: None,
                uv_bounds: None,
                tintable: false,
                default_tint: None,
            },
            GarmentTextureEntry {
                id: "wizard-robe".to_owned(),
                garment: "robe".to_owned(),
                slot: "top".to_owned(),
                label: None,
                file: "robe/wizard.png".to_owned(),
                pixelated: true,
                tags: vec!["mandarin".to_owned()],
                shell: Some("robe:mandarin:long".to_owned()),
                sleeve: Some("long".to_owned()),
                uv_layout: Some("v1".to_owned()),
                uv_bounds: Some(GarmentUvBounds {
                    v_min: 0.015,
                    v_max: 0.36,
                }),
                tintable: false,
                default_tint: None,
            },
            GarmentTextureEntry {
                id: "steel-cuirass".to_owned(),
                garment: "cuirass".to_owned(),
                slot: "armor".to_owned(),
                label: None,
                file: "cuirass/steel.png".to_owned(),
                pixelated: true,
                tags: vec![],
                shell: None,
                sleeve: None,
                uv_layout: None,
                uv_bounds: None,
                tintable: false,
                default_tint: None,
            },
            GarmentTextureEntry {
                id: "frontier-tunic-v2".to_owned(),
                garment: "tunic".to_owned(),
                slot: "top".to_owned(),
                label: None,
                file: "tunic/frontier-v2.png".to_owned(),
                pixelated: false,
                tags: vec![],
                shell: Some("tunic:long".to_owned()),
                sleeve: Some("long".to_owned()),
                uv_layout: Some("v2".to_owned()),
                uv_bounds: None,
                tintable: false,
                default_tint: None,
            },
        ],
    };

    // 1. Den #11614: outfit.bottom="long-skirt" and skirt + hemLength>=0.14 resolve skirt:long
    //    while keeping garment="skirt" texture lookups working.
    let mut long_skirt_rec = CharacterRecipe::default();
    long_skirt_rec
        .params
        .insert("outfit.bottom".to_owned(), "long-skirt".into());
    long_skirt_rec
        .garment_textures
        .insert("bottom".to_owned(), "ochre-skirt".to_owned());
    let fitted = fit_garments(
        &pack,
        &catalog,
        &bundle.mesh,
        &assembled.body.positions,
        &assembled.skinning,
        &long_skirt_rec,
        Lod::Medium,
        &[],
    );
    let sk = fitted.rigid.iter().find(|g| g.slot == "bottom").unwrap();
    assert_eq!(sk.id, "skirt:long");
    assert_eq!(sk.texture_id.as_deref(), Some("ochre-skirt"));

    let mut hem_skirt_rec = CharacterRecipe::default();
    hem_skirt_rec
        .params
        .insert("outfit.bottom".to_owned(), "skirt".into());
    hem_skirt_rec
        .params
        .insert("outfit.hemLength".to_owned(), 0.20.into());
    let fitted_hem = fit_garments(
        &pack,
        &catalog,
        &bundle.mesh,
        &assembled.body.positions,
        &assembled.skinning,
        &hem_skirt_rec,
        Lod::Medium,
        &[],
    );
    assert_eq!(
        fitted_hem
            .rigid
            .iter()
            .find(|g| g.slot == "bottom")
            .unwrap()
            .id,
        "skirt:long"
    );

    // 2. Phase 1: long-sleeve robe + uvBounds V-remap + plate greaves alongside cuirass.
    let mut wiz_rec = CharacterRecipe::default();
    wiz_rec
        .params
        .insert("outfit.top".to_owned(), "robe".into());
    wiz_rec
        .params
        .insert("outfit.neckline".to_owned(), "mandarin".into());
    wiz_rec
        .params
        .insert("outfit.sleeveLength".to_owned(), 1.32.into());
    wiz_rec
        .params
        .insert("outfit.hemLength".to_owned(), (-0.21).into());
    wiz_rec
        .params
        .insert("outfit.armor".to_owned(), "plate".into());
    wiz_rec
        .garment_textures
        .insert("top".to_owned(), "wizard-robe".to_owned());
    wiz_rec
        .garment_textures
        .insert("armor".to_owned(), "steel-cuirass".to_owned());
    let fitted_wiz = fit_garments(
        &pack,
        &catalog,
        &bundle.mesh,
        &assembled.body.positions,
        &assembled.skinning,
        &wiz_rec,
        Lod::Medium,
        &[],
    );
    let robe = fitted_wiz.rigid.iter().find(|g| g.slot == "top").unwrap();
    assert_eq!(robe.id, "robe:mandarin:long");
    let v_max = robe
        .uvs
        .as_chunks::<2>()
        .0
        .iter()
        .map(|uv| uv[1])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (v_max - 0.36).abs() < 1e-4,
        "expected v1 uvBounds remap to v_max=0.36, got {v_max}"
    );
    let cuirass = fitted_wiz
        .rigid
        .iter()
        .find(|g| g.garment == "cuirass")
        .unwrap();
    assert_eq!(cuirass.texture_id.as_deref(), Some("steel-cuirass"));
    let greaves = fitted_wiz
        .rigid
        .iter()
        .find(|g| g.garment == "greaves")
        .expect("outfit.armor=plate must emit greaves alongside cuirass");
    assert_eq!(
        greaves.texture_id.as_deref(),
        Some("steel-cuirass"),
        "greaves should share the armor material texture when no separate greaves texture is set"
    );

    // 2b. Phase 2: uvLayout="v2" selects primary v2 `uv` directly without v1 remap.
    let mut v2_rec = CharacterRecipe::default();
    v2_rec
        .params
        .insert("outfit.top".to_owned(), "tunic".into());
    v2_rec
        .garment_textures
        .insert("top".to_owned(), "frontier-tunic-v2".to_owned());
    let fitted_v2 = fit_garments(
        &pack,
        &catalog,
        &bundle.mesh,
        &assembled.body.positions,
        &assembled.skinning,
        &v2_rec,
        Lod::Medium,
        &[],
    );
    let tunic_v2 = fitted_v2.rigid.iter().find(|g| g.slot == "top").unwrap();
    assert_eq!(tunic_v2.id, "tunic:long");
    assert!(
        (tunic_v2.uvs[5] - 0.66).abs() < 1e-4,
        "uvLayout=v2 must select primary v2 uv buffer directly (got {})",
        tunic_v2.uvs[5]
    );

    // 3. Den #11614: fit.tintable on hair slot receives style.hairColor.
    let mat = PieceMaterial {
        base_color: [1.0; 4],
        metallic: 0.0,
        roughness: 0.8,
        double_sided: false,
        texture: None,
    };
    let tintable_hair = WardrobePiece {
        slot: "hair".to_owned(),
        id: "bob-tintable".to_owned(),
        fit: WardrobeFitSpec {
            tintable: true,
            ..Default::default()
        },
        mirror: false,
        attach: None,
        tintable: false,
        default_tint: None,
        positions: vec![[-0.1, -0.1, -0.1], [0.1, -0.1, -0.1], [0.0, 0.1, 0.1]],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        material: mat.clone(),
    };
    let belt_piece = WardrobePiece {
        slot: "belt".to_owned(),
        id: "leather".to_owned(),
        fit: WardrobeFitSpec {
            scale_mult: Some([1.0, 1.0, 1.0]),
            ..Default::default()
        },
        mirror: false,
        attach: None,
        tintable: false,
        default_tint: None,
        positions: vec![[-0.5, -0.1, -0.5], [0.5, -0.1, -0.5], [0.0, 0.1, 0.5]],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        material: mat,
    };
    let waist_y = 1.06;
    let body = BodyRest {
        skin: &assembled.body.positions,
        joint_ids: &assembled.skinning.joint_ids,
        joint_rest: &assembled.skinning.joint_rest_positions,
        height,
        landmarks: Some(&assembled.landmarks),
        hair_color_hex: Some("#8a502b"),
        beard_color_hex: None,
        wardrobe_tints: None,
        build_expressions: false,
        waist_surface: None,
        waist_center_y: Some(waist_y),
    };
    let worn = fit_wardrobe(&body, &[tintable_hair, belt_piece], &[0, 1]);
    assert_eq!(worn.parts[0].tint_srgb, Some([0x8a, 0x50, 0x2b]));
    let belt = worn.belt_fit.expect("belt produces BeltFitInfo");
    let belt_mid_y = 0.5 * (belt.y_min + belt.y_max);
    let belt_h = belt.y_max - belt.y_min;
    assert!(
        (belt_mid_y - waist_y).abs() < 0.005,
        "belt must center at natural waist_center_y ({waist_y}), got {belt_mid_y:.4}"
    );
    let expected_h = 2.0 * BELT_TARGET_HALF_H_FRAC * height;
    assert!(
        (belt_h - expected_h).abs() < 0.005,
        "belt height ({belt_h:.4}) must match Studio slender span ({expected_h:.4})"
    );

    // 4. Sleeve-suction guard: forearm sleeve vertices hanging at natural waist
    //    height in MPFB2 A-pose must never be pulled inward by belt waist cinching.
    use parahuman_core::garments::{
        tuck_garment_waist_under_belt, FittedGarment, FittedGarments, FLAG_SLEEVE_L,
    };
    let sleeve_pos = vec![
        0.38, waist_y, 0.05, 0.36, waist_y, 0.04, 0.40, waist_y, 0.06,
    ];
    let mut sleeve_garments = FittedGarments {
        rigid: vec![FittedGarment {
            id: "tunic:long".to_owned(),
            garment: "tunic".to_owned(),
            slot: "top".to_owned(),
            texture_id: None,
            texture_file: None,
            nearest: false,
            color_srgb: [255, 255, 255],
            tint_srgb: None,
            positions: sleeve_pos.clone(),
            normals: vec![0.0; 9],
            uvs: vec![0.0; 6],
            indices: vec![0, 1, 2],
            joints_4: vec![[0; 4]; 3],
            weights_4: vec![[1.0, 0.0, 0.0, 0.0]; 3],
            flags: vec![FLAG_SLEEVE_L, 0, FLAG_SLEEVE_L],
            soft_capable: false,
            held: None,
        }],
        soft: Vec::new(),
        waist_surface: Vec::new(),
    };
    tuck_garment_waist_under_belt(&mut sleeve_garments, &belt, height);
    assert_eq!(
        sleeve_garments.rigid[0].positions, sleeve_pos,
        "forearm sleeve vertices at waist height must not be cinched into the belt"
    );
}

#[test]
fn amiga_pixel_iris_quantization_sclera_and_waist_skin_clearance() {
    use parahuman_core::eyes::{
        build_eyeballs, SCLERA_AMIGA_ROUGHNESS, SCLERA_AMIGA_SRGB, SCLERA_DEFAULT_ROUGHNESS,
        SCLERA_DEFAULT_SRGB,
    };
    use parahuman_core::face_compose::{
        compose_iris_texture, iris_texture_key, AMIGA_IRIS_QUANT_SIZE,
    };
    use parahuman_core::garments::{
        ensure_garment_waist_clears_skin, FittedGarment, FittedGarments,
    };
    use parahuman_core::glb::{build_character_glb, srgb_to_linear_rgb, CharacterGlbOptions};
    use parahuman_core::wardrobe::BeltFitInfo;

    let bundle = load();
    let layers = BTreeMap::new();
    let faces = FacesIndex::default();

    // 1. amiga-pixel iris compositing: 18x18 blocky Bayer-16 quantization + nearest=true.
    let mut amiga_recipe = CharacterRecipe::default();
    amiga_recipe
        .params
        .insert("style.eyeColor".to_owned(), "#4d78b0".into());
    amiga_recipe.face_layers.skin_mode = "amiga-pixel".to_owned();
    amiga_recipe.face_layers.nearest = false;

    let mut smooth_recipe = amiga_recipe.clone();
    smooth_recipe.face_layers.skin_mode = "painterly".to_owned();

    assert_ne!(
        iris_texture_key(&amiga_recipe, 128),
        iris_texture_key(&smooth_recipe, 128),
        "iris_texture_key must distinguish amiga-pixel from painterly"
    );

    let amiga_iris = compose_iris_texture(&layers, &faces, &amiga_recipe, 128, None).unwrap();
    let smooth_iris = compose_iris_texture(&layers, &faces, &smooth_recipe, 128, None).unwrap();
    assert!(
        amiga_iris.nearest,
        "amiga-pixel iris must force nearest filtering"
    );
    assert!(
        !smooth_iris.nearest,
        "painterly iris with face_layers.nearest=false must stay linear"
    );
    assert_ne!(
        amiga_iris.rgba, smooth_iris.rgba,
        "amiga-pixel iris must be quantized differently from painterly"
    );

    // Every pixel within the same 18x18 quantized block must be identical.
    let size = 128usize;
    let q_size = AMIGA_IRIS_QUANT_SIZE as usize;
    for sy in 0..q_size {
        for sx in 0..q_size {
            let mut first: Option<[u8; 4]> = None;
            for y in 0..size {
                if ((y * q_size) / size).min(q_size - 1) != sy {
                    continue;
                }
                for x in 0..size {
                    if ((x * q_size) / size).min(q_size - 1) != sx {
                        continue;
                    }
                    let i = (y * size + x) * 4;
                    let px = [
                        amiga_iris.rgba[i],
                        amiga_iris.rgba[i + 1],
                        amiga_iris.rgba[i + 2],
                        amiga_iris.rgba[i + 3],
                    ];
                    if let Some(exp) = first {
                        assert_eq!(px, exp, "block ({sx},{sy}) must have uniform nearest color");
                    } else {
                        first = Some(px);
                    }
                }
            }
        }
    }

    // 2. Eyeballs sclera warm matte styling in amiga-pixel vs neutral in painterly,
    //    verified through build_character_glb's emitted eye/sclera material.
    let mut assembled = bundle.assemble(&amiga_recipe, options()).unwrap();
    let rig = fit_rest(&mut assembled.body, &assembled.skinning, &t_pose()).unwrap();

    let eyes_amiga = build_eyeballs(&assembled.landmarks, &assembled.skinning, Lod::Medium)
        .with_skin_mode("amiga-pixel");
    assert_eq!(eyes_amiga.sclera_srgb, SCLERA_AMIGA_SRGB);
    assert!((eyes_amiga.sclera_roughness - SCLERA_AMIGA_ROUGHNESS).abs() < 1e-6);

    let eyes_smooth = build_eyeballs(&assembled.landmarks, &assembled.skinning, Lod::Medium)
        .with_skin_mode("painterly");
    assert_eq!(eyes_smooth.sclera_srgb, SCLERA_DEFAULT_SRGB);
    assert!((eyes_smooth.sclera_roughness - SCLERA_DEFAULT_ROUGHNESS).abs() < 1e-6);

    let inspect_sclera = |eyeballs: &parahuman_core::eyes::Eyeballs| -> ([f32; 4], f32) {
        let built = build_character_glb(CharacterGlbOptions {
            body: &assembled.body,
            skinning: &assembled.skinning,
            rig: &rig,
            surface: BodySurface::Color([0.8, 0.6, 0.5, 1.0]),
            worn: &assembled.wardrobe,
            pieces: &bundle.wardrobe_pieces,
            piece_textures: false,
            face: None,
            eyes: Some(eyeballs),
            iris_png: None,
            iris_nearest: true,
            garments: None,
            garment_textures: None,
        });
        let json_len = u32::from_le_bytes(built.bytes[12..16].try_into().unwrap()) as usize;
        let doc: serde_json::Value =
            serde_json::from_slice(&built.bytes[20..20 + json_len]).unwrap();
        let mat = doc["materials"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == "eye/sclera")
            .expect("eye/sclera material");
        let pbr = &mat["pbrMetallicRoughness"];
        let c = pbr["baseColorFactor"].as_array().unwrap();
        (
            [
                c[0].as_f64().unwrap() as f32,
                c[1].as_f64().unwrap() as f32,
                c[2].as_f64().unwrap() as f32,
                c[3].as_f64().unwrap() as f32,
            ],
            pbr["roughnessFactor"].as_f64().unwrap() as f32,
        )
    };

    let (amiga_col, amiga_rough) = inspect_sclera(&eyes_amiga);
    let exp_amiga = srgb_to_linear_rgb(SCLERA_AMIGA_SRGB);
    for ch in 0..3 {
        assert!((amiga_col[ch] - exp_amiga[ch]).abs() < 1e-4);
    }
    assert!((amiga_rough - SCLERA_AMIGA_ROUGHNESS).abs() < 1e-4);

    let (smooth_col, smooth_rough) = inspect_sclera(&eyes_smooth);
    let exp_smooth = srgb_to_linear_rgb(SCLERA_DEFAULT_SRGB);
    for ch in 0..3 {
        assert!((smooth_col[ch] - exp_smooth[ch]).abs() < 1e-4);
    }
    assert!((smooth_rough - SCLERA_DEFAULT_ROUGHNESS).abs() < 1e-4);

    // 3. ensure_garment_waist_clears_skin pushes a cinched top vertex outside bare torso skin.
    let mut skin_pts = Vec::new();
    for i in 0..16 {
        let a = (i as f32 / 16.0) * std::f32::consts::TAU;
        skin_pts.extend_from_slice(&[a.cos() * 0.14, 1.05, a.sin() * 0.11]);
    }
    let skin_regions = vec![0u8; 16];
    let belt = BeltFitInfo {
        center_x: 0.0,
        center_z: 0.0,
        inner_rx: 0.15,
        inner_rz: 0.12,
        y_min: 1.02,
        y_max: 1.08,
    };
    let mut garments = FittedGarments {
        rigid: vec![FittedGarment {
            id: "robe".to_owned(),
            garment: "robe".to_owned(),
            slot: "top".to_owned(),
            texture_id: None,
            texture_file: None,
            nearest: false,
            color_srgb: [255, 255, 255],
            tint_srgb: None,
            // Vertex 0 is inside bare skin at angle 0 (r = 0.132 < skin 0.14).
            positions: vec![0.132, 1.05, 0.0, 0.0, 1.05, 0.13, -0.16, 1.05, 0.0],
            normals: vec![0.0; 9],
            uvs: vec![0.0; 6],
            indices: vec![0, 1, 2],
            joints_4: vec![[0; 4]; 3],
            weights_4: vec![[1.0, 0.0, 0.0, 0.0]; 3],
            flags: vec![0; 3],
            soft_capable: false,
            held: None,
        }],
        soft: Vec::new(),
        waist_surface: Vec::new(),
    };
    ensure_garment_waist_clears_skin(&mut garments, &belt, &skin_pts, &skin_regions, 1.68);
    assert!(
        garments.rigid[0].positions[0] >= 0.14 + 0.0065,
        "cinched top vertex must clear bare torso skin by ~7mm, got {:.4}",
        garments.rigid[0].positions[0]
    );
}

#[test]
fn the_synthetic_overlay_tucks_hair_under_a_hat_tints_it_and_picks_each_texture_s_uv_set() {
    use parahuman_core::catalogs::HairPolicy;
    use parahuman_core::synthetic::{overlay_files, SKIRT_UV_V1, SKIRT_UV_V2};

    let mut bundle = load();
    let base_pieces = bundle.wardrobe_pieces.len();
    let base_warnings = bundle.warnings.len();
    let overlay = overlay_files();
    bundle
        .extend_with_overlay(|path| overlay.get(path).cloned())
        .unwrap();
    assert_eq!(
        bundle.warnings.len(),
        base_warnings,
        "{:?}",
        bundle.warnings
    );
    // The hat is added; the hair replaces the base piece in place.
    assert_eq!(bundle.wardrobe_pieces.len(), base_pieces + 1);
    let hat = bundle
        .wardrobe
        .pieces
        .iter()
        .position(|piece| piece.slot == "hat" && piece.id == "synth-hat")
        .expect("the overlay's hat");
    assert_eq!(
        bundle.wardrobe_pieces[hat]
            .attach
            .as_ref()
            .and_then(|attach| attach.hair_policy),
        Some(HairPolicy::TuckCrown)
    );
    assert_eq!(
        bundle.faces.find("irises", "synth-iris").unwrap().file,
        "irises/overlay-iris.png"
    );

    let mut recipe = CharacterRecipe {
        wardrobe: [("hat", "synth-hat"), ("hair", "box")]
            .into_iter()
            .map(|(slot, id)| (slot.to_owned(), id.to_owned()))
            .collect(),
        ..Default::default()
    };
    recipe
        .garment_textures
        .insert("top".to_owned(), "synth-tunic".to_owned());
    recipe
        .garment_textures
        .insert("bottom".to_owned(), "synth-skirt".to_owned());
    for (key, value) in [
        ("style.hairColor", "#a03020"),
        ("outfit.bottom", "long-skirt"),
    ] {
        recipe
            .params
            .insert(key.to_owned(), serde_json::json!(value));
    }
    let character = bundle.assemble(&recipe, options()).unwrap();

    // `tuck-crown` keeps the hair under the hat, tinted the recipe's colour.
    let worn = |slot: &str| {
        character
            .wardrobe
            .parts
            .iter()
            .find(|part| bundle.wardrobe.pieces[part.piece].slot == slot)
    };
    assert!(worn("hat").is_some());
    let hair = worn("hair").expect("tuck-crown keeps the hair");
    assert_eq!(hair.tint_srgb, Some([0xa0, 0x30, 0x20]));

    // The v1 skirt texture reads the shell's `uv_v1`; the v2 tunic texture
    // replaces the base one, smooth, on the tunic's own `uv`.
    let garment = |slot: &str| {
        character
            .garments
            .rigid
            .iter()
            .find(|garment| garment.slot == slot)
            .unwrap_or_else(|| panic!("a {slot} garment"))
    };
    let skirt = garment("bottom");
    assert_eq!(skirt.id, "skirt:long");
    assert_eq!(skirt.texture_file.as_deref(), Some("skirt/synth-skirt.png"));
    assert!(skirt.nearest);
    assert_eq!(skirt.uvs, SKIRT_UV_V1);
    assert_ne!(skirt.uvs, SKIRT_UV_V2);
    let tunic = garment("top");
    assert_eq!(
        tunic.texture_file.as_deref(),
        Some("tunic/overlay-tunic.png")
    );
    assert!(!tunic.nearest);
}

#[test]
fn headless_fps_mode_culls_head_and_neck_hides_head_slots_and_exports_valid_glb() {
    use parahuman_core::catalogs::WardrobeAttachSpec;
    use parahuman_core::glb::{build_character_glb, CharacterGlbOptions, GlbMaterialKind};
    use parahuman_core::synthetic::overlay_files;
    use parahuman_core::{
        is_head_mounted_piece, REGION_ARM_L, REGION_ARM_R, REGION_HAND_L, REGION_HAND_R,
        REGION_HEAD, REGION_NECK,
    };

    let mut bundle = load();
    let overlay = overlay_files();
    bundle
        .extend_with_overlay(|path| overlay.get(path).cloned())
        .unwrap();

    // Add a custom open-slot head accessory (`crown`, attach.bone = "head")
    // and a custom non-head torso accessory (`satchel`, attach.bone = "hips")
    // plus `belt` and `bracers` pieces so we verify all head vs non-head rules.
    let template_piece = bundle.wardrobe_pieces[0].clone();
    let mut add_piece = |slot: &str, id: &str, bone: Option<&str>| {
        let mut p = template_piece.clone();
        p.slot = slot.to_owned();
        p.id = id.to_owned();
        p.mirror = false;
        p.attach = bone.map(|b| WardrobeAttachSpec {
            bone: Some(b.to_owned()),
            ..Default::default()
        });
        bundle.wardrobe.pieces.push(WardrobeIndexEntry {
            id: id.to_owned(),
            slot: slot.to_owned(),
            label: id.to_owned(),
            file: format!("{slot}/{id}.glb"),
            meta: None,
            mirror: false,
            tags: Vec::new(),
            tris: 0,
            fit: None,
            attach: p.attach.clone(),
            tintable: false,
            default_tint: None,
        });
        bundle.wardrobe_pieces.push(p);
    };
    add_piece("crown", "gold-circlet", Some("head"));
    add_piece("visor", "iron-visor", Some("mixamorig:Head"));
    add_piece("satchel", "herb-pouch", Some("hips"));
    add_piece("belt", "leather", None);
    add_piece("bracers", "leather", None);

    // Check is_head_mounted_piece predicate directly.
    for p in &bundle.wardrobe_pieces {
        let expected = matches!(
            p.slot.as_str(),
            "hair" | "beard" | "helmet" | "hat" | "crown" | "visor"
        );
        assert_eq!(
            is_head_mounted_piece(p),
            expected,
            "unexpected head-mounted classification for {}/{}",
            p.slot,
            p.id
        );
    }

    let mut recipe = CharacterRecipe::default();
    for (slot, id) in [
        ("boots", "box"),
        ("bracers", "leather"),
        ("belt", "leather"),
        ("satchel", "herb-pouch"),
        ("hair", "box"),
        ("beard", "box"),
        ("helmet", "box"),
        ("hat", "synth-hat"),
        ("crown", "gold-circlet"),
        ("visor", "iron-visor"),
    ] {
        recipe.wardrobe.insert(slot.to_owned(), id.to_owned());
    }
    recipe
        .params
        .insert("outfit.top".to_owned(), serde_json::json!("tunic"));
    recipe
        .params
        .insert("outfit.cloak".to_owned(), serde_json::json!("long"));

    for lod in [Lod::Low, Lod::Medium] {
        let full = bundle
            .assemble(
                &recipe,
                AssembleOptions {
                    lod,
                    build_expressions: true,
                    compose_skin_size: Some(64),
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .unwrap();
        let mut headless = bundle
            .assemble(
                &recipe,
                AssembleOptions {
                    lod,
                    build_expressions: true,
                    compose_skin_size: Some(64),
                    headless: true,
                    ..AssembleOptions::default()
                },
            )
            .unwrap();

        // 1. Region culling: zero triangles touching head (1) or neck (2), exact
        //    vertex/UV/skinning buffer lockstep, and shared-vertex dual-view match.
        assert!(!headless.body.indices.is_empty());
        assert!(headless.body.indices.len() < full.body.indices.len());
        for tri in headless.body.indices.as_chunks::<3>().0 {
            for &idx in tri {
                let r = headless.body.regions[idx as usize];
                assert!(
                    r != REGION_HEAD && r != REGION_NECK,
                    "headless triangle touched forbidden region {r} at {lod:?}"
                );
            }
        }
        assert_eq!(headless.body.positions, full.body.positions);
        assert_eq!(headless.body.uvs, full.body.uvs);
        assert_eq!(headless.skinning.joints_4, full.skinning.joints_4);
        assert_eq!(headless.skinning.weights_4, full.skinning.weights_4);
        assert_eq!(headless.body.indices, full.headless_body_indices());

        // Arms-only helper keeps only arm/hand triangles (3|4|5|6).
        let arms = full.body.arms_only_indices();
        assert!(!arms.is_empty());
        for tri in arms.as_chunks::<3>().0 {
            for &idx in tri {
                let r = full.body.regions[idx as usize];
                assert!(
                    matches!(
                        r,
                        REGION_ARM_L | REGION_ARM_R | REGION_HAND_L | REGION_HAND_R
                    ),
                    "arms_only_indices included non-arm region {r}"
                );
            }
        }

        // 2. Omitted head-only assemblies and head-mounted wardrobe slots,
        //    while non-head wardrobe and garments stay intact.
        assert!(headless.eyes.is_empty());
        assert_eq!(headless.eyes.sclera.vertex_count(), 0);
        assert_eq!(headless.eyes.iris.vertex_count(), 0);
        assert!(headless.iris_texture.is_none());
        assert!(headless.expressions.is_none());
        assert!(!full.eyes.is_empty());
        assert!(full.expressions.is_some());

        let headless_slots: Vec<&str> = headless
            .wardrobe
            .parts
            .iter()
            .map(|p| bundle.wardrobe_pieces[p.piece].slot.as_str())
            .collect();
        for forbidden in ["hair", "beard", "helmet", "hat", "crown", "visor"] {
            assert!(
                !headless_slots.contains(&forbidden),
                "headless must omit head-mounted slot `{forbidden}`, got {headless_slots:?}"
            );
        }
        for kept in ["boots", "bracers", "belt", "satchel"] {
            assert!(
                headless_slots.contains(&kept),
                "headless must keep non-head slot `{kept}`, got {headless_slots:?}"
            );
        }
        assert_eq!(headless.garments.rigid.len(), full.garments.rigid.len());

        // 3. eye_anchor_rest sits cleanly between eye_l and eye_r at ~0.85..0.98 * H.
        let anchor = headless.eye_anchor_rest();
        assert_eq!(anchor, full.eye_anchor_rest());
        let expected = [
            0.5 * (headless.landmarks.eye_l.center[0] + headless.landmarks.eye_r.center[0]),
            0.5 * (headless.landmarks.eye_l.center[1] + headless.landmarks.eye_r.center[1]),
            0.5 * (headless.landmarks.eye_l.center[2] + headless.landmarks.eye_r.center[2]),
        ];
        for a in 0..3 {
            assert!((anchor[a] - expected[a]).abs() < 1e-6);
        }
        let h = headless.landmarks.bounds_max[1] - headless.landmarks.bounds_min[1];
        assert!(
            anchor[0].abs() < 1e-5 && anchor[1] >= 0.85 * h,
            "eye_anchor_rest ({anchor:?}) should sit on the midline at eye height for H={h:.4}"
        );

        // 4. GLB export on a headless character produces a valid GLB with zero
        //    empty primitives/accessors and no eye or mouth materials.
        let rig = fit_rest(&mut headless.body, &headless.skinning, &t_pose()).unwrap();
        rig.repose_worn(&mut headless.wardrobe);
        rig.repose_garments(&mut headless.garments);
        rig.repose_eyeballs(&mut headless.eyes);
        let built = build_character_glb(CharacterGlbOptions {
            body: &headless.body,
            skinning: &headless.skinning,
            rig: &rig,
            surface: BodySurface::Color([0.8, 0.65, 0.55, 1.0]),
            worn: &headless.wardrobe,
            pieces: &bundle.wardrobe_pieces,
            piece_textures: true,
            face: None,
            eyes: Some(&headless.eyes),
            iris_png: None,
            iris_nearest: true,
            garments: Some(&headless.garments),
            garment_textures: Some(bundle.garment_textures()),
        });
        assert_eq!(&built.bytes[0..4], b"glTF");
        assert!(
            !built.materials.iter().any(|m| matches!(
                m.kind,
                GlbMaterialKind::EyeSclera | GlbMaterialKind::EyeIris | GlbMaterialKind::Mouth
            )),
            "headless GLB must not emit eye or mouth materials: {:?}",
            built.materials
        );
        let json_len = u32::from_le_bytes(built.bytes[12..16].try_into().unwrap()) as usize;
        let doc: serde_json::Value =
            serde_json::from_slice(&built.bytes[20..20 + json_len]).unwrap();
        let accessors = doc["accessors"].as_array().unwrap();
        for (ai, acc) in accessors.iter().enumerate() {
            assert!(
                acc["count"].as_u64().unwrap_or(0) > 0,
                "accessor {ai} must not be empty"
            );
        }
        for mesh in doc["meshes"].as_array().unwrap() {
            let prims = mesh["primitives"].as_array().unwrap();
            assert!(
                !prims.is_empty(),
                "mesh {:?} has zero primitives",
                mesh["name"]
            );
            for prim in prims {
                let idx_acc = prim["indices"].as_u64().unwrap() as usize;
                assert!(
                    accessors[idx_acc]["count"].as_u64().unwrap() > 0,
                    "primitive has empty index buffer"
                );
            }
        }
    }
}

#[test]
fn face_landmark_eyewear_fitter_centers_lenses_on_eyes_and_preserves_aspect_ratio() {
    use parahuman_core::catalogs::default_slot_attach_preset;
    use parahuman_core::wardrobe::PieceMaterial;

    // Verify updated fallback preset bounds match Asset Studio.
    let preset = default_slot_attach_preset("eyewear").expect("eyewear preset");
    assert_eq!(preset.box_min_m, Some([-0.078, 0.068, -0.022]));
    assert_eq!(preset.box_max_m, Some([0.078, 0.114, 0.110]));

    let mut bundle = load();
    // Build a realistic spectacles geometry (`[-0.5..0.5, -0.185..0.185, -0.454..0.454]`)
    // where the front lens rims are symmetric around y = 0 (`[-0.185..0.185]`)
    // while rear ear hooks drop lower (`y = -0.285`), verifying front-rim Y
    // centering and isotropic X:Y scaling.
    let raw_positions = vec![
        // Front lens rims (front 25% of Z: z = +0.454)
        [-0.5, -0.185, 0.454],
        [0.5, -0.185, 0.454],
        [0.5, 0.185, 0.454],
        [-0.5, 0.185, 0.454],
        // Rear temple ear hooks dropping below lens center (z = -0.454)
        [-0.5, -0.285, -0.454],
        [0.5, -0.285, -0.454],
        [0.5, 0.050, -0.454],
        [-0.5, 0.050, -0.454],
    ];
    let raw_aspect = (0.185 - (-0.285)) / (0.5 - (-0.5));
    let spectacles = WardrobePiece {
        slot: "eyewear".to_owned(),
        id: "round-spectacles".to_owned(),
        fit: WardrobeFitSpec::default(),
        mirror: false,
        attach: None,
        tintable: false,
        default_tint: None,
        positions: raw_positions,
        uvs: vec![[0.0, 0.0]; 8],
        indices: vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7],
        material: PieceMaterial {
            base_color: [0.8, 0.65, 0.3, 1.0],
            metallic: 0.7,
            roughness: 0.3,
            double_sided: false,
            texture: None,
        },
    };
    bundle.wardrobe.pieces.push(WardrobeIndexEntry {
        id: "round-spectacles".to_owned(),
        slot: "eyewear".to_owned(),
        label: "Round Spectacles".to_owned(),
        file: "eyewear/round-spectacles.glb".to_owned(),
        meta: None,
        mirror: false,
        tags: Vec::new(),
        tris: 4,
        fit: None,
        attach: None,
        tintable: false,
        default_tint: None,
    });
    bundle.wardrobe_pieces.push(spectacles);

    for (label, gender, age, head_size) in [("female", 0.0, 0.32, 1.06), ("male", 1.0, 0.58, 0.94)]
    {
        let mut recipe = CharacterRecipe::default();
        recipe
            .params
            .insert("body.gender".to_owned(), serde_json::json!(gender));
        recipe
            .params
            .insert("body.age".to_owned(), serde_json::json!(age));
        recipe
            .params
            .insert("frame.headSize".to_owned(), serde_json::json!(head_size));
        recipe
            .wardrobe
            .insert("eyewear".to_owned(), "round-spectacles".to_owned());

        let assembled = bundle.assemble(&recipe, options()).unwrap();
        let eye_mid = assembled.eye_anchor_rest();
        let head_joint = assembled
            .skinning
            .joint_ids
            .iter()
            .position(|id| id == "mixamorig:Head")
            .unwrap() as u16;
        let part = assembled
            .wardrobe
            .parts
            .iter()
            .find(|p| bundle.wardrobe_pieces[p.piece].slot == "eyewear")
            .expect("fitted eyewear part");
        assert!(
            part.joints_4.iter().all(|j| j[0] == head_joint),
            "{label}: eyewear must skin 100% to mixamorig:Head"
        );

        let pts = part.positions.as_chunks::<3>().0;
        let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in pts {
            for a in 0..3 {
                min[a] = min[a].min(p[a]);
                max[a] = max[a].max(p[a]);
            }
        }
        let z_front_cut = max[2] - (max[2] - min[2]) * 0.25;
        let mut fy_min = f32::INFINITY;
        let mut fy_max = f32::NEG_INFINITY;
        for p in pts {
            if p[2] >= z_front_cut {
                fy_min = fy_min.min(p[1]);
                fy_max = fy_max.max(p[1]);
            }
        }
        let front_rim_mid_y = 0.5 * (fy_min + fy_max);
        assert!(
            (front_rim_mid_y - eye_mid[1]).abs() <= 0.002,
            "{label}: front_rim_mid_y ({front_rim_mid_y:.4}) must sit within ±2mm of eye_mid.y ({:.4})",
            eye_mid[1]
        );
        assert!(
            max[2] > eye_mid[2] + 0.015,
            "{label}: bridge max_z ({:.4}) must sit > eye_mid.z + 15mm ({:.4})",
            max[2],
            eye_mid[2] + 0.015
        );
        let depth = max[2] - min[2];
        assert!(
            (0.11..=0.17).contains(&depth),
            "{label}: eyewear depth ({depth:.4} m) must span 0.11..0.17 m back behind ears"
        );
        let fitted_aspect = (max[1] - min[1]) / (max[0] - min[0]);
        assert!(
            (fitted_aspect - raw_aspect).abs() < 1e-4,
            "{label}: isotropic X:Y aspect ratio must be preserved ({fitted_aspect:.4} vs {raw_aspect:.4})"
        );

        // Also verify headless mode omits eyewear automatically.
        let headless = bundle
            .assemble(
                &recipe,
                AssembleOptions {
                    headless: true,
                    ..options()
                },
            )
            .unwrap();
        assert!(
            !headless
                .wardrobe
                .parts
                .iter()
                .any(|p| bundle.wardrobe_pieces[p.piece].slot == "eyewear"),
            "{label}: headless mode must omit eyewear"
        );
    }
}

#[test]
fn shadow_preserving_dye_tinting_and_iris_px_match_asset_studio() {
    use parahuman_core::face_compose::{
        compose_iris_texture, decode_png_rgba, encode_png_rgba, iris_texture_key,
    };
    use parahuman_core::glb::{build_character_glb, CharacterGlbOptions, GlbMaterialKind};
    use parahuman_core::synthetic::overlay_files;
    use parahuman_core::{dye_tint_png, dye_tint_rgb01, dye_tint_rgba};

    // 1. dye_tint_rgb01 math: neutral pivot (0.58) hits exact target dye, deep
    //    creases keep cool-umber warmth instead of crushing to black, and
    //    high-saturation brass hardware is protected from dye washout.
    let target = [
        0x87u8 as f32 / 255.0,
        0x4bu8 as f32 / 255.0,
        0x1eu8 as f32 / 255.0,
    ];
    let pivot = dye_tint_rgb01(0.58, 0.58, 0.58, target[0], target[1], target[2]);
    for ch in 0..3 {
        assert!(
            (pivot[ch] - target[ch]).abs() < 1e-3,
            "neutral pivot 0.58 must map to target dye ({pivot:?} vs {target:?})"
        );
    }
    // Deep crease on a dark navy dye keeps cool-umber lift (non-zero, warmer than flat multiply).
    let crease = dye_tint_rgb01(0.18, 0.18, 0.18, 0.10, 0.14, 0.24);
    assert!(
        crease[0] > 0.04 && crease[1] > 0.035 && crease[2] > 0.04,
        "deep crease must retain cool-umber lift rather than crushing to black: {crease:?}"
    );
    // High-saturation brass button (#d4a238 -> sat ~0.73 > 0.68) stays untouched under navy dye.
    let brass = [212.0 / 255.0, 162.0 / 255.0, 56.0 / 255.0];
    let brass_tinted = dye_tint_rgb01(brass[0], brass[1], brass[2], 0.10, 0.16, 0.28);
    for ch in 0..3 {
        assert!(
            (brass_tinted[ch] - brass[ch]).abs() < 1e-3,
            "high-saturation brass hardware must stay protected ({brass_tinted:?} vs {brass:?})"
        );
    }
    // Transparent pixels and pure white target are no-ops.
    let mut px = vec![148, 148, 148, 0, 148, 148, 148, 255];
    dye_tint_rgba(&mut px, [255, 255, 255]);
    assert_eq!(px, vec![148, 148, 148, 0, 148, 148, 148, 255]);
    dye_tint_rgba(&mut px, [0x87, 0x4b, 0x1e]);
    assert_eq!(&px[0..4], &[148, 148, 148, 0]);
    assert!((i16::from(px[4]) - 0x87).abs() <= 2);
    assert!((i16::from(px[5]) - 0x4b).abs() <= 2);
    assert!((i16::from(px[6]) - 0x1e).abs() <= 2);

    let png = encode_png_rgba(2, 1, &[148, 148, 148, 255, 212, 162, 56, 255]);
    let tinted_png = dye_tint_png("test.png", &png, [0x87, 0x4b, 0x1e]).unwrap();
    let (w, h, dec) = decode_png_rgba("test.png", &tinted_png).unwrap();
    assert_eq!((w, h), (2, 1));
    assert!((i16::from(dec[0]) - 0x87).abs() <= 2);
    assert_eq!(&dec[4..7], &[212, 162, 56]);

    // 2. Garment & wardrobe tint precedence (`garmentTints` -> `outfit.*Color` ->
    //    `defaultTint`; `wardrobeTints` -> `hairColor`/`beardColor` -> `defaultTint`)
    //    and GLB embedded PNG dye tinting.
    let mut bundle = load();
    let mut overlay = overlay_files();
    // 4-pixel test texture covering neutral midtone, deep shadow, protected
    // high-saturation brass hardware, and transparent alpha.
    let test_rgba: [u8; 16] = [
        148, 148, 148, 255, // neutral midtone -> maps to target dye swatch
        26, 26, 26, 255, // deep shadow -> stays dark cool-umber shadow
        212, 162, 56, 255, // brass hardware -> protected from dye
        148, 148, 148, 0, // transparent -> untouched
    ];
    let test_png = encode_png_rgba(4, 1, &test_rgba);
    overlay.insert(
        "garments/tunic/overlay-tunic.png".to_owned(),
        test_png.clone(),
    );
    bundle
        .extend_with_overlay(|path| overlay.get(path).cloned())
        .unwrap();

    // Mark overlay's `synth-tunic` tintable with defaultTint `#2f4752`, and
    // overlay's `hat/synth-hat` tintable with defaultTint `#4b4336` + our 4-px PNG.
    if let Some(t) = bundle
        .garments
        .textures
        .iter_mut()
        .find(|t| t.id == "synth-tunic")
    {
        t.tintable = true;
        t.default_tint = Some("#2f4752".to_owned());
    }
    if let Some(hat) = bundle
        .wardrobe_pieces
        .iter_mut()
        .find(|p| p.slot == "hat" && p.id == "synth-hat")
    {
        hat.tintable = true;
        hat.default_tint = Some("#4b4336".to_owned());
        if let Some(tex) = hat.material.texture.as_mut() {
            tex.bytes = test_png.clone();
        }
    }

    // 2a. Explicit garmentTints + wardrobeTints override defaults and outfit.*Color.
    let mut r1 = CharacterRecipe::default();
    r1.params.insert("outfit.top".to_owned(), "tunic".into());
    r1.params
        .insert("outfit.topColor".to_owned(), "#112233".into());
    r1.params
        .insert("outfit.bottom".to_owned(), "long-skirt".into());
    r1.garment_textures
        .insert("top".to_owned(), "synth-tunic".to_owned());
    r1.garment_textures
        .insert("bottom".to_owned(), "synth-skirt".to_owned());
    r1.garment_tints
        .insert("top".to_owned(), "#874b1e".to_owned());
    r1.garment_tints
        .insert("bottom".to_owned(), "#874b1e".to_owned()); // non-tintable -> ignored
    r1.wardrobe.insert("hat".to_owned(), "synth-hat".to_owned());
    r1.wardrobe_tints
        .insert("hat".to_owned(), "#6c3620".to_owned());

    let mut ch1 = bundle.assemble(&r1, options()).unwrap();
    let tunic1 = ch1.garments.rigid.iter().find(|g| g.slot == "top").unwrap();
    assert_eq!(tunic1.tint_srgb, Some([0x87, 0x4b, 0x1e]));
    let skirt1 = ch1
        .garments
        .rigid
        .iter()
        .find(|g| g.slot == "bottom")
        .unwrap();
    assert_eq!(
        skirt1.tint_srgb, None,
        "non-tintable garment texture must remain untinted"
    );
    let hat1 = ch1
        .wardrobe
        .parts
        .iter()
        .find(|p| bundle.wardrobe_pieces[p.piece].slot == "hat")
        .unwrap();
    assert_eq!(hat1.tint_srgb, Some([0x6c, 0x36, 0x20]));

    // 2b. Fallback: clearing garmentTints falls back to outfit.topColor, then defaultTint;
    //     clearing wardrobeTints falls back to piece.default_tint.
    let mut r2 = r1.clone();
    r2.garment_tints.clear();
    r2.wardrobe_tints.clear();
    assert_ne!(
        r1.cache_key(),
        r2.cache_key(),
        "garmentTints / wardrobeTints must affect recipe cache_key"
    );
    let ch2 = bundle.assemble(&r2, options()).unwrap();
    assert_eq!(
        ch2.garments
            .rigid
            .iter()
            .find(|g| g.slot == "top")
            .unwrap()
            .tint_srgb,
        Some([0x11, 0x22, 0x33])
    );
    assert_eq!(
        ch2.wardrobe
            .parts
            .iter()
            .find(|p| bundle.wardrobe_pieces[p.piece].slot == "hat")
            .unwrap()
            .tint_srgb,
        Some([0x4b, 0x43, 0x36])
    );

    let mut r3 = r2.clone();
    r3.params.remove("outfit.topColor");
    let ch3 = bundle.assemble(&r3, options()).unwrap();
    assert_eq!(
        ch3.garments
            .rigid
            .iter()
            .find(|g| g.slot == "top")
            .unwrap()
            .tint_srgb,
        Some([0x2f, 0x47, 0x52])
    );

    // 2c. build_character_glb exposes tint_srgb on GlbMaterialKind::Garment /
    //     WardrobePiece, embeds shadow-preserving dye-tinted PNG bytes in the
    //     GLB binary chunk, and keeps baseColorFactor neutral white RGB for
    //     textured tinted materials (while leaving non-tintable textures raw).
    let rig = fit_rest(&mut ch1.body, &ch1.skinning, &t_pose()).unwrap();
    rig.repose_worn(&mut ch1.wardrobe);
    rig.repose_garments(&mut ch1.garments);
    let built = build_character_glb(CharacterGlbOptions {
        body: &ch1.body,
        skinning: &ch1.skinning,
        rig: &rig,
        surface: BodySurface::Color([0.8, 0.65, 0.55, 1.0]),
        worn: &ch1.wardrobe,
        pieces: &bundle.wardrobe_pieces,
        piece_textures: true,
        face: None,
        eyes: None,
        iris_png: None,
        iris_nearest: true,
        garments: Some(&ch1.garments),
        garment_textures: Some(bundle.garment_textures()),
    });
    assert!(built.materials.iter().any(|m| matches!(
        &m.kind,
        GlbMaterialKind::Garment {
            slot,
            tint_srgb: Some([0x87, 0x4b, 0x1e]),
            ..
        } if slot == "top"
    )));
    assert!(built.materials.iter().any(|m| matches!(
        &m.kind,
        GlbMaterialKind::WardrobePiece {
            tint_srgb: Some([0x6c, 0x36, 0x20]),
            ..
        }
    )));

    // Decode the emitted GLB JSON + BIN chunks and inspect each material's
    // baseColorFactor and embedded image bufferView directly.
    assert_eq!(&built.bytes[0..4], b"glTF");
    let json_len = u32::from_le_bytes(built.bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(&built.bytes[16..20], b"JSON");
    let doc: serde_json::Value = serde_json::from_slice(&built.bytes[20..20 + json_len]).unwrap();
    let bin_hdr = 20 + json_len;
    let bin_len =
        u32::from_le_bytes(built.bytes[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
    assert_eq!(&built.bytes[bin_hdr + 4..bin_hdr + 8], b"BIN\0");
    let bin = &built.bytes[bin_hdr + 8..bin_hdr + 8 + bin_len];

    let inspect_glb_material = |name: &str| -> ([f64; 4], Vec<u8>) {
        let mat = doc["materials"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("missing GLB material {name:?}"));
        let pbr = &mat["pbrMetallicRoughness"];
        let bcf = pbr["baseColorFactor"].as_array().unwrap();
        let factor = [
            bcf[0].as_f64().unwrap(),
            bcf[1].as_f64().unwrap(),
            bcf[2].as_f64().unwrap(),
            bcf[3].as_f64().unwrap(),
        ];
        let tex_idx = pbr["baseColorTexture"]["index"].as_u64().unwrap() as usize;
        let img_idx = doc["textures"][tex_idx]["source"].as_u64().unwrap() as usize;
        let bv_idx = doc["images"][img_idx]["bufferView"].as_u64().unwrap() as usize;
        let bv = &doc["bufferViews"][bv_idx];
        let off = bv["byteOffset"].as_u64().unwrap() as usize;
        let len = bv["byteLength"].as_u64().unwrap() as usize;
        (factor, bin[off..off + len].to_vec())
    };

    // Garment (`garment/tunic`): dye-tinted to `#874b1e` with white baseColorFactor.
    let (tunic_bcf, tunic_png) = inspect_glb_material("garment/tunic");
    assert_eq!(tunic_bcf, [1.0, 1.0, 1.0, 1.0]);
    assert_ne!(
        tunic_png, test_png,
        "emitted garment PNG must be dye-tinted, not raw source bytes"
    );
    let (tw, th, tunic_rgba) = decode_png_rgba("garment/tunic", &tunic_png).unwrap();
    assert_eq!((tw, th), (4, 1));
    let mut expected_tunic = test_rgba.to_vec();
    dye_tint_rgba(&mut expected_tunic, [0x87, 0x4b, 0x1e]);
    assert_eq!(tunic_rgba, expected_tunic);
    assert!((i16::from(tunic_rgba[0]) - 0x87).abs() <= 2);
    assert!((i16::from(tunic_rgba[1]) - 0x4b).abs() <= 2);
    assert!((i16::from(tunic_rgba[2]) - 0x1e).abs() <= 2);
    assert_eq!(
        &tunic_rgba[8..12],
        &[212, 162, 56, 255],
        "protected brass hardware in emitted garment PNG must stay gold"
    );
    assert_eq!(
        &tunic_rgba[12..16],
        &[148, 148, 148, 0],
        "transparent pixels in emitted garment PNG must stay untouched"
    );

    // Non-tintable garment (`garment/skirt:long`): raw untinted PNG + white baseColorFactor.
    let (skirt_bcf, skirt_png) = inspect_glb_material("garment/skirt:long");
    assert_eq!(skirt_bcf, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(
        skirt_png, overlay["garments/skirt/synth-skirt.png"],
        "non-tintable garment must emit raw untinted PNG bytes"
    );

    // Tintable wardrobe accessory (`hat/synth-hat`): dye-tinted to `#6c3620`
    // with neutral white RGB baseColorFactor (not flat-multiplied).
    let (hat_bcf, hat_png) = inspect_glb_material("hat/synth-hat");
    assert_eq!(
        &hat_bcf[0..3],
        &[1.0, 1.0, 1.0],
        "textured dye-tinted wardrobe piece must keep neutral white RGB baseColorFactor"
    );
    assert_ne!(
        hat_png, test_png,
        "emitted wardrobe PNG must be dye-tinted, not raw source bytes"
    );
    let (hw, hh, hat_rgba) = decode_png_rgba("hat/synth-hat", &hat_png).unwrap();
    assert_eq!((hw, hh), (4, 1));
    let mut expected_hat = test_rgba.to_vec();
    dye_tint_rgba(&mut expected_hat, [0x6c, 0x36, 0x20]);
    assert_eq!(hat_rgba, expected_hat);
    assert!((i16::from(hat_rgba[0]) - 0x6c).abs() <= 2);
    assert!((i16::from(hat_rgba[1]) - 0x36).abs() <= 2);
    assert!((i16::from(hat_rgba[2]) - 0x20).abs() <= 2);
    assert_eq!(
        &hat_rgba[8..12],
        &[212, 162, 56, 255],
        "protected brass hardware in emitted wardrobe PNG must stay gold"
    );
    assert_eq!(
        &hat_rgba[12..16],
        &[148, 148, 148, 0],
        "transparent pixels in emitted wardrobe PNG must stay untouched"
    );

    // 3. faceLayers.irisPx override (e.g. irisPx=9 produces 9x9 quantized blocks
    //    and a distinct iris_texture_key from default 18).
    let mut r_iris9 = CharacterRecipe::default();
    r_iris9.face_layers.skin_mode = "amiga-pixel".to_owned();
    r_iris9.face_layers.iris_px = Some(9);
    let mut r_iris18 = r_iris9.clone();
    r_iris18.face_layers.iris_px = None;
    assert_ne!(
        iris_texture_key(&r_iris9, 128),
        iris_texture_key(&r_iris18, 128)
    );
    let layers = BTreeMap::new();
    let faces = FacesIndex::default();
    let tex9 = compose_iris_texture(&layers, &faces, &r_iris9, 128, None).unwrap();
    let tex18 = compose_iris_texture(&layers, &faces, &r_iris18, 128, None).unwrap();
    assert!(tex9.nearest);
    assert_ne!(tex9.rgba, tex18.rgba);
    // Verify 9x9 block uniformity.
    for sy in 0..9usize {
        for sx in 0..9usize {
            let mut first: Option<[u8; 4]> = None;
            for y in 0..128usize {
                if ((y * 9) / 128).min(8) != sy {
                    continue;
                }
                for x in 0..128usize {
                    if ((x * 9) / 128).min(8) != sx {
                        continue;
                    }
                    let i = (y * 128 + x) * 4;
                    let c = [
                        tex9.rgba[i],
                        tex9.rgba[i + 1],
                        tex9.rgba[i + 2],
                        tex9.rgba[i + 3],
                    ];
                    if let Some(exp) = first {
                        assert_eq!(c, exp, "irisPx=9 block ({sx},{sy}) must be uniform");
                    } else {
                        first = Some(c);
                    }
                }
            }
        }
    }
}

#[test]
fn frame_height_body_fat_aliases_and_coat_sleeve_collar_fixes() {
    use parahuman_core::aspack::{GarmentLodMesh, GarmentTemplate, TargetSlice};
    use parahuman_core::garments::FLAG_OUTER_SHELL;

    let mut bundle = load();

    // 1. Asset Studio `frame.height` and `body.fat` fallback aliases + precedence.
    // Inject a synthetic `race-female-young-averagemuscle-maxweight` macro target
    // so `body.weight` / `body.fat` visibly widens vertex 0 in X.
    let offset = bundle.targets_macro.idx.len();
    bundle.targets_macro.unit = 0.001;
    bundle.targets_macro.idx.push(0);
    bundle.targets_macro.deltas.extend_from_slice(&[100, 0, 0]);
    bundle.targets_macro.targets.insert(
        "universal-female-young-averagemuscle-maxweight".to_owned(),
        TargetSlice { offset, count: 1 },
    );

    let mut r_frame = CharacterRecipe::default();
    r_frame
        .params
        .insert("body.gender".to_owned(), serde_json::json!(0.0));
    r_frame
        .params
        .insert("body.age".to_owned(), serde_json::json!(0.5));
    r_frame
        .params
        .insert("body.muscle".to_owned(), serde_json::json!(0.5));
    r_frame
        .params
        .insert("frame.height".to_owned(), serde_json::json!(1.90));
    r_frame
        .params
        .insert("body.fat".to_owned(), serde_json::json!(1.0));

    let mut r_body = r_frame.clone();
    r_body.params.remove("frame.height");
    r_body.params.remove("body.fat");
    r_body
        .params
        .insert("body.height".to_owned(), serde_json::json!(1.90));
    r_body
        .params
        .insert("body.weight".to_owned(), serde_json::json!(1.0));

    let mut r_default = r_body.clone();
    r_default.params.remove("body.height");
    r_default.params.remove("body.weight");

    let mut r_precedence = r_frame.clone();
    r_precedence
        .params
        .insert("body.height".to_owned(), serde_json::json!(1.55));
    r_precedence
        .params
        .insert("body.weight".to_owned(), serde_json::json!(0.0));

    let ch_frame = bundle.assemble(&r_frame, options()).unwrap();
    let ch_body = bundle.assemble(&r_body, options()).unwrap();
    let ch_def = bundle.assemble(&r_default, options()).unwrap();
    let ch_prec = bundle.assemble(&r_precedence, options()).unwrap();

    assert_eq!(
        ch_frame.body.positions, ch_body.body.positions,
        "frame.height/body.fat must match body.height/body.weight exactly"
    );
    assert!(
        ch_frame.landmarks.bounds_max[1] > ch_def.landmarks.bounds_max[1] + 0.10,
        "frame.height=1.90 must grow stature over default 1.72"
    );
    assert!(
        ch_frame.body.positions[0] > ch_prec.body.positions[0] + 0.05,
        "body.fat=1.0 must apply weight morph while body.weight=0.0 overrides it"
    );
    assert!(
        ch_prec.landmarks.bounds_max[1] < ch_def.landmarks.bounds_max[1] - 0.10,
        "body.height must take precedence over frame.height when both are present"
    );

    // 2. Sleeved `cloak:coat` sleeve clearance over inner `top` sleeves and
    //    collar weight stabilization (zero Head weight, bounded Neck & inner
    //    Shoulder weight).
    let j_idx = |name: &str| -> u8 {
        ch_def
            .skinning
            .joint_ids
            .iter()
            .position(|id| id == name)
            .unwrap() as u8
    };
    let j_spine2 = j_idx("mixamorig:Spine2");
    let j_neck = j_idx("mixamorig:Neck");
    let j_head = j_idx("mixamorig:Head");
    let j_lsh = j_idx("mixamorig:LeftShoulder");
    let j_larm = j_idx("mixamorig:LeftArm");
    let j_lfore = j_idx("mixamorig:LeftForeArm");

    // Anchor vertices to skin vertex 0 so refit_shell_positions places them at
    // `skin[0] + offset`. Compute offsets relative to skin[0].
    let s0 = [
        ch_def.body.positions[0],
        ch_def.body.positions[1],
        ch_def.body.positions[2],
    ];
    let j_lhand = j_idx("mixamorig:LeftHand");
    let arm_p = ch_def.skinning.joint_rest_positions[usize::from(j_larm)];
    let fore_p = ch_def.skinning.joint_rest_positions[usize::from(j_lfore)];
    let hand_p = ch_def.skinning.joint_rest_positions[usize::from(j_lhand)];
    let upper_c = [
        0.25 * arm_p[0] + 0.75 * fore_p[0],
        0.25 * arm_p[1] + 0.75 * fore_p[1],
        0.25 * arm_p[2] + 0.75 * fore_p[2],
    ];
    let fore_c = [
        0.2 * fore_p[0] + 0.8 * hand_p[0],
        0.2 * fore_p[1] + 0.8 * hand_p[1],
        0.2 * fore_p[2] + 0.8 * hand_p[2],
    ];
    let neck_p = ch_def.skinning.joint_rest_positions[usize::from(j_neck)];

    // Orthonormal basis perpendicular to the `arm_p -> fore_p` axis.
    let ax = [
        fore_p[0] - arm_p[0],
        fore_p[1] - arm_p[1],
        fore_p[2] - arm_p[2],
    ];
    let ax_l = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    let ax = [ax[0] / ax_l, ax[1] / ax_l, ax[2] / ax_l];
    let e1 = [ax[1], -ax[0], 0.0];
    let e1_l = (e1[0] * e1[0] + e1[1] * e1[1]).sqrt();
    let e1 = [e1[0] / e1_l, e1[1] / e1_l, 0.0];
    let e2 = [
        ax[1] * e1[2] - ax[2] * e1[1],
        ax[2] * e1[0] - ax[0] * e1[2],
        ax[0] * e1[1] - ax[1] * e1[0],
    ];
    // Helper: 4-vertex ring perpendicular to the arm axis at radius `r`.
    let make_ring = |center: [f32; 3], r: f32| -> Vec<[f32; 3]> {
        vec![
            [
                center[0] + r * e1[0],
                center[1] + r * e1[1],
                center[2] + r * e1[2],
            ],
            [
                center[0] + r * e2[0],
                center[1] + r * e2[1],
                center[2] + r * e2[2],
            ],
            [
                center[0] - r * e1[0],
                center[1] - r * e1[1],
                center[2] - r * e1[2],
            ],
            [
                center[0] - r * e2[0],
                center[1] - r * e2[1],
                center[2] - r * e2[2],
            ],
        ]
    };

    // Puffed shirt sleeve (radius 0.105 m — wider than coat's 0.092 m!).
    let mut shirt_pts = make_ring(upper_c, 0.105);
    shirt_pts.extend(make_ring(fore_c, 0.105));
    let make_lod = |pts: &[[f32; 3]],
                    joints_per_v: Vec<[u8; 4]>,
                    weights_per_v: Vec<[f32; 4]>|
     -> GarmentLodMesh {
        let nv = pts.len();
        let mut offset = Vec::with_capacity(nv * 3);
        for p in pts {
            offset.extend_from_slice(&[p[0] - s0[0], p[1] - s0[1], p[2] - s0[2]]);
        }
        let mut tri = Vec::new();
        if nv >= 8 {
            for i in 0..4u16 {
                let n = (i + 1) % 4;
                tri.extend_from_slice(&[i, n, i + 4, n, n + 4, i + 4]);
            }
        }
        GarmentLodMesh {
            verts: nv,
            triangles: tri.len() / 3,
            outer_verts: nv,
            uv: vec![0.5; nv * 2],
            uv_v1: None,
            tri,
            src_v: vec![0u16; nv],
            src_w: vec![1.0f32; nv],
            offset,
            joints: joints_per_v.into_iter().flatten().collect(),
            weights: weights_per_v.into_iter().flatten().collect(),
            flags: vec![FLAG_OUTER_SHELL; nv],
            pin_weights: None,
            pin_joints: None,
        }
    };

    let shirt_lod = make_lod(
        &shirt_pts,
        vec![[j_larm, 0, 0, 0]; shirt_pts.len()],
        vec![[1.0, 0.0, 0.0, 0.0]; shirt_pts.len()],
    );
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "shirt".to_owned(),
        GarmentTemplate {
            id: "shirt".to_owned(),
            garment: "shirt".to_owned(),
            slot: "top".to_owned(),
            variant: "default".to_owned(),
            sleeve: "long".to_owned(),
            hem: String::new(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: shirt_lod.clone(),
            medium: shirt_lod,
        },
    );

    // Asymmetric coat sleeve: 3 sectors wide at 0.130 m (+e1, +e2, -e2) and 1
    // locally tight sector at 0.085 m (-e1) against the 0.105 m shirt (so a
    // naive global max(coat) > max(shirt) check would falsely pass despite 20 mm
    // local poke-through on -e1), plus 2 high inner-collar vertices carrying
    // Head=0.35 + LeftShoulder=0.50.
    let make_asym_ring = |center: [f32; 3], radii: [f32; 4]| -> Vec<[f32; 3]> {
        vec![
            [
                center[0] + radii[0] * e1[0],
                center[1] + radii[0] * e1[1],
                center[2] + radii[0] * e1[2],
            ],
            [
                center[0] + radii[1] * e2[0],
                center[1] + radii[1] * e2[1],
                center[2] + radii[1] * e2[2],
            ],
            [
                center[0] - radii[2] * e1[0],
                center[1] - radii[2] * e1[1],
                center[2] - radii[2] * e1[2],
            ],
            [
                center[0] - radii[3] * e2[0],
                center[1] - radii[3] * e2[1],
                center[2] - radii[3] * e2[2],
            ],
        ]
    };
    let mut coat_pts = make_asym_ring(upper_c, [0.130, 0.130, 0.085, 0.130]);
    coat_pts.extend(make_asym_ring(fore_c, [0.130, 0.130, 0.085, 0.130]));
    coat_pts.push([0.05, neck_p[1] + 0.055, neck_p[2] - 0.04]); // collar back-left
    coat_pts.push([0.09, neck_p[1] + 0.050, neck_p[2] - 0.01]); // collar side-left
    let mut coat_j = vec![[j_larm, 0, 0, 0]; 8];
    let mut coat_w = vec![[1.0, 0.0, 0.0, 0.0]; 8];
    coat_j.push([j_head, j_lsh, j_neck, j_spine2]);
    coat_w.push([0.35, 0.25, 0.25, 0.15]);
    coat_j.push([j_lsh, j_head, j_spine2, 0]);
    coat_w.push([0.50, 0.20, 0.30, 0.0]);
    let coat_lod = make_lod(&coat_pts, coat_j, coat_w);
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "cloak:coat".to_owned(),
        GarmentTemplate {
            id: "cloak:coat".to_owned(),
            garment: "coat".to_owned(),
            slot: "cloak".to_owned(),
            variant: "coat".to_owned(),
            sleeve: "long".to_owned(),
            hem: String::new(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: coat_lod.clone(),
            medium: coat_lod,
        },
    );

    let mut r_coat = CharacterRecipe::default();
    r_coat
        .params
        .insert("outfit.top".to_owned(), serde_json::json!("shirt"));
    r_coat
        .params
        .insert("outfit.cloak".to_owned(), serde_json::json!("coat"));

    let radial = |p: [f32; 3]| {
        let v = [p[0] - upper_c[0], p[1] - upper_c[1], p[2] - upper_c[2]];
        let along = v[0] * ax[0] + v[1] * ax[1] + v[2] * ax[2];
        let rx = v[0] - along * ax[0];
        let ry = v[1] - along * ax[1];
        let rz = v[2] - along * ax[2];
        (rx * rx + ry * ry + rz * rz).sqrt()
    };

    // Exercise local per-sector containment and collar weight stabilization on
    // BOTH Lod::Low and Lod::Medium.
    for (lod, min_clearance) in [(Lod::Low, 0.008f32), (Lod::Medium, 0.006f32)] {
        let ch_coat = bundle
            .assemble(&r_coat, AssembleOptions { lod, ..options() })
            .unwrap();

        let shirt_g = ch_coat
            .garments
            .rigid
            .iter()
            .find(|g| g.slot == "top")
            .expect("fitted shirt");
        let coat_g = ch_coat
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "coat")
            .expect("fitted coat");

        // Every angular sector on the upper-arm ring (including sector 2, which
        // started 20 mm inside the shirt while sectors 0,1,3 were 25 mm outside!)
        // must locally clear the corresponding shirt sector.
        let shirt_ring = &shirt_g.positions.as_chunks::<3>().0[..4];
        let coat_ring = &coat_g.positions.as_chunks::<3>().0[..4];
        for sec in 0..4 {
            let sr = radial(shirt_ring[sec]);
            let cr = radial(coat_ring[sec]);
            assert!(
                cr > sr + min_clearance,
                "{lod:?} sector {sec}: coat ({cr:.4}) must locally clear shirt ({sr:.4}) by >{min_clearance:.3}m"
            );
        }
        let shirt_max_r = shirt_ring.iter().map(|&p| radial(p)).fold(0.0f32, f32::max);
        let coat_min_r = coat_ring
            .iter()
            .map(|&p| radial(p))
            .fold(f32::INFINITY, f32::min);
        assert!(
            coat_min_r > shirt_max_r + min_clearance,
            "{lod:?} coat min ({coat_min_r:.4}) must clear shirt max ({shirt_max_r:.4}) by >{min_clearance:.3}m"
        );

        // Collar vertices (8..10): zero Head weight, Neck <= 0.15, Shoulder <= 0.25.
        for v in 8..10 {
            let mut head_w = 0.0f32;
            let mut neck_w = 0.0f32;
            let mut sh_w = 0.0f32;
            let mut total_w = 0.0f32;
            for k in 0..4 {
                let j = coat_g.joints_4[v][k];
                let w = coat_g.weights_4[v][k];
                total_w += w;
                if j == u16::from(j_head) {
                    head_w += w;
                }
                if j == u16::from(j_neck) {
                    neck_w += w;
                }
                if j == u16::from(j_lsh) {
                    sh_w += w;
                }
            }
            assert!(
                (total_w - 1.0).abs() < 1e-4,
                "{lod:?} weights must stay normalized"
            );
            assert!(
                head_w < 1e-5,
                "{lod:?} coat collar must carry zero Head weight, got {head_w}"
            );
            assert!(
                neck_w <= 0.151,
                "{lod:?} coat collar Neck weight must be <= 0.15, got {neck_w}"
            );
            assert!(
                sh_w <= 0.25,
                "{lod:?} high inner-collar Shoulder weight must be damped <= 0.25, got {sh_w}"
            );
        }
    }
}

#[test]
fn coat_seam_welding_shirt_in_skirt_tuck_and_long_skirt_flare() {
    use parahuman_core::aspack::{GarmentLodMesh, GarmentTemplate};
    use parahuman_core::garments::FLAG_OUTER_SHELL;

    let mut bundle = load();
    let base = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let s0 = [
        base.body.positions[0],
        base.body.positions[1],
        base.body.positions[2],
    ];
    let j_idx = |name: &str| -> u8 {
        base.skinning
            .joint_ids
            .iter()
            .position(|id| id == name)
            .unwrap() as u8
    };
    let j_spine2 = j_idx("mixamorig:Spine2");
    let j_lsh = j_idx("mixamorig:LeftShoulder");
    let j_larm = j_idx("mixamorig:LeftArm");
    let j_hips = j_idx("mixamorig:Hips");

    let make_lod = |pts: &[[f32; 3]],
                    tri: Vec<u16>,
                    joints: Vec<[u8; 4]>,
                    weights: Vec<[f32; 4]>|
     -> GarmentLodMesh {
        let nv = pts.len();
        let mut offset = Vec::with_capacity(nv * 3);
        for p in pts {
            offset.extend_from_slice(&[p[0] - s0[0], p[1] - s0[1], p[2] - s0[2]]);
        }
        GarmentLodMesh {
            verts: nv,
            triangles: tri.len() / 3,
            outer_verts: nv,
            uv: vec![0.5; nv * 2],
            uv_v1: None,
            tri,
            src_v: vec![0u16; nv],
            src_w: vec![1.0f32; nv],
            offset,
            joints: joints.into_iter().flatten().collect(),
            weights: weights.into_iter().flatten().collect(),
            flags: vec![FLAG_OUTER_SHELL; nv],
            pin_weights: None,
            pin_joints: None,
        }
    };

    // 1. Long skirt with an inward-tapered barrel hem (`r=0.16` waist, `r=0.22`
    //    knee, `r=0.19` ankle): `flare_long_skirt_hem` must flare the ankle
    //    strictly wider than the knee.
    let mut skirt_pts = Vec::new();
    let rings = [(1.05f32, 0.16f32), (0.55f32, 0.22f32), (0.12f32, 0.19f32)];
    for (y, r) in rings {
        for k in 0..8 {
            let ang = (k as f32) * std::f32::consts::TAU / 8.0;
            skirt_pts.push([r * ang.cos(), y, r * ang.sin()]);
        }
    }
    let mut skirt_tri = Vec::new();
    for band in 0..2u16 {
        let b0 = band * 8;
        let b1 = (band + 1) * 8;
        for k in 0..8u16 {
            let kn = (k + 1) % 8;
            skirt_tri.extend_from_slice(&[b0 + k, b0 + kn, b1 + k, b0 + kn, b1 + kn, b1 + k]);
        }
    }
    let skirt_lod = make_lod(
        &skirt_pts,
        skirt_tri,
        vec![[j_hips, 0, 0, 0]; skirt_pts.len()],
        vec![[1.0, 0.0, 0.0, 0.0]; skirt_pts.len()],
    );
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "skirt:long".to_owned(),
        GarmentTemplate {
            id: "skirt:long".to_owned(),
            garment: "skirt".to_owned(),
            slot: "bottom".to_owned(),
            variant: "long".to_owned(),
            sleeve: String::new(),
            hem: "long".to_owned(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: skirt_lod.clone(),
            medium: skirt_lod,
        },
    );

    // 2. Shirt extending below skirt waistband (y=1.35 -> 1.04 -> 0.90 -> 0.72):
    //    when paired with `skirt:long`, lower shirt-tail triangles below
    //    `tuck_y` must be culled and surviving torso vertices tucked inside.
    let mut shirt_pts = Vec::new();
    for (y, r) in [
        (1.35f32, 0.16f32),
        (1.04f32, 0.17f32),
        (0.90f32, 0.18f32),
        (0.72f32, 0.18f32),
    ] {
        for k in 0..8 {
            let ang = (k as f32) * std::f32::consts::TAU / 8.0;
            shirt_pts.push([r * ang.cos(), y, r * ang.sin()]);
        }
    }
    let mut shirt_tri = Vec::new();
    for band in 0..3u16 {
        let b0 = band * 8;
        let b1 = (band + 1) * 8;
        for k in 0..8u16 {
            let kn = (k + 1) % 8;
            shirt_tri.extend_from_slice(&[b0 + k, b0 + kn, b1 + k, b0 + kn, b1 + kn, b1 + k]);
        }
    }
    let shirt_lod = make_lod(
        &shirt_pts,
        shirt_tri.clone(),
        vec![[j_spine2, 0, 0, 0]; shirt_pts.len()],
        vec![[1.0, 0.0, 0.0, 0.0]; shirt_pts.len()],
    );
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "shirt".to_owned(),
        GarmentTemplate {
            id: "shirt".to_owned(),
            garment: "shirt".to_owned(),
            slot: "top".to_owned(),
            variant: "default".to_owned(),
            sleeve: "long".to_owned(),
            hem: String::new(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: shirt_lod.clone(),
            medium: shirt_lod.clone(),
        },
    );
    // Identical geometry registered as `tunic` to confirm `tunic` stays untucked!
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "tunic".to_owned(),
        GarmentTemplate {
            id: "tunic".to_owned(),
            garment: "tunic".to_owned(),
            slot: "top".to_owned(),
            variant: "default".to_owned(),
            sleeve: "short".to_owned(),
            hem: String::new(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: shirt_lod.clone(),
            medium: shirt_lod,
        },
    );

    // 3. Two-component `cloak:coat` sharing a coincident seam pair (v1 on
    //    torso quad, v4 on sleeve quad, identical 3D coords, different indices
    //    and slightly mismatched initial weights). `clear_cloak_over_points`
    //    must keep the seam coincident and `sync_welded_seam_weights` must
    //    unify their skinning weights.
    let seam_a = [0.165f32, 1.34f32, 0.04f32];
    let seam_b = [0.165f32, 1.24f32, 0.04f32];
    let coat_pts = vec![
        // Torso quad (indices 0..4), penetrates the 0.16 m shirt slightly at z=0.04
        [0.08, 1.34, 0.14],
        seam_a,
        seam_b,
        [0.08, 1.24, 0.14],
        // Separate UV-seam sleeve quad (indices 4..8), coincident at seam_a/seam_b!
        seam_a,
        [0.26, 1.34, 0.02],
        [0.26, 1.24, 0.02],
        seam_b,
    ];
    let coat_tri = vec![0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6];
    let coat_j = vec![
        [j_spine2, 0, 0, 0],
        [j_lsh, j_spine2, 0, 0],
        [j_lsh, j_spine2, 0, 0],
        [j_spine2, 0, 0, 0],
        [j_larm, j_lsh, 0, 0],
        [j_larm, 0, 0, 0],
        [j_larm, 0, 0, 0],
        [j_larm, j_lsh, 0, 0],
    ];
    let coat_w = vec![
        [1.0, 0.0, 0.0, 0.0],
        [0.6, 0.4, 0.0, 0.0],
        [0.6, 0.4, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.7, 0.3, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.7, 0.3, 0.0, 0.0],
    ];
    let coat_lod = make_lod(&coat_pts, coat_tri, coat_j, coat_w);
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "cloak:coat".to_owned(),
        GarmentTemplate {
            id: "cloak:coat".to_owned(),
            garment: "coat".to_owned(),
            slot: "cloak".to_owned(),
            variant: "coat".to_owned(),
            sleeve: "long".to_owned(),
            hem: String::new(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: coat_lod.clone(),
            medium: coat_lod,
        },
    );

    let mut r_shirt = CharacterRecipe::default();
    r_shirt
        .params
        .insert("outfit.top".to_owned(), serde_json::json!("shirt"));
    r_shirt
        .params
        .insert("outfit.bottom".to_owned(), serde_json::json!("long-skirt"));
    r_shirt
        .params
        .insert("outfit.cloak".to_owned(), serde_json::json!("coat"));

    for lod in [Lod::Low, Lod::Medium] {
        let ch = bundle
            .assemble(&r_shirt, AssembleOptions { lod, ..options() })
            .unwrap();
        let skirt = ch
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "skirt")
            .unwrap();
        let shirt = ch
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "shirt")
            .unwrap();
        let coat = ch
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "coat")
            .unwrap();

        // A. Skirt ankle hem must flare wider than knee ring (`0.22 m` -> hem > knee).
        let sk_pts = skirt.positions.as_chunks::<3>().0;
        let knee_r = sk_pts[8..16]
            .iter()
            .map(|p| (p[0] * p[0] + p[2] * p[2]).sqrt())
            .fold(0.0f32, f32::max);
        let hem_r = sk_pts[16..24]
            .iter()
            .map(|p| (p[0] * p[0] + p[2] * p[2]).sqrt())
            .fold(0.0f32, f32::max);
        assert!(
            hem_r > knee_r + 0.01,
            "{lod:?} skirt:long ankle hem ({hem_r:.4}) must flare wider than knee ({knee_r:.4})"
        );

        // B. Shirt lower-hem triangles below skirt waistband must be culled / tucked.
        let sh_pts = shirt.positions.as_chunks::<3>().0;
        let min_used_y = shirt
            .indices
            .iter()
            .map(|&i| sh_pts[i as usize][1])
            .fold(f32::INFINITY, f32::min);
        assert!(
            min_used_y > 0.98,
            "{lod:?} shirt paired with skirt:long must tuck inside waistband (min_y={min_used_y:.4})"
        );
        assert!(
            shirt.indices.len() < shirt_tri.len(),
            "{lod:?} lower shirt-tail triangles below tuck flange should be culled"
        );

        // C. Coat cross-panel seam pairs (1<->4 and 2<->7) must stay welded (<1mm)
        //    and share unified skinning weights.
        let c_pts = coat.positions.as_chunks::<3>().0;
        for (a, b) in [(1usize, 4usize), (2usize, 7usize)] {
            let gap = ((c_pts[a][0] - c_pts[b][0]).powi(2)
                + (c_pts[a][1] - c_pts[b][1]).powi(2)
                + (c_pts[a][2] - c_pts[b][2]).powi(2))
            .sqrt();
            assert!(
                gap < 0.001,
                "{lod:?} coat UV seam pair ({a},{b}) must remain welded, got gap={gap:.5}m"
            );
            assert_eq!(
                coat.joints_4[a], coat.joints_4[b],
                "{lod:?} welded seam pair ({a},{b}) must share identical joint indices"
            );
            for k in 0..4 {
                assert!(
                    (coat.weights_4[a][k] - coat.weights_4[b][k]).abs() < 1e-4,
                    "{lod:?} welded seam pair ({a},{b}) must share identical weights"
                );
            }
        }
    }

    // D. `tunic` over `skirt:long` must NOT be culled/tucked (remains untucked over-garment).
    let mut r_tunic = r_shirt.clone();
    r_tunic
        .params
        .insert("outfit.top".to_owned(), serde_json::json!("tunic"));
    let ch_tunic = bundle.assemble(&r_tunic, options()).unwrap();
    let tunic = ch_tunic
        .garments
        .rigid
        .iter()
        .find(|g| g.garment == "tunic")
        .unwrap();
    assert_eq!(
        tunic.indices.len(),
        shirt_tri.len(),
        "tunic over skirt:long must keep its full untucked lower hem"
    );
}

#[test]
fn coat_shoulder_shelf_settles_while_preserving_inner_clearance() {
    use parahuman_core::aspack::{GarmentLodMesh, GarmentTemplate};
    use parahuman_core::garments::{FLAG_OUTER_SHELL, FLAG_SLEEVE_L};

    let mut bundle = load();
    let probe = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let find_j = |name: &str| -> u8 {
        probe
            .skinning
            .joint_ids
            .iter()
            .position(|id| id == name)
            .unwrap() as u8
    };
    let find_pos = |name: &str| -> [f32; 3] {
        let i = usize::from(find_j(name));
        probe.skinning.joint_rest_positions[i]
    };

    let j_spine2 = find_j("mixamorig:Spine2");
    let j_lsh = find_j("mixamorig:LeftShoulder");
    let j_larm = find_j("mixamorig:LeftArm");
    let spine2 = find_pos("mixamorig:Spine2");
    let neck = find_pos("mixamorig:Neck");
    let l_arm = find_pos("mixamorig:LeftArm");
    let l_fore = find_pos("mixamorig:LeftForeArm");

    let u_arm = [
        l_fore[0] - l_arm[0],
        l_fore[1] - l_arm[1],
        l_fore[2] - l_arm[2],
    ];
    let l1 = (u_arm[0] * u_arm[0] + u_arm[1] * u_arm[1] + u_arm[2] * u_arm[2]).sqrt();
    let ax = [u_arm[0] / l1, u_arm[1] / l1, u_arm[2] / l1];
    // Orthonormal vectors perpendicular to upper-arm axis (e_up points roughly +Y, e_z points +Z).
    let e_z = [0.0f32, 0.0, 1.0];
    let e_up = [
        e_z[1] * ax[2] - e_z[2] * ax[1],
        e_z[2] * ax[0] - e_z[0] * ax[2],
        e_z[0] * ax[1] - e_z[1] * ax[0],
    ];
    let e_up_len = (e_up[0] * e_up[0] + e_up[1] * e_up[1] + e_up[2] * e_up[2]).sqrt();
    let e_up = [e_up[0] / e_up_len, e_up[1] / e_up_len, e_up[2] / e_up_len];
    let e_up = if e_up[1] < 0.0 {
        [-e_up[0], -e_up[1], -e_up[2]]
    } else {
        e_up
    };

    let anchor_v = 0u16;
    let anchor_p = [
        probe.body.positions[0],
        probe.body.positions[1],
        probe.body.positions[2],
    ];
    let make_lod = |pts: &[[f32; 3]],
                    tri: Vec<u16>,
                    joints_4: Vec<[u8; 4]>,
                    weights_4: Vec<[f32; 4]>,
                    flags: Vec<u8>|
     -> GarmentLodMesh {
        let nv = pts.len();
        let mut offset = Vec::with_capacity(nv * 3);
        let mut uv = Vec::with_capacity(nv * 2);
        let mut joints = Vec::with_capacity(nv * 4);
        let mut weights = Vec::with_capacity(nv * 4);
        for (i, p) in pts.iter().enumerate() {
            offset.extend_from_slice(&[p[0] - anchor_p[0], p[1] - anchor_p[1], p[2] - anchor_p[2]]);
            uv.extend_from_slice(&[0.5, 0.5]);
            joints.extend_from_slice(&joints_4[i]);
            weights.extend_from_slice(&weights_4[i]);
        }
        GarmentLodMesh {
            verts: nv,
            triangles: tri.len() / 3,
            outer_verts: nv,
            uv,
            uv_v1: None,
            tri,
            src_v: vec![anchor_v; nv],
            src_w: vec![1.0; nv],
            offset,
            joints,
            weights,
            flags,
            pin_weights: None,
            pin_joints: None,
        }
    };

    let sh_y = neck[1] + 0.012;
    let back_z = spine2[2] - 0.095;
    let arm_pt = |s: f32, r: f32, ang: f32| -> [f32; 3] {
        let c = [
            l_arm[0] + s * ax[0],
            l_arm[1] + s * ax[1],
            l_arm[2] + s * ax[2],
        ];
        [
            c[0] + r * (ang.cos() * e_up[0] + ang.sin() * e_z[0]),
            c[1] + r * (ang.cos() * e_up[1] + ang.sin() * e_z[1]),
            c[2] + r * (ang.cos() * e_up[2] + ang.sin() * e_z[2]),
        ]
    };

    // Inner `shirt`: snug shoulder crest, upper-back panel, and cylindrical upper-arm sleeve (r = 0.056m).
    let mut shirt_pts = vec![
        // Shoulder top quad (0..4)
        [0.09, sh_y, spine2[2] + 0.02],
        [0.18, sh_y, spine2[2] + 0.02],
        [0.18, sh_y, spine2[2] - 0.04],
        [0.09, sh_y, spine2[2] - 0.04],
        // Upper-back quad (4..8)
        [0.04, sh_y - 0.01, back_z],
        [0.14, sh_y - 0.01, back_z],
        [0.14, spine2[1] + 0.02, back_z],
        [0.04, spine2[1] + 0.02, back_z],
    ];
    let mut shirt_j = vec![[j_lsh, j_spine2, 0, 0]; 8];
    let mut shirt_w = vec![[0.5, 0.5, 0.0, 0.0]; 8];
    let mut shirt_flags = vec![FLAG_OUTER_SHELL; 8];
    let mut shirt_tri: Vec<u16> = vec![0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6];
    let shirt_sl_base = shirt_pts.len() as u16;
    for s in [0.02f32, 0.08, 0.14] {
        for k in 0..8 {
            let ang = (k as f32) * std::f32::consts::TAU / 8.0;
            shirt_pts.push(arm_pt(s, 0.056, ang));
            shirt_j.push([j_larm, 0, 0, 0]);
            shirt_w.push([1.0, 0.0, 0.0, 0.0]);
            shirt_flags.push(FLAG_OUTER_SHELL | FLAG_SLEEVE_L);
        }
    }
    for ring in 0..2u16 {
        let r0 = shirt_sl_base + ring * 8;
        let r1 = shirt_sl_base + (ring + 1) * 8;
        for k in 0..8u16 {
            let kn = (k + 1) % 8;
            shirt_tri.extend_from_slice(&[r0 + k, r0 + kn, r1 + k, r0 + kn, r1 + kn, r1 + k]);
        }
    }
    let shirt_lod = make_lod(&shirt_pts, shirt_tri, shirt_j, shirt_w, shirt_flags);
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "shirt".to_owned(),
        GarmentTemplate {
            id: "shirt".to_owned(),
            garment: "shirt".to_owned(),
            slot: "top".to_owned(),
            variant: "default".to_owned(),
            sleeve: "long".to_owned(),
            hem: String::new(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: shirt_lod.clone(),
            medium: shirt_lod,
        },
    );

    // Outer `cloak:coat`: explicitly authored with a +42mm raised shoulder shelf,
    // a -42mm protruding rear upper-back ledge, and an oversized r = 0.095m deltoid sleeve cap.
    let raw_y_shelf = sh_y + 0.042;
    let raw_z_shelf = back_z - 0.042;
    let raw_arm_r = 0.095f32;
    let mut coat_pts = vec![
        // Raised shoulder shelf quad (0..4)
        [0.09, raw_y_shelf, spine2[2] + 0.02],
        [0.18, raw_y_shelf, spine2[2] + 0.02],
        [0.18, raw_y_shelf, spine2[2] - 0.04],
        [0.09, raw_y_shelf, spine2[2] - 0.04],
        // Protruding rear upper-back ledge quad (4..8)
        [0.04, sh_y - 0.01, raw_z_shelf],
        [0.14, sh_y - 0.01, raw_z_shelf],
        [0.14, spine2[1] + 0.02, raw_z_shelf],
        [0.04, spine2[1] + 0.02, raw_z_shelf],
    ];
    let mut coat_j = vec![[j_lsh, j_spine2, 0, 0]; 8];
    let mut coat_w = vec![[0.5, 0.5, 0.0, 0.0]; 8];
    let mut coat_flags = vec![FLAG_OUTER_SHELL; 8];
    let mut coat_tri: Vec<u16> = vec![0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6];
    let coat_sl_base = coat_pts.len() as u16;
    for s in [0.02f32, 0.08, 0.14] {
        for k in 0..8 {
            let ang = (k as f32) * std::f32::consts::TAU / 8.0;
            coat_pts.push(arm_pt(s, raw_arm_r, ang));
            coat_j.push([j_larm, 0, 0, 0]);
            coat_w.push([1.0, 0.0, 0.0, 0.0]);
            coat_flags.push(FLAG_OUTER_SHELL | FLAG_SLEEVE_L);
        }
    }
    for ring in 0..2u16 {
        let r0 = coat_sl_base + ring * 8;
        let r1 = coat_sl_base + (ring + 1) * 8;
        for k in 0..8u16 {
            let kn = (k + 1) % 8;
            coat_tri.extend_from_slice(&[r0 + k, r0 + kn, r1 + k, r0 + kn, r1 + kn, r1 + k]);
        }
    }
    let coat_lod = make_lod(&coat_pts, coat_tri, coat_j, coat_w, coat_flags);
    bundle.garments_pack.as_mut().unwrap().garments.insert(
        "cloak:coat".to_owned(),
        GarmentTemplate {
            id: "cloak:coat".to_owned(),
            garment: "coat".to_owned(),
            slot: "cloak".to_owned(),
            variant: "coat".to_owned(),
            sleeve: "long".to_owned(),
            hem: String::new(),
            uv_layout: "v2".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: coat_lod.clone(),
            medium: coat_lod,
        },
    );

    let mut recipe = CharacterRecipe::default();
    recipe
        .params
        .insert("outfit.top".to_owned(), serde_json::json!("shirt"));
    recipe
        .params
        .insert("outfit.cloak".to_owned(), serde_json::json!("coat"));

    for lod in [Lod::Low, Lod::Medium] {
        let ch = bundle
            .assemble(&recipe, AssembleOptions { lod, ..options() })
            .unwrap();
        let shirt = ch
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "shirt")
            .unwrap();
        let coat = ch
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "coat")
            .unwrap();
        let s_pts = shirt.positions.as_chunks::<3>().0;
        let c_pts = coat.positions.as_chunks::<3>().0;

        // 1. Vertical shoulder shelf (verts 0..4) settles substantially from +42mm
        //    while staying strictly above the inner shirt shoulder.
        let inner_sh_y = s_pts[0..4]
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        let coat_sh_y = c_pts[0..4]
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        let y_loft = coat_sh_y - inner_sh_y;
        assert!(
            y_loft < 0.022,
            "{lod:?} coat shoulder shelf must settle well below raw +42mm loft, got +{:.1}mm",
            y_loft * 1000.0
        );
        assert!(
            y_loft >= 0.006,
            "{lod:?} settled coat shoulder must preserve >=6mm vertical clearance over shirt, got +{:.1}mm",
            y_loft * 1000.0
        );

        // 2. Protruding rear upper-back ledge (verts 4..6) pulls forward from -42mm
        //    while preserving positive clearance behind the inner shirt back.
        let inner_back_z = s_pts[4..6]
            .iter()
            .map(|p| p[2])
            .fold(f32::INFINITY, f32::min);
        let coat_back_z = c_pts[4..6]
            .iter()
            .map(|p| p[2])
            .fold(f32::INFINITY, f32::min);
        let back_loft = inner_back_z - coat_back_z;
        assert!(
            back_loft < 0.024,
            "{lod:?} coat rear upper-back shelf must settle well below raw +42mm protrusion, got +{:.1}mm",
            back_loft * 1000.0
        );
        assert!(
            back_loft >= 0.007,
            "{lod:?} settled coat upper-back must preserve >=7mm clearance behind shirt, got +{:.1}mm",
            back_loft * 1000.0
        );

        // 3. Oversized deltoid/upper-arm cap (ring at s = 0.08, k = 0 top sector)
        //    tailors inward from 95mm while keeping positive radial clearance outside shirt.
        let top_idx = (coat_sl_base + 8) as usize;
        let arm_radius = |p: [f32; 3]| -> f32 {
            let v = [p[0] - l_arm[0], p[1] - l_arm[1], p[2] - l_arm[2]];
            let s = (v[0] * ax[0] + v[1] * ax[1] + v[2] * ax[2]).clamp(0.0, l1);
            let c = [
                l_arm[0] + s * ax[0],
                l_arm[1] + s * ax[1],
                l_arm[2] + s * ax[2],
            ];
            ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()
        };
        let coat_arm_r = arm_radius(c_pts[top_idx]);
        let shirt_arm_r = arm_radius(s_pts[(shirt_sl_base + 8) as usize]);
        let radial_gap = coat_arm_r - shirt_arm_r;
        assert!(
            coat_arm_r < raw_arm_r - 0.015,
            "{lod:?} oversized 95mm coat deltoid cap must tailor inward >=15mm, got {:.1}mm",
            coat_arm_r * 1000.0
        );
        assert!(
            radial_gap >= 0.005,
            "{lod:?} tailored coat sleeve must keep >=5mm radial clearance over shirt (coat={:.1}mm, shirt={:.1}mm)",
            coat_arm_r * 1000.0,
            shirt_arm_r * 1000.0
        );

        // 4. Hanging underarm sleeve fold (ring at s = 0.08, k = 4 bottom sector)
        //    relaxes inward from 95mm while keeping positive clearance outside shirt (R11659-3).
        let under_idx = (coat_sl_base + 8 + 4) as usize;
        let coat_under_r = arm_radius(c_pts[under_idx]);
        let shirt_under_r = arm_radius(s_pts[(shirt_sl_base + 8 + 4) as usize]);
        assert!(
            coat_under_r < raw_arm_r - 0.012,
            "{lod:?} hanging 95mm coat underarm fold must relax inward >=12mm, got {:.1}mm",
            coat_under_r * 1000.0
        );
        assert!(
            coat_under_r - shirt_under_r >= 0.005,
            "{lod:?} relaxed coat underarm must keep >=5mm radial clearance over shirt (coat={:.1}mm, shirt={:.1}mm)",
            coat_under_r * 1000.0,
            shirt_under_r * 1000.0
        );

        // 5. Re-posing the coat via `FittedRig::repose_garments` recomputes smooth
        //    welded normals from the re-posed geometry even if pre-repose normals
        //    were inverted (preventing dark/gray inverted-normal strips in T-pose).
        let mut ch_repose = ch;
        let target: Vec<parahuman_core::TargetJoint> = ch_repose
            .skinning
            .joint_ids
            .iter()
            .zip(ch_repose.skinning.joint_rest_positions.iter())
            .map(|(name, &translation)| parahuman_core::TargetJoint {
                name: name.clone(),
                translation,
                rotation: [0.0, 0.0, 0.0, 1.0],
            })
            .collect();
        let rig = fit_rest(&mut ch_repose.body, &ch_repose.skinning, &target).unwrap();
        let coat_mut = ch_repose
            .garments
            .rigid
            .iter_mut()
            .find(|g| g.garment == "coat")
            .unwrap();
        for n in &mut coat_mut.normals {
            *n = -*n;
        }
        rig.repose_garments(&mut ch_repose.garments);
        let coat_after = ch_repose
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "coat")
            .unwrap();
        let ca_pts = coat_after.positions.as_chunks::<3>().0;
        let ca_nrm = coat_after.normals.as_chunks::<3>().0;
        let p0 = ca_pts[0];
        let p1 = ca_pts[1];
        let p2 = ca_pts[2];
        let fn_v = [
            (p1[1] - p0[1]) * (p2[2] - p0[2]) - (p1[2] - p0[2]) * (p2[1] - p0[1]),
            (p1[2] - p0[2]) * (p2[0] - p0[0]) - (p1[0] - p0[0]) * (p2[2] - p0[2]),
            (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]),
        ];
        let dot = fn_v[0] * ca_nrm[0][0] + fn_v[1] * ca_nrm[0][1] + fn_v[2] * ca_nrm[0][2];
        assert!(
            dot > 0.0,
            "{lod:?} repose_garments must recompute outward coat normals matching face winding (dot={dot:.4})"
        );
    }
}

#[test]
fn first_person_profile_builds_57_joint_mpfb_rig_transfers_garment_twist_weights_and_fits_rest() {
    use parahuman_core::catalogs::WardrobeIndexEntry;
    use parahuman_core::wardrobe::{PieceMaterial, WardrobePiece};
    use parahuman_core::{BoneProfile, HandGripFrame, TargetJoint};

    let mut bundle = load();

    // Add a synthetic bracer piece with an exaggerated proximal elbow flare so we
    // verify both forearm-twist weight blending and proximal cuff snugging.
    let mut b_pos: Vec<[f32; 3]> = Vec::new();
    let mut b_uv: Vec<[f32; 2]> = Vec::new();
    let mut b_idx: Vec<u32> = Vec::new();
    let segs = 12usize;
    let rings: [(f32, f32); 5] = [
        (-0.50, 0.25), // distal wrist cuff
        (-0.20, 0.27),
        (0.05, 0.30),
        (0.30, 0.42), // flared proximal cuff
        (0.50, 0.55), // exaggerated elbow flare
    ];
    for (r_i, &(y, rad)) in rings.iter().enumerate() {
        for s in 0..segs {
            let a = (s as f32 / segs as f32) * std::f32::consts::TAU;
            let (sa, ca) = a.sin_cos();
            b_pos.push([rad * ca, y, rad * sa]);
            b_uv.push([s as f32 / segs as f32, r_i as f32 / 4.0]);
        }
    }
    for r_i in 0..(rings.len() - 1) {
        for s in 0..segs {
            let n = (s + 1) % segs;
            let a = (r_i * segs + s) as u32;
            let b = (r_i * segs + n) as u32;
            let c = ((r_i + 1) * segs + s) as u32;
            let d = ((r_i + 1) * segs + n) as u32;
            b_idx.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    bundle.wardrobe.pieces.push(WardrobeIndexEntry {
        id: "synth-bracers".to_owned(),
        slot: "bracers".to_owned(),
        label: "Synthetic Bracers".to_owned(),
        file: "bracers/synth-bracers.glb".to_owned(),
        meta: None,
        mirror: true,
        tags: Vec::new(),
        tris: b_idx.len() / 3,
        fit: None,
        attach: None,
        tintable: false,
        default_tint: None,
    });
    bundle.wardrobe_pieces.push(WardrobePiece {
        id: "synth-bracers".to_owned(),
        slot: "bracers".to_owned(),
        mirror: true,
        fit: Default::default(),
        attach: None,
        tintable: false,
        default_tint: None,
        positions: b_pos,
        uvs: b_uv,
        indices: b_idx,
        material: PieceMaterial {
            base_color: [0.6, 0.5, 0.4, 1.0],
            metallic: 0.4,
            roughness: 0.5,
            double_sided: true,
            texture: None,
        },
    });

    let mut recipe = CharacterRecipe::default();
    recipe
        .params
        .insert("outfit.top".to_owned(), "tunic".into());
    recipe
        .garment_textures
        .insert("top".to_owned(), "synth-tunic".to_owned());
    recipe
        .wardrobe
        .insert("bracers".to_owned(), "synth-bracers".to_owned());

    let mut ch = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: false,
                compose_skin_size: None,
                headless: true,
                bone_profile: BoneProfile::FirstPerson,
                eye_clearance_m: None,
            },
        )
        .unwrap();

    // 1. 57-joint canonical MPFB2 FPS skeleton, parent-before-child ordering.
    assert_eq!(ch.skinning.joint_ids.len(), 57);
    assert_eq!(ch.skinning.joint_ids[0], "pelvis");
    for (j, parent) in ch.skinning.joint_parents.iter().enumerate() {
        if let Some(p) = *parent {
            assert!(
                usize::from(p) < j,
                "parent {} ({}) must precede child {} ({})",
                p,
                ch.skinning.joint_ids[usize::from(p)],
                j,
                ch.skinning.joint_ids[j]
            );
        } else {
            assert_eq!(j, 0);
        }
    }
    let jidx = |name: &str| -> u16 {
        ch.skinning
            .joint_ids
            .iter()
            .position(|id| id == name)
            .unwrap_or_else(|| panic!("missing joint {name}")) as u16
    };
    let lower_l = jidx("lowerarm_l");
    let twist1_l = jidx("lowerarm_twist_01_l");
    let twist2_l = jidx("lowerarm_twist_02_l");
    let hand_l = jidx("hand_l");
    let mid1_l = jidx("middle_01_l");
    let thumb1_r = jidx("thumb_01_r");
    assert_eq!(
        ch.skinning.joint_parents[usize::from(twist1_l)],
        Some(lower_l)
    );
    assert_eq!(
        ch.skinning.joint_parents[usize::from(twist2_l)],
        Some(lower_l)
    );
    assert_eq!(
        ch.skinning.joint_parents[usize::from(hand_l)],
        Some(lower_l)
    );
    assert_eq!(ch.skinning.joint_parents[usize::from(mid1_l)], Some(hand_l));

    // 2. Body skin carries non-zero weights on twist & finger joints.
    let body_weight_on = |target_j: u16| -> f32 {
        ch.skinning
            .joints_4
            .iter()
            .zip(&ch.skinning.weights_4)
            .map(|(js, ws)| {
                (0..4)
                    .filter(|&k| js[k] == target_j)
                    .map(|k| ws[k])
                    .sum::<f32>()
            })
            .fold(0.0f32, f32::max)
    };
    assert!(body_weight_on(twist1_l) > 0.5, "body twist_01_l weight");
    assert!(body_weight_on(twist2_l) > 0.5, "body twist_02_l weight");
    assert!(body_weight_on(mid1_l) > 0.5, "body middle_01_l weight");
    assert!(body_weight_on(thumb1_r) > 0.5, "body thumb_01_r weight");

    // 3. Garment (`tunic`) sleeve vertex transferred its skin-cage weight onto `lowerarm_twist_02_l`.
    let tunic = ch
        .garments
        .rigid
        .iter()
        .find(|g| g.garment == "tunic")
        .expect("tunic");
    let sleeve_twist2_w: f32 = (0..4)
        .filter(|&k| tunic.joints_4[1][k] == twist2_l)
        .map(|k| tunic.weights_4[1][k])
        .sum();
    assert!(
        sleeve_twist2_w > 0.9,
        "tunic sleeve vertex must inherit lowerarm_twist_02_l weight (got {sleeve_twist2_w:.3})"
    );

    // 4. Bracer piece blends across lowerarm + lowerarm_twist_01/02 on both sides.
    let bracer_parts: Vec<_> = ch
        .wardrobe
        .parts
        .iter()
        .filter(|p| bundle.wardrobe_pieces[p.piece].slot == "bracers")
        .collect();
    assert_eq!(bracer_parts.len(), 2, "mirrored left + right bracers");
    let mut saw_lower = false;
    let mut saw_t1 = false;
    let mut saw_t2 = false;
    for part in &bracer_parts {
        for (js, ws) in part.joints_4.iter().zip(&part.weights_4) {
            for k in 0..4 {
                if ws[k] > 0.05 {
                    if js[k] == lower_l {
                        saw_lower = true;
                    } else if js[k] == twist1_l {
                        saw_t1 = true;
                    } else if js[k] == twist2_l {
                        saw_t2 = true;
                    }
                }
            }
        }
    }
    assert!(
        saw_lower && saw_t1 && saw_t2,
        "bracer must blend across lowerarm ({saw_lower}), twist_01 ({saw_t1}), twist_02 ({saw_t2})"
    );

    // 5. FirstPersonAnchors: orthonormal right-handed palm frames.
    let check_frame = |name: &str, f: &HandGripFrame| {
        let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        assert!((len(f.right) - 1.0).abs() < 1e-4, "{name} right unit");
        assert!((len(f.up) - 1.0).abs() < 1e-4, "{name} up unit");
        assert!((len(f.forward) - 1.0).abs() < 1e-4, "{name} forward unit");
        assert!(dot(f.right, f.up).abs() < 1e-4, "{name} right⊥up");
        assert!(dot(f.right, f.forward).abs() < 1e-4, "{name} right⊥forward");
        assert!(dot(f.up, f.forward).abs() < 1e-4, "{name} up⊥forward");
        let det = dot(cross(f.right, f.up), f.forward);
        assert!(
            (det - 1.0).abs() < 1e-4,
            "{name} must be right-handed (det={det:.5})"
        );
    };
    let anchors = ch.first_person_anchors();
    check_frame("rest palm_l", &anchors.palm_l);
    check_frame("rest palm_r", &anchors.palm_r);
    let upper_l_pos = ch.skinning.joint_rest_positions[usize::from(jidx("upperarm_l"))];
    assert_eq!(anchors.shoulder_l_rest, upper_l_pos);

    // 6. `fit_rest` on a T-posed, 1.1x-scaled 57-joint target rig aligns
    //    `lowerarm -> hand` (not twist) and `hand -> middle_01` (not thumb),
    //    reposes FirstPersonAnchors, and writes a valid 57-joint GLB.
    let arm_l_p = ch.skinning.joint_rest_positions[usize::from(jidx("upperarm_l"))];
    let arm_r_p = ch.skinning.joint_rest_positions[usize::from(jidx("upperarm_r"))];
    let target: Vec<TargetJoint> = ch
        .skinning
        .joint_ids
        .iter()
        .zip(&ch.skinning.joint_rest_positions)
        .map(|(name, &p)| {
            let mut t = [p[0] * 1.1, p[1] * 1.1, p[2] * 1.1];
            // Raise left/right arms from A-pose to T-pose along ±X.
            if name.ends_with("_l")
                && (name.starts_with("lowerarm")
                    || name.starts_with("hand_")
                    || name.starts_with("middle_")
                    || name.starts_with("index_")
                    || name.starts_with("ring_")
                    || name.starts_with("pinky_")
                    || name.starts_with("thumb_"))
            {
                let dx = ((p[0] - arm_l_p[0]).hypot(p[1] - arm_l_p[1])) * 1.1;
                t = [arm_l_p[0] * 1.1 + dx, arm_l_p[1] * 1.1, p[2] * 1.1];
            } else if name.ends_with("_r")
                && (name.starts_with("lowerarm")
                    || name.starts_with("hand_")
                    || name.starts_with("middle_")
                    || name.starts_with("index_")
                    || name.starts_with("ring_")
                    || name.starts_with("pinky_")
                    || name.starts_with("thumb_"))
            {
                let dx = ((p[0] - arm_r_p[0]).hypot(p[1] - arm_r_p[1])) * 1.1;
                t = [arm_r_p[0] * 1.1 - dx, arm_r_p[1] * 1.1, p[2] * 1.1];
            }
            TargetJoint {
                name: name.clone(),
                translation: t,
                rotation: [0.0, 0.0, 0.0, 1.0],
            }
        })
        .collect();
    let rig = fit_rest(&mut ch.body, &ch.skinning, &target).expect("57-joint fit_rest");
    rig.repose_worn(&mut ch.wardrobe);
    rig.repose_garments(&mut ch.garments);
    let reposed_anchors = rig.repose_first_person_anchors(&anchors);
    check_frame("reposed palm_l", &reposed_anchors.palm_l);
    check_frame("reposed palm_r", &reposed_anchors.palm_r);
    let hl_w = rig.world_translations[usize::from(hand_l)];
    let ll_w = rig.world_translations[usize::from(lower_l)];
    let ml_w = rig.world_translations[usize::from(mid1_l)];
    // Forearm -> hand aligns along +X (not diverted by twist bones).
    assert!(
        hl_w[0] > ll_w[0] && (hl_w[1] - ll_w[1]).abs() < 1e-3,
        "lowerarm_l->hand_l must align along +X: {ll_w:?} -> {hl_w:?}"
    );
    // Hand -> middle_01 aligns along +X (not diverted by thumb_01).
    assert!(
        ml_w[0] > hl_w[0] && (ml_w[1] - hl_w[1]).abs() < 1e-3,
        "hand_l->middle_01_l must align along +X: {hl_w:?} -> {ml_w:?}"
    );
    for (&w, &expected) in reposed_anchors.palm_l.wrist.iter().zip(&hl_w) {
        assert!(
            (w - expected).abs() < 1e-4,
            "reposed palm_l wrist must match fitted hand_l translation"
        );
    }

    let built = parahuman_core::build_character_glb(parahuman_core::CharacterGlbOptions {
        body: &ch.body,
        skinning: &ch.skinning,
        rig: &rig,
        surface: BodySurface::Color([0.8, 0.7, 0.6, 1.0]),
        worn: &ch.wardrobe,
        pieces: &bundle.wardrobe_pieces,
        piece_textures: false,
        face: None,
        eyes: Some(&ch.eyes),
        iris_png: None,
        iris_nearest: false,
        garments: Some(&ch.garments),
        garment_textures: None,
    });
    assert_eq!(built.joint_ids.len(), 57);
    let jlen = u32::from_le_bytes(built.bytes[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&built.bytes[20..20 + jlen]).unwrap();
    assert_eq!(doc["skins"][0]["joints"].as_array().unwrap().len(), 57);
    for mesh in doc["meshes"].as_array().unwrap() {
        for prim in mesh["primitives"].as_array().unwrap() {
            assert!(
                prim["attributes"].get("JOINTS_1").is_none(),
                "FPS GLB must use only JOINTS_0/WEIGHTS_0"
            );
        }
    }
}

#[test]
fn headless_eye_clearance_suppresses_neck_pieces_and_culls_near_eye_garment_triangles() {
    use parahuman_core::aspack::{GarmentLodMesh, GarmentTemplate, GarmentsPack};
    use parahuman_core::catalogs::WardrobeIndexEntry;
    use parahuman_core::garments::FLAG_OUTER_SHELL;
    use parahuman_core::wardrobe::{PieceMaterial, WardrobePiece};
    use parahuman_core::BoneProfile;

    let mut bundle = load();

    // Add a neck-slot scarf/choker piece.
    bundle.wardrobe.pieces.push(WardrobeIndexEntry {
        id: "synth-scarf".to_owned(),
        slot: "neck".to_owned(),
        label: "Synthetic Scarf".to_owned(),
        file: "neck/synth-scarf.glb".to_owned(),
        meta: None,
        mirror: false,
        tags: Vec::new(),
        tris: 1,
        fit: None,
        attach: None,
        tintable: false,
        default_tint: None,
    });
    bundle.wardrobe_pieces.push(WardrobePiece {
        id: "synth-scarf".to_owned(),
        slot: "neck".to_owned(),
        mirror: false,
        fit: Default::default(),
        attach: None,
        tintable: false,
        default_tint: None,
        positions: vec![
            [-0.06, -0.04, -0.06],
            [0.06, -0.04, -0.06],
            [0.0, 0.04, 0.06],
        ],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
        indices: vec![0, 1, 2],
        material: PieceMaterial {
            base_color: [0.7, 0.2, 0.2, 1.0],
            metallic: 0.0,
            roughness: 0.9,
            double_sided: true,
            texture: None,
        },
    });

    // Replace garments_pack with a coat that has 1 high-collar triangle near the
    // eye (bound to head vertex 5) and 1 lower torso triangle far from the eye (bound to hips 0).
    let make_lod = || GarmentLodMesh {
        verts: 6,
        triangles: 2,
        outer_verts: 6,
        uv: vec![0.0; 12],
        uv_v1: None,
        tri: vec![0, 1, 2, 3, 4, 5],
        src_v: vec![5, 5, 5, 0, 0, 0],
        src_w: vec![1.0; 6],
        offset: vec![
            // Collar triangle right beside head/eye (~0.04m from eye_anchor_rest)
            -0.04, 0.02, 0.02, 0.04, 0.02, 0.02, 0.0, 0.05, 0.03,
            // Torso triangle near hips (~0.65m below eye_anchor_rest)
            -0.12, 0.0, 0.05, 0.12, 0.0, 0.05, 0.0, -0.15, 0.05,
        ],
        joints: vec![
            5, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        weights: vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ],
        flags: vec![FLAG_OUTER_SHELL; 6],
        pin_weights: None,
        pin_joints: None,
    };
    let mut garments_map = std::collections::BTreeMap::new();
    garments_map.insert(
        "tunic".to_owned(),
        GarmentTemplate {
            id: "tunic".to_owned(),
            garment: "tunic".to_owned(),
            slot: "top".to_owned(),
            variant: "folded".to_owned(),
            sleeve: "long".to_owned(),
            hem: "default".to_owned(),
            uv_layout: "v1".to_owned(),
            skin_clearance: false,
            solidified: false,
            soft_capable: false,
            low: make_lod(),
            medium: make_lod(),
        },
    );
    bundle.garments_pack = Some(GarmentsPack {
        bind_k: 1,
        garments: garments_map,
    });

    let mut recipe = CharacterRecipe::default();
    recipe
        .params
        .insert("outfit.top".to_owned(), "tunic".into());
    recipe
        .wardrobe
        .insert("neck".to_owned(), "synth-scarf".to_owned());

    // 1. Headless without clearance: neck scarf and collar triangle survive.
    let no_clear = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: false,
                compose_skin_size: None,
                headless: true,
                bone_profile: BoneProfile::FirstPerson,
                eye_clearance_m: None,
            },
        )
        .unwrap();
    assert!(
        no_clear
            .wardrobe
            .parts
            .iter()
            .any(|p| bundle.wardrobe_pieces[p.piece].slot == "neck"),
        "neck piece stays when eye_clearance_m is None"
    );
    assert_eq!(no_clear.garments.rigid[0].indices.len() / 3, 2);

    // 2. Headless with eye_clearance_m = 0.18: neck scarf dropped, near-eye collar tri culled,
    //    lower torso tri kept.
    let cleared = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: false,
                compose_skin_size: None,
                headless: true,
                bone_profile: BoneProfile::FirstPerson,
                eye_clearance_m: Some(0.18),
            },
        )
        .unwrap();
    assert!(
        !cleared
            .wardrobe
            .parts
            .iter()
            .any(|p| bundle.wardrobe_pieces[p.piece].slot == "neck"),
        "neck piece must be suppressed when headless + eye_clearance_m is set"
    );
    assert_eq!(
        cleared.garments.rigid[0].indices.len() / 3,
        1,
        "only the far torso triangle should survive eye clearance culling"
    );
    let eye = cleared.eye_anchor_rest();
    for &idx in &cleared.garments.rigid[0].indices {
        let v = (idx as usize) * 3;
        let p = &cleared.garments.rigid[0].positions[v..v + 3];
        let d =
            ((p[0] - eye[0]).powi(2) + (p[1] - eye[1]).powi(2) + (p[2] - eye[2]).powi(2)).sqrt();
        assert!(
            d >= 0.18,
            "surviving vertex must be >= 0.18m from eye (got {d:.3}m)"
        );
    }

    // 3. Non-headless with eye_clearance_m = 0.18: clearance is a no-op for third-person!
    let third_person = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Medium,
                build_expressions: false,
                compose_skin_size: None,
                headless: false,
                bone_profile: BoneProfile::FirstPerson,
                eye_clearance_m: Some(0.18),
            },
        )
        .unwrap();
    assert!(
        third_person
            .wardrobe
            .parts
            .iter()
            .any(|p| bundle.wardrobe_pieces[p.piece].slot == "neck"),
        "non-headless assembly must keep neck pieces even if eye_clearance_m is set"
    );
    assert_eq!(third_person.garments.rigid[0].indices.len() / 3, 2);
}

#[test]
fn hand_claws_morph_and_horns_wings_tail_presets_match_asset_studio() {
    use parahuman_core::aspack::TargetSlice;
    use parahuman_core::catalogs::{default_slot_attach_preset, HairPolicy, WardrobeIndexEntry};
    use parahuman_core::wardrobe::{is_head_mounted_piece, PieceMaterial, WardrobePiece};

    // 1. Verify default_slot_attach_preset entries for horns, wings, and tail.
    let horns = default_slot_attach_preset("horns").expect("horns preset");
    assert_eq!(horns.bone.as_deref(), Some("head"));
    assert_eq!(horns.box_min_m, Some([-0.220, 0.085, -0.140]));
    assert_eq!(horns.box_max_m, Some([0.220, 0.340, 0.140]));
    assert_eq!(horns.hair_policy, Some(HairPolicy::Keep));

    let wings = default_slot_attach_preset("wings").expect("wings preset");
    assert_eq!(wings.bone.as_deref(), Some("chest"));
    assert_eq!(wings.box_min_m, Some([-0.680, -0.340, -0.460]));
    assert_eq!(wings.box_max_m, Some([0.680, 0.440, -0.080]));

    let tail = default_slot_attach_preset("tail").expect("tail preset");
    assert_eq!(tail.bone.as_deref(), Some("hips"));
    assert_eq!(tail.box_min_m, Some([-0.140, -0.520, -0.620]));
    assert_eq!(tail.box_max_m, Some([0.140, 0.080, -0.070]));

    // 2. Equip horns + hair + wings + tail on the synthetic bundle (with no per-piece
    //    attach override so each relies on default_slot_attach_preset), and inject a
    //    synthetic `hand.claws` detail target on left/right hand vertices 9 & 13.
    let mut bundle = load();
    let offset = bundle.targets_detail.idx.len();
    bundle.targets_detail.idx.extend_from_slice(&[9, 13]);
    // +20 mm along ±X on left/right hand vertices at unit = 0.001 m.
    bundle
        .targets_detail
        .deltas
        .extend_from_slice(&[20, 0, 0, -20, 0, 0]);
    bundle
        .targets_detail
        .targets
        .insert("hand.claws".to_owned(), TargetSlice { offset, count: 2 });

    let make_piece = |slot: &str, id: &str| {
        let piece = WardrobePiece {
            id: id.to_owned(),
            slot: slot.to_owned(),
            mirror: false,
            fit: Default::default(),
            attach: None,
            tintable: false,
            default_tint: None,
            positions: vec![
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
            material: PieceMaterial {
                base_color: [0.3, 0.2, 0.2, 1.0],
                metallic: 0.0,
                roughness: 0.8,
                double_sided: true,
                texture: None,
            },
        };
        let entry = WardrobeIndexEntry {
            id: id.to_owned(),
            slot: slot.to_owned(),
            label: id.to_owned(),
            file: format!("{slot}/{id}.glb"),
            meta: None,
            mirror: false,
            tags: Vec::new(),
            tris: 2,
            fit: None,
            attach: None,
            tintable: false,
            default_tint: None,
        };
        (entry, piece)
    };
    for (slot, id) in [
        ("horns", "curved-horns"),
        ("wings", "bat-wings"),
        ("tail", "devil-tail"),
    ] {
        let (entry, piece) = make_piece(slot, id);
        assert_eq!(
            is_head_mounted_piece(&piece),
            slot == "horns",
            "only horns should be classified head-mounted"
        );
        bundle.wardrobe.pieces.push(entry);
        bundle.wardrobe_pieces.push(piece);
    }

    let mut recipe = CharacterRecipe::default();
    recipe.wardrobe.insert("hair".to_owned(), "box".to_owned());
    recipe
        .wardrobe
        .insert("horns".to_owned(), "curved-horns".to_owned());
    recipe
        .wardrobe
        .insert("wings".to_owned(), "bat-wings".to_owned());
    recipe
        .wardrobe
        .insert("tail".to_owned(), "devil-tail".to_owned());

    let base = bundle.assemble(&recipe, options()).unwrap();
    recipe
        .params
        .insert("body.handClaws".to_owned(), serde_json::json!(1.0));
    let clawed = bundle.assemble(&recipe, options()).unwrap();

    // `body.handClaws = 1.0` displaces left & right hand vertices outward along ±X
    // while leaving head/torso vertices untouched.
    let dx_l = clawed.body.positions[9 * 3] - base.body.positions[9 * 3];
    let dx_r = clawed.body.positions[13 * 3] - base.body.positions[13 * 3];
    assert!(dx_l > 0.015, "left hand should extend +X: dx_l={dx_l:.4}");
    assert!(dx_r < -0.015, "right hand should extend -X: dx_r={dx_r:.4}");
    assert!((clawed.body.positions[5 * 3] - base.body.positions[5 * 3]).abs() < 1e-5);

    // Horns keep hair and mount to Head; wings mount to Spine2; tail mounts to Hips.
    let part_joint = |ch: &parahuman_core::AssembledCharacter, slot: &str| -> Option<String> {
        let part = ch
            .wardrobe
            .parts
            .iter()
            .find(|p| bundle.wardrobe_pieces[p.piece].slot == slot)?;
        Some(ch.skinning.joint_ids[usize::from(part.joints_4[0][0])].clone())
    };
    assert_eq!(
        part_joint(&clawed, "hair").as_deref(),
        Some("mixamorig:Head")
    );
    assert_eq!(
        part_joint(&clawed, "horns").as_deref(),
        Some("mixamorig:Head")
    );
    assert_eq!(
        part_joint(&clawed, "wings").as_deref(),
        Some("mixamorig:Spine2")
    );
    assert_eq!(
        part_joint(&clawed, "tail").as_deref(),
        Some("mixamorig:Hips")
    );

    // Headless FPS mode hides horns (head-mounted) while keeping wings and tail.
    let headless = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                headless: true,
                ..options()
            },
        )
        .unwrap();
    assert!(part_joint(&headless, "horns").is_none());
    assert!(part_joint(&headless, "wings").is_some());
    assert!(part_joint(&headless, "tail").is_some());
}

fn synthetic_skin_lines_aspack(size: u32, rgb: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let header = serde_json::to_vec(&serde_json::json!({
        "schema": "aspack/1",
        "rawBytes": rgb.len(),
        "chunks": { "lines": { "offset": 0, "length": rgb.len() } },
        "meta": {
            "kind": "skin-lines",
            "name": "synth-lines",
            "size": size,
            "channels": 3,
            "neutral": 128
        }
    }))
    .unwrap();
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(rgb).unwrap();
    let payload = enc.finish().unwrap();
    let mut out = b"ASPK".to_vec();
    out.extend_from_slice(&[1, 0, 0, 0]);
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&payload);
    out
}

#[test]
fn skin_lines_pack_loads_and_modulates_by_muscle_fat_age_without_hue_shift() {
    let mut files = parahuman_core::synthetic::bundle_files();
    // 4×4 RGB skin-lines pack: pixel (0,0) = dark line (80), (1,0) = highlight (166), rest = neutral (128).
    let mut lines_rgb = vec![128u8; 4 * 4 * 3];
    lines_rgb[0..3].copy_from_slice(&[80, 80, 80]);
    lines_rgb[3..6].copy_from_slice(&[166, 166, 166]);
    files.insert(
        "packs/skin-lines.aspack".to_owned(),
        synthetic_skin_lines_aspack(4, &lines_rgb),
    );
    let bundle = ParahumanBundle::load(|rel| files.get(rel)).expect("load bundle with skin-lines");
    let pack = bundle
        .skin_lines
        .as_ref()
        .expect("skin-lines.aspack loaded");
    assert_eq!(pack.size, 4);
    assert_eq!(pack.neutral, 128);

    // Flat mode skips skin-lines; styled & amiga-pixel apply them modulated by muscle/fat/age.
    let mut r_flat = CharacterRecipe::default();
    r_flat
        .params
        .insert("style.skinTone".to_owned(), serde_json::json!("#a82824"));
    r_flat
        .params
        .insert("body.muscle".to_owned(), serde_json::json!(0.95));
    r_flat
        .params
        .insert("body.heroicMuscle".to_owned(), serde_json::json!(0.80));
    r_flat
        .params
        .insert("body.fat".to_owned(), serde_json::json!(0.15));
    r_flat.face_layers.skin_mode = "flat".to_owned();
    let tex_flat = bundle.compose_skin(&r_flat, 4).unwrap();
    assert_eq!(&tex_flat.rgba[0..3], &[0xa8, 0x28, 0x24]);

    let mut r_ripped = r_flat.clone();
    r_ripped.face_layers.skin_mode = "styled".to_owned();
    let tex_ripped = bundle.compose_skin(&r_ripped, 4).unwrap();
    // Dark line pixel darkened, highlight brightened, neutral untouched, pure crimson hue preserved.
    assert!(tex_ripped.rgba[0] < 0xa8 - 25);
    assert!(tex_ripped.rgba[4] > 0xa8 + 15);
    assert_eq!(&tex_ripped.rgba[8..11], &[0xa8, 0x28, 0x24]);
    assert!(
        tex_ripped.rgba[0] > tex_ripped.rgba[1] * 3 && tex_ripped.rgba[0] > tex_ripped.rgba[2] * 3,
        "crimson hue must stay pure: {:?}",
        &tex_ripped.rgba[0..3]
    );

    // Soft/heavy build has weaker anatomical line contrast than muscular lean build.
    let mut r_soft = r_ripped.clone();
    r_soft
        .params
        .insert("body.muscle".to_owned(), serde_json::json!(0.30));
    r_soft
        .params
        .insert("body.heroicMuscle".to_owned(), serde_json::json!(0.0));
    r_soft
        .params
        .insert("body.fat".to_owned(), serde_json::json!(0.80));
    let tex_soft = bundle.compose_skin(&r_soft, 4).unwrap();
    assert!(
        tex_ripped.rgba[0] < tex_soft.rgba[0],
        "ripped build ({}) must darken line more than soft build ({})",
        tex_ripped.rgba[0],
        tex_soft.rgba[0]
    );

    // Non-human olive & slate hues stay pure in amiga-pixel mode.
    for (hex, check) in [
        (
            "#5a7a42",
            Box::new(|px: &[u8]| px[1] > px[0] && px[1] > px[2]) as Box<dyn Fn(&[u8]) -> bool>,
        ),
        (
            "#6c7078",
            Box::new(|px: &[u8]| {
                let hi = px[0].max(px[1]).max(px[2]);
                let lo = px[0].min(px[1]).min(px[2]);
                hi - lo <= 14
            }),
        ),
    ] {
        let mut r = r_ripped.clone();
        r.params
            .insert("style.skinTone".to_owned(), serde_json::json!(hex));
        r.face_layers.skin_mode = "amiga-pixel".to_owned();
        let tex = bundle.compose_skin(&r, 4).unwrap();
        assert!(
            check(&tex.rgba[0..3]),
            "{hex} dark line shifted hue: {:?}",
            &tex.rgba[0..3]
        );
    }

    // skin_texture_key hashes muscle, heroicMuscle, fat, and age.
    let mut r_aged = r_ripped.clone();
    r_aged
        .params
        .insert("body.age".to_owned(), serde_json::json!(0.90));
    assert_ne!(
        skin_texture_key(&r_ripped, 64),
        skin_texture_key(&r_soft, 64)
    );
    assert_ne!(
        skin_texture_key(&r_ripped, 64),
        skin_texture_key(&r_aged, 64)
    );
}

#[test]
fn body_skin_overlay_slot_supports_blend_modes_aliases_and_stays_independent_of_complexion() {
    use std::collections::BTreeMap;

    let mut bundle = load();

    // 2×2 RGBA PNG helper where only pixel (0,0) is opaque and the rest are transparent.
    let top_left_png = |rgba: [u8; 4]| -> Vec<u8> {
        let mut px = vec![0u8; 16];
        px[0..4].copy_from_slice(&rgba);
        encode_png_rgba(2, 2, &px)
    };

    let mut ov: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    ov.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-overlay/1",
            "facesIndex": "faces/index.json"
        }))
        .unwrap(),
    );
    ov.insert(
        "faces/index.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-faces-index/1",
            "layers": [
                {
                    "id": "troll-crags",
                    "slot": "bodySkin",
                    "label": "Troll Crags",
                    "file": "body_skin/troll-crags.png",
                    "blendMode": "shade-ratio"
                },
                {
                    "id": "woad-tattoos",
                    "slot": "skinDetail",
                    "label": "Woad Tattoos",
                    "file": "body_skin/woad-tattoos.png",
                    "blendMode": "tint-alpha",
                    "defaultTint": "#2040a0"
                },
                {
                    "id": "obsidian-hide",
                    "slot": "body_skin",
                    "label": "Obsidian Hide",
                    "file": "body_skin/obsidian-hide.png",
                    "blendMode": "replace"
                },
                {
                    "id": "face-scar",
                    "slot": "complexion",
                    "label": "Face Scar",
                    "file": "complexion/face-scar.png",
                    "blendMode": "replace"
                }
            ]
        }))
        .unwrap(),
    );
    // Full-body 2×2 PNGs for bodySkin layers; top-left-only PNG for face complexion.
    ov.insert(
        "faces/body_skin/troll-crags.png".to_owned(),
        minimal_rgba_png([64, 64, 64, 255]),
    );
    ov.insert(
        "faces/body_skin/woad-tattoos.png".to_owned(),
        minimal_rgba_png([255, 255, 255, 255]),
    );
    ov.insert(
        "faces/body_skin/obsidian-hide.png".to_owned(),
        minimal_rgba_png([34, 38, 44, 255]),
    );
    ov.insert(
        "faces/complexion/face-scar.png".to_owned(),
        top_left_png([210, 40, 40, 255]),
    );
    bundle
        .extend_with_overlay(|rel| ov.get(rel).cloned())
        .expect("merge bodySkin overlay");

    // Recipe JSON accepts both `bodySkin`/`bodySkinColor` and `skinDetail`/`skinDetailColor`.
    let parsed_alias: CharacterRecipe = serde_json::from_value(serde_json::json!({
        "schema": "parahuman/1",
        "params": { "style.skinTone": "#808080" },
        "faceLayers": {
            "skinMode": "flat",
            "skinDetail": "woad-tattoos",
            "skinDetailColor": "#10c050",
            "complexion": "face-scar"
        }
    }))
    .unwrap();
    assert_eq!(parsed_alias.face_layers.body_skin, "woad-tattoos");
    assert_eq!(parsed_alias.face_layers.body_skin_color, "#10c050");

    // 1) `shade-ratio` darkens base `#808080` (128) by 64/128 -> 64 on body pixels,
    //    while `complexion` composites independently on top at pixel (0,0).
    let mut r_shade = CharacterRecipe::default();
    r_shade
        .params
        .insert("style.skinTone".to_owned(), serde_json::json!("#808080"));
    r_shade.face_layers.skin_mode = "flat".to_owned();
    r_shade.face_layers.body_skin = "troll-crags".to_owned();
    r_shade.face_layers.complexion = "face-scar".to_owned();
    let tex_shade = bundle.compose_skin(&r_shade, 2).unwrap();
    assert_eq!(
        &tex_shade.rgba[0..3],
        &[210, 40, 40],
        "face complexion sits cleanly over bodySkin"
    );
    assert_eq!(
        &tex_shade.rgba[4..7],
        &[64, 64, 64],
        "bodySkin shade-ratio modulates body skin"
    );

    // 2) `tint-alpha` uses `bodySkinColor` (and falls back to `defaultTint`).
    let tex_tint = bundle.compose_skin(&parsed_alias, 2).unwrap();
    assert_eq!(&tex_tint.rgba[0..3], &[210, 40, 40]);
    assert_eq!(&tex_tint.rgba[4..7], &[0x10, 0xc0, 0x50]);

    // 3) `replace` writes exact RGB onto body pixels.
    let mut r_replace = r_shade.clone();
    r_replace.face_layers.body_skin = "obsidian-hide".to_owned();
    let tex_replace = bundle.compose_skin(&r_replace, 2).unwrap();
    assert_eq!(&tex_replace.rgba[0..3], &[210, 40, 40]);
    assert_eq!(&tex_replace.rgba[4..7], &[34, 38, 44]);

    // 4) `skin_texture_key` distinguishes `bodySkin` and `bodySkinColor`.
    let mut r_no_body = r_shade.clone();
    r_no_body.face_layers.body_skin.clear();
    assert_ne!(
        skin_texture_key(&r_no_body, 64),
        skin_texture_key(&r_shade, 64)
    );
    let mut r_alt_tint = parsed_alias.clone();
    r_alt_tint.face_layers.body_skin_color = "#e03090".to_owned();
    assert_ne!(
        skin_texture_key(&parsed_alias, 64),
        skin_texture_key(&r_alt_tint, 64)
    );

    // 5) Later overlay overriding `troll-crags` under slot alias `"body_skin"`
    //    replaces the earlier `"bodySkin"` entry and invalidates the cache.
    let mut ov2: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    ov2.insert(
        "faces/index.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-faces-index/1",
            "layers": [{
                "id": "troll-crags",
                "slot": "body_skin",
                "label": "Overridden Crags",
                "file": "body_skin/troll-crags.png",
                "blendMode": "replace"
            }]
        }))
        .unwrap(),
    );
    ov2.insert(
        "faces/body_skin/troll-crags.png".to_owned(),
        minimal_rgba_png([12, 99, 144, 255]),
    );
    bundle
        .extend_with_overlay(|rel| ov2.get(rel).cloned())
        .expect("override bodySkin across slot aliases");
    let tex_ov2 = bundle.compose_skin(&r_shade, 2).unwrap();
    assert_eq!(&tex_ov2.rgba[4..7], &[12, 99, 144]);

    // 6) Smooth downsampling (`nearest = false`) of mixed-alpha bodySkin PNGs
    //    must weight RGB by alpha so transparent black pixels never darken a
    //    light tattoo, scar, or highlight (Den #11976 finding R11976-1).
    let mut ov_sparse: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    ov_sparse.insert(
        "faces/index.json".to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schema": "parahuman-faces-index/1",
            "layers": [
                {
                    "id": "sparse-replace",
                    "slot": "bodySkin",
                    "label": "Sparse White Scar (Replace)",
                    "file": "body_skin/sparse-white.png",
                    "blendMode": "replace"
                },
                {
                    "id": "sparse-tint",
                    "slot": "bodySkin",
                    "label": "Sparse Tattoo (Tint-Alpha)",
                    "file": "body_skin/sparse-white.png",
                    "blendMode": "tint-alpha",
                    "defaultTint": "#ffffff"
                },
                {
                    "id": "sparse-shade",
                    "slot": "bodySkin",
                    "label": "Sparse Highlight (Shade-Ratio)",
                    "file": "body_skin/sparse-white.png",
                    "blendMode": "shade-ratio"
                }
            ]
        }))
        .unwrap(),
    );
    // 2×2 source with 1 opaque white pixel + 3 transparent black pixels -> downsampled to 1×1.
    ov_sparse.insert(
        "faces/body_skin/sparse-white.png".to_owned(),
        top_left_png([255, 255, 255, 255]),
    );
    bundle
        .extend_with_overlay(|rel| ov_sparse.get(rel).cloned())
        .expect("merge sparse-alpha bodySkin layers");

    for (id, color, expected) in [
        ("sparse-replace", "", [160u8, 160, 160]),
        ("sparse-tint", "#ffffff", [160, 160, 160]),
        ("sparse-shade", "", [160, 160, 160]),
    ] {
        let mut r = CharacterRecipe::default();
        r.params
            .insert("style.skinTone".to_owned(), serde_json::json!("#808080"));
        r.face_layers.skin_mode = "flat".to_owned();
        r.face_layers.nearest = false;
        r.face_layers.body_skin = id.to_owned();
        r.face_layers.body_skin_color = color.to_owned();
        let tex = bundle.compose_skin(&r, 1).unwrap();
        assert_eq!(
            &tex.rgba[0..3],
            &expected,
            "{id} smooth downsample over #808080 must brighten to {:?}, got {:?}",
            expected,
            &tex.rgba[0..3]
        );
    }
}

#[test]
fn unavailable_gnm_identity_is_reported_on_an_mpfb_only_bundle() {
    let bundle = load();
    let mut recipe = CharacterRecipe::default();
    recipe
        .params
        .insert("frame.basis".into(), serde_json::json!("gnm-fit-absent"));
    let c = bundle.assemble(&recipe, options()).unwrap();
    assert!(c.warnings.iter().any(|w| w.contains("gnm-fit-absent")));
    assert!(!c.body.positions.is_empty());
}

#[test]
fn crunch_is_an_optional_material_on_the_same_carrier() {
    use parahuman_core::crunch::{bake, Settings};
    let bundle = load();
    let ch = bundle
        .assemble(&CharacterRecipe::default(), options())
        .unwrap();
    let field = bake(&bundle, &ch, ch.first_person_anchors()).unwrap();
    assert!(!field.rows.is_empty());
    let atlas = field.pack();
    assert_eq!(atlas.palette.len(), field.rows.len() * 3);
    for (i, row) in field.rows.iter().enumerate() {
        let [x, y, z] = [0, 1, 2].map(|k| row[k].floor() as i32);
        let [a, b, c] =
            [0, 1, 2].map(|k| ((row[k] / 4.).floor() as i32 + atlas.offset[k]) as usize);
        let page = atlas.pages[a + atlas.size[0] as usize * (b + atlas.size[1] as usize * c)][0];
        let address = 64 * (page - 1) as usize + ((x & 3) + 4 * (y & 3) + 16 * (z & 3)) as usize;
        assert_eq!(atlas.samples[address], (i + 1) as u32);
    }
    let cfg = Settings::default();
    let params = atlas.uniforms(&field.face, cfg);
    assert_eq!(params[8], [0.07, 0.48, 0.48, 0.]);
    assert_eq!(params[7], [0.24, 0.68, 0., 0.]);
    assert_eq!(params[3], [5., 5., 0.75, 0.78]);
}
