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
    NpcArchetype, ParahumanBundle, Side, WardrobePiece, EXPRESSION_NAMES,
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
                beard_color_hex: None,
                build_expressions: false,
                waist_surface: None,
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
