#[cfg(feature = "fs")]
use std::path::PathBuf;

use parahuman_core::{
    generate_npc, CharacterRecipe, FacesIndex, GarmentsIndex, NpcArchetype, PortraitAnimController,
    PortraitMood, WardrobeIndex,
};
#[cfg(feature = "fs")]
use parahuman_core::{AssembleOptions, Gender, Lod, ParahumanBundle, EXPRESSION_NAMES};

#[test]
fn portrait_controller_ticks_blinks_talk_and_eye_dart() {
    let mut ctrl = PortraitAnimController::new(12345);
    ctrl.set_mood(PortraitMood::Happy);
    ctrl.auto_blink = true;
    ctrl.talk_preview = true;
    ctrl.eye_dart = true;

    let mut saw_blink = false;
    let mut saw_talk = false;
    let mut saw_gaze = false;
    for _ in 0..300 {
        let f = ctrl.tick(1.0 / 60.0);
        assert!(f.weights[4] >= 0.84, "smile base mood should persist");
        assert!(f.eye_look.yaw_deg.abs() <= 26.0);
        assert!(f.eye_look.pitch_deg.abs() <= 16.0);
        if f.weights[0] > 0.5 && f.weights[1] > 0.5 {
            saw_blink = true;
        }
        if f.weights[2] > 0.2 {
            saw_talk = true;
        }
        if f.eye_look.yaw_deg.abs() > 1.0 {
            saw_gaze = true;
        }
    }
    assert!(saw_blink, "expected at least one natural blink in 5s");
    assert!(saw_talk, "expected talk lip-sync motion");
    assert!(saw_gaze, "expected idle eye dart");
}

#[test]
fn seeded_npc_generator_is_deterministic_and_binary_gendered() {
    let faces = FacesIndex::default();
    let garments = GarmentsIndex::default();
    let wardrobe = WardrobeIndex::default();
    let a = generate_npc(777, NpcArchetype::Guard, None, &faces, &garments, &wardrobe);
    let b = generate_npc(777, NpcArchetype::Guard, None, &faces, &garments, &wardrobe);
    assert_eq!(a.cache_key(), b.cache_key());
    assert_eq!(a.gender, b.gender);
    let g = a.gender_scalar();
    assert!(g == 0.0 || g == 1.0, "gender must be strictly binary");

    let json = serde_json::to_string(&a).unwrap();
    assert!(
        json.len() < 2048,
        "recipe DNA should stay ~1 KB (got {} bytes)",
        json.len()
    );
    let roundtrip: CharacterRecipe = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip.schema, "parahuman/1");
}

#[cfg(feature = "fs")]
#[test]
fn bundle_end_to_end_when_present() {
    let dir = std::env::var("PARAHUMAN_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data"));
    if !dir.join("manifest.json").exists() {
        eprintln!(
            "Skipping live bundle integration test (no manifest.json at {})",
            dir.display()
        );
        return;
    }

    let bundle = ParahumanBundle::open_dir(&dir).expect("load bundle");
    #[cfg(feature = "verify")]
    {
        let verified = bundle.verify_checksums(&dir).expect("verify sha256s");
        assert!(verified >= 6);
    }
    assert!(
        bundle.bone_map.joints.len() >= 22,
        "expected at least 22 Mixamo joints, got {}",
        bundle.bone_map.joints.len()
    );
    assert_eq!(bundle.bone_map.joints[0].id, "mixamorig:Hips");
    assert!(
        bundle.bone_map.joint_index("mixamorig:LeftEye").is_some()
            && bundle.bone_map.joint_index("mixamorig:RightEye").is_some(),
        "fresh export should carry optional eye joints"
    );
    let gpack = bundle
        .garments_pack
        .as_ref()
        .expect("fresh export should include packs/garments.aspack");
    assert!(
        gpack.garments.len() >= 15,
        "expected canonical garment templates, got {}",
        gpack.garments.len()
    );

    let recipe = generate_npc(
        42,
        NpcArchetype::Adventurer,
        Some(Gender::Female),
        &bundle.faces,
        &bundle.garments,
        &bundle.wardrobe,
    );

    // Medium LOD with all 8 blendshapes + 512x512 composited skin texture
    let med = bundle
        .assemble(&recipe, AssembleOptions::default())
        .expect("assemble medium");
    assert_eq!(med.body.lod, Lod::Medium);
    assert_eq!(med.body.positions.len() / 3, bundle.mesh.render_verts);
    assert_eq!(med.skinning.joint_ids.len(), bundle.bone_map.joints.len());
    assert_eq!(med.skinning.joints_4.len(), bundle.mesh.render_verts);
    assert!(med.eyes.sclera.vertex_count() > 0 && med.eyes.iris.vertex_count() > 0);
    let iris_tex = med.iris_texture.as_ref().expect("iris texture composited");
    assert_eq!(iris_tex.width, 128);
    assert_eq!(iris_tex.height, 128);
    assert!(
        !med.garments.rigid.is_empty(),
        "NPC recipe with garment_textures should fit rigid garments by default"
    );
    assert!(med.garments.soft.is_empty());
    for w in &med.skinning.weights_4 {
        let sum = w[0] + w[1] + w[2] + w[3];
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "4-weight sum must be 1.0, got {sum}"
        );
    }

    let expr = med.expressions.as_ref().expect("expressions built");
    assert_eq!(expr.targets.len(), EXPRESSION_NAMES.len());
    for (i, t) in expr.targets.iter().enumerate() {
        assert_eq!(t.name, EXPRESSION_NAMES[i]);
        let max_d = t.deltas.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_d > 0.002,
            "expression {} had near-zero displacement ({max_d})",
            t.name
        );
        assert!(t.deltas.iter().all(|v| v.is_finite()));
    }

    let tex = med.skin_texture.as_ref().expect("skin texture composited");
    assert_eq!(tex.width, 512);
    assert_eq!(tex.height, 512);
    assert_eq!(tex.rgba.len(), 512 * 512 * 4);

    // Exercise facial_hair + 3D beard + belt + bracers against the real bundle when present
    if let Some(beard) = bundle.wardrobe.by_slot("beard").first() {
        let mut bearded = generate_npc(
            99,
            NpcArchetype::Guard,
            Some(Gender::Male),
            &bundle.faces,
            &bundle.garments,
            &bundle.wardrobe,
        );
        bearded
            .wardrobe
            .insert("beard".to_owned(), beard.id.clone());
        if let Some(fh) = bundle.faces.by_slot("facial_hair").first() {
            bearded.face_layers.facial_hair = fh.id.clone();
        }
        bearded.face_layers.facial_hair_color = "#7a3b1e".to_owned();
        let built = bundle
            .assemble(&bearded, AssembleOptions::default())
            .expect("assemble bearded guard");
        let beard_part = built
            .wardrobe
            .parts
            .iter()
            .find(|p| bundle.wardrobe_pieces[p.piece].slot == "beard")
            .expect("beard part fitted");
        assert_eq!(beard_part.tint_srgb, Some([0x7a, 0x3b, 0x1e]));
        assert_eq!(beard_part.morph_targets.len(), 8);
    }

    // Exercise cuirass + cloak rigid-by-default vs opt-in soft-slot extraction on live bundle
    let mut hero = recipe.clone();
    hero.garment_textures
        .insert("armor".to_owned(), "amiga-fluted-steel".to_owned());
    hero.garment_textures
        .insert("cloak".to_owned(), "amiga-nordic-fur".to_owned());
    let hero_rigid = bundle
        .assemble(&hero, AssembleOptions::default())
        .expect("assemble hero with armor + cloak rigid");
    assert!(hero_rigid.garments.rigid.iter().any(|g| g.id == "cuirass"));
    assert!(hero_rigid
        .garments
        .rigid
        .iter()
        .any(|g| g.garment == "cloak"));
    assert!(hero_rigid.garments.soft.is_empty());
    assert!(!hero_rigid.garments.waist_surface.is_empty());

    hero.soft_slots = vec!["cloak".to_owned()];
    let hero_soft = bundle
        .assemble(&hero, AssembleOptions::default())
        .expect("assemble hero with soft cloak");
    assert!(!hero_soft
        .garments
        .rigid
        .iter()
        .any(|g| g.garment == "cloak"));
    assert_eq!(hero_soft.garments.soft.len(), 1);
    assert_eq!(hero_soft.garments.soft[0].garment, "cloak");
    assert!(!hero_soft.garments.soft[0].attachments.is_empty());

    // Low LOD crowd assembly
    let low = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Low,
                build_expressions: false,
                compose_skin_size: None,
                headless: false,
                ..AssembleOptions::default()
            },
        )
        .expect("assemble low");
    assert_eq!(low.body.lod, Lod::Low);
    assert!(
        low.body.indices.len() / 3 < 6000,
        "low LOD should be compact crowd polycount"
    );
    assert_eq!(low.skinning.joints_4.len(), low.body.positions.len() / 3);

    // Skull-measured hair stays seated on crown_y across small and large heads.
    if let Some(hair_entry) = bundle
        .wardrobe
        .find("hair", "swept-blond-hero-amiga")
        .or_else(|| bundle.wardrobe.find("hair", "swept-blond-hero"))
        .or_else(|| bundle.wardrobe.by_slot("hair").first().copied())
    {
        let mut head_heights = Vec::new();
        for (label, head_size, proportions) in
            [("small", 0.86f64, 0.15f64), ("large", 1.14f64, 0.50f64)]
        {
            let mut r = generate_npc(
                7,
                NpcArchetype::Adventurer,
                Some(Gender::Female),
                &bundle.faces,
                &bundle.garments,
                &bundle.wardrobe,
            );
            r.params
                .insert("frame.headSize".to_owned(), head_size.into());
            r.params
                .insert("body.proportions".to_owned(), proportions.into());
            r.wardrobe.remove("helmet");
            r.wardrobe.remove("hat");
            r.wardrobe.insert("hair".to_owned(), hair_entry.id.clone());
            let built = bundle
                .assemble(
                    &r,
                    AssembleOptions {
                        lod: Lod::Medium,
                        build_expressions: false,
                        compose_skin_size: None,
                        headless: false,
                        ..AssembleOptions::default()
                    },
                )
                .expect("assemble head-size check");
            let hair_part = built
                .wardrobe
                .parts
                .iter()
                .find(|p| bundle.wardrobe_pieces[p.piece].slot == "hair")
                .expect("hair fitted");
            let crown_y = built.landmarks.bounds_max[1];
            head_heights.push(built.landmarks.head_size_m[1]);
            let hair_max_y = hair_part
                .positions
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| p[1])
                .fold(f32::NEG_INFINITY, f32::max);
            let delta = hair_max_y - crown_y;
            assert!(
                (-0.008..=0.014).contains(&delta),
                "{label} head (headSize={head_size}, proportions={proportions}, wig={}): hair max_y={hair_max_y:.4} vs crown_y={crown_y:.4} (delta={delta:+.4} m)",
                hair_entry.id
            );
        }
        assert!(
            head_heights[1] > head_heights[0] + 0.02,
            "expected large head ({:.4}) to be noticeably taller than small head ({:.4})",
            head_heights[1],
            head_heights[0]
        );
    }

    // Exercise the 5 new garments.aspack templates (`tunic:folded`, `shirt:folded`,
    // `cloak:coat`, `cloak:waistcoat`, `cloak:apron`) at Low and Medium LODs.
    for &(top, cloak, expect_top, expect_cloak) in &[
        ("shirt", "coat", "shirt:folded", "cloak:coat"),
        ("tunic", "waistcoat", "tunic:folded", "cloak:waistcoat"),
        ("shirt", "apron", "shirt:folded", "cloak:apron"),
    ] {
        for lod in [Lod::Medium, Lod::Low] {
            let mut r = CharacterRecipe::default();
            r.params.insert("outfit.top".to_owned(), top.into());
            r.params
                .insert("outfit.neckline".to_owned(), "folded".into());
            r.params
                .insert("outfit.bottom".to_owned(), "trousers".into());
            r.params.insert("outfit.cloak".to_owned(), cloak.into());
            let built = bundle
                .assemble(
                    &r,
                    AssembleOptions {
                        lod,
                        build_expressions: false,
                        compose_skin_size: None,
                        headless: false,
                        ..AssembleOptions::default()
                    },
                )
                .expect("assemble new garment templates");
            let top_g = built
                .garments
                .rigid
                .iter()
                .find(|g| g.id == expect_top)
                .unwrap_or_else(|| panic!("expected {expect_top} at {lod:?}"));
            let cloak_g = built
                .garments
                .rigid
                .iter()
                .find(|g| g.id == expect_cloak)
                .unwrap_or_else(|| panic!("expected {expect_cloak} at {lod:?}"));
            assert!(top_g.positions.iter().all(|v| v.is_finite()));
            assert!(cloak_g.positions.iter().all(|v| v.is_finite()));
            assert!(!top_g.indices.is_empty() && !cloak_g.indices.is_empty());
        }
    }

    // Den #11614: ankle-length `skirt:long` resolves lower than knee-length `skirt`,
    // and `fit.tintable` hairpieces receive `style.hairColor`.
    if gpack.garments.contains_key("skirt:long") {
        let mut short_r = CharacterRecipe::default();
        short_r
            .params
            .insert("outfit.bottom".to_owned(), "skirt".into());
        let short_built = bundle
            .assemble(
                &short_r,
                AssembleOptions {
                    lod: Lod::Medium,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .expect("assemble knee-length skirt");
        let short_min_y = short_built
            .garments
            .rigid
            .iter()
            .find(|g| g.id == "skirt")
            .expect("skirt shell")
            .positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p[1])
            .fold(f32::INFINITY, f32::min);

        let mut long_r = CharacterRecipe::default();
        long_r
            .params
            .insert("outfit.bottom".to_owned(), "long-skirt".into());
        let long_built = bundle
            .assemble(
                &long_r,
                AssembleOptions {
                    lod: Lod::Medium,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .expect("assemble ankle-length skirt");
        let long_min_y = long_built
            .garments
            .rigid
            .iter()
            .find(|g| g.id == "skirt:long")
            .expect("skirt:long shell")
            .positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p[1])
            .fold(f32::INFINITY, f32::min);
        assert!(
            long_min_y < short_min_y - 0.15 && long_min_y < 0.30,
            "expected skirt:long hem ({long_min_y:.3}) near ankle and well below skirt ({short_min_y:.3})"
        );
    }

    if let Some(tint_hair) = bundle
        .wardrobe_pieces
        .iter()
        .find(|p| p.slot == "hair" && p.fit.tintable)
    {
        let mut hr = CharacterRecipe::default();
        hr.params
            .insert("style.hairColor".to_owned(), "#7c3b20".into());
        hr.wardrobe.insert("hair".to_owned(), tint_hair.id.clone());
        let built = bundle
            .assemble(
                &hr,
                AssembleOptions {
                    lod: Lod::Medium,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .expect("assemble tintable hair");
        let part = built
            .wardrobe
            .parts
            .iter()
            .find(|p| bundle.wardrobe_pieces[p.piece].slot == "hair")
            .expect("fitted hair part");
        assert_eq!(part.tint_srgb, Some([0x7c, 0x3b, 0x20]));
    }

    // Phase 2: verify dual-UV v2 + uv_v1 chunks unpack cleanly on canonical pattern shells.
    if let Some(tunic_long) = gpack.garments.get("tunic:long") {
        assert_eq!(tunic_long.uv_layout, "v2");
        assert!(
            tunic_long.medium.uv_v1.is_some() && tunic_long.low.uv_v1.is_some(),
            "v2 pattern shell tunic:long should carry legacy uv_v1 fallback at both LODs"
        );
    }

    // Den #11651: verify headless FPS mode on real MPFB2 Medium and proxy-low LODs.
    for lod in [Lod::Low, Lod::Medium] {
        let full = bundle
            .assemble(
                &hero,
                AssembleOptions {
                    lod,
                    build_expressions: true,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .expect("full hero assemble");
        let headless = bundle
            .assemble(
                &hero,
                AssembleOptions {
                    lod,
                    build_expressions: true,
                    compose_skin_size: None,
                    headless: true,
                    ..AssembleOptions::default()
                },
            )
            .expect("headless hero assemble");
        assert!(!headless.body.indices.is_empty());
        assert!(headless.body.indices.len() < full.body.indices.len());
        assert_eq!(headless.body.indices, full.headless_body_indices());
        assert_eq!(headless.body.positions.len(), full.body.positions.len());
        for tri in headless.body.indices.as_chunks::<3>().0 {
            for &idx in tri {
                let r = headless.body.regions[idx as usize];
                assert!(
                    r != parahuman_core::REGION_HEAD && r != parahuman_core::REGION_NECK,
                    "real bundle {lod:?} headless triangle touched region {r}"
                );
            }
        }
        assert!(headless.eyes.is_empty());
        assert!(headless.expressions.is_none());
        let anchor = headless.eye_anchor_rest();
        let h = headless.landmarks.bounds_max[1] - headless.landmarks.bounds_min[1];
        assert!(
            anchor[1] >= 0.85 * h && anchor[1] <= 0.98 * h,
            "real bundle {lod:?} eye_anchor_rest.y={:.4} out of range for H={h:.4}",
            anchor[1]
        );
    }

    // Den #11653: verify face-landmark eyewear fitter on real MPFB2 female & male heads.
    {
        use parahuman_core::wardrobe::{fit_wardrobe, BodyRest, PieceMaterial, WardrobePiece};
        use parahuman_core::{CharacterRecipe, WardrobeFitSpec};

        let raw_positions = vec![
            [-0.5, -0.185, 0.454],
            [0.5, -0.185, 0.454],
            [0.5, 0.185, 0.454],
            [-0.5, 0.185, 0.454],
            [-0.5, -0.285, -0.454],
            [0.5, -0.285, -0.454],
            [0.5, 0.050, -0.454],
            [-0.5, 0.050, -0.454],
        ];
        let raw_aspect = (0.185 - (-0.285)) / (0.5 - (-0.5));
        let specs = [WardrobePiece {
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
        }];

        for (label, gender, age, head_size) in
            [("female", 0.0, 0.32, 1.06), ("male", 1.0, 0.58, 0.94)]
        {
            let mut r = CharacterRecipe::default();
            r.params
                .insert("body.gender".to_owned(), serde_json::json!(gender));
            r.params
                .insert("body.age".to_owned(), serde_json::json!(age));
            r.params
                .insert("frame.headSize".to_owned(), serde_json::json!(head_size));
            let morph = parahuman_core::morph::evaluate_morph(
                &bundle.mesh,
                &bundle.targets_macro,
                &bundle.targets_detail,
                &r,
            );
            let assembled = bundle
                .assemble(
                    &r,
                    AssembleOptions {
                        lod: Lod::Medium,
                        build_expressions: false,
                        compose_skin_size: None,
                        headless: false,
                        ..AssembleOptions::default()
                    },
                )
                .expect("assemble for eyewear test");
            let height = assembled.landmarks.bounds_max[1] - assembled.landmarks.bounds_min[1];
            let worn = fit_wardrobe(
                &BodyRest {
                    skin: &morph.skin_positions,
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
                &specs,
                &[0],
            );
            let part = &worn.parts[0];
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
            let eye_mid = assembled.eye_anchor_rest();
            let front_rim_mid_y = 0.5 * (fy_min + fy_max);
            let depth = max[2] - min[2];
            let fitted_aspect = (max[1] - min[1]) / (max[0] - min[0]);
            assert!(
                (front_rim_mid_y - eye_mid[1]).abs() <= 0.002,
                "real {label}: front_rim_mid_y ({front_rim_mid_y:.4}) vs eye_mid.y ({:.4})",
                eye_mid[1]
            );
            assert!(
                max[2] > eye_mid[2] + 0.015,
                "real {label}: bridge max_z ({:.4}) vs eye_mid.z ({:.4})",
                max[2],
                eye_mid[2]
            );
            assert!(
                (0.11..=0.17).contains(&depth),
                "real {label}: depth ({depth:.4} m) outside 0.11..0.17 m"
            );
            assert!(
                (fitted_aspect - raw_aspect).abs() < 1e-4,
                "real {label}: aspect ratio drift ({fitted_aspect:.4} vs {raw_aspect:.4})"
            );
        }

        // Den #11655: real-bundle regression for `frame.height`/`body.fat`,
        // Low/Medium `cloak:coat` sleeve clearance over `shirt`, and `cloak:coat`
        // collar weight stabilization.
        let mut r_short_heavy = CharacterRecipe::default();
        r_short_heavy
            .params
            .insert("body.gender".to_owned(), serde_json::json!(0.0));
        r_short_heavy
            .params
            .insert("frame.height".to_owned(), serde_json::json!(1.65));
        r_short_heavy
            .params
            .insert("body.fat".to_owned(), serde_json::json!(0.85));
        r_short_heavy
            .params
            .insert("outfit.top".to_owned(), serde_json::json!("shirt"));
        r_short_heavy
            .params
            .insert("outfit.cloak".to_owned(), serde_json::json!("coat"));

        let mut r_tall_lean = r_short_heavy.clone();
        r_tall_lean
            .params
            .insert("frame.height".to_owned(), serde_json::json!(1.85));
        r_tall_lean
            .params
            .insert("body.fat".to_owned(), serde_json::json!(0.15));

        let ch_sh = bundle
            .assemble(
                &r_short_heavy,
                AssembleOptions {
                    lod: Lod::Low,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .expect("assemble short heavy");
        let ch_tl = bundle
            .assemble(
                &r_tall_lean,
                AssembleOptions {
                    lod: Lod::Low,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .expect("assemble tall lean");
        let h_sh = ch_sh.landmarks.bounds_max[1] - ch_sh.landmarks.bounds_min[1];
        let h_tl = ch_tl.landmarks.bounds_max[1] - ch_tl.landmarks.bounds_min[1];
        assert!(
            (h_sh - 1.65).abs() < 0.03,
            "frame.height=1.65 must produce ~1.65m body, got {h_sh:.4}"
        );
        assert!(
            (h_tl - 1.85).abs() < 0.03,
            "frame.height=1.85 must produce ~1.85m body, got {h_tl:.4}"
        );
        let torso_depth = |pos: &[f32], y_min: f32, h: f32| -> f32 {
            let (mut zmin, mut zmax) = (f32::INFINITY, f32::NEG_INFINITY);
            for p in pos.as_chunks::<3>().0 {
                if p[0].abs() < 0.14 && p[1] > y_min + 0.52 * h && p[1] < y_min + 0.66 * h {
                    zmin = zmin.min(p[2]);
                    zmax = zmax.max(p[2]);
                }
            }
            zmax - zmin
        };
        let d_heavy = torso_depth(&ch_sh.body.positions, ch_sh.landmarks.bounds_min[1], h_sh);
        let d_lean = torso_depth(&ch_tl.body.positions, ch_tl.landmarks.bounds_min[1], h_tl);
        assert!(
            d_heavy > d_lean + 0.015,
            "body.fat=0.85 torso depth ({d_heavy:.4}) must exceed body.fat=0.15 ({d_lean:.4})"
        );

        for lod in [Lod::Low, Lod::Medium] {
            let assembled = bundle
                .assemble(
                    &r_short_heavy,
                    AssembleOptions {
                        lod,
                        build_expressions: false,
                        compose_skin_size: None,
                        headless: false,
                        ..AssembleOptions::default()
                    },
                )
                .expect("assemble shirt + coat");
            let shirt = assembled
                .garments
                .rigid
                .iter()
                .find(|g| g.slot == "top")
                .expect("shirt");
            let coat = assembled
                .garments
                .rigid
                .iter()
                .find(|g| g.garment == "coat")
                .expect("coat");
            let j_pos = |name: &str| -> [f32; 3] {
                let idx = assembled
                    .skinning
                    .joint_ids
                    .iter()
                    .position(|id| id == name)
                    .unwrap();
                assembled.skinning.joint_rest_positions[idx]
            };
            for (arm_n, fore_n, hand_n) in [
                (
                    "mixamorig:LeftArm",
                    "mixamorig:LeftForeArm",
                    "mixamorig:LeftHand",
                ),
                (
                    "mixamorig:RightArm",
                    "mixamorig:RightForeArm",
                    "mixamorig:RightHand",
                ),
            ] {
                let arm = j_pos(arm_n);
                let fore = j_pos(fore_n);
                let hand = j_pos(hand_n);
                let u1 = [fore[0] - arm[0], fore[1] - arm[1], fore[2] - arm[2]];
                let l1 = (u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]).sqrt();
                let u2 = [hand[0] - fore[0], hand[1] - fore[1], hand[2] - fore[2]];
                let l2 = (u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]).sqrt();
                let ax = [u1[0] / l1, u1[1] / l1, u1[2] / l1];
                let e1_raw = [ax[1], -ax[0], 0.0];
                let e1_len = (e1_raw[0] * e1_raw[0] + e1_raw[1] * e1_raw[1]).sqrt();
                let e1 = [e1_raw[0] / e1_len, e1_raw[1] / e1_len, 0.0];
                let e2 = [
                    ax[1] * e1[2] - ax[2] * e1[1],
                    ax[2] * e1[0] - ax[0] * e1[2],
                    ax[0] * e1[1] - ax[1] * e1[0],
                ];
                let side_sign = arm[0].signum();
                const NB: usize = 6;
                const NS: usize = 8;
                let s_lo = 0.08f32;
                let s_hi = l1;
                let project_upper = |p: [f32; 3]| -> Option<(usize, usize, f32)> {
                    if p[0] * side_sign < 0.05 {
                        return None;
                    }
                    let v = [p[0] - arm[0], p[1] - arm[1], p[2] - arm[2]];
                    let s = v[0] * ax[0] + v[1] * ax[1] + v[2] * ax[2];
                    if s < s_lo || s > s_hi {
                        return None;
                    }
                    let rv = [v[0] - s * ax[0], v[1] - s * ax[1], v[2] - s * ax[2]];
                    let r1_sq = rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2];
                    // Exclude forearm vertices that are closer to `fore -> hand`.
                    let d2 = ((p[0] - fore[0]) * u2[0]
                        + (p[1] - fore[1]) * u2[1]
                        + (p[2] - fore[2]) * u2[2])
                        / l2;
                    let t2 = (d2 / l2).clamp(0.0, 1.0);
                    let c2 = [
                        fore[0] + t2 * u2[0],
                        fore[1] + t2 * u2[1],
                        fore[2] + t2 * u2[2],
                    ];
                    let r2_sq =
                        (p[0] - c2[0]).powi(2) + (p[1] - c2[1]).powi(2) + (p[2] - c2[2]).powi(2);
                    if r2_sq < r1_sq {
                        return None;
                    }
                    let r = r1_sq.sqrt();
                    if !(0.01..=0.16).contains(&r) {
                        return None;
                    }
                    let px = rv[0] * e1[0] + rv[1] * e1[1] + rv[2] * e1[2];
                    let py = rv[0] * e2[0] + rv[1] * e2[1] + rv[2] * e2[2];
                    let b = (((s - s_lo) / (s_hi - s_lo) * NB as f32).floor() as usize).min(NB - 1);
                    let frac = (py.atan2(px) + std::f32::consts::PI) / std::f32::consts::TAU;
                    let sec = ((frac * NS as f32).floor() as usize) % NS;
                    Some((b, sec, r))
                };
                let arm_j = assembled
                    .skinning
                    .joint_ids
                    .iter()
                    .position(|id| id == arm_n)
                    .unwrap() as u16;
                let fore_j = assembled
                    .skinning
                    .joint_ids
                    .iter()
                    .position(|id| id == fore_n)
                    .unwrap() as u16;
                let hand_j = assembled
                    .skinning
                    .joint_ids
                    .iter()
                    .position(|id| id == hand_n)
                    .unwrap() as u16;
                let is_side_sleeve = |js: [u16; 4], ws: [f32; 4]| -> bool {
                    let aw: f32 = (0..4)
                        .filter(|&k| js[k] == arm_j || js[k] == fore_j || js[k] == hand_j)
                        .map(|k| ws[k])
                        .sum();
                    aw >= 0.30
                };
                let mut sh_max = [[0.0f32; NS]; NB];
                let mut ct_min = [[f32::INFINITY; NS]; NB];
                for (v, &p) in shirt.positions.as_chunks::<3>().0.iter().enumerate() {
                    if !is_side_sleeve(shirt.joints_4[v], shirt.weights_4[v]) {
                        continue;
                    }
                    if let Some((b, sec, r)) = project_upper(p) {
                        sh_max[b][sec] = sh_max[b][sec].max(r);
                    }
                }
                for (v, &p) in coat.positions.as_chunks::<3>().0.iter().enumerate() {
                    if !is_side_sleeve(coat.joints_4[v], coat.weights_4[v]) {
                        continue;
                    }
                    if let Some((b, sec, r)) = project_upper(p) {
                        ct_min[b][sec] = ct_min[b][sec].min(r);
                    }
                }
                let mut checked = 0usize;
                for b in 0..NB {
                    for sec in 0..NS {
                        if sh_max[b][sec] > 0.0 && ct_min[b][sec].is_finite() {
                            checked += 1;
                            assert!(
                                ct_min[b][sec] > sh_max[b][sec] + 0.002,
                                "{lod:?} {arm_n} upper-arm local sector (bin={b}, sec={sec}): coat min ({:.4}) must clear shirt max ({:.4}) by >2mm",
                                ct_min[b][sec],
                                sh_max[b][sec]
                            );
                        }
                    }
                }
                assert!(
                    checked >= 20,
                    "{lod:?} {arm_n}: expected >=20 overlapping upper-arm sectors, checked {checked}"
                );
            }

            let head_idx = assembled
                .skinning
                .joint_ids
                .iter()
                .position(|id| id == "mixamorig:Head")
                .unwrap() as u16;
            let neck_idx = assembled
                .skinning
                .joint_ids
                .iter()
                .position(|id| id == "mixamorig:Neck")
                .unwrap() as u16;
            let lsh_idx = assembled
                .skinning
                .joint_ids
                .iter()
                .position(|id| id == "mixamorig:LeftShoulder")
                .unwrap() as u16;
            let rsh_idx = assembled
                .skinning
                .joint_ids
                .iter()
                .position(|id| id == "mixamorig:RightShoulder")
                .unwrap() as u16;
            let neck_y = assembled.skinning.joint_rest_positions[usize::from(neck_idx)][1];
            let mut max_head = 0.0f32;
            let mut max_neck = 0.0f32;
            let mut max_collar_sh = 0.0f32;
            for (v, p) in coat.positions.as_chunks::<3>().0.iter().enumerate() {
                let mut sh_w = 0.0f32;
                for k in 0..4 {
                    let j = coat.joints_4[v][k];
                    let w = coat.weights_4[v][k];
                    if j == head_idx {
                        max_head = max_head.max(w);
                    }
                    if j == neck_idx {
                        max_neck = max_neck.max(w);
                    }
                    if j == lsh_idx || j == rsh_idx {
                        sh_w += w;
                    }
                }
                if p[1] > neck_y + 0.025 && p[0].abs() < 0.12 {
                    max_collar_sh = max_collar_sh.max(sh_w);
                }
            }
            assert!(
                max_head < 1e-5,
                "{lod:?} coat must carry zero Head weight, got {max_head}"
            );
            assert!(
                max_neck <= 0.151,
                "{lod:?} coat Neck weight must be <= 0.15, got {max_neck}"
            );
            assert!(
                max_collar_sh <= 0.25,
                "{lod:?} coat high inner-collar Shoulder weight must be <= 0.25, got {max_collar_sh}"
            );
        }

        // Den #11659: real-bundle regression for welded coat armhole seams,
        // shirt tucked inside skirt:long, and skirt:long A-line hem flare.
        let mut r_pelisse = r_short_heavy.clone();
        r_pelisse
            .params
            .insert("outfit.bottom".to_owned(), serde_json::json!("long-skirt"));
        for lod in [Lod::Low, Lod::Medium] {
            let assembled = bundle
                .assemble(
                    &r_pelisse,
                    AssembleOptions {
                        lod,
                        build_expressions: false,
                        compose_skin_size: None,
                        headless: false,
                        ..AssembleOptions::default()
                    },
                )
                .expect("assemble shirt + skirt:long + coat");
            let skirt = assembled
                .garments
                .rigid
                .iter()
                .find(|g| g.garment == "skirt")
                .expect("skirt:long");
            let shirt = assembled
                .garments
                .rigid
                .iter()
                .find(|g| g.garment == "shirt")
                .expect("shirt");
            let coat = assembled
                .garments
                .rigid
                .iter()
                .find(|g| g.garment == "coat")
                .expect("coat");

            // 1. Skirt:long hem flares strictly wider than knee band.
            let sk_pts = skirt.positions.as_chunks::<3>().0;
            let mut y_min = f32::INFINITY;
            let mut y_max = f32::NEG_INFINITY;
            let mut cx = 0.0f32;
            for p in sk_pts {
                y_min = y_min.min(p[1]);
                y_max = y_max.max(p[1]);
                cx += p[0];
            }
            cx /= sk_pts.len() as f32;
            let span = y_max - y_min;
            let knee_rx = sk_pts
                .iter()
                .filter(|p| p[1] >= y_min + 0.35 * span && p[1] <= y_min + 0.55 * span)
                .map(|p| (p[0] - cx).abs())
                .fold(0.0f32, f32::max);
            let hem_rx = sk_pts
                .iter()
                .filter(|p| p[1] <= y_min + 0.15 * span)
                .map(|p| (p[0] - cx).abs())
                .fold(0.0f32, f32::max);
            assert!(
                hem_rx > knee_rx + 0.005,
                "{lod:?} skirt:long hem ({hem_rx:.4}) must flare wider than knee ({knee_rx:.4})"
            );

            // 2. Shirt torso is tucked cleanly inside skirt:long waistband.
            let sh_pts = shirt.positions.as_chunks::<3>().0;
            let mut sh_torso_min_y = f32::INFINITY;
            for &idx in &shirt.indices {
                let v = idx as usize;
                let flagged_sleeve = (shirt.flags[v]
                    & (parahuman_core::garments::FLAG_SLEEVE_L
                        | parahuman_core::garments::FLAG_SLEEVE_R))
                    != 0;
                if !flagged_sleeve && (sh_pts[v][0] - cx).abs() < 0.20 {
                    sh_torso_min_y = sh_torso_min_y.min(sh_pts[v][1]);
                }
            }
            assert!(
                sh_torso_min_y >= y_max - 0.08,
                "{lod:?} shirt torso ({sh_torso_min_y:.4}) must tuck inside skirt:long waistband (top={y_max:.4})"
            );

            // 3. Coat cross-component armhole seam vertices remain welded (<2mm).
            let c_pts = coat.positions.as_chunks::<3>().0;
            let nv = c_pts.len();
            let mut parent: Vec<usize> = (0..nv).collect();
            let find = |parent: &mut [usize], mut x: usize| -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            };
            let mut edge_cnt: std::collections::HashMap<(usize, usize), usize> =
                std::collections::HashMap::new();
            for tri in coat.indices.as_chunks::<3>().0 {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let e = if u < v { (u, v) } else { (v, u) };
                    *edge_cnt.entry(e).or_default() += 1;
                    let ru = find(&mut parent, u);
                    let rv = find(&mut parent, v);
                    if ru != rv {
                        parent[ru] = rv;
                    }
                }
            }
            let mut bverts = std::collections::BTreeSet::new();
            for ((u, v), cnt) in edge_cnt {
                if cnt == 1 {
                    bverts.insert(u);
                    bverts.insert(v);
                }
            }
            let arm_bv: Vec<usize> = bverts
                .into_iter()
                .filter(|&v| {
                    let p = c_pts[v];
                    (0.14..=0.28).contains(&p[0].abs()) && (1.15..=1.45).contains(&p[1])
                })
                .collect();
            let mut tight = 0usize;
            let mut torn = 0usize;
            for &v in &arm_bv {
                let rv = find(&mut parent, v);
                let mut best = f32::INFINITY;
                for &u in &arm_bv {
                    if find(&mut parent, u) == rv {
                        continue;
                    }
                    let d = ((c_pts[v][0] - c_pts[u][0]).powi(2)
                        + (c_pts[v][1] - c_pts[u][1]).powi(2)
                        + (c_pts[v][2] - c_pts[u][2]).powi(2))
                    .sqrt();
                    best = best.min(d);
                }
                if best < 0.002 {
                    tight += 1;
                } else if (0.005..0.06).contains(&best) {
                    torn += 1;
                }
            }
            assert!(
                tight >= 80 && torn <= 6,
                "{lod:?} coat armhole seams must stay welded: tight(<2mm)={tight}, torn(>=5mm)={torn}"
            );

            // 4. Coat shoulder shelf, rear upper-back yoke, and deltoid cap
            //    must settle smoothly toward the inner shirt slope while
            //    preserving positive inner-layer clearance (R11659-2).
            let find_joint = |name: &str| -> usize {
                assembled
                    .skinning
                    .joint_ids
                    .iter()
                    .position(|id| id == name)
                    .unwrap()
            };
            let spine2 = assembled.skinning.joint_rest_positions[find_joint("mixamorig:Spine2")];
            let neck = assembled.skinning.joint_rest_positions[find_joint("mixamorig:Neck")];
            let l_arm = assembled.skinning.joint_rest_positions[find_joint("mixamorig:LeftArm")];
            let l_fore =
                assembled.skinning.joint_rest_positions[find_joint("mixamorig:LeftForeArm")];
            let up_raw = [
                neck[0] - spine2[0],
                neck[1] - spine2[1],
                neck[2] - spine2[2],
            ];
            let up_len = (up_raw[0].powi(2) + up_raw[1].powi(2) + up_raw[2].powi(2)).sqrt();
            let up = [up_raw[0] / up_len, up_raw[1] / up_len, up_raw[2] / up_len];
            let rx_dot = up[0];
            let r_raw = [1.0 - rx_dot * up[0], -rx_dot * up[1], -rx_dot * up[2]];
            let r_len = (r_raw[0].powi(2) + r_raw[1].powi(2) + r_raw[2].powi(2)).sqrt();
            let right = [r_raw[0] / r_len, r_raw[1] / r_len, r_raw[2] / r_len];
            let back = [
                -(right[1] * up[2] - right[2] * up[1]),
                -(right[2] * up[0] - right[0] * up[2]),
                -(right[0] * up[1] - right[1] * up[0]),
            ];
            let to_torso = |p: [f32; 3]| -> (f32, f32, f32) {
                let d = [p[0] - spine2[0], p[1] - spine2[1], p[2] - spine2[2]];
                (
                    d[0] * right[0] + d[1] * right[1] + d[2] * right[2],
                    d[0] * up[0] + d[1] * up[1] + d[2] * up[2],
                    d[0] * back[0] + d[1] * back[1] + d[2] * back[2],
                )
            };
            let (_, neck_u, _) = to_torso(neck);
            let (_, arm_u, _) = to_torso(l_arm);

            let max_u_in = |pts: &[[f32; 3]], ax_lo: f32, ax_hi: f32| -> f32 {
                pts.iter()
                    .filter_map(|&p| {
                        let (lat, u, _) = to_torso(p);
                        let ax = lat.abs();
                        (ax >= ax_lo && ax <= ax_hi && u >= arm_u - 0.06).then_some(u)
                    })
                    .fold(f32::NEG_INFINITY, f32::max)
            };
            let max_b_in = |pts: &[[f32; 3]], ax_lo: f32, ax_hi: f32| -> f32 {
                pts.iter()
                    .filter_map(|&p| {
                        let (lat, u, b) = to_torso(p);
                        let ax = lat.abs();
                        (ax >= ax_lo && ax <= ax_hi && u >= arm_u - 0.02 && u <= neck_u + 0.09)
                            .then_some(b)
                    })
                    .fold(f32::NEG_INFINITY, f32::max)
            };

            let sh_u_loft = max_u_in(c_pts, 0.09, 0.22) - max_u_in(sh_pts, 0.09, 0.22);
            assert!(
                (0.005..=0.022).contains(&sh_u_loft),
                "{lod:?} coat shoulder loft over shirt must settle to 5..22mm, got {:.1}mm",
                sh_u_loft * 1000.0
            );

            let back_loft = max_b_in(c_pts, 0.06, 0.16) - max_b_in(sh_pts, 0.06, 0.16);
            assert!(
                (0.006..=0.025).contains(&back_loft),
                "{lod:?} coat upper-back protrusion behind shirt must settle to 6..25mm, got {:.1}mm",
                back_loft * 1000.0
            );

            // Upper-arm deltoid cap radial clearance & tailoring along LeftArm -> LeftForeArm.
            let l_arm_j = find_joint("mixamorig:LeftArm") as u16;
            let l_fore_j = find_joint("mixamorig:LeftForeArm") as u16;
            let ua = [
                l_fore[0] - l_arm[0],
                l_fore[1] - l_arm[1],
                l_fore[2] - l_arm[2],
            ];
            let l1 = (ua[0].powi(2) + ua[1].powi(2) + ua[2].powi(2)).sqrt();
            let uax = [ua[0] / l1, ua[1] / l1, ua[2] / l1];
            let arm_top_max_r = |g: &parahuman_core::FittedGarment| -> f32 {
                g.positions
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .enumerate()
                    .filter_map(|(v, &p)| {
                        let aw: f32 = (0..4)
                            .filter(|&k| {
                                g.joints_4[v][k] == l_arm_j || g.joints_4[v][k] == l_fore_j
                            })
                            .map(|k| g.weights_4[v][k])
                            .sum();
                        if aw < 0.40 || p[0] < l_arm[0] - 0.02 {
                            return None;
                        }
                        let v_off = [p[0] - l_arm[0], p[1] - l_arm[1], p[2] - l_arm[2]];
                        let s = v_off[0] * uax[0] + v_off[1] * uax[1] + v_off[2] * uax[2];
                        if !(0.04..=0.14).contains(&s) {
                            return None;
                        }
                        let c = [
                            l_arm[0] + s * uax[0],
                            l_arm[1] + s * uax[1],
                            l_arm[2] + s * uax[2],
                        ];
                        let rv = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                        let rv_up = rv[0] * up[0] + rv[1] * up[1] + rv[2] * up[2];
                        if rv_up <= 0.01 {
                            return None;
                        }
                        let r = (rv[0].powi(2) + rv[1].powi(2) + rv[2].powi(2)).sqrt();
                        (r <= 0.14).then_some(r)
                    })
                    .fold(0.0f32, f32::max)
            };
            let arm_r_gap = arm_top_max_r(coat) - arm_top_max_r(shirt);
            assert!(
                (0.004..=0.022).contains(&arm_r_gap),
                "{lod:?} coat upper-arm deltoid radial loft over shirt must settle to 4..22mm, got {:.1}mm",
                arm_r_gap * 1000.0
            );

            // 5. Coat underarm gusset folds must relax into a continuous lower
            //    sleeve without hanging 95-115mm pockets beneath LeftArm (R11659-3).
            let arm_under_max_r = |g: &parahuman_core::FittedGarment| -> f32 {
                g.positions
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .enumerate()
                    .filter_map(|(v, &p)| {
                        let aw: f32 = (0..4)
                            .filter(|&k| {
                                g.joints_4[v][k] == l_arm_j || g.joints_4[v][k] == l_fore_j
                            })
                            .map(|k| g.weights_4[v][k])
                            .sum();
                        if aw < 0.55 || p[0] < l_arm[0] {
                            return None;
                        }
                        let v_off = [p[0] - l_arm[0], p[1] - l_arm[1], p[2] - l_arm[2]];
                        let s = v_off[0] * uax[0] + v_off[1] * uax[1] + v_off[2] * uax[2];
                        if !(0.06..=0.16).contains(&s) {
                            return None;
                        }
                        let c = [
                            l_arm[0] + s * uax[0],
                            l_arm[1] + s * uax[1],
                            l_arm[2] + s * uax[2],
                        ];
                        let rv = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                        let rv_up = rv[0] * up[0] + rv[1] * up[1] + rv[2] * up[2];
                        if rv_up >= -0.02 {
                            return None;
                        }
                        let r = (rv[0].powi(2) + rv[1].powi(2) + rv[2].powi(2)).sqrt();
                        (r <= 0.16).then_some(r)
                    })
                    .fold(0.0f32, f32::max)
            };
            let under_gap = arm_under_max_r(coat) - arm_under_max_r(shirt);
            assert!(
                (0.005..=0.032).contains(&under_gap),
                "{lod:?} coat underarm pocket radial loft over shirt must relax to 5..32mm, got {:.1}mm",
                under_gap * 1000.0
            );
        }
    }

    // Den #11662: FirstPerson 57-joint MPFB2 skeleton, sleeve & bracer twist weights,
    // FirstPersonAnchors, headless eye_clearance_m, and 57-joint fit_rest on real ./data.
    {
        let mut fps_recipe = parahuman_core::CharacterRecipe::default();
        fps_recipe
            .params
            .insert("body.height".to_owned(), serde_json::json!(1.74));
        fps_recipe
            .params
            .insert("outfit.top".to_owned(), serde_json::json!("shirt"));
        fps_recipe
            .params
            .insert("outfit.collar".to_owned(), serde_json::json!("folded"));
        fps_recipe
            .params
            .insert("outfit.bottom".to_owned(), serde_json::json!("trousers"));
        fps_recipe
            .params
            .insert("outfit.cloak".to_owned(), serde_json::json!("long"));
        if let Some(bracer) = bundle.wardrobe.pieces.iter().find(|p| p.slot == "bracers") {
            fps_recipe
                .wardrobe
                .insert("bracers".to_owned(), bracer.id.clone());
        }
        if let Some(pauldron) = bundle
            .wardrobe
            .pieces
            .iter()
            .find(|p| p.slot == "pauldrons")
        {
            fps_recipe
                .wardrobe
                .insert("pauldrons".to_owned(), pauldron.id.clone());
        }

        let no_clear = bundle
            .assemble(
                &fps_recipe,
                AssembleOptions {
                    lod: Lod::Medium,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: true,
                    bone_profile: parahuman_core::BoneProfile::FirstPerson,
                    eye_clearance_m: None,
                },
            )
            .expect("FirstPerson assemble without clearance");

        // Use 0.25m clearance on a 1.74m body: eye_anchor_rest sits ~0.20m above/in front
        // of the folded shirt collar & cloak neckline, so 0.25m trims the collar lip cleanly
        // without touching the shoulders, chest, or sleeves.
        let clearance_m = 0.25f32;
        let mut cleared = bundle
            .assemble(
                &fps_recipe,
                AssembleOptions {
                    lod: Lod::Medium,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: true,
                    bone_profile: parahuman_core::BoneProfile::FirstPerson,
                    eye_clearance_m: Some(clearance_m),
                },
            )
            .expect("FirstPerson assemble with eye clearance");

        assert_eq!(cleared.skinning.joint_ids.len(), 57);
        assert!(
            cleared.warnings.is_empty(),
            "unexpected FirstPerson warnings: {:?}",
            cleared.warnings
        );
        let jidx = |name: &str| -> u16 {
            cleared
                .skinning
                .joint_ids
                .iter()
                .position(|id| id == name)
                .unwrap_or_else(|| panic!("missing MPFB2 joint {name}")) as u16
        };
        // Thin little fingers and claws are where the fit has least to measure.
        for (label, params) in [
            ("wayfarer", [("body.height", 1.74), ("body.weight", 0.45)]),
            (
                "small and thin",
                [("body.height", 1.4), ("body.weight", 0.0)],
            ),
            ("claws", [("body.height", 1.74), ("body.handClaws", 1.0)]),
        ] {
            let mut recipe = parahuman_core::CharacterRecipe::default();
            for (id, value) in params {
                recipe
                    .params
                    .insert(id.to_owned(), serde_json::json!(value));
            }
            // The low mesh's fingers are thinner than the skin the joints are fitted to.
            for lod in [Lod::Medium, Lod::Low] {
                let options = AssembleOptions {
                    lod,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: true,
                    bone_profile: parahuman_core::BoneProfile::FirstPerson,
                    eye_clearance_m: None,
                };
                let hand = bundle.assemble(&recipe, options).expect(label);
                assert_fingers_inside(&hand, &format!("{label}, {lod:?}"));
            }
        }

        // 1. All 30 finger joints + 4 forearm twist joints carry non-zero body skinning weights.
        for name in [
            "lowerarm_twist_01_l",
            "lowerarm_twist_02_l",
            "lowerarm_twist_01_r",
            "lowerarm_twist_02_r",
            "middle_01_l",
            "middle_03_l",
            "thumb_01_l",
            "index_01_r",
            "pinky_03_r",
        ] {
            let j = jidx(name);
            let max_w: f32 = cleared
                .skinning
                .joints_4
                .iter()
                .zip(&cleared.skinning.weights_4)
                .map(|(js, ws)| (0..4).filter(|&k| js[k] == j).map(|k| ws[k]).sum::<f32>())
                .fold(0.0f32, f32::max);
            assert!(
                max_w > 0.1,
                "body skin must carry non-zero weight on {name} (max={max_w:.4})"
            );
        }

        // 2. Shirt long sleeves transfer weights onto lowerarm_twist_01/02_{l,r}.
        let shirt = cleared
            .garments
            .rigid
            .iter()
            .find(|g| g.garment == "shirt")
            .expect("shirt");
        for name in ["lowerarm_twist_01_l", "lowerarm_twist_02_l"] {
            let j = jidx(name);
            let max_w: f32 = shirt
                .joints_4
                .iter()
                .zip(&shirt.weights_4)
                .map(|(js, ws)| (0..4).filter(|&k| js[k] == j).map(|k| ws[k]).sum::<f32>())
                .fold(0.0f32, f32::max);
            assert!(
                max_w > 0.1,
                "shirt sleeve must inherit {name} weight on FirstPerson rig (max={max_w:.4})"
            );
        }

        // 3. Bracers blend smoothly across lowerarm + lowerarm_twist_01/02.
        let bracer_parts: Vec<_> = cleared
            .wardrobe
            .parts
            .iter()
            .filter(|p| bundle.wardrobe_pieces[p.piece].slot == "bracers")
            .collect();
        if !bracer_parts.is_empty() {
            for name in ["lowerarm_l", "lowerarm_twist_01_l", "lowerarm_twist_02_l"] {
                let j = jidx(name);
                let max_w: f32 = bracer_parts
                    .iter()
                    .flat_map(|p| p.joints_4.iter().zip(&p.weights_4))
                    .map(|(js, ws)| (0..4).filter(|&k| js[k] == j).map(|k| ws[k]).sum::<f32>())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_w > 0.1,
                    "bracer must carry weight on {name} (max={max_w:.4})"
                );
            }
        }

        // 4. FirstPersonAnchors palm normals point inward (left: -X, right: +X) and are right-handed.
        let anchors = cleared.first_person_anchors();
        assert!(
            anchors.palm_l.up[0] < -0.2,
            "left palm normal should point inward (-X), got {:?}",
            anchors.palm_l.up
        );
        assert!(
            anchors.palm_r.up[0] > 0.2,
            "right palm normal should point inward (+X), got {:?}",
            anchors.palm_r.up
        );

        // 5. eye_clearance_m = 0.25 culls near-eye collar/cloak triangles cleanly while
        //    preserving the overwhelming majority of garment geometry.
        let count_tris = |ch: &parahuman_core::AssembledCharacter| -> usize {
            ch.garments.rigid.iter().map(|g| g.indices.len() / 3).sum()
        };
        let cleared_tris = count_tris(&cleared);
        let un_cleared_tris = count_tris(&no_clear);
        assert!(
            cleared_tris < un_cleared_tris && cleared_tris * 10 > un_cleared_tris * 8,
            "eye_clearance_m={clearance_m} should trim only near-eye collar/cloak tris (cleared={cleared_tris} vs none={un_cleared_tris})"
        );
        let eye = cleared.eye_anchor_rest();
        for g in &cleared.garments.rigid {
            for tri in g.indices.as_chunks::<3>().0 {
                for &idx in tri {
                    let v = (idx as usize) * 3;
                    let d = ((g.positions[v] - eye[0]).powi(2)
                        + (g.positions[v + 1] - eye[1]).powi(2)
                        + (g.positions[v + 2] - eye[2]).powi(2))
                    .sqrt();
                    assert!(
                        d >= clearance_m - 1e-3,
                        "garment {} triangle vertex within eye clearance sphere ({d:.3}m < {clearance_m:.3}m)",
                        g.id
                    );
                }
            }
        }

        // 6. 57-joint fit_rest onto a 1.12x scaled target rig produces a valid 57-joint GLB.
        let target: Vec<parahuman_core::TargetJoint> = cleared
            .skinning
            .joint_ids
            .iter()
            .zip(&cleared.skinning.joint_rest_positions)
            .map(|(name, &p)| parahuman_core::TargetJoint {
                name: name.clone(),
                translation: [p[0] * 1.12, p[1] * 1.12, p[2] * 1.12],
                rotation: [0.0, 0.0, 0.0, 1.0],
            })
            .collect();
        let rig = parahuman_core::fit_rest(&mut cleared.body, &cleared.skinning, &target)
            .expect("real 57-joint fit_rest");
        rig.repose_worn(&mut cleared.wardrobe);
        rig.repose_garments(&mut cleared.garments);
        let built = parahuman_core::build_character_glb(parahuman_core::CharacterGlbOptions {
            body: &cleared.body,
            skinning: &cleared.skinning,
            rig: &rig,
            surface: parahuman_core::BodySurface::Color([0.82, 0.68, 0.56, 1.0]),
            worn: &cleared.wardrobe,
            pieces: &bundle.wardrobe_pieces,
            piece_textures: true,
            face: None,
            eyes: Some(&cleared.eyes),
            iris_png: None,
            iris_nearest: false,
            garments: Some(&cleared.garments),
            garment_textures: Some(bundle.garment_textures()),
        });
        assert_eq!(built.joint_ids.len(), 57);
        assert!(built.bytes.len() > 20_000);
    }

    // Real-bundle check for `body.handClaws` -> `hand.claws` detail target (when present in `./data`).
    if bundle.targets_detail.targets.contains_key("hand.claws") {
        let mut r_base = parahuman_core::CharacterRecipe::default();
        r_base
            .params
            .insert("body.handClaws".to_owned(), serde_json::json!(0.0));
        let mut r_claw = r_base.clone();
        r_claw
            .params
            .insert("body.handClaws".to_owned(), serde_json::json!(1.0));
        let base_ch = bundle
            .assemble(
                &r_base,
                AssembleOptions {
                    lod: Lod::Medium,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .unwrap();
        let claw_ch = bundle
            .assemble(
                &r_claw,
                AssembleOptions {
                    lod: Lod::Medium,
                    build_expressions: false,
                    compose_skin_size: None,
                    headless: false,
                    ..AssembleOptions::default()
                },
            )
            .unwrap();
        let mut moved_l = 0usize;
        let mut moved_r = 0usize;
        let mut max_non_hand = 0.0f32;
        for (v, (&reg, (p0, p1))) in base_ch
            .body
            .regions
            .iter()
            .zip(
                base_ch
                    .body
                    .positions
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(claw_ch.body.positions.as_chunks::<3>().0.iter()),
            )
            .enumerate()
        {
            let _ = v;
            let d = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2))
                .sqrt();
            if reg == 5 && d > 0.002 {
                moved_l += 1;
            } else if reg == 6 && d > 0.002 {
                moved_r += 1;
            } else if reg != 5 && reg != 6 {
                max_non_hand = max_non_hand.max(d);
            }
        }
        assert!(
            moved_l > 50 && moved_r > 50,
            "body.handClaws=1 must displace both hands (moved_l={moved_l}, moved_r={moved_r})"
        );
        assert!(
            max_non_hand < 1e-4,
            "body.handClaws must not displace non-hand regions (max={max_non_hand:.6})"
        );
    }

    // Den #11976: real-bundle check for `packs/skin-lines.aspack` and body anatomy shading
    // across `styled` and `amiga-pixel` modes on non-human skin tones.
    let skin_lines = bundle
        .skin_lines
        .as_ref()
        .expect("fresh export should include packs/skin-lines.aspack");
    assert_eq!(skin_lines.size, 2048);
    assert_eq!(skin_lines.neutral, 128);
    {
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
        let tex_flat = bundle.compose_skin(&r_flat, 256).unwrap();

        let mut r_styled = r_flat.clone();
        r_styled.face_layers.skin_mode = "styled".to_owned();
        let tex_styled = bundle.compose_skin(&r_styled, 256).unwrap();

        let mut r_amiga = r_flat.clone();
        r_amiga.face_layers.skin_mode = "amiga-pixel".to_owned();
        let tex_amiga = bundle.compose_skin(&r_amiga, 256).unwrap();

        let lum_spread = |rgba: &[u8]| -> (f32, f32, f32) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            let mut sum = 0.0f64;
            let mut count = 0usize;
            for px in rgba.as_chunks::<4>().0 {
                let y =
                    0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2]);
                lo = lo.min(y);
                hi = hi.max(y);
                sum += f64::from(y);
                count += 1;
            }
            (lo, hi, (sum / count as f64) as f32)
        };
        let (f_lo, f_hi, _) = lum_spread(&tex_flat.rgba);
        let (s_lo, s_hi, _) = lum_spread(&tex_styled.rgba);
        let (a_lo, a_hi, _) = lum_spread(&tex_amiga.rgba);
        assert!(
            (f_hi - f_lo) < 1e-3,
            "flat mode should have zero luminance spread"
        );
        assert!(
            (s_hi - s_lo) > 35.0,
            "styled anatomical body shading should show crisp tonal range (got {:.1})",
            s_hi - s_lo
        );
        assert!(
            (a_hi - a_lo) > 35.0,
            "amiga-pixel anatomical body shading should show crisp tonal range (got {:.1})",
            a_hi - a_lo
        );

        // Verify non-human crimson, olive, and slate hues stay faithful across shaded body texels.
        for (hex, label) in [
            ("#a82824", "crimson"),
            ("#5a7a42", "olive"),
            ("#6c7078", "slate"),
        ] {
            let mut r = r_styled.clone();
            r.params
                .insert("style.skinTone".to_owned(), serde_json::json!(hex));
            let tex = bundle.compose_skin(&r, 128).unwrap();
            let mut bad = 0usize;
            for px in tex.rgba.as_chunks::<4>().0 {
                let ok = match label {
                    "crimson" => {
                        px[0] >= px[1].saturating_mul(2) && px[0] >= px[2].saturating_mul(2)
                    }
                    "olive" => px[1] > px[0] && px[1] > px[2],
                    "slate" => {
                        let hi = px[0].max(px[1]).max(px[2]);
                        let lo = px[0].min(px[1]).min(px[2]);
                        px[2] >= px[0] && f32::from(hi - lo) / f32::from(hi.max(1)) <= 0.18
                    }
                    _ => true,
                };
                if !ok {
                    bad += 1;
                }
            }
            assert_eq!(
                bad, 0,
                "{label} ({hex}) body shading shifted hue on {bad} texels"
            );
        }

        // Verify muscle & age sliders change the composited output.
        let mut r_soft = r_styled.clone();
        r_soft
            .params
            .insert("body.muscle".to_owned(), serde_json::json!(0.25));
        r_soft
            .params
            .insert("body.heroicMuscle".to_owned(), serde_json::json!(0.0));
        r_soft
            .params
            .insert("body.fat".to_owned(), serde_json::json!(0.80));
        let tex_soft = bundle.compose_skin(&r_soft, 128).unwrap();
        let tex_ripped_128 = bundle.compose_skin(&r_styled, 128).unwrap();
        assert_ne!(tex_soft.rgba, tex_ripped_128.rgba);

        let mut r_old = r_styled.clone();
        r_old
            .params
            .insert("body.age".to_owned(), serde_json::json!(0.95));
        let tex_old = bundle.compose_skin(&r_old, 128).unwrap();
        assert_ne!(tex_old.rgba, tex_ripped_128.rgba);
    }
}

/// Every finger joint, knuckles included, sits inside the hand: a line through it along the
/// palm's direction meets skin on both sides, and the joint is well in from either.
#[cfg(feature = "fs")]
fn assert_fingers_inside(human: &parahuman_core::AssembledCharacter, label: &str) {
    let joint = |name: &str| {
        let mut ids = human.skinning.joint_ids.iter();
        ids.position(|id| id == name).expect("finger joint")
    };
    let palms = human.first_person_anchors();
    let body = human.body.positions.as_chunks::<3>().0;
    for (side, palm) in [("l", &palms.palm_l), ("r", &palms.palm_r)] {
        for finger in ["index", "middle", "ring", "pinky"] {
            for segment in [1, 2, 3] {
                let name = format!("{finger}_0{segment}_{side}");
                let at = human.skinning.joint_rest_positions[joint(&name)];
                let crossings: Vec<f32> = human
                    .body
                    .indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter_map(|t| line_crossing(at, palm.up, t.map(|v| body[v as usize])))
                    .filter(|d| d.abs() < 0.04)
                    .collect();
                // How far in from the back of the hand (0) to the palm side (1).
                let nearest = |sign: f32| {
                    crossings
                        .iter()
                        .map(|d| d * sign)
                        .filter(|d| *d > 0.0)
                        .fold(f32::INFINITY, f32::min)
                };
                let (back, front) = (nearest(-1.0), nearest(1.0));
                let depth = back / (back + front);
                assert!(
                (0.2..=0.8).contains(&depth),
                "{label}: {name} rests outside the skin or against it: crossings {crossings:?} m"
            );
            }
        }
    }
}

/// Signed distance from `at` along `dir` to where that line crosses `triangle`.
#[cfg(feature = "fs")]
fn line_crossing(at: [f32; 3], dir: [f32; 3], triangle: [[f32; 3]; 3]) -> Option<f32> {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let [a, b, c] = triangle;
    let (e1, e2, t) = (sub(b, a), sub(c, a), sub(at, a));
    let p = cross(dir, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-14 {
        return None;
    }
    let q = cross(t, e1);
    let (u, v) = (dot(t, p) / det, dot(dir, q) / det);
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| dot(e2, q) / det)
}
