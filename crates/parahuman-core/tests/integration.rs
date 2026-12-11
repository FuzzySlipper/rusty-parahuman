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
    assert!(hero_rigid.garments.rigid.iter().any(|g| g.id == "cloak"));
    assert!(hero_rigid.garments.soft.is_empty());
    assert!(!hero_rigid.garments.waist_surface.is_empty());

    hero.soft_slots = vec!["cloak".to_owned()];
    let hero_soft = bundle
        .assemble(&hero, AssembleOptions::default())
        .expect("assemble hero with soft cloak");
    assert!(!hero_soft.garments.rigid.iter().any(|g| g.id == "cloak"));
    assert_eq!(hero_soft.garments.soft.len(), 1);
    assert_eq!(hero_soft.garments.soft[0].id, "cloak");
    assert!(!hero_soft.garments.soft[0].attachments.is_empty());

    // Low LOD crowd assembly
    let low = bundle
        .assemble(
            &recipe,
            AssembleOptions {
                lod: Lod::Low,
                build_expressions: false,
                compose_skin_size: None,
            },
        )
        .expect("assemble low");
    assert_eq!(low.body.lod, Lod::Low);
    assert!(
        low.body.indices.len() / 3 < 6000,
        "low LOD should be compact crowd polycount"
    );
    assert_eq!(low.skinning.joints_4.len(), low.body.positions.len() / 3);
}
