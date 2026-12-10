use std::path::PathBuf;

use parahuman_core::{
    generate_npc, AssembleOptions, CharacterRecipe, FacesIndex, GarmentsIndex, Gender, Lod,
    NpcArchetype, ParahumanBundle, PortraitAnimController, PortraitMood, WardrobeIndex,
    EXPRESSION_NAMES,
};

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
    assert!(json.len() < 2048, "recipe DNA should stay ~1 KB (got {} bytes)", json.len());
    let roundtrip: CharacterRecipe = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip.schema, "parahuman/1");
}

#[test]
fn bundle_end_to_end_when_present() {
    let dir = std::env::var("PARAHUMAN_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data"));
    if !dir.join("manifest.json").exists() {
        eprintln!("Skipping live bundle integration test (no manifest.json at {})", dir.display());
        return;
    }

    let bundle = ParahumanBundle::load(&dir).expect("load bundle");
    let verified = bundle.verify_checksums().expect("verify sha256s");
    assert!(verified >= 6);
    assert_eq!(bundle.bone_map.joints.len(), 22);
    assert_eq!(bundle.bone_map.joints[0].id, "mixamorig:Hips");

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
    assert_eq!(med.skinning.joint_ids.len(), 22);
    assert_eq!(med.skinning.joints_4.len(), bundle.mesh.render_verts);
    for w in &med.skinning.weights_4 {
        let sum = w[0] + w[1] + w[2] + w[3];
        assert!((sum - 1.0).abs() < 1e-4, "4-weight sum must be 1.0, got {sum}");
    }

    let expr = med.expressions.as_ref().expect("expressions built");
    assert_eq!(expr.targets.len(), EXPRESSION_NAMES.len());
    for (i, t) in expr.targets.iter().enumerate() {
        assert_eq!(t.name, EXPRESSION_NAMES[i]);
        let max_d = t.deltas.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_d > 0.002, "expression {} had near-zero displacement ({max_d})", t.name);
        assert!(t.deltas.iter().all(|v| v.is_finite()));
    }

    let tex = med.skin_texture.as_ref().expect("skin texture composited");
    assert_eq!(tex.width, 512);
    assert_eq!(tex.height, 512);
    assert_eq!(tex.rgba.len(), 512 * 512 * 4);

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
    assert!(low.body.indices.len() / 3 < 6000, "low LOD should be compact crowd polycount");
    assert_eq!(low.skinning.joints_4.len(), low.body.positions.len() / 3);
}
