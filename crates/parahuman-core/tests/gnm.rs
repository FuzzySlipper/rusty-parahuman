//! Optional real-bundle integration. Point PARAHUMAN_GNM_DATA at the Studio
//! export and PARAHUMAN_GNM_RECIPES at a directory of fitted recipes.
#![cfg(feature = "fs")]
use parahuman_core::{
    skin_texture_key, AssembleOptions, BoneProfile, CharacterRecipe, Lod, ParahumanBundle,
};
use serde_json::json;

#[test]
fn fitted_identity_changes_both_resource_keys() {
    let mut recipe = CharacterRecipe::default();
    let before = (recipe.cache_key(), skin_texture_key(&recipe, 256));
    recipe
        .params
        .insert("frame.basis".into(), json!("gnm-fit-custom"));
    assert_ne!(before.0, recipe.cache_key());
    assert_ne!(before.1, skin_texture_key(&recipe, 256));
}

#[test]
fn stock_and_fitted_gnm_in_both_rigs() {
    let Some(data) = std::env::var_os("PARAHUMAN_GNM_DATA") else {
        return;
    };
    let mut bundle = ParahumanBundle::open_dir(data).unwrap();
    if let Some(dir) = std::env::var_os("PARAHUMAN_GNM_OVERLAY") {
        bundle.extend_from_dir(dir).unwrap();
    }
    let opts = AssembleOptions {
        lod: Lod::Medium,
        build_expressions: true,
        compose_skin_size: Some(256),
        ..Default::default()
    };
    let mut recipe = CharacterRecipe::default();
    recipe.params.insert("frame.basis".into(), json!("gnm"));
    recipe.params.insert("body.gender".into(), json!(0.0));
    let mut explicit = recipe.clone();
    explicit.params.insert("body.muscle".into(), json!(0.5));
    explicit.params.insert("body.fat".into(), json!(0.45));
    let implicit = bundle.compose_skin(&recipe, 512).unwrap();
    let different = bundle.compose_skin(&explicit, 512).unwrap();
    assert!(implicit.rgba != different.rgba);
    assert_ne!(
        skin_texture_key(&recipe, 512),
        skin_texture_key(&explicit, 512)
    );
    explicit.params.insert("body.muscle".into(), json!(0.42));
    explicit.params.insert("body.fat".into(), json!(0.30));
    assert!(implicit.rgba == bundle.compose_skin(&explicit, 512).unwrap().rgba);
    assert_eq!(
        skin_texture_key(&recipe, 512),
        skin_texture_key(&explicit, 512)
    );

    let female = bundle.assemble(&recipe, opts).unwrap();
    assert!(female.warnings.is_empty(), "{:?}", female.warnings);
    recipe.params.insert("body.gender".into(), json!(1.0));
    let male = bundle.assemble(&recipe, opts).unwrap();
    assert_ne!(female.body.positions, male.body.positions);
    let Some(dir) = std::env::var_os("PARAHUMAN_GNM_RECIPES") else {
        return;
    };
    let mut tested = 0;
    for file in std::fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let recipe = CharacterRecipe::from_file(&path).unwrap();
        if !recipe.param_str("frame.basis", "").starts_with("gnm-fit-") {
            continue;
        }
        let full = bundle.assemble(&recipe, opts).unwrap();
        assert!(full.warnings.is_empty(), "{:?}", full.warnings);
        assert_ne!(full.body.positions, female.body.positions);
        assert_eq!(full.skinning.joint_ids.len(), 24);
        assert!(full.body.indices.len() / 3 > 20000);
        let expr = full.expressions.unwrap();
        assert_eq!(expr.targets.len(), 8);
        for target in expr.targets {
            assert_eq!(target.deltas.len(), full.body.positions.len());
            assert!(
                target.deltas.iter().any(|v| v.abs() > 0.0001),
                "{}",
                target.name
            );
        }
        for kind in &recipe.solved_slots {
            let g = full
                .garments
                .rigid
                .iter()
                .find(|g| &g.garment == kind)
                .unwrap();
            let held = g.held.as_ref().unwrap();
            assert_eq!(held.len(), g.positions.len() / 3);
            assert!(held.iter().any(|x| *x < 0.1) && held.iter().any(|x| *x > 0.9));
        }
        let mut plain = recipe.clone();
        plain.face_layers = Default::default();
        assert_ne!(
            bundle.compose_skin(&plain, 256).unwrap().rgba,
            full.skin_texture.unwrap().rgba
        );
        let fps = bundle
            .assemble(
                &recipe,
                AssembleOptions {
                    lod: Lod::Low,
                    headless: true,
                    bone_profile: BoneProfile::FirstPerson,
                    compose_skin_size: None,
                    ..opts
                },
            )
            .unwrap();
        assert_eq!(fps.skinning.joint_ids.len(), 57);
        assert!(fps.body.indices.len() / 3 < 4000);
        assert!(fps.expressions.is_none());
        assert!(fps.body.positions.iter().all(|x| x.is_finite()));
        for weights in fps.skinning.weights_4 {
            assert!((weights.iter().sum::<f32>() - 1.).abs() < 0.001);
        }
        tested += 1;
    }
    assert!(tested > 0);
}

#[test]
fn skin_cache_uses_the_defaults_for_the_selected_body() {
    for basis in ["gnm", "gnm-fit-custom", "mpfb"] {
        let mut r = CharacterRecipe::default();
        r.params.insert("frame.basis".into(), json!(basis));
        let implicit = skin_texture_key(&r, 512);
        r.params.insert("body.muscle".into(), json!(0.5));
        r.params.insert("body.fat".into(), json!(0.45));
        let mpfb = skin_texture_key(&r, 512);
        r.params.insert("body.muscle".into(), json!(0.42));
        r.params.insert("body.fat".into(), json!(0.30));
        let gnm = skin_texture_key(&r, 512);
        assert_ne!(gnm, mpfb);
        assert_eq!(
            implicit,
            if basis == "mpfb" { mpfb } else { gnm },
            "{basis}"
        );
        r.params.insert("body.muscle".into(), json!(0.4204));
        assert_ne!(skin_texture_key(&r, 512), gnm);
    }
}
