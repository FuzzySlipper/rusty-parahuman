//! Test the actual Studio --demo --runtime output, including catalog
//! changes that should not require another skin or garment bake.
#![cfg(feature = "fs")]
use parahuman_core::{AssembleOptions, BoneProfile, CharacterRecipe, Lod, ParahumanBundle};
use std::path::PathBuf;

#[test]
fn fitted_cast_with_swappable_wardrobe() {
    let Some(dir) = std::env::var_os("PARAHUMAN_METAHUMAN_CAST").map(PathBuf::from) else {
        return;
    };
    let data = std::env::var_os("PARAHUMAN_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data"));
    let mut bundle = ParahumanBundle::open_dir(data).unwrap();
    bundle.extend_from_dir(dir.join("overlay")).unwrap();
    for name in ["bruce", "zuri", "isaiah", "jelena"] {
        let mut r =
            CharacterRecipe::from_file(&dir.join("recipes").join(format!("metahuman-{name}.json")))
                .unwrap();
        let opts = AssembleOptions {
            lod: Lod::Medium,
            compose_skin_size: Some(128),
            build_expressions: true,
            ..Default::default()
        };
        let actor = bundle.assemble(&r, opts).unwrap();
        assert!(actor.warnings.is_empty(), "{:?}", actor.warnings);
        assert_eq!(actor.skinning.joint_ids.len(), 24);
        assert_eq!(actor.skin_texture.as_ref().unwrap().width, 256);
        assert!(actor.garments.rigid.iter().any(|g| g.slot == "top"));
        assert!(actor.garments.rigid.iter().any(|g| g.slot == "bottom"));
        for piece in &actor.garments.rigid {
            assert_eq!(
                piece.texture_id.as_ref(),
                r.garment_textures.get(&piece.slot)
            );
        }
        let hair = |a: &parahuman_core::AssembledCharacter| {
            a.wardrobe.parts.iter().find_map(|p| {
                let piece = &bundle.wardrobe_pieces[p.piece];
                (piece.slot == "hair").then_some(p.piece)
            })
        };
        assert!(hair(&actor).is_some());
        for expr in &actor.expressions.as_ref().unwrap().targets {
            assert!(expr.deltas.iter().all(|n| n.is_finite()));
            assert!(
                expr.deltas.iter().any(|n| n.abs() > 0.0001),
                "{} {}",
                name,
                expr.name
            );
        }
        r.wardrobe.insert("hair".into(), "bob-wavy-tintable".into());
        if name == "bruce" {
            r.garment_textures
                .insert("top".into(), "amiga-corsair-jacket".into());
        }
        let swap = bundle.assemble(&r, opts).unwrap();
        assert!(swap.warnings.is_empty(), "{:?}", swap.warnings);
        if name == "bruce" {
            assert!(swap.garments.rigid.iter().any(|g| {
                g.slot == "top" && g.texture_id.as_deref() == Some("amiga-corsair-jacket")
            }));
        }
        assert!(hair(&swap).is_some() && hair(&swap) != hair(&actor));
        assert_eq!(actor.body.positions, swap.body.positions);
        let low = bundle
            .assemble(
                &r,
                AssembleOptions {
                    lod: Lod::Low,
                    bone_profile: BoneProfile::FirstPerson,
                    headless: true,
                    ..opts
                },
            )
            .unwrap();
        assert!(low.body.indices.len() < actor.body.indices.len());
        assert!(low.body.positions.iter().all(|n| n.is_finite()));
        assert_eq!(low.skinning.joint_ids.len(), 57);
        assert!(low.expressions.is_none() && hair(&low).is_none());
    }
}
