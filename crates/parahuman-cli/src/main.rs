mod visual_cast;

use std::collections::BTreeSet;
use std::env;
use std::path::PathBuf;
use std::time::Instant;

use parahuman_core::{
    generate_npc, AssembleOptions, CharacterRecipe, Gender, Lod, NpcArchetype, ParahumanBundle,
    PortraitAnimController, PortraitMood,
};

fn usage() {
    eprintln!(
        "parahuman — rusty-parahuman runtime verification & NPC benchmark CLI\n\n\
         Commands:\n  \
           parahuman verify <bundle-dir>                 Verify manifest SHA-256s and load all packs\n  \
           parahuman inspect <bundle-dir> [recipe.json]  Assemble a character and print mesh/skinning stats\n  \
           parahuman gen-npc <bundle-dir> <seed> [role]  Generate a deterministic 1 KB parahuman/1 NPC JSON\n  \
           parahuman bench <bundle-dir> [count]          Benchmark Low & Medium runtime character assembly\n  \
           parahuman visual-cast <bundle-dir> <out-dir> [--cast <json>] [--only id1,id2]  Export canary GLBs for visual verification"
    );
}

fn parse_archetype(s: &str) -> NpcArchetype {
    match s.to_lowercase().as_str() {
        "guard" | "soldier" => NpcArchetype::Guard,
        "adventurer" | "hero" => NpcArchetype::Adventurer,
        "noble" => NpcArchetype::Noble,
        _ => NpcArchetype::Townsfolk,
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        std::process::exit(2);
    }

    let cmd = args[0].as_str();
    match cmd {
        "verify" => {
            let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("data"));
            let t0 = Instant::now();
            let bundle = ParahumanBundle::open_dir(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let count = bundle.verify_checksums(&dir).unwrap_or_else(|e| {
                eprintln!("checksum error: {e}");
                std::process::exit(1);
            });
            let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
            println!(
                "OK {} — {} files verified ({:.2} MB) | load: {:.1} ms | sha256: {:.1} ms\n  \
                 mesh: {} verts / {} tris | low-proxy: {} | skeleton: {} MPFB -> {} {} joints\n  \
                 targets: {} macro, {} detail | garment shells: {} | catalogs: {} faces, {} garments, {} wardrobe",
                bundle.manifest.schema,
                count,
                bundle.manifest.total_bytes as f64 / (1024.0 * 1024.0),
                load_ms,
                verify_ms,
                bundle.mesh.render_verts,
                bundle.mesh.triangles,
                bundle.low_proxy.is_some(),
                bundle.skeleton.bones.len(),
                bundle.bone_map.joints.len(),
                bundle.bone_map.target_profile,
                bundle.targets_macro.targets.len(),
                bundle.targets_detail.targets.len(),
                bundle
                    .garments_pack
                    .as_ref()
                    .map(|g| g.garments.len())
                    .unwrap_or(0),
                bundle.faces.layers.len(),
                bundle.garments.textures.len(),
                bundle.wardrobe.pieces.len(),
            );
        }
        "inspect" => {
            let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("data"));
            let bundle = ParahumanBundle::open_dir(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let recipe = if let Some(rp) = args.get(2) {
                CharacterRecipe::from_file(&PathBuf::from(rp)).unwrap_or_else(|e| {
                    eprintln!("recipe error: {e}");
                    std::process::exit(1);
                })
            } else {
                generate_npc(
                    42,
                    NpcArchetype::Adventurer,
                    Some(Gender::Female),
                    &bundle.faces,
                    &bundle.garments,
                    &bundle.wardrobe,
                )
            };
            let t0 = Instant::now();
            let assembled = bundle
                .assemble(&recipe, AssembleOptions::default())
                .unwrap_or_else(|e| {
                    eprintln!("assemble error: {e}");
                    std::process::exit(1);
                });
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut ctrl = PortraitAnimController::new(recipe.seed.unwrap_or(1));
            ctrl.set_mood(PortraitMood::Happy);
            ctrl.talk_preview = true;
            let frame = ctrl.tick(1.0 / 60.0);

            println!(
                "Assembled character (hash {:016x}) in {:.2} ms:\n  \
                 LOD: {:?} | verts: {} | tris: {} | height: {:.3} m\n  \
                 skinning: {} joints (4 weights/vert) | morph targets: {}\n  \
                 eyeballs: {} sclera / {} iris verts | iris tex: {}\n  \
                 garments: {} rigid, {} soft | skin texture: {} | wardrobe mounts: {}\n  \
                 sample portrait tick: smile={:.2}, mouth_open={:.2}, eye_yaw={:.1}deg",
                assembled.recipe_hash,
                ms,
                assembled.body.lod,
                assembled.body.positions.len() / 3,
                assembled.body.indices.len() / 3,
                assembled.landmarks.bounds_max[1] - assembled.landmarks.bounds_min[1],
                assembled.skinning.joint_ids.len(),
                assembled
                    .expressions
                    .as_ref()
                    .map(|e| e.targets.len())
                    .unwrap_or(0),
                assembled.eyes.sclera.vertex_count(),
                assembled.eyes.iris.vertex_count(),
                assembled
                    .iris_texture
                    .as_ref()
                    .map(|t| format!("{}x{} RGBA8", t.width, t.height))
                    .unwrap_or_else(|| "none".to_owned()),
                assembled.garments.rigid.len(),
                assembled.garments.soft.len(),
                assembled
                    .skin_texture
                    .as_ref()
                    .map(|t| format!("{}x{} RGBA8 (nearest={})", t.width, t.height, t.nearest))
                    .unwrap_or_else(|| "none".to_owned()),
                assembled.wardrobe.parts.len(),
                frame.weights[4],
                frame.weights[2],
                frame.eye_look.yaw_deg,
            );
        }
        "gen-npc" => {
            let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("data"));
            let seed: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
            let role = args.get(3).map(String::as_str).unwrap_or("townsfolk");
            let bundle = ParahumanBundle::open_dir(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let recipe = generate_npc(
                seed,
                parse_archetype(role),
                None,
                &bundle.faces,
                &bundle.garments,
                &bundle.wardrobe,
            );
            println!("{}", serde_json::to_string_pretty(&recipe).unwrap());
        }
        "bench" => {
            let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("data"));
            let count: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
            let bundle = ParahumanBundle::open_dir(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });

            // 1) Low-LOD crowd spawn (no expressions, no skin compose — shared/cached texture)
            let t_low = Instant::now();
            for i in 0..count {
                let r = generate_npc(
                    1000 + i as u64,
                    NpcArchetype::Townsfolk,
                    None,
                    &bundle.faces,
                    &bundle.garments,
                    &bundle.wardrobe,
                );
                let _ = bundle
                    .assemble(
                        &r,
                        AssembleOptions {
                            lod: Lod::Low,
                            build_expressions: false,
                            compose_skin_size: None,
                        },
                    )
                    .unwrap();
            }
            let low_ms = t_low.elapsed().as_secs_f64() * 1000.0 / count as f64;

            // 2) Medium-LOD hero/portrait spawn with 8 facial morph targets (mesh + skinning + morphs)
            let t_med = Instant::now();
            for i in 0..count {
                let r = generate_npc(
                    2000 + i as u64,
                    NpcArchetype::Adventurer,
                    None,
                    &bundle.faces,
                    &bundle.garments,
                    &bundle.wardrobe,
                );
                let _ = bundle
                    .assemble(
                        &r,
                        AssembleOptions {
                            lod: Lod::Medium,
                            build_expressions: true,
                            compose_skin_size: None,
                        },
                    )
                    .unwrap();
            }
            let med_ms = t_med.elapsed().as_secs_f64() * 1000.0 / count as f64;

            // 3) Medium-LOD + 512x512 face/skin RGBA8 compositing (warm decoded layer cache)
            let warm_r = generate_npc(
                2999,
                NpcArchetype::Guard,
                None,
                &bundle.faces,
                &bundle.garments,
                &bundle.wardrobe,
            );
            let _ = bundle
                .assemble(&warm_r, AssembleOptions::default())
                .unwrap();
            let t_full = Instant::now();
            for i in 0..count {
                let r = generate_npc(
                    3000 + i as u64,
                    NpcArchetype::Guard,
                    None,
                    &bundle.faces,
                    &bundle.garments,
                    &bundle.wardrobe,
                );
                let _ = bundle
                    .assemble(
                        &r,
                        AssembleOptions {
                            lod: Lod::Medium,
                            build_expressions: true,
                            compose_skin_size: Some(512),
                        },
                    )
                    .unwrap();
            }
            let full_ms = t_full.elapsed().as_secs_f64() * 1000.0 / count as f64;

            println!(
                "Benchmark ({count} NPCs):\n  \
                 Low-LOD crowd mesh+Mixamo22:               {low_ms:.2} ms / NPC\n  \
                 Medium-LOD mesh+Mixamo22+8 blendshapes:    {med_ms:.2} ms / NPC\n  \
                 Medium-LOD + 512x512 face/skin composite:  {full_ms:.2} ms / NPC"
            );
        }
        "visual-cast" => {
            let bundle_dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("data"));
            let out_dir = PathBuf::from(args.get(2).map(String::as_str).unwrap_or_else(|| {
                eprintln!("visual-cast requires <bundle-dir> <out-dir>");
                std::process::exit(2);
            }));
            let mut cast_path = PathBuf::from("tests/visual_cast.json");
            let mut only: Option<BTreeSet<String>> = None;
            let mut clip_pack: Option<PathBuf> = None;
            let mut i = 3usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--cast" => {
                        i += 1;
                        cast_path = PathBuf::from(args.get(i).unwrap_or_else(|| {
                            eprintln!("--cast takes a path");
                            std::process::exit(2);
                        }));
                    }
                    "--clip-pack" => {
                        i += 1;
                        clip_pack = Some(PathBuf::from(args.get(i).unwrap_or_else(|| {
                            eprintln!("--clip-pack takes a path");
                            std::process::exit(2);
                        })));
                    }
                    "--only" => {
                        i += 1;
                        let raw = args.get(i).unwrap_or_else(|| {
                            eprintln!("--only takes comma-separated character ids");
                            std::process::exit(2);
                        });
                        only = Some(
                            raw.split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned)
                                .collect(),
                        );
                    }
                    other => {
                        eprintln!("unknown visual-cast flag: {other}");
                        std::process::exit(2);
                    }
                }
                i += 1;
            }
            visual_cast::run(
                &bundle_dir,
                &out_dir,
                &cast_path,
                only.as_ref(),
                clip_pack.as_deref(),
            );
        }
        _ => {
            usage();
            std::process::exit(2);
        }
    }
}
