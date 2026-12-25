mod visual_cast;

use std::collections::BTreeSet;
use std::env;
use std::path::PathBuf;
use std::time::Instant;

use parahuman_core::crunch::{self, Snapshot};
use parahuman_core::face_compose::encode_png_rgba;
use parahuman_core::synthetic::t_pose;
use parahuman_core::{
    build_character_glb, fit_rest, generate_npc, AssembleOptions, BodySurface, BoneProfile,
    CharacterGlbOptions, CharacterRecipe, Gender, Lod, NpcArchetype, ParahumanBundle,
    PortraitAnimController, PortraitMood, TargetJoint,
};
use serde_json::json;

fn usage() {
    eprintln!(
        "parahuman — rusty-parahuman runtime verification & NPC benchmark CLI\n\n\
         Commands:\n  \
           parahuman verify <bundle-dir>                                         Verify manifest SHA-256s and load all packs\n  \
           parahuman inspect <bundle-dir> [recipe.json] [--headless] [--profile standard|first-person] [--eye-clearance <m>] [--json]\n  \
           parahuman export <bundle-dir> <recipe.json> <out.glb> [--lod low|medium] [--headless] [--profile standard|first-person] [--eye-clearance <m>] [--expressions] [--crunch] [--clip-pack <glb>] [--overlay <dir>]\n  \
           parahuman pack-crunch <studio-field.json> <out.json>                   Pack a matching Studio snapshot for WGSL\n  \
           parahuman gen-npc <bundle-dir> <seed> [role]                          Generate a deterministic 1 KB parahuman/1 NPC JSON\n  \
           parahuman bench <bundle-dir> [count]                                  Benchmark Low & Medium runtime character assembly\n  \
           parahuman visual-cast <bundle-dir> <out-dir> [--cast <json>] [--only id1,id2] [--clip-pack <glb>] [--headless]"
    );
}

fn parse_bone_profile(s: &str) -> BoneProfile {
    match s.to_lowercase().as_str() {
        "standard" | "mixamo" | "mixamo-22" => BoneProfile::Standard,
        "first-person" | "first_person" | "fps" | "mpfb-57-fps" => BoneProfile::FirstPerson,
        other => {
            eprintln!("unknown --profile `{other}` (expected `standard` or `first-person`)");
            std::process::exit(2);
        }
    }
}

fn parse_archetype(s: &str) -> NpcArchetype {
    match s.to_lowercase().as_str() {
        "guard" | "soldier" => NpcArchetype::Guard,
        "adventurer" | "hero" => NpcArchetype::Adventurer,
        "noble" => NpcArchetype::Noble,
        _ => NpcArchetype::Townsfolk,
    }
}

fn write_crunch(
    path: &std::path::Path,
    snapshot: &Snapshot,
    regions: Vec<u32>,
) -> std::io::Result<()> {
    let atlas = snapshot.field.pack();
    let uniforms = atlas.uniforms(&snapshot.field.face, snapshot.settings);
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    #[derive(serde::Serialize)]
    struct Upload {
        atlas: crunch::Atlas,
        regions: Vec<u32>,
        uniforms: [[f32; 4]; 10],
        wgsl: &'static str,
    }
    serde_json::to_writer(
        &mut out,
        &Upload {
            atlas,
            regions,
            uniforms,
            wgsl: crunch::WGSL,
        },
    )?;
    std::io::Write::flush(&mut out)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        std::process::exit(2);
    }

    let cmd = args[0].as_str();
    match cmd {
        "pack-crunch" if args.len() == 3 => {
            let result = std::fs::read(&args[1]).and_then(|bytes| {
                let data = serde_json::from_slice(&bytes)?;
                write_crunch(std::path::Path::new(&args[2]), &data, vec![])
            });
            if let Err(e) = result {
                eprintln!("pack-crunch: {e}");
                std::process::exit(1);
            }
        }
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
            let mut recipe_path: Option<PathBuf> = None;
            let mut headless = false;
            let mut bone_profile = BoneProfile::Standard;
            let mut eye_clearance_m: Option<f32> = None;
            let mut as_json = false;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--headless" => headless = true,
                    "--json" => as_json = true,
                    "--profile" => {
                        i += 1;
                        let val = args.get(i).unwrap_or_else(|| {
                            eprintln!("--profile takes standard|first-person");
                            std::process::exit(2);
                        });
                        bone_profile = parse_bone_profile(val);
                    }
                    "--eye-clearance" => {
                        i += 1;
                        let val = args.get(i).unwrap_or_else(|| {
                            eprintln!("--eye-clearance takes metres (e.g. 0.18)");
                            std::process::exit(2);
                        });
                        eye_clearance_m = Some(val.parse::<f32>().unwrap_or_else(|e| {
                            eprintln!("invalid --eye-clearance `{val}`: {e}");
                            std::process::exit(2);
                        }));
                    }
                    other if other.starts_with("--") => {
                        eprintln!("unknown inspect flag: {other}");
                        std::process::exit(2);
                    }
                    path => recipe_path = Some(PathBuf::from(path)),
                }
                i += 1;
            }
            let bundle = ParahumanBundle::open_dir(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let recipe = if let Some(rp) = recipe_path {
                CharacterRecipe::from_file(&rp).unwrap_or_else(|e| {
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
                .assemble(
                    &recipe,
                    AssembleOptions {
                        headless,
                        bone_profile,
                        eye_clearance_m,
                        ..AssembleOptions::default()
                    },
                )
                .unwrap_or_else(|e| {
                    eprintln!("assemble error: {e}");
                    std::process::exit(1);
                });
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let eye_anchor = assembled.eye_anchor_rest();
            let height_m = assembled.landmarks.bounds_max[1] - assembled.landmarks.bounds_min[1];

            if as_json {
                let summary = json!({
                    "recipeHash": format!("{:016x}", assembled.recipe_hash),
                    "assembleMs": ms,
                    "lod": format!("{:?}", assembled.body.lod),
                    "boneProfile": bone_profile,
                    "headless": headless,
                    "eyeClearanceM": eye_clearance_m,
                    "verts": assembled.body.positions.len() / 3,
                    "tris": assembled.body.indices.len() / 3,
                    "heightM": height_m,
                    "eyeAnchorRest": eye_anchor,
                    "firstPersonAnchors": assembled.first_person_anchors(),
                    "joints": assembled.skinning.joint_ids.len(),
                    "morphTargets": assembled.expressions.as_ref().map(|e| e.targets.len()).unwrap_or(0),
                    "eyeballScleraVerts": assembled.eyes.sclera.vertex_count(),
                    "eyeballIrisVerts": assembled.eyes.iris.vertex_count(),
                    "garmentsRigid": assembled.garments.rigid.len(),
                    "garmentsSoft": assembled.garments.soft.len(),
                    "wardrobeMounts": assembled.wardrobe.parts.len(),
                    "warnings": assembled.warnings,
                });
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            } else {
                let mut ctrl = PortraitAnimController::new(recipe.seed.unwrap_or(1));
                ctrl.set_mood(PortraitMood::Happy);
                ctrl.talk_preview = true;
                let frame = ctrl.tick(1.0 / 60.0);

                println!(
                    "Assembled character (hash {:016x}) in {:.2} ms:\n  \
                     LOD: {:?} | profile: {:?} | headless: {} | verts: {} | tris: {} | height: {:.3} m\n  \
                     eye_anchor_rest: [{:.4}, {:.4}, {:.4}]\n  \
                     skinning: {} joints (4 weights/vert) | morph targets: {}\n  \
                     eyeballs: {} sclera / {} iris verts | iris tex: {}\n  \
                     garments: {} rigid, {} soft | skin texture: {} | wardrobe mounts: {}\n  \
                     sample portrait tick: smile={:.2}, mouth_open={:.2}, eye_yaw={:.1}deg",
                    assembled.recipe_hash,
                    ms,
                    assembled.body.lod,
                    bone_profile,
                    headless,
                    assembled.body.positions.len() / 3,
                    assembled.body.indices.len() / 3,
                    height_m,
                    eye_anchor[0],
                    eye_anchor[1],
                    eye_anchor[2],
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
        }
        "export" => {
            let bundle_dir = PathBuf::from(args.get(1).unwrap_or_else(|| {
                eprintln!("export requires <bundle-dir> <recipe.json> <out.glb>");
                std::process::exit(2);
            }));
            let recipe_path = PathBuf::from(args.get(2).unwrap_or_else(|| {
                eprintln!("export requires <bundle-dir> <recipe.json> <out.glb>");
                std::process::exit(2);
            }));
            let out_path = PathBuf::from(args.get(3).unwrap_or_else(|| {
                eprintln!("export requires <bundle-dir> <recipe.json> <out.glb>");
                std::process::exit(2);
            }));
            let mut lod = Lod::Medium;
            let mut headless = false;
            let mut bone_profile = BoneProfile::Standard;
            let mut eye_clearance_m: Option<f32> = None;
            let mut build_expressions = false;
            let mut crunch_export = false;
            let mut clip_pack: Option<PathBuf> = None;
            let mut overlays: Vec<PathBuf> = Vec::new();
            let mut i = 4usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--headless" => headless = true,
                    "--expressions" => build_expressions = true,
                    "--crunch" => crunch_export = true,
                    "--profile" => {
                        i += 1;
                        let val = args.get(i).unwrap_or_else(|| {
                            eprintln!("--profile takes standard|first-person");
                            std::process::exit(2);
                        });
                        bone_profile = parse_bone_profile(val);
                    }
                    "--eye-clearance" => {
                        i += 1;
                        let val = args.get(i).unwrap_or_else(|| {
                            eprintln!("--eye-clearance takes metres (e.g. 0.18)");
                            std::process::exit(2);
                        });
                        eye_clearance_m = Some(val.parse::<f32>().unwrap_or_else(|e| {
                            eprintln!("invalid --eye-clearance `{val}`: {e}");
                            std::process::exit(2);
                        }));
                    }
                    "--lod" => {
                        i += 1;
                        let val = args.get(i).unwrap_or_else(|| {
                            eprintln!("--lod takes low|medium");
                            std::process::exit(2);
                        });
                        lod = if val.eq_ignore_ascii_case("low") {
                            Lod::Low
                        } else {
                            Lod::Medium
                        };
                    }
                    "--clip-pack" => {
                        i += 1;
                        clip_pack = Some(PathBuf::from(args.get(i).unwrap_or_else(|| {
                            eprintln!("--clip-pack takes a path");
                            std::process::exit(2);
                        })));
                    }
                    "--overlay" => {
                        i += 1;
                        overlays.push(PathBuf::from(args.get(i).unwrap_or_else(|| {
                            eprintln!("--overlay takes a directory path");
                            std::process::exit(2);
                        })));
                    }
                    other => {
                        eprintln!("unknown export flag: {other}");
                        std::process::exit(2);
                    }
                }
                i += 1;
            }
            let mut bundle = ParahumanBundle::open_dir(&bundle_dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            for ov in &overlays {
                bundle.extend_from_dir(ov).unwrap_or_else(|e| {
                    eprintln!("overlay {} error: {e}", ov.display());
                    std::process::exit(1);
                });
            }
            let recipe = CharacterRecipe::from_file(&recipe_path).unwrap_or_else(|e| {
                eprintln!("recipe error: {e}");
                std::process::exit(1);
            });
            let mut ch = bundle
                .assemble(
                    &recipe,
                    AssembleOptions {
                        lod,
                        build_expressions,
                        compose_skin_size: Some(512),
                        headless,
                        bone_profile,
                        eye_clearance_m,
                    },
                )
                .unwrap_or_else(|e| {
                    eprintln!("assemble error: {e}");
                    std::process::exit(1);
                });
            let target = match &clip_pack {
                Some(cp) => visual_cast::target_joints_from_clip_glb(cp),
                None if bone_profile == BoneProfile::FirstPerson => ch
                    .skinning
                    .joint_ids
                    .iter()
                    .zip(&ch.skinning.joint_rest_positions)
                    .map(|(name, &translation)| TargetJoint {
                        name: name.clone(),
                        translation,
                        rotation: [0.0, 0.0, 0.0, 1.0],
                    })
                    .collect(),
                None => t_pose(),
            };
            let rig = fit_rest(&mut ch.body, &ch.skinning, &target).unwrap_or_else(|e| {
                eprintln!("fit_rest error: {e}");
                std::process::exit(1);
            });
            rig.repose_worn(&mut ch.wardrobe);
            rig.repose_garments(&mut ch.garments);
            rig.repose_eyeballs(&mut ch.eyes);
            let anchors = rig.repose_first_person_anchors(&ch.first_person_anchors());
            let face = ch.expressions.take().map(|expr| {
                rig.fit_face(expr, &ch.skinning).unwrap_or_else(|e| {
                    eprintln!("fit_face error: {e}");
                    std::process::exit(1);
                })
            });
            let skin_nearest = ch.skin_texture.as_ref().is_some_and(|t| t.nearest);
            let skin_png = ch
                .skin_texture
                .as_ref()
                .map(|t| encode_png_rgba(t.width, t.height, &t.rgba));
            let iris_png = ch
                .iris_texture
                .as_ref()
                .map(|t| encode_png_rgba(t.width, t.height, &t.rgba));
            let surface = match &skin_png {
                Some(png) => BodySurface::Texture {
                    png,
                    nearest: skin_nearest,
                },
                None => BodySurface::Color([0.82, 0.68, 0.56, 1.0]),
            };
            let built = build_character_glb(CharacterGlbOptions {
                body: &ch.body,
                skinning: &ch.skinning,
                rig: &rig,
                surface,
                worn: &ch.wardrobe,
                pieces: &bundle.wardrobe_pieces,
                piece_textures: true,
                face: face.as_ref(),
                eyes: Some(&ch.eyes),
                iris_png: iris_png.as_deref(),
                iris_nearest: ch
                    .iris_texture
                    .as_ref()
                    .map_or(recipe.face_layers.nearest, |t| t.nearest),
                garments: Some(&ch.garments),
                garment_textures: Some(bundle.garment_textures()),
            });
            if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).unwrap_or_else(|e| {
                    eprintln!("create {}: {e}", parent.display());
                    std::process::exit(1);
                });
            }
            std::fs::write(&out_path, &built.bytes).unwrap_or_else(|e| {
                eprintln!("write {}: {e}", out_path.display());
                std::process::exit(1);
            });
            if crunch_export {
                let path = out_path.with_extension("crunch.json");
                let result = (|| -> std::result::Result<(), Box<dyn std::error::Error>> {
                    let settings = crunch::Settings::from_recipe(&std::fs::read(&recipe_path)?)?
                        .unwrap_or_default();
                    let field = crunch::bake(&bundle, &ch, anchors)?;
                    let regions = built
                        .materials
                        .iter()
                        .map(|slot| crunch::region(&slot.kind, &bundle))
                        .collect();
                    write_crunch(&path, &Snapshot { settings, field }, regions)?;
                    Ok(())
                })();
                if let Err(e) = result {
                    eprintln!("GLB written, crunch export failed: {e}");
                    std::process::exit(1);
                }
                eprintln!("Wrote {}", path.display());
            }
            let summary = json!({
                "out": out_path.display().to_string(),
                "bytes": built.bytes.len(),
                "lod": format!("{:?}", lod),
                "boneProfile": bone_profile,
                "headless": headless,
                "eyeClearanceM": eye_clearance_m,
                "joints": rig.joint_ids.len(),
                "eyeAnchorRest": anchors.eye_rest,
                "firstPersonAnchors": anchors,
                "verts": ch.body.positions.len() / 3,
                "tris": ch.body.indices.len() / 3,
                "boundsMin": built.bounds_min,
                "boundsMax": built.bounds_max,
                "materials": built.materials.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
                "warnings": ch.warnings,
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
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
                            ..AssembleOptions::default()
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
                            ..AssembleOptions::default()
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
                            ..AssembleOptions::default()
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
            let mut headless = false;
            let mut i = 3usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--headless" => headless = true,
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
                headless,
            );
        }
        _ => {
            usage();
            std::process::exit(2);
        }
    }
}
