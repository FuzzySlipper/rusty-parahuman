//! A fitted body as a skinned glTF 2.0 binary.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::bone_map::QuantizedSkinning;
use crate::eyes::Eyeballs;
use crate::garments::FittedGarments;
use crate::morph::BodyMeshData;
use crate::outside::{outermost, Shell};
use crate::rest::{Face, FittedRig};
use crate::tint::dye_tint_png;
use crate::wardrobe::{WardrobePiece, Worn};

const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const FLOAT: u32 = 5126;
const UNSIGNED_SHORT: u32 = 5123;
const UNSIGNED_INT: u32 = 5125;
const NEAREST: u32 = 9728;
const LINEAR: u32 = 9729;
const CLAMP_TO_EDGE: u32 = 33071;
/// The mouth interior's matte dark red, linear.
const MOUTH_COLOR: [f32; 4] = [0.035, 0.008, 0.008, 1.0];

/// The body's surface: a PNG drawn on its canonical UVs, or one colour.
pub enum BodySurface<'a> {
    Texture { png: &'a [u8], nearest: bool },
    Color([f32; 4]),
}

/// One distinct worn-piece material slot in a written body GLB:
/// material slot `0` is skin, slot `1 + i` is `entries[i]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WornMaterialEntry {
    pub piece: usize,
    pub tint_srgb: Option<[u8; 3]>,
}

/// The distinct `(piece, tint_srgb)` materials of `worn` in the order their
/// materials follow the body's: material slot 0 is the skin, slot `1 + i` is
/// `entries[i]`.
pub fn worn_material_pieces(worn: &Worn) -> Vec<WornMaterialEntry> {
    let mut entries: Vec<WornMaterialEntry> = Vec::new();
    for part in &worn.parts {
        let entry = WornMaterialEntry {
            piece: part.piece,
            tint_srgb: part.tint_srgb,
        };
        if !entries.contains(&entry) {
            entries.push(entry);
        }
    }
    entries
}

/// Converts an sRGB `[r, g, b]` triple (0..=255) to linear RGB `[0.0..=1.0]`.
pub fn srgb_to_linear_rgb(rgb: [u8; 3]) -> [f32; 3] {
    rgb.map(|byte| {
        let c = f32::from(byte) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

/// Identifies what one material slot in a [`BuiltGlb`] represents so consumers
/// never have to re-derive material slots from the GLB's layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlbMaterialKind {
    Skin,
    WardrobePiece {
        piece: usize,
        tint_srgb: Option<[u8; 3]>,
    },
    Mouth,
    EyeSclera,
    EyeIris,
    Garment {
        id: String,
        slot: String,
        texture_file: Option<String>,
        nearest: bool,
        color_srgb: [u8; 3],
        tint_srgb: Option<[u8; 3]>,
    },
}

/// One material slot entry in a [`BuiltGlb`], in exact glTF material index order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlbMaterialSlot {
    pub slot: u32,
    pub name: String,
    pub kind: GlbMaterialKind,
}

/// A built skinned character GLB together with everything an engine consumer
/// needs to admit and bind it without re-parsing the GLB or re-deriving its
/// layout (bounds, material table, joint names, morph target names).
#[derive(Debug, Clone)]
pub struct BuiltGlb {
    pub bytes: Vec<u8>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub materials: Vec<GlbMaterialSlot>,
    pub joint_ids: Vec<String>,
    /// Joint IDs marked `optional: true` in `bone-map.json` (absent from
    /// standard 22-joint Mixamo clip packs without warning).
    pub optional_joint_ids: Vec<String>,
    pub morph_target_names: Vec<String>,
}

/// Inputs to [`build_character_glb`].
pub struct CharacterGlbOptions<'a> {
    pub body: &'a BodyMeshData,
    pub skinning: &'a QuantizedSkinning,
    pub rig: &'a FittedRig,
    pub surface: BodySurface<'a>,
    pub worn: &'a Worn,
    pub pieces: &'a [WardrobePiece],
    pub piece_textures: bool,
    pub face: Option<&'a Face>,
    /// Procedural 3D eyeballs (sclera + iris) re-posed into the target rig rest.
    pub eyes: Option<&'a Eyeballs>,
    /// Optional PNG-encoded iris texture for the iris primitive.
    pub iris_png: Option<&'a [u8]>,
    /// Nearest-neighbor filtering for the iris texture.
    pub iris_nearest: bool,
    /// Fitted rigid garment shells (re-posed into the target rig rest).
    /// Opted-in soft garments in `garments.soft` are omitted from the GLB.
    pub garments: Option<&'a FittedGarments>,
    /// Optional garment texture PNG bytes keyed by garments-index `file`.
    pub garment_textures: Option<&'a BTreeMap<String, Vec<u8>>>,
}

/// Writes `body` and its `worn` wardrobe (re-posed into `rig`'s rest) as GLB
/// bytes without eyes or garments. Prefer [`build_character_glb`] when a
/// consumer needs the material table, bounds, joints, or morph target names.
#[allow(clippy::too_many_arguments)]
pub fn write_body_glb(
    body: &BodyMeshData,
    skinning: &QuantizedSkinning,
    rig: &FittedRig,
    surface: BodySurface<'_>,
    worn: &Worn,
    pieces: &[WardrobePiece],
    piece_textures: bool,
    face: Option<&Face>,
) -> Vec<u8> {
    build_character_glb(CharacterGlbOptions {
        body,
        skinning,
        rig,
        surface,
        worn,
        pieces,
        piece_textures,
        face,
        eyes: None,
        iris_png: None,
        iris_nearest: true,
        garments: None,
        garment_textures: None,
    })
    .bytes
}

/// Builds a skinned glTF 2.0 binary for a character together with its combined
/// bounds, ordered material table, joint names, and morph target names.
///
/// The same inputs always produce identical bytes.
pub fn build_character_glb(opts: CharacterGlbOptions<'_>) -> BuiltGlb {
    let CharacterGlbOptions {
        body,
        skinning,
        rig,
        surface,
        worn,
        pieces,
        piece_textures,
        face,
        eyes,
        iris_png,
        iris_nearest,
        garments,
        garment_textures,
    } = opts;
    let eyes = eyes.filter(|e| !e.is_empty());
    let has_mouth = face.is_some_and(|f| !f.mouth.indices.is_empty());
    let has_sclera = eyes.is_some_and(|e| !e.sclera.indices.is_empty());
    let has_iris = eyes.is_some_and(|e| !e.iris.indices.is_empty());

    let mut bin = Binary::default();
    let outside = garments
        .filter(|garments| garments.rigid.iter().any(|garment| garment.held.is_some()))
        .map(|garments| outside_of(body, worn, pieces, garments));
    let mut bounds_min = [f32::INFINITY; 3];
    let mut bounds_max = [f32::NEG_INFINITY; 3];
    let mut include_bounds = |positions: &[f32]| {
        for p in positions.as_chunks::<3>().0 {
            for a in 0..3 {
                bounds_min[a] = bounds_min[a].min(p[a]);
                bounds_max[a] = bounds_max[a].max(p[a]);
            }
        }
    };
    let mut body_mesh = json!({ "name": "body" });
    let mut morph_target_names = Vec::new();
    let mut body_primitives = Vec::new();
    if !body.indices.is_empty() {
        include_bounds(&body.positions);
        let mut body_primitive = bin.primitive(
            &body.positions,
            &body.normals,
            &body.uvs,
            &skinning.joints_4,
            &skinning.weights_4,
            &body.indices,
            0,
        );
        if let Some(outside) = &outside {
            bin.values(&mut body_primitive, "_OUTSIDE", &outside.body);
        }
        if let Some(face) = face {
            let targets: Vec<Value> = face
                .targets
                .iter()
                .map(|target| json!({ "POSITION": bin.sparse_vec3(&target.deltas) }))
                .collect();
            morph_target_names = face
                .targets
                .iter()
                .map(|target| target.name.to_owned())
                .collect();
            body_primitive["targets"] = Value::Array(targets);
            body_mesh["weights"] = json!(vec![0.0f32; face.targets.len()]);
            body_mesh["extras"] = json!({
                "targetNames": morph_target_names,
            });
        }
        body_primitives.push(body_primitive);
    }
    body_mesh["primitives"] = Value::Array(body_primitives);

    let material_entries = worn_material_pieces(worn);
    let mut static_primitives = Vec::new();
    let mut morph_meshes: Vec<(&str, Value)> = Vec::new();

    for (index, part) in worn.parts.iter().enumerate() {
        if part.indices.is_empty() {
            continue;
        }
        include_bounds(&part.positions);
        let entry = WornMaterialEntry {
            piece: part.piece,
            tint_srgb: part.tint_srgb,
        };
        let slot = 1 + material_entries
            .iter()
            .position(|&e| e == entry)
            .expect("every worn piece has a material");
        let mut prim = bin.primitive(
            &part.positions,
            &part.normals,
            &part.uvs,
            &part.joints_4,
            &part.weights_4,
            &part.indices,
            slot,
        );
        if let Some(outside) = &outside {
            bin.values(&mut prim, "_OUTSIDE", &outside.worn[index]);
        }
        if !part.morph_targets.is_empty() {
            let targets: Vec<Value> = part
                .morph_targets
                .iter()
                .map(|target| json!({ "POSITION": bin.sparse_vec3(&target.deltas) }))
                .collect();
            prim["targets"] = Value::Array(targets);
            let target_names: Vec<&str> = part.morph_targets.iter().map(|t| t.name).collect();
            let mesh_name = pieces[part.piece].slot.as_str();
            morph_meshes.push((
                mesh_name,
                json!({
                    "name": mesh_name,
                    "primitives": [prim],
                    "weights": vec![0.0f32; part.morph_targets.len()],
                    "extras": { "targetNames": target_names },
                }),
            ));
        } else {
            static_primitives.push(prim);
        }
    }

    let mut next_slot = 1 + material_entries.len();
    if has_mouth {
        let mouth = &face.expect("has_mouth implies face is Some").mouth;
        include_bounds(&mouth.positions);
        static_primitives.push(bin.primitive(
            &mouth.positions,
            &mouth.normals,
            &vec![0.0; mouth.positions.len() / 3 * 2],
            &mouth.joints_4,
            &mouth.weights_4,
            &mouth.indices,
            next_slot,
        ));
        next_slot += 1;
    }
    if let Some(eyes) = eyes {
        if has_sclera {
            let sclera_slot = next_slot;
            next_slot += 1;
            include_bounds(&eyes.sclera.positions);
            static_primitives.push(bin.primitive(
                &eyes.sclera.positions,
                &eyes.sclera.normals,
                &eyes.sclera.uvs,
                &eyes.sclera.joints_4,
                &eyes.sclera.weights_4,
                &eyes.sclera.indices,
                sclera_slot,
            ));
        }
        if has_iris {
            let iris_slot = next_slot;
            next_slot += 1;
            include_bounds(&eyes.iris.positions);
            static_primitives.push(bin.primitive(
                &eyes.iris.positions,
                &eyes.iris.normals,
                &eyes.iris.uvs,
                &eyes.iris.joints_4,
                &eyes.iris.weights_4,
                &eyes.iris.indices,
                iris_slot,
            ));
        }
    }
    if let Some(garments) = garments {
        for (index, g) in garments.rigid.iter().enumerate() {
            if g.indices.is_empty() {
                continue;
            }
            include_bounds(&g.positions);
            let mut prim = bin.primitive(
                &g.positions,
                &g.normals,
                &g.uvs,
                &g.joints_4,
                &g.weights_4,
                &g.indices,
                next_slot,
            );
            if let Some(outside) = &outside {
                bin.values(&mut prim, "_OUTSIDE", &outside.garments[index]);
            }
            if let Some(held) = &g.held {
                // Adjust the loose panel only after computing the collision
                // surface. The shared pins and rest fitting stay unchanged.
                let paired = if g.garment == "skirt" {
                    garments
                        .rigid
                        .iter()
                        .find(|outer| outer.garment == "coat")
                        .and_then(|coat| {
                            coat.held
                                .as_ref()
                                .map(|pins| match_hold(&g.positions, held, &coat.positions, pins))
                        })
                } else {
                    None
                };
                bin.values(&mut prim, "_HELD", paired.as_deref().unwrap_or(held));
            }
            static_primitives.push(prim);
            next_slot += 1;
        }
    }
    let inverse_binds: Vec<f32> = rig.inverse_binds.iter().flatten().copied().collect();
    let inverse_binds = bin.accessor(
        f32_bytes(&inverse_binds),
        0,
        FLOAT,
        rig.inverse_binds.len(),
        "MAT4",
        None,
    );

    let joint_count = rig.joint_ids.len();
    let mut nodes: Vec<Value> = (0..joint_count)
        .map(|j| {
            let children: Vec<usize> = (0..joint_count)
                .filter(|&c| rig.joint_parents[c] == Some(j as u16))
                .collect();
            let mut node = json!({
                "name": rig.joint_ids[j],
                "translation": rig.local_translations[j],
                "rotation": rig.local_rotations[j],
            });
            if !children.is_empty() {
                node["children"] = json!(children);
            }
            node
        })
        .collect();
    nodes.push(json!({ "name": "body", "mesh": 0, "skin": 0 }));
    let mut meshes = vec![body_mesh];
    if !static_primitives.is_empty() {
        let mesh_index = meshes.len();
        nodes.push(json!({ "name": "worn", "mesh": mesh_index, "skin": 0 }));
        meshes.push(json!({ "name": "worn", "primitives": static_primitives }));
    }
    for (name, mesh) in morph_meshes {
        let mesh_index = meshes.len();
        nodes.push(json!({ "name": name, "mesh": mesh_index, "skin": 0 }));
        meshes.push(mesh);
    }
    let roots: Vec<usize> = (0..joint_count)
        .filter(|&j| rig.joint_parents[j].is_none())
        .chain(joint_count..nodes.len())
        .collect();

    let mut document = json!({
        "asset": { "version": "2.0", "generator": "rusty-parahuman" },
        "scene": 0,
        "scenes": [{ "nodes": roots }],
        "nodes": nodes,
        "skins": [{
            "joints": (0..joint_count).collect::<Vec<_>>(),
            "inverseBindMatrices": inverse_binds,
        }],
        "meshes": meshes,
    });
    let mut images = Vec::new();
    let mut samplers = Vec::new();
    let mut textures = Vec::new();
    let mut texture = |bin: &mut Binary, bytes: &[u8], mime: &str, sampler: Value| {
        let view = bin.view(bytes.to_vec(), 0);
        images.push(json!({ "bufferView": view, "mimeType": mime }));
        samplers.push(sampler);
        textures.push(json!({ "sampler": samplers.len() - 1, "source": images.len() - 1 }));
        textures.len() - 1
    };
    let mut materials = vec![match surface {
        BodySurface::Texture { png, nearest } => {
            let filter = if nearest { NEAREST } else { LINEAR };
            let index = texture(
                &mut bin,
                png,
                "image/png",
                json!({
                    "magFilter": filter,
                    "minFilter": filter,
                    "wrapS": CLAMP_TO_EDGE,
                    "wrapT": CLAMP_TO_EDGE,
                }),
            );
            json!({
                "name": "skin",
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": index },
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
            })
        }
        BodySurface::Color(color) => json!({
            "name": "skin",
            "pbrMetallicRoughness": {
                "baseColorFactor": color,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
        }),
    }];
    let mut material_table = vec![GlbMaterialSlot {
        slot: 0,
        name: "skin".to_owned(),
        kind: GlbMaterialKind::Skin,
    }];
    for entry in &material_entries {
        let piece = &pieces[entry.piece];
        let surface = &piece.material;
        let name = format!("{}/{}", piece.slot, piece.id);
        let tinted_png = match (
            surface.texture.as_ref().filter(|_| piece_textures),
            entry.tint_srgb,
        ) {
            (Some(image), Some(rgb)) if image.mime_type == "image/png" => {
                dye_tint_png(&name, &image.bytes, rgb)
            }
            _ => None,
        };
        // Matches Asset Studio `packages/editors/src/parahuman-wardrobe.ts::mountWardrobeOnHuman`:
        // textured tintable pieces apply shadow-preserving `dyeTintRgb01` to the
        // PNG (keeping baseColorFactor neutral white); untextured or non-PNG
        // pieces replace baseColorFactor RGB directly.
        let base_color = if tinted_png.is_some() {
            [1.0, 1.0, 1.0, surface.base_color[3]]
        } else {
            match entry.tint_srgb {
                Some(rgb) => {
                    let lin = srgb_to_linear_rgb(rgb);
                    [lin[0], lin[1], lin[2], surface.base_color[3]]
                }
                None => surface.base_color,
            }
        };
        let mut pbr = json!({
            "baseColorFactor": base_color,
            "metallicFactor": surface.metallic,
            "roughnessFactor": surface.roughness,
        });
        if let Some(image) = surface.texture.as_ref().filter(|_| piece_textures) {
            let filter = if image.nearest { NEAREST } else { LINEAR };
            let bytes = tinted_png.as_deref().unwrap_or(&image.bytes);
            let index = texture(
                &mut bin,
                bytes,
                &image.mime_type,
                json!({ "magFilter": filter, "minFilter": filter }),
            );
            pbr["baseColorTexture"] = json!({ "index": index });
        }
        material_table.push(GlbMaterialSlot {
            slot: materials.len() as u32,
            name: name.clone(),
            kind: GlbMaterialKind::WardrobePiece {
                piece: entry.piece,
                tint_srgb: entry.tint_srgb,
            },
        });
        materials.push(json!({
            "name": name,
            "pbrMetallicRoughness": pbr,
            "doubleSided": surface.double_sided,
        }));
    }
    if has_mouth {
        material_table.push(GlbMaterialSlot {
            slot: materials.len() as u32,
            name: "mouth".to_owned(),
            kind: GlbMaterialKind::Mouth,
        });
        materials.push(json!({
            "name": "mouth",
            "pbrMetallicRoughness": {
                "baseColorFactor": MOUTH_COLOR,
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
        }));
    }
    if let Some(eyeballs) = eyes {
        if has_sclera {
            material_table.push(GlbMaterialSlot {
                slot: materials.len() as u32,
                name: "eye/sclera".to_owned(),
                kind: GlbMaterialKind::EyeSclera,
            });
            materials.push(json!({
                "name": "eye/sclera",
                "pbrMetallicRoughness": {
                    "baseColorFactor": eyeballs.sclera_color_linear(),
                    "metallicFactor": 0.0,
                    "roughnessFactor": eyeballs.sclera_roughness,
                },
            }));
        }
        if has_iris {
            let mut iris_pbr = json!({
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.12,
            });
            if let Some(png) = iris_png {
                let filter = if iris_nearest { NEAREST } else { LINEAR };
                let index = texture(
                    &mut bin,
                    png,
                    "image/png",
                    json!({
                        "magFilter": filter,
                        "minFilter": filter,
                        "wrapS": CLAMP_TO_EDGE,
                        "wrapT": CLAMP_TO_EDGE,
                    }),
                );
                iris_pbr["baseColorTexture"] = json!({ "index": index });
            }
            material_table.push(GlbMaterialSlot {
                slot: materials.len() as u32,
                name: "eye/iris".to_owned(),
                kind: GlbMaterialKind::EyeIris,
            });
            materials.push(json!({
                "name": "eye/iris",
                "pbrMetallicRoughness": iris_pbr,
            }));
        }
    }
    if let Some(garments) = garments {
        for g in &garments.rigid {
            if g.indices.is_empty() {
                continue;
            }
            let lin = srgb_to_linear_rgb(g.color_srgb);
            let is_armor = g.slot == "armor";
            let mut pbr = json!({
                "baseColorFactor": [lin[0], lin[1], lin[2], 1.0],
                "metallicFactor": if is_armor { 0.65 } else { 0.0 },
                "roughnessFactor": if is_armor { 0.35 } else { 0.85 },
            });
            if let (Some(file), Some(tex_map)) = (&g.texture_file, garment_textures) {
                if let Some(bytes) = tex_map.get(file) {
                    let tinted = g.tint_srgb.and_then(|rgb| dye_tint_png(file, bytes, rgb));
                    let active_bytes = tinted.as_deref().unwrap_or(bytes);
                    let filter = if g.nearest { NEAREST } else { LINEAR };
                    let index = texture(
                        &mut bin,
                        active_bytes,
                        "image/png",
                        json!({
                            "magFilter": filter,
                            "minFilter": filter,
                            "wrapS": CLAMP_TO_EDGE,
                            "wrapT": CLAMP_TO_EDGE,
                        }),
                    );
                    pbr["baseColorTexture"] = json!({ "index": index });
                }
            }
            let name = format!("garment/{}", g.id);
            material_table.push(GlbMaterialSlot {
                slot: materials.len() as u32,
                name: name.clone(),
                kind: GlbMaterialKind::Garment {
                    id: g.id.clone(),
                    slot: g.slot.clone(),
                    texture_file: g.texture_file.clone(),
                    nearest: g.nearest,
                    color_srgb: g.color_srgb,
                    tint_srgb: g.tint_srgb,
                },
            });
            materials.push(json!({
                "name": name,
                "pbrMetallicRoughness": pbr,
                "doubleSided": !is_armor,
            }));
        }
    }
    document["materials"] = Value::Array(materials);
    if !images.is_empty() {
        document["images"] = Value::Array(images);
        document["samplers"] = Value::Array(samplers);
        document["textures"] = Value::Array(textures);
    }
    document["accessors"] = Value::Array(bin.accessors);
    document["bufferViews"] = Value::Array(bin.views);
    document["buffers"] = json!([{ "byteLength": bin.bytes.len() }]);

    let mut text = serde_json::to_vec(&document).expect("a glTF document serializes");
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let total = 12 + 8 + text.len() + 8 + bin.bytes.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&text);
    out.extend_from_slice(&(bin.bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin.bytes);
    if !bounds_min[0].is_finite() {
        bounds_min = [0.0; 3];
        bounds_max = [0.0; 3];
    }
    BuiltGlb {
        bytes: out,
        bounds_min,
        bounds_max,
        materials: material_table,
        joint_ids: rig.joint_ids.clone(),
        optional_joint_ids: skinning.optional_joint_ids.clone(),
        morph_target_names,
    }
}

#[derive(Default)]
struct Binary {
    bytes: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Binary {
    /// Writes one skinned triangle list and returns its primitive.
    #[allow(clippy::too_many_arguments)]
    fn primitive(
        &mut self,
        positions: &[f32],
        normals: &[f32],
        uvs: &[f32],
        joints: &[[u16; 4]],
        weights: &[[f32; 4]],
        indices: &[u32],
        material: usize,
    ) -> Value {
        let vertices = positions.len() / 3;
        let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in positions.as_chunks::<3>().0 {
            for a in 0..3 {
                min[a] = min[a].min(p[a]);
                max[a] = max[a].max(p[a]);
            }
        }
        let position = self.accessor(
            f32_bytes(positions),
            ARRAY_BUFFER,
            FLOAT,
            vertices,
            "VEC3",
            Some((min.to_vec(), max.to_vec())),
        );
        let normal = self.accessor(
            f32_bytes(normals),
            ARRAY_BUFFER,
            FLOAT,
            vertices,
            "VEC3",
            None,
        );
        let uv = self.accessor(f32_bytes(uvs), ARRAY_BUFFER, FLOAT, vertices, "VEC2", None);
        let joint_bytes = joints
            .iter()
            .flatten()
            .flat_map(|j| j.to_le_bytes())
            .collect();
        let joints = self.accessor(
            joint_bytes,
            ARRAY_BUFFER,
            UNSIGNED_SHORT,
            vertices,
            "VEC4",
            None,
        );
        let weights: Vec<f32> = weights.iter().flatten().copied().collect();
        let weights = self.accessor(
            f32_bytes(&weights),
            ARRAY_BUFFER,
            FLOAT,
            vertices,
            "VEC4",
            None,
        );
        let indices = if vertices <= usize::from(u16::MAX) {
            let bytes = indices
                .iter()
                .flat_map(|&i| (i as u16).to_le_bytes())
                .collect();
            self.accessor(
                bytes,
                ELEMENT_ARRAY_BUFFER,
                UNSIGNED_SHORT,
                indices.len(),
                "SCALAR",
                None,
            )
        } else {
            let bytes = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            self.accessor(
                bytes,
                ELEMENT_ARRAY_BUFFER,
                UNSIGNED_INT,
                indices.len(),
                "SCALAR",
                None,
            )
        };
        json!({
            "attributes": {
                "POSITION": position,
                "NORMAL": normal,
                "TEXCOORD_0": uv,
                "JOINTS_0": joints,
                "WEIGHTS_0": weights,
            },
            "indices": indices,
            "material": material,
        })
    }

    /// Gives `primitive` the attribute `name`, a float a vertex.
    fn values(&mut self, primitive: &mut Value, name: &str, values: &[f32]) {
        let accessor = self.accessor(
            f32_bytes(values),
            ARRAY_BUFFER,
            FLOAT,
            values.len(),
            "SCALAR",
            None,
        );
        primitive["attributes"][name] = json!(accessor);
    }

    /// Writes a float VEC3 accessor of `values` (three per vertex) holding
    /// only its nonzero vertices, as a sparse accessor over zeros.
    fn sparse_vec3(&mut self, values: &[f32]) -> usize {
        let vertices = values.as_chunks::<3>().0;
        let (mut min, mut max) = ([0.0f32; 3], [0.0f32; 3]);
        let mut moved: Vec<u32> = Vec::new();
        for (v, value) in vertices.iter().enumerate() {
            if *value != [0.0; 3] {
                moved.push(v as u32);
                for a in 0..3 {
                    min[a] = min[a].min(value[a]);
                    max[a] = max[a].max(value[a]);
                }
            }
        }
        // A sparse accessor names at least one element.
        if moved.is_empty() {
            moved.push(0);
        }
        let indices = self.view(moved.iter().flat_map(|i| i.to_le_bytes()).collect(), 0);
        let moved_values: Vec<f32> = moved.iter().flat_map(|&v| vertices[v as usize]).collect();
        let values = self.view(f32_bytes(&moved_values), 0);
        self.accessors.push(json!({
            "componentType": FLOAT,
            "count": vertices.len(),
            "type": "VEC3",
            "min": min,
            "max": max,
            "sparse": {
                "count": moved.len(),
                "indices": { "bufferView": indices, "componentType": UNSIGNED_INT },
                "values": { "bufferView": values },
            },
        }));
        self.accessors.len() - 1
    }

    /// Appends a 4-byte aligned buffer view; `target` 0 leaves it untargeted.
    fn view(&mut self, data: Vec<u8>, target: u32) -> usize {
        let offset = self.bytes.len();
        let length = data.len();
        self.bytes.extend_from_slice(&data);
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.push(0);
        }
        let mut view = json!({ "buffer": 0, "byteOffset": offset, "byteLength": length });
        if target != 0 {
            view["target"] = json!(target);
        }
        self.views.push(view);
        self.views.len() - 1
    }

    fn accessor(
        &mut self,
        data: Vec<u8>,
        target: u32,
        component_type: u32,
        count: usize,
        kind: &str,
        bounds: Option<(Vec<f32>, Vec<f32>)>,
    ) -> usize {
        let view = self.view(data, target);
        let mut accessor = json!({
            "bufferView": view,
            "componentType": component_type,
            "count": count,
            "type": kind,
        });
        if let Some((min, max)) = bounds {
            accessor["min"] = json!(min);
            accessor["max"] = json!(max);
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }
}

/// 1 for each vertex cloth may rest on, by the mesh it is of.
struct Outside {
    body: Vec<f32>,
    worn: Vec<Vec<f32>>,
    garments: Vec<Vec<f32>>,
}

fn outside_of(
    body: &BodyMeshData,
    worn: &Worn,
    pieces: &[WardrobePiece],
    garments: &FittedGarments,
) -> Outside {
    let mut shells = vec![Shell {
        positions: &body.positions,
        indices: &body.indices,
        lined: false,
        held: None,
    }];
    shells.extend(worn.parts.iter().map(|part| Shell {
        positions: &part.positions,
        indices: &part.indices,
        lined: pieces[part.piece].slot == "boots",
        held: None,
    }));
    shells.extend(garments.rigid.iter().map(|garment| Shell {
        positions: &garment.positions,
        indices: &garment.indices,
        lined: false,
        held: garment.held.as_deref(),
    }));
    let mut outside = outermost(&shells);
    let garments = outside.split_off(1 + worn.parts.len());
    let worn = outside.split_off(1);
    Outside {
        body: outside.remove(0),
        worn,
        garments,
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Match Studio's holdSkirtUnderCoat after both shells have been moved
/// into the clip rest. A coat held to the waist cannot give way to a skirt
/// that starts swinging higher up. Never change the shared template pins.
fn match_hold(inner: &[f32], original: &[f32], outer: &[f32], pins: &[f32]) -> Vec<f32> {
    let mut hold = original.to_vec();
    const REACH: f32 = 0.060;
    let band = |y: f32| (y / REACH).floor() as i32;
    let mut rows = std::collections::HashMap::<i32, Vec<([f32; 3], f32)>>::new();
    // Loose vertices count in the nearest search too. A closer flexible
    // panel must win over a pinned point farther up the same coat.
    for (&p, &w) in outer.as_chunks::<3>().0.iter().zip(pins) {
        rows.entry(band(p[1])).or_default().push((p, w));
    }
    for (p, w) in inner.as_chunks::<3>().0.iter().zip(&mut hold) {
        if *w >= 1. {
            continue;
        }
        let mut nearest = REACH * REACH;
        let mut pin = 0.;
        let row = band(p[1]);
        for k in row - 1..=row + 1 {
            for (q, weight) in rows.get(&k).into_iter().flatten() {
                let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                if d < nearest {
                    nearest = d;
                    pin = *weight;
                }
            }
        }
        *w = w.max(pin);
    }
    hold
}

#[test]
fn skirt_respects_nearest_coat_panel_only_within_reach() {
    let skirt = [0., 0.95, 0., 0.1, 0.95, 0., 0.2, 0.95, 0., 0.3, 0.95, 0.];
    let coat = [
        0., 0.97, 0., 0.1, 0.96, 0., 0.1, 0.99, 0., 0.2, 0.95, 0.061, 0.3, 0.95, 0.01,
    ];
    let hold = [0.1, 0., 0., 0.9];
    let hold = match_hold(&skirt, &hold, &coat, &[1., 0.3, 1., 1., 0.4]);
    assert_eq!(hold, [1., 0.3, 0., 0.9]);
}
