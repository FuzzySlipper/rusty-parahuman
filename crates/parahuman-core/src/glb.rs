//! A fitted body as a skinned glTF 2.0 binary.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::bone_map::QuantizedSkinning;
use crate::eyes::{Eyeballs, SCLERA_COLOR_LINEAR};
use crate::garments::FittedGarments;
use crate::morph::BodyMeshData;
use crate::rest::{Face, FittedRig};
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

/// Converts an sRGB `[r, g, b]` tint (neutral-silver normalized by `1 / 0.78`
/// for Asset Studio tintable beards) to linear RGBA factors.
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

/// Optional extra skinned surfaces merged into a body GLB by [`write_character_glb`].
#[derive(Default)]
pub struct GlbExtras<'a> {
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

/// Writes `body` and its `worn` wardrobe (re-posed into `rig`'s rest),
/// skinned by `skinning` to `rig`, as GLB bytes: the joints as nodes under
/// their parents with the root at the scene's top, then a `body` node
/// holding the body's skinned mesh, optional `worn` node for static worn parts
/// and mouth interior, and optional `worn-morph` node for worn parts carrying
/// facial morph targets (e.g. a 3D beard). A `face` puts its expressions on
/// the body's mesh as morph targets named in `extras.targetNames`. Pieces'
/// textures are written into the GLB when `piece_textures` is set; otherwise
/// their materials keep only their factors. The same inputs write the same bytes.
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
    write_character_glb(
        body,
        skinning,
        rig,
        surface,
        worn,
        pieces,
        piece_textures,
        face,
        GlbExtras::default(),
    )
}

/// Like [`write_body_glb`], additionally emitting procedural eyeballs (sclera
/// + iris) and rigid-baked canonical garment shells from `extras`.
#[allow(clippy::too_many_arguments)]
pub fn write_character_glb(
    body: &BodyMeshData,
    skinning: &QuantizedSkinning,
    rig: &FittedRig,
    surface: BodySurface<'_>,
    worn: &Worn,
    pieces: &[WardrobePiece],
    piece_textures: bool,
    face: Option<&Face>,
    extras: GlbExtras<'_>,
) -> Vec<u8> {
    let mut bin = Binary::default();
    let mut body_primitive = bin.primitive(
        &body.positions,
        &body.normals,
        &body.uvs,
        &skinning.joints_4,
        &skinning.weights_4,
        &body.indices,
        0,
    );
    let mut body_mesh = json!({ "name": "body" });
    if let Some(face) = face {
        let targets: Vec<Value> = face
            .targets
            .iter()
            .map(|target| json!({ "POSITION": bin.sparse_vec3(&target.deltas) }))
            .collect();
        body_primitive["targets"] = Value::Array(targets);
        body_mesh["weights"] = json!(vec![0.0f32; face.targets.len()]);
        body_mesh["extras"] = json!({
            "targetNames": face.targets.iter().map(|target| target.name).collect::<Vec<_>>(),
        });
    }
    body_mesh["primitives"] = json!([body_primitive]);

    let material_entries = worn_material_pieces(worn);
    let mut static_primitives = Vec::new();
    let mut morph_meshes: Vec<(&str, Value)> = Vec::new();

    for part in &worn.parts {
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
    if let Some(face) = face {
        let mouth = &face.mouth;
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
    let eyes_slots = if let Some(eyes) = extras.eyes {
        let sclera_slot = next_slot;
        let iris_slot = next_slot + 1;
        next_slot += 2;
        static_primitives.push(bin.primitive(
            &eyes.sclera.positions,
            &eyes.sclera.normals,
            &eyes.sclera.uvs,
            &eyes.sclera.joints_4,
            &eyes.sclera.weights_4,
            &eyes.sclera.indices,
            sclera_slot,
        ));
        static_primitives.push(bin.primitive(
            &eyes.iris.positions,
            &eyes.iris.normals,
            &eyes.iris.uvs,
            &eyes.iris.joints_4,
            &eyes.iris.weights_4,
            &eyes.iris.indices,
            iris_slot,
        ));
        Some((sclera_slot, iris_slot))
    } else {
        None
    };
    let garment_first_slot = next_slot;
    if let Some(garments) = extras.garments {
        for g in &garments.rigid {
            if g.indices.is_empty() {
                continue;
            }
            static_primitives.push(bin.primitive(
                &g.positions,
                &g.normals,
                &g.uvs,
                &g.joints_4,
                &g.weights_4,
                &g.indices,
                next_slot,
            ));
            next_slot += 1;
        }
    }
    let _ = (eyes_slots, garment_first_slot);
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
    for entry in &material_entries {
        let piece = &pieces[entry.piece];
        let surface = &piece.material;
        let base_color = match entry.tint_srgb {
            Some(rgb) => {
                let lin = srgb_to_linear_rgb(rgb);
                [
                    surface.base_color[0] * lin[0],
                    surface.base_color[1] * lin[1],
                    surface.base_color[2] * lin[2],
                    surface.base_color[3],
                ]
            }
            None => surface.base_color,
        };
        let mut pbr = json!({
            "baseColorFactor": base_color,
            "metallicFactor": surface.metallic,
            "roughnessFactor": surface.roughness,
        });
        if let Some(image) = surface.texture.as_ref().filter(|_| piece_textures) {
            let filter = if image.nearest { NEAREST } else { LINEAR };
            let index = texture(
                &mut bin,
                &image.bytes,
                &image.mime_type,
                json!({ "magFilter": filter, "minFilter": filter }),
            );
            pbr["baseColorTexture"] = json!({ "index": index });
        }
        materials.push(json!({
            "name": format!("{}/{}", piece.slot, piece.id),
            "pbrMetallicRoughness": pbr,
            "doubleSided": surface.double_sided,
        }));
    }
    if face.is_some() {
        materials.push(json!({
            "name": "mouth",
            "pbrMetallicRoughness": {
                "baseColorFactor": MOUTH_COLOR,
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
        }));
    }
    if extras.eyes.is_some() {
        materials.push(json!({
            "name": "eye/sclera",
            "pbrMetallicRoughness": {
                "baseColorFactor": SCLERA_COLOR_LINEAR,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.15,
            },
        }));
        let mut iris_pbr = json!({
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.12,
        });
        if let Some(png) = extras.iris_png {
            let filter = if extras.iris_nearest { NEAREST } else { LINEAR };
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
        materials.push(json!({
            "name": "eye/iris",
            "pbrMetallicRoughness": iris_pbr,
        }));
    }
    if let Some(garments) = extras.garments {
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
            if let (Some(file), Some(tex_map)) = (&g.texture_file, extras.garment_textures) {
                if let Some(bytes) = tex_map.get(file) {
                    let filter = if g.nearest { NEAREST } else { LINEAR };
                    let index = texture(
                        &mut bin,
                        bytes,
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
            materials.push(json!({
                "name": format!("garment/{}", g.id),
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
    out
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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
