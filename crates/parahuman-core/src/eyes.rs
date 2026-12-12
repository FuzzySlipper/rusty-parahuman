//! Procedural UV-mapped 3D eyeballs skinned 100% to `mixamorig:LeftEye` /
//! `mixamorig:RightEye` (Den #11511).
//!
//! Geometry and spherical iris UVs match Asset Studio's `buildMpfbEyes`
//! (`packages/parahuman/src/kernel/builder.ts`) and `face_layers.py`
//! (`workers/py/vdtm_math/face_layers.py`):
//! - Sclera sphere of radius `r = placement.radius * 0.96` centered at
//!   `placement.center`.
//! - Flattened iris dome (`radius = r * 0.48`, Z scale `0.38`, centered at
//!   `+Z = r * 0.88`) parameterized so the `+Z` front pole maps to
//!   `(u = 0.25, v = 0.5)` with `v = 0` at `+Y` (`flipY = false`).

use std::f32::consts::{PI, TAU};

use crate::bone_map::QuantizedSkinning;
use crate::morph::{EyePlacement, FaceLandmarks};
use crate::recipe::Lod;

pub const LEFT_EYE_JOINT: &str = "mixamorig:LeftEye";
pub const RIGHT_EYE_JOINT: &str = "mixamorig:RightEye";
const HEAD_JOINT: &str = "mixamorig:Head";

/// Default neutral off-white sclera sRGB colour matching Asset Studio (`#f2f0ee`).
pub const SCLERA_DEFAULT_SRGB: [u8; 3] = [242, 240, 238];
/// Default glossy sclera roughness for non-pixel modes.
pub const SCLERA_DEFAULT_ROUGHNESS: f32 = 0.15;
/// Warm matte sclera sRGB colour for `amiga-pixel` mode matching Asset Studio
/// `packages/editors/src/parahuman-faces.ts::applyFaceLayersLive` (`#dad2c8`).
pub const SCLERA_AMIGA_SRGB: [u8; 3] = [218, 210, 200];
/// Matte sclera roughness for `amiga-pixel` mode matching Asset Studio (`0.42`).
pub const SCLERA_AMIGA_ROUGHNESS: f32 = 0.42;
/// Linear off-white sclera base colour matching Asset Studio (`#f3f1ee`).
pub const SCLERA_COLOR_LINEAR: [f32; 4] = [0.90, 0.885, 0.86, 1.0];

/// One skinned eyeball sub-mesh (either sclera or iris, covering both eyes).
#[derive(Debug, Clone)]
pub struct EyeballMesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub uvs: Vec<f32>,
    pub indices: Vec<u32>,
    pub joints_4: Vec<[u16; 4]>,
    pub weights_4: Vec<[f32; 4]>,
}

/// Procedural left + right eyeballs in rest pose.
#[derive(Debug, Clone)]
pub struct Eyeballs {
    pub sclera: EyeballMesh,
    pub iris: EyeballMesh,
    pub left_joint: u16,
    pub right_joint: u16,
    /// Sclera sRGB base colour (`[218, 210, 200]` in `amiga-pixel`, `[242, 240, 238]` otherwise).
    pub sclera_srgb: [u8; 3],
    /// Sclera PBR roughness (`0.42` in `amiga-pixel`, `0.15` otherwise).
    pub sclera_roughness: f32,
}

impl Eyeballs {
    /// Empty eyeball geometry (used in headless / FPS assembly so no floating
    /// eyeballs appear in front of the camera).
    pub fn empty(skinning: &QuantizedSkinning) -> Self {
        let head = joint_index(skinning, HEAD_JOINT).unwrap_or(0);
        let left_joint = joint_index(skinning, LEFT_EYE_JOINT).unwrap_or(head);
        let right_joint = joint_index(skinning, RIGHT_EYE_JOINT).unwrap_or(head);
        Self {
            sclera: EyeballMesh::new(),
            iris: EyeballMesh::new(),
            left_joint,
            right_joint,
            sclera_srgb: SCLERA_DEFAULT_SRGB,
            sclera_roughness: SCLERA_DEFAULT_ROUGHNESS,
        }
    }

    /// Returns `true` when both sclera and iris meshes contain no triangles.
    pub fn is_empty(&self) -> bool {
        self.sclera.indices.is_empty() && self.iris.indices.is_empty()
    }

    /// Applies Asset Studio's skin-mode sclera styling (`amiga-pixel` warm matte
    /// `(218, 210, 200)` / `roughness = 0.42` vs neutral `(242, 240, 238)` / `0.15`).
    pub fn with_skin_mode(mut self, skin_mode: &str) -> Self {
        if skin_mode == "amiga-pixel" {
            self.sclera_srgb = SCLERA_AMIGA_SRGB;
            self.sclera_roughness = SCLERA_AMIGA_ROUGHNESS;
        } else {
            self.sclera_srgb = SCLERA_DEFAULT_SRGB;
            self.sclera_roughness = SCLERA_DEFAULT_ROUGHNESS;
        }
        self
    }

    /// Linear RGBA baseColorFactor for the sclera material.
    pub fn sclera_color_linear(&self) -> [f32; 4] {
        let [r, g, b] = crate::glb::srgb_to_linear_rgb(self.sclera_srgb);
        [r, g, b, 1.0]
    }
}

impl EyeballMesh {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            joints_4: Vec::new(),
            weights_4: Vec::new(),
        }
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }
}

/// Build procedural UV-mapped eyeballs for `landmarks`, skinned 100% to
/// `mixamorig:LeftEye` and `mixamorig:RightEye` (falling back to
/// `mixamorig:Head` if eye joints are absent from the bone map).
pub fn build_eyeballs(
    landmarks: &FaceLandmarks,
    skinning: &QuantizedSkinning,
    lod: Lod,
) -> Eyeballs {
    let head = joint_index(skinning, HEAD_JOINT).unwrap_or(0);
    let left_joint = joint_index(skinning, LEFT_EYE_JOINT).unwrap_or(head);
    let right_joint = joint_index(skinning, RIGHT_EYE_JOINT).unwrap_or(head);

    let (sclera_seg, iris_seg) = match lod {
        Lod::Low => ((10usize, 6usize), (10usize, 6usize)),
        Lod::Medium => ((18usize, 12usize), (14usize, 10usize)),
    };

    let mut sclera = EyeballMesh::new();
    let mut iris = EyeballMesh::new();

    append_eye(
        &mut sclera,
        &mut iris,
        landmarks.eye_l,
        left_joint,
        sclera_seg,
        iris_seg,
    );
    append_eye(
        &mut sclera,
        &mut iris,
        landmarks.eye_r,
        right_joint,
        sclera_seg,
        iris_seg,
    );

    Eyeballs {
        sclera,
        iris,
        left_joint,
        right_joint,
        sclera_srgb: SCLERA_DEFAULT_SRGB,
        sclera_roughness: SCLERA_DEFAULT_ROUGHNESS,
    }
}

fn joint_index(skinning: &QuantizedSkinning, name: &str) -> Option<u16> {
    skinning
        .joint_ids
        .iter()
        .position(|id| id == name)
        .and_then(|i| u16::try_from(i).ok())
}

fn append_eye(
    sclera: &mut EyeballMesh,
    iris: &mut EyeballMesh,
    placement: EyePlacement,
    joint: u16,
    sclera_seg: (usize, usize),
    iris_seg: (usize, usize),
) {
    let r = (placement.radius * 0.96).max(0.008);
    append_ellipsoid(
        sclera,
        placement.center,
        [r, r, r],
        sclera_seg.0,
        sclera_seg.1,
        joint,
    );
    let iris_r = r * 0.48;
    let iris_center = [
        placement.center[0],
        placement.center[1],
        placement.center[2] + r * 0.88,
    ];
    append_ellipsoid(
        iris,
        iris_center,
        [iris_r, iris_r, iris_r * 0.38],
        iris_seg.0,
        iris_seg.1,
        joint,
    );
}

/// Append a UV-mapped ellipsoid whose `+Z` pole sits at `(u = 0.25, v = 0.5)`
/// and `+Y` pole sits at `v = 0.0`, matching `face_layers.py` / Three.js
/// `SphereGeometry` with `flipY = false`.
fn append_ellipsoid(
    mesh: &mut EyeballMesh,
    center: [f32; 3],
    radii: [f32; 3],
    width_segs: usize,
    height_segs: usize,
    joint: u16,
) {
    let base_vertex = mesh.vertex_count() as u32;
    let cols = width_segs + 1;

    for row in 0..=height_segs {
        let v = row as f32 / height_segs as f32;
        let lat = (0.5 - v) * PI;
        let cos_lat = lat.cos();
        let sin_lat = lat.sin();
        for col in 0..=width_segs {
            let u = col as f32 / width_segs as f32;
            let lon = (u - 0.25) * TAU;
            let dx = cos_lat * lon.sin();
            let dy = sin_lat;
            let dz = cos_lat * lon.cos();

            mesh.positions.push(center[0] + dx * radii[0]);
            mesh.positions.push(center[1] + dy * radii[1]);
            mesh.positions.push(center[2] + dz * radii[2]);

            // Ellipsoid outward normal: normalize(d / radii)
            let mut nx = dx / radii[0].max(1e-6);
            let mut ny = dy / radii[1].max(1e-6);
            let mut nz = dz / radii[2].max(1e-6);
            let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8);
            nx /= nlen;
            ny /= nlen;
            nz /= nlen;
            mesh.normals.push(nx);
            mesh.normals.push(ny);
            mesh.normals.push(nz);

            mesh.uvs.push(u);
            mesh.uvs.push(v);
            mesh.joints_4.push([joint, 0, 0, 0]);
            mesh.weights_4.push([1.0, 0.0, 0.0, 0.0]);
        }
    }

    for row in 0..height_segs {
        for col in 0..width_segs {
            let a = base_vertex + (row * cols + col) as u32;
            let b = base_vertex + ((row + 1) * cols + col) as u32;
            let c = base_vertex + ((row + 1) * cols + col + 1) as u32;
            let d = base_vertex + (row * cols + col + 1) as u32;
            if row > 0 {
                mesh.indices.extend_from_slice(&[a, b, d]);
            }
            if row + 1 < height_segs {
                mesh.indices.extend_from_slice(&[b, c, d]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_landmarks() -> FaceLandmarks {
        FaceLandmarks {
            crown: [0.0, 1.72, 0.04],
            jaw: [0.0, 1.48, 0.08],
            nose_tip: [0.0, 1.58, 0.16],
            eye_l: EyePlacement {
                center: [0.032, 1.62, 0.125],
                radius: 0.0142,
            },
            eye_r: EyePlacement {
                center: [-0.032, 1.62, 0.125],
                radius: 0.0142,
            },
            bounds_min: [-0.25, 0.0, -0.15],
            bounds_max: [0.25, 1.72, 0.16],
            head_size_m: [0.16, 0.24, 0.20],
        }
    }

    #[test]
    fn eyeballs_uv_front_pole_and_outward_winding() {
        let skinning = QuantizedSkinning {
            joint_ids: vec![
                "mixamorig:Hips".into(),
                "mixamorig:Head".into(),
                LEFT_EYE_JOINT.into(),
                RIGHT_EYE_JOINT.into(),
            ],
            optional_joint_ids: vec![LEFT_EYE_JOINT.into(), RIGHT_EYE_JOINT.into()],
            joint_parents: vec![None, Some(0), Some(1), Some(1)],
            joint_rest_positions: vec![
                [0.0, 0.9, 0.0],
                [0.0, 1.54, 0.05],
                [0.032, 1.62, 0.125],
                [-0.032, 1.62, 0.125],
            ],
            joints_4: vec![],
            weights_4: vec![],
        };
        let low = build_eyeballs(&test_landmarks(), &skinning, Lod::Low);
        let med = build_eyeballs(&test_landmarks(), &skinning, Lod::Medium);
        assert!(low.sclera.vertex_count() < med.sclera.vertex_count());
        assert!(low.iris.vertex_count() < med.iris.vertex_count());
        assert_eq!(med.left_joint, 2);
        assert_eq!(med.right_joint, 3);

        // Verify left/right skinning split and outward CCW winding
        for mesh in [&med.sclera, &med.iris] {
            assert!(mesh.joints_4.iter().any(|j| j[0] == 2));
            assert!(mesh.joints_4.iter().any(|j| j[0] == 3));
            for tri in mesh.indices.as_chunks::<3>().0 {
                let p = |i: u32| {
                    let o = i as usize * 3;
                    [
                        mesh.positions[o],
                        mesh.positions[o + 1],
                        mesh.positions[o + 2],
                    ]
                };
                let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
                let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cross = [
                    ab[1] * ac[2] - ab[2] * ac[1],
                    ab[2] * ac[0] - ab[0] * ac[2],
                    ab[0] * ac[1] - ab[1] * ac[0],
                ];
                let o = tri[1] as usize * 3;
                let dot = cross[0] * mesh.normals[o]
                    + cross[1] * mesh.normals[o + 1]
                    + cross[2] * mesh.normals[o + 2];
                assert!(dot > 0.0, "expected outward CCW winding, dot={dot}");
            }
        }

        // Front-most iris vertex sits at u=0.25, v=0.5 (matching face_layers.py)
        let mut best_z = f32::NEG_INFINITY;
        let mut best_uv = [0.0f32; 2];
        for v in 0..med.iris.vertex_count() {
            let z = med.iris.positions[v * 3 + 2];
            if z > best_z {
                best_z = z;
                best_uv = [med.iris.uvs[v * 2], med.iris.uvs[v * 2 + 1]];
            }
        }
        assert!(
            (best_uv[0] - 0.25).abs() < 0.05,
            "front iris u={}",
            best_uv[0]
        );
        assert!(
            (best_uv[1] - 0.5).abs() < 0.05,
            "front iris v={}",
            best_uv[1]
        );
    }
}
