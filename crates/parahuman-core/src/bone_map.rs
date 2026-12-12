//! Authoritative MPFB2-123 -> Mixamo bone mapping and 4-weight skinning quantization.

use std::collections::HashMap;
#[cfg(feature = "fs")]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::aspack::{RawBoneSpec, SkeletonPack};
#[cfg(feature = "fs")]
use crate::error::Error;
use crate::error::Result;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RuntimeJointSpec {
    pub index: u16,
    pub id: String,
    pub parent: Option<String>,
    pub mpfb: Vec<String>,
    #[serde(default)]
    pub optional: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct EyeLookLimitsDeg {
    #[serde(rename = "yawMin")]
    pub yaw_min: f32,
    #[serde(rename = "yawMax")]
    pub yaw_max: f32,
    #[serde(rename = "pitchMin")]
    pub pitch_min: f32,
    #[serde(rename = "pitchMax")]
    pub pitch_max: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BoneMap {
    pub schema: String,
    #[serde(rename = "sourceProfile")]
    pub source_profile: String,
    #[serde(rename = "targetProfile")]
    pub target_profile: String,
    #[serde(rename = "maxWeightsPerVertex")]
    pub max_weights_per_vertex: usize,
    pub joints: Vec<RuntimeJointSpec>,
    pub expressions: Vec<String>,
    #[serde(rename = "eyeLookLimitsDeg")]
    pub eye_look_limits_deg: EyeLookLimitsDeg,
}

/// Runtime 4-weight skinning buffers quantized onto the target Mixamo skeleton.
#[derive(Debug, Clone)]
pub struct QuantizedSkinning {
    /// Target joint IDs in index order (`0..joints.len()`).
    pub joint_ids: Vec<String>,
    /// Target joint IDs flagged `optional: true` in `bone-map.json` (e.g. eye joints).
    pub optional_joint_ids: Vec<String>,
    /// Parent index per target joint (`None` for root `mixamorig:Hips`).
    pub joint_parents: Vec<Option<u16>>,
    /// Rest-pose world translation `[x, y, z]` per target joint (metres, Y-up).
    pub joint_rest_positions: Vec<[f32; 3]>,
    /// Top-4 target joint indices per render vertex (`render_verts * 4`).
    pub joints_4: Vec<[u16; 4]>,
    /// Normalized top-4 weights per render vertex (`render_verts * 4`, each sums to 1.0).
    pub weights_4: Vec<[f32; 4]>,
}

impl BoneMap {
    #[cfg(feature = "fs")]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        let mut ignored = Vec::new();
        Self::from_bytes_with_warnings(raw, &mut ignored)
    }

    /// Reads `bone-map.json`, recording an unexpected schema string on
    /// `warnings` instead of refusing trusted content.
    pub fn from_bytes_with_warnings(raw: &[u8], warnings: &mut Vec<String>) -> Result<Self> {
        let map: Self = serde_json::from_slice(raw)?;
        if map.schema != "parahuman-bone-map/1" {
            warnings.push(format!(
                "bone-map.json: unexpected schema {:?} (expected \"parahuman-bone-map/1\")",
                map.schema
            ));
        }
        Ok(map)
    }

    /// Return the target joint index for `id`, if present in this bone map.
    pub fn joint_index(&self, id: &str) -> Option<u16> {
        self.joints.iter().find(|j| j.id == id).map(|j| j.index)
    }

    /// Resolve every MPFB2 bone index (`0..bones.len()`) to its target Mixamo joint index
    /// by walking the MPFB2 parent chain until hitting a mapped bone.
    pub fn build_mpfb_rollup_table(&self, mpfb_bones: &[RawBoneSpec]) -> Vec<u16> {
        let mut direct: HashMap<&str, u16> = HashMap::new();
        for j in &self.joints {
            for m in &j.mpfb {
                direct.insert(m.as_str(), j.index);
            }
        }
        let mut table = vec![0u16; mpfb_bones.len()];
        for (i, b) in mpfb_bones.iter().enumerate() {
            let mut cur = i as i32;
            let mut resolved = 0u16;
            let mut guard = 0;
            while cur >= 0 && (cur as usize) < mpfb_bones.len() && guard < 64 {
                let name = mpfb_bones[cur as usize].name.as_str();
                if let Some(&target_idx) = direct.get(name) {
                    resolved = target_idx;
                    break;
                }
                cur = mpfb_bones[cur as usize].parent;
                guard += 1;
            }
            table[i] = resolved;
            let _ = b;
        }
        table
    }

    /// Roll up MPFB2 8-weight skinning onto the target Mixamo skeleton and quantize
    /// to top-4 normalized weights per render vertex (`uv_map` maps render vert -> skin vert).
    /// `joint_rest_positions` are the joints' rest positions in the body's space
    /// ([`JointRegions::refit`]).
    pub fn quantize_skin_weights(
        &self,
        skeleton: &SkeletonPack,
        uv_map: &[u16],
        joint_rest_positions: Vec<[f32; 3]>,
    ) -> QuantizedSkinning {
        let rollup = self.build_mpfb_rollup_table(&skeleton.bones);
        let n_joints = self.joints.len();
        let k = skeleton.k;

        let mut id_to_idx: HashMap<&str, u16> = HashMap::new();
        let mut joint_ids = Vec::with_capacity(n_joints);
        for j in &self.joints {
            id_to_idx.insert(j.id.as_str(), j.index);
            joint_ids.push(j.id.clone());
        }
        let joint_parents: Vec<Option<u16>> = self
            .joints
            .iter()
            .map(|j| j.parent.as_deref().and_then(|p| id_to_idx.get(p).copied()))
            .collect();

        let mut joints_4 = Vec::with_capacity(uv_map.len());
        let mut weights_4 = Vec::with_capacity(uv_map.len());
        let mut accum = vec![0.0f32; n_joints];

        for &sv_u16 in uv_map {
            let sv = sv_u16 as usize;
            accum.fill(0.0);
            let base = sv * k;
            for j in 0..k {
                let w = skeleton.weights.get(base + j).copied().unwrap_or(0.0);
                if w <= 1e-6 {
                    continue;
                }
                let src_bone = skeleton.idx.get(base + j).copied().unwrap_or(0) as usize;
                let dst_joint = rollup.get(src_bone).copied().unwrap_or(0) as usize;
                if dst_joint < n_joints {
                    accum[dst_joint] += w;
                }
            }

            // Pick top-4 influences
            let mut top = [(0u16, 0.0f32); 4];
            for (ji, &w) in accum.iter().enumerate() {
                if w <= 1e-6 {
                    continue;
                }
                if w > top[3].1 {
                    top[3] = (ji as u16, w);
                    // Small insertion sort (4 items)
                    let mut p = 3;
                    while p > 0 && top[p].1 > top[p - 1].1 {
                        top.swap(p, p - 1);
                        p -= 1;
                    }
                }
            }

            let sum = top[0].1 + top[1].1 + top[2].1 + top[3].1;
            if sum > 1e-6 {
                joints_4.push([top[0].0, top[1].0, top[2].0, top[3].0]);
                weights_4.push([
                    top[0].1 / sum,
                    top[1].1 / sum,
                    top[2].1 / sum,
                    top[3].1 / sum,
                ]);
            } else {
                joints_4.push([0, 0, 0, 0]);
                weights_4.push([1.0, 0.0, 0.0, 0.0]);
            }
        }

        let optional_joint_ids: Vec<String> = self
            .joints
            .iter()
            .filter(|j| j.optional)
            .map(|j| j.id.clone())
            .collect();

        QuantizedSkinning {
            joint_ids,
            optional_joint_ids,
            joint_parents,
            joint_rest_positions,
            joints_4,
            weights_4,
        }
    }
}

/// The most skin vertices a joint's region keeps.
const REGION_VERTICES: usize = 64;

/// Where each target joint's rest position is taken from on a morphed body:
/// the skin vertices around the joint, with the share each has.
#[derive(Debug, Clone)]
pub struct JointRegions {
    /// The joint's rest position on the unmorphed base mesh.
    base: Vec<[f32; 3]>,
    /// Skin vertex and weight, normalized per joint.
    regions: Vec<Vec<(u32, f32)>>,
    left_eye_joint: Option<usize>,
    right_eye_joint: Option<usize>,
}

impl JointRegions {
    /// A joint's region is the skin where its weight meets its parent's (the
    /// root's, where its own weight is), on `skeleton`'s rolled-up weights.
    pub fn new(map: &BoneMap, skeleton: &SkeletonPack) -> Self {
        let rollup = map.build_mpfb_rollup_table(&skeleton.bones);
        let n = map.joints.len();
        let k = skeleton.k;
        let skin_verts = skeleton.idx.len().checked_div(k).unwrap_or(0);
        let parents: Vec<Option<usize>> = map
            .joints
            .iter()
            .map(|j| {
                j.parent
                    .as_deref()
                    .and_then(|p| map.joints.iter().position(|o| o.id == p))
            })
            .collect();
        let mut rolled = vec![0.0f32; skin_verts * n];
        for v in 0..skin_verts {
            for s in 0..k {
                let w = skeleton.weights[v * k + s];
                let bone = usize::from(skeleton.idx[v * k + s]);
                if let Some(&joint) = rollup.get(bone) {
                    if usize::from(joint) < n {
                        rolled[v * n + usize::from(joint)] += w;
                    }
                }
            }
        }
        let mut regions = Vec::with_capacity(n);
        for j in 0..n {
            let mut region: Vec<(u32, f32)> = (0..skin_verts)
                .filter_map(|v| {
                    let own = rolled[v * n + j];
                    let share = match parents[j] {
                        Some(p) => own * rolled[v * n + p],
                        None => own,
                    };
                    (share > 1e-4).then_some((v as u32, share))
                })
                .collect();
            if region.is_empty() {
                region = (0..skin_verts)
                    .filter_map(|v| {
                        let own = rolled[v * n + j];
                        (own > 1e-4).then_some((v as u32, own))
                    })
                    .collect();
            }
            // The strongest shares place a joint; the rest only cost time.
            region.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            region.truncate(REGION_VERTICES);
            let total: f32 = region.iter().map(|(_, w)| w).sum();
            if total > 0.0 {
                for entry in &mut region {
                    entry.1 /= total;
                }
            }
            regions.push(region);
        }
        let by_name: HashMap<&str, &RawBoneSpec> = skeleton
            .bones
            .iter()
            .map(|b| (b.name.as_str(), b))
            .collect();
        let base = map
            .joints
            .iter()
            .map(|j| {
                j.mpfb
                    .first()
                    .and_then(|m| by_name.get(m.as_str()))
                    .map_or([0.0; 3], |b| [b.world[12], b.world[13], b.world[14]])
            })
            .collect();
        let left_eye_joint = map
            .joints
            .iter()
            .position(|j| j.id == "mixamorig:LeftEye" || j.mpfb.iter().any(|m| m == "eye.L"));
        let right_eye_joint = map
            .joints
            .iter()
            .position(|j| j.id == "mixamorig:RightEye" || j.mpfb.iter().any(|m| m == "eye.R"));
        Self {
            base,
            regions,
            left_eye_joint,
            right_eye_joint,
        }
    }

    /// Each joint's rest position on a morphed body: its position on the
    /// skeleton's own body (`skeleton.points`), moved as its region moved
    /// from there to `skin_positions` (both grounded, in metres).
    pub fn refit(&self, skin_positions: &[f32], points: &[f32]) -> Vec<[f32; 3]> {
        self.base
            .iter()
            .zip(&self.regions)
            .map(|(base, region)| {
                let mut moved = *base;
                for &(v, w) in region {
                    let o = v as usize * 3;
                    for a in 0..3 {
                        moved[a] += w * (skin_positions[o + a] - points[o + a]);
                    }
                }
                moved
            })
            .collect()
    }

    /// Like [`Self::refit`], additionally snapping optional eye joints
    /// (`mixamorig:LeftEye` / `mixamorig:RightEye`) to the exact morphed
    /// eyeball centers so gaze rotations pivot cleanly around each eyeball.
    pub fn refit_for_morph(
        &self,
        skin_positions: &[f32],
        points: &[f32],
        eye_l: [f32; 3],
        eye_r: [f32; 3],
    ) -> Vec<[f32; 3]> {
        let mut joints = self.refit(skin_positions, points);
        if let Some(idx) = self.left_eye_joint {
            if idx < joints.len() {
                joints[idx] = eye_l;
            }
        }
        if let Some(idx) = self.right_eye_joint {
            if idx < joints.len() {
                joints[idx] = eye_r;
            }
        }
        joints
    }
}
