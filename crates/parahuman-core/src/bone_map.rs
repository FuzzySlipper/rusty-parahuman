//! Authoritative MPFB2-123 -> Mixamo-22 bone mapping and 4-weight skinning quantization.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::aspack::{RawBoneSpec, SkeletonPack};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RuntimeJointSpec {
    pub index: u16,
    pub id: String,
    pub parent: Option<String>,
    pub mpfb: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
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

/// Runtime 4-weight skinning buffers quantized onto the target Mixamo-22 skeleton.
#[derive(Debug, Clone)]
pub struct QuantizedSkinning {
    /// Target joint IDs in index order (`0..joints.len()`).
    pub joint_ids: Vec<String>,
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
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let map: Self = serde_json::from_slice(&raw)?;
        if map.schema != "parahuman-bone-map/1" {
            return Err(Error::InvalidManifest(format!(
                "unsupported bone-map schema {:?}",
                map.schema
            )));
        }
        Ok(map)
    }

    /// Resolve every MPFB2 bone index (`0..bones.len()`) to its target Mixamo-22 joint index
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

    /// Roll up MPFB2 8-weight skinning onto the target 22-joint Mixamo skeleton and quantize
    /// to top-4 normalized weights per render vertex (`uv_map` maps render vert -> skin vert).
    pub fn quantize_skin_weights(
        &self,
        skeleton: &SkeletonPack,
        uv_map: &[u16],
        scale_xyz: [f32; 3],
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

        // Extract primary MPFB rest translation for each Mixamo joint (scaled to current morph bounds)
        let mpfb_by_name: HashMap<&str, &RawBoneSpec> = skeleton
            .bones
            .iter()
            .map(|b| (b.name.as_str(), b))
            .collect();
        let joint_rest_positions: Vec<[f32; 3]> = self
            .joints
            .iter()
            .map(|j| {
                j.mpfb
                    .first()
                    .and_then(|m| mpfb_by_name.get(m.as_str()))
                    .map(|b| {
                        [
                            b.world[12] * scale_xyz[0],
                            b.world[13] * scale_xyz[1],
                            b.world[14] * scale_xyz[2],
                        ]
                    })
                    .unwrap_or([0.0, 0.0, 0.0])
            })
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

        QuantizedSkinning {
            joint_ids,
            joint_parents,
            joint_rest_positions,
            joints_4,
            weights_4,
        }
    }
}
