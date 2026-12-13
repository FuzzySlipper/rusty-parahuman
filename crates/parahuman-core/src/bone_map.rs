//! Authoritative MPFB2-123 -> Mixamo bone mapping and 4-weight skinning quantization.

use std::collections::HashMap;
#[cfg(feature = "fs")]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::aspack::{RawBoneSpec, SkeletonPack};
#[cfg(feature = "fs")]
use crate::error::Error;
use crate::error::Result;

/// Target runtime skeleton profile produced by [`crate::ParahumanBundle::assemble`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BoneProfile {
    /// Default 24-joint NPC skeleton declared by `bone-map.json` (`mixamo-22+eyes`).
    #[default]
    Standard,
    /// 57-joint MPFB2 first-person / hero skeleton (`mpfb-57-fps`): full 4-segment
    /// spine (`spine_01..04`), all 30 finger bones (`index`/`middle`/`ring`/`pinky`/
    /// `thumb` `_01..03`), and 4 forearm twist bones (`lowerarm_twist_01/02_{l,r}`),
    /// quantized to top-4 weights per vertex (`JOINTS_0`/`WEIGHTS_0`).
    FirstPerson,
}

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

    /// Builds the canonical 57-joint MPFB2 first-person / hero skeleton
    /// (`mpfb-57-fps`) from `packs/skeleton.aspack` without requiring a bundle
    /// re-export.
    ///
    /// Joint order is strictly parent-before-child with `hand_{l,r}` preceding
    /// `lowerarm_twist_01/02_{l,r}` and `middle_01_{l,r}` preceding other digits
    /// so [`crate::rest::fit_rest`] aligns forearm and palm axes cleanly.
    pub fn first_person(&self) -> Self {
        let mut joints: Vec<RuntimeJointSpec> = Vec::with_capacity(57);
        let mut push = |id: &str, parent: Option<&str>, mpfb: &[&str], optional: bool| {
            let index = joints.len() as u16;
            joints.push(RuntimeJointSpec {
                index,
                id: id.to_owned(),
                parent: parent.map(str::to_owned),
                mpfb: mpfb.iter().map(|s| (*s).to_owned()).collect(),
                optional,
            });
        };

        // Torso & head (7 joints)
        push("pelvis", None, &["pelvis", "Root"], false);
        push("spine_01", Some("pelvis"), &["spine_01"], false);
        push("spine_02", Some("spine_01"), &["spine_02"], false);
        push("spine_03", Some("spine_02"), &["spine_03"], false);
        push(
            "spine_04",
            Some("spine_03"),
            &["spine_04", "breast_l", "breast_r"],
            false,
        );
        push("neck_01", Some("spine_04"), &["neck_01"], false);
        push("head", Some("neck_01"), &["head"], false);

        // Left & right arms, forearm twist helpers, and 15 finger bones per hand (42 joints)
        for s in ["l", "r"] {
            let clav = format!("clavicle_{s}");
            let upper = format!("upperarm_{s}");
            let lower = format!("lowerarm_{s}");
            let hand = format!("hand_{s}");
            let twist1 = format!("lowerarm_twist_01_{s}");
            let twist2 = format!("lowerarm_twist_02_{s}");
            push(&clav, Some("spine_04"), &[&clav], false);
            push(&upper, Some(&clav), &[&upper], false);
            push(&lower, Some(&upper), &[&lower], false);
            push(&hand, Some(&lower), &[&hand], false);
            push(&twist1, Some(&lower), &[&twist1], true);
            push(&twist2, Some(&lower), &[&twist2], true);
            // Put `middle_01` first under `hand` so palm-direction child selection
            // in `fit_rest` always tracks the palm centerline rather than thumb.
            for finger in ["middle", "index", "ring", "pinky", "thumb"] {
                let b1 = format!("{finger}_01_{s}");
                let b2 = format!("{finger}_02_{s}");
                let b3 = format!("{finger}_03_{s}");
                push(&b1, Some(&hand), &[&b1], false);
                push(&b2, Some(&b1), &[&b2], false);
                push(&b3, Some(&b2), &[&b3], false);
            }
        }

        // Legs (8 joints)
        for s in ["l", "r"] {
            let thigh = format!("thigh_{s}");
            let calf = format!("calf_{s}");
            let foot = format!("foot_{s}");
            let ball = format!("ball_{s}");
            push(&thigh, Some("pelvis"), &[&thigh], false);
            push(&calf, Some(&thigh), &[&calf], false);
            push(&foot, Some(&calf), &[&foot], false);
            push(&ball, Some(&foot), &[&ball], false);
        }

        Self {
            schema: self.schema.clone(),
            source_profile: self.source_profile.clone(),
            target_profile: "mpfb-57-fps".to_owned(),
            max_weights_per_vertex: 4,
            joints,
            expressions: self.expressions.clone(),
            eye_look_limits_deg: self.eye_look_limits_deg,
        }
    }

    /// Return the target joint index for `id`, if present in this bone map.
    pub fn joint_index(&self, id: &str) -> Option<u16> {
        self.joints.iter().find(|j| j.id == id).map(|j| j.index)
    }

    /// Roll up MPFB2 skin-cage weights onto this bone map and return top-4
    /// normalized `(joints_4, weights_4)` indexed by `skin_vert` (`0..skin_verts`).
    /// Used by garment skin-cage weight transfer for [`BoneProfile::FirstPerson`].
    pub(crate) fn quantize_skin_cage_weights(
        &self,
        skeleton: &SkeletonPack,
    ) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
        let rollup = self.build_mpfb_rollup_table(&skeleton.bones);
        let n_joints = self.joints.len();
        let k = skeleton.k;
        let skin_verts = skeleton.idx.len().checked_div(k).unwrap_or(0);
        let mut joints_4 = Vec::with_capacity(skin_verts);
        let mut weights_4 = Vec::with_capacity(skin_verts);
        let mut accum = vec![0.0f32; n_joints];

        for sv in 0..skin_verts {
            accum.fill(0.0);
            let base = sv * k;
            for s in 0..k {
                let w = skeleton.weights[base + s];
                if w <= 1e-6 {
                    continue;
                }
                let raw_bone = usize::from(skeleton.idx[base + s]);
                let target = rollup.get(raw_bone).copied().unwrap_or(0) as usize;
                if target < n_joints {
                    accum[target] += w;
                }
            }
            let mut top_j = [0u16; 4];
            let mut top_w = [0.0f32; 4];
            for (ji, &w) in accum.iter().enumerate() {
                if w <= 1e-6 {
                    continue;
                }
                if let Some(slot) = top_w.iter().position(|&tw| w > tw) {
                    for shift in (slot + 1..4).rev() {
                        top_j[shift] = top_j[shift - 1];
                        top_w[shift] = top_w[shift - 1];
                    }
                    top_j[slot] = ji as u16;
                    top_w[slot] = w;
                }
            }
            let sum: f32 = top_w.iter().sum();
            if sum > 1e-6 {
                for w in &mut top_w {
                    *w /= sum;
                }
            } else {
                top_j = [0, 0, 0, 0];
                top_w = [1.0, 0.0, 0.0, 0.0];
            }
            joints_4.push(top_j);
            weights_4.push(top_w);
        }
        (joints_4, weights_4)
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

/// Resolve a canonical joint name (either Mixamo `mixamorig:*` or MPFB2 name)
/// against `joint_ids`, returning the matching joint index for whichever
/// [`BoneProfile`] (`Standard` or `FirstPerson`) is active.
pub(crate) fn find_joint(joint_ids: &[String], name: &str) -> Option<u16> {
    if let Some(idx) = joint_ids.iter().position(|id| id == name) {
        return Some(idx as u16);
    }
    let aliases: &[&str] = match name {
        "mixamorig:Hips" | "pelvis" | "hips" => &["mixamorig:Hips", "pelvis"],
        "mixamorig:Spine" | "spine_01" | "spine" => &["mixamorig:Spine", "spine_01"],
        "mixamorig:Spine1" | "spine_02" | "spine1" => &["mixamorig:Spine1", "spine_02"],
        "mixamorig:Spine2" | "spine_04" | "spine_03" | "chest" | "spine2" => {
            &["mixamorig:Spine2", "spine_04", "spine_03"]
        }
        "mixamorig:Neck" | "neck_01" | "neck" => &["mixamorig:Neck", "neck_01"],
        "mixamorig:Head" | "head" => &["mixamorig:Head", "head"],
        "mixamorig:LeftEye" | "eye.L" => &["mixamorig:LeftEye", "eye.L"],
        "mixamorig:RightEye" | "eye.R" => &["mixamorig:RightEye", "eye.R"],
        "mixamorig:LeftShoulder" | "clavicle_l" | "shoulder.L" => {
            &["mixamorig:LeftShoulder", "clavicle_l"]
        }
        "mixamorig:RightShoulder" | "clavicle_r" | "shoulder.R" => {
            &["mixamorig:RightShoulder", "clavicle_r"]
        }
        "mixamorig:LeftArm" | "upperarm_l" | "upperarm.L" => &["mixamorig:LeftArm", "upperarm_l"],
        "mixamorig:RightArm" | "upperarm_r" | "upperarm.R" => &["mixamorig:RightArm", "upperarm_r"],
        "mixamorig:LeftForeArm" | "lowerarm_l" | "forearm.L" => {
            &["mixamorig:LeftForeArm", "lowerarm_l"]
        }
        "mixamorig:RightForeArm" | "lowerarm_r" | "forearm.R" => {
            &["mixamorig:RightForeArm", "lowerarm_r"]
        }
        "mixamorig:LeftHand" | "hand_l" | "hand.L" => &["mixamorig:LeftHand", "hand_l"],
        "mixamorig:RightHand" | "hand_r" | "hand.R" => &["mixamorig:RightHand", "hand_r"],
        "mixamorig:LeftUpLeg" | "thigh_l" | "thigh.L" => &["mixamorig:LeftUpLeg", "thigh_l"],
        "mixamorig:RightUpLeg" | "thigh_r" | "thigh.R" => &["mixamorig:RightUpLeg", "thigh_r"],
        "mixamorig:LeftLeg" | "calf_l" | "shin.L" => &["mixamorig:LeftLeg", "calf_l"],
        "mixamorig:RightLeg" | "calf_r" | "shin.R" => &["mixamorig:RightLeg", "calf_r"],
        "mixamorig:LeftFoot" | "foot_l" | "foot.L" => &["mixamorig:LeftFoot", "foot_l"],
        "mixamorig:RightFoot" | "foot_r" | "foot.R" => &["mixamorig:RightFoot", "foot_r"],
        "mixamorig:LeftToeBase" | "ball_l" => &["mixamorig:LeftToeBase", "ball_l"],
        "mixamorig:RightToeBase" | "ball_r" => &["mixamorig:RightToeBase", "ball_r"],
        _ => return None,
    };
    for &alias in aliases {
        if let Some(idx) = joint_ids.iter().position(|id| id == alias) {
            return Some(idx as u16);
        }
    }
    None
}

/// Returns `true` if `id` is a core torso joint in either `Standard` (Mixamo) or
/// `FirstPerson` (MPFB2) naming.
pub(crate) fn is_torso_joint(id: &str) -> bool {
    matches!(
        id,
        "mixamorig:Hips"
            | "mixamorig:Spine"
            | "mixamorig:Spine1"
            | "mixamorig:Spine2"
            | "mixamorig:Neck"
            | "pelvis"
            | "spine_01"
            | "spine_02"
            | "spine_03"
            | "spine_04"
            | "neck_01"
    )
}

/// Returns `true` if `id` belongs to an arm, forearm twist, hand, or finger
/// chain in either `Standard` (Mixamo) or `FirstPerson` (MPFB2) naming.
pub(crate) fn is_arm_joint(id: &str) -> bool {
    is_side_arm_joint(id, true) || is_side_arm_joint(id, false)
}

/// Returns `true` if `id` belongs to the specified side's arm/forearm/twist/hand
/// chain (`is_left == true` for left side, `false` for right side).
pub(crate) fn is_side_arm_joint(id: &str, is_left: bool) -> bool {
    if is_left {
        matches!(
            id,
            "mixamorig:LeftArm"
                | "mixamorig:LeftForeArm"
                | "mixamorig:LeftHand"
                | "upperarm_l"
                | "lowerarm_l"
                | "lowerarm_twist_01_l"
                | "lowerarm_twist_02_l"
                | "hand_l"
        ) || (id.ends_with("_l")
            && (id.starts_with("thumb_")
                || id.starts_with("index_")
                || id.starts_with("middle_")
                || id.starts_with("ring_")
                || id.starts_with("pinky_")))
    } else {
        matches!(
            id,
            "mixamorig:RightArm"
                | "mixamorig:RightForeArm"
                | "mixamorig:RightHand"
                | "upperarm_r"
                | "lowerarm_r"
                | "lowerarm_twist_01_r"
                | "lowerarm_twist_02_r"
                | "hand_r"
        ) || (id.ends_with("_r")
            && (id.starts_with("thumb_")
                || id.starts_with("index_")
                || id.starts_with("middle_")
                || id.starts_with("ring_")
                || id.starts_with("pinky_")))
    }
}

/// Mirrors a sided joint ID across left/right in both Mixamo (`mixamorig:Left*`
/// <-> `mixamorig:Right*`) and MPFB2 (`*_l` <-> `*_r`) naming conventions.
pub(crate) fn mirror_joint_id(joint_id: &str) -> Option<String> {
    if let Some(rest) = joint_id.strip_prefix("mixamorig:Left") {
        Some(format!("mixamorig:Right{rest}"))
    } else if let Some(rest) = joint_id.strip_prefix("mixamorig:Right") {
        Some(format!("mixamorig:Left{rest}"))
    } else if let Some(stem) = joint_id.strip_suffix("_l") {
        Some(format!("{stem}_r"))
    } else {
        joint_id.strip_suffix("_r").map(|stem| format!("{stem}_l"))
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
