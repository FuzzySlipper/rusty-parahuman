//! Fitting an assembled body to the rest pose of the clips it plays.
//!
//! A clip bound by joint name sets each joint's local rotation as authored, so
//! it plays correctly only on a rig whose joints rest in the clip rig's frames
//! and whose bones point the clip rig's way at rest. A parahuman body rests in
//! MPFB2's A-pose with unrotated joints. [`fit_rest`] turns each bone of the
//! body onto the direction the clip rig's bone has at rest, re-poses the mesh
//! into that pose once (linear blend skinning), and binds it there with the
//! clip rig's joint rotations and the body's own bone lengths.
//!
//! Optional / leaf joints present in `bone-map.json` (such as
//! `mixamorig:LeftEye` and `mixamorig:RightEye` for #11511) that are absent
//! from a standard 22-joint Mixamo clip pack inherit their parent joint's rest
//! orientation and parent-relative local offset instead of failing the build.

use crate::bone_map::{EyeLookLimitsDeg, QuantizedSkinning};
use crate::error::{Error, Result};
use crate::expressions::{ExpressionRigData, EyeLookState, MorphTargetDeltas};
use crate::eyes::{LEFT_EYE_JOINT, RIGHT_EYE_JOINT};
use crate::morph::BodyMeshData;

/// The joint a body's mouth interior is skinned to.
const HEAD_JOINT: &str = "mixamorig:Head";

/// A body's face in a fitted rest: its facial expressions as morph targets
/// of the body's vertices, and the closed mouth interior behind its lips,
/// skinned to the head.
#[derive(Debug, Clone)]
pub struct Face {
    pub targets: Vec<MorphTargetDeltas>,
    pub mouth: FacePart,
}

/// A skinned triangle list without texture coordinates.
#[derive(Debug, Clone)]
pub struct FacePart {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub indices: Vec<u32>,
    pub joints_4: Vec<[u16; 4]>,
    pub weights_4: Vec<[f32; 4]>,
}

/// One joint of the rig a body is fitted to, at rest, in the rig's model space.
#[derive(Debug, Clone)]
pub struct TargetJoint {
    pub name: String,
    pub translation: [f32; 3],
    /// Unit quaternion, `[x, y, z, w]`.
    pub rotation: [f32; 4],
}

/// A body's joints fitted to a target rest, in joint index order.
#[derive(Debug, Clone)]
pub struct FittedRig {
    pub joint_ids: Vec<String>,
    pub joint_parents: Vec<Option<u16>>,
    /// Each joint's rest translation in its parent's frame (the root's in
    /// model space).
    pub local_translations: Vec<[f32; 3]>,
    /// Each joint's rest rotation in its parent's frame, `[x, y, z, w]`: the
    /// target rig's own (or identity for optional joints absent from `target`).
    pub local_rotations: Vec<[f32; 4]>,
    /// Column-major inverse bind matrices.
    pub inverse_binds: Vec<[f32; 16]>,
    /// Each joint's rest position in model space.
    pub world_translations: Vec<[f32; 3]>,
    /// Each joint's rest orientation in model space (`[x, y, z, w]`).
    pub world_rotations: Vec<[f32; 4]>,
    /// Each joint's rest in the body's own (MPFB2) rest, and the turn that
    /// carried its bone from there into this rest.
    body_rest: Vec<[f32; 3]>,
    turns: Vec<[f32; 4]>,
}

impl FittedRig {
    /// The rest height of the root joint (`mixamorig:Hips`).
    pub fn root_height(&self) -> f32 {
        self.world_translations.first().map_or(0.0, |t| t[1])
    }

    /// Re-poses fitted garments (both rigid-baked and opted-in soft-body
    /// meshes) into this rest, recomputing smooth normals on `cloak:coat` from
    /// the re-posed geometry so A-pose armpit/shoulder creases that unfold into
    /// T-pose do not retain inverted normals, and updating each soft
    /// attachment's `joint_offset` into its anchor joint's rotated local frame.
    pub fn repose_garments(&self, garments: &mut crate::garments::FittedGarments) {
        for g in &mut garments.rigid {
            // Splayed thighs folding inward into a clip rest can pinch the
            // hem of a continuous skirt into two trouser legs. Keep the
            // lateral spread below the waist while following the knees in
            // depth. Playback still has both leg weights.
            let spread = (g.garment == "skirt" && g.held.is_some()).then(|| g.positions.clone());
            self.repose(&mut g.positions, &mut g.normals, &g.joints_4, &g.weights_4);
            if let (Some(original), Some(held)) = (spread, &g.held) {
                for ((p, q), w) in g
                    .positions
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(original.as_chunks::<3>().0)
                    .zip(held)
                {
                    p[0] += (q[0] - p[0]) * (1. - w);
                }
                g.normals = crate::garments::compute_welded_smooth_normals(
                    &g.positions,
                    &g.indices,
                    0.0025,
                );
            }
            if g.slot == "cloak" && g.garment == "coat" && !g.indices.is_empty() {
                g.normals = crate::garments::compute_welded_smooth_normals(
                    &g.positions,
                    &g.indices,
                    0.0025,
                );
            }
        }
        for soft in &mut garments.soft {
            let n = soft.positions.len() / 3;
            let joints_4: Vec<[u16; 4]> = soft.pin_joints.iter().map(|&j| [j, 0, 0, 0]).collect();
            let weights_4 = vec![[1.0, 0.0, 0.0, 0.0]; n];
            self.repose(
                &mut soft.positions,
                &mut soft.normals,
                &joints_4,
                &weights_4,
            );
            for att in &mut soft.attachments {
                let v = att.vertex as usize;
                let j = usize::from(att.joint);
                if v * 3 + 2 < soft.positions.len()
                    && j < self.world_translations.len()
                    && j < self.world_rotations.len()
                {
                    let p = [
                        soft.positions[v * 3],
                        soft.positions[v * 3 + 1],
                        soft.positions[v * 3 + 2],
                    ];
                    let inv_q = conjugate(self.world_rotations[j]);
                    att.joint_offset = rotate(inv_q, sub(p, self.world_translations[j]));
                }
            }
        }
    }

    /// Re-poses procedural eyeballs (sclera and iris) into this rest.
    pub fn repose_eyeballs(&self, eyes: &mut crate::eyes::Eyeballs) {
        self.repose(
            &mut eyes.sclera.positions,
            &mut eyes.sclera.normals,
            &eyes.sclera.joints_4,
            &eyes.sclera.weights_4,
        );
        self.repose(
            &mut eyes.iris.positions,
            &mut eyes.iris.normals,
            &eyes.iris.joints_4,
            &eyes.iris.weights_4,
        );
    }

    /// The body's eyes as a gaze turns them: its `mixamorig:LeftEye` and
    /// `mixamorig:RightEye` joints, their rest orientations in this rest and
    /// the bundle's look limits. `None` when the body has no eye joints.
    pub fn eye_gaze(&self, limits: &EyeLookLimitsDeg) -> Option<EyeGaze> {
        let joint = |id: &str| {
            let index = self.joint_ids.iter().position(|joint| joint == id)?;
            Some((u16::try_from(index).ok()?, self.world_rotations[index]))
        };
        let (left, left_rest) = joint(LEFT_EYE_JOINT)?;
        let (right, right_rest) = joint(RIGHT_EYE_JOINT)?;
        Some(EyeGaze {
            joints: [left, right],
            rest: [left_rest, right_rest],
            limits: *limits,
        })
    }

    /// Re-poses [`crate::FirstPersonAnchors`] (eye midpoint, left/right
    /// shoulder joints, and canonical left/right palm grip frames) from MPFB2
    /// rest into this fitted target rest.
    pub fn repose_first_person_anchors(
        &self,
        anchors: &crate::bundle::FirstPersonAnchors,
    ) -> crate::bundle::FirstPersonAnchors {
        let xform_pt = |p: [f32; 3], j: usize| -> [f32; 3] {
            add(
                self.world_translations[j],
                rotate(self.turns[j], sub(p, self.body_rest[j])),
            )
        };
        let head_j = crate::bone_map::find_joint(&self.joint_ids, HEAD_JOINT)
            .or_else(|| crate::bone_map::find_joint(&self.joint_ids, "mixamorig:Neck"))
            .map(usize::from)
            .unwrap_or(0);
        let sh_l_j = crate::bone_map::find_joint(&self.joint_ids, "upperarm_l")
            .map(usize::from)
            .unwrap_or(0);
        let sh_r_j = crate::bone_map::find_joint(&self.joint_ids, "upperarm_r")
            .map(usize::from)
            .unwrap_or(0);
        let hand_l_j = crate::bone_map::find_joint(&self.joint_ids, "hand_l")
            .map(usize::from)
            .unwrap_or(sh_l_j);
        let hand_r_j = crate::bone_map::find_joint(&self.joint_ids, "hand_r")
            .map(usize::from)
            .unwrap_or(sh_r_j);

        let repose_palm =
            |palm: &crate::bundle::HandGripFrame, j: usize| -> crate::bundle::HandGripFrame {
                let origin = xform_pt(palm.origin, j);
                let wrist = xform_pt(palm.wrist, j);
                let q = self.turns[j];
                crate::bundle::HandGripFrame {
                    origin,
                    right: rotate(q, palm.right),
                    up: rotate(q, palm.up),
                    forward: rotate(q, palm.forward),
                    wrist,
                    palm_offset: sub(origin, wrist),
                }
            };

        crate::bundle::FirstPersonAnchors {
            eye_rest: xform_pt(anchors.eye_rest, head_j),
            shoulder_l_rest: xform_pt(anchors.shoulder_l_rest, sh_l_j),
            shoulder_r_rest: xform_pt(anchors.shoulder_r_rest, sh_r_j),
            palm_l: repose_palm(&anchors.palm_l, hand_l_j),
            palm_r: repose_palm(&anchors.palm_r, hand_r_j),
        }
    }

    /// Re-poses every part of `worn` (and any morph target deltas on it, such
    /// as a 3D beard's jaw expressions) into this rest.
    pub fn repose_worn(&self, worn: &mut crate::wardrobe::Worn) {
        for part in &mut worn.parts {
            self.repose(
                &mut part.positions,
                &mut part.normals,
                &part.joints_4,
                &part.weights_4,
            );
            for target in &mut part.morph_targets {
                self.turn_deltas(&mut target.deltas, &part.joints_4, &part.weights_4);
            }
        }
    }

    /// Rotates per-vertex morph target deltas by each vertex's weighted joint turns.
    pub fn turn_deltas(&self, deltas: &mut [f32], joints_4: &[[u16; 4]], weights_4: &[[f32; 4]]) {
        for (v, delta) in deltas.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if *delta == [0.0; 3] {
                continue;
            }
            let (joints, weights) = (joints_4[v], weights_4[v]);
            let mut turned = [0.0f32; 3];
            for k in 0..4 {
                if weights[k] > 0.0 {
                    let q = rotate(self.turns[usize::from(joints[k])], *delta);
                    for a in 0..3 {
                        turned[a] += weights[k] * q[a];
                    }
                }
            }
            *delta = turned;
        }
    }

    /// The body's face in this rest: `expressions` (built on the body in its
    /// own rest) with each vertex's deltas turned as its bones turned, and
    /// the mouth interior re-posed with the head.
    pub fn fit_face(
        &self,
        expressions: ExpressionRigData,
        skinning: &QuantizedSkinning,
    ) -> Result<Face> {
        let mut targets = expressions.targets;
        for target in &mut targets {
            self.turn_deltas(&mut target.deltas, &skinning.joints_4, &skinning.weights_4);
        }
        let head = crate::bone_map::find_joint(&skinning.joint_ids, HEAD_JOINT)
            .map(usize::from)
            .ok_or_else(|| Error::Rest(format!("the body has no joint `{HEAD_JOINT}`")))?;
        let head = u16::try_from(head).expect("a rig has few joints");
        let (mut positions, mut normals, indices) = expressions.mouth_interior.ellipsoid();
        let vertices = positions.len() / 3;
        let joints_4 = vec![[head, 0, 0, 0]; vertices];
        let weights_4 = vec![[1.0, 0.0, 0.0, 0.0]; vertices];
        self.repose(&mut positions, &mut normals, &joints_4, &weights_4);
        Ok(Face {
            targets,
            mouth: FacePart {
                positions,
                normals,
                indices,
                joints_4,
                weights_4,
            },
        })
    }

    /// Re-poses a surface skinned to the same joints, in the body's own
    /// rest, into this rest, as [`fit_rest`] re-posed the body.
    pub fn repose(
        &self,
        positions: &mut [f32],
        normals: &mut [f32],
        joints: &[[u16; 4]],
        weights: &[[f32; 4]],
    ) {
        repose(
            positions,
            normals,
            joints,
            weights,
            &self.body_rest,
            &self.turns,
            &self.world_translations,
        );
    }
}

/// A fitted body's eyes as a gaze turns them (Den #11530).
///
/// A look is a yaw and pitch in degrees relative to the head, as Asset
/// Studio's `applyEyeLook` (`packages/parahuman/src/kernel/expressions.ts`)
/// turns `eye.L` / `eye.R`: yaw about the body's up axis (`+Y`, positive
/// toward the body's left, `+X`, as it faces `+Z`), then pitch about its
/// side axis (positive looking up). Unlike Asset Studio it clamps to the
/// bundle's `eyeLookLimitsDeg` rather than fixed limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeGaze {
    /// `mixamorig:LeftEye` and `mixamorig:RightEye`, by joint index.
    pub joints: [u16; 2],
    /// Each eye joint's rest orientation in model space.
    rest: [[f32; 4]; 2],
    pub limits: EyeLookLimitsDeg,
}

impl EyeGaze {
    /// `yaw_deg` and `pitch_deg` within the bundle's limits.
    pub fn clamp(&self, yaw_deg: f32, pitch_deg: f32) -> EyeLookState {
        let limits = &self.limits;
        EyeLookState {
            yaw_deg: yaw_deg.clamp(limits.yaw_min, limits.yaw_max),
            pitch_deg: pitch_deg.clamp(limits.pitch_min, limits.pitch_max),
        }
    }

    /// Each eye joint's turn from its rest that looks `look` (clamped),
    /// `[x, y, z, w]` in the joint's own frame: composed after its local
    /// rest rotation (`local * turn`).
    pub fn turns(&self, look: EyeLookState) -> [[f32; 4]; 2] {
        let look = self.clamp(look.yaw_deg, look.pitch_deg);
        let half = |degrees: f32| (degrees.to_radians() * 0.5).sin_cos();
        let (yaw_sin, yaw_cos) = half(look.yaw_deg);
        let (pitch_sin, pitch_cos) = half(-look.pitch_deg);
        let turn = mul(
            [0.0, yaw_sin, 0.0, yaw_cos],
            [pitch_sin, 0.0, 0.0, pitch_cos],
        );
        self.rest
            .map(|rest| normalize(mul(conjugate(rest), mul(turn, rest))))
    }
}

/// Re-poses `body` (and its skinning) into `target`'s rest and returns the
/// rig it is bound to there.
///
/// The root joint must exist in `target`. Any non-root joint absent from
/// `target` (e.g. optional `mixamorig:LeftEye`/`RightEye` joints when fitting
/// to a standard 22-joint Mixamo clip pack) inherits its parent joint's rest
/// orientation and parent-relative local offset.
pub fn fit_rest(
    body: &mut BodyMeshData,
    skinning: &QuantizedSkinning,
    target: &[TargetJoint],
) -> Result<FittedRig> {
    let n = skinning.joint_ids.len();
    let rest = &skinning.joint_rest_positions;
    let parents = &skinning.joint_parents;
    for (j, parent) in parents.iter().enumerate() {
        if parent.is_some_and(|p| usize::from(p) >= j) {
            return Err(Error::Rest(
                "joints must follow their parents in index order".to_owned(),
            ));
        }
    }
    let mut target_rows: Vec<Option<&TargetJoint>> = Vec::with_capacity(n);
    for (j, id) in skinning.joint_ids.iter().enumerate() {
        let row = target.iter().find(|joint| &joint.name == id);
        if row.is_none() && parents[j].is_none() {
            return Err(Error::Rest(format!(
                "the target rig has no root joint `{id}`"
            )));
        }
        target_rows.push(row);
    }

    // Pick each joint's primary child present in `target` to define its bone
    // direction. Prefer canonical anatomical chains (`lowerarm -> hand` over
    // forearm twist helpers, `hand -> middle_01` over thumb, `spine_04 -> neck`
    // over clavicles, `pelvis -> spine_01` over thighs) so multi-child hubs on
    // the 57-joint MPFB2 FPS rig always align along the true limb/palm axis.
    let mut primary_child: Vec<Option<(usize, u8)>> = vec![None; n];
    for (j, parent) in parents.iter().enumerate() {
        if target_rows[j].is_none() {
            continue;
        }
        if let Some(p) = parent {
            let p_idx = usize::from(*p);
            let prio = primary_child_priority(&skinning.joint_ids[p_idx], &skinning.joint_ids[j]);
            match primary_child[p_idx] {
                None => primary_child[p_idx] = Some((j, prio)),
                Some((_, best)) if prio > best => primary_child[p_idx] = Some((j, prio)),
                _ => {}
            }
        }
    }
    let primary_child: Vec<Option<usize>> = primary_child
        .into_iter()
        .map(|entry| entry.map(|(j, _)| j))
        .collect();

    // `turn[j]` turns joint j's bone from the body's rest onto the target's
    // direction; `posed[j]` is where joint j rests once turned. The root keeps
    // its facing.
    let mut turn = vec![IDENTITY; n];
    let mut posed = vec![[0.0f32; 3]; n];
    for j in 0..n {
        let parent_turn = match parents[j] {
            Some(p) => {
                let p = usize::from(p);
                posed[j] = add(posed[p], rotate(turn[p], sub(rest[j], rest[p])));
                turn[p]
            }
            None => {
                posed[j] = rest[j];
                turn[j] = IDENTITY;
                continue;
            }
        };
        turn[j] = match (target_rows[j], primary_child[j]) {
            (Some(row_j), Some(c)) => {
                let row_c = target_rows[c].expect("primary_child is present in target");
                let from = rotate(parent_turn, sub(rest[c], rest[j]));
                let to = sub(row_c.translation, row_j.translation);
                mul(swing(from, to), parent_turn)
            }
            _ => parent_turn,
        };
    }

    repose(
        &mut body.positions,
        &mut body.normals,
        &skinning.joints_4,
        &skinning.weights_4,
        rest,
        &turn,
        &posed,
    );

    // Optional joints missing from `target` inherit their parent's world
    // rotation, yielding an identity local rest rotation.
    let mut world_rotations = vec![IDENTITY; n];
    for j in 0..n {
        world_rotations[j] = match target_rows[j] {
            Some(row) => normalize(row.rotation),
            None => match parents[j] {
                Some(p) => world_rotations[usize::from(p)],
                None => IDENTITY,
            },
        };
    }

    let mut local_translations = Vec::with_capacity(n);
    let mut local_rotations = Vec::with_capacity(n);
    let mut inverse_binds = Vec::with_capacity(n);
    for j in 0..n {
        let (translation, rotation) = match parents[j] {
            Some(p) => {
                let p = usize::from(p);
                let inverse_parent = conjugate(world_rotations[p]);
                (
                    rotate(inverse_parent, sub(posed[j], posed[p])),
                    normalize(mul(inverse_parent, world_rotations[j])),
                )
            }
            None => (posed[j], world_rotations[j]),
        };
        local_translations.push(translation);
        local_rotations.push(rotation);
        inverse_binds.push(inverse_rigid(world_rotations[j], posed[j]));
    }
    Ok(FittedRig {
        joint_ids: skinning.joint_ids.clone(),
        joint_parents: parents.clone(),
        local_translations,
        local_rotations,
        inverse_binds,
        world_translations: posed,
        world_rotations,
        body_rest: rest.clone(),
        turns: turn,
    })
}

/// Moves each vertex and normal by its joints' turns (linear blend skinning
/// from the body's rest into the fitted rest).
/// Priority score for selecting a multi-child joint's primary bone-direction
/// child in [`fit_rest`]. Ensures forearm twist helpers and thumbs never hijack
/// forearm or palm alignment on the 57-joint MPFB2 first-person skeleton.
fn primary_child_priority(parent: &str, child: &str) -> u8 {
    match parent {
        "lowerarm_l" | "lowerarm_r" | "mixamorig:LeftForeArm" | "mixamorig:RightForeArm" => {
            if child == "hand_l"
                || child == "hand_r"
                || child == "mixamorig:LeftHand"
                || child == "mixamorig:RightHand"
            {
                4
            } else if child.contains("twist") {
                0
            } else {
                1
            }
        }
        "hand_l" | "hand_r" | "mixamorig:LeftHand" | "mixamorig:RightHand" => {
            if child.starts_with("middle_01") || child.contains("Middle1") {
                4
            } else if child.starts_with("index_01")
                || child.starts_with("ring_01")
                || child.contains("Index1")
                || child.contains("Ring1")
            {
                3
            } else if child.starts_with("pinky_01") || child.contains("Pinky1") {
                2
            } else {
                0
            }
        }
        "spine_04" | "mixamorig:Spine2" if child == "neck_01" || child == "mixamorig:Neck" => 4,
        "pelvis" | "mixamorig:Hips" if child == "spine_01" || child == "mixamorig:Spine" => 4,
        _ => 1,
    }
}

fn repose(
    positions: &mut [f32],
    normals: &mut [f32],
    vertex_joints: &[[u16; 4]],
    vertex_weights: &[[f32; 4]],
    rest: &[[f32; 3]],
    turn: &[[f32; 4]],
    posed: &[[f32; 3]],
) {
    let vertices = positions.len() / 3;
    for v in 0..vertices {
        let (joints, weights) = (vertex_joints[v], vertex_weights[v]);
        let position = [positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]];
        let normal = [normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2]];
        let mut moved = [0.0f32; 3];
        let mut turned = [0.0f32; 3];
        for k in 0..4 {
            let w = weights[k];
            if w <= 0.0 {
                continue;
            }
            let j = usize::from(joints[k]);
            let p = add(rotate(turn[j], sub(position, rest[j])), posed[j]);
            let q = rotate(turn[j], normal);
            for a in 0..3 {
                moved[a] += w * p[a];
                turned[a] += w * q[a];
            }
        }
        let length = dot(turned, turned).sqrt();
        if length > 1e-8 {
            turned = [turned[0] / length, turned[1] / length, turned[2] / length];
        } else {
            turned = normal;
        }
        positions[v * 3..v * 3 + 3].copy_from_slice(&moved);
        normals[v * 3..v * 3 + 3].copy_from_slice(&turned);
    }
}

const IDENTITY: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(q: [f32; 4]) -> [f32; 4] {
    let length = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if length < 1e-12 {
        return IDENTITY;
    }
    [q[0] / length, q[1] / length, q[2] / length, q[3] / length]
}

fn conjugate(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

/// `a * b`: `b` applied first.
fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let t = cross(u, v);
    let t = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let c = cross(u, t);
    [
        v[0] + q[3] * t[0] + c[0],
        v[1] + q[3] * t[1] + c[1],
        v[2] + q[3] * t[2] + c[2],
    ]
}

/// The smallest rotation turning direction `from` onto direction `to`.
fn swing(from: [f32; 3], to: [f32; 3]) -> [f32; 4] {
    let (lf, lt) = (dot(from, from).sqrt(), dot(to, to).sqrt());
    if lf < 1e-8 || lt < 1e-8 {
        return IDENTITY;
    }
    let (f, t) = (
        [from[0] / lf, from[1] / lf, from[2] / lf],
        [to[0] / lt, to[1] / lt, to[2] / lt],
    );
    let d = dot(f, t);
    if d < -0.999_999 {
        // Opposite: half a turn about any axis across `from`.
        let axis = if f[0].abs() < 0.9 {
            cross(f, [1.0, 0.0, 0.0])
        } else {
            cross(f, [0.0, 1.0, 0.0])
        };
        return normalize([axis[0], axis[1], axis[2], 0.0]);
    }
    let c = cross(f, t);
    normalize([c[0], c[1], c[2], 1.0 + d])
}

/// The inverse of the rigid transform rotating by `q` then moving to `t`,
/// column-major.
fn inverse_rigid(q: [f32; 4], t: [f32; 3]) -> [f32; 16] {
    let inverse = conjugate(q);
    let x = rotate(inverse, [1.0, 0.0, 0.0]);
    let y = rotate(inverse, [0.0, 1.0, 0.0]);
    let z = rotate(inverse, [0.0, 0.0, 1.0]);
    let moved = rotate(inverse, t);
    [
        x[0], x[1], x[2], 0.0, //
        y[0], y[1], y[2], 0.0, //
        z[0], z[1], z[2], 0.0, //
        -moved[0], -moved[1], -moved[2], 1.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swing_turns_from_onto_to() {
        for (from, to) in [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.3, -0.8, 0.1], [1.0, -0.1, 0.0]),
            ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
        ] {
            let turned = rotate(swing(from, to), from);
            let length = dot(to, to).sqrt() / dot(from, from).sqrt();
            for a in 0..3 {
                assert!(
                    (turned[a] * length - to[a]).abs() < 1e-5,
                    "{turned:?} {to:?}"
                );
            }
        }
    }

    #[test]
    fn inverse_rigid_undoes_the_bind() {
        let q = normalize([0.2, -0.4, 0.1, 0.9]);
        let t = [0.3, 1.2, -0.5];
        let m = inverse_rigid(q, t);
        let p = add(rotate(q, [0.1, 0.2, 0.3]), t);
        let back = [
            m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        ];
        for (a, b) in back.iter().zip([0.1, 0.2, 0.3]) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
