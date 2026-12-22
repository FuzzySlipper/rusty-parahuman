//! Finger joint placement on the first-person rig.
//!
//! Ported from Asset Studio `packages/parahuman/src/kernel/rig.ts::fixKnuckles`
//! (itself MeshTailor's). The MPFB2 skeleton rests its finger bones on the back
//! of the hand, with the knuckles most of the way down the visible finger. A
//! finger bent about joints there swings on hinges outside its own flesh and is
//! too short to close round a handle. [`fit_knuckles`] draws each knuckle back
//! to its measured share of the hand's length, sinks every finger joint into
//! the finger, and spreads the skin weights evenly across the moved joints.
//!
//! Departs from Asset Studio in returning joint positions only: this crate's
//! joints rest unrotated and [`crate::rest::fit_rest`] turns each bone onto the
//! clip rig, so there is no bone to re-aim here. A finger with no flesh to
//! measure keeps the skeleton's joints.

use crate::aspack::SkeletonPack;
use crate::morph::BodyMeshData;

const FINGERS: [&str; 4] = ["index", "middle", "ring", "pinky"];
/// Wrist-to-knuckle share of the wrist-to-fingertip length, per finger
/// (`ContactPose`, Brahmbhatt et al., ECCV 2020).
const KNUCKLE_SHARE: [f32; 4] = [0.506, 0.467, 0.469, 0.529];
/// How deep a joint sits in the finger, from its back (0) to its pad (1).
const JOINT_DEPTH: f32 = 0.4;
/// The least a joint may sit in from either side of a simplified finger.
const MIN_DEPTH: f32 = 0.25;
/// The hand length the distances below were authored for, in metres.
const REFERENCE_HAND_M: f32 = 0.19;
/// How far from a joint its skin is looked for, at the reference hand length.
const FINGER_REACH: f32 = 0.03;
const KNUCKLE_REACH: f32 = 0.045;
const SMOOTHING_ROUNDS: usize = 4;

type V3 = [f32; 3];

struct Moved {
    bones: [usize; 3],
    joints: [V3; 3],
}

/// Moves the finger joints of `joints` (the rest positions of `joint_ids` on
/// the body `points`) into the fingers and returns `skeleton` with the skin
/// weights around them re-spread. `None` when the rig has no fingers.
///
/// Fingers are fitted to the full skin at every level of detail, so a pose suits
/// them all. `simplified` is the mesh drawn in the skin's place, if another: a
/// joint its thinner fingers leave out is moved just far enough to sit inside.
pub(crate) fn fit_knuckles(
    skeleton: &SkeletonPack,
    joint_ids: &[String],
    joints: &mut [V3],
    points: &[f32],
    triangles: &[u16],
    simplified: Option<&BodyMeshData>,
) -> Option<SkeletonPack> {
    let bone = |name: &str| skeleton.bones.iter().position(|b| b.name == name);
    let joint = |name: &str| joint_ids.iter().position(|id| id == name);
    let mut skin = Skin {
        k: skeleton.k,
        idx: skeleton.idx.clone(),
        weights: skeleton.weights.clone(),
        points,
    };
    let simplified = simplified.and_then(|mesh| {
        let triangles: Option<Vec<u16>> = mesh
            .indices
            .iter()
            .map(|&i| u16::try_from(i).ok())
            .collect();
        Some((Skin::of_mesh(skeleton, mesh), triangles?))
    });
    let mut any_moved = false;
    let mut neighbours: Option<Vec<Vec<u32>>> = None;
    for side in ["l", "r"] {
        let hand_name = format!("hand_{side}");
        let (Some(hand_bone), Some(hand_joint)) = (bone(&hand_name), joint(&hand_name)) else {
            continue;
        };
        let wrist = joints[hand_joint];
        let mut fingers = Vec::with_capacity(4);
        for (f, finger) in FINGERS.iter().enumerate() {
            let names = [1, 2, 3].map(|i| format!("{finger}_0{i}_{side}"));
            let bones = [0, 1, 2].map(|i| bone(&names[i]));
            let slots = [0, 1, 2].map(|i| joint(&names[i]));
            if let ([Some(a), Some(b), Some(c)], [Some(x), Some(y), Some(z)]) = (bones, slots) {
                if let Some(tip) = skin.farthest(c, wrist) {
                    fingers.push((f, [a, b, c], [x, y, z], tip));
                }
            }
        }
        let tip_of = |finger: usize| fingers.iter().find(|e| e.0 == finger).map(|e| e.3);
        let (Some(index_tip), Some(pinky_tip)) = (tip_of(0), tip_of(3)) else {
            continue;
        };
        let mut palm = unit(cross(sub(index_tip, wrist), sub(pinky_tip, wrist)));
        let curl: f32 = fingers
            .iter()
            .map(|(_, _, s, _)| dot(sub(joints[s[2]], joints[s[0]]), palm))
            .sum();
        if curl < 0.0 {
            palm = scale(palm, -1.0);
        }
        let knuckle_bones: Vec<usize> = fingers.iter().map(|e| e.1[0]).collect();

        let mut done = Vec::with_capacity(4);
        for (f, bones, slots, tip) in &fingers {
            let rest = slots.map(|s| joints[s]);
            let flat = |x: V3, y: V3| {
                let d = sub(y, x);
                length(sub(d, scale(palm, dot(d, palm))))
            };
            let to_knuckle = flat(wrist, rest[0]);
            let hand_length =
                to_knuckle + flat(rest[0], rest[1]) + flat(rest[1], rest[2]) + flat(rest[2], *tip);
            let size = hand_length / REFERENCE_HAND_M;
            let want = KNUCKLE_SHARE[*f] * hand_length;
            let mut placed = rest;
            if to_knuckle > 1e-6 && to_knuckle - want >= 0.003 * size {
                placed[0] = lerp(wrist, rest[0], want / to_knuckle);
            }
            let before = placed;
            let mut sunk = 0;
            for j in 0..3 {
                let previous = if j == 0 { wrist } else { before[j - 1] };
                let back = unit(sub(before[j], previous));
                let along = if j < 2 {
                    add(unit(sub(before[j + 1], before[j])), back)
                } else {
                    back
                };
                // The skin a joint is centred in: its own bone and its parent's.
                let mut carry = if j == 0 {
                    vec![hand_bone, bones[0], bones[1]]
                } else {
                    vec![bones[j], bones[j - 1]]
                };
                if j == 0 {
                    carry.extend(knuckle_bones.iter().filter(|&&b| b != bones[0]));
                }
                // A knuckle drawn back sits in the hand, which is thicker than a finger.
                let reach = if j == 0 { KNUCKLE_REACH } else { FINGER_REACH } * size;
                let sink = |at: V3| skin.sink(triangles, &carry, at, along, palm, reach, size);
                let shift = sink(before[j]).or_else(|| {
                    if j == 0 {
                        return None;
                    }
                    // The line passed beside a thin finger: start from the finger's middle.
                    let aside = skin.off_centre(&carry, before[j], along, palm, size)?;
                    Some(add(aside, sink(add(before[j], aside))?))
                });
                if let Some(shift) = shift {
                    sunk += 1;
                    if length(shift) >= 0.001 * size {
                        placed[j] = add(before[j], shift);
                    }
                } else if j == 0 {
                    // Drawn back but not sunk, a knuckle would rest on the back of the hand.
                    placed[0] = rest[0];
                }
                if let Some((mesh, triangles)) = &simplified {
                    placed[j] = mesh.settle(triangles, &carry, placed[j], along, palm, reach, size);
                }
            }
            if sunk == 0 || (0..3).all(|j| length(sub(placed[j], rest[j])) < 1e-9) {
                continue;
            }
            for j in 0..3 {
                joints[slots[j]] = placed[j];
            }
            done.push(Moved {
                bones: *bones,
                joints: placed,
            });
        }
        if done.is_empty() {
            continue;
        }
        any_moved = true;
        let mut group = vec![hand_bone];
        group.extend(&knuckle_bones);
        let neighbours =
            neighbours.get_or_insert_with(|| vertex_neighbours(points.len() / 3, triangles));
        skin.smooth_knuckles(&group, &done, neighbours);
        skin.spread_finger_bends(&done);
    }
    any_moved.then(|| SkeletonPack {
        idx: skin.idx,
        weights: skin.weights,
        ..skeleton.clone()
    })
}

/// The skin cage and its weights, `k` influences per vertex.
struct Skin<'a> {
    k: usize,
    idx: Vec<u16>,
    weights: Vec<f32>,
    points: &'a [f32],
}

impl<'a> Skin<'a> {
    /// A simplified body mesh, weighted by the skin vertices it stands for.
    fn of_mesh(skeleton: &SkeletonPack, mesh: &'a BodyMeshData) -> Self {
        let slots = || {
            mesh.uv_map
                .iter()
                .flat_map(|&v| usize::from(v) * skeleton.k..(usize::from(v) + 1) * skeleton.k)
        };
        Skin {
            k: skeleton.k,
            idx: slots().map(|s| skeleton.idx[s]).collect(),
            weights: slots().map(|s| skeleton.weights[s]).collect(),
            points: &mesh.positions,
        }
    }

    fn len(&self) -> usize {
        self.points.len() / 3
    }

    fn point(&self, v: usize) -> V3 {
        [
            self.points[v * 3],
            self.points[v * 3 + 1],
            self.points[v * 3 + 2],
        ]
    }

    /// How much of vertex `v` moves with `bone`.
    fn share(&self, v: usize, bone: usize) -> f32 {
        (v * self.k..(v + 1) * self.k)
            .filter(|&s| usize::from(self.idx[s]) == bone)
            .map(|s| self.weights[s])
            .sum()
    }

    /// The vertex carried by `bone` farthest from `from`: a fingertip.
    fn farthest(&self, bone: usize, from: V3) -> Option<V3> {
        (0..self.len())
            .filter(|&v| self.share(v, bone) >= 0.5)
            .map(|v| self.point(v))
            .max_by(|a, b| length(sub(*a, from)).total_cmp(&length(sub(*b, from))))
    }

    /// The move that puts `joint` at [`JOINT_DEPTH`] of the flesh `carry` moves,
    /// measured across the finger (`along`) in the palm's direction, looking up
    /// to `reach` either way.
    #[allow(clippy::too_many_arguments)]
    fn sink(
        &self,
        triangles: &[u16],
        carry: &[usize],
        joint: V3,
        along: V3,
        palm: V3,
        reach: f32,
        size: f32,
    ) -> Option<V3> {
        let across = square_to(palm, along);
        let hits = self.crossings(triangles, carry, joint, across, reach);
        let (low, high) = (hits.first()?, hits.last()?);
        (high - low > 0.004 * size).then(|| scale(across, low + JOINT_DEPTH * (high - low)))
    }

    /// `joint` itself when it is well inside this mesh, else the nearest place
    /// found for it that is. Unchanged when the mesh has no flesh there.
    #[allow(clippy::too_many_arguments)]
    fn settle(
        &self,
        triangles: &[u16],
        carry: &[usize],
        joint: V3,
        along: V3,
        palm: V3,
        reach: f32,
        size: f32,
    ) -> V3 {
        let across = square_to(palm, along);
        let nudge = |at: V3, low: f32, high: f32| {
            let share = -low / (high - low);
            let wanted = share.clamp(MIN_DEPTH, 1.0 - MIN_DEPTH);
            add(at, scale(across, (wanted - share) * (high - low)))
        };
        // Skin close on both sides settles it, whichever bone the coarse weights give that skin to.
        let hits = self.crossings(triangles, &[], joint, across, reach);
        let after = hits.partition_point(|&d| d <= 0.0);
        if let (Some(&low), Some(&high)) = (hits[..after].last(), hits.get(after)) {
            return nudge(joint, low, high);
        }
        // Outside: onto the finger's own skin, from the finger's middle if the line passed beside it.
        let aside = self.off_centre(carry, joint, along, palm, size);
        for at in [Some(joint), aside.map(|a| add(joint, a))]
            .into_iter()
            .flatten()
        {
            let hits = self.crossings(triangles, carry, at, across, reach);
            if let (Some(&low), Some(&high)) = (hits.first(), hits.last()) {
                if high - low > 1e-4 * size {
                    return nudge(at, low, high);
                }
            }
        }
        joint
    }

    /// Signed distances from `joint` along `dir` to the skin `carry` moves (all
    /// skin when empty), in order and within `reach`.
    fn crossings(
        &self,
        triangles: &[u16],
        carry: &[usize],
        joint: V3,
        dir: V3,
        reach: f32,
    ) -> Vec<f32> {
        let carried = |v: u16| -> f32 { carry.iter().map(|&b| self.share(v.into(), b)).sum() };
        let mut hits = Vec::new();
        for &[a, b, c] in triangles.as_chunks::<3>().0 {
            let corner = self.point(a.into());
            // Cheap reject before the weight sums: a finger triangle is small.
            if length(sub(corner, joint)) > reach * 2.0 {
                continue;
            }
            let e1 = sub(self.point(b.into()), corner);
            let e2 = sub(self.point(c.into()), corner);
            let p = cross(dir, e2);
            let det = dot(e1, p);
            if det.abs() < 1e-14 {
                continue;
            }
            let t = sub(joint, corner);
            let u = dot(t, p) / det;
            let q = cross(t, e1);
            let v = dot(dir, q) / det;
            if !(0.0..=1.0).contains(&u) || v < 0.0 || u + v > 1.0 {
                continue;
            }
            let distance = dot(e2, q) / det;
            if distance.abs() <= reach
                && (carry.is_empty() || carried(a) + carried(b) + carried(c) >= 1.5)
            {
                hits.push(distance);
            }
        }
        hits.sort_by(f32::total_cmp);
        hits
    }

    /// How far sideways the middle of a finger's cross-section lies from `joint`.
    fn off_centre(&self, carry: &[usize], joint: V3, along: V3, palm: V3, size: f32) -> Option<V3> {
        let along = unit(along);
        let sideways = unit(cross(along, palm));
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for v in 0..self.len() {
            let d = sub(self.point(v), joint);
            if length(d) > 0.02 * size || dot(d, along).abs() > 0.006 * size {
                continue;
            }
            if carry.iter().map(|&b| self.share(v, b)).sum::<f32>() >= 0.5 {
                low = low.min(dot(d, sideways));
                high = high.max(dot(d, sideways));
            }
        }
        (low < high).then(|| scale(sideways, 0.5 * (low + high)))
    }

    /// Replaces the influences of `group` on vertex `v` with `amounts`.
    fn rewrite(&mut self, v: usize, group: &[usize], amounts: &[f32]) {
        let slots = v * self.k..(v + 1) * self.k;
        let mut influences: Vec<(usize, f32)> = Vec::with_capacity(self.k + group.len());
        for s in slots.clone() {
            let (bone, w) = (usize::from(self.idx[s]), self.weights[s]);
            if w > 0.0 && !group.contains(&bone) {
                match influences.iter_mut().find(|e| e.0 == bone) {
                    Some(entry) => entry.1 += w,
                    None => influences.push((bone, w)),
                }
            }
        }
        for (&bone, &w) in group.iter().zip(amounts) {
            if w > 1e-6 {
                influences.push((bone, w));
            }
        }
        influences.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        influences.truncate(self.k);
        let total: f32 = influences.iter().map(|e| e.1).sum();
        let total = if total > 0.0 { total } else { 1.0 };
        for (i, s) in slots.enumerate() {
            let (bone, w) = influences.get(i).copied().unwrap_or((0, 0.0));
            self.idx[s] = bone as u16;
            self.weights[s] = w / total;
        }
    }

    /// Smooths the split between the hand and its knuckles near each knuckle.
    fn smooth_knuckles(&mut self, group: &[usize], done: &[Moved], neighbours: &[Vec<u32>]) {
        let n = self.len();
        let near: Vec<f32> = (0..n)
            .map(|v| {
                let x = self.point(v);
                done.iter().fold(0.0f32, |best, m| {
                    let r = 0.45 * length(sub(m.joints[1], m.joints[0]));
                    best.max(((2.0 * r - length(sub(x, m.joints[0]))) / r).clamp(0.0, 1.0))
                })
            })
            .collect();
        let mut total = vec![0.0f32; n];
        let mut split: Vec<Vec<f32>> = (0..n)
            .map(|v| {
                let shares: Vec<f32> = group.iter().map(|&b| self.share(v, b)).collect();
                total[v] = shares.iter().sum();
                if total[v] > 0.0 {
                    shares.iter().map(|x| x / total[v]).collect()
                } else {
                    shares
                }
            })
            .collect();
        for _ in 0..SMOOTHING_ROUNDS {
            let mut next = split.clone();
            for v in (0..n).filter(|&v| near[v] > 0.0 && total[v] >= 0.5) {
                let ring: Vec<usize> = neighbours[v]
                    .iter()
                    .map(|&o| o as usize)
                    .filter(|&o| total[o] >= 0.5)
                    .collect();
                if ring.is_empty() {
                    continue;
                }
                let blend = 0.5 * near[v];
                for (g, share) in next[v].iter_mut().enumerate() {
                    let mean = ring.iter().map(|&o| split[o][g]).sum::<f32>() / ring.len() as f32;
                    *share = (1.0 - blend) * split[v][g] + blend * mean;
                }
            }
            split = next;
        }
        for v in (0..n).filter(|&v| near[v] > 0.0 && total[v] >= 0.5) {
            let amounts: Vec<f32> = split[v].iter().map(|x| x * total[v]).collect();
            self.rewrite(v, group, &amounts);
        }
    }

    /// Hands the skin over evenly across each finger's two outer joints.
    fn spread_finger_bends(&mut self, done: &[Moved]) {
        for Moved { bones, joints } in done {
            let near = unit(sub(joints[1], joints[0]));
            let far = unit(sub(joints[2], joints[1]));
            let r = (0.32 * length(sub(joints[2], joints[1]))).max(1e-4);
            for (parent, child, at, along) in [
                (bones[0], bones[1], joints[1], unit(add(near, far))),
                (bones[1], bones[2], joints[2], far),
            ] {
                for v in 0..self.len() {
                    let carried = self.share(v, parent) + self.share(v, child);
                    if carried < 0.05 {
                        continue;
                    }
                    let t = dot(sub(self.point(v), at), along);
                    if t.abs() > 3.0 * r {
                        continue;
                    }
                    let u = ((t + r) / (2.0 * r)).clamp(0.0, 1.0);
                    let e = u * u * (3.0 - 2.0 * u);
                    self.rewrite(v, &[parent, child], &[carried * (1.0 - e), carried * e]);
                }
            }
        }
    }
}

fn vertex_neighbours(vertices: usize, triangles: &[u16]) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); vertices];
    for t in triangles.as_chunks::<3>().0 {
        for &a in t {
            for &b in t {
                if a != b && !out[usize::from(a)].contains(&u32::from(b)) {
                    out[usize::from(a)].push(u32::from(b));
                }
            }
        }
    }
    out
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: V3) -> f32 {
    dot(a, a).sqrt()
}

fn unit(a: V3) -> V3 {
    let l = length(a);
    if l > 1e-12 {
        scale(a, 1.0 / l)
    } else {
        a
    }
}

/// `dir` made perpendicular to `along`, at unit length.
fn square_to(dir: V3, along: V3) -> V3 {
    let along = unit(along);
    unit(sub(dir, scale(along, dot(dir, along))))
}

fn lerp(a: V3, b: V3, t: f32) -> V3 {
    add(a, scale(sub(b, a), t))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square tube along +X, 10 mm to a side, all carried by bone 0.
    #[test]
    fn a_joint_on_the_back_of_a_finger_sinks_into_it() {
        let mut points = Vec::new();
        for x in [0.0f32, 0.06] {
            for [y, z] in [
                [0.0f32, -0.005],
                [0.0, 0.005],
                [-0.01, 0.005],
                [-0.01, -0.005],
            ] {
                points.extend([x, y, z]);
            }
        }
        let mut triangles = Vec::new();
        for i in 0u16..4 {
            let next = (i + 1) % 4;
            triangles.extend([i, next, i + 4, next, next + 4, i + 4]);
        }
        let skin = Skin {
            k: 1,
            idx: vec![0; 8],
            weights: vec![1.0; 8],
            points: &points,
        };
        // The joint rests 3 mm above the finger's back; the palm faces down.
        let joint = [0.03, 0.003, 0.001];
        let palm = [0.0, -1.0, 0.0];
        let shift = skin
            .sink(
                &triangles,
                &[0],
                joint,
                [1.0, 0.0, 0.0],
                palm,
                FINGER_REACH,
                1.0,
            )
            .expect("the tube has a cross-section");
        let placed = add(joint, shift);
        assert!((placed[1] - -0.01 * JOINT_DEPTH).abs() < 1e-5, "{placed:?}");
        assert!(skin
            .sink(
                &triangles,
                &[1],
                joint,
                [1.0, 0.0, 0.0],
                palm,
                FINGER_REACH,
                1.0
            )
            .is_none());
    }
}
