//! Which of a character's vertices cloth may rest on: those of the surface
//! nothing else it wears covers. Skin under a shirt and a boot's lining are
//! not, or cloth would be held between the layers and in the boot's mouth
//! (Den #12305).

use std::collections::HashMap;

/// A triangle covered nearer than this is under something, in metres.
const COVER: f32 = 0.03;
/// And than this, under a boot's lining: a leg in its open mouth. Cloth that
/// falls in there finds only the boot's outside, which puts it out again.
const MOUTH: f32 = 0.08;
/// Across the inside of a boot's shaft.
const ACROSS: f32 = 0.25;
const EPSILON: f32 = 1e-4;

type Vec3 = [f32; 3];

/// One of a character's meshes, in its rest pose.
pub(crate) struct Shell<'a> {
    pub positions: &'a [f32],
    pub indices: &'a [u32],
    /// Has an inside of its own, as a boot does.
    pub lined: bool,
    /// Of a garment solved as cloth, how far each vertex is held: only its
    /// held part lies where the pose has it.
    pub held: Option<&'a [f32]>,
}

struct Triangle {
    shell: usize,
    ids: [u32; 3],
    corners: [Vec3; 3],
}

/// 1 for each vertex of `shells` on a triangle nothing covers, else 0.
pub(crate) fn outermost(shells: &[Shell<'_>]) -> Vec<Vec<f32>> {
    let mut triangles = Vec::new();
    for (shell, mesh) in shells.iter().enumerate() {
        let positions = mesh.positions.as_chunks::<3>().0;
        for ids in mesh.indices.as_chunks::<3>().0 {
            if mesh
                .held
                .is_some_and(|held| ids.iter().any(|&id| held[id as usize] < 0.5))
            {
                continue;
            }
            triangles.push(Triangle {
                shell,
                ids: *ids,
                corners: ids.map(|id| positions[id as usize]),
            });
        }
    }
    let mut grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    for (index, triangle) in triangles.iter().enumerate() {
        let [a, b, c] = triangle.corners;
        let low = cell([0, 1, 2].map(|axis| a[axis].min(b[axis]).min(c[axis])));
        let high = cell([0, 1, 2].map(|axis| a[axis].max(b[axis]).max(c[axis])));
        for x in low[0]..=high[0] {
            for y in low[1]..=high[1] {
                for z in low[2]..=high[2] {
                    grid.entry([x, y, z]).or_default().push(index as u32);
                }
            }
        }
    }
    let ray = |index: usize| {
        let [a, b, c] = triangles[index].corners;
        let normal = unit(cross(sub(b, a), sub(c, a)));
        let middle = [0, 1, 2].map(|axis| (a[axis] + b[axis] + c[axis]) / 3.0);
        (along(middle, normal, EPSILON), normal)
    };
    // A lining sees the lining across from it, along its normal or, where a
    // flared cuff tilts that up and out, level with it.
    let lining: Vec<bool> = (0..triangles.len())
        .map(|index| {
            let shell = triangles[index].shell;
            let (from, normal) = ray(index);
            let level = unit([normal[0], 0.0, normal[2]]);
            shells[shell].lined
                && triangles.iter().any(|other| {
                    other.shell == shell
                        && [normal, level].iter().any(|&way| {
                            meets(from, way, &other.corners)
                                .is_some_and(|(far, facing)| facing && (0.0..ACROSS).contains(&far))
                        })
                })
        })
        .collect();
    let covered = |index: usize| {
        let (from, normal) = ray(index);
        // Cells a ray passes within reach of, half a cell at a time.
        const STEPS: usize = (2.0 * MOUTH / COVER) as usize + 1;
        lining[index]
            || (0..=STEPS).any(|part| {
                let middle = cell(along(from, normal, COVER * part as f32 / 2.0));
                grid.get(&middle).into_iter().flatten().any(|&other| {
                    let reach = if lining[other as usize] { MOUTH } else { COVER };
                    other as usize != index
                        && meets(from, normal, &triangles[other as usize].corners)
                            .is_some_and(|(far, _)| (0.0..reach).contains(&far))
                })
            })
    };
    let mut outside: Vec<Vec<f32>> = shells
        .iter()
        .map(|mesh| vec![0.0; mesh.positions.len() / 3])
        .collect();
    for (index, triangle) in triangles.iter().enumerate() {
        if !covered(index) {
            for id in triangle.ids {
                outside[triangle.shell][id as usize] = 1.0;
            }
        }
    }
    outside
}

/// How far along a ray a triangle is, and whether it faces the ray's start.
fn meets(from: Vec3, normal: Vec3, [a, b, c]: &[Vec3; 3]) -> Option<(f32, bool)> {
    let (ab, ac) = (sub(*b, *a), sub(*c, *a));
    let p = cross(normal, ac);
    let det = dot(ab, p);
    let to = sub(from, *a);
    let u = dot(to, p) / det;
    let q = cross(to, ab);
    let v = dot(normal, q) / det;
    (det.abs() > 1e-12 && u >= 0.0 && v >= 0.0 && u + v <= 1.0)
        .then(|| (dot(ac, q) / det, det > 0.0))
}

fn cell(p: Vec3) -> [i32; 3] {
    p.map(|axis| (axis / COVER).floor() as i32)
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn along(from: Vec3, direction: Vec3, far: f32) -> Vec3 {
    [0, 1, 2].map(|axis| from[axis] + direction[axis] * far)
}

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: Vec3) -> Vec3 {
    let length = dot(v, v).sqrt();
    if length > 0.0 {
        v.map(|axis| axis / length)
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square of `side` at height `y`, facing up or down.
    fn square(side: f32, y: f32, up: bool) -> (Vec<f32>, Vec<u32>) {
        let half = side / 2.0;
        let positions = vec![
            -half, y, -half, -half, y, half, half, y, half, half, y, -half,
        ];
        let indices = if up {
            vec![0, 1, 2, 0, 2, 3]
        } else {
            vec![0, 2, 1, 0, 3, 2]
        };
        (positions, indices)
    }

    fn shell<'a>((positions, indices): &'a (Vec<f32>, Vec<u32>)) -> Shell<'a> {
        Shell {
            positions,
            indices,
            lined: false,
            held: None,
        }
    }

    #[test]
    fn what_lies_close_under_another_shell_is_not_outermost() {
        let (skin, shirt, far) = (
            square(0.1, 0.0, true),
            square(0.2, 0.01, true),
            square(0.2, 0.5, true),
        );
        let outside = outermost(&[shell(&skin), shell(&shirt), shell(&far)]);
        assert_eq!(outside, [vec![0.0; 4], vec![1.0; 4], vec![1.0; 4]]);
        // The loose part of a garment covers nothing, and nothing rests on it.
        let loose = [0.0; 4];
        let outside = outermost(&[
            shell(&skin),
            Shell {
                held: Some(&loose),
                ..shell(&shirt)
            },
        ]);
        assert_eq!(outside, [vec![1.0; 4], vec![0.0; 4]]);
    }

    /// A tube of `side`-sided rings, each (radius, height), facing out or in.
    fn tube(rings: &[(f32, f32)], out: bool) -> (Vec<f32>, Vec<u32>) {
        const SIDES: u32 = 12;
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        for (row, &(radius, y)) in rings.iter().enumerate() {
            for side in 0..SIDES {
                let turn = side as f32 / SIDES as f32 * std::f32::consts::TAU;
                positions.extend([radius * turn.sin(), y, radius * turn.cos()]);
                if row > 0 {
                    let (here, next) = (side, (side + 1) % SIDES);
                    let (up, down) = ((row as u32 - 1) * SIDES, row as u32 * SIDES);
                    let [a, b, c, d] = [up + here, up + next, down + here, down + next];
                    if out {
                        indices.extend([a, c, b, b, c, d]);
                    } else {
                        indices.extend([a, b, c, b, d, c]);
                    }
                }
            }
        }
        (positions, indices)
    }

    #[test]
    fn a_boots_lining_and_the_leg_in_its_mouth_are_not_outermost() {
        // A shaft that flares toward its top, and a leg that goes on above.
        let leather = tube(&[(0.10, 0.4), (0.07, 0.3), (0.06, 0.1)], true);
        let inside = tube(&[(0.095, 0.4), (0.065, 0.3), (0.055, 0.1)], false);
        let leg = tube(&[(0.045, 0.6), (0.045, 0.41), (0.045, 0.15)], true);
        let outer = leather.0.len() / 3;
        let mut boot = leather;
        boot.0.extend(inside.0);
        boot.1.extend(inside.1.iter().map(|id| id + outer as u32));
        let lined = Shell {
            lined: true,
            ..shell(&boot)
        };
        let outside = outermost(&[lined, shell(&leg)]);
        assert!(outside[0][..outer].iter().all(|&out| out == 1.0));
        assert!(outside[0][outer..].iter().all(|&out| out == 0.0));
        // The ring at 0.41 m is on the leg's triangles above the boot.
        assert_eq!(outside[1], [[1.0; 24].as_slice(), &[0.0; 12]].concat());
    }
}
