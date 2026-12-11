# Parahuman Runtime Contract (`parahuman-data/1`)

This repository (`FuzzySlipper/rusty-parahuman`, crate `parahuman-core`) is the **single source of truth** for the runtime consumer side of the `parahuman-data/1` contract exported by `asset-studio` (`studio export-parahuman-data <dir>`).

## Crate Architecture & Cargo Features

`parahuman-core` is pure-bytes by default when embedded (`default-features = false`, depending only on `flate2`, `png`, `serde`, `serde_json`, with `#![forbid(unsafe_code)]`):

- `ParahumanBundle::load(|rel_path| -> Option<impl AsRef<[u8]>>)` reads a bundle from any caller-provided byte source (e.g. a game engine's content store).
- Feature `fs` (enabled by default): adds `ParahumanBundle::open_dir` and `from_file` convenience wrappers.
- Feature `verify`: adds `ParahumanBundle::verify_checksums` (`sha2`) for CLI/authoring verification (never used at runtime on trusted content).
- Feature `synthetic`: exposes `parahuman_core::synthetic` — an in-memory 22-joint stick-figure bundle for unit/integration tests without committing binary character data.

## Required Bundle Files

- `manifest.json` (`schema: "parahuman-data/1"`): lists every file in the bundle with byte size and SHA-256 checksum.
- `bone-map.json` (`schema: "parahuman-bone-map/1"`): canonical mapping from MPFB2-123 bones to Mixamo runtime joints (`mixamorig:Hips` through `mixamorig:RightToeBase`, plus optional joints such as `mixamorig:LeftEye`/`mixamorig:RightEye` for #11511) with top-4 weight renormalization and walk-parent-chain roll-up.
- `packs/mesh.aspack`: MPFB2 medium body topology (`13,380` skin verts / `15,794` render verts / `26,756` tris), canonical UVs, anatomical region IDs, eye anchors, and head landmarks (with midline `noseTip` fallback when not explicitly listed).
- `packs/proxy-low.aspack`: male & female ~3k-tri crowd proxy meshes transferred barycentrically from morphed medium skin.
- `packs/skeleton.aspack`: 121-bone MPFB2 rest hierarchy and 8-weight skinning buffers.
- `packs/targets-macro.aspack` & `packs/targets-detail.aspack`: sparse quantized (`i16 * unit`) morph target delta banks.
- `faces/index.json` + PNGs: canonical-UV modular face layers (`complexion`, `facial_hair`, `nose`, `eyes`, `brows`, `lips`, `irises`).
- `garments/index.json` + PNGs: canonical garment textures (`top`, `bottom`, `cloak`).
- `wardrobe/index.json` + GLB/JSONs: fitted equipment, sculpted hair wigs, and 3D beards (`boots`, `pauldrons`, `bracers`, `belt`, `helmet`, `hair`, `beard`).

## Face Compositor (`face_compose`)

6-slot canonical-UV composite order:
1. `complexion` (`faceLayers.complexionColor`)
2. `facial_hair` (`faceLayers.facialHairColor`, defaulting to `brow_tint`)
3. `nose`
4. `eyes`
5. `brows` (`faceLayers.browColor`, defaulting to `style.hairColor`)
6. `lips` (`faceLayers.lipColor`)

`skin_texture_key(recipe, size)` hashes all compositor inputs (including `facialHair` and `facialHairColor`) so engines can share composited skin textures across crowds.

## Joint Refitting & Target Rest Fitting (`bone_map`, `rest`)

- **`JointRegions`**: Refits each Mixamo joint's MPFB2 rest position by the weighted displacement of its top 64 shared skin vertices (where joint weight meets parent weight) rather than naive global bounding-box scaling.
- **`fit_rest`**: Converts an assembled MPFB2 A-pose body, its worn wardrobe, expression morph target deltas, and mouth interior into a target clip pack's rest pose while preserving the body's own bone lengths.
  - **Optional / missing joints (#11511):** Only the root joint (`mixamorig:Hips`) is required in the target rig. Non-root joints present in `bone-map.json` but absent from a standard 22-joint clip pack (such as `mixamorig:LeftEye`/`mixamorig:RightEye`) cleanly inherit their parent joint's rest orientation and parent-relative local offset, and are skipped when selecting a parent's primary swing child.

## Wardrobe Fitting (`wardrobe`)

- **Rigid by default + opt-in soft-body convention (#11512):** All standard wardrobe slots (`boots`, `pauldrons`, `bracers`, `belt`, `helmet`, `hair`, `beard`) are fitted and skinned rigidly (or blended across two adjacent joints for boots) into the body mesh. Garment shells that opt into soft-body simulation carry explicit pin metadata rather than changing the rigid default.
- **`boots`**: Height/width/length scaled, outward toe yaw (`8.8°`), ankle + cuff rings aligned to sampled leg skin, cuff flare, foot-to-shin ankle blend, and body skin culled below `boot_height - 0.025 * hs`.
- **`bracers`**: Oriented along sampled forearm skin centerline with `radialClearanceM` clearance; outputs `BracerFitInfo` and `tuck_inside_bracers()` for long-sleeve garments.
- **`belt`**: Measures the 2nd–98th percentile X/Z waist band around `mixamorig:Hips` (preferring `BodyRest.waist_surface` for cuirass/garment layers, falling back to `body.skin` and then a joint box).
- **`beard`**: Anchors to measured face landmarks (chin/jaw/eye/mouth), skins to `mixamorig:Head`, resolves runtime `tint_srgb` from `faceLayers.facialHairColor` / `style.beardColor` / `style.hairColor` when `fit.tintable` is true, and transfers `mouth_open`, `mouth_oh`, `mouth_smile`, `mouth_frown` morph target deltas so 3D beards move naturally during portrait speech.
- **GLB piece reader**: Applies full glTF node world transforms (`matrix` or `T*R*S` along parent chains, flipping winding on negative-determinant transforms) and decodes `u8`/`u16`/`u32` index accessors natively.

## Canonical Portrait Blendshapes (Fixed Order)

1. `blink_L`
2. `blink_R`
3. `mouth_open`
4. `mouth_oh`
5. `mouth_smile`
6. `mouth_frown`
7. `brow_up`
8. `brow_furrow`

`MouthInteriorSpec::ellipsoid()` generates the closed throat-sealing ellipsoid skinned to `mixamorig:Head`. Eye gaze rotates `mixamorig:LeftEye` / `mixamorig:RightEye` (formerly `eye.L` / `eye.R`) locally within `yaw ∈ [-26°, +26°]`, `pitch ∈ [-16°, +16°]`.
