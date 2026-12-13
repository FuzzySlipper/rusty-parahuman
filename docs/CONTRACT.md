# Parahuman Runtime Contract (`parahuman-data/1`)

This repository (`FuzzySlipper/rusty-parahuman`, crate `parahuman-core`) is the **single source of truth** for the runtime consumer side of the `parahuman-data/1` contract exported by `asset-studio` (`studio export-parahuman-data <dir>`).

## Crate Architecture & Cargo Features

`parahuman-core` is pure-bytes by default when embedded (`default-features = false`, depending only on `flate2`, `png`, `serde`, `serde_json`, with `#![forbid(unsafe_code)]`):

- `ParahumanBundle::load(|rel_path| -> Option<impl AsRef<[u8]>>)` reads a bundle from any caller-provided byte source (e.g. a game engine's content store).
- `ParahumanBundle::extend_with_overlay(|rel_path| -> Option<impl AsRef<[u8]>>)` merges a `parahuman-overlay/1` product overlay pack (supplying whichever of `wardrobe/`, `garments/`, `faces/` the product ships, without requiring `bone-map.json` or base `.aspack` packs) into an already-loaded bundle; later overlays win on matching `(slot, id)` and invalidate cached face layer decodes when a face PNG is overridden.
- Feature `fs` (enabled by default): adds `ParahumanBundle::open_dir`, `ParahumanBundle::extend_from_dir`, `ParahumanBundle::open_with_overlays`, and `from_file` convenience wrappers.
- Feature `verify`: adds `ParahumanBundle::verify_checksums` (`sha2`) for CLI/authoring verification (never used at runtime on trusted content).
- Feature `synthetic`: exposes `parahuman_core::synthetic` — an in-memory 22-joint stick-figure bundle (`bundle_files`) and a `parahuman-overlay/1` pack for it (`overlay_files`) for unit/integration tests without committing binary character data.

## Required Bundle Files

- `manifest.json` (`schema: "parahuman-data/1"`): lists every file in the bundle with byte size and SHA-256 checksum, plus catalog pointers (`boneMap`, `packsDir`, `garmentsPack`, `facesIndex`, `garmentsIndex`, `wardrobeIndex`).
- `bone-map.json` (`schema: "parahuman-bone-map/1"`): canonical mapping from MPFB2-125 bones to the 22 Mixamo body joints (`mixamorig:Hips` through `mixamorig:RightToeBase`) plus 2 optional eye gaze joints (`mixamorig:LeftEye`, `mixamorig:RightEye`, parent `mixamorig:Head`, `"optional": true`) with top-4 weight renormalization and walk-parent-chain roll-up.
- `packs/mesh.aspack`: MPFB2 medium body topology (`13,380` skin verts / `15,794` render verts / `26,756` tris), canonical UVs, anatomical region IDs, eye anchors (`eyeL`/`eyeR`), and head landmarks (with midline `noseTip` fallback when not explicitly listed).
- `packs/proxy-low.aspack`: male & female ~3k-tri crowd proxy meshes transferred barycentrically from morphed medium skin.
- `packs/skeleton.aspack`: 123-bone MPFB2 rest hierarchy (`121` MeshTailor game bones + `eye.L` / `eye.R` parented to `head` facing `+Z`) and 8-weight skinning buffers.
- `packs/targets-macro.aspack` & `packs/targets-detail.aspack`: sparse quantized (`i16 * unit`) morph target delta banks.
- `packs/garments.aspack` (`schema: "parahuman-garments-pack/1"`): canonical garment shell templates (`tunic*`, `shirt*`, `robe*`, `jerkin`, `trousers`, `breeches`, `skirt`, `skirt:long`, `cuirass`, `greaves`, `cloak`, `cloak:short`, `cloak:tabard`, `cloak:coat`, `cloak:waistcoat`, `cloak:apron` — including `:long` sleeve and `scoop` variants with optional `sleeve`, `hem`, `uvLayout`, and `hasUvV1` metadata) at both `low` and `medium` LODs, with primary `uv` (decoupled semantic UV Atlas `v2` on pattern shells), optional legacy `uv_v1` on the same vertex buffer for backwards-compatible `"v1"` textures (selected on CPU to emit one `TEXCOORD_0` in the GLB), `K = 4` skin-cage refit bindings, full Mixamo-22 top-4 skin weights, region flags (`SLEEVE_L`, `SLEEVE_R`, `WAIST_BAND`, `OUTER_SHELL`), and optional `softCapable` pin weights & anchor joints.
- `faces/index.json` + PNGs: canonical-UV modular face layers (`complexion`, `facial_hair`, `nose`, `eyes`, `brows`, `lips`, `irises`).
- `garments/index.json` + PNGs: canonical garment textures (`top`, `bottom`, `armor`, `cloak`, with optional `shell`, `sleeve`, `uvLayout`, and `uvBounds: { vMin, vMax }` metadata for legacy `v1` vertical UV alignment).
- `wardrobe/index.json` + GLB/JSONs: fitted equipment, sculpted hair wigs, 3D beards, and open-slot product accessories (`boots`, `pauldrons`, `bracers`, `belt`, `helmet`, `hair`, `beard`, `hat`, `neck`, `pack`, `satchel`, `bandolier`, `eyewear`, or any custom lowercase slug carrying declarative `attach` metadata).
- **Product overlays (`manifest.json` with `schema: "parahuman-overlay/1"`):** Optional self-contained product overlay packs that omit `bone-map.json` and base `.aspack` packs and include only whichever of `wardrobe/`, `garments/`, and `faces/` the product ships. Merging is deterministic with later-overlay-wins replacement on matching `(slot, id)`.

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
  - **Optional / missing joints:** Only the root joint (`mixamorig:Hips`) is required in the target rig. Non-root joints present in `bone-map.json` but absent from a standard 22-joint clip pack (such as `mixamorig:LeftEye`/`mixamorig:RightEye`) cleanly inherit their parent joint's rest orientation and parent-relative local offset, and are skipped when selecting a parent's primary swing child.

## Procedural Eyeballs & Gaze Joints (`eyes`, `face_compose`, `bone_map`)

- **Joints:** `skeleton.aspack` carries `eye.L` and `eye.R` parented to `head` with forward (`+Z`) rest frames; `bone-map.json` maps them to optional runtime joints `mixamorig:LeftEye` (index 22) and `mixamorig:RightEye` (index 23), parent `mixamorig:Head`, `"optional": true`.
- **Morphed pivot placement:** `JointRegions::refit_for_morph` snaps `mixamorig:LeftEye` and `mixamorig:RightEye` directly to the morphed `eye_l.center` / `eye_r.center` landmarks so gaze rotations pivot accurately around each morphed eyeball.
- **Procedural eyeball meshes (`eyes::build_eyeballs`):** Generates paired sclera spheres (`r = placement.radius * 0.96`) and flattened iris domes (`r * 0.48`, Z scale `0.38`, offset `+Z = r * 0.88`) with LOD-scaled segment counts (`Low` vs `Medium`), 100% skinned to `mixamorig:LeftEye` / `mixamorig:RightEye` (falling back cleanly to `mixamorig:Head` if a bundle's `bone-map.json` omits eye joints). Iris UVs match Asset Studio's spherical projection (`lon = (u - 0.25) * 2π`, `lat = (0.5 - v) * π`, `+Z` front pole at `(0.25, 0.5)`, `flipY = false`). `Eyeballs::with_skin_mode` applies Asset Studio's `amiga-pixel` warm matte sclera (`[218, 210, 200]` / `#dad2c8`, `roughness = 0.42`) vs neutral (`[242, 240, 238]` / `#f2f0ee`, `roughness = 0.15`) in other skin modes.
- **Gaze (`FittedRig::eye_gaze` → `EyeGaze`):** returns the fitted body's two eye joint indices, their rest orientations in the fitted rest, and the bundle's `eyeLookLimitsDeg` (`None` without eye joints). `EyeGaze::turns(EyeLookState)` clamps a look to those limits and gives each eye joint's turn in its own frame, composed after its local rest rotation (`local * turn`): yaw about the body's up axis (`+Y`, positive toward the body's left, `+X`, as it faces `+Z`), then pitch about its side axis (positive up), as Asset Studio's `applyEyeLook`, whatever frame the clip rig rests the head in.
- **Iris compositing (`face_compose::compose_iris_texture`):** Decodes `faces/irises/*.png` (or synthesizes a matching radial iris + limbal ring + pupil + specular glint map when unset), preserves white specular glints (`lum > 0.92`), and tints the iris body by `style.eyeColor * 1.35`. When `faceLayers.skinMode == "amiga-pixel"`, downsamples to `18×18` via box averaging, applies 4×4 Bayer-16 ordered palette quantization, nearest-upsamples back to `size×size`, and marks `IrisTexture.nearest = true` so eyeballs match 512px pixel-art eyelids (matching Asset Studio `parahuman-faces.ts::applyFaceLayersLive`).

## Canonical Garment Shells & Soft-Body Opt-In (`garments`)

- **Skin-cage refitting (`packs/garments.aspack`):** Each vertex stores `K = 4` allowed-region MPFB skin vertex indices (`srcV`), normalized Gaussian weights (`srcW`), and its rest offset (`offset = p_draped - Σ w * skin_ref`). At runtime on any morphed body, `p(v) = offset(v) + Σ w_k * skin_morphed[srcV_k]`, followed by normal-aligned skin-clearance pushout (`8.5 mm` for `top` shells and `4.5 mm` for other single-shell garments so trousers stay under tunics; `5.8 mm` outer / `2.2 mm` inner for solidified plate cuirass) and smooth normal recomputation.
- **Rigid-baked by default for ALL slots:** Every garment shell carries pre-rolled Mixamo-22 top-4 skin weights (respecting Asset Studio's `legSplit` for trousers/breeches, torso/spine-only binding `Hips`/`Spine`/`Spine1`/`Spine2`/`Neck` for sleeveless rigid cloaks/tabards/waistcoats/aprons/cuirass, and full rolled-up arm skinning for sleeved `cloak:coat`) and is emitted in `AssembledCharacter.garments.rigid` and merged into the body GLB by `build_character_glb`. Rigid cloaks clear fitted inner `top`/`armor` torso shells (and fitted `belt` wardrobe geometry) smoothly along their own 2-ring smoothed outward surface normals (`15 mm` / `16 mm` base clearance at `Medium` / `Low`, blending smoothly to `21 mm` / `23 mm` over the upper shoulder blades, and `12 mm` over belts; propagated and relaxed across the cloak's triangle graph so shoulders and collars stay smooth without edge-step artifacts, balloons, or collar slivers). Known limits of the torso-only rigid cloak default: on arm backswing the arm/hand can graze the side edge of a rigid cloak, and on a high forward stride the knee can clip the lower front hem of a rigid `cloak:tabard`; products that require cloth-body collision opt the slot into `recipe.soft_slots` (`["cloak"]`).
- **Opt-in soft-body extraction (`recipe.softSlots`):** Cloth-capable shells (`softCapable: true`: `cloak`, `cloak:short`, `cloak:tabard`, `cloak:coat`, `cloak:apron`, `skirt`, `robe*`, `tunic*`) carry per-vertex `pinW` (`0.0..=1.0`) and `pinJ` (Mixamo anchor joint). When a caller lists a slot/garment in `recipe.soft_slots`, `fit_garments` omits it from `rigid` and emits a `SoftGarmentMesh` in `garments.soft`:
  - `positions` (`Vec<f32>`, `3 * N`) and `normals` (`Vec<f32>`, `3 * N`): Y-up metres in the character's rest model space (MPFB2 rest after `assemble`, or the clip pack's fitted rest after `FittedRig::repose_garments`).
  - `uvs` (`Vec<f32>`, `2 * N`): garment texture UVs (`flipY = false`, matching `garments/*.png`).
  - `indices` (`Vec<u32>`, `3 * T`): CCW outward triangle list.
  - `pin_weights` (`Vec<f32>`, `N`) and `pin_joints` (`Vec<u16>`, `N`): per-vertex pin factor (`0.0` free cloth .. `1.0` rigidly pinned) and primary Mixamo joint index.
  - `attachments` (`Vec<SoftJointAttachment>`): every vertex with `pin_weight > 0.01`, carrying `vertex`, `joint`, `joint_id`, `pin_weight`, and `joint_offset: [f32; 3]` in metres expressed in `joint`'s local rest frame (rotated by `conjugate(world_rotation[joint])` during `FittedRig::repose_garments`) — ready for Rusty Engine's `SoftBodies` (`Surface(...).WithSkin`, `SetSoftBodyJointAttachments`).
- **Wardrobe interoperability:** Forearm sleeve vertices (`FLAG_SLEEVE_L` / `FLAG_SLEEVE_R`) automatically tuck inside equipped bracers via `tuck_garment_sleeves`; waist-band vertices (`FLAG_WAIST_BAND`) populate `BodyRest.waist_surface` for belt sizing and cloth `top`/`bottom` waist vertices cinch smoothly inside the fitted belt's inner ring via `tuck_garment_waist_under_belt`; trousers trim below equipped boot cuffs via `cut_trousers_under_boots`.

## Headless / First-Person (FPS) Mode (`morph`, `bundle`, `wardrobe`, `glb`)

Ported from Asset Studio `packages/parahuman/src/human.ts` (`headless`, `applyHeadlessToMesh`, `getEyeAnchorRest`) and `packages/editors/src/parahuman-wardrobe.ts`:

- **Region-filtered index buffers (`BodyMeshData`):** `indices_without_regions(&[u8])`, `headless_indices()` (culls MPFB2 region `1` head and `2` neck across both `Lod::Low` and `Lod::Medium`), and `arms_only_indices()` (regions `3 | 4 | 5 | 6`) return filtered triangle index buffers sharing the exact same vertex, UV, and Mixamo-22 skinning buffers so FPS bodies stay in 1:1 animation lockstep with full-headed clones.
- **`AssembleOptions::headless` (default `false`):** When `true`, `ParahumanBundle::assemble` filters `body.indices` via `headless_indices()`, skips facial expressions / mouth backing (`expressions = None`), emits empty `Eyeballs` (`eyes.is_empty() == true`, `iris_texture = None`), and omits head-mounted wardrobe slots (`is_head_mounted_piece`: `hair`, `beard`, `helmet`, `hat`, `eyewear`, and any custom slot whose resolved attach bone is `head` / `mixamorig:Head`) while keeping torso/limb/foot wardrobe (`boots`, `bracers`, `pauldrons`, `belt`, `neck`, `pack`, etc.) and all garments intact.
- **Dual-view single assembly:** Engines rendering both an FPS main pass and a full-headed shadow/inventory pass from one `headless: false` assembly can upload `character.headless_body_indices()` alongside the full `body.indices` sharing one GPU vertex buffer, and filter `wardrobe.parts` with `is_head_mounted_piece`.
- **FPS camera tether (`eye_anchor_rest`):** `FaceLandmarks::eye_anchor_rest()` and `AssembledCharacter::eye_anchor_rest()` return the rest-pose midpoint `0.5 * (eye_l.center + eye_r.center)` in Y-up metres relative to root `(0, 0, 0)`.
- **GLB & CLI:** `build_character_glb` skips empty `eyes`, `mouth`, or part meshes without emitting empty accessors/primitives or unused materials. `parahuman inspect`, `parahuman export`, and `parahuman visual-cast` accept `--headless` and emit `eyeAnchorRest` in JSON summaries.

## GLB Builder & Engine Seam (`glb::build_character_glb`)

`build_character_glb(CharacterGlbOptions)` returns a `BuiltGlb` containing everything a downstream engine needs without re-parsing the GLB or re-deriving its layout:

- `bytes`: deterministic glTF 2.0 binary bytes.
- `bounds_min` / `bounds_max`: combined axis-aligned bounds across every emitted primitive (body, worn pieces, mouth, eyeballs, rigid garments) in fitted rest space (metres).
- `materials`: ordered `Vec<GlbMaterialSlot>` matching glTF material indices `0..N` (`Skin`, `WardrobePiece { piece, tint_srgb }`, `Mouth`, `EyeSclera`, `EyeIris`, `Garment { id, slot, texture_file, nearest, color_srgb }`) with canonical names (`skin`, `<slot>/<id>`, `mouth`, `eye/sclera`, `eye/iris`, `garment/<id>`).
- `joint_ids`: skin joint names in joint index order.
- `optional_joint_ids`: subset of `joint_ids` marked `"optional": true` in `bone-map.json` (e.g. `mixamorig:LeftEye`, `mixamorig:RightEye`), so engines binding standard 22-joint clip packs do not warn on optional joints that stay at rest.
- `morph_target_names`: expression morph target names when facial expressions are included.

Non-fatal issues encountered during `ParahumanBundle::load` or `ParahumanBundle::assemble` (unexpected schema strings, missing named optional files or face/garment textures, unfound recipe wardrobe pieces) are returned on `bundle.warnings` / `assembled.warnings` rather than refusing trusted content.

## Wardrobe Fitting (`wardrobe`)

- **Rigid by default + open slots (`attach`)**: Specialized fitters handle `boots`, `pauldrons`, `bracers`, `belt`, `helmet`, `hair`, `beard`, and `eyewear`; every other slot (`hat`, `neck`, `pack`, `satchel`, `bandolier`, or any product-defined lowercase slug) mounts via the declarative `bone-box` fitter driven by `WardrobeAttachSpec` (merged over built-in presets in `default_slot_attach_preset`, falling back to `chest` box `[-0.14, -0.14, -0.14]..[0.14, 0.14, 0.14]`). Logical bone names (`head`, `neck`, `chest`/`spine2`, `spine`/`spine1`, `hips`, `shoulder.L`/`.R`, `upperarm.L`/`.R`, `forearm.L`/`.R`, `hand.L`/`.R`, `thigh.L`/`.R`, `shin.L`/`.R`, `foot.L`/`.R`) and exact Mixamo joint IDs resolve directly onto the Mixamo-22 rig, and `mirror: true` emits paired Left/Right parts on mirrored joints.
- **`eyewear` (face-landmark fitter):** Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::measureEyewearLandmarks` + `buildFittedEyewearGeoms` and `workers/py/wardrobe/fit_wardrobe.py`. Centers the front-rim vertical midpoint (front 25% of Z vertices) on `eye_anchor_rest().y` (`eye_mid.y`), seats the front bridge `+5 mm * skull_scale` ahead of the eye-level nasion (`|y - eye_mid.y| <= 6 mm`, `|x - eye_mid.x| < 11 mm`), spans `2 * temple_half_x * 1.04` across the bony temples (`p98` clamped to `0.060..=0.098 m`) with isotropic X:Y lens scaling (`sy = sx * (sm[1] / sm[0])`, default `scaleMult = [1, 1, 1]`), extends back to `skull_cz - 0.038 * skull_scale` behind the ears (`rotDeg` applied before `sourceSide == "R"` X-mirror), skins 100% to `mixamorig:Head`, and omits automatically in headless FPS mode.
- **Skull-measured headgear & `hairPolicy`**: `measure_skull_bounds` samples `body.skin` cranial bounds (`crown_y`, `jaw_y`, `head_h`, `skull_scale = head_h / 0.226`, `skull_cx/half_x/back_z/front_z/half_z`, `skull_origin`) so `hair`, `helmet`, and any `head`-anchored `bone-box` slot (`hat`, `eyewear`) stay seated on the scalp across varying `body.proportions` and `frame.headSize` (`0.84..=1.18`, smoothly scaled around the top-of-neck pivot ring in `morph::evaluate_morph`). Cross-slot `attach.hides_slots` suppresses named slots, and headwear `HairPolicy` (`hide` default for `helmet`, `tuck-crown` default for `hat`, `keep` otherwise) either suppresses `hair`, leaves it unmodified, or applies `apply_hat_crown_tuck` to radially compress and slightly drop hair vertices above `skull_origin.y + tuck_crown_y_m * skull_scale` while preserving ear/neck hair untouched.
- **`boots`**: Height/width/length scaled, outward toe yaw (`8.8°`), ankle + cuff rings aligned to sampled leg skin, cuff flare, foot-to-shin ankle blend, and body skin culled below `boot_height - 0.025 * hs`.
- **`bracers`**: Oriented along sampled forearm skin centerline with `radialClearanceM` clearance; outputs `BracerFitInfo` and `tuck_inside_bracers()` for long-sleeve garments.
- **`belt`**: Anchors vertically at the morphed body's natural waist (`measure_natural_waist_y`, matching Asset Studio `pattern-garments.ts::detectBodyLandmarks` + `wardrobe-patterns.ts::buildPatternBelt`, falling back to `hips.y` on synthetic figures) with slender vertical half-height `BELT_TARGET_HALF_H_FRAC * height` (`0.013 * 1.24 * H`). Samples `BodyRest.waist_surface` (falling back to `body.skin`, then a joint box) inside `[center_y + BELT_SAMPLE_Y_LO_M * hs, center_y + BELT_SAMPLE_Y_HI_M * hs]` (`BELT_SAMPLE_Y_LO_M = -0.025`, `BELT_SAMPLE_Y_HI_M = 0.025`) at `BELT_SAMPLE_PERCENTILE_LO = 0.03` to `BELT_SAMPLE_PERCENTILE_HI = 0.97` with zero extra outward margin (the belt piece's `scaleMult` supplies strap thickness). After fitting, `ensure_belt_clears_skin` guarantees the inner leather wall clears bare skin by at least `BELT_INNER_MIN_SKIN_CLEARANCE_M = 0.012` (`12 mm * hs`) along X/Z without ribcage-corner inflation, and `measure_fitted_belt_ring` measures side (`inner_rx`) and front/back (`inner_rz`) inner walls minus `BELT_INNER_CLEARANCE_M = 0.0015`. `tuck_garment_waist_under_belt` then cinches cloth `top` to `(inner_rx, inner_rz)` (`BELT_CINCH_TOP_PAD_BELOW_M = 0.014`, `BELT_CINCH_TOP_PAD_ABOVE_M = 0.020`) and cloth `bottom` inward by `BELT_CINCH_BOTTOM_INSET_M = 0.006` (`6 mm * hs`) over a wider ease band (`BELT_CINCH_BOTTOM_PAD_BELOW_M = 0.032`, `BELT_CINCH_BOTTOM_PAD_ABOVE_M = 0.036`), followed by `ensure_garment_waist_clears_skin` (`7 mm` / `3.5 mm` bare torso clearance) so cinched waist folds never dip inside bare skin while leaving rigid `armor`/`cloak` shells untouched.
- **`hair` / `beard` tinting**: Neutral-silver sculpted hairpieces (`fit.tintable == true` on `slot == "hair"`) replace `baseColorFactor` RGB with linear `style.hairColor` (`tint_srgb`), matching `beard` tinting (`facialHairColor` / `style.beardColor` / `style.hairColor`).
- **`beard`**: Ported from Asset Studio `packages/editors/src/parahuman-wardrobe.ts::mountWardrobeOnHuman` (`jawHalfW = eyeX * 2.28`) and `packages/parahuman/src/kernel/expressions.ts::attachBeardExpressions`. Skins to `mixamorig:Head`, replaces `baseColorFactor` RGB with linear `tint_srgb` when `fit.tintable` is true, and transfers `mouth_open`, `mouth_oh`, `mouth_smile`, `mouth_frown` morph target deltas so 3D beards move naturally during portrait speech.
- **GLB piece reader**: Reads triangle-list primitives (`mode == 4`), applies recursive glTF node world transforms (`matrix` or `T*R*S` along parent chains, flipping winding on negative-determinant transforms), decodes `u8`/`u16`/`u32` index accessors, and extracts each piece's first material factors and embedded base-color image bytes with its declared glTF `mimeType`.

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
