# Parahuman Runtime Contract (`parahuman-data/1`)

This repository implements the runtime consumer side of the `parahuman-data/1` contract exported by `asset-studio` (`studio export-parahuman-data <dir>`).

## Required Bundle Files

- `manifest.json` (`schema: "parahuman-data/1"`): lists every file in the bundle with byte size and SHA-256 checksum.
- `bone-map.json` (`schema: "parahuman-bone-map/1"`): canonical mapping from MPFB2-123 bones to the 22 standard `mixamorig:*` runtime joints (`mixamorig:Hips` through `mixamorig:RightToeBase`) with top-4 weight renormalization and walk-parent-chain roll-up.
- `packs/mesh.aspack`: MPFB2 medium body topology (`13,380` skin verts / `15,794` render verts / `26,756` tris), canonical UVs, anatomical region IDs, eye anchors, and head landmarks.
- `packs/proxy-low.aspack`: male & female ~3k-tri crowd proxy meshes transferred barycentrically from morphed medium skin.
- `packs/skeleton.aspack`: 121-bone MPFB2 rest hierarchy and 8-weight skinning buffers.
- `packs/targets-macro.aspack` & `packs/targets-detail.aspack`: sparse quantized (`i16 * unit`) morph target delta banks.
- `faces/index.json` + PNGs: canonical-UV modular face layers (`eyes`, `brows`, `lips`, `nose`, `complexion`, `irises`).
- `garments/index.json` + PNGs: canonical garment textures (`top`, `bottom`, `cloak`).
- `wardrobe/index.json` + GLB/JSONs: fitted equipment & sculpted hair wigs (`hair`, `boots`, `belt`, `pauldrons`, `bracers`, `helmet`).

## Canonical Portrait Blendshapes (Fixed Order)

1. `blink_L`
2. `blink_R`
3. `mouth_open`
4. `mouth_oh`
5. `mouth_smile`
6. `mouth_frown`
7. `brow_up`
8. `brow_furrow`

Eye gaze rotates `eye.L` and `eye.R` locally within `yaw ∈ [-26°, +26°]`, `pitch ∈ [-16°, +16°]`.
