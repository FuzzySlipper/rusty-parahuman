# rusty-parahuman

Pure-Rust runtime parametric humanoid builder, **Mixamo-22** 4-weight skinning quantizer, **8 canonical glTF 2.0 portrait blendshapes**, canonical-UV skin/face compositor, and deterministic NPC variety generator for [`rusty-engine`](https://github.com/FuzzySlipper/rusty-engine).

Consumes read-only `parahuman-data/1` bundles exported by [`asset-studio`](https://github.com/FuzzySlipper/asset-studio) (`studio export-parahuman-data`). Zero Node, Three.js, Python, or Blender dependencies at runtime.

## Architecture

- **Authoring side (`asset-studio`):** Authors MPFB2 `.aspack` packs, modular canonical-UV face layers (`eyes`, `brows`, `lips`, `nose`, `complexion`, `irises`), canonical garment textures, and sculpted/fitted wardrobe pieces (`hair`, `boots`, `belt`, `pauldrons`, `bracers`, `helmet`). Syncs versioned bundles via `studio export-parahuman-data <dir>`.
- **Runtime side (`rusty-parahuman`):**
  - `crates/parahuman-core`: Pure-Rust runtime library loading `.aspack` v1 containers + catalogs, turning ~1 KB `parahuman/1` character DNA recipes into GPU-ready meshes (`Lod::Low` ~3k tris / `Lod::Medium` ~26k tris), Mixamo-22 4-weight skinning, 8 portrait morph targets (`blink_L`, `blink_R`, `mouth_open`, `mouth_oh`, `mouth_smile`, `mouth_frown`, `brow_up`, `brow_furrow`), composited RGBA8 skin+face textures, fitted wardrobe mounts, and a frame-ticked `PortraitAnimController` (Auto-Blink, Talk/Lip-Sync, Eye-Dart, Moods).
  - `crates/parahuman-cli`: Verification, seeded NPC generator, and assembly benchmark CLI.

## Quickstart

1. Export a `parahuman-data/1` bundle from Asset Studio into `./data`:
   ```bash
   /path/to/asset-studio/bin/studio export-parahuman-data ./data
   ```
2. Verify bundle integrity, run tests, and benchmark assembly:
   ```bash
   cargo test
   cargo run --release -p parahuman-cli -- verify ./data
   cargo run --release -p parahuman-cli -- inspect ./data
   cargo run --release -p parahuman-cli -- gen-npc ./data 42 guard
   cargo run --release -p parahuman-cli -- bench ./data 20
   ```

## Integrating With `rusty-engine`

Add `parahuman-core` as a workspace/git dependency in `rusty-engine`:
1. Load `ParahumanBundle::load(bundle_dir)` once at boot (shared immutable across threads).
2. Store only the ~1 KB `CharacterRecipe` (`parahuman/1` JSON) per player or NPC.
3. Call `bundle.assemble(&recipe, opts)` on a worker thread, caching meshes/textures by `recipe.cache_key()`.
4. Bind `assembled.skinning.joint_ids` (`mixamorig:Hips` … `mixamorig:RightToeBase`) to your existing Mixamo animation clips by joint name, upload `assembled.expressions.targets` as 8 morph targets, and tick `PortraitAnimController` in dialogue portraits.

See [`docs/CONTRACT.md`](docs/CONTRACT.md) for the locked binary `.aspack` v1, `parahuman-bone-map/1`, and `parahuman/1` recipe specifications.

See [Optional microvoxel relief](docs/CONTRACT.md#optional-microvoxel-relief) for the portable bake, GPU data, WGSL material and `export --crunch`.
