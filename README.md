# kraft

Fast, pure-[Dunder](https://github.com/Mik-pe/dunder) 2.8.0 3D rigid body physics engine — *kraft* (Swedish for *force*) — built on [`prick`](https://github.com/ugla-ai/prick) explicit SIMD linear algebra.

- **100% pure Dunder 2.8.0** — zero C/C++ shims, single runtime dependency on `prick` (`capabilities = ["unsafe"]`).
- **Right-handed Y-up coordinates** — meters / kilograms / seconds, contact normal `A -> B`, Hamilton `[x, y, z, w]` quaternions.
- **Modern architecture**:
  - **SoA `BodyStore` (`src/body.ddr`)**: flat contiguous arrays, O(1) generational `BodyId` free-list, exact capsule/box/sphere/convex inertia + parallel-axis theorem, closed-form world-space Cayley gyroscopic step for axially symmetric bodies (implicit midpoint for asymmetric), direct-write world inertia (rank-1 fast path, skips isotropic spheres/cubes), and packed 4-wide vertical NEON SIMD integration (`1 / (1 + dt * damping)`, zero helper `bl` calls).
  - **Dual-Tree 32B BVH + 16-Bin SAH QBVH4 + 4-Wide NEON SAP `Broadphase` (`src/broadphase.ddr`)**: separate `static_tree` + `dynamic_tree` (4 nodes per 128B Apple M5 cache line), 16-bin SAH binary build collapsed into 4-wide NEON **QBVH4** static tree (`128B` exact, invalidated on static edit), persistent-order 4-wide NEON SoA **Sweep-and-Prune** (`compute_pairs_sap_soa4`, dynamic X/Y/Z axis switch, `+1e30` sentinels, BVH fallback for `>2048` leaves), fat AABBs with displacement prediction, SAH insertion, AVL rotations, fast upward expand-only refit + periodic spatial-median `optimize()`, zero-alloc pair generation skipping static-vs-static & sleeping-vs-sleeping, and `RayIter` (128-deep stack) + raw traversal accessors.
  - **Analytic Narrowphase (`src/narrowphase.ddr`)**: all 9 analytic pairs (Sphere/Box/Capsule/Plane) with full 15-axis SAT + face bias + edge guard + 16B ping-pong Sutherland-Hodgman 4-point clipping, raw-SIMD quat reads with branchless identity skip, direct-write `*_to` helpers, slab/KKT exits in `collide_capsule_box`, zero-sqrt bounding-sphere early rejects, array-free `collide_box_plane` streaming, micro-drift-stable `feature_id`s, zero heap allocations per pair, and symmetric `flip()` dispatch.
  - **General Convex & Queries (`src/convex.ddr`)**: `ConvexHullStore` (incremental 3D Quickhull, exact signed-tetrahedron mass/COM/inertia), zero-alloc GJK + EPA with core+margin decomposition, Hearn-Baker shifted-origin precision raycasts (`raycast_shape` + zero-`sret` `raycast_{sphere,box,capsule}_t` leaf helpers), and inlined Conservative Advancement `sphere_cast_shape`.
  - **4-Wide NEON Graph-Colored TGS Soft Constraint Solver (`src/solver.ddr`)**: Erin Catto / Box2D v3–inspired warm-started soft contact solver with hard relax pass + separate restitution pass, split open-addressed `ManifoldCache` (`keys` 16B + `entries` 64B + multi-point pool) with direct-slot hint (`last_slots`) + `feature_id` + `local_a`/`local_b` spatial proximity fallback, **fused `prepare_contacts_warm`** (single cache lookup per manifold directly into SoA4 lanes), **4-wide vertical NEON `ContactIso4` / `Box4` / `Aniso4`** graph-colored kernels split into 1-pt vs multi-pt color buckets (`bl = 0` inside all hot passes), iterative union-find `IslandBuilder` for island-level sleeping, and `Distance`/`BallSocket`/`Hinge` joints (limits + motors + NGS position solve).
  - **Unified `PhysicsWorld` (`src/world.ddr`)**: generational bodies/colliders/joints, infinite planes kept outside the BVH, compound collider mass accumulation, collision filtering & sensors, hoisted raw-pointer `emit_manifolds_fast` & `emit_plane_manifolds_fast` loops (inline sphere-sphere & sphere-plane plus conservative box/capsule plane rejects), **4-wide NEON QBVH4 closest-hit raycast** reusing `RayIter.stack_node` (zero per-ray `memzero`) with tagged-leaf LIFO dispatch (zero out-of-line leaf helper calls), deterministic replay, and zero per-step heap allocations in steady state.

## Usage & Verification

Run formatting and all 58 unit + end-to-end tests (requires Dunder 2.8.0+ and sibling `../prick`):

```sh
dunder fmt --check
dunder test --all
```

Reproduce the apples-to-apples single-threaded rival benchmarks on macOS arm64 (see [bench/SPEC.md](bench/SPEC.md)):

```sh
python3 bench/rivals/run_rivals.py --build
python3 bench/dunder/run_dunder.py
python3 bench/compare.py bench/dunder/results_dunder.json
```

## Benchmarks (Apple M5, Single-Threaded)

All engines run strictly **single-threaded**, `dt = 1/60s`, `gravity = (0, -9.81, 0)`, `allow_sleep = false`, deterministic `xorshift32` seeds `0x4B524101..0x4B524108`, identical shapes/materials, and anti-DCE checksums.

### Rival Versions & Flags
- **`kraft`** (`dunder 2.8.0`, `arm64-macos`, `substeps=1, velocity_iters=8, relax_iters=2, warm_start=true, hertz=30, zeta=10`)
- **`rapier3d`** (`0.36.1`, Rust ST default features, `-C target-cpu=native`, fat LTO)
- **`jolt`** (`v5.7.0`, C++17 `-O3 -mcpu=native`, 1-thread job system, 10 vel / 2 pos steps)
- **`bullet3`** (`3.25`, C++17 `-O3 -mcpu=native`, ST `btDbvtBroadphase`, 10 iters)

### Speed Comparison (`median ms/step`; `> 1.00x` means `kraft` is faster)

```text
scene                      kraft    steps/s   vs rapier3d       vs jolt    vs bullet3     chk
---------------------------------------------------------------------------------------------
free_fall_10k            0.927ms     1078.7         1.58x         2.04x         4.66x      OK
broadphase_10k           0.682ms     1467.3         2.04x         2.79x         6.38x  FINITE
sphere_pit_500           0.268ms     3724.5         1.00x         1.77x         1.64x  FINITE
sphere_pile_1000         0.468ms     2138.6         1.24x         1.99x         2.32x  FINITE
box_stack_15             0.013ms    79138.3         0.51x         0.55x         1.38x      OK
box_stacks_10x10         0.068ms    14716.0         0.50x         0.68x         1.83x  FINITE
mixed_bouncing_500       0.453ms     2206.3         0.79x         1.04x         1.69x  FINITE
raycast_10k_1k           0.971ms     1030.2         1.40x         1.67x         2.63x      OK
---------------------------------------------------------------------------------------------
GEOMEAN speedup                                     1.01x         1.38x         2.45x
Wins (>=1.00x)                                      5/8           6/8           8/8
```

### Stability & Accuracy Highlights
- **Zero NaN/Inf**, **0 escapes** (`sphere_pit_500`, `mixed_bouncing_500`), **0 below-ground** (`sphere_pile_1000`), bit-exact deterministic replay across all 8 scenes.
- **`free_fall_10k`**: `mean_y = 237.8722 m` (Jolt `237.8727`, Bullet `237.8726`), `max_quat_norm_err = 1.800e-7`.
- **`box_stack_15`**: **`INTACT`**, `top_y = 14.3623`, **`drift = 0.1196 m`**, **`tilt = 0.666°`**, `rms_v = 0.0029` (`3.6x` tighter drift & `3.6x` tighter tilt than Jolt `0.4249 m / 2.415°`, which topples `NO`; `16.3x` tighter drift & `10.3x` tighter tilt than Bullet `1.9470 m / 6.853°`, `NO`).
- **`box_stacks_10x10`**: **`10/10` intact**, `min_top_y = 9.4224`, **`drift = 0.0022 m`**, **`tilt = 0.020°`**, **`rms_v = 0.0069`** (`34.4x` tighter drift & `29.6x` tighter tilt than Jolt `0.0757 m / 0.591°`; `96.7x` tighter drift & `27.2x` tighter tilt than Bullet `0.2128 m / 0.544°`).
- **`raycast_10k_1k`**: **`97.1 ns/ray` (`10.30M rays/s`, #1 overall)** and **`601` hits, `toi_sum = 20376.7324`** (`f64` oracle: `601` / `20376.7323` — tighter than both Rapier `20376.7284` and Jolt `20376.7250`).

*Honest notes*: At its default configuration (`velocity_iters=8, relax_iters=2`, 10 sweeps/step vs Rapier's 6), `kraft` beats **Rapier3D 0.36.1 (`1.01x` geomean, `5/8` wins)**, **Jolt v5.7.0 (`1.38x` geomean, `6/8` wins)**, and **Bullet3 3.25 (`2.45x` geomean, `8/8` sweep)** on single-threaded Apple M5, while keeping `box_stack_15` intact (unlike Jolt and Bullet3) and `box_stacks_10x10` `10/10` intact with sub-centimeter drift. Remaining per-scene gaps on box stacking and `mixed_bouncing_500` vs Rapier3D (`0.50x–0.79x`) come from narrowphase `collide_box_box` + 10-sweep vs 6-sweep solver work and Dunder 2.8.0 codegen limits (no `fminnm`/`fmaxnm` mapping for scalar `.min/.max`, stack spills in register-heavy loops, and no `ld3`/`ld4`/`faddp` NEON intrinsics).

## License

[MIT](LICENSE)
