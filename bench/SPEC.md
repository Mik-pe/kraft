# kraft Physics Benchmark Specification (v1)

Honest, reproducible, apples-to-apples 3D rigid-body physics benchmark specification for Apple M5 (`arm64-macos`).
Every rival implementation (`rapier3d`, `jolt`, `bullet3`, plus any optional multi-threaded variant reported separately) and `kraft`'s own Dunder runner (`bench/dunder/`) MUST follow this exact specification so initial states, timesteps, material properties, timing methodology, checksums, and stability metrics are directly comparable.

## 1. Global Conventions

- **Scalar type**: IEEE-754 `f32` for all simulation state and math.
- **Coordinate system**: Right-handed, `+Y` up, meters / kilograms / seconds.
- **Quaternion layout**: `[x, y, z, w]` (vector part `xyz`, scalar part `w`).
- **Fixed timestep**: `dt = 1.0 / 60.0` (`f32`, `0.01666666753590107`).
- **Substeps**: `1` external step call per simulated frame (no caller-side substepping loop).
- **Gravity**: `(0.0, -9.81, 0.0)` m/s² (except `broadphase_10k` which uses `(0.0, 0.0, 0.0)`).
- **Sleeping**: **DISABLED** (`allow_sleep = false`) across all 8 core benchmarks so every engine performs full per-step integration, broadphase, narrowphase, and constraint solving on every frame (and so `box_stack_15` stability is tested dynamically for the full 6.0 s without freezing early).
- **Threading**: **Single-threaded** is the headline apples-to-apples baseline (matching single-threaded `kraft`). Any multi-threaded run (e.g. `jolt_mt`, `rapier3d_mt`) MUST be tagged `"threads": N` (`N > 1`) in `results.json` and kept separate from single-threaded geomean comparisons.
- **Solver iterations**: Target equivalent of `velocity_iters = 8`, warm-starting enabled. Because modern engines parameterize solvers differently (e.g. Rapier3D TGS-soft uses `num_solver_iterations` + `num_internal_pgs_iterations`, Jolt uses `numVelocitySteps` + `numPositionSteps`, Bullet3 uses `m_numIterations`), every rival documents its exact `solver_config` object inside `results.json` and runs a standard, non-handicapped configuration capable of keeping `box_stack_15` upright and stable.
- **Material properties**: Dynamic and static bodies in homogeneous scenes use identical `friction` and `restitution` so combine-rule differences (average vs geometric mean vs min) disappear identically.
- **Capsule axis & dimensions**: Aligned along local `+Y` axis. Parameterized by `(radius, half_height)` where `half_height` is the half-length of the **cylindrical segment** (total end-to-end height = `2.0 * half_height + 2.0 * radius`).
  - Rapier3D: `ColliderBuilder::capsule_y(half_height, radius)`
  - Jolt: `CapsuleShape(half_height, radius)`
  - Bullet3: `btCapsuleShape(radius, 2.0 * half_height)`
- **Box dimensions**: Parameterized by `half_extents = (hx, hy, hz)` (full dimensions `(2*hx, 2*hy, 2*hz)`).
- **Density**: `1.0` kg/m³ for all dynamic shapes (unit `1×1×1` box has exact mass `1.0` kg). Static arena bodies have infinite mass (`0.0` inv mass).

## 2. Deterministic PRNG

Matches `prick/bench/rivals/SPEC.md` bit-for-bit using wrapping 32-bit unsigned arithmetic:

```text
state: u32   (non-zero)

next_u32() -> u32:
    x = state
    x ^= (x << 13)   // wrapping u32
    x ^= (x >> 17)   // logical shift right
    x ^= (x << 5)    // wrapping u32
    state = x
    return x

next_f32_01() -> f32:
    u = next_u32() >> 8                      // exact 24-bit int in [0, 2^24 - 1]
    return f32(u) * (1.0f32 / 16777216.0f32) // exact multiply by 2^-24 -> [0, 1)

next_f32_range(lo: f32, hi: f32) -> f32:
    return lo + (hi - lo) * next_f32_01()
```

### Shared Generators (exact draw order)

- `gen_vec3(lo, hi)`: draws `x`, `y`, `z` via `next_f32_range(lo, hi)`.
- `gen_vec3_nonzero(lo, hi)`: `v = gen_vec3(lo, hi)`; if `v.x*v.x + v.y*v.y + v.z*v.z < 0.01f32`, set `v.x += 1.0f32`.
- `gen_unit_quat()` (Shoemake uniform SO(3), `PI = 3.14159265358979323846f32`):
  - `u1 = next_f32_01()`
  - `u2 = next_f32_range(0.0, 2.0 * PI)`
  - `u3 = next_f32_range(0.0, 2.0 * PI)`
  - `r1 = sqrt(1.0 - u1)`, `r2 = sqrt(u1)`
  - `(x, y, z, w) = (r1 * sin(u2), r1 * cos(u2), r2 * sin(u3), r2 * cos(u3))`

## 3. Benchmark Scenes (8 total)

Each scene initializes its own fresh PRNG with seed `0x4B524100 + id` (`"KRA\x00" + id`, 1-indexed `id = 1..8`).
Every dynamic body starts with `quat = (0,0,0,1)`, `lin_vel = (0,0,0)`, `ang_vel = (0,0,0)`, `linear_damping = 0.0`, `angular_damping = 0.0` unless explicitly overridden below.

### 1. `free_fall_10k`
- **Seed**: `0x4B524101` | **Bodies**: `10,000` dynamic, `0` static | **Steps**: `120` (2.0 s)
- **Gravity**: `(0, -9.81, 0)` | **Material**: `density=1.0`, `friction=0.5`, `restitution=0.0`
- **Damping**: `linear_damping = 0.05`, `angular_damping = 0.05`
- **Shape**: Sphere `radius = 0.5`
- **Placement (`i = 0..10000`)**:
  - `ix = i % 25`, `iy = (i / 25) % 20`, `iz = i / 500`
  - `pos = ((ix - 12.0) * 6.0, 200.0 + iy * 6.0, (iz - 10.0) * 6.0)`
  - `lin_vel = gen_vec3(-1.0, 1.0)`
  - `ang_vel = gen_vec3(-3.0, 3.0)`
  - `quat = gen_unit_quat()`
- **Note**: Spacing `6.0` m guarantees zero collisions across all 120 steps (max relative drift `< 4.0` m, diameter `1.0` m). Stresses pure integration + damping + quaternion rotation + AABB/inertia update.
- **Extra checks**: `mean_y`, `max_quat_norm_err` (`max_i | ||q_i|| - 1 |`).

### 2. `broadphase_10k`
- **Seed**: `0x4B524102` | **Bodies**: `10,000` dynamic, `0` static | **Steps**: `60` (1.0 s)
- **Gravity**: `(0, 0, 0)` | **Material**: `density=1.0`, `friction=0.5`, `restitution=0.0`
- **Shape**: Sphere `radius = 0.5`
- **Placement (`i = 0..10000`)**:
  - `pos = gen_vec3(-250.0, 250.0)`
  - `lin_vel = gen_vec3(-5.0, 5.0)`
- **Note**: `500³` m³ sparse volume yields near-zero actual narrowphase contacts; stresses broadphase update, refit/rebalance, and pair-culling throughput.

### 3. `sphere_pit_500`
- **Seed**: `0x4B524103` | **Bodies**: `500` dynamic, `5` static arena boxes | **Steps**: `240` (4.0 s)
- **Gravity**: `(0, -9.81, 0)` | **Material**: `density=1.0`, `friction=0.4`, `restitution=0.2` (both static and dynamic)
- **Static arena** (5 axis-aligned boxes, inner volume `[-8, +8] × [0, +10] × [-8, +8]`):
  - Floor: center `(0, -0.5, 0)`, half-extents `(8.0, 0.5, 8.0)`
  - Wall `+X`: center `(8.5, 5.0, 0.0)`, half-extents `(0.5, 5.0, 8.0)`
  - Wall `-X`: center `(-8.5, 5.0, 0.0)`, half-extents `(0.5, 5.0, 8.0)`
  - Wall `+Z`: center `(0.0, 5.0, 8.5)`, half-extents `(8.0, 5.0, 0.5)`
  - Wall `-Z`: center `(0.0, 5.0, -8.5)`, half-extents `(8.0, 5.0, 0.5)`
- **Dynamic spheres (`i = 0..500`)**: `radius = 0.5`, `10 × 5 × 10` grid (`ix = i % 10`, `iz = (i / 10) % 10`, `iy = i / 100`):
  - `base = ((ix - 4.5) * 1.25, 1.5 + iy * 1.25, (iz - 4.5) * 1.25)`
  - `jitter = gen_vec3(-0.08, 0.08)` → `pos = base + jitter`
  - `lin_vel = gen_vec3(-0.5, 0.5)`
- **Escape condition**: `|x| > 8.5 || |z| > 8.5 || y < -0.5`.

### 4. `sphere_pile_1000`
- **Seed**: `0x4B524104` | **Bodies**: `1,000` dynamic, `1` static ground box | **Steps**: `240` (4.0 s)
- **Gravity**: `(0, -9.81, 0)` | **Material**: `density=1.0`, `friction=0.5`, `restitution=0.1` (both static and dynamic)
- **Static ground box**: center `(0, -0.5, 0)`, half-extents `(50.0, 0.5, 50.0)` (top face at `y = 0.0`).
- **Dynamic spheres (`i = 0..1000`)**: `radius = 0.5`, `10 × 10 × 10` grid (`ix = i % 10`, `iz = (i / 10) % 10`, `iy = i / 100`):
  - `base = ((ix - 4.5) * 1.15, 1.0 + iy * 1.15, (iz - 4.5) * 1.15)`
  - `jitter = gen_vec3(-0.04, 0.04)` → `pos = base + jitter`
- **Below-ground condition**: `y < -0.1` (center well below surface for `r = 0.5`).

### 5. `box_stack_15`
- **Seed**: `0x4B524105` | **Bodies**: `15` dynamic unit boxes, `1` static ground box | **Steps**: `360` (6.0 s)
- **Gravity**: `(0, -9.81, 0)` | **Material**: `density=1.0`, `friction=0.6`, `restitution=0.0` (both static and dynamic)
- **Static ground box**: center `(0, -0.5, 0)`, half-extents `(20.0, 0.5, 20.0)`.
- **Dynamic boxes (`i = 0..15`)**: `half_extents = (0.5, 0.5, 0.5)`:
  - `pos = (0.0, 0.5 + i * 1.0, 0.0)` (bottom of box 0 at `y = 0.0`; ideal top box `14` center at `y = 14.5`).
- **Stability metrics (required)**:
  - `stack_top_y`: final `y` of box `14`
  - `stack_top_y_err`: `stack_top_y - 14.5`
  - `stack_max_horiz_drift`: `max_i sqrt(x_i² + z_i²)`
  - `stack_max_tilt_deg`: `max_i acos(clamp(1 - 2*(qx_i² + qz_i²), -1, 1)) * 180 / PI`
  - `stack_intact`: `true` iff `stack_top_y >= 14.0 && stack_max_horiz_drift < 0.25 && stack_max_tilt_deg < 5.0 && nan_count == 0`

### 6. `box_stacks_10x10`
- **Seed**: `0x4B524106` | **Bodies**: `100` dynamic unit boxes, `1` static ground box | **Steps**: `300` (5.0 s)
- **Gravity**: `(0, -9.81, 0)` | **Material**: `density=1.0`, `friction=0.6`, `restitution=0.0` (both static and dynamic)
- **Static ground box**: center `(0, -0.5, 0)`, half-extents `(50.0, 0.5, 50.0)`.
- **Dynamic boxes (`s = 0..10`, `k = 0..10`, body index `i = s * 10 + k`)**: `half_extents = (0.5, 0.5, 0.5)`:
  - `sx = s % 5`, `sz = s / 5`
  - `base_x = (sx - 2.0) * 5.0`, `base_z = (sz - 0.5) * 5.0`
  - `pos = (base_x, 0.5 + k * 1.0, base_z)` (ideal top box `k = 9` center at `y = 9.5`).
- **Stability metrics (required)**:
  - `stacks_intact_count`: count of stacks (`0..10`) where top box `y >= 9.0`, max horiz drift from `(base_x, base_z)` `< 0.25`, max tilt `< 5.0°`, and all 10 boxes finite.
  - `min_top_y`, `stack_max_horiz_drift`, `stack_max_tilt_deg`.

### 7. `mixed_bouncing_500`
- **Seed**: `0x4B524107` | **Bodies**: `500` dynamic mixed shapes, `5` static arena boxes | **Steps**: `240` (4.0 s)
- **Gravity**: `(0, -9.81, 0)` | **Material**: `density=1.0`, `friction=0.4`, `restitution=0.35` (both static and dynamic)
- **Static arena**: exact same 5-box enclosed pit as `sphere_pit_500`.
- **Dynamic bodies (`i = 0..500`)**: `10 × 5 × 10` grid (`ix = i % 10`, `iz = (i / 10) % 10`, `iy = i / 100`):
  - Shape by `i % 3`:
    - `0`: Sphere, `radius = 0.4`
    - `1`: Box, `half_extents = (0.35, 0.35, 0.35)`
    - `2`: Capsule (Y-axis), `radius = 0.25`, `half_height = 0.35` (total height `1.2`)
  - `base = ((ix - 4.5) * 1.45, 1.5 + iy * 1.60, (iz - 4.5) * 1.45)`
  - `jitter = gen_vec3(-0.05, 0.05)` → `pos = base + jitter`
  - `quat = gen_unit_quat()`
  - `lin_vel = gen_vec3(-1.5, 1.5)`
  - `ang_vel = gen_vec3(-2.0, 2.0)`
- **Escape condition**: `|x| > 8.5 || |z| > 8.5 || y < -0.5`.

### 8. `raycast_10k_1k`
- **Seed**: `0x4B524108` | **Static shapes**: `1,000` | **Queries**: `10,000` rays (`max_toi = 150.0`)
- **Scene construction (exact draw order, built once before timing; `step` is NOT called during timed region)**:
  - For `i = 0..1000`:
    - `pos = gen_vec3(-40.0, 40.0)`
    - `quat = gen_unit_quat()`
    - Shape by `i % 3`:
      - `0`: Sphere, `r = next_f32_range(0.4, 1.2)`
      - `1`: Box, `hx = next_f32_range(0.3, 1.0)`, `hy = next_f32_range(0.3, 1.0)`, `hz = next_f32_range(0.3, 1.0)`
      - `2`: Capsule (Y-axis), `r = next_f32_range(0.2, 0.5)`, `hh = next_f32_range(0.3, 0.8)`
  - After all 1,000 shapes, generate `10,000` rays (`r = 0..10000`):
    - `origin = gen_vec3(-60.0, 60.0)`
    - `d = gen_vec3_nonzero(-1.0, 1.0)` → `dir = d / sqrt(dot(d, d))`
    - `max_toi = 150.0`
- **Query**: closest-hit raycast returning `t in [0.0, 150.0]` against the static scene using the engine's spatial acceleration structure (BVH / broadphase query). Note: if an engine requires one update/optimize pass after bulk insertion before raycasting (e.g. Jolt `OptimizeBroadPhase()` or Rapier `QueryPipeline::update()`), run that **once** during scene setup outside the timed loop.
- **Metrics**: `median_ms_per_step` holds median ms for the full 10,000-ray batch; `ns_per_query` (`= median_ms * 1e6 / 10000`) and `steps_per_sec` (`batches/sec`) / `queries_per_sec` are reported alongside.
- **Parity metrics**: `hit_count` (int), `toi_sum` (`f64` sum of hit `t`), `checksum = toi_sum`, `abs_sum = toi_sum`.

## 4. Timing & Anti-DCE Protocol

- **Clock**: `clock_gettime(CLOCK_MONOTONIC_RAW)` (C++) and `std::time::Instant` (Rust).
- **Warmup**:
  - For simulation scenes (`#1`–`#7`): `1` full untimed scene run (fresh world rebuilt + stepped for full `steps` count) before timed samples.
  - For `raycast_10k_1k` (`#8`): `3` full untimed 10k-ray passes before timing.
- **Timed samples**:
  - Simulation scenes (`#1`–`#7`): `5` timed full-scene runs (each run rebuilds a fresh deterministic world **outside** the timer, then times ONLY the `steps` loop of `world.step(dt)` calls!). For very short scenes (`box_stack_15`), repeat full scene runs (`runs_per_sample`) so each sample lasts `>= 5 ms` if needed, or take `9` samples for `box_stack_15` and `box_stacks_10x10` — concretely:
    - `free_fall_10k`, `broadphase_10k`, `sphere_pit_500`, `sphere_pile_1000`, `mixed_bouncing_500`: `5` timed samples (1 full run per sample).
    - `box_stack_15`, `box_stacks_10x10`: `7` timed samples (each sample runs 1 full fresh scene from step 0 to `steps` — setup excluded from timer).
    - `raycast_10k_1k`: `11` timed samples (each sample runs enough back-to-back 10k-ray passes so each sample lasts `>= 5 ms`).
- **Per-step timing**: `sample_ms_per_step = sample_elapsed_ms / steps`. Report:
  - `median_ms_per_step`, `min_ms_per_step`, `p95_ms_per_step` (`sorted[int(0.95 * (n - 1))]`)
  - `steps_per_sec = 1000.0 / median_ms_per_step`
  - For `raycast_10k_1k`: also `median_us_per_ray = median_ms_per_step * 1000.0 / 10000.0` (where `steps = 1` batch of 10k rays).
- **Anti-DCE**:
  - After every timed run, read all body positions/orientations/velocities (or accumulate ray hits & `toi_sum`) to compute checksums and stability metrics, and pass summary through an opaque sink (`std::hint::black_box` / `asm volatile("" : : "r"(...) : "memory")`).
  - Scene construction and post-run checksum/stability reduction are **outside** the timed region.

## 5. Checksums, Stability Metrics & JSON Schema

Every scene entry in `results.json` under `libraries.<engine>.workloads.<scene>` MUST provide:

```json
{
  "steps": 240,
  "dynamic_bodies": 500,
  "static_bodies": 5,
  "samples": 5,
  "median_ms_per_step": 0.42,
  "min_ms_per_step": 0.40,
  "p95_ms_per_step": 0.45,
  "steps_per_sec": 2380.95,
  "checksum": 1234.56,
  "abs_sum": 5678.90,
  "nan_count": 0,
  "max_speed": 12.34,
  "mean_y": 2.15,
  "min_y": 0.49,
  "max_y": 5.80,
  "final_rms_speed": 0.12
}
```

Additional scene-specific fields:
- `free_fall_10k`: `max_quat_norm_err`
- `sphere_pit_500`, `mixed_bouncing_500`: `escaped_count`
- `sphere_pile_1000`: `below_ground_count`
- `box_stack_15`: `stack_top_y`, `stack_top_y_err`, `stack_max_horiz_drift`, `stack_max_tilt_deg`, `stack_intact`
- `box_stacks_10x10`: `stacks_intact_count`, `min_top_y`, `stack_max_horiz_drift`, `stack_max_tilt_deg`
- `raycast_10k_1k`: `queries_per_batch` (`10000`), `hit_count`, `toi_sum`, `median_ns_per_query`, `queries_per_sec`

`checksum` for simulation scenes (`#1`–`#7`): `f64` sum of `px + py + pz` over all dynamic bodies in index order `i = 0..N-1`; `abs_sum`: `f64` sum of `|px| + |py| + |pz|`.
For `raycast_10k_1k`: `checksum = abs_sum = toi_sum` (`f64`).

### Verification Gates
- **Zero NaN/Inf**: `nan_count == 0` and finite `checksum`, `abs_sum`, `max_speed` required for every engine and scene.
- **`free_fall_10k` analytic match**: `mean_y` matches across engines to within `0.25` m (exact damping order `(v + g*dt)/(1 + c*dt)` vs `v/(1 + c*dt) + g*dt` shifts `mean_y` by ~`0.106` m over 2.0 s: e.g. Jolt/Bullet3 `237.8727` vs Rapier3D `237.9788`).
- **`raycast_10k_1k` parity**: `hit_count` within `<= 0.5%` (or exact) and `toi_sum` relative error `<= 1e-3` vs `jolt`/`rapier3d` reference. (Note: `bullet3` 3.25 defaults to approximate `btSubsimplexConvexCast` rather than analytic shape raycasts, causing ~`0.3%` hit count / ~`3%` `toi_sum` variance against `jolt` and `rapier3d`, which agree to `601/601` hits and `1.5e-7` relative `toi_sum`.)
- **Stacking & containment**: Because different solvers diverge chaotically after many collisions in `sphere_pit_500`, `sphere_pile_1000`, and `mixed_bouncing_500`, checksums on those scenes are checked for finiteness, containment (`escaped_count == 0`), and plausible `mean_y` — NOT bit-exact position equality across engines. For `kraft` self-determinism across runs, `checksum` MUST match bit-for-bit!
