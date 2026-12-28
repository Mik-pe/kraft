// Rapier3D 0.36.1 benchmark runner for kraft SPEC.md (v1).
// Strictly single-threaded (default features, no `parallel` / rayon feature).

use rapier3d::prelude::*;
use std::hint::black_box;
use std::time::Instant;

const PI: f32 = 3.14159265358979323846;
const DT: f32 = 1.0 / 60.0;
const GRAVITY_Y: f32 = -9.81;

struct Rng {
    state: u32,
}

impl Rng {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x.wrapping_shl(13);
        x ^= x.wrapping_shr(17);
        x ^= x.wrapping_shl(5);
        self.state = x;
        x
    }
    fn next_f32_01(&mut self) -> f32 {
        let u = self.next_u32() >> 8;
        (u as f32) * (1.0 / 16777216.0)
    }
    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32_01()
    }
    fn gen_vec3(&mut self, lo: f32, hi: f32) -> Vector {
        let x = self.next_f32_range(lo, hi);
        let y = self.next_f32_range(lo, hi);
        let z = self.next_f32_range(lo, hi);
        Vector::new(x, y, z)
    }
    fn gen_vec3_nonzero(&mut self, lo: f32, hi: f32) -> Vector {
        let mut v = self.gen_vec3(lo, hi);
        if v.x * v.x + v.y * v.y + v.z * v.z < 0.01 {
            v.x += 1.0;
        }
        v
    }
    fn gen_unit_quat(&mut self) -> Rotation {
        let u1 = self.next_f32_01();
        let u2 = self.next_f32_range(0.0, 2.0 * PI);
        let u3 = self.next_f32_range(0.0, 2.0 * PI);
        let r1 = (1.0 - u1).sqrt();
        let r2 = u1.sqrt();
        Rotation::from_xyzw(r1 * u2.sin(), r1 * u2.cos(), r2 * u3.sin(), r2 * u3.cos())
    }
}

struct BodyState {
    pos: [f32; 3],
    rot: [f32; 4],
    lin_vel: [f32; 3],
    ang_vel: [f32; 3],
}

struct WorkloadResult {
    name: &'static str,
    steps: usize,
    dynamic_bodies: usize,
    static_bodies: usize,
    samples: usize,
    median_ms_per_step: f64,
    min_ms_per_step: f64,
    p95_ms_per_step: f64,
    steps_per_sec: f64,
    checksum: f64,
    abs_sum: f64,
    nan_count: usize,
    max_speed: f64,
    mean_y: f64,
    min_y: f64,
    max_y: f64,
    final_rms_speed: f64,
    max_quat_norm_err: Option<f64>,
    escaped_count: Option<usize>,
    below_ground_count: Option<usize>,
    stack15: Option<(f64, f64, f64, f64, bool)>,
    stacks10: Option<(usize, f64, f64, f64)>,
    raycast: Option<(usize, usize, f64, f64, f64)>,
}

fn tilt_deg(q: [f32; 4]) -> f64 {
    let mut up_y = 1.0 - 2.0 * ((q[0] as f64) * (q[0] as f64) + (q[2] as f64) * (q[2] as f64));
    up_y = up_y.clamp(-1.0, 1.0);
    up_y.acos() * (180.0 / PI as f64)
}

fn fin3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}
fn fin4(q: [f32; 4]) -> bool {
    q[0].is_finite() && q[1].is_finite() && q[2].is_finite() && q[3].is_finite()
}

fn compute_metrics(r: &mut WorkloadResult, states: &[BodyState], kind: usize) {
    let mut checksum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    let mut max_speed = 0.0f64;
    let mut sum_v2 = 0.0f64;
    let mut nan_count = 0usize;
    let mut finite_n = 0usize;
    let mut max_q_err = 0.0f64;
    let mut escaped = 0usize;
    let mut below = 0usize;

    for b in states {
        if !fin3(b.pos) || !fin4(b.rot) || !fin3(b.lin_vel) || !fin3(b.ang_vel) {
            nan_count += 1;
            continue;
        }
        finite_n += 1;
        checksum += b.pos[0] as f64 + b.pos[1] as f64 + b.pos[2] as f64;
        abs_sum += (b.pos[0] as f64).abs() + (b.pos[1] as f64).abs() + (b.pos[2] as f64).abs();
        sum_y += b.pos[1] as f64;
        min_y = min_y.min(b.pos[1] as f64);
        max_y = max_y.max(b.pos[1] as f64);
        let v2 = (b.lin_vel[0] as f64).powi(2)
            + (b.lin_vel[1] as f64).powi(2)
            + (b.lin_vel[2] as f64).powi(2);
        max_speed = max_speed.max(v2.sqrt());
        sum_v2 += v2;

        if kind == 1 {
            let qn = ((b.rot[0] as f64).powi(2)
                + (b.rot[1] as f64).powi(2)
                + (b.rot[2] as f64).powi(2)
                + (b.rot[3] as f64).powi(2))
            .sqrt();
            max_q_err = max_q_err.max((qn - 1.0).abs());
        } else if kind == 3 || kind == 7 {
            if b.pos[0].abs() > 8.5 || b.pos[2].abs() > 8.5 || b.pos[1] < -0.5 {
                escaped += 1;
            }
        } else if kind == 4 && b.pos[1] < -0.1 {
            below += 1;
        }
    }

    r.checksum = checksum;
    r.abs_sum = abs_sum;
    r.nan_count = nan_count;
    r.max_speed = max_speed;
    r.mean_y = if finite_n > 0 { sum_y / finite_n as f64 } else { 0.0 };
    r.min_y = if finite_n > 0 { min_y } else { 0.0 };
    r.max_y = if finite_n > 0 { max_y } else { 0.0 };
    r.final_rms_speed = if finite_n > 0 { (sum_v2 / finite_n as f64).sqrt() } else { 0.0 };

    if kind == 1 {
        r.max_quat_norm_err = Some(max_q_err);
    } else if kind == 3 || kind == 7 {
        r.escaped_count = Some(escaped);
    } else if kind == 4 {
        r.below_ground_count = Some(below);
    } else if kind == 5 && states.len() == 15 {
        let top_y = states[14].pos[1] as f64;
        let mut max_drift = 0.0f64;
        let mut max_tilt = 0.0f64;
        for b in states {
            if !fin3(b.pos) || !fin4(b.rot) {
                continue;
            }
            max_drift = max_drift.max((b.pos[0] as f64).hypot(b.pos[2] as f64));
            max_tilt = max_tilt.max(tilt_deg(b.rot));
        }
        let intact = nan_count == 0 && top_y >= 14.0 && max_drift < 0.25 && max_tilt < 5.0;
        r.stack15 = Some((top_y, top_y - 14.5, max_drift, max_tilt, intact));
    } else if kind == 6 && states.len() == 100 {
        let mut intact = 0usize;
        let mut min_top = f64::MAX;
        let mut global_drift = 0.0f64;
        let mut global_tilt = 0.0f64;
        for s in 0..10 {
            let sx = s % 5;
            let sz = s / 5;
            let bx = (sx as f64 - 2.0) * 5.0;
            let bz = (sz as f64 - 0.5) * 5.0;
            let mut ok = true;
            let mut sm_drift = 0.0f64;
            let mut sm_tilt = 0.0f64;
            for k in 0..10 {
                let b = &states[s * 10 + k];
                if !fin3(b.pos) || !fin4(b.rot) {
                    ok = false;
                    continue;
                }
                sm_drift = sm_drift.max((b.pos[0] as f64 - bx).hypot(b.pos[2] as f64 - bz));
                sm_tilt = sm_tilt.max(tilt_deg(b.rot));
            }
            global_drift = global_drift.max(sm_drift);
            global_tilt = global_tilt.max(sm_tilt);
            let top_y = states[s * 10 + 9].pos[1] as f64;
            if top_y.is_finite() {
                min_top = min_top.min(top_y);
            }
            if ok && top_y.is_finite() && top_y >= 9.0 && sm_drift < 0.25 && sm_tilt < 5.0 {
                intact += 1;
            }
        }
        r.stacks10 = Some((
            intact,
            if min_top < 1e29 { min_top } else { 0.0 },
            global_drift,
            global_tilt,
        ));
    }
}

fn finalize_timing(r: &mut WorkloadResult, samples: &mut [f64]) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len();
    r.samples = n;
    r.min_ms_per_step = samples[0];
    r.median_ms_per_step = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    let p95_idx = (0.95 * (n - 1) as f64) as usize;
    r.p95_ms_per_step = samples[p95_idx];
    r.steps_per_sec = if r.median_ms_per_step > 0.0 {
        1000.0 / r.median_ms_per_step
    } else {
        0.0
    };
}

struct RapierWorld {
    bodies: RigidBodySet,
    colliders: ColliderSet,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    pipeline: PhysicsPipeline,
    params: IntegrationParameters,
    gravity: Vector,
    dyn_handles: Vec<RigidBodyHandle>,
}

impl RapierWorld {
    fn new(gravity: Vector) -> Self {
        let mut params = IntegrationParameters::default();
        params.dt = DT;
        Self {
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            pipeline: PhysicsPipeline::new(),
            params,
            gravity,
            dyn_handles: Vec::new(),
        }
    }

    fn add_static_box(&mut self, c: Vector, he: Vector, friction: f32, restitution: f32) {
        let rb = RigidBodyBuilder::fixed().translation(c).build();
        let h = self.bodies.insert(rb);
        let co = ColliderBuilder::cuboid(he.x, he.y, he.z)
            .friction(friction)
            .restitution(restitution)
            .build();
        self.colliders.insert_with_parent(co, h, &mut self.bodies);
    }

    fn add_arena(&mut self, friction: f32, restitution: f32) {
        self.add_static_box(Vector::new(0.0, -0.5, 0.0), Vector::new(8.0, 0.5, 8.0), friction, restitution);
        self.add_static_box(Vector::new(8.5, 5.0, 0.0), Vector::new(0.5, 5.0, 8.0), friction, restitution);
        self.add_static_box(Vector::new(-8.5, 5.0, 0.0), Vector::new(0.5, 5.0, 8.0), friction, restitution);
        self.add_static_box(Vector::new(0.0, 5.0, 8.5), Vector::new(8.0, 5.0, 0.5), friction, restitution);
        self.add_static_box(Vector::new(0.0, 5.0, -8.5), Vector::new(8.0, 5.0, 0.5), friction, restitution);
    }

    fn add_dynamic(
        &mut self,
        co: Collider,
        pos: Vector,
        rot: Rotation,
        lin_vel: Vector,
        ang_vel: Vector,
        lin_damp: f32,
        ang_damp: f32,
    ) {
        let rb = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(pos, rot))
            .linvel(lin_vel)
            .angvel(ang_vel)
            .linear_damping(lin_damp)
            .angular_damping(ang_damp)
            .can_sleep(false)
            .build();
        let h = self.bodies.insert(rb);
        self.colliders.insert_with_parent(co, h, &mut self.bodies);
        self.dyn_handles.push(h);
    }

    fn step(&mut self) {
        self.pipeline.step(
            self.gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
    }

    fn read_states(&self, out: &mut Vec<BodyState>) {
        out.clear();
        out.reserve(self.dyn_handles.len());
        for &h in &self.dyn_handles {
            let b = &self.bodies[h];
            let p = b.translation();
            let q = b.rotation();
            let lv = b.linvel();
            let av = b.angvel();
            out.push(BodyState {
                pos: [p.x, p.y, p.z],
                rot: [q.x, q.y, q.z, q.w],
                lin_vel: [lv.x, lv.y, lv.z],
                ang_vel: [av.x, av.y, av.z],
            });
        }
    }
}

fn populate_scene(w: &mut RapierWorld, kind: usize) {
    let id = Rotation::IDENTITY;
    let zero = Vector::ZERO;
    match kind {
        1 => {
            let mut rng = Rng::new(0x4B524101);
            for i in 0..10000usize {
                let ix = (i % 25) as f32;
                let iy = ((i / 25) % 20) as f32;
                let iz = (i / 500) as f32;
                let pos = Vector::new((ix - 12.0) * 6.0, 200.0 + iy * 6.0, (iz - 10.0) * 6.0);
                let lv = rng.gen_vec3(-1.0, 1.0);
                let av = rng.gen_vec3(-3.0, 3.0);
                let q = rng.gen_unit_quat();
                let co = ColliderBuilder::ball(0.5).density(1.0).friction(0.5).restitution(0.0).build();
                w.add_dynamic(co, pos, q, lv, av, 0.05, 0.05);
            }
        }
        2 => {
            let mut rng = Rng::new(0x4B524102);
            for _ in 0..10000usize {
                let pos = rng.gen_vec3(-250.0, 250.0);
                let lv = rng.gen_vec3(-5.0, 5.0);
                let co = ColliderBuilder::ball(0.5).density(1.0).friction(0.5).restitution(0.0).build();
                w.add_dynamic(co, pos, id, lv, zero, 0.0, 0.0);
            }
        }
        3 => {
            let mut rng = Rng::new(0x4B524103);
            w.add_arena(0.4, 0.2);
            for i in 0..500usize {
                let ix = (i % 10) as f32;
                let iz = ((i / 10) % 10) as f32;
                let iy = (i / 100) as f32;
                let j = rng.gen_vec3(-0.08, 0.08);
                let pos = Vector::new((ix - 4.5) * 1.25 + j.x, 1.5 + iy * 1.25 + j.y, (iz - 4.5) * 1.25 + j.z);
                let lv = rng.gen_vec3(-0.5, 0.5);
                let co = ColliderBuilder::ball(0.5).density(1.0).friction(0.4).restitution(0.2).build();
                w.add_dynamic(co, pos, id, lv, zero, 0.0, 0.0);
            }
        }
        4 => {
            let mut rng = Rng::new(0x4B524104);
            w.add_static_box(Vector::new(0.0, -0.5, 0.0), Vector::new(50.0, 0.5, 50.0), 0.5, 0.1);
            for i in 0..1000usize {
                let ix = (i % 10) as f32;
                let iz = ((i / 10) % 10) as f32;
                let iy = (i / 100) as f32;
                let j = rng.gen_vec3(-0.04, 0.04);
                let pos = Vector::new((ix - 4.5) * 1.15 + j.x, 1.0 + iy * 1.15 + j.y, (iz - 4.5) * 1.15 + j.z);
                let co = ColliderBuilder::ball(0.5).density(1.0).friction(0.5).restitution(0.1).build();
                w.add_dynamic(co, pos, id, zero, zero, 0.0, 0.0);
            }
        }
        5 => {
            w.add_static_box(Vector::new(0.0, -0.5, 0.0), Vector::new(20.0, 0.5, 20.0), 0.6, 0.0);
            for i in 0..15usize {
                let co = ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.0).friction(0.6).restitution(0.0).build();
                w.add_dynamic(co, Vector::new(0.0, 0.5 + i as f32, 0.0), id, zero, zero, 0.0, 0.0);
            }
        }
        6 => {
            w.add_static_box(Vector::new(0.0, -0.5, 0.0), Vector::new(50.0, 0.5, 50.0), 0.6, 0.0);
            for s in 0..10usize {
                let sx = (s % 5) as f32;
                let sz = (s / 5) as f32;
                let bx = (sx - 2.0) * 5.0;
                let bz = (sz - 0.5) * 5.0;
                for k in 0..10usize {
                    let co = ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.0).friction(0.6).restitution(0.0).build();
                    w.add_dynamic(co, Vector::new(bx, 0.5 + k as f32, bz), id, zero, zero, 0.0, 0.0);
                }
            }
        }
        7 => {
            let mut rng = Rng::new(0x4B524107);
            w.add_arena(0.4, 0.35);
            for i in 0..500usize {
                let ix = (i % 10) as f32;
                let iz = ((i / 10) % 10) as f32;
                let iy = (i / 100) as f32;
                let j = rng.gen_vec3(-0.05, 0.05);
                let pos = Vector::new((ix - 4.5) * 1.45 + j.x, 1.5 + iy * 1.60 + j.y, (iz - 4.5) * 1.45 + j.z);
                let q = rng.gen_unit_quat();
                let lv = rng.gen_vec3(-1.5, 1.5);
                let av = rng.gen_vec3(-2.0, 2.0);
                let co = match i % 3 {
                    0 => ColliderBuilder::ball(0.4),
                    1 => ColliderBuilder::cuboid(0.35, 0.35, 0.35),
                    _ => ColliderBuilder::capsule_y(0.35, 0.25),
                }
                .density(1.0)
                .friction(0.4)
                .restitution(0.35)
                .build();
                w.add_dynamic(co, pos, q, lv, av, 0.0, 0.0);
            }
        }
        _ => unreachable!(),
    }
}

fn run_sim_scene(
    name: &'static str,
    kind: usize,
    dyn_n: usize,
    stat_n: usize,
    steps: usize,
    timed_samples: usize,
) -> WorkloadResult {
    let grav = if kind == 2 { Vector::ZERO } else { Vector::new(0.0, GRAVITY_Y, 0.0) };
    let mut states = Vec::new();
    let mut samples = Vec::with_capacity(timed_samples);
    let mut res = WorkloadResult {
        name,
        steps,
        dynamic_bodies: dyn_n,
        static_bodies: stat_n,
        samples: 0,
        median_ms_per_step: 0.0,
        min_ms_per_step: 0.0,
        p95_ms_per_step: 0.0,
        steps_per_sec: 0.0,
        checksum: 0.0,
        abs_sum: 0.0,
        nan_count: 0,
        max_speed: 0.0,
        mean_y: 0.0,
        min_y: 0.0,
        max_y: 0.0,
        final_rms_speed: 0.0,
        max_quat_norm_err: None,
        escaped_count: None,
        below_ground_count: None,
        stack15: None,
        stacks10: None,
        raycast: None,
    };

    for iter in -1..(timed_samples as isize) {
        let mut w = RapierWorld::new(grav);
        populate_scene(&mut w, kind);

        let t0 = Instant::now();
        for _ in 0..steps {
            w.step();
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        w.read_states(&mut states);
        compute_metrics(&mut res, &states, kind);
        black_box(res.checksum);

        if iter >= 0 {
            samples.push(elapsed_ms / steps as f64);
        }
    }
    finalize_timing(&mut res, &mut samples);
    res
}

fn run_raycast_scene() -> WorkloadResult {
    const NUM_SHAPES: usize = 1000;
    const NUM_RAYS: usize = 10000;
    const MAX_TOI: f32 = 150.0;

    let mut w = RapierWorld::new(Vector::ZERO);
    let mut rng = Rng::new(0x4B524108);
    let mut modified = Vec::with_capacity(NUM_SHAPES);
    for i in 0..NUM_SHAPES {
        let pos = rng.gen_vec3(-40.0, 40.0);
        let q = rng.gen_unit_quat();
        let co = match i % 3 {
            0 => ColliderBuilder::ball(rng.next_f32_range(0.4, 1.2)),
            1 => {
                let hx = rng.next_f32_range(0.3, 1.0);
                let hy = rng.next_f32_range(0.3, 1.0);
                let hz = rng.next_f32_range(0.3, 1.0);
                ColliderBuilder::cuboid(hx, hy, hz)
            }
            _ => {
                let r = rng.next_f32_range(0.2, 0.5);
                let hh = rng.next_f32_range(0.3, 0.8);
                ColliderBuilder::capsule_y(hh, r)
            }
        }
        .build();
        let rb = RigidBodyBuilder::fixed().pose(Pose::from_parts(pos, q)).build();
        let bh = w.bodies.insert(rb);
        let ch = w.colliders.insert_with_parent(co, bh, &mut w.bodies);
        modified.push(ch);
    }

    let mut bp_events = Vec::new();
    w.broad_phase.update(&w.params, &w.colliders, &w.bodies, &modified, &[], &mut bp_events);
    w.broad_phase.update(&w.params, &w.colliders, &w.bodies, &[], &[], &mut bp_events);

    let mut rays = Vec::with_capacity(NUM_RAYS);
    for _ in 0..NUM_RAYS {
        let o = rng.gen_vec3(-60.0, 60.0);
        let d = rng.gen_vec3_nonzero(-1.0, 1.0);
        let inv = 1.0 / (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
        rays.push(Ray::new(o, Vector::new(d.x * inv, d.y * inv, d.z * inv)));
    }

    let qp = w.broad_phase.as_query_pipeline(
        w.narrow_phase.query_dispatcher(),
        &w.bodies,
        &w.colliders,
        QueryFilter::default(),
    );

    let run_batch = || -> (usize, f64) {
        let mut hits = 0usize;
        let mut toi_sum = 0.0f64;
        for ray in &rays {
            if let Some((_, toi)) = qp.cast_ray(ray, MAX_TOI, true) {
                hits += 1;
                toi_sum += toi as f64;
            }
        }
        (hits, toi_sum)
    };

    let mut last_hits = 0usize;
    let mut last_toi = 0.0f64;
    for _ in 0..3 {
        let (h, t) = run_batch();
        last_hits = h;
        last_toi = t;
        black_box((h, t));
    }

    let c0 = Instant::now();
    let _ = run_batch();
    let single_ms = (c0.elapsed().as_secs_f64() * 1000.0).max(0.05);
    let inner_reps = (5.0 / single_ms).ceil().max(1.0) as usize;

    let mut samples = Vec::with_capacity(11);
    for _ in 0..11 {
        let t0 = Instant::now();
        for _ in 0..inner_reps {
            let (h, t) = run_batch();
            last_hits = h;
            last_toi = t;
            black_box((h, t));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        samples.push(elapsed_ms / inner_reps as f64);
    }

    let mut res = WorkloadResult {
        name: "raycast_10k_1k",
        steps: 1,
        dynamic_bodies: 0,
        static_bodies: NUM_SHAPES,
        samples: 0,
        median_ms_per_step: 0.0,
        min_ms_per_step: 0.0,
        p95_ms_per_step: 0.0,
        steps_per_sec: 0.0,
        checksum: last_toi,
        abs_sum: last_toi,
        nan_count: if last_toi.is_finite() { 0 } else { 1 },
        max_speed: 0.0,
        mean_y: 0.0,
        min_y: 0.0,
        max_y: 0.0,
        final_rms_speed: 0.0,
        max_quat_norm_err: None,
        escaped_count: None,
        below_ground_count: None,
        stack15: None,
        stacks10: None,
        raycast: None,
    };
    finalize_timing(&mut res, &mut samples);
    let ns_per_q = (res.median_ms_per_step * 1e6) / NUM_RAYS as f64;
    let q_per_s = if res.median_ms_per_step > 0.0 {
        NUM_RAYS as f64 * 1000.0 / res.median_ms_per_step
    } else {
        0.0
    };
    res.raycast = Some((NUM_RAYS, last_hits, last_toi, ns_per_q, q_per_s));
    res
}

fn main() {
    let p = IntegrationParameters::default();
    let results = vec![
        run_sim_scene("free_fall_10k", 1, 10000, 0, 120, 5),
        run_sim_scene("broadphase_10k", 2, 10000, 0, 60, 5),
        run_sim_scene("sphere_pit_500", 3, 500, 5, 240, 5),
        run_sim_scene("sphere_pile_1000", 4, 1000, 1, 240, 5),
        run_sim_scene("box_stack_15", 5, 15, 1, 360, 7),
        run_sim_scene("box_stacks_10x10", 6, 100, 1, 300, 7),
        run_sim_scene("mixed_bouncing_500", 7, 500, 5, 240, 5),
        run_raycast_scene(),
    ];

    println!("{{");
    println!("  \"libraries\": {{");
    println!("    \"rapier3d\": {{");
    println!("      \"engine_version\": \"0.36.1\",");
    println!("      \"threads\": 1,");
    println!("      \"allow_sleep\": false,");
    println!(
        "      \"solver_config\": {{\"solver\":\"Rapier3D TGS-soft (default)\",\"num_solver_iterations\":{},\"num_internal_pgs_iterations\":{},\"num_internal_stabilization_iterations\":{},\"contact_clustering\":{},\"contact_recycling\":{},\"allow_sleeping\":false,\"parallel\":false}},",
        p.num_solver_iterations,
        p.num_internal_pgs_iterations,
        p.num_internal_stabilization_iterations,
        p.contact_clustering,
        p.contact_recycling
    );
    println!("      \"workloads\": {{");
    for (i, w) in results.iter().enumerate() {
        println!("        \"{}\": {{", w.name);
        println!("          \"steps\": {},", w.steps);
        println!("          \"dynamic_bodies\": {},", w.dynamic_bodies);
        println!("          \"static_bodies\": {},", w.static_bodies);
        println!("          \"samples\": {},", w.samples);
        println!("          \"median_ms_per_step\": {:.6},", w.median_ms_per_step);
        println!("          \"min_ms_per_step\": {:.6},", w.min_ms_per_step);
        println!("          \"p95_ms_per_step\": {:.6},", w.p95_ms_per_step);
        println!("          \"steps_per_sec\": {:.3},", w.steps_per_sec);
        println!("          \"checksum\": {:.9},", w.checksum);
        println!("          \"abs_sum\": {:.9},", w.abs_sum);
        print!("          \"nan_count\": {}", w.nan_count);
        if w.raycast.is_none() {
            print!(",\n          \"max_speed\": {:.6}", w.max_speed);
            print!(",\n          \"mean_y\": {:.6}", w.mean_y);
            print!(",\n          \"min_y\": {:.6}", w.min_y);
            print!(",\n          \"max_y\": {:.6}", w.max_y);
            print!(",\n          \"final_rms_speed\": {:.6}", w.final_rms_speed);
        }
        if let Some(e) = w.max_quat_norm_err {
            print!(",\n          \"max_quat_norm_err\": {:.9e}", e);
        }
        if let Some(e) = w.escaped_count {
            print!(",\n          \"escaped_count\": {}", e);
        }
        if let Some(e) = w.below_ground_count {
            print!(",\n          \"below_ground_count\": {}", e);
        }
        if let Some((top_y, err, drift, tilt, intact)) = w.stack15 {
            print!(",\n          \"stack_top_y\": {:.6}", top_y);
            print!(",\n          \"stack_top_y_err\": {:.6}", err);
            print!(",\n          \"stack_max_horiz_drift\": {:.6}", drift);
            print!(",\n          \"stack_max_tilt_deg\": {:.6}", tilt);
            print!(",\n          \"stack_intact\": {}", if intact { "true" } else { "false" });
        }
        if let Some((intact, min_top, drift, tilt)) = w.stacks10 {
            print!(",\n          \"stacks_intact_count\": {}", intact);
            print!(",\n          \"min_top_y\": {:.6}", min_top);
            print!(",\n          \"stack_max_horiz_drift\": {:.6}", drift);
            print!(",\n          \"stack_max_tilt_deg\": {:.6}", tilt);
        }
        if let Some((qpb, hits, toi_sum, ns_q, q_s)) = w.raycast {
            print!(",\n          \"queries_per_batch\": {}", qpb);
            print!(",\n          \"hit_count\": {}", hits);
            print!(",\n          \"toi_sum\": {:.9}", toi_sum);
            print!(",\n          \"median_ns_per_query\": {:.3}", ns_q);
            print!(",\n          \"queries_per_sec\": {:.3}", q_s);
        }
        let comma = if i + 1 < results.len() { "," } else { "" };
        println!("\n        }}{}", comma);
    }
    println!("      }}");
    println!("    }}");
    println!("  }}");
    println!("}}");
}
