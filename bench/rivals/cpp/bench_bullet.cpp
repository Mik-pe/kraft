// Bullet3 3.25 benchmark runner for kraft SPEC.md (v1).
// Strictly single-threaded (btDiscreteDynamicsWorld + btDbvtBroadphase + btSequentialImpulseConstraintSolver).

#include "bench_common.hpp"
#include "btBulletDynamicsCommon.h"

#include <cmath>
#include <vector>

using namespace kraft_bench;

struct BulletWorld {
    btDefaultCollisionConfiguration cfg;
    btCollisionDispatcher dispatcher;
    btDbvtBroadphase broadphase;
    btSequentialImpulseConstraintSolver solver;
    btDiscreteDynamicsWorld world;
    std::vector<btCollisionShape *> shapes;
    std::vector<btMotionState *> motions;
    std::vector<btRigidBody *> all_bodies;
    std::vector<btRigidBody *> dyn_bodies;

    explicit BulletWorld(btVector3 gravity)
        : dispatcher(&cfg), world(&dispatcher, &broadphase, &solver, &cfg) {
        world.setGravity(gravity);
        world.getSolverInfo().m_numIterations = 10;
    }

    ~BulletWorld() {
        for (int i = world.getNumCollisionObjects() - 1; i >= 0; --i) {
            world.removeCollisionObject(world.getCollisionObjectArray()[i]);
        }
        for (auto *b : all_bodies) delete b;
        for (auto *m : motions) delete m;
        for (auto *s : shapes) delete s;
    }

    btCollisionShape *own_shape(btCollisionShape *s) {
        shapes.push_back(s);
        return s;
    }

    void add_static_box(Vec3f c, Vec3f he, float friction, float restitution) {
        auto *sh = own_shape(new btBoxShape(btVector3(he.x, he.y, he.z)));
        btTransform t;
        t.setIdentity();
        t.setOrigin(btVector3(c.x, c.y, c.z));
        auto *ms = new btDefaultMotionState(t);
        motions.push_back(ms);
        btRigidBody::btRigidBodyConstructionInfo ci(0.0f, ms, sh, btVector3(0, 0, 0));
        ci.m_friction = friction;
        ci.m_restitution = restitution;
        auto *b = new btRigidBody(ci);
        b->setActivationState(DISABLE_DEACTIVATION);
        world.addRigidBody(b);
        all_bodies.push_back(b);
    }

    void add_arena(float friction, float restitution) {
        add_static_box({0.0f, -0.5f, 0.0f}, {8.0f, 0.5f, 8.0f}, friction, restitution);
        add_static_box({8.5f, 5.0f, 0.0f}, {0.5f, 5.0f, 8.0f}, friction, restitution);
        add_static_box({-8.5f, 5.0f, 0.0f}, {0.5f, 5.0f, 8.0f}, friction, restitution);
        add_static_box({0.0f, 5.0f, 8.5f}, {8.0f, 5.0f, 0.5f}, friction, restitution);
        add_static_box({0.0f, 5.0f, -8.5f}, {8.0f, 5.0f, 0.5f}, friction, restitution);
    }

    void add_dynamic(
        btCollisionShape *sh,
        float mass,
        Vec3f pos,
        Quatf rot,
        Vec3f lin_vel,
        Vec3f ang_vel,
        float friction,
        float restitution,
        float lin_damp = 0.0f,
        float ang_damp = 0.0f
    ) {
        btVector3 inertia(0, 0, 0);
        sh->calculateLocalInertia(mass, inertia);
        btTransform t;
        t.setOrigin(btVector3(pos.x, pos.y, pos.z));
        t.setRotation(btQuaternion(rot.x, rot.y, rot.z, rot.w));
        auto *ms = new btDefaultMotionState(t);
        motions.push_back(ms);
        btRigidBody::btRigidBodyConstructionInfo ci(mass, ms, sh, inertia);
        ci.m_friction = friction;
        ci.m_restitution = restitution;
        ci.m_linearDamping = lin_damp;
        ci.m_angularDamping = ang_damp;
        auto *b = new btRigidBody(ci);
        b->setLinearVelocity(btVector3(lin_vel.x, lin_vel.y, lin_vel.z));
        b->setAngularVelocity(btVector3(ang_vel.x, ang_vel.y, ang_vel.z));
        b->setActivationState(DISABLE_DEACTIVATION);
        world.addRigidBody(b);
        all_bodies.push_back(b);
        dyn_bodies.push_back(b);
    }

    void read_states(std::vector<BodyState> &out) const {
        out.resize(dyn_bodies.size());
        for (size_t i = 0; i < dyn_bodies.size(); ++i) {
            const btTransform &t = dyn_bodies[i]->getWorldTransform();
            btVector3 p = t.getOrigin();
            btQuaternion q = t.getRotation();
            btVector3 lv = dyn_bodies[i]->getLinearVelocity();
            btVector3 av = dyn_bodies[i]->getAngularVelocity();
            out[i] = {
                {p.x(), p.y(), p.z()},
                {q.x(), q.y(), q.z(), q.w()},
                {lv.x(), lv.y(), lv.z()},
                {av.x(), av.y(), av.z()}
            };
        }
    }
};

static inline float sphere_mass(float r) {
    return (4.0f / 3.0f) * kPi * r * r * r;
}
static inline float box_mass(float hx, float hy, float hz) {
    return 8.0f * hx * hy * hz;
}
static inline float capsule_mass(float hh, float r) {
    return kPi * r * r * (2.0f * hh) + (4.0f / 3.0f) * kPi * r * r * r;
}

static void populate_scene(BulletWorld &w, int kind) {
    if (kind == 1) {
        Rng rng(0x4B524101u);
        btCollisionShape *s = w.own_shape(new btSphereShape(0.5f));
        float m = sphere_mass(0.5f);
        for (int i = 0; i < 10000; ++i) {
            int ix = i % 25;
            int iy = (i / 25) % 20;
            int iz = i / 500;
            Vec3f pos = {(ix - 12.0f) * 6.0f, 200.0f + iy * 6.0f, (iz - 10.0f) * 6.0f};
            Vec3f lv = rng.gen_vec3(-1.0f, 1.0f);
            Vec3f av = rng.gen_vec3(-3.0f, 3.0f);
            Quatf q = rng.gen_unit_quat();
            w.add_dynamic(s, m, pos, q, lv, av, 0.5f, 0.0f, 0.05f, 0.05f);
        }
    } else if (kind == 2) {
        Rng rng(0x4B524102u);
        btCollisionShape *s = w.own_shape(new btSphereShape(0.5f));
        float m = sphere_mass(0.5f);
        for (int i = 0; i < 10000; ++i) {
            Vec3f pos = rng.gen_vec3(-250.0f, 250.0f);
            Vec3f lv = rng.gen_vec3(-5.0f, 5.0f);
            w.add_dynamic(s, m, pos, {0, 0, 0, 1}, lv, {0, 0, 0}, 0.5f, 0.0f);
        }
    } else if (kind == 3) {
        Rng rng(0x4B524103u);
        w.add_arena(0.4f, 0.2f);
        btCollisionShape *s = w.own_shape(new btSphereShape(0.5f));
        float m = sphere_mass(0.5f);
        for (int i = 0; i < 500; ++i) {
            int ix = i % 10;
            int iz = (i / 10) % 10;
            int iy = i / 100;
            Vec3f j = rng.gen_vec3(-0.08f, 0.08f);
            Vec3f pos = {(ix - 4.5f) * 1.25f + j.x, 1.5f + iy * 1.25f + j.y, (iz - 4.5f) * 1.25f + j.z};
            Vec3f lv = rng.gen_vec3(-0.5f, 0.5f);
            w.add_dynamic(s, m, pos, {0, 0, 0, 1}, lv, {0, 0, 0}, 0.4f, 0.2f);
        }
    } else if (kind == 4) {
        Rng rng(0x4B524104u);
        w.add_static_box({0.0f, -0.5f, 0.0f}, {50.0f, 0.5f, 50.0f}, 0.5f, 0.1f);
        btCollisionShape *s = w.own_shape(new btSphereShape(0.5f));
        float m = sphere_mass(0.5f);
        for (int i = 0; i < 1000; ++i) {
            int ix = i % 10;
            int iz = (i / 10) % 10;
            int iy = i / 100;
            Vec3f j = rng.gen_vec3(-0.04f, 0.04f);
            Vec3f pos = {(ix - 4.5f) * 1.15f + j.x, 1.0f + iy * 1.15f + j.y, (iz - 4.5f) * 1.15f + j.z};
            w.add_dynamic(s, m, pos, {0, 0, 0, 1}, {0, 0, 0}, {0, 0, 0}, 0.5f, 0.1f);
        }
    } else if (kind == 5) {
        w.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f}, 0.6f, 0.0f);
        btCollisionShape *b = w.own_shape(new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)));
        float m = box_mass(0.5f, 0.5f, 0.5f);
        for (int i = 0; i < 15; ++i) {
            w.add_dynamic(b, m, {0.0f, 0.5f + i * 1.0f, 0.0f}, {0, 0, 0, 1}, {0, 0, 0}, {0, 0, 0}, 0.6f, 0.0f);
        }
    } else if (kind == 6) {
        w.add_static_box({0.0f, -0.5f, 0.0f}, {50.0f, 0.5f, 50.0f}, 0.6f, 0.0f);
        btCollisionShape *b = w.own_shape(new btBoxShape(btVector3(0.5f, 0.5f, 0.5f)));
        float m = box_mass(0.5f, 0.5f, 0.5f);
        for (int s = 0; s < 10; ++s) {
            int sx = s % 5;
            int sz = s / 5;
            float bx = (sx - 2.0f) * 5.0f;
            float bz = (sz - 0.5f) * 5.0f;
            for (int k = 0; k < 10; ++k) {
                w.add_dynamic(b, m, {bx, 0.5f + k * 1.0f, bz}, {0, 0, 0, 1}, {0, 0, 0}, {0, 0, 0}, 0.6f, 0.0f);
            }
        }
    } else if (kind == 7) {
        Rng rng(0x4B524107u);
        w.add_arena(0.4f, 0.35f);
        btCollisionShape *s = w.own_shape(new btSphereShape(0.4f));
        btCollisionShape *b = w.own_shape(new btBoxShape(btVector3(0.35f, 0.35f, 0.35f)));
        btCollisionShape *c = w.own_shape(new btCapsuleShape(0.25f, 0.70f)); // radius, cyl_height = 2*0.35
        float ms = sphere_mass(0.4f);
        float mb = box_mass(0.35f, 0.35f, 0.35f);
        float mc = capsule_mass(0.35f, 0.25f);
        for (int i = 0; i < 500; ++i) {
            int ix = i % 10;
            int iz = (i / 10) % 10;
            int iy = i / 100;
            Vec3f j = rng.gen_vec3(-0.05f, 0.05f);
            Vec3f pos = {(ix - 4.5f) * 1.45f + j.x, 1.5f + iy * 1.60f + j.y, (iz - 4.5f) * 1.45f + j.z};
            Quatf q = rng.gen_unit_quat();
            Vec3f lv = rng.gen_vec3(-1.5f, 1.5f);
            Vec3f av = rng.gen_vec3(-2.0f, 2.0f);
            int k = i % 3;
            btCollisionShape *sh = (k == 0) ? s : ((k == 1) ? b : c);
            float m = (k == 0) ? ms : ((k == 1) ? mb : mc);
            w.add_dynamic(sh, m, pos, q, lv, av, 0.4f, 0.35f);
        }
    }
}

static WorkloadResult run_sim_scene(
    const char *name,
    int kind,
    int dyn_n,
    int stat_n,
    int steps,
    int timed_samples
) {
    btVector3 grav = (kind == 2) ? btVector3(0, 0, 0) : btVector3(0, kGravityY, 0);
    std::vector<BodyState> states;
    std::vector<double> ms_samples;
    ms_samples.reserve(timed_samples);

    WorkloadResult res;
    res.name = name;
    res.steps = steps;
    res.dynamic_bodies = dyn_n;
    res.static_bodies = stat_n;

    for (int iter = -1; iter < timed_samples; ++iter) {
        BulletWorld w(grav);
        populate_scene(w, kind);

        uint64_t t0 = now_ns();
        for (int s = 0; s < steps; ++s) {
            w.world.stepSimulation(kDt, 1, kDt);
        }
        uint64_t t1 = now_ns();

        w.read_states(states);
        compute_body_metrics(res, states, kind);
        do_not_optimize(res.checksum);

        if (iter >= 0) {
            double elapsed_ms = static_cast<double>(t1 - t0) * 1e-6;
            ms_samples.push_back(elapsed_ms / static_cast<double>(steps));
        }
    }
    finalize_timing(res, ms_samples);
    return res;
}

static WorkloadResult run_raycast_scene() {
    constexpr int kNumShapes = 1000;
    constexpr int kNumRays = 10000;
    constexpr float kMaxToi = 150.0f;

    BulletWorld w(btVector3(0, 0, 0));
    Rng rng(0x4B524108u);
    for (int i = 0; i < kNumShapes; ++i) {
        Vec3f pos = rng.gen_vec3(-40.0f, 40.0f);
        Quatf q = rng.gen_unit_quat();
        btCollisionShape *sh = nullptr;
        int m = i % 3;
        if (m == 0) {
            float r = rng.next_f32_range(0.4f, 1.2f);
            sh = w.own_shape(new btSphereShape(r));
        } else if (m == 1) {
            float hx = rng.next_f32_range(0.3f, 1.0f);
            float hy = rng.next_f32_range(0.3f, 1.0f);
            float hz = rng.next_f32_range(0.3f, 1.0f);
            sh = w.own_shape(new btBoxShape(btVector3(hx, hy, hz)));
        } else {
            float r = rng.next_f32_range(0.2f, 0.5f);
            float hh = rng.next_f32_range(0.3f, 0.8f);
            sh = w.own_shape(new btCapsuleShape(r, 2.0f * hh));
        }
        btTransform t;
        t.setOrigin(btVector3(pos.x, pos.y, pos.z));
        t.setRotation(btQuaternion(q.x, q.y, q.z, q.w));
        auto *ms = new btDefaultMotionState(t);
        w.motions.push_back(ms);
        btRigidBody::btRigidBodyConstructionInfo ci(0.0f, ms, sh, btVector3(0, 0, 0));
        auto *b = new btRigidBody(ci);
        w.world.addRigidBody(b);
        w.all_bodies.push_back(b);
    }
    w.world.updateAabbs();

    struct RayPair { btVector3 from, to; };
    std::vector<RayPair> rays;
    rays.reserve(kNumRays);
    for (int i = 0; i < kNumRays; ++i) {
        Vec3f o = rng.gen_vec3(-60.0f, 60.0f);
        Vec3f d = normalize3(rng.gen_vec3_nonzero(-1.0f, 1.0f));
        btVector3 from(o.x, o.y, o.z);
        btVector3 to = from + btVector3(d.x * kMaxToi, d.y * kMaxToi, d.z * kMaxToi);
        rays.push_back({from, to});
    }

    auto run_batch = [&](int &hits_out, double &toi_out) {
        int hits = 0;
        double toi_sum = 0.0;
        for (int i = 0; i < kNumRays; ++i) {
            btCollisionWorld::ClosestRayResultCallback cb(rays[i].from, rays[i].to);
            w.world.rayTest(rays[i].from, rays[i].to, cb);
            if (cb.hasHit()) {
                hits++;
                toi_sum += static_cast<double>(cb.m_closestHitFraction * kMaxToi);
            }
        }
        hits_out = hits;
        toi_out = toi_sum;
    };

    int hits = 0;
    double toi_sum = 0.0;
    for (int i = 0; i < 3; ++i) {
        run_batch(hits, toi_sum);
        do_not_optimize(toi_sum);
        do_not_optimize_u64(static_cast<uint64_t>(hits));
    }

    uint64_t c0 = now_ns();
    run_batch(hits, toi_sum);
    uint64_t c1 = now_ns();
    double single_ms = std::max(0.05, static_cast<double>(c1 - c0) * 1e-6);
    int inner_reps = std::max(1, static_cast<int>(std::ceil(5.0 / single_ms)));

    std::vector<double> ms_samples;
    for (int s = 0; s < 11; ++s) {
        uint64_t t0 = now_ns();
        for (int r = 0; r < inner_reps; ++r) {
            run_batch(hits, toi_sum);
            do_not_optimize(toi_sum);
            do_not_optimize_u64(static_cast<uint64_t>(hits));
        }
        uint64_t t1 = now_ns();
        ms_samples.push_back((static_cast<double>(t1 - t0) * 1e-6) / static_cast<double>(inner_reps));
    }

    WorkloadResult res;
    res.name = "raycast_10k_1k";
    res.steps = 1;
    res.dynamic_bodies = 0;
    res.static_bodies = kNumShapes;
    res.is_raycast = true;
    res.queries_per_batch = kNumRays;
    res.hit_count = hits;
    res.toi_sum = toi_sum;
    res.checksum = toi_sum;
    res.abs_sum = toi_sum;
    res.nan_count = std::isfinite(toi_sum) ? 0 : 1;
    finalize_timing(res, ms_samples);
    return res;
}

int main() {
    std::vector<WorkloadResult> results;
    results.push_back(run_sim_scene("free_fall_10k",      1, 10000, 0, 120, 5));
    results.push_back(run_sim_scene("broadphase_10k",     2, 10000, 0,  60, 5));
    results.push_back(run_sim_scene("sphere_pit_500",     3,   500, 5, 240, 5));
    results.push_back(run_sim_scene("sphere_pile_1000",   4,  1000, 1, 240, 5));
    results.push_back(run_sim_scene("box_stack_15",       5,    15, 1, 360, 7));
    results.push_back(run_sim_scene("box_stacks_10x10",   6,   100, 1, 300, 7));
    results.push_back(run_sim_scene("mixed_bouncing_500", 7,   500, 5, 240, 5));
    results.push_back(run_raycast_scene());

    print_json(
        "bullet3",
        "3.25",
        1,
        "{\"solver\":\"btSequentialImpulseConstraintSolver\",\"iterations\":10,\"broadphase\":\"btDbvtBroadphase\",\"max_substeps\":1,\"allow_sleeping\":false}",
        results
    );
    return 0;
}
