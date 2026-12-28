// JoltPhysics v5.7.0 benchmark runner for kraft SPEC.md (v1).
// Default: single-threaded (JobSystemThreadPool with 0 worker threads -> 1 thread total).
// Optional: --threads N (N >= 2 runs as separate labeled "jolt_mt" variant).

#include "bench_common.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

JPH_SUPPRESS_WARNINGS

using namespace JPH;
using namespace kraft_bench;

static void TraceImpl(const char * /*inFMT*/, ...) {}

namespace Layers {
    static constexpr ObjectLayer NON_MOVING = 0;
    static constexpr ObjectLayer MOVING = 1;
    static constexpr ObjectLayer NUM_LAYERS = 2;
}

class ObjectLayerPairFilterImpl : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer inObject1, ObjectLayer inObject2) const override {
        if (inObject1 == Layers::NON_MOVING) return inObject2 == Layers::MOVING;
        return true;
    }
};

namespace BroadPhaseLayers {
    static constexpr BroadPhaseLayer NON_MOVING(0);
    static constexpr BroadPhaseLayer MOVING(1);
    static constexpr uint NUM_LAYERS(2);
}

class BPLayerInterfaceImpl final : public BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        mObjectToBroadPhase[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        mObjectToBroadPhase[Layers::MOVING] = BroadPhaseLayers::MOVING;
    }
    uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer inLayer) const override {
        return mObjectToBroadPhase[inLayer];
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char *GetBroadPhaseLayerName(BroadPhaseLayer inLayer) const override {
        return inLayer == BroadPhaseLayers::NON_MOVING ? "NON_MOVING" : "MOVING";
    }
#endif
private:
    BroadPhaseLayer mObjectToBroadPhase[Layers::NUM_LAYERS];
};

class ObjectVsBroadPhaseLayerFilterImpl : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer inLayer1, BroadPhaseLayer inLayer2) const override {
        if (inLayer1 == Layers::NON_MOVING) return inLayer2 == BroadPhaseLayers::MOVING;
        return true;
    }
};

struct JoltWorld {
    BPLayerInterfaceImpl bp_iface;
    ObjectVsBroadPhaseLayerFilterImpl obj_vs_bp;
    ObjectLayerPairFilterImpl obj_vs_obj;
    PhysicsSystem sys;
    TempAllocatorImpl temp_alloc;
    std::vector<BodyID> dyn_ids;

    JoltWorld(uint max_bodies, uint max_pairs, uint max_contacts, Vec3Arg gravity)
        : temp_alloc(64 * 1024 * 1024) {
        sys.Init(max_bodies, 0, max_pairs, max_contacts, bp_iface, obj_vs_bp, obj_vs_obj);
        PhysicsSettings ps = sys.GetPhysicsSettings();
        ps.mAllowSleeping = false;
        ps.mNumVelocitySteps = 10;
        ps.mNumPositionSteps = 2;
        sys.SetPhysicsSettings(ps);
        sys.SetGravity(gravity);
    }

    void add_static_box(Vec3f c, Vec3f he, float friction, float restitution) {
        BoxShapeSettings ss(Vec3(he.x, he.y, he.z));
        ss.SetEmbedded();
        ShapeRefC shape = ss.Create().Get();
        BodyCreationSettings bcs(shape, RVec3(c.x, c.y, c.z), Quat::sIdentity(), EMotionType::Static, Layers::NON_MOVING);
        bcs.mFriction = friction;
        bcs.mRestitution = restitution;
        bcs.mAllowSleeping = false;
        sys.GetBodyInterfaceNoLock().CreateAndAddBody(bcs, EActivation::DontActivate);
    }

    void add_arena(float friction, float restitution) {
        add_static_box({0.0f, -0.5f, 0.0f}, {8.0f, 0.5f, 8.0f}, friction, restitution);
        add_static_box({8.5f, 5.0f, 0.0f}, {0.5f, 5.0f, 8.0f}, friction, restitution);
        add_static_box({-8.5f, 5.0f, 0.0f}, {0.5f, 5.0f, 8.0f}, friction, restitution);
        add_static_box({0.0f, 5.0f, 8.5f}, {8.0f, 5.0f, 0.5f}, friction, restitution);
        add_static_box({0.0f, 5.0f, -8.5f}, {8.0f, 5.0f, 0.5f}, friction, restitution);
    }

    void add_dynamic(
        ShapeRefC shape,
        Vec3f pos,
        Quatf rot,
        Vec3f lin_vel,
        Vec3f ang_vel,
        float friction,
        float restitution,
        float lin_damp = 0.0f,
        float ang_damp = 0.0f
    ) {
        BodyCreationSettings bcs(
            shape,
            RVec3(pos.x, pos.y, pos.z),
            Quat(rot.x, rot.y, rot.z, rot.w),
            EMotionType::Dynamic,
            Layers::MOVING
        );
        bcs.mLinearVelocity = Vec3(lin_vel.x, lin_vel.y, lin_vel.z);
        bcs.mAngularVelocity = Vec3(ang_vel.x, ang_vel.y, ang_vel.z);
        bcs.mFriction = friction;
        bcs.mRestitution = restitution;
        bcs.mLinearDamping = lin_damp;
        bcs.mAngularDamping = ang_damp;
        bcs.mAllowSleeping = false;
        BodyID id = sys.GetBodyInterfaceNoLock().CreateAndAddBody(bcs, EActivation::Activate);
        dyn_ids.push_back(id);
    }

    void read_states(std::vector<BodyState> &out) const {
        const BodyInterface &bi = sys.GetBodyInterfaceNoLock();
        out.resize(dyn_ids.size());
        for (size_t i = 0; i < dyn_ids.size(); ++i) {
            RVec3 p = bi.GetPosition(dyn_ids[i]);
            Quat q = bi.GetRotation(dyn_ids[i]);
            Vec3 lv = bi.GetLinearVelocity(dyn_ids[i]);
            Vec3 av = bi.GetAngularVelocity(dyn_ids[i]);
            out[i] = {
                {static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ())},
                {q.GetX(), q.GetY(), q.GetZ(), q.GetW()},
                {lv.GetX(), lv.GetY(), lv.GetZ()},
                {av.GetX(), av.GetY(), av.GetZ()}
            };
        }
    }
};

static ShapeRefC make_sphere(float r) {
    SphereShapeSettings ss(r);
    ss.mDensity = 1.0f;
    ss.SetEmbedded();
    return ss.Create().Get();
}

static ShapeRefC make_box(float hx, float hy, float hz) {
    BoxShapeSettings ss(Vec3(hx, hy, hz));
    ss.mDensity = 1.0f;
    ss.SetEmbedded();
    return ss.Create().Get();
}

static ShapeRefC make_capsule(float hh, float r) {
    CapsuleShapeSettings ss(hh, r);
    ss.mDensity = 1.0f;
    ss.SetEmbedded();
    return ss.Create().Get();
}

static void populate_scene(JoltWorld &w, int kind) {
    if (kind == 1) {
        Rng rng(0x4B524101u);
        ShapeRefC s = make_sphere(0.5f);
        for (int i = 0; i < 10000; ++i) {
            int ix = i % 25;
            int iy = (i / 25) % 20;
            int iz = i / 500;
            Vec3f pos = {(ix - 12.0f) * 6.0f, 200.0f + iy * 6.0f, (iz - 10.0f) * 6.0f};
            Vec3f lv = rng.gen_vec3(-1.0f, 1.0f);
            Vec3f av = rng.gen_vec3(-3.0f, 3.0f);
            Quatf q = rng.gen_unit_quat();
            w.add_dynamic(s, pos, q, lv, av, 0.5f, 0.0f, 0.05f, 0.05f);
        }
    } else if (kind == 2) {
        Rng rng(0x4B524102u);
        ShapeRefC s = make_sphere(0.5f);
        for (int i = 0; i < 10000; ++i) {
            Vec3f pos = rng.gen_vec3(-250.0f, 250.0f);
            Vec3f lv = rng.gen_vec3(-5.0f, 5.0f);
            w.add_dynamic(s, pos, {0, 0, 0, 1}, lv, {0, 0, 0}, 0.5f, 0.0f);
        }
    } else if (kind == 3) {
        Rng rng(0x4B524103u);
        w.add_arena(0.4f, 0.2f);
        ShapeRefC s = make_sphere(0.5f);
        for (int i = 0; i < 500; ++i) {
            int ix = i % 10;
            int iz = (i / 10) % 10;
            int iy = i / 100;
            Vec3f j = rng.gen_vec3(-0.08f, 0.08f);
            Vec3f pos = {(ix - 4.5f) * 1.25f + j.x, 1.5f + iy * 1.25f + j.y, (iz - 4.5f) * 1.25f + j.z};
            Vec3f lv = rng.gen_vec3(-0.5f, 0.5f);
            w.add_dynamic(s, pos, {0, 0, 0, 1}, lv, {0, 0, 0}, 0.4f, 0.2f);
        }
    } else if (kind == 4) {
        Rng rng(0x4B524104u);
        w.add_static_box({0.0f, -0.5f, 0.0f}, {50.0f, 0.5f, 50.0f}, 0.5f, 0.1f);
        ShapeRefC s = make_sphere(0.5f);
        for (int i = 0; i < 1000; ++i) {
            int ix = i % 10;
            int iz = (i / 10) % 10;
            int iy = i / 100;
            Vec3f j = rng.gen_vec3(-0.04f, 0.04f);
            Vec3f pos = {(ix - 4.5f) * 1.15f + j.x, 1.0f + iy * 1.15f + j.y, (iz - 4.5f) * 1.15f + j.z};
            w.add_dynamic(s, pos, {0, 0, 0, 1}, {0, 0, 0}, {0, 0, 0}, 0.5f, 0.1f);
        }
    } else if (kind == 5) {
        w.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f}, 0.6f, 0.0f);
        ShapeRefC b = make_box(0.5f, 0.5f, 0.5f);
        for (int i = 0; i < 15; ++i) {
            w.add_dynamic(b, {0.0f, 0.5f + i * 1.0f, 0.0f}, {0, 0, 0, 1}, {0, 0, 0}, {0, 0, 0}, 0.6f, 0.0f);
        }
    } else if (kind == 6) {
        w.add_static_box({0.0f, -0.5f, 0.0f}, {50.0f, 0.5f, 50.0f}, 0.6f, 0.0f);
        ShapeRefC b = make_box(0.5f, 0.5f, 0.5f);
        for (int s = 0; s < 10; ++s) {
            int sx = s % 5;
            int sz = s / 5;
            float bx = (sx - 2.0f) * 5.0f;
            float bz = (sz - 0.5f) * 5.0f;
            for (int k = 0; k < 10; ++k) {
                w.add_dynamic(b, {bx, 0.5f + k * 1.0f, bz}, {0, 0, 0, 1}, {0, 0, 0}, {0, 0, 0}, 0.6f, 0.0f);
            }
        }
    } else if (kind == 7) {
        Rng rng(0x4B524107u);
        w.add_arena(0.4f, 0.35f);
        ShapeRefC s = make_sphere(0.4f);
        ShapeRefC b = make_box(0.35f, 0.35f, 0.35f);
        ShapeRefC c = make_capsule(0.35f, 0.25f);
        for (int i = 0; i < 500; ++i) {
            int ix = i % 10;
            int iz = (i / 10) % 10;
            int iy = i / 100;
            Vec3f j = rng.gen_vec3(-0.05f, 0.05f);
            Vec3f pos = {(ix - 4.5f) * 1.45f + j.x, 1.5f + iy * 1.60f + j.y, (iz - 4.5f) * 1.45f + j.z};
            Quatf q = rng.gen_unit_quat();
            Vec3f lv = rng.gen_vec3(-1.5f, 1.5f);
            Vec3f av = rng.gen_vec3(-2.0f, 2.0f);
            ShapeRefC sh = (i % 3 == 0) ? s : ((i % 3 == 1) ? b : c);
            w.add_dynamic(sh, pos, q, lv, av, 0.4f, 0.35f);
        }
    }
    w.sys.OptimizeBroadPhase();
}

static WorkloadResult run_sim_scene(
    JobSystemThreadPool &job_system,
    const char *name,
    int kind,
    int dyn_n,
    int stat_n,
    int steps,
    int timed_samples,
    uint max_bodies,
    uint max_pairs,
    uint max_contacts
) {
    Vec3 grav = (kind == 2) ? Vec3::sZero() : Vec3(0.0f, kGravityY, 0.0f);
    std::vector<BodyState> states;
    std::vector<double> ms_samples;
    ms_samples.reserve(timed_samples);

    WorkloadResult res;
    res.name = name;
    res.steps = steps;
    res.dynamic_bodies = dyn_n;
    res.static_bodies = stat_n;

    // 1 warmup + timed_samples
    for (int iter = -1; iter < timed_samples; ++iter) {
        JoltWorld w(max_bodies, max_pairs, max_contacts, grav);
        populate_scene(w, kind);

        uint64_t t0 = now_ns();
        for (int s = 0; s < steps; ++s) {
            w.sys.Update(kDt, 1, &w.temp_alloc, &job_system);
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

    JoltWorld w(2048, 4096, 1024, Vec3::sZero());
    Rng rng(0x4B524108u);
    for (int i = 0; i < kNumShapes; ++i) {
        Vec3f pos = rng.gen_vec3(-40.0f, 40.0f);
        Quatf q = rng.gen_unit_quat();
        ShapeRefC sh;
        int m = i % 3;
        if (m == 0) {
            float r = rng.next_f32_range(0.4f, 1.2f);
            sh = make_sphere(r);
        } else if (m == 1) {
            float hx = rng.next_f32_range(0.3f, 1.0f);
            float hy = rng.next_f32_range(0.3f, 1.0f);
            float hz = rng.next_f32_range(0.3f, 1.0f);
            sh = make_box(hx, hy, hz);
        } else {
            float r = rng.next_f32_range(0.2f, 0.5f);
            float hh = rng.next_f32_range(0.3f, 0.8f);
            sh = make_capsule(hh, r);
        }
        BodyCreationSettings bcs(
            sh,
            RVec3(pos.x, pos.y, pos.z),
            Quat(q.x, q.y, q.z, q.w),
            EMotionType::Static,
            Layers::NON_MOVING
        );
        w.sys.GetBodyInterfaceNoLock().CreateAndAddBody(bcs, EActivation::DontActivate);
    }
    w.sys.OptimizeBroadPhase();

    std::vector<RRayCast> rays;
    rays.reserve(kNumRays);
    for (int i = 0; i < kNumRays; ++i) {
        Vec3f o = rng.gen_vec3(-60.0f, 60.0f);
        Vec3f d = normalize3(rng.gen_vec3_nonzero(-1.0f, 1.0f));
        rays.emplace_back(RVec3(o.x, o.y, o.z), Vec3(d.x * kMaxToi, d.y * kMaxToi, d.z * kMaxToi));
    }

    const NarrowPhaseQuery &npq = w.sys.GetNarrowPhaseQueryNoLock();
    auto run_batch = [&](int &hits_out, double &toi_out) {
        int hits = 0;
        double toi_sum = 0.0;
        for (int i = 0; i < kNumRays; ++i) {
            RayCastResult hit;
            if (npq.CastRay(rays[i], hit)) {
                hits++;
                toi_sum += static_cast<double>(hit.mFraction * kMaxToi);
            }
        }
        hits_out = hits;
        toi_out = toi_sum;
    };

    int hits = 0;
    double toi_sum = 0.0;
    // 3 warmups
    for (int i = 0; i < 3; ++i) {
        run_batch(hits, toi_sum);
        do_not_optimize(toi_sum);
        do_not_optimize_u64(static_cast<uint64_t>(hits));
    }

    // Calibrate inner_reps so each sample >= 5 ms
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

int main(int argc, char **argv) {
    int total_threads = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            total_threads = std::max(1, std::atoi(argv[++i]));
        }
    }
    int worker_threads = std::max(0, total_threads - 1);

    RegisterDefaultAllocator();
    Trace = TraceImpl;
    Factory::sInstance = new Factory();
    RegisterTypes();

    JobSystemThreadPool job_system(cMaxPhysicsJobs, cMaxPhysicsBarriers, worker_threads);

    std::vector<WorkloadResult> results;
    results.push_back(run_sim_scene(job_system, "free_fall_10k",      1, 10000, 0, 120, 5, 16384, 32768, 16384));
    results.push_back(run_sim_scene(job_system, "broadphase_10k",     2, 10000, 0,  60, 5, 16384, 32768, 16384));
    results.push_back(run_sim_scene(job_system, "sphere_pit_500",     3,   500, 5, 240, 5,  1024, 32768, 32768));
    results.push_back(run_sim_scene(job_system, "sphere_pile_1000",   4,  1000, 1, 240, 5,  2048, 65536, 65536));
    results.push_back(run_sim_scene(job_system, "box_stack_15",       5,    15, 1, 360, 7,   256,  1024,  2048));
    results.push_back(run_sim_scene(job_system, "box_stacks_10x10",   6,   100, 1, 300, 7,   512,  4096,  8192));
    results.push_back(run_sim_scene(job_system, "mixed_bouncing_500", 7,   500, 5, 240, 5,  1024, 32768, 32768));
    results.push_back(run_raycast_scene());

    std::string lib_name = (total_threads == 1) ? "jolt" : ("jolt_" + std::to_string(total_threads) + "t");
    std::string solver_cfg = "{\"solver\":\"Jolt TGS-like SI\",\"velocity_steps\":10,\"position_steps\":2,\"collision_steps\":1,\"default_convex_radius\":0.05,\"allow_sleeping\":false,\"worker_threads\":" + std::to_string(worker_threads) + "}";
    print_json(lib_name, "5.7.0", total_threads, solver_cfg, results);

    UnregisterTypes();
    delete Factory::sInstance;
    Factory::sInstance = nullptr;
    return 0;
}
