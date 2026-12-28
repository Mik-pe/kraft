#pragma once
// Shared PRNG, timing, anti-DCE, stats, and JSON emitter for kraft rival physics benchmarks.
// Mirrors bench/SPEC.md bit-for-bit.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <time.h>
#include <vector>

namespace kraft_bench {

static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kDt = 1.0f / 60.0f;
static constexpr float kGravityY = -9.81f;

struct Vec3f {
    float x, y, z;
};

struct Quatf {
    float x, y, z, w;
};

struct Rng {
    uint32_t state;
    explicit Rng(uint32_t seed) : state(seed) {}

    uint32_t next_u32() {
        uint32_t x = state;
        x ^= (x << 13);
        x ^= (x >> 17);
        x ^= (x << 5);
        state = x;
        return x;
    }

    float next_f32_01() {
        uint32_t u = next_u32() >> 8;
        return static_cast<float>(u) * (1.0f / 16777216.0f);
    }

    float next_f32_range(float lo, float hi) {
        return lo + (hi - lo) * next_f32_01();
    }

    Vec3f gen_vec3(float lo, float hi) {
        float x = next_f32_range(lo, hi);
        float y = next_f32_range(lo, hi);
        float z = next_f32_range(lo, hi);
        return {x, y, z};
    }

    Vec3f gen_vec3_nonzero(float lo, float hi) {
        Vec3f v = gen_vec3(lo, hi);
        if (v.x * v.x + v.y * v.y + v.z * v.z < 0.01f) {
            v.x += 1.0f;
        }
        return v;
    }

    Quatf gen_unit_quat() {
        float u1 = next_f32_01();
        float u2 = next_f32_range(0.0f, 2.0f * kPi);
        float u3 = next_f32_range(0.0f, 2.0f * kPi);
        float r1 = std::sqrt(1.0f - u1);
        float r2 = std::sqrt(u1);
        return {r1 * std::sin(u2), r1 * std::cos(u2), r2 * std::sin(u3), r2 * std::cos(u3)};
    }
};

static inline Vec3f normalize3(Vec3f v) {
    float inv = 1.0f / std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return {v.x * inv, v.y * inv, v.z * inv};
}

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

static inline void do_not_optimize(double v) {
    asm volatile("" : : "w"(v) : "memory");
}

static inline void do_not_optimize_u64(uint64_t v) {
    asm volatile("" : : "r"(v) : "memory");
}

struct BodyState {
    Vec3f pos;
    Quatf rot;
    Vec3f lin_vel;
    Vec3f ang_vel;
};

struct WorkloadResult {
    std::string name;
    int steps = 0;
    int dynamic_bodies = 0;
    int static_bodies = 0;
    int samples = 0;
    double median_ms_per_step = 0.0;
    double min_ms_per_step = 0.0;
    double p95_ms_per_step = 0.0;
    double steps_per_sec = 0.0;
    double checksum = 0.0;
    double abs_sum = 0.0;
    int nan_count = 0;
    double max_speed = 0.0;
    double mean_y = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
    double final_rms_speed = 0.0;

    // Optional scene-specific metrics
    bool has_max_quat_norm_err = false;
    double max_quat_norm_err = 0.0;

    bool has_escaped_count = false;
    int escaped_count = 0;

    bool has_below_ground_count = false;
    int below_ground_count = 0;

    bool has_stack15 = false;
    double stack_top_y = 0.0;
    double stack_top_y_err = 0.0;
    double stack_max_horiz_drift = 0.0;
    double stack_max_tilt_deg = 0.0;
    bool stack_intact = false;

    bool has_stacks10 = false;
    int stacks_intact_count = 0;
    double min_top_y = 0.0;
    double stacks_max_horiz_drift = 0.0;
    double stacks_max_tilt_deg = 0.0;

    bool is_raycast = false;
    int queries_per_batch = 0;
    int hit_count = 0;
    double toi_sum = 0.0;
    double median_ns_per_query = 0.0;
    double queries_per_sec = 0.0;
};

static inline void finalize_timing(WorkloadResult &r, std::vector<double> &ms_per_step_samples) {
    std::sort(ms_per_step_samples.begin(), ms_per_step_samples.end());
    size_t n = ms_per_step_samples.size();
    r.samples = static_cast<int>(n);
    r.min_ms_per_step = ms_per_step_samples.front();
    r.median_ms_per_step = (n % 2 == 1)
        ? ms_per_step_samples[n / 2]
        : 0.5 * (ms_per_step_samples[n / 2 - 1] + ms_per_step_samples[n / 2]);
    size_t p95_idx = static_cast<size_t>(0.95 * static_cast<double>(n - 1));
    r.p95_ms_per_step = ms_per_step_samples[p95_idx];
    r.steps_per_sec = (r.median_ms_per_step > 0.0) ? (1000.0 / r.median_ms_per_step) : 0.0;
    if (r.is_raycast && r.queries_per_batch > 0) {
        r.median_ns_per_query = (r.median_ms_per_step * 1e6) / static_cast<double>(r.queries_per_batch);
        r.queries_per_sec = (r.median_ms_per_step > 0.0)
            ? (static_cast<double>(r.queries_per_batch) * 1000.0 / r.median_ms_per_step)
            : 0.0;
    }
}

static inline bool is_finite3(Vec3f v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static inline bool is_finite4(Quatf q) {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

static inline double tilt_deg_from_quat(Quatf q) {
    double up_y = 1.0 - 2.0 * (static_cast<double>(q.x) * q.x + static_cast<double>(q.z) * q.z);
    if (up_y > 1.0) up_y = 1.0;
    if (up_y < -1.0) up_y = -1.0;
    return std::acos(up_y) * (180.0 / static_cast<double>(kPi));
}

static inline void compute_body_metrics(WorkloadResult &r, const std::vector<BodyState> &states, int scene_kind) {
    double checksum = 0.0;
    double abs_sum = 0.0;
    double sum_y = 0.0;
    double min_y = 1e30;
    double max_y = -1e30;
    double max_speed = 0.0;
    double sum_v2 = 0.0;
    int nan_count = 0;
    int finite_n = 0;
    double max_q_err = 0.0;
    int escaped = 0;
    int below = 0;

    for (size_t i = 0; i < states.size(); ++i) {
        const auto &b = states[i];
        if (!is_finite3(b.pos) || !is_finite4(b.rot) || !is_finite3(b.lin_vel) || !is_finite3(b.ang_vel)) {
            nan_count++;
            continue;
        }
        finite_n++;
        checksum += static_cast<double>(b.pos.x) + static_cast<double>(b.pos.y) + static_cast<double>(b.pos.z);
        abs_sum += std::fabs(static_cast<double>(b.pos.x))
                 + std::fabs(static_cast<double>(b.pos.y))
                 + std::fabs(static_cast<double>(b.pos.z));
        sum_y += static_cast<double>(b.pos.y);
        if (b.pos.y < min_y) min_y = b.pos.y;
        if (b.pos.y > max_y) max_y = b.pos.y;
        double v2 = static_cast<double>(b.lin_vel.x) * b.lin_vel.x
                  + static_cast<double>(b.lin_vel.y) * b.lin_vel.y
                  + static_cast<double>(b.lin_vel.z) * b.lin_vel.z;
        double sp = std::sqrt(v2);
        if (sp > max_speed) max_speed = sp;
        sum_v2 += v2;

        if (scene_kind == 1) {
            double qn = std::sqrt(static_cast<double>(b.rot.x) * b.rot.x
                                + static_cast<double>(b.rot.y) * b.rot.y
                                + static_cast<double>(b.rot.z) * b.rot.z
                                + static_cast<double>(b.rot.w) * b.rot.w);
            double err = std::fabs(qn - 1.0);
            if (err > max_q_err) max_q_err = err;
        } else if (scene_kind == 3 || scene_kind == 7) {
            if (std::fabs(b.pos.x) > 8.5f || std::fabs(b.pos.z) > 8.5f || b.pos.y < -0.5f) {
                escaped++;
            }
        } else if (scene_kind == 4) {
            if (b.pos.y < -0.1f) {
                below++;
            }
        }
    }

    r.checksum = checksum;
    r.abs_sum = abs_sum;
    r.nan_count = nan_count;
    r.max_speed = max_speed;
    r.mean_y = finite_n > 0 ? (sum_y / finite_n) : 0.0;
    r.min_y = finite_n > 0 ? min_y : 0.0;
    r.max_y = finite_n > 0 ? max_y : 0.0;
    r.final_rms_speed = finite_n > 0 ? std::sqrt(sum_v2 / finite_n) : 0.0;

    if (scene_kind == 1) {
        r.has_max_quat_norm_err = true;
        r.max_quat_norm_err = max_q_err;
    } else if (scene_kind == 3 || scene_kind == 7) {
        r.has_escaped_count = true;
        r.escaped_count = escaped;
    } else if (scene_kind == 4) {
        r.has_below_ground_count = true;
        r.below_ground_count = below;
    } else if (scene_kind == 5 && states.size() == 15) {
        r.has_stack15 = true;
        double top_y = states[14].pos.y;
        double max_drift = 0.0;
        double max_tilt = 0.0;
        for (size_t i = 0; i < 15; ++i) {
            if (!is_finite3(states[i].pos) || !is_finite4(states[i].rot)) continue;
            double d = std::hypot(static_cast<double>(states[i].pos.x), static_cast<double>(states[i].pos.z));
            if (d > max_drift) max_drift = d;
            double t = tilt_deg_from_quat(states[i].rot);
            if (t > max_tilt) max_tilt = t;
        }
        r.stack_top_y = top_y;
        r.stack_top_y_err = top_y - 14.5;
        r.stack_max_horiz_drift = max_drift;
        r.stack_max_tilt_deg = max_tilt;
        r.stack_intact = (nan_count == 0 && top_y >= 14.0 && max_drift < 0.25 && max_tilt < 5.0);
    } else if (scene_kind == 6 && states.size() == 100) {
        r.has_stacks10 = true;
        int intact = 0;
        double min_top = 1e30;
        double global_max_drift = 0.0;
        double global_max_tilt = 0.0;
        for (int s = 0; s < 10; ++s) {
            int sx = s % 5;
            int sz = s / 5;
            double bx = (sx - 2.0) * 5.0;
            double bz = (sz - 0.5) * 5.0;
            bool ok = true;
            double sm_drift = 0.0;
            double sm_tilt = 0.0;
            for (int k = 0; k < 10; ++k) {
                const auto &b = states[s * 10 + k];
                if (!is_finite3(b.pos) || !is_finite4(b.rot)) { ok = false; continue; }
                double d = std::hypot(static_cast<double>(b.pos.x) - bx, static_cast<double>(b.pos.z) - bz);
                if (d > sm_drift) sm_drift = d;
                double t = tilt_deg_from_quat(b.rot);
                if (t > sm_tilt) sm_tilt = t;
            }
            if (sm_drift > global_max_drift) global_max_drift = sm_drift;
            if (sm_tilt > global_max_tilt) global_max_tilt = sm_tilt;
            double top_y = states[s * 10 + 9].pos.y;
            if (std::isfinite(top_y) && top_y < min_top) min_top = top_y;
            if (ok && std::isfinite(top_y) && top_y >= 9.0 && sm_drift < 0.25 && sm_tilt < 5.0) {
                intact++;
            }
        }
        r.stacks_intact_count = intact;
        r.min_top_y = (min_top < 1e29) ? min_top : 0.0;
        r.stacks_max_horiz_drift = global_max_drift;
        r.stacks_max_tilt_deg = global_max_tilt;
    }
}

static inline void print_json(
    const std::string &lib_name,
    const std::string &engine_version,
    int threads,
    const std::string &solver_config_json,
    const std::vector<WorkloadResult> &results
) {
    std::printf("{\n  \"libraries\": {\n    \"%s\": {\n", lib_name.c_str());
    std::printf("      \"engine_version\": \"%s\",\n", engine_version.c_str());
    std::printf("      \"threads\": %d,\n", threads);
    std::printf("      \"allow_sleep\": false,\n");
    std::printf("      \"solver_config\": %s,\n", solver_config_json.c_str());
    std::printf("      \"workloads\": {\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const auto &w = results[i];
        std::printf("        \"%s\": {\n", w.name.c_str());
        std::printf("          \"steps\": %d,\n", w.steps);
        std::printf("          \"dynamic_bodies\": %d,\n", w.dynamic_bodies);
        std::printf("          \"static_bodies\": %d,\n", w.static_bodies);
        std::printf("          \"samples\": %d,\n", w.samples);
        std::printf("          \"median_ms_per_step\": %.6f,\n", w.median_ms_per_step);
        std::printf("          \"min_ms_per_step\": %.6f,\n", w.min_ms_per_step);
        std::printf("          \"p95_ms_per_step\": %.6f,\n", w.p95_ms_per_step);
        std::printf("          \"steps_per_sec\": %.3f,\n", w.steps_per_sec);
        std::printf("          \"checksum\": %.9f,\n", w.checksum);
        std::printf("          \"abs_sum\": %.9f,\n", w.abs_sum);
        std::printf("          \"nan_count\": %d", w.nan_count);
        if (!w.is_raycast) {
            std::printf(",\n          \"max_speed\": %.6f", w.max_speed);
            std::printf(",\n          \"mean_y\": %.6f", w.mean_y);
            std::printf(",\n          \"min_y\": %.6f", w.min_y);
            std::printf(",\n          \"max_y\": %.6f", w.max_y);
            std::printf(",\n          \"final_rms_speed\": %.6f", w.final_rms_speed);
        }
        if (w.has_max_quat_norm_err) {
            std::printf(",\n          \"max_quat_norm_err\": %.9e", w.max_quat_norm_err);
        }
        if (w.has_escaped_count) {
            std::printf(",\n          \"escaped_count\": %d", w.escaped_count);
        }
        if (w.has_below_ground_count) {
            std::printf(",\n          \"below_ground_count\": %d", w.below_ground_count);
        }
        if (w.has_stack15) {
            std::printf(",\n          \"stack_top_y\": %.6f", w.stack_top_y);
            std::printf(",\n          \"stack_top_y_err\": %.6f", w.stack_top_y_err);
            std::printf(",\n          \"stack_max_horiz_drift\": %.6f", w.stack_max_horiz_drift);
            std::printf(",\n          \"stack_max_tilt_deg\": %.6f", w.stack_max_tilt_deg);
            std::printf(",\n          \"stack_intact\": %s", w.stack_intact ? "true" : "false");
        }
        if (w.has_stacks10) {
            std::printf(",\n          \"stacks_intact_count\": %d", w.stacks_intact_count);
            std::printf(",\n          \"min_top_y\": %.6f", w.min_top_y);
            std::printf(",\n          \"stack_max_horiz_drift\": %.6f", w.stacks_max_horiz_drift);
            std::printf(",\n          \"stack_max_tilt_deg\": %.6f", w.stacks_max_tilt_deg);
        }
        if (w.is_raycast) {
            std::printf(",\n          \"queries_per_batch\": %d", w.queries_per_batch);
            std::printf(",\n          \"hit_count\": %d", w.hit_count);
            std::printf(",\n          \"toi_sum\": %.9f", w.toi_sum);
            std::printf(",\n          \"median_ns_per_query\": %.3f", w.median_ns_per_query);
            std::printf(",\n          \"queries_per_sec\": %.3f", w.queries_per_sec);
        }
        std::printf("\n        }%s\n", (i + 1 < results.size()) ? "," : "");
    }
    std::printf("      }\n    }\n  }\n}\n");
}

} // namespace kraft_bench
