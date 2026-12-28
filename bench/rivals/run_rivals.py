#!/usr/bin/env python3
"""Build (optionally), run, verify parity & stability, and write bench/rivals/results.json."""
import argparse
import datetime
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUST_DIR = ROOT / "rust"
CPP_DIR = ROOT / "cpp"
VENDOR_DIR = ROOT / "vendor"
OUT_JSON = ROOT / "results.json"

WORKLOADS = [
    "free_fall_10k",
    "broadphase_10k",
    "sphere_pit_500",
    "sphere_pile_1000",
    "box_stack_15",
    "box_stacks_10x10",
    "mixed_bouncing_500",
    "raycast_10k_1k",
]


def run_cmd(cmd, cwd=None, env=None, capture=False):
    print(f"[cmd] {' '.join(cmd)}", file=sys.stderr)
    return subprocess.run(cmd, cwd=cwd, env=env, check=True, text=True, capture_output=capture)


def build_all():
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C target-cpu=native"
    run_cmd(["cargo", "build", "--release"], cwd=RUST_DIR, env=env)

    bin_dir = CPP_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    jolt_src = VENDOR_DIR / "JoltPhysics"
    jolt_build = VENDOR_DIR / "jolt-build"
    jolt_lib = jolt_build / "libJolt.a"
    if not jolt_lib.exists():
        run_cmd([
            "cmake", "-S", str(jolt_src / "Build"), "-B", str(jolt_build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -mcpu=native -DNDEBUG",
            "-DCMAKE_CXX_STANDARD=17",
            "-DOVERRIDE_CXX_FLAGS=OFF",
            "-DINTERPROCEDURAL_OPTIMIZATION=OFF",
            "-DENABLE_ALL_WARNINGS=OFF",
            "-DGENERATE_DEBUG_SYMBOLS=OFF",
            "-DDEBUG_RENDERER_IN_DEBUG_AND_RELEASE=OFF",
            "-DPROFILER_IN_DEBUG_AND_RELEASE=OFF",
            "-DENABLE_OBJECT_STREAM=OFF",
            "-DENABLE_INSTALL=OFF",
            "-DJPH_USE_DX12=OFF", "-DJPH_USE_VK=OFF", "-DJPH_USE_MTL=OFF", "-DJPH_USE_CPU_COMPUTE=OFF",
            "-DUSE_ASSERTS=OFF", "-DDOUBLE_PRECISION=OFF",
            "-DCPP_RTTI_ENABLED=OFF", "-DCPP_EXCEPTIONS_ENABLED=OFF",
        ])
        run_cmd(["cmake", "--build", str(jolt_build), "-j", str(os.cpu_count() or 4)])

    run_cmd([
        "clang++", "-std=c++17", "-O3", "-mcpu=native", "-DNDEBUG",
        f"-I{jolt_src}",
        str(CPP_DIR / "bench_jolt.cpp"),
        str(jolt_lib),
        "-lpthread",
        "-o", str(bin_dir / "bench_jolt"),
    ])

    bullet_src = VENDOR_DIR / "bullet3" / "src"
    run_cmd([
        "clang++", "-std=c++17", "-O3", "-mcpu=native", "-DNDEBUG",
        "-Wno-deprecated-declarations",
        f"-I{bullet_src}",
        str(CPP_DIR / "bench_bullet.cpp"),
        str(bullet_src / "btLinearMathAll.cpp"),
        str(bullet_src / "btBulletCollisionAll.cpp"),
        str(bullet_src / "btBulletDynamicsAll.cpp"),
        "-o", str(bin_dir / "bench_bullet"),
    ])


def get_sys_meta():
    def sysctl(key):
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    rustc_v = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_v = subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0].strip()
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_brand": sysctl("machdep.cpu.brand_string"),
        "perf_l1d_bytes": int(sysctl("hw.perflevel0.l1dcachesize")) if sysctl("hw.perflevel0.l1dcachesize").isdigit() else None,
        "perf_l2_bytes": int(sysctl("hw.perflevel0.l2cachesize")) if sysctl("hw.perflevel0.l2cachesize").isdigit() else None,
        "eff_l1d_bytes": int(sysctl("hw.perflevel1.l1dcachesize")) if sysctl("hw.perflevel1.l1dcachesize").isdigit() else None,
        "eff_l2_bytes": int(sysctl("hw.perflevel1.l2cachesize")) if sysctl("hw.perflevel1.l2cachesize").isdigit() else None,
        "mem_bytes": int(sysctl("hw.memsize")) if sysctl("hw.memsize").isdigit() else None,
        "rustc_version": rustc_v,
        "rust_flags": "-C opt-level=3 -C target-cpu=native -C lto=fat -C codegen-units=1",
        "clang_version": clang_v,
        "cpp_flags": "-std=c++17 -O3 -mcpu=native -DNDEBUG",
        "clock_cpp": "clock_gettime(CLOCK_MONOTONIC_RAW)",
        "clock_rust": "std::time::Instant",
        "dt": 1.0 / 60.0,
        "gravity": [0.0, -9.81, 0.0],
        "allow_sleep": False,
        "p95_method": "sorted[int(0.95 * (n - 1))]",
    }


def verify_results(libraries):
    errors = []
    warnings = []
    ref_name = "jolt" if "jolt" in libraries else next(iter(libraries.keys()))
    ref = libraries[ref_name]["workloads"]

    for lib_name, lib_data in libraries.items():
        wmap = lib_data["workloads"]
        for w in WORKLOADS:
            if w not in wmap:
                errors.append(f"{lib_name}/{w}: MISSING workload")
                continue
            e = wmap[w]
            if e.get("nan_count", 0) != 0:
                errors.append(f"{lib_name}/{w}: nan_count={e['nan_count']}")
            if not math.isfinite(e.get("checksum", float("nan"))) or not math.isfinite(e.get("abs_sum", float("nan"))):
                errors.append(f"{lib_name}/{w}: non-finite checksum")
            if e.get("median_ms_per_step", 0.0) <= 0.0:
                errors.append(f"{lib_name}/{w}: non-positive median_ms_per_step")

        if lib_name == ref_name:
            continue

        # free_fall_10k mean_y parity
        ff = wmap.get("free_fall_10k")
        rff = ref.get("free_fall_10k")
        if ff and rff:
            dy = abs(ff["mean_y"] - rff["mean_y"])
            if dy > 0.25:
                errors.append(f"{lib_name}/free_fall_10k: mean_y={ff['mean_y']:.4f} vs {ref_name}={rff['mean_y']:.4f} (diff={dy:.4f})")
            elif dy > 0.02:
                warnings.append(f"{lib_name}/free_fall_10k: mean_y diff={dy:.4f} vs {ref_name} (damping formula variance)")

        # raycast_10k_1k parity (Bullet3 uses approximate SubSimplex GJK raycast, not analytic)
        rc = wmap.get("raycast_10k_1k")
        rrc = ref.get("raycast_10k_1k")
        if rc and rrc:
            dh = abs(rc["hit_count"] - rrc["hit_count"]) / max(1, rrc["hit_count"])
            dt = abs(rc["toi_sum"] - rrc["toi_sum"]) / max(1.0, rrc["toi_sum"])
            max_dt = 0.05 if lib_name == "bullet3" else 0.02
            if dh > 0.02 or dt > max_dt:
                errors.append(
                    f"{lib_name}/raycast_10k_1k: hits={rc['hit_count']} vs {rrc['hit_count']} (dh={dh:.3e}), "
                    f"toi_sum={rc['toi_sum']:.3f} vs {rrc['toi_sum']:.3f} (dt={dt:.3e})"
                )
            elif dh > 0.005 or dt > 0.001:
                note = " (Bullet3 default SubSimplex approximate convex-cast)" if lib_name == "bullet3" else ""
                warnings.append(
                    f"{lib_name}/raycast_10k_1k: hits={rc['hit_count']} vs {rrc['hit_count']} (dh={dh:.3e}), "
                    f"toi_sum={rc['toi_sum']:.3f} vs {rrc['toi_sum']:.3f} (dt={dt:.3e}){note}"
                )

        # Containment warnings
        for w in ("sphere_pit_500", "mixed_bouncing_500"):
            if w in wmap and wmap[w].get("escaped_count", 0) > 0:
                warnings.append(f"{lib_name}/{w}: escaped_count={wmap[w]['escaped_count']}")
        if "box_stack_15" in wmap and not wmap["box_stack_15"].get("stack_intact", False):
            b = wmap["box_stack_15"]
            warnings.append(
                f"{lib_name}/box_stack_15: NOT intact (top_y={b['stack_top_y']:.3f}, "
                f"drift={b['stack_max_horiz_drift']:.3f}, tilt={b['stack_max_tilt_deg']:.2f}deg)"
            )
    return errors, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="Build all rival binaries before running")
    ap.add_argument("--jolt-mt", type=int, default=0, help="Optionally also run Jolt multi-threaded with N total threads")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    if args.build:
        build_all()

    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(RUST_DIR / "target")))
    cmds = [
        [str(target_dir / "release" / "kraft-rivals-rust")],
        [str(CPP_DIR / "bin" / "bench_jolt")],
        [str(CPP_DIR / "bin" / "bench_bullet")],
    ]
    if args.jolt_mt and args.jolt_mt > 1:
        cmds.append([str(CPP_DIR / "bin" / "bench_jolt"), "--threads", str(args.jolt_mt)])

    all_libs = {}
    for cmd in cmds:
        proc = run_cmd(cmd, capture=True)
        parsed = json.loads(proc.stdout)
        all_libs.update(parsed["libraries"])

    errors, warnings = verify_results(all_libs)
    for w in warnings:
        print(f"[warn] {w}", file=sys.stderr)
    if errors:
        print("[ERROR] Verification failures:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)

    doc = {
        "spec_version": 1,
        "meta": get_sys_meta(),
        "workloads": WORKLOADS,
        "libraries": all_libs,
        "verification": {
            "passed": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        },
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[ok] Wrote {out_path} ({len(all_libs)} engines, {len(WORKLOADS)} workloads, errors={len(errors)}, warnings={len(warnings)})", file=sys.stderr)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
