#!/usr/bin/env python3
"""Compare a candidate physics benchmark JSON (e.g. kraft) against bench/rivals/results.json.

Accepts candidate JSON in any of these shapes:
  1. {"libraries": {"kraft": {"workloads": {"<scene>": {"median_ms_per_step": ..., ...}}}}}
  2. {"workloads": {"<scene>": {"median_ms_per_step": ..., ...}}}   (uses --name, default "kraft")
  3. {"<scene>": {"median_ms_per_step": ..., ...}}                  (flat map, uses --name)

Speedup ratio = rival_median_ms_per_step / candidate_median_ms_per_step (>1.00x means candidate is FASTER).
Single-threaded rivals are included in headline geomean; any multi-threaded entries (threads > 1)
are printed separately and excluded from the single-threaded geomean unless explicitly requested.
"""
import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_RIVALS = Path(__file__).resolve().parent / "rivals" / "results.json"


def load_candidate(path: Path, default_name: str):
    data = json.loads(path.read_text())
    if "libraries" in data and isinstance(data["libraries"], dict):
        name = next(iter(data["libraries"].keys()))
        return name, data["libraries"][name]["workloads"]
    if "workloads" in data and isinstance(data["workloads"], dict):
        return data.get("name", default_name), data["workloads"]
    return default_name, data


def geomean(vals):
    pos = [v for v in vals if v > 0 and math.isfinite(v)]
    if not pos:
        return float("nan")
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def fmt_ms(ms: float) -> str:
    if ms < 0.01:
        return f"{ms * 1000.0:.2f}us"
    if ms < 10.0:
        return f"{ms:.3f}ms"
    return f"{ms:.2f}ms"


def main():
    ap = argparse.ArgumentParser(description="Compare candidate physics bench JSON vs rivals.")
    ap.add_argument("candidate", help="Path to candidate JSON (e.g. bench/dunder/results.json)")
    ap.add_argument("--rivals", default=str(DEFAULT_RIVALS), help="Path to rivals results.json")
    ap.add_argument("--name", default="kraft", help="Display name if not embedded in JSON")
    ap.add_argument("--compare", nargs="*", default=None, help="Subset of rival library names")
    ap.add_argument("--include-mt", action="store_true", help="Include multi-threaded rivals (threads > 1)")
    ap.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    rivals_doc = json.loads(Path(args.rivals).read_text())
    rivals_libs = rivals_doc["libraries"]
    workloads = rivals_doc["workloads"]

    if args.compare:
        rival_names = list(args.compare)
        for n in rival_names:
            if n not in rivals_libs:
                sys.exit(f"Unknown rival '{n}'. Available: {', '.join(rivals_libs.keys())}")
    else:
        st_order = ["rapier3d", "jolt", "bullet3"]
        rival_names = [n for n in st_order if n in rivals_libs]
        for n, d in rivals_libs.items():
            if n in rival_names:
                continue
            if args.include_mt or d.get("threads", 1) == 1:
                rival_names.append(n)

    mt_names = [n for n in rivals_libs if n not in rival_names and rivals_libs[n].get("threads", 1) > 1]

    cand_name, cand_w = load_candidate(Path(args.candidate), args.name)
    ref_name = "jolt" if "jolt" in rivals_libs else rival_names[0]
    ref_w = rivals_libs[ref_name]["workloads"]

    # 1. Performance table
    print("=== Performance (median ms/step; raycast_10k_1k = ms per 10k-ray batch; >1.00x = candidate faster) ===")
    cols = (
        [f"{'scene':<20}", f"{cand_name:>10}", f"{'steps/s':>9}"]
        + [f"{'vs ' + r:>12}" for r in rival_names]
        + [f"{'chk':>6}"]
    )
    header = "  ".join(cols)
    print(header)
    print("-" * len(header))

    ratios_by_rival = {r: [] for r in rival_names}
    wins_by_rival = {r: 0 for r in rival_names}
    summary_rows = []
    chk_fails = 0

    for w in workloads:
        if w not in cand_w:
            continue
        entry = cand_w[w]
        c_ms = entry["median_ms_per_step"] if isinstance(entry, dict) else float(entry)
        sps = entry.get("steps_per_sec", 1000.0 / c_ms if c_ms > 0 else 0.0) if isinstance(entry, dict) else (1000.0 / c_ms if c_ms > 0 else 0.0)
        row = [f"{w:<20}", f"{fmt_ms(c_ms):>10}", f"{sps:>9.1f}"]
        row_ratios = {}
        for r in rival_names:
            r_ms = rivals_libs[r]["workloads"][w]["median_ms_per_step"]
            ratio = r_ms / c_ms if c_ms > 0 else float("nan")
            ratios_by_rival[r].append(ratio)
            if ratio >= 1.0:
                wins_by_rival[r] += 1
            row_ratios[r] = ratio
            row.append(f"{ratio:>11.2f}x")

        chk_str = "n/a"
        if isinstance(entry, dict):
            nan_cnt = entry.get("nan_count", 0)
            cs = entry.get("checksum", float("nan"))
            if nan_cnt != 0 or not math.isfinite(cs):
                chk_str = "NAN"
                chk_fails += 1
            elif w == "free_fall_10k" and "mean_y" in entry and w in ref_w:
                dy = abs(entry["mean_y"] - ref_w[w]["mean_y"])
                chk_str = "OK" if dy <= 0.25 else "FAIL"
                if dy > 0.25:
                    chk_fails += 1
            elif w == "raycast_10k_1k" and "hit_count" in entry and "toi_sum" in entry and w in ref_w:
                dh = abs(entry["hit_count"] - ref_w[w]["hit_count"]) / max(1, ref_w[w]["hit_count"])
                dt = abs(entry["toi_sum"] - ref_w[w]["toi_sum"]) / max(1.0, ref_w[w]["toi_sum"])
                ok = dh <= 0.02 and dt <= 0.02
                chk_str = "OK" if ok else "FAIL"
                if not ok:
                    chk_fails += 1
            elif w == "box_stack_15" and "stack_intact" in entry:
                chk_str = "OK" if entry["stack_intact"] else "TOPPLE"
            else:
                chk_str = "FINITE"
        row.append(f"{chk_str:>6}")
        print("  ".join(row))
        summary_rows.append({"scene": w, "candidate_ms_per_step": c_ms, "steps_per_sec": sps, "ratios": row_ratios, "status": chk_str})

    print("-" * len(header))
    gm_row = [f"{'GEOMEAN speedup':<20}", f"{'':>10}", f"{'':>9}"]
    win_row = [f"{'Wins (>=1.00x)':<20}", f"{'':>10}", f"{'':>9}"]
    geomeans = {}
    for r in rival_names:
        gm = geomean(ratios_by_rival[r])
        geomeans[r] = gm
        gm_row.append(f"{gm:>11.2f}x")
        n_w = len(ratios_by_rival[r])
        win_row.append(f"{wins_by_rival[r]:>8}/{n_w:<3}")
    gm_row.append(f"{'':>6}")
    win_row.append(f"{'':>6}")
    print("  ".join(gm_row))
    print("  ".join(win_row))

    if mt_names:
        print(f"\n(Excluded multi-threaded rivals from ST geomean: {', '.join(mt_names)}; pass --include-mt to show)")

    # 2. Stability & quality comparison
    print("\n=== Stability & Parity Details ===")
    engines = [(cand_name, cand_w)] + [(r, rivals_libs[r]["workloads"]) for r in rival_names]

    if "box_stack_15" in cand_w:
        print("\nbox_stack_15 (ideal: top_y=14.500, drift=0.000, tilt=0.00 deg):")
        print(f"  {'engine':<16} {'top_y':>9} {'y_err':>9} {'drift':>9} {'tilt_deg':>10} {'intact':>8} {'rms_v':>9} {'ms/step':>10}")
        for name, wm in engines:
            e = wm.get("box_stack_15")
            if not e:
                continue
            print(
                f"  {name:<16} {e.get('stack_top_y', 0.0):>9.4f} {e.get('stack_top_y_err', 0.0):>+9.4f} "
                f"{e.get('stack_max_horiz_drift', 0.0):>9.4f} {e.get('stack_max_tilt_deg', 0.0):>10.3f} "
                f"{'YES' if e.get('stack_intact') else 'NO':>8} {e.get('final_rms_speed', 0.0):>9.4f} "
                f"{fmt_ms(e['median_ms_per_step']):>10}"
            )

    if "box_stacks_10x10" in cand_w:
        print("\nbox_stacks_10x10 (ideal: 10/10 intact, min_top_y=9.500):")
        print(f"  {'engine':<16} {'intact':>8} {'min_top':>9} {'drift':>9} {'tilt_deg':>10} {'rms_v':>9} {'ms/step':>10}")
        for name, wm in engines:
            e = wm.get("box_stacks_10x10")
            if not e:
                continue
            print(
                f"  {name:<16} {e.get('stacks_intact_count', 0):>5}/10 {e.get('min_top_y', 0.0):>9.4f} "
                f"{e.get('stack_max_horiz_drift', 0.0):>9.4f} {e.get('stack_max_tilt_deg', 0.0):>10.3f} "
                f"{e.get('final_rms_speed', 0.0):>9.4f} {fmt_ms(e['median_ms_per_step']):>10}"
            )

    for scene, metric_key, metric_lbl in [
        ("sphere_pit_500", "escaped_count", "escaped"),
        ("sphere_pile_1000", "below_ground_count", "below_g"),
        ("mixed_bouncing_500", "escaped_count", "escaped"),
    ]:
        if scene in cand_w:
            print(f"\n{scene}:")
            print(f"  {'engine':<16} {metric_lbl:>8} {'min_y':>9} {'mean_y':>9} {'max_v':>9} {'rms_v':>9} {'nans':>6}")
            for name, wm in engines:
                e = wm.get(scene)
                if not e:
                    continue
                print(
                    f"  {name:<16} {e.get(metric_key, 0):>8} {e.get('min_y', 0.0):>9.3f} "
                    f"{e.get('mean_y', 0.0):>9.3f} {e.get('max_speed', 0.0):>9.3f} "
                    f"{e.get('final_rms_speed', 0.0):>9.3f} {e.get('nan_count', 0):>6}"
                )

    if "free_fall_10k" in cand_w:
        print("\nfree_fall_10k:")
        print(f"  {'engine':<16} {'mean_y':>10} {'max_q_err':>12} {'max_v':>9} {'nans':>6}")
        for name, wm in engines:
            e = wm.get("free_fall_10k")
            if not e:
                continue
            print(
                f"  {name:<16} {e.get('mean_y', 0.0):>10.4f} {e.get('max_quat_norm_err', 0.0):>12.3e} "
                f"{e.get('max_speed', 0.0):>9.3f} {e.get('nan_count', 0):>6}"
            )

    if "raycast_10k_1k" in cand_w:
        print("\nraycast_10k_1k:")
        print(f"  {'engine':<16} {'hits':>7} {'toi_sum':>14} {'ns/ray':>10} {'rays/s':>13}")
        for name, wm in engines:
            e = wm.get("raycast_10k_1k")
            if not e:
                continue
            ns_q = e.get("median_ns_per_query", e["median_ms_per_step"] * 1e6 / 10000.0)
            qps = e.get("queries_per_sec", 10000.0 * 1000.0 / e["median_ms_per_step"] if e["median_ms_per_step"] > 0 else 0.0)
            print(
                f"  {name:<16} {e.get('hit_count', 0):>7} {e.get('toi_sum', 0.0):>14.4f} "
                f"{ns_q:>10.1f} {qps:>13.1f}"
            )

    if chk_fails:
        print(f"\n[WARNING] {chk_fails} scene parity/NaN check(s) failed!", file=sys.stderr)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "candidate": cand_name,
            "rivals": rival_names,
            "geomean_speedup": geomeans,
            "wins": {r: [wins_by_rival[r], len(ratios_by_rival[r])] for r in rival_names},
            "parity_failures": chk_fails,
            "rows": summary_rows,
        }, indent=2) + "\n")

    if chk_fails:
        sys.exit(2)


if __name__ == "__main__":
    main()
