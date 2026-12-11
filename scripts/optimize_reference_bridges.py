"""Pure C++-physics reference bridge optimizer (material downgrade, pruning, coordinate descent).

Optimizes reference designs & calibrates ref_cost for synthetic levels (and optionally
evaluates achievable cost ratios on train_135). Strictly offline training-data utility.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from rsijudge import Env

ROOT = Path(__file__).resolve().parent.parent

PRICE = {"road": 150.0, "wood": 40.0, "steel": 160.0, "cable": 70.0}
MAX_LEN = {"road": 2.5, "wood": 3.0, "steel": 6.0, "cable": 30.0}


def _coord(ref: Any, nodes: List[List[float]], anchors: List[List[float]]) -> List[float]:
    if isinstance(ref, str):
        return anchors[int(ref[1:])]
    return nodes[ref]


def _member_len(m: List[Any], nodes: List[List[float]], anchors: List[List[float]]) -> float:
    p1 = _coord(m[0], nodes, anchors)
    p2 = _coord(m[1], nodes, anchors)
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _design_cost_est(design: Dict[str, Any], anchors: List[List[float]]) -> float:
    nodes = design["nodes"]
    c = 20.0 * len(nodes)
    for m in design["members"]:
        c += PRICE[m[2]] * _member_len(m, nodes, anchors)
    return c


def _cleanup_unused_nodes(design: Dict[str, Any]) -> Dict[str, Any]:
    """Remove any unreferenced nodes and remap integer indices in members."""
    used: Set[int] = set()
    for m in design["members"]:
        if isinstance(m[0], int):
            used.add(m[0])
        if isinstance(m[1], int):
            used.add(m[1])
    if len(used) == len(design["nodes"]):
        return design
    old_to_new: Dict[int, int] = {}
    new_nodes: List[List[float]] = []
    for idx, pt in enumerate(design["nodes"]):
        if idx in used:
            old_to_new[idx] = len(new_nodes)
            new_nodes.append(pt)
    new_members = []
    for a, b, mat in design["members"]:
        na = old_to_new[a] if isinstance(a, int) else a
        nb = old_to_new[b] if isinstance(b, int) else b
        new_members.append([na, nb, mat])
    return {"nodes": new_nodes, "members": new_members}


def _eval_sim(env: Env, level: Dict[str, Any], design: Dict[str, Any]) -> Optional[Tuple[float, Dict[str, Any]]]:
    """Run C++ simulation via fresh rsijudge task (avoids 30-run per-task cap)."""
    task = env.task({"level": level})
    res = json.loads(task.call_tool("run", {"design": design}))
    if res.get("legal") and res.get("passed"):
        return float(res["cost"]), res
    return None


def _hot_members(res: Dict[str, Any], threshold: float = 0.45) -> Set[int]:
    hot: Set[int] = set()
    for sc in res.get("scenarios", []):
        for pm in sc.get("peak_members", []):
            lr = pm.get("load_ratio")
            if lr is None or lr >= threshold:
                hot.add(int(pm["member"]))
    return hot


def optimize_design(
    env: Env,
    level: Dict[str, Any],
    init_design: Dict[str, Any],
    max_evals: int = 120,
) -> Tuple[float, Dict[str, Any], int]:
    """Optimize a passing bridge via material downgrade, pruning, and coordinate descent."""
    anchors = level["anchors"]
    banned = set(level.get("banned") or [])
    wood_ok = "wood" not in banned
    cable_ok = "cable" not in banned

    cur = copy.deepcopy(init_design)
    evals = 0
    base = _eval_sim(env, level, cur)
    evals += 1
    if base is None:
        return _design_cost_est(cur, anchors), cur, evals
    best_cost, best_res = base

    def try_cand(cand: Dict[str, Any]) -> bool:
        nonlocal cur, best_cost, best_res, evals
        if evals >= max_evals:
            return False
        cand = _cleanup_unused_nodes(cand)
        if _design_cost_est(cand, anchors) >= best_cost - 0.5:
            return False
        res = _eval_sim(env, level, cand)
        evals += 1
        if res is not None and res[0] < best_cost - 0.1:
            best_cost, best_res = res
            cur = cand
            return True
        return False

    # Identify road-connected deck nodes (keep their y=0 flat for smooth driving)
    def deck_nodes_of(d: Dict[str, Any]) -> Set[int]:
        dn: Set[int] = set()
        for a, b, mat in d["members"]:
            if mat == "road":
                if isinstance(a, int):
                    dn.add(a)
                if isinstance(b, int):
                    dn.add(b)
        return dn

    def run_material_downgrade() -> None:
        # 1a. Fast bulk steel -> wood on cool short steel members
        if wood_ok:
            hot = _hot_members(best_res, threshold=0.38)
            cand = copy.deepcopy(cur)
            changed = False
            for idx, m in enumerate(cand["members"]):
                if idx not in hot and m[2] == "steel" and _member_len(m, cand["nodes"], anchors) <= 2.98:
                    m[2] = "wood"
                    changed = True
            if changed:
                try_cand(cand)

        # 1b. Per-member greedy downgrade sorted by potential cost savings descending
        order = []
        for idx, m in enumerate(cur["members"]):
            if m[2] == "steel":
                L = _member_len(m, cur["nodes"], anchors)
                order.append((L, idx))
        order.sort(reverse=True)
        for L, idx in order:
            if evals >= max_evals:
                break
            if idx >= len(cur["members"]) or cur["members"][idx][2] != "steel":
                continue
            # Try steel -> wood first (saves 120/m)
            if wood_ok and L <= 2.98:
                cand = copy.deepcopy(cur)
                cand["members"][idx][2] = "wood"
                if try_cand(cand):
                    continue
            # Else try steel -> cable (saves 90/m & drops mass from 35 to 4 kg/m for tension members!)
            if cable_ok and L <= 29.9:
                cand = copy.deepcopy(cur)
                cand["members"][idx][2] = "cable"
                try_cand(cand)

    # --- Stage 1: Material downgrade (steel -> wood / cable) ---
    run_material_downgrade()

    # --- Stage 2: Global vertical scaling of non-deck chord nodes ---
    # Shrinking truss height reduces length of every diagonal/vertical simultaneously
    for alpha in (0.72, 0.80, 0.88, 0.94, 1.08):
        if evals >= max_evals:
            break
        dn = deck_nodes_of(cur)
        cand = copy.deepcopy(cur)
        moved = False
        for nid, pt in enumerate(cand["nodes"]):
            if nid not in dn and abs(pt[1]) > 0.15:
                pt[1] = round(pt[1] * alpha, 4)
                moved = True
        if moved:
            # Verify no member exceeds its material max length before running C++
            ok_len = all(_member_len(m, cand["nodes"], anchors) <= MAX_LEN[m[2]] - 0.01 for m in cand["members"])
            if ok_len:
                try_cand(cand)

    # --- Stage 3: Redundant non-road member pruning ---
    # Try deleting non-road members in descending cost order (expensive redundant struts first)
    pruned_any = True
    prune_round = 0
    while pruned_any and prune_round < 2 and evals < max_evals - 15:
        pruned_any = False
        prune_round += 1
        hot = _hot_members(best_res, threshold=0.65)
        # Build node degree map
        deg: Dict[Any, int] = collections.Counter()
        for a, b, _ in cur["members"]:
            deg[a] += 1
            deg[b] += 1

        candidates_idx = []
        for idx, m in enumerate(cur["members"]):
            if m[2] == "road" or idx in hot:
                continue
            L = _member_len(m, cur["nodes"], anchors)
            candidates_idx.append((PRICE[m[2]] * L, idx))
        candidates_idx.sort(reverse=True)

        # Track by edge signature because deleting shifts indices
        target_edges = [(cur["members"][idx][0], cur["members"][idx][1], cur["members"][idx][2]) for _, idx in candidates_idx]
        for edge in target_edges:
            if evals >= max_evals - 15:
                break
            # Find edge in current cur
            pos = None
            for i, m in enumerate(cur["members"]):
                if (m[0], m[1], m[2]) == edge:
                    pos = i
                    break
            if pos is None:
                continue
            cand = copy.deepcopy(cur)
            cand["members"].pop(pos)
            # Also prune any hanging degree-1 non-deck nodes recursively
            dn = deck_nodes_of(cand)
            changed_stub = True
            while changed_stub:
                changed_stub = False
                dmap: Dict[Any, int] = collections.Counter()
                for a, b, _ in cand["members"]:
                    dmap[a] += 1
                    dmap[b] += 1
                bad_nodes = {n for n, c in dmap.items() if isinstance(n, int) and n not in dn and c <= 1}
                if bad_nodes:
                    cand["members"] = [m for m in cand["members"] if m[0] not in bad_nodes and m[1] not in bad_nodes]
                    changed_stub = True
            if not cand["members"]:
                continue
            if try_cand(cand):
                pruned_any = True
                break  # restart with clean node indices

    # --- Stage 4: Local coordinate descent on non-deck nodes (pulling toward y=0 / neighbor centroid) ---
    dn = deck_nodes_of(cur)
    non_deck = [i for i in range(len(cur["nodes"])) if i not in dn]
    # Test symmetric pairs simultaneously when bridge is roughly symmetric (2x faster!)
    W = float(anchors[2][0])
    for step in (0.30, 0.14):
        if evals >= max_evals - 10:
            break
        # 4a. Try shrinking y magnitude for all non-deck nodes in 2 groups (outer vs inner)
        for group_name in ("inner", "outer", "all"):
            if evals >= max_evals - 10:
                break
            cand = copy.deepcopy(cur)
            moved = False
            for nid in non_deck:
                x, y = cand["nodes"][nid]
                in_mid = 0.25 * W <= x <= 0.75 * W
                if group_name == "inner" and not in_mid:
                    continue
                if group_name == "outer" and in_mid:
                    continue
                if abs(y) > step + 0.25:
                    cand["nodes"][nid][1] = round(y - math.copysign(step, y), 4)
                    moved = True
            if moved and all(_member_len(m, cand["nodes"], anchors) <= MAX_LEN[m[2]] - 0.01 for m in cand["members"]):
                try_cand(cand)

        # 4b. Per-node coordinate pull toward neighbor centroid (reduces total connected member length)
        adj: Dict[int, List[Any]] = collections.defaultdict(list)
        for a, b, _ in cur["members"]:
            if isinstance(a, int):
                adj[a].append(b)
            if isinstance(b, int):
                adj[b].append(a)
        for nid in non_deck:
            if evals >= max_evals - 8:
                break
            nbrs = adj.get(nid, [])
            if not nbrs:
                continue
            pts = [_coord(nb, cur["nodes"], anchors) for nb in nbrs]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            px, py = cur["nodes"][nid]
            vx, vy = cx - px, cy - py
            norm = math.hypot(vx, vy)
            if norm < 0.08:
                continue
            cand = copy.deepcopy(cur)
            cand["nodes"][nid][0] = round(px + (vx / norm) * min(step, norm * 0.6), 4)
            cand["nodes"][nid][1] = round(py + (vy / norm) * min(step, norm * 0.6), 4)
            if all(_member_len(m, cand["nodes"], anchors) <= MAX_LEN[m[2]] - 0.01 for m in cand["members"]):
                try_cand(cand)

    # --- Stage 5: Final material downgrade pass after geometry shrinkage ---
    if evals < max_evals - 3:
        run_material_downgrade()

    return round(best_cost, 2), cur, evals


_WORKER_ENV: Optional[Env] = None


def _init_worker(data_dir: str) -> None:
    global _WORKER_ENV
    _WORKER_ENV = Env("bridge", mode="train", data_dir=data_dir, record=False)


def _opt_worker(payload: Tuple[Dict[str, Any], int]) -> Dict[str, Any]:
    row, max_evals = payload
    assert _WORKER_ENV is not None
    old_cost = float(row["ref_cost"])
    new_cost, new_design, evals = optimize_design(_WORKER_ENV, row["level"], row["reference"], max_evals=max_evals)
    out = copy.deepcopy(row)
    if new_cost < old_cost:
        out["orig_ref_cost"] = round(old_cost, 2)
        out["ref_cost"] = round(new_cost, 2)
        out["reference"] = new_design
    else:
        out["orig_ref_cost"] = round(old_cost, 2)
    out["opt_evals"] = evals
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize reference bridges via C++ physics engine.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/bridge")
    parser.add_argument("--max-evals", type=int, default=120)
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 12))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    t0 = time.time()
    print(f"[opt] input={args.input.name} n={len(rows)} max_evals={args.max_evals} workers={args.workers}", flush=True)

    results: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(args.data_dir),)) as pool:
        futs = {pool.submit(_opt_worker, (row, args.max_evals)): i for i, row in enumerate(rows)}
        done = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            results[idx] = fut.result()
            done += 1
            if done % 100 == 0 or done == len(rows):
                cur_done = [r for r in results if r is not None]
                avg_save = sum((r["orig_ref_cost"] - r["ref_cost"]) / r["orig_ref_cost"] for r in cur_done) / len(cur_done)
                print(f"[opt] progress {done}/{len(rows)} | avg_saving={avg_save*100:.2f}% | elapsed={time.time()-t0:.1f}s", flush=True)

    final_rows = [r for r in results if r is not None]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")

    # Summary by difficulty
    by_diff: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in final_rows:
        by_diff[r["level"]["name"]].append(r)

    summary = {"total": len(final_rows), "elapsed_s": round(time.time() - t0, 2), "by_difficulty": {}}
    for d, grp in sorted(by_diff.items()):
        old_avg = sum(r["orig_ref_cost"] for r in grp) / len(grp)
        new_avg = sum(r["ref_cost"] for r in grp) / len(grp)
        savings = [(r["orig_ref_cost"] - r["ref_cost"]) / r["orig_ref_cost"] for r in grp]
        ratios_old = [r["orig_ref_cost"] / r["level"]["budget"] for r in grp]
        ratios_new = [r["ref_cost"] / r["level"]["budget"] for r in grp]
        score_vs_old = [min(1.5, r["orig_ref_cost"] / r["ref_cost"]) for r in grp]
        summary["by_difficulty"][d] = {
            "count": len(grp),
            "orig_avg_cost": round(old_avg, 1),
            "new_avg_cost": round(new_avg, 1),
            "avg_saving_pct": round(sum(savings) / len(savings) * 100, 2),
            "max_saving_pct": round(max(savings) * 100, 2),
            "orig_ref_budget_ratio": round(sum(ratios_old) / len(ratios_old), 3),
            "new_ref_budget_ratio": round(sum(ratios_new) / len(ratios_new), 3),
            "avg_score_vs_orig_ref": round(sum(score_vs_old) / len(score_vs_old), 4),
        }
    all_sav = [(r["orig_ref_cost"] - r["ref_cost"]) / r["orig_ref_cost"] for r in final_rows]
    summary["overall_avg_saving_pct"] = round(sum(all_sav) / len(all_sav) * 100, 2)

    stats_path = args.output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== OPTIMIZATION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
