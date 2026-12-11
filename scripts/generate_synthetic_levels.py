"""High-fidelity, leak-free, C++-physics-verified synthetic level generator for ai4s-2026 bridge.

Guarantees:
1. Diversity via stratified multi-axis sampling (difficulty, span bins, rock position/depth,
   banned materials, vehicle traffic patterns & truck masses).
2. Zero duplicates via canonical geometry + scenario fingerprinting.
3. Zero leakage into val_15.jsonl or train.jsonl (and never reads test.jsonl).
4. 100% physics-verified solvability + calibrated ref_cost & reference design via the
   exact compiled rsijudge C++ bridge simulator.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from rsijudge import Env

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Level construction helpers (matching official bridge level schema)
# ---------------------------------------------------------------------------

def _fmt_num(x: float) -> Any:
    r = round(x, 2)
    return int(r) if abs(r - round(r)) < 1e-6 else r


def build_level_dict(
    level_id: str,
    diff: int,
    W: float,
    rock: Optional[Tuple[float, float]],
    extra_banned: List[str],
    scenarios: List[Dict[str, Any]],
) -> Dict[str, Any]:
    W = _fmt_num(W)
    terrain = [
        [[-60, 0], [0, 0], [0, -12]],
        [[W, -12], [W, 0], [_fmt_num(W + 60), 0]],
        [[0, -12], [W, -12]],
    ]
    solid = [
        [[-60, 0], [0, 0], [0, -12], [-60, -12]],
        [[W, -12], [W, 0], [_fmt_num(W + 60), 0], [_fmt_num(W + 60), -12]],
    ]

    if diff == 1:
        anchors = [[0, 0], [0, -2], [W, 0], [W, -2]]
        budget = int(round((W * 750.0) / 1000.0) * 1000)
        tmax = int(round(18.0 + W * 0.42))
    elif diff == 2:
        anchors = [[0, 0], [0, -2], [W, 0], [W, -2], [0, -4], [W, -4]]
        budget = int(round((W * 820.0) / 1000.0) * 1000)
        tmax = int(round(18.0 + W * 0.38))
    else:
        anchors = [[0, 0], [0, -2], [W, 0], [W, -2], [0, -4], [W, -4]]
        budget = int(round((W * 1600.0) / 1000.0) * 1000)
        tmax = int(round(18.0 + W * 0.40))

    desc = f"{W} 米宽的河，两岸地面 y=0，水面 y=-8。"
    if rock is not None:
        rx, ry = _fmt_num(rock[0]), _fmt_num(rock[1])
        anchors.append([rx, ry])
        rock_poly = [
            [_fmt_num(rx - 1.6), -12],
            [_fmt_num(rx - 0.8), ry],
            [_fmt_num(rx + 0.8), ry],
            [_fmt_num(rx + 1.6), -12],
        ]
        solid.append(rock_poly)
        terrain.append(rock_poly)
        desc += f"河中 x={rx} 处有一块礁石，顶部 y={ry}，可当桥墩。"

    banned = ["spring", "hydraulic"] + sorted(extra_banned)

    return {
        "id": level_id,
        "name": f"难度 {diff}",
        "desc": desc,
        "budget": budget,
        "terrain": terrain,
        "solid": solid,
        "water_y": -8,
        "kill_y": -12,
        "anchors": anchors,
        "build_area": {"x": [-4, _fmt_num(W + 4)], "y": [-7, 10]},
        "spawn": {"left": -14, "right": _fmt_num(W + 14)},
        "finish": {"left": -8, "right": _fmt_num(W + 8)},
        "tmax": tmax,
        "banned": banned,
        "lights_allowed": False,
        "scenarios": scenarios,
    }


def sample_scenarios(diff: int, rng: random.Random) -> List[Dict[str, Any]]:
    def rt(lo: float, hi: float) -> float:
        return round(rng.uniform(lo, hi), 1)

    if diff == 1:
        if rng.random() < 0.5:
            s1 = {"name": "面包车 左→右", "vehicles": [{"type": "van", "from": "left", "t": rt(0.6, 1.2)}]}
            s2 = {"name": "轿车 右→左", "vehicles": [{"type": "car", "from": "right", "t": rt(0.6, 1.2)}]}
        else:
            s1 = {"name": "轿车 左→右", "vehicles": [{"type": "car", "from": "left", "t": rt(0.6, 1.2)}]}
            s2 = {"name": "面包车 右→左", "vehicles": [{"type": "van", "from": "right", "t": rt(0.6, 1.2)}]}
        pattern = rng.choice(["car_van", "van_car", "van_van", "opp_car_van"])
        t0 = rt(0.7, 1.2)
        gap = rt(0.7, 1.3)
        if pattern == "car_van":
            d = rng.choice(["left", "right"])
            s3 = {"name": "轿车+面包车 跟车", "vehicles": [{"type": "car", "from": d, "t": t0}, {"type": "van", "from": d, "t": round(t0 + gap, 1)}]}
        elif pattern == "van_car":
            d = rng.choice(["left", "right"])
            s3 = {"name": "面包车+轿车 跟车", "vehicles": [{"type": "van", "from": d, "t": t0}, {"type": "car", "from": d, "t": round(t0 + gap, 1)}]}
        elif pattern == "van_van":
            d = rng.choice(["left", "right"])
            s3 = {"name": "面包车+面包车 跟车", "vehicles": [{"type": "van", "from": d, "t": t0}, {"type": "van", "from": d, "t": round(t0 + gap, 1)}]}
        else:
            s3 = {"name": "轿车+面包车 对开", "vehicles": [{"type": "car", "from": "left", "t": t0}, {"type": "van", "from": "right", "t": round(t0 + rt(0.1, 0.7), 1)}]}
        return [s1, s2, s3]

    if diff == 2:
        t1 = rt(0.8, 1.3)
        t2 = round(t1 + rt(0.6, 1.1), 1)
        t3 = round(t1 + rt(0.2, 0.8), 1)
        if rng.random() < 0.5:
            s1 = {
                "name": "面包车车队",
                "vehicles": [
                    {"type": "van", "from": "left", "t": t1},
                    {"type": "van", "from": "left", "t": t2},
                    {"type": "van", "from": "right", "t": t3},
                ],
            }
        else:
            s1 = {
                "name": "面包车车队",
                "vehicles": [
                    {"type": "van", "from": "right", "t": t1},
                    {"type": "van", "from": "right", "t": t2},
                    {"type": "van", "from": "left", "t": t3},
                ],
            }
        a1 = rt(0.8, 1.3)
        a2 = round(a1 + rt(0.2, 0.6), 1)
        a3 = round(a1 + rt(1.2, 1.8), 1)
        a4 = round(a2 + rt(1.2, 1.8), 1)
        v_types = rng.choice(
            [
                ("car", "van", "van", "van"),
                ("van", "van", "car", "van"),
                ("car", "van", "van", "car"),
                ("van", "car", "van", "van"),
            ]
        )
        s2 = {
            "name": "对开车流",
            "vehicles": [
                {"type": v_types[0], "from": "left", "t": a1},
                {"type": v_types[1], "from": "right", "t": a2},
                {"type": v_types[2], "from": "left", "t": a3},
                {"type": v_types[3], "from": "right", "t": a4},
            ],
        }
        return [s1, s2]

    mass = rng.choice([4500, 5000, 5500, 6000])
    s1_t1 = rt(0.8, 1.4)
    s1_t2 = round(s1_t1 + rt(0.3, 0.9), 1)
    s1 = {
        "name": "卡车 左→右",
        "vehicles": [
            {"type": "truck", "from": "left", "t": s1_t1, "mass": mass},
            {"type": rng.choice(["car", "van"]), "from": "right", "t": s1_t2},
        ],
    }
    s2_t1 = rt(0.8, 1.3)
    s2_t2 = round(s2_t1 + rt(0.7, 1.2), 1)
    s2_t3 = round(s2_t2 + rt(0.2, 0.6), 1)
    s2_t4 = round(s2_t3 + rt(1.0, 1.7), 1)
    s2 = {
        "name": "卡车 右→左 + 车流",
        "vehicles": [
            {"type": "van", "from": "left", "t": s2_t1},
            {"type": "truck", "from": "right", "t": s2_t2, "mass": mass},
            {"type": "car", "from": "left", "t": s2_t3},
            {"type": "van", "from": "right", "t": s2_t4},
        ],
    }
    r1 = rt(0.8, 1.2)
    r2 = round(r1 + rt(0.1, 0.5), 1)
    r3 = round(r1 + rt(0.8, 1.3), 1)
    r4 = round(r2 + rt(0.9, 1.4), 1)
    r5 = round(r3 + rt(0.9, 1.5), 1)
    s3 = {
        "name": "早高峰",
        "vehicles": [
            {"type": "car", "from": "left", "t": r1},
            {"type": "car", "from": "right", "t": r2},
            {"type": "van", "from": "left", "t": r3},
            {"type": "van", "from": "right", "t": r4},
            {"type": rng.choice(["car", "van"]), "from": rng.choice(["left", "right"]), "t": r5},
        ],
    }
    return [s1, s2, s3]


# ---------------------------------------------------------------------------
# 2. Fast parametric structural solver using compiled rsijudge C++ simulator
# ---------------------------------------------------------------------------

def _dist(p1: List[float], p2: List[float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _point_in_poly(x: float, y: float, poly: List[List[float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1):
            inside = not inside
    return inside


def _point_invalid(
    x: float, y: float, anchors: List[List[float]], solids: List[List[List[float]]], build_area: Dict[str, Any]
) -> bool:
    if not (build_area["x"][0] <= x <= build_area["x"][1] and build_area["y"][0] <= y <= build_area["y"][1]):
        return True
    for ax, ay in anchors:
        if math.hypot(x - ax, y - ay) < 0.15:
            return True
    for poly in solids:
        if _point_in_poly(x, y, poly):
            return True
    return False


def _max_len_for(mat: str) -> float:
    return {"road": 2.5, "wood": 3.0, "steel": 6.0, "cable": 30.0}[mat]


def _pick_valid_mat(length: float, preferred: str, banned: Set[str], allow_cable_fallback: bool = False) -> Optional[str]:
    if preferred not in banned and 0.31 <= length <= _max_len_for(preferred) - 0.02:
        return preferred
    fallbacks = ("wood", "steel", "cable") if allow_cable_fallback else ("wood", "steel")
    for fb in fallbacks:
        if fb not in banned and 0.31 <= length <= _max_len_for(fb) - 0.02:
            return fb
    return None


def _build_warren_candidate(
    level: Dict[str, Any],
    N: int,
    h_mid: float,
    h_edge: float,
    side: str,  # "under", "over", "both", "lenticular"
    base_mat: str,
    pier_mat: str,
) -> Optional[Dict[str, Any]]:
    anchors = level["anchors"]
    solids = level["solid"]
    ba = level["build_area"]
    banned = set(level["banned"])
    W = anchors[2][0]
    dx = W / N
    if dx > 2.48 or dx < 0.35:
        return None

    nodes: List[List[float]] = []
    for k in range(1, N):
        nodes.append([round(k * dx, 4), 0.0])

    def coord(ref: Any) -> List[float]:
        if isinstance(ref, str):
            return anchors[int(ref[1:])]
        return nodes[ref]

    members: List[List[Any]] = []
    edge_set: Set[Tuple[str, str]] = set()

    def add_m(a: Any, b: Any, mat: str, allow_cable: bool = False) -> bool:
        if a == b:
            return False
        ka, kb = str(a), str(b)
        key = (ka, kb) if ka < kb else (kb, ka)
        if key in edge_set:
            return False
        L = _dist(coord(a), coord(b))
        if mat == "road":
            if not (0.31 <= L <= 2.49):
                return False
            use_mat = "road"
        else:
            use_mat = _pick_valid_mat(L, mat, banned, allow_cable_fallback=allow_cable)
            if use_mat is None:
                return False
        edge_set.add(key)
        members.append([a, b, use_mat])
        return True

    deck_refs: List[Any] = ["A0"] + list(range(N - 1)) + ["A2"]
    for i in range(N):
        if not add_m(deck_refs[i], deck_refs[i + 1], "road"):
            return None

    if side == "lenticular":
        # Official-style double parabolic chord aligned at deck nodes (super strong in pure wood!)
        # Nodes directly above and below deck nodes 0..N-2
        up_ids: List[int] = []
        lo_ids: List[int] = []
        for k in range(1, N):
            x = round(k * dx, 4)
            u = (x / W - 0.5) * 2.0
            h = round(h_mid * (1.0 - u * u), 4)
            h = max(0.65, h)
            # upper
            if _point_invalid(x, h, anchors, solids, ba):
                return None
            uid = len(nodes)
            nodes.append([x, h])
            up_ids.append(uid)
            # lower
            ly = -h
            if _point_invalid(x, ly, anchors, solids, ba):
                if len(anchors) >= 7:
                    ly = round(max(ly, anchors[6][1] + 0.45), 4)
                if _point_invalid(x, ly, anchors, solids, ba):
                    return None
            lid = len(nodes)
            nodes.append([x, ly])
            lo_ids.append(lid)
            # Vertical posts to deck node (k-1)
            add_m(k - 1, uid, base_mat)
            add_m(k - 1, lid, base_mat)

        # Upper & lower parabolic chords from A0/A2
        add_m("A0", up_ids[0], base_mat)
        add_m(up_ids[-1], "A2", base_mat)
        add_m("A0", lo_ids[0], base_mat)
        add_m(lo_ids[-1], "A2", base_mat)
        add_m("A1", lo_ids[0], pier_mat)
        add_m("A3", lo_ids[-1], pier_mat)
        for i in range(len(up_ids) - 1):
            add_m(up_ids[i], up_ids[i + 1], base_mat)
            add_m(lo_ids[i], lo_ids[i + 1], base_mat)
            # Alternating Warren diagonals to form rigid triangles
            if i % 2 == 0:
                add_m(up_ids[i], i + 1, base_mat)
                add_m(lo_ids[i], i + 1, base_mat)
            else:
                add_m(i, up_ids[i + 1], base_mat)
                add_m(i, lo_ids[i + 1], base_mat)

        # Mid-river rock pier A6 if present
        if len(anchors) >= 7:
            rx = anchors[6][0]
            for tid in sorted(lo_ids, key=lambda idx: abs(nodes[idx][0] - rx))[:3]:
                add_m("A6", tid, pier_mat)
            for did in sorted(range(N - 1), key=lambda idx: abs(nodes[idx][0] - rx))[:2]:
                add_m("A6", did, pier_mat)
        return {"nodes": nodes, "members": members}

    def add_chord(sign: float) -> List[int]:
        chord_ids: List[int] = []
        for i in range(N):
            x = round((i + 0.5) * dx, 4)
            u = (x / W - 0.5) * 2.0
            y = round(sign * (h_edge + (h_mid - h_edge) * (1.0 - u * u)), 4)
            if _point_invalid(x, y, anchors, solids, ba):
                if sign < 0 and len(anchors) >= 7:
                    y = round(max(y, anchors[6][1] + 0.45), 4)
                if _point_invalid(x, y, anchors, solids, ba):
                    return []
            nid = len(nodes)
            nodes.append([x, y])
            chord_ids.append(nid)
            add_m(deck_refs[i], nid, base_mat)
            add_m(nid, deck_refs[i + 1], base_mat)
        for i in range(len(chord_ids) - 1):
            add_m(chord_ids[i], chord_ids[i + 1], base_mat)
        return chord_ids

    lower_ids: List[int] = []
    upper_ids: List[int] = []
    if side in ("under", "both"):
        lower_ids = add_chord(-1.0)
        if not lower_ids:
            return None
        add_m("A1", lower_ids[0], pier_mat)
        add_m("A3", lower_ids[-1], pier_mat)
        if len(anchors) >= 6:
            add_m("A4", lower_ids[0], pier_mat)
            add_m("A5", lower_ids[-1], pier_mat)
            if len(lower_ids) > 2:
                add_m("A4", lower_ids[1], pier_mat)
                add_m("A5", lower_ids[-2], pier_mat)

    if side in ("over", "both"):
        upper_ids = add_chord(+1.0)
        if not upper_ids:
            return None
        if side == "over":
            add_m("A1", deck_refs[1], pier_mat)
            add_m("A3", deck_refs[-2], pier_mat)
            if len(anchors) >= 6 and len(deck_refs) >= 4:
                add_m("A4", deck_refs[1], pier_mat)
                add_m("A5", deck_refs[-2], pier_mat)

    if len(anchors) >= 7:
        rx = anchors[6][0]
        targets = lower_ids if lower_ids else list(range(N - 1))
        for tid in sorted(targets, key=lambda idx: abs(nodes[idx][0] - rx))[:3]:
            add_m("A6", tid, pier_mat)
        for did in sorted(range(N - 1), key=lambda idx: abs(nodes[idx][0] - rx))[:2]:
            add_m("A6", did, pier_mat)

    return {"nodes": nodes, "members": members}


def solve_level_reference(env: Env, level: Dict[str, Any]) -> Optional[Tuple[float, Dict[str, Any]]]:
    """Search over clean parametric bridge topologies and load-driven upgrades using C++ sim."""
    anchors = level["anchors"]
    W = anchors[2][0]
    banned = set(level["banned"])
    budget = level["budget"]
    has_rock = len(anchors) >= 7

    wood_ok = "wood" not in banned
    steel_ok = "steel" not in banned

    n_min = math.ceil(W / 2.42)
    n_candidates = sorted(set([n_min, n_min + 1]))

    configs: List[Tuple[int, float, float, str, str, str]] = []
    if W <= 16.2 and wood_ok:
        for N in n_candidates:
            for h_mid, h_edge in [(0.85, 0.35), (1.3, 0.5), (1.8, 0.6)]:
                configs.append((N, h_mid, h_edge, "under", "wood", "wood"))
                configs.append((N, h_mid, h_edge, "over", "wood", "wood"))
    elif not steel_ok:
        # Steel banned: lenticular + double-chord wood trusses (mirrors train_056 / train_061!)
        for N in sorted(set([math.ceil(W / 2.0), math.ceil(W / 1.85), math.ceil(W / 2.2)])):
            for h_mid in (1.9, 2.5, 3.1):
                configs.append((N, h_mid, 0.7, "lenticular", "wood", "wood"))
                configs.append((N, h_mid, 0.8, "both", "wood", "wood"))
    elif not wood_ok:
        for N in n_candidates:
            for h_mid, h_edge in [(1.5, 0.9), (2.1, 1.1), (2.7, 1.2)]:
                configs.append((N, h_mid, h_edge, "over", "steel", "steel"))
                configs.append((N, h_mid, h_edge, "under", "steel", "steel"))
    else:
        heights = [(1.6, 0.7), (2.2, 0.9), (2.8, 1.0)] if not has_rock else [(1.4, 0.8), (1.9, 1.0), (2.5, 1.1)]
        for N in n_candidates:
            for h_mid, h_edge in heights:
                # Try wood piers first on Diff 2 for low ref_cost, steel piers for heavier spans
                configs.append((N, h_mid, h_edge, "under", "wood", "wood" if W < 24.0 else "steel"))
                configs.append((N, h_mid, h_edge, "over", "wood", "wood" if W < 24.0 else "steel"))
        if W >= 20.0:
            for N in n_candidates:
                configs.append((N, 2.0, 1.1, "under", "wood", "steel"))
                configs.append((N, 2.0, 1.1, "over", "wood", "steel"))
        if W >= 24.0:
            for N in n_candidates:
                configs.append((N, 2.0, 1.2, "over", "steel", "steel"))
                configs.append((N, 2.0, 1.2, "under", "steel", "steel"))

    best: Optional[Tuple[float, Dict[str, Any]]] = None

    for N, h_mid, h_edge, side, base_mat, pier_mat in configs:
        design = _build_warren_candidate(level, N, h_mid, h_edge, side, base_mat, pier_mat)
        if design is None:
            continue
        task = env.task({"level": level})
        chk = json.loads(task.call_tool("check", {"design": design}))
        if not chk.get("legal"):
            continue
        if best is not None and chk["cost"] >= best[0] * 1.10:
            continue

        cur = design
        for _ in range(5):
            res = json.loads(task.call_tool("run", {"design": cur}))
            if not res.get("legal"):
                break
            cost = float(res["cost"])
            if res.get("passed"):
                if best is None or cost < best[0]:
                    best = (cost, json.loads(json.dumps(cur)))
                if wood_ok:
                    hot = set()
                    for sc in res.get("scenarios", []):
                        for pm in sc.get("peak_members", []):
                            if pm.get("load_ratio") is None or pm.get("load_ratio", 0) >= 0.40:
                                hot.add(pm["member"])
                    downgraded = json.loads(json.dumps(cur))
                    changed = False
                    for idx, m in enumerate(downgraded["members"]):
                        if idx not in hot and m[2] == "steel":
                            p1 = anchors[int(m[0][1:])] if isinstance(m[0], str) else downgraded["nodes"][m[0]]
                            p2 = anchors[int(m[1][1:])] if isinstance(m[1], str) else downgraded["nodes"][m[1]]
                            if _dist(p1, p2) <= 2.95:
                                m[2] = "wood"
                                changed = True
                    if changed:
                        res2 = json.loads(task.call_tool("run", {"design": downgraded}))
                        if res2.get("legal") and res2.get("passed"):
                            c2 = float(res2["cost"])
                            if c2 < best[0]:
                                best = (c2, downgraded)
                break

            if not steel_ok:
                break
            to_upgrade = set()
            for sc in res.get("scenarios", []):
                for pm in sc.get("peak_members", []):
                    if pm.get("broken") or (pm.get("load_ratio") or 0) >= 0.88:
                        to_upgrade.add(pm["member"])
            nxt = json.loads(json.dumps(cur))
            upgraded = 0
            for idx in to_upgrade:
                if 0 <= idx < len(nxt["members"]) and nxt["members"][idx][2] == "wood":
                    nxt["members"][idx][2] = "steel"
                    upgraded += 1
            if upgraded == 0:
                break
            chk2 = json.loads(task.call_tool("check", {"design": nxt}))
            if not chk2.get("legal") or chk2["cost"] > budget * 0.82:
                break
            cur = nxt

    if best is None:
        return None
    if best[0] > budget * 0.78:
        return None
    return best


# ---------------------------------------------------------------------------
# 3. Worker wrapper & stratified generation pipeline
# ---------------------------------------------------------------------------

_WORKER_ENV: Optional[Env] = None


def _init_worker(data_dir: str) -> None:
    global _WORKER_ENV
    _WORKER_ENV = Env("bridge", mode="train", data_dir=data_dir, record=False)


def _solve_worker(payload: Tuple[Dict[str, Any], Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    level, meta = payload
    assert _WORKER_ENV is not None
    solved = solve_level_reference(_WORKER_ENV, level)
    if solved is None:
        return None
    ref_cost, ref_design = solved
    return {
        "task_id": level["id"],
        "level": level,
        "ref_cost": round(ref_cost, 2),
        "reference": ref_design,
        "synth_meta": meta,
    }


def _geom_key(level: Dict[str, Any]) -> Tuple[Any, ...]:
    W = round(float(level["anchors"][2][0]), 2)
    rock = (round(float(level["anchors"][6][0]), 2), round(float(level["anchors"][6][1]), 2)) if len(level["anchors"]) >= 7 else None
    extra_b = tuple(sorted(set(level.get("banned") or []) - {"spring", "hydraulic"}))
    return (level["name"], W, rock, extra_b)


def _val_leak_key(level: Dict[str, Any]) -> Tuple[Any, ...]:
    W_q = round(float(level["anchors"][2][0]) * 4.0) / 4.0
    has_rock = len(level["anchors"]) >= 7
    extra_b = tuple(sorted(set(level.get("banned") or []) - {"spring", "hydraulic"}))
    return (level["name"], W_q, has_rock, extra_b)


def build_candidate_pool(
    n_diff1: int,
    n_diff2: int,
    n_diff3: int,
    oversample_factor: float,
    seed: int,
    forbidden_exact: Set[Tuple[Any, ...]],
    forbidden_val_coarse: Set[Tuple[Any, ...]],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    rng = random.Random(seed)
    seen_geom: Set[Tuple[Any, ...]] = set(forbidden_exact)
    seen_full: Set[Tuple[Any, ...]] = set()
    candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    seq_id = 1

    def try_add(diff: int, W: float, rock: Optional[Tuple[float, float]], extra_banned: List[str], rock_zone: str, allow_multi_scen: bool = False) -> bool:
        nonlocal seq_id
        scenarios = sample_scenarios(diff, rng)
        lvl_id = f"synth_{seq_id:04d}"
        level = build_level_dict(lvl_id, diff, W, rock, extra_banned, scenarios)
        gk = _geom_key(level)
        vk = _val_leak_key(level)
        if vk in forbidden_val_coarse or gk in forbidden_exact:
            return False
        scen_sig = tuple((s["name"], tuple((v["type"], v["from"], v.get("mass")) for v in s["vehicles"])) for s in scenarios)
        fk = (gk, scen_sig)
        if fk in seen_full:
            return False
        if not allow_multi_scen and gk in seen_geom:
            return False
        seen_geom.add(gk)
        seen_full.add(fk)
        meta = {
            "difficulty": diff,
            "span": W,
            "has_rock": rock is not None,
            "rock_zone": rock_zone,
            "rock_y": rock[1] if rock else None,
            "extra_banned": extra_banned,
        }
        candidates.append((level, meta))
        seq_id += 1
        return True

    def sample_span(w_lo: float, w_hi: float, idx: int, total: int, fine_step: bool = False) -> float:
        # Stratified across full range, mixing official 0.25m grid with 0.05m/0.1m off-grid spans
        frac = ((idx % max(1, total)) + rng.random()) / max(1, total)
        w_raw = w_lo + frac * (w_hi - w_lo)
        r = rng.random()
        if fine_step:
            if r < 0.30:
                W = round(round(w_raw * 4.0) / 4.0, 2)
            elif r < 0.65:
                W = round(w_raw, 1)
            else:
                W = round(round(w_raw * 20.0) / 20.0, 2)
        else:
            W = round(round(w_raw * 4.0) / 4.0, 2) if r < 0.55 else round(w_raw, 1)
        return max(w_lo, min(w_hi, W))

    # --- Difficulty 1 (no rock, 10.0-16.0m, 0.05m/0.1m/0.25m unique spans) ---
    d1_target = int(math.ceil(n_diff1 * oversample_factor))
    created = 0
    for attempt in range(d1_target * 40):
        if created >= d1_target:
            break
        extra_banned = ["wood"] if rng.random() < 0.12 else []
        # After exhausting ~120 unique spans, allow a second distinct scenario pattern per span
        allow_multi = attempt > d1_target * 10
        W = sample_span(10.0, 16.0, attempt, d1_target, fine_step=True)
        if try_add(1, W, None, extra_banned, "none", allow_multi_scen=allow_multi):
            created += 1

    # --- Difficulty 2 (explicit 50% no-rock + 50% rock, 16.0-24.0m) ---
    d2_total = int(math.ceil(n_diff2 * oversample_factor))
    d2_norock_target = d2_total // 2
    d2_rock_target = d2_total - d2_norock_target

    # 2a. No-rock Diff 2 (includes steel-banned on 16.0-18.5m)
    created = 0
    for attempt in range(d2_norock_target * 50):
        if created >= d2_norock_target:
            break
        r_ban = rng.random()
        if r_ban < 0.22:
            extra_banned = ["steel"]
            W = sample_span(16.0, 18.5, attempt, max(1, d2_norock_target // 4), fine_step=True)
        elif r_ban < 0.30:
            extra_banned = ["wood"]
            W = sample_span(16.0, 24.0, attempt, d2_norock_target, fine_step=True)
        else:
            extra_banned = []
            W = sample_span(16.0, 24.0, attempt, d2_norock_target, fine_step=True)
        allow_multi = attempt > d2_norock_target * 15
        if try_add(2, W, None, extra_banned, "none", allow_multi_scen=allow_multi):
            created += 1

    # 2b. Rock Diff 2 (includes steel-banned on 16.5-22.0m with rock pier!)
    created = 0
    for attempt in range(d2_rock_target * 30):
        if created >= d2_rock_target:
            break
        r_ban = rng.random()
        if r_ban < 0.25:
            extra_banned = ["steel"]
            W = sample_span(16.5, 22.0, attempt, d2_rock_target, fine_step=False)
        elif r_ban < 0.32:
            extra_banned = ["wood"]
            W = sample_span(16.0, 24.0, attempt, d2_rock_target, fine_step=False)
        else:
            extra_banned = []
            W = sample_span(16.0, 24.0, attempt, d2_rock_target, fine_step=False)
        zone_idx = created % 3
        r_lo, r_hi, rock_zone = [(0.35, 0.45, "left"), (0.45, 0.55, "center"), (0.55, 0.65, "right")][zone_idx]
        rx = round(round(W * rng.uniform(r_lo, r_hi) * 4.0) / 4.0, 2)
        ry = rng.choice([-2, -2, -2.5, -3, -3, -3.5, -4, -4])
        if try_add(2, W, (rx, ry), extra_banned, rock_zone, allow_multi_scen=False):
            created += 1

    # --- Difficulty 3 (100% rock, 24.0-30.0m, includes ~25% wood-banned) ---
    d3_target = int(math.ceil(n_diff3 * oversample_factor))
    created = 0
    for attempt in range(d3_target * 30):
        if created >= d3_target:
            break
        extra_banned = ["wood"] if rng.random() < 0.25 else []
        W = sample_span(24.0, 30.0, attempt, d3_target, fine_step=False)
        zone_idx = created % 3
        r_lo, r_hi, rock_zone = [(0.35, 0.45, "left"), (0.45, 0.55, "center"), (0.55, 0.65, "right")][zone_idx]
        rx = round(round(W * rng.uniform(r_lo, r_hi) * 4.0) / 4.0, 2)
        ry = rng.choice([-2, -2, -2.5, -3, -3, -3.5, -4, -4])
        if try_add(3, W, (rx, ry), extra_banned, rock_zone, allow_multi_scen=False):
            created += 1

    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diverse, C++-verified synthetic bridge levels.")
    parser.add_argument("--n-diff1", type=int, default=200)
    parser.add_argument("--n-diff2", type=int, default=400)
    parser.add_argument("--n-diff3", type=int, default=400)
    parser.add_argument("--oversample", type=float, default=1.7, help="Oversample multiplier before C++ filtering")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 12))
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/synthetic")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/bridge")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    train_rows = [json.loads(l) for l in (args.data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_path = ROOT / "data/splits/val_15.jsonl"
    val_rows = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()] if val_path.exists() else []

    forbidden_exact = {_geom_key(r["level"]) for r in train_rows}
    forbidden_val_coarse = {_val_leak_key(r["level"]) for r in val_rows}

    targets = {1: args.n_diff1, 2: args.n_diff2, 3: args.n_diff3}
    print(f"[gen] Building stratified candidate pool (targets={targets}, oversample={args.oversample})...", flush=True)
    candidates = build_candidate_pool(
        args.n_diff1, args.n_diff2, args.n_diff3, args.oversample, args.seed, forbidden_exact, forbidden_val_coarse
    )
    print(f"[gen] Candidate pool size={len(candidates)}. Running C++ physics solver with {args.workers} workers...", flush=True)

    solved_by_diff: Dict[int, List[Dict[str, Any]]] = {1: [], 2: [], 3: []}
    failed_by_diff: Dict[int, int] = {1: 0, 2: 0, 3: 0}

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.data_dir),),
    ) as pool:
        futs = {pool.submit(_solve_worker, item): item[1]["difficulty"] for item in candidates}
        done = 0
        for fut in as_completed(futs):
            diff = futs[fut]
            res = fut.result()
            done += 1
            if res is not None:
                solved_by_diff[diff].append(res)
            else:
                failed_by_diff[diff] += 1
            if done % 150 == 0 or done == len(candidates):
                counts = {d: len(solved_by_diff[d]) for d in (1, 2, 3)}
                print(
                    f"[gen] progress {done}/{len(candidates)} | solved={counts} | filtered={failed_by_diff} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    final_rows: List[Dict[str, Any]] = []
    rng = random.Random(args.seed + 999)
    for d in (1, 2, 3):
        pool_d = solved_by_diff[d]
        rng.shuffle(pool_d)
        banned_d = [r for r in pool_d if r["synth_meta"]["extra_banned"]]
        normal_d = [r for r in pool_d if not r["synth_meta"]["extra_banned"]]
        need = targets[d]
        keep_banned = banned_d[: int(need * 0.28)]
        keep_normal = normal_d[: need - len(keep_banned)]
        picked = keep_banned + keep_normal
        if len(picked) < need:
            # Top up if one bucket ran slightly short
            rem = [r for r in pool_d if r not in picked]
            picked.extend(rem[: need - len(picked)])
        picked.sort(key=lambda r: (r["synth_meta"]["span"], r["task_id"]))
        final_rows.extend(picked)

    for idx, r in enumerate(final_rows, start=1):
        new_id = f"synth_{idx:04d}"
        r["task_id"] = new_id
        r["level"]["id"] = new_id

    out_jsonl = args.out_dir / "synth_levels.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")

    unique_geoms = len({_geom_key(r["level"]) for r in final_rows})
    overlap_train = sum(1 for r in final_rows if _geom_key(r["level"]) in forbidden_exact)
    overlap_val = sum(1 for r in final_rows if _val_leak_key(r["level"]) in forbidden_val_coarse)

    by_diff_stats = {}
    for d in (1, 2, 3):
        grp = [r for r in final_rows if r["synth_meta"]["difficulty"] == d]
        if not grp:
            continue
        spans = [r["synth_meta"]["span"] for r in grp]
        ratios = [r["ref_cost"] / r["level"]["budget"] for r in grp]
        bans = collections.Counter(tuple(r["synth_meta"]["extra_banned"]) for r in grp)
        zones = collections.Counter(r["synth_meta"]["rock_zone"] for r in grp)
        by_diff_stats[f"难度 {d}"] = {
            "count": len(grp),
            "span_range": [min(spans), max(spans)],
            "unique_spans": len(set(spans)),
            "rock_zones": dict(zones),
            "extra_banned": {str(list(k)): v for k, v in bans.items()},
            "ref_budget_ratio": {
                "min": round(min(ratios), 3),
                "avg": round(sum(ratios) / len(ratios), 3),
                "max": round(max(ratios), 3),
            },
        }

    stats = {
        "total_generated": len(final_rows),
        "unique_geometry_keys": unique_geoms,
        "duplicates": len(final_rows) - unique_geoms,
        "overlap_with_official_train": overlap_train,
        "overlap_with_val15_coarse": overlap_val,
        "filtered_unsolvable_by_diff": failed_by_diff,
        "elapsed_s": round(time.time() - t0, 2),
        "by_difficulty": by_diff_stats,
    }
    (args.out_dir / "synth_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SYNTHETIC DATASET AUDIT ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
