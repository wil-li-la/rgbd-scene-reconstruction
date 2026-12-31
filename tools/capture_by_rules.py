"""Drive the second-floor capture with keyboard actions only, following my
capture rules, and write the captured sensor poses as a (N,7)
trajectory for `load.py --trajectory ... --fps 1`.

Rules:
  1. at least one big furniture piece (>= --min-furniture-frac of the image)
     in every captured frame; doors, pictures, curtains do not count.
     Relaxed: where no furniture is visible within the allowed a/d nudge
     (hallways), take the view with the most structure (distinct objects
     other than wall/floor/ceiling) instead
  2. capture at least every 0.4 m (w x2) or 18 deg (a/d x3)
  3. turn in place only if furniture stays in view, otherwise turn while walking
  4. avoid frames where most of the valid depth is closer than 1 m.
     Relaxed: exempt in doorways (agent within --doorway-clearance of an
     obstacle and a door in view), where it cannot be avoided
  5. every room, seen from at least two sides: walk to each room's most open
     point and sweep in place across the widest arc of headings that keeps
     furniture in view (rule 3); the walk in and out adds the other sides.
     Checked afterwards with tools/floor_coverage.py
  6. go where the rooms are; do not avoid or seek the uncertainty zones
  7. --fps 1 time base; inside a zone take 4 captures per spot (standing
     still) so the flicker gives a choice of lighting
  8. keyboard moves only: w/s 0.2 m, a/d 6 deg (config actuation)
  9. not too close: the median depth of every frame is at least
     --min-median-depth (no zoomed-in walls or door frames), doorways included.
     If the view is too close, step back with s (up to 2 presses)

The agent is stepped through habitat's own actions (with navmesh collision),
so every pose is reachable by pressing keys. Before each capture, if the
view breaks rule 1 or 4, the planner tries up to --max-nudge a/d presses
each way and keeps the first view that passes (the nudge is part of the
key log). Frames that still fail are kept and reported.

    pixi run -e habitat python tools/capture_by_rules.py \
        --out trajectories/sf_rules.npy --report trajectories/sf_rules_report.json
"""

import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "packages", "simulator"))
import habitat_sim  # noqa: E402
from simulator.engine import Engine  # noqa: E402

FURNITURE = {
    "bathtub", "base-cabinet", "beanbag", "bed", "bench", "cabinet", "chair",
    "comforter", "countertop", "desk", "major-appliance", "nightstand",
    "refrigerator", "rack", "shelf", "shower-stall", "sink", "sofa", "stool",
    "table", "toilet", "tv-stand", "wall-cabinet", "wardrobe",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/second_floor.yaml")
    p.add_argument("--semantic-info", default="replica_v1/apartment_0/habitat/info_semantic.json")
    p.add_argument("--out", default="trajectories/sf_rules.npy")
    p.add_argument("--report", default="trajectories/sf_rules_report.json")
    p.add_argument("--rooms", type=int, default=12, help="room clusters to visit")
    p.add_argument("--capture-dist", type=float, default=0.4)
    p.add_argument("--capture-turn", type=float, default=18.0)
    p.add_argument("--min-furniture-frac", type=float, default=0.01,
                   help="a furniture instance counts when it covers this share of the image")
    p.add_argument("--near-depth", type=float, default=1.0)
    p.add_argument("--near-frac", type=float, default=0.5)
    p.add_argument("--min-median-depth", type=float, default=0.8)
    p.add_argument("--zone-copies", type=int, default=4)
    p.add_argument("--max-nudge", type=int, default=3, help="a/d presses tried each way")
    p.add_argument("--doorway-clearance", type=float, default=0.25,
                   help="rule 4 is exempt where the agent is this close to an obstacle (m)")
    p.add_argument("--walk-turn-limit", type=float, default=60.0,
                   help="above this heading error the agent turns before walking")
    p.add_argument("--min-y", type=float, default=1.3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["display"]["show_birdseye"] = False
    cfg["marker"]["enabled"] = False
    cfg["output"]["save_semantic"] = True       # planning only; the capture itself does not save it
    eng = Engine(cfg)
    sim, agent, pf = eng.sim, eng.agent, eng.sim.pathfinder
    pf.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    info = json.load(open(args.semantic_info))
    id2label = np.array(info["id_to_label"])
    names = {c["id"]: c["name"] for c in info["classes"]}
    furn_cls = np.array(sorted(k for k, v in names.items() if v in FURNITURE))
    door_cls = next(k for k, v in names.items() if v == "door")
    plain_cls = np.array(sorted(k for k, v in names.items() if v in ("wall", "floor", "ceiling"))
                         + [-1, 0])
    zones = cfg["uncertainties"]["zones"]
    turn_step = float(cfg["agent"]["turn_left"])

    # ---------- views and rule checks ----------
    def view():
        o = sim.get_sensor_observations()
        sem, depth = o["semantic_sensor"], o["depth_sensor"]
        lab = id2label[np.clip(sem, 0, len(id2label) - 1)]
        ids, cnt = np.unique(sem[np.isin(lab, furn_cls)], return_counts=True)
        n_furn = int((cnt >= args.min_furniture_frac * sem.size).sum())
        sids, scnt = np.unique(sem[~np.isin(lab, plain_cls)], return_counts=True)
        structure = int((scnt >= 0.005 * sem.size).sum())
        valid = depth > 0
        near = float((depth[valid] < args.near_depth).mean()) if valid.any() else 1.0
        median = float(np.median(depth[valid])) if valid.any() else 0.0
        door = bool((lab == door_cls).mean() >= 0.02)
        return {"furniture": n_furn, "structure": structure, "near_frac": near, "door": door,
                "median_depth": median}

    def doorway():
        return (pf.distance_to_closest_obstacle(agent.get_state().position, 1.0) < args.doorway_clearance
                and view()["door"])

    def rule4_ok(v, at_doorway):
        return at_doorway or v["near_frac"] <= args.near_frac

    def score(v, at_doorway):
        """Rank candidate views: rule 9, rule 4, then furniture, then structure."""
        return (v["median_depth"] >= args.min_median_depth, rule4_ok(v, at_doorway),
                v["furniture"] >= 1, v["furniture"], v["structure"])

    def yaw():
        r = agent.get_state().rotation
        return np.degrees(2 * np.arctan2(r.y, r.w))

    def pos():
        return np.array(agent.get_state().position)

    def in_zone(p):
        return any(np.hypot(p[0] - z["center"][0], p[2] - z["center"][1]) <= z["radius"] for z in zones)

    keys, frames, checks = [], [], []
    last = {"pos": pos(), "yaw": yaw(), "w": 0}
    state = {"turning_in_place": False}
    w_per_capture = int(round(args.capture_dist / float(cfg["agent"]["move_forward"])))

    def raw_press(k):
        action = {"w": "move_forward", "s": "move_backward", "a": "turn_left", "d": "turn_right"}[k]
        sim.step(action)
        keys.append(k)
        if k in "ws":
            last["w"] += 1

    def press(k, reason):
        # Rule 2 invariant: if this key would take us past 0.4 m / 18 deg since
        # the last capture, press c first.
        t_after = abs(wrap(yaw() + (turn_step if k == "a" else -turn_step if k == "d" else 0)
                           - last["yaw"]))
        if (k in "ws" and last["w"] + 1 > w_per_capture) or (
                k in "ad" and t_after > args.capture_turn + 1e-6):
            capture(reason)
        raw_press(k)

    def capture(reason):
        # Rules 1/4: before pressing c, try a/d nudges (only while walking,
        # never past the rule-2 turn budget) and keep the best view.
        at_door = doorway()
        v = view()
        if reason == "walk" and not (rule4_ok(v, at_door) and v["furniture"] >= 1
                                     and v["median_depth"] >= args.min_median_depth):
            base = 0
            best = (score(v, at_door), 0)
            for n in range(1, args.max_nudge + 1):
                for sgn, k, back in ((1, "a", "d"), (-1, "d", "a")):
                    if abs(wrap(yaw() + sgn * n * turn_step - last["yaw"])) > args.capture_turn + 1e-6:
                        continue
                    for _ in range(n):
                        raw_press(k)
                    sc = score(view(), at_door)
                    if sc > best[0]:
                        best = (sc, sgn * n)
                    for _ in range(n):
                        raw_press(back)
            if best[1]:
                k = "a" if best[1] > 0 else "d"
                for _ in range(abs(best[1])):
                    raw_press(k)
                v = view()
        if v["median_depth"] < args.min_median_depth:
            # Rule 9: back off with s (up to 2 presses); undo with w if it does not help.
            for n in (1, 2):
                before = pos()
                raw_press("s")
                if np.linalg.norm((pos() - before)[[0, 2]]) < 0.05:
                    break                                  # blocked behind
                v2 = view()
                if v2["median_depth"] >= args.min_median_depth:
                    v = v2
                    break
            else:
                for _ in range(2):
                    raw_press("w")
                v = view()
        p = pos()
        copies = args.zone_copies if in_zone(p) else 1
        sst = agent.get_state().sensor_states["color_sensor"]
        for c in range(copies):
            keys.append("c")
            frames.append([*sst.position, sst.rotation.w, sst.rotation.x, sst.rotation.y, sst.rotation.z])
            checks.append({**v, "reason": reason, "zone_copy": c, "in_place_turn": state["turning_in_place"],
                           "doorway": bool(at_door), "x": float(p[0]), "z": float(p[2])})
        last["pos"], last["yaw"], last["w"] = p, yaw(), 0

    def maybe_capture(reason):
        # Count key presses, not straight-line distance: on a walking turn two
        # 0.2 m steps cover a chord just under 0.4 m.
        t = abs(wrap(yaw() - last["yaw"]))
        if last["w"] >= w_per_capture or t >= args.capture_turn - 1e-6:
            capture(reason)

    def geo_path(a, b):
        sp = habitat_sim.ShortestPath()
        sp.requested_start, sp.requested_end = a, b
        return [np.array(q) for q in sp.points] if pf.find_path(sp) else []

    def lookahead(path, dist=0.8):
        acc, prev = 0.0, path[0]
        for q in path[1:]:
            seg = np.linalg.norm((q - prev)[[0, 2]])
            if acc + seg >= dist:
                return prev + (q - prev) * (dist - acc) / max(seg, 1e-9)
            acc += seg
            prev = q
        return path[-1]

    def go_to(target, reach=0.3, max_steps=600):
        stuck = 0
        for _ in range(max_steps):
            p = pos()
            if np.linalg.norm((target - p)[[0, 2]]) < reach:
                return True
            path = geo_path(p, target)
            if len(path) < 2:
                return False
            la = lookahead(path)
            d = (la - p)[[0, 2]]
            want = np.degrees(np.arctan2(-d[0], -d[1]))
            diff = wrap(want - yaw())
            if abs(diff) > turn_step:                   # dead-band: no a/d twitching
                press("a" if diff > 0 else "d", "turn" if abs(diff) > args.walk_turn_limit else "walk")
                if abs(diff) > args.walk_turn_limit:
                    # Big turn: in place (rule-3 compliance is reported, since
                    # stepping blind into a wall just gets the agent stuck).
                    state["turning_in_place"] = True
                    maybe_capture("turn")
                    continue
            state["turning_in_place"] = False
            before = pos()
            press("w", "walk")
            moved = np.linalg.norm((pos() - before)[[0, 2]])
            stuck = stuck + 1 if moved < 0.05 else 0
            if stuck > 8:
                return False
            maybe_capture("walk")
        return False

    # ---------- room tour (same clustering idea as attempt 1, no spins) ----------
    start = np.array(pf.snap_point(agent.get_state().position))
    island = pf.get_island(start)
    pts = np.array([pf.get_random_navigable_point(island_index=island) for _ in range(6000)])
    pts = pts[pts[:, 1] > args.min_y]
    c = pts[rng.choice(len(pts), args.rooms, replace=False)][:, [0, 2]]
    for _ in range(50):
        lab = np.argmin(((pts[:, None, [0, 2]] - c[None]) ** 2).sum(-1), axis=1)
        c = np.array([pts[lab == j][:, [0, 2]].mean(0) if np.any(lab == j) else c[j] for j in range(len(c))])
    clear = np.array([pf.distance_to_closest_obstacle(q, 2.0) for q in pts])
    rooms = []
    for j in range(len(c)):
        idx = np.flatnonzero(lab == j)
        rooms.append(np.array(pf.snap_point(pts[idx[np.argmax(clear[idx])]])))

    def look_around():
        """Sweep in place across the widest arc of headings with furniture in
        view (probing headings is planning only; nothing is captured)."""
        n = int(round(360 / turn_step))
        st = agent.get_state()
        has = []
        for _ in range(n):
            v = view()
            has.append(v["furniture"] >= 1 and v["median_depth"] >= args.min_median_depth)
            sim.step("turn_left")
        agent.set_state(st)
        if not any(has):
            return
        # widest circular run of True, as (start offset, length) in a-presses
        best, run_start = (0, 0), None
        for i in range(2 * n):
            if has[i % n]:
                run_start = i if run_start is None else run_start
                length = min(i - run_start + 1, n)
                if length > best[1]:
                    best = (run_start % n, length)
            else:
                run_start = None
        start_off, length = best
        # Turn to the arc's nearer end (with furniture in view, so in place is fine),
        # then sweep across it.
        to_start = start_off if start_off <= n // 2 else start_off - n
        to_end = start_off + length - 1
        to_end = to_end if to_end <= n // 2 else to_end - n
        if abs(to_end) < abs(to_start):
            first, sweep_key = to_end, "d"
        else:
            first, sweep_key = to_start, "a"
        state["turning_in_place"] = True
        for _ in range(abs(first)):
            press("a" if first > 0 else "d", "turn")
            maybe_capture("turn")
        for _ in range(length - 1):
            press(sweep_key, "turn")
            maybe_capture("turn")
        state["turning_in_place"] = False

    def gdist(a, b):
        sp = habitat_sim.ShortestPath()
        sp.requested_start, sp.requested_end = a, b
        return sp.geodesic_distance if pf.find_path(sp) else np.inf

    order, cur, left = [], start, list(range(len(rooms)))
    while left:
        j = min(left, key=lambda i: gdist(cur, rooms[i]))
        order.append(j)
        left.remove(j)
        cur = rooms[j]

    capture("start")
    reached = []
    for j in order:
        reached.append(bool(go_to(rooms[j])))
        look_around()

    frames = np.asarray(frames, dtype=np.float32)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, frames)

    # ---------- rule report ----------
    fur = np.array([c["furniture"] for c in checks])
    near = np.array([c["near_frac"] for c in checks])
    inplace = np.array([c["in_place_turn"] for c in checks])
    spots = [c for c in checks if c["zone_copy"] == 0]
    dp = np.linalg.norm(np.diff(frames[:, [0, 2]], axis=0), axis=1)
    yaws = np.degrees(2 * np.arctan2(frames[:, 5], frames[:, 3]))
    dy = np.abs(wrap(np.diff(yaws)))
    report = {
        "frames": int(len(frames)), "spots": len(spots), "keys": "".join(keys),
        "key_counts": {k: keys.count(k) for k in "wsadc"},
        "rooms_reached": f"{sum(reached)}/{len(reached)}",
        "rule1_frames_with_furniture>=1": int((fur >= 1).sum()),
        "rule1_frames_without_furniture_(hallway_structure_used)": int((fur < 1).sum()),
        "rule1_frames_with_furniture>=2": int((fur >= 2).sum()),
        "rule2_max_move_m": float(dp.max()), "rule2_max_turn_deg": float(dy.max()),
        "rule3_in_place_turn_frames": int(inplace.sum()),
        "rule3_in_place_turn_frames_without_furniture": int((inplace & (fur < 1)).sum()),
        "rule4_frames_mostly_near": int((near > args.near_frac).sum()),
        "rule4_frames_mostly_near_outside_doorways": int(sum(
            1 for c in checks if c["near_frac"] > args.near_frac and not c["doorway"])),
        "rule9_frames_too_close": int(sum(1 for c in checks if c["median_depth"] < args.min_median_depth)),
        "rule7_zone_spots": sum(1 for c in spots if any(
            np.hypot(c["x"] - z["center"][0], c["z"] - z["center"][1]) <= z["radius"] for z in zones)),
        "rule9_failing_frames": [i + 1 for i, c in enumerate(checks)
                                 if c["median_depth"] < args.min_median_depth],
        "rule4_failing_frames": [i + 1 for i, c in enumerate(checks)
                                 if c["near_frac"] > args.near_frac and not c["doorway"]],
    }
    json.dump(report, open(args.report, "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("keys", "rule4_failing_frames", "rule9_failing_frames")}, indent=1))
    print("rule-4 failing frames (outside doorways):", report["rule4_failing_frames"])
    print("rule-9 failing frames (too close):", report["rule9_failing_frames"])
    eng.close()


if __name__ == "__main__":
    main()
