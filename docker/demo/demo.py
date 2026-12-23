"""Headless check of the explicit and implicit assistance of srl.teleop.

Runs the authors' unmodified suggestion code (suggestions.py, proposals.py,
check_collision.py, transforms.py, behavior/scene.py, behavior/select.py) on the
block scatterings of the study, and compares the collision filter's time with
Fig. 7 of the paper. Exit code 0 on PASS.
"""
import json
import os
import sys
import tempfile
import time
import types

import numpy as np

import isaac_stubs

isaac_stubs.install()

import warp as wp  # noqa: E402

wp.init()

from srl.teleop.assistance import check_collision, proposals  # noqa: E402
from srl.teleop.assistance.behavior.network import build_suggestion_selection_behavior  # noqa: E402
from srl.teleop.assistance.behavior.scene import ContextTools, SceneContext  # noqa: E402
from world import GRIPPER_PARTS, World, deepest  # noqa: E402

FIG7_N = [1, 12, 50, 250, 750, 2500, 7125, 12000]
FIG7 = {"cpu": [0.67, 0.69, 0.94, 2.11, 8.49, 14.78, 58.3, None],
        "cuda": [1.12, 2.61, 4.02, 3.61, 2.42, 3.43, 4.51, 6.67]}
N_POSES = int(os.environ.get("TELEOP_POSES", "100"))
SEEDS = [0, 1, 2]
TOL = 0.0005


class Commander:
    """Reports the scripted gripper pose in place of the robot's forward kinematics."""

    def __init__(self):
        self.T = np.eye(4)
        self.T[2, 3] = 0.5

    def get_fk_T(self):
        return self.T.copy()

    get_eef_T = get_fk_T

    def get_fk_pq(self):
        from srl.teleop.assistance.transforms import T2pq
        return T2pq(self.T.copy())

    def add_obstacle(self, _):
        pass

    disable_obstacle = enable_obstacle = add_obstacle


class Robot:
    gripper_contents = None

    def set_contact_path_filter(self, _):
        pass


class Session:
    """The set-up of assistance.py:setup_post_load for one block scattering."""

    def __init__(self, seed):
        self.world = World(seed, isaac_stubs.REPO)
        w = self.world
        self.commander, self.robot = Commander(), Robot()
        self.checker = check_collision.WarpGeometeryScene()
        self.gripper_mesh = self.checker.combine_geometries_to_mesh(w.gripper_geoms, w.gripper_Ts_ee)
        start = time.perf_counter()
        tables = proposals.build_proposal_tables(self.checker, w.blocks, [w.table], self.gripper_mesh)
        self.table_seconds = time.perf_counter() - start
        self.grasp_table = tables[0]
        sim = types.SimpleNamespace(get_physics_dt=lambda: 1 / 60)
        tools = ContextTools(sim, None, {b.name: b for b in w.blocks}, {"table_top": w.table}, {}, [],
                             self.robot, [], self.commander, *tables, self.checker, self.gripper_mesh)
        self.tools = tools
        self.scene = SceneContext(tools, True, True)
        self.control = types.SimpleNamespace(user_gave_motion=True, assistance_in_use=False)
        self.settle()

    def network(self, explicit, snapping):
        return build_suggestion_selection_behavior(self.tools, self.scene, self.control, explicit, snapping)

    def monitor(self, net=None):
        for m in self.scene.monitors:
            m(self.scene)
        if net is not None:
            for m in net.context.monitors:
                m(net.context)

    def settle(self):
        """Step until the scene mesh exists; the code waits 1.5 s after a change."""
        self.scene.scene_mesh = None
        self.scene.scene_mesh_object_dirty[:] = True
        end = time.time() + 20
        while self.scene.scene_mesh is None:
            if time.time() > end:
                raise RuntimeError("no scene mesh after 20 s")
            self.monitor()
            time.sleep(0.02)


def frame(z, x):
    z = z / np.linalg.norm(z)
    x = x - z * x.dot(z)
    x /= np.linalg.norm(x)
    return np.array((x, np.cross(z, x), z)).T


def pointing_poses(world, n, seed, exclude=None):
    """Gripper poses 12-25 cm from a point on a visible block, up to 30 degrees off vertical."""
    rng = np.random.RandomState(1000 + seed)
    on_table = [b for b in world.blocks if b.T[2, 3] > -0.05 and b is not exclude]
    poses = []
    while len(poses) < n:
        block = on_table[rng.randint(len(on_table))]
        target = block.T[:3, :3] @ (rng.uniform(-0.45, 0.45, 3) * block.scale) + block.T[:3, 3]
        tilt, azimuth, roll = rng.uniform(0, np.pi / 6), rng.uniform(0, 2 * np.pi), rng.uniform(-np.pi, np.pi)
        z = np.array((np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), -np.cos(tilt)))
        T = np.eye(4)
        T[:3, :3] = frame(z, np.array((np.cos(roll), np.sin(roll), 0.0)))
        T[:3, 3] = target - rng.uniform(0.12, 0.25) * z
        poses.append(T)
    return poses


def gripper_depth(session, T, skip=None):
    parts = [(T @ P, np.array(half)) for P, (_, _, half) in zip(session.world.gripper_Ts_ee, GRIPPER_PARTS)]
    return deepest(parts, [b for b in session.world.boxes if b is not skip])


def time_filter(session, device):
    """Fig. 7: WarpGeometeryScene.query, gripper against the scene mesh."""
    check_collision.DEVICE = device
    checker = check_collision.WarpGeometeryScene()
    w = session.world
    gripper = checker.combine_geometries_to_mesh(w.gripper_geoms, w.gripper_Ts_ee)
    scene = checker.combine_geometries_to_mesh([b.geom for b in w.boxes], [b.T for b in w.boxes])
    poses = pointing_poses(w, 20, 77)
    anchors = []
    for T in poses:
        hit = min(w.raycast_all(T[:3, 3], T[:3, 2], 10), key=lambda h: h.distance)
        anchors.append(proposals.GraspNormalProposalTable(None, T, hit.position, hit.normal).grasp_Ts)
    rng = np.random.RandomState(0)
    checker.query(anchors[0], gripper, scene)
    rows = []
    for n in FIG7_N:
        times = []
        for Ts in anchors:
            batch = Ts[rng.choice(len(Ts), n, replace=n > len(Ts))]
            start = time.perf_counter()
            checker.query(batch, gripper, scene)
            times.append((time.perf_counter() - start) * 1000)
        rows.append((n, float(np.median(times)), float(np.min(times)), float(np.max(times))))
    return rows


def cost(T1, T2, w, squared):
    """d^2 of eq. 2, or the cost in select.py:458 (translation not squared)."""
    t = np.linalg.norm(T2[:, :3, 3] - T1[:3, 3], axis=1)
    r = 1 - np.einsum("ij,nij->n", T1[:3, :3], T2[:, :3, :3]) / 3
    return (t ** 2 if squared else t) + 2 * w ** 2 * r


def eq3_best(start, now, goals, ok, squared):
    d = np.sqrt(np.maximum(cost(now, goals, 0.15, True), 0))
    s_u = cost(start, now[None], 0.1, squared)[0]
    log_p = -s_u - cost(now, goals, 0.1, squared) + cost(start, goals, 0.1, squared) - d
    log_p[~ok] = -np.inf
    return int(np.argmax(log_p)), log_p


def owner_of(proposal, session):
    table = proposal._table
    if isinstance(table, proposals.GraspNormalProposalTable):
        return table.object
    return session.world.blocks[int(table._owners[proposal.identifier])]


def run_explicit(session, poses, snapping):
    net = session.network(True, snapping)
    session.monitor(net)
    out = {"offered": 0, "blocks": 0, "clear": 0, "snapped": 0, "same": 0, "ms": [], "worst": -1.0}
    for T in poses:
        session.commander.T = T
        session.monitor(net)
        pointed = session.tools.ray_cast(T[:3, 3], T[:3, 2],
                                         ignore_obj_handler=session.tools.should_ignore_in_raycast)[0]
        net.context.current_grasp_proposal = None
        start = time.perf_counter()
        net.step()
        out["ms"].append((time.perf_counter() - start) * 1000)
        out["blocks"] += pointed in session.tools._obj_paths_set
        prop = net.context.current_grasp_proposal
        if prop is None:
            continue
        depth = gripper_depth(session, prop.T_world)
        out["offered"] += 1
        out["clear"] += depth <= TOL
        out["worst"] = max(out["worst"], depth)
        out["snapped"] += net.context.suggestion_is_snap
        out["same"] += owner_of(prop, session).prim_path == pointed
    return out


def run_implicit(session, poses):
    net = session.network(False, True)
    session.monitor(net)
    table = session.grasp_table
    out = {"offered": 0, "match": 0, "paper_cost_same": 0, "clear": 0, "same": 0, "goals": int(table.proposable.sum())}
    node = None
    for T_end in poses:
        # A straight 25 cm approach in 10 steps: the recent trajectory of eq. 3
        first = T_end.copy()
        first[:3, 3] -= 0.25 * T_end[:3, 2]
        if node is not None:
            node.start_T_stamp = None
        for s in np.linspace(0, 1, 10):
            T = T_end.copy()
            T[:3, 3] = (1 - s) * first[:3, 3] + s * T_end[:3, 3]
            session.commander.T = T
            net.step()
            node = net._decider.children["select_grasp_suggestion"]
        prop = net.context.current_grasp_proposal
        if prop is None:
            continue
        goals, ok = table._poses_world, table.proposable
        best, log_p = eq3_best(first, T_end, goals, ok, False)
        out["offered"] += 1
        # equal scores (symmetric grasps) count as the same goal
        out["match"] += prop.identifier == best or log_p[best] - log_p[prop.identifier] < 1e-9
        paper, log_paper = eq3_best(first, T_end, goals, ok, True)
        out["paper_cost_same"] += log_paper[paper] - log_paper[prop.identifier] < 1e-9
        out["clear"] += gripper_depth(session, prop.T_world) <= TOL
        pointed = session.tools.ray_cast(T_end[:3, 3], T_end[:3, 2],
                                         ignore_obj_handler=session.tools.should_ignore_in_raycast)[0]
        out["same"] += owner_of(prop, session).prim_path == pointed
    return out


def run_placement(session, seed, n):
    """Hold a block in a valid axis-aligned grasp and point it at the scene."""
    table = session.grasp_table
    index = int(np.flatnonzero(table.proposable)[0])
    held = session.world.blocks[int(table._owners[index])]
    ee_to_obj = np.linalg.inv(table._poses[index])
    poses = pointing_poses(session.world, n, 500 + seed, exclude=held)
    session.robot.gripper_contents = held.prim_path
    session.commander.T = poses[0]
    held.T = poses[0] @ ee_to_obj
    session.monitor()
    session.settle()
    net = session.network(True, True)
    session.monitor(net)
    out = {"held": held.name, "offered": 0, "clear": 0, "snapped": 0, "ms": [], "worst": -1.0}
    for T in poses:
        session.commander.T = T
        held.T = T @ ee_to_obj
        session.monitor(net)  # every step, as in assistance.py:103-121
        net.context.current_placement_proposal = None
        start = time.perf_counter()
        net.step()
        out["ms"].append((time.perf_counter() - start) * 1000)
        prop = net.context.current_placement_proposal
        if prop is None:
            continue
        depth = deepest([(prop.T_world @ ee_to_obj, held.scale / 2)],
                        [b for b in session.world.boxes if b is not held])
        out["offered"] += 1
        out["clear"] += depth <= TOL
        out["worst"] = max(out["worst"], depth)
        out["snapped"] += isinstance(prop, proposals.PlacementProposal)
    return out


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def main():
    np.set_printoptions(suppress=True, precision=4)
    checks, record = [], {}
    default = str(check_collision.DEVICE)
    print(f"[demo] warp {wp.config.version}, authors' code selects device: {default}")

    pattern = proposals.SAMPLER_PATTERN
    unique = len(np.unique(np.round(pattern.reshape(len(pattern), -1), 9), axis=0))
    p = pattern[:, :3, 3]
    print(f"[demo] candidates per anchor: {len(pattern)} ({unique} different); paper: 7125")
    print(f"[demo] sampled disc: diameter {2000 * np.linalg.norm(p[:, :2], axis=1).max():.1f} mm, "
          f"depth {1000 * np.ptp(p[:, 2]):.1f} mm; paper: 20 mm, 10 mm")

    total = {k: 0 for k in ("n", "exp", "exp_clear", "exp_same", "imp", "imp_match", "place", "place_clear")}
    first = None
    for seed in SEEDS:
        s = Session(seed)
        first = first or s
        on_table = sum(b.T[2, 3] > -0.05 for b in s.world.blocks)
        print(f"[demo] layout {seed}: {on_table}/36 blocks on the table, residual speed "
              f"{s.world.residual_speed:.3f}; tables built in {s.table_seconds:.1f} s")
        poses = pointing_poses(s.world, N_POSES, seed)
        for snapping in (False, True):
            e = run_explicit(s, poses, snapping)
            record[f"explicit_{seed}_{'snap' if snapping else 'nosnap'}"] = e
            print(f"[demo]   explicit, snapping {'on ' if snapping else 'off'}: offered {e['offered']}/{N_POSES}, "
                  f"collision-free {e['clear']}, deepest {1000 * e['worst']:.2f} mm, on the block pointed at "
                  f"{e['same']}, snapped {e['snapped']}, step median {np.median(e['ms']):.1f} ms "
                  f"max {np.max(e['ms']):.1f} ms")
            total["n"] += N_POSES
            total["exp"] += e["offered"]
            total["exp_clear"] += e["clear"]
            total["exp_same"] += e["same"]
        i = run_implicit(s, poses)
        record[f"implicit_{seed}"] = i
        print(f"[demo]   implicit: {i['goals']} valid goals, offered {i['offered']}/{N_POSES}, equal to eq. 3 "
              f"{i['match']}, unchanged with C_G = d^2 {i['paper_cost_same']}, collision-free {i['clear']}, "
              f"on the block pointed at {i['same']}")
        total["imp"] += i["offered"]
        total["imp_match"] += i["match"]
        q = run_placement(s, seed, N_POSES)
        record[f"placement_{seed}"] = q
        print(f"[demo]   placement of {q['held']}: offered {q['offered']}/{N_POSES}, collision-free {q['clear']}, "
              f"deepest {1000 * q['worst']:.2f} mm, snapped {q['snapped']}, step median {np.median(q['ms']):.1f} ms")
        total["place"] += q["offered"]
        total["place_clear"] += q["clear"]

    fig7 = {}
    for device in ["cpu"] + ([default] if default != "cpu" else []):
        key = device.split(":")[0]
        fig7[key] = time_filter(first, device)
        print(f"[demo] Fig. 7, {device}: N, median (min-max) ms, paper ms")
        for (n, med, low, high), paper in zip(fig7[key], FIG7[key]):
            print(f"[demo]   {n:6d} {med:8.2f} ({low:.2f}-{high:.2f}) {'-' if paper is None else paper}")
    record["fig7"] = fig7

    at = {k: {row[0]: row[1] for row in v} for k, v in fig7.items()}
    checks.append(("A1 CPU time at 7125 within a factor 2 of 58.3 ms", 29.2 <= at["cpu"][7125] <= 116.6))
    if "cuda" in at:
        checks.append(("A2 GPU time at 7125 at most 9.0 ms", at["cuda"][7125] <= 9.0))
        checks.append(("A3 CPU/GPU ratio at 7125 at least 5", at["cpu"][7125] / at["cuda"][7125] >= 5))
        checks.append(("A4 GPU slower than CPU at 12", at["cuda"][12] > at["cpu"][12]))
    else:
        print("[demo] no GPU: checks A2-A4 not evaluated")
    checks.append((f"B1 explicit grasps collision-free {pct(total['exp_clear'], total['exp']):.1f} % (>= 95)",
                   pct(total["exp_clear"], total["exp"]) >= 95))
    checks.append((f"B2 explicit grasps on the block pointed at {pct(total['exp_same'], total['exp']):.1f} % (>= 90)",
                   pct(total["exp_same"], total["exp"]) >= 90))
    checks.append((f"B3 explicit grasps offered {pct(total['exp'], total['n']):.1f} % (>= 50)",
                   pct(total["exp"], total["n"]) >= 50))
    checks.append((f"C implicit goal equals eq. 3 in {total['imp_match']}/{total['imp']}",
                   total["imp"] > 0 and total["imp_match"] == total["imp"]))
    checks.append((f"D placements collision-free {pct(total['place_clear'], total['place']):.1f} % (>= 95)",
                   pct(total["place_clear"], total["place"]) >= 95))
    for text, ok in checks:
        print(f"[demo] {'ok  ' if ok else 'FAIL'} {text}")
    out_dir = os.environ.get("TELEOP_OUT") or tempfile.mkdtemp(prefix="teleop_")
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(record, f, default=float, indent=1)
    passed = all(ok for _, ok in checks)
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
