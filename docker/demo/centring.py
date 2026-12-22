"""Optional: effect of the centring step in behavior/select.py:576.

The step moves a collision-free grasp sideways so that the block sits midway
between the fingers. With c0 and c1 the free distances measured from the left
and right finger pads, the block's centre is (c0 - c1) / 2 off, but the code
computes (.04 - c1) - (.04 - c0) / 2, where only the second term is halved.
This script measures the remaining offset of the suggestions with the line as
published and with ((.04 - c1) - (.04 - c0)) / 2.
"""
import importlib.util
import os
import sys
import tempfile

import numpy as np

import demo
import isaac_stubs

OLD = "(.04 - contact_points[collision_free_mask,1]) - (.04 - contact_points[collision_free_mask, 0]) / 2"
NEW = "((.04 - contact_points[collision_free_mask,1]) - (.04 - contact_points[collision_free_mask, 0])) / 2"


def corrected_module():
    path = os.path.join(isaac_stubs.REPO, "srl/teleop/assistance/behavior/select.py")
    with open(path) as f:
        text = f.read()
    if text.count(OLD) != 1:
        raise RuntimeError("line not found in select.py")
    copy = os.path.join(tempfile.mkdtemp(prefix="teleop_"), "select_corrected.py")
    with open(copy, "w") as f:
        f.write(text.replace(OLD, NEW))
    spec = importlib.util.spec_from_file_location("select_corrected", copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def offsets(session, poses, module):
    net = session.network(True, False)
    if module is not None:
        net._decider.enter = lambda: None
        for name, cls in (("select_grasp_suggestion", module.SelectGraspProposal),
                          ("select_placement_suggestion", module.SelectPlacementProposal),
                          ("select_grasp_normal_suggestion", module.SelectGraspNormalProposal),
                          ("select_placement_plane_suggestion", module.SelectPlacementPlaneProposal)):
            net._decider.add_child(name, cls())
    session.monitor(net)
    result = {}
    for k, T in enumerate(poses):
        session.commander.T = T
        net.context.current_grasp_proposal = None
        net.step()
        prop = net.context.current_grasp_proposal
        if prop is None:
            continue
        _, c = session.checker.query_grasp_contacts(prop.T_world[None], session.gripper_mesh, session.scene.scene_mesh)
        if c[0, 0] > 0 and c[0, 1] > 0:
            result[k] = 1000 * abs(c[0, 0] - c[0, 1]) / 2
    return result


def main():
    module = corrected_module()
    old, new = [], []
    for seed in demo.SEEDS:
        session = demo.Session(seed)
        poses = demo.pointing_poses(session.world, demo.N_POSES, seed)
        a, b = offsets(session, poses, None), offsets(session, poses, module)
        common = sorted(set(a) & set(b))
        old += [a[k] for k in common]
        new += [b[k] for k in common]
        print(f"[centring] layout {seed}: {len(a)} suggestions as published, {len(b)} corrected")
    for name, v in (("as published", old), ("corrected", new)):
        print(f"[centring] {name}: block off-centre by median {np.median(v):.2f} mm, mean {np.mean(v):.2f} mm, "
              f"90th percentile {np.percentile(v, 90):.2f} mm ({len(v)} suggestions)")


if __name__ == "__main__":
    sys.exit(main())
