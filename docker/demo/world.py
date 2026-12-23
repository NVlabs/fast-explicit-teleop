"""The study's block scatterings on a USD stage, without Isaac Sim.

Block sizes, number, start poses and seeds follow
srl/teleop/assistance/tasks/subset_stacking.py and experiment.py. The blocks are
dropped with MuJoCo instead of PhysX, so they do not come to rest exactly where
they did in the study.
"""
import types

import mujoco
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

import isaac_stubs

UNIT = 0.032
SIZES = [(UNIT, UNIT, UNIT), (UNIT, UNIT, UNIT * 2), (UNIT, UNIT * 2, UNIT * 2), (UNIT, UNIT, UNIT * 4)]
N_CUBOIDS = 36
TASK_PATH = "/World/subset_stacking/objects/task"

# Collision boxes of the gripper in the frame of panda_hand: centre, half size
# (camera_franka.py:135-148; a UsdGeom.Cube has edge 2, so the scale is the half size)
GRIPPER_PARTS = [
    ("hand_collider", (0.025, 0.0, 0.016), (0.045, 0.1, 0.05)),
    ("leftfinger_collider", (0.0, 0.0525, 0.09), (0.01, 0.013, 0.025)),
    ("rightfinger_collider", (0.0, -0.0525, 0.09), (0.01, 0.013, 0.025)),
]
# right_gripper, the controlled frame (motion_commander.py:76), in panda_hand:
# value read from lula_franka_gen.urdf (public IsaacSim source v5.0.0, Apache-2.0; the
# file is not included): 0.1 m along z, turned 135 + 45 degrees about z
T_HAND_EE = np.eye(4)
T_HAND_EE[:3, :3] = np.diag((-1.0, -1.0, 1.0))
T_HAND_EE[2, 3] = 0.1


def to_wxyz(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array((w, x, y, z))


class Block:
    """What the authors' code uses of omni.isaac.core's DynamicCuboid."""

    def __init__(self, stage, path, scale, T):
        self.prim_path = path
        self.name = path.split("/")[-1]
        self.geom = UsdGeom.Cube.Define(stage, path)
        self.geom.CreateSizeAttr(1.0)
        self.geom.AddScaleOp().Set(Gf.Vec3f(*[float(s) for s in scale]))
        self.prim = self.geom.GetPrim()
        self.scale = np.array(scale, dtype=float)
        self.T = np.array(T, dtype=float)

    def get_world_pose(self):
        return self.T[:3, 3].copy(), to_wxyz(self.T[:3, :3])

    def get_world_scale(self):
        return self.scale.copy()


def table_box(stage, repo):
    """Collider of data/table.usd at the pose given in table_task.py:120."""
    prim = stage.DefinePrim("/World/subset_stacking/objects/table")
    prim.GetReferences().AddReference(repo + "/data/table.usd")
    collider = UsdGeom.Cube(stage.GetPrimAtPath(prim.GetPath().AppendPath("top/collider")))
    if not collider:
        raise RuntimeError("table.usd has no top/collider cube")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    M_ref = np.array(cache.GetLocalToWorldTransform(prim)).T
    M = np.linalg.inv(M_ref) @ np.array(cache.GetLocalToWorldTransform(collider.GetPrim())).T
    root_scale = np.linalg.norm(M_ref[:3, :3], axis=0)
    M[:3] = root_scale[:, None] * M[:3]
    scale = np.linalg.norm(M[:3, :3], axis=0)
    T_table = np.eye(4)
    T_table[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()  # quaternion (1,0,0,1)
    T_table[:3, 3] = (0.4, 0.0, -0.427)
    T = np.eye(4)
    T[:3, :3] = M[:3, :3] / scale
    T[:3, 3] = M[:3, 3]
    return scale * collider.GetSizeAttr().Get(), T_table @ T


def drop_blocks(seed, table_size, table_T, seconds=6.0):
    rng = np.random.RandomState(seed)
    table_q = to_wxyz(table_T[:3, :3])
    xml = ["<mujoco><option timestep='0.002' integrator='implicitfast'/>",
           "<default><geom friction='1 0.005 0.0001' density='500'/></default><worldbody>",
           "<geom type='plane' size='5 5 .1' pos='0 0 -0.83'/>",
           "<geom type='box' size='{} {} {}' pos='{} {} {}' quat='{} {} {} {}'/>".format(
               *(table_size / 2), *table_T[:3, 3], *table_q)]
    scales = []
    for i in range(N_CUBOIDS):
        size = np.array(SIZES[i % len(SIZES)])
        # Same draws, in the same order, as subset_stacking.py:144-149
        pos = rng.uniform((.4, -.35, .2), (0.5, .35, .4))
        quat = Rotation.random(random_state=rng).as_quat()
        scales.append(size)
        xml.append("<body pos='{} {} {}' quat='{} {} {} {}'><freejoint/>".format(*pos, *quat)
                   + "<geom type='box' size='{} {} {}'/></body>".format(*(size / 2)))
    xml.append("</worldbody></mujoco>")
    model = mujoco.MjModel.from_xml_string("".join(xml))
    data = mujoco.MjData(model)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    Ts = np.tile(np.eye(4), (N_CUBOIDS, 1, 1))
    Ts[:, :3, :3] = data.xmat[1:].reshape(-1, 3, 3)
    Ts[:, :3, 3] = data.xpos[1:]
    return scales, Ts, float(np.abs(data.qvel).max())


class World:
    def __init__(self, seed, repo):
        self.stage = Usd.Stage.CreateInMemory()
        isaac_stubs.STAGE["stage"] = self.stage
        isaac_stubs.RAYCASTER["raycast_all"] = self.raycast_all
        table_size, table_T = table_box(self.stage, repo)
        scales, Ts, self.residual_speed = drop_blocks(seed, table_size, table_T)
        # Blocks that fell off the table keep their place in the list, as in the study.
        self.blocks = [Block(self.stage, f"{TASK_PATH}/cuboid{i}", s, T)
                       for i, (s, T) in enumerate(zip(scales, Ts))]
        self.table = Block(self.stage, "/World/table_top_collider", table_size, table_T)
        self.boxes = self.blocks + [self.table]
        self.gripper_geoms, self.gripper_Ts_ee = [], []
        for name, centre, half in GRIPPER_PARTS:
            cube = UsdGeom.Cube.Define(self.stage, f"/World/franka/panda_hand/{name}")
            cube.AddTranslateOp().Set(centre)
            cube.AddScaleOp().Set(half)
            T = np.eye(4)
            T[:3, 3] = centre
            self.gripper_geoms.append(cube)
            self.gripper_Ts_ee.append(np.linalg.inv(T_HAND_EE) @ T)

    def raycast_all(self, origin, direction, max_dist):
        hits = []
        for box in self.boxes:
            R, p = box.T[:3, :3], box.T[:3, 3]
            o, d, h = R.T @ (origin - p), R.T @ direction, box.scale / 2
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-h - o) / d, (h - o) / d
            near = np.where(np.isnan(t1), -np.inf, np.fmin(t1, t2))
            far = np.where(np.isnan(t1), np.inf, np.fmax(t1, t2))
            axis = int(np.argmax(near))
            t = near[axis]
            if t > far.min() or t < 0 or t > max_dist:
                continue
            normal = np.zeros(3)
            normal[axis] = -np.sign(d[axis])
            hits.append(types.SimpleNamespace(rigid_body=box.prim_path, distance=float(t),
                                              position=origin + t * direction, normal=R @ normal))
        return hits


def penetration(T_a, half_a, T_b, half_b):
    """Overlap depth of two boxes by the separating axis theorem (<= 0: apart)."""
    R_a, R_b = T_a[:3, :3], T_b[:3, :3]
    axes = [R_a.T, R_b.T]
    cross = np.cross(R_a.T[:, None], R_b.T[None]).reshape(-1, 3)
    length = np.linalg.norm(cross, axis=1)
    axes.append(cross[length > 1e-6] / length[length > 1e-6, None])
    axes = np.vstack(axes)
    dist = np.abs(axes @ (T_b[:3, 3] - T_a[:3, 3]))
    reach = np.abs(axes @ R_a) @ half_a + np.abs(axes @ R_b) @ half_b
    return float((reach - dist).min())


def deepest(parts, boxes):
    """parts: list of (T, half size); boxes: Blocks."""
    return max(penetration(T, half, b.T, b.scale / 2) for T, half in parts for b in boxes)
