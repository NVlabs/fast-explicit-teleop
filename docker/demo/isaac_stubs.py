"""Stand-ins for the Isaac Sim modules that srl.teleop imports.

Isaac Sim itself is not used. The authors' modules are imported unmodified from
the repository; only what they import from the simulator is replaced:

* omni.*, carb, srl.spacemouse.*: empty placeholders (user interface, robot
  controller, drawing, SpaceMouse driver); nothing in them computes anything
* omni.isaac.core.utils.prims: three helpers on a real USD stage (usd-core)
* omni.isaac.cortex.df / dfb: NVIDIA's own decision framework (df.py, Apache-2.0,
  from the public isaac-sim/IsaacSim repository, tag v5.0.0)
* omni.physx: the ray cast, answered by an exact ray/box intersection
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types
from unittest import mock

import numpy as np

REPO = os.environ.get("TELEOP_REPO", "/opt/fast-explicit-teleop")
DF_PATH = os.environ.get("TELEOP_DF", "/opt/isaacsim_df/df.py")
STUB_ROOTS = ("omni", "carb", "srl.spacemouse")

STAGE = {"stage": None}
RAYCASTER = {"raycast_all": None}


class Placeholder:
    """Instance or base class for simulator types that are never exercised."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return mock.MagicMock(name=name)


class StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (Placeholder,), {}) if name[0].isupper() else mock.MagicMock(name=name)
        setattr(self, name, value)
        return value


class StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == r or fullname.startswith(r + ".") for r in STUB_ROOTS):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = StubModule(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        return None


def _get_prim_at_path(path):
    return STAGE["stage"].GetPrimAtPath(str(path))


class PhysxQuery:
    def raycast_all(self, origin, direction, max_dist, report):
        for hit in RAYCASTER["raycast_all"](np.array(origin), np.array(direction), max_dist):
            if not report(hit):
                break
        return True


def _namespace(name, path):
    module = types.ModuleType(name)
    module.__path__ = [path]
    sys.modules[name] = module


def install():
    sys.meta_path.insert(0, StubFinder())
    # Empty packages, so that __init__.py does not start the extension's windows.
    _namespace("srl", os.path.join(REPO, "srl"))
    _namespace("srl.teleop", os.path.join(REPO, "srl/teleop"))
    _namespace("srl.teleop.assistance", os.path.join(REPO, "srl/teleop/assistance"))

    prims = importlib.import_module("omni.isaac.core.utils.prims")
    prims.get_prim_at_path = _get_prim_at_path
    prims.is_prim_path_valid = lambda path: _get_prim_at_path(path).IsValid()
    prims.get_prim_type_name = lambda path: _get_prim_at_path(path).GetTypeName()

    spec = importlib.util.spec_from_file_location("omni.isaac.cortex.df", DF_PATH)
    df = importlib.util.module_from_spec(spec)
    importlib.import_module("omni.isaac.cortex")
    sys.modules["omni.isaac.cortex.df"] = df
    spec.loader.exec_module(df)
    dfb = importlib.import_module("omni.isaac.cortex.dfb")
    dfb.DfLogicalState = df.DfLogicalState
    dfb.DfNetwork = df.DfNetwork

    physx = importlib.import_module("omni.physx")
    physx.get_physx_scene_query_interface = PhysxQuery
