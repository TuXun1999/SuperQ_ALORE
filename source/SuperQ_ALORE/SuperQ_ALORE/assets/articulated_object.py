"""Resolve the single selected object asset and its tracked upper-body frame."""

from dataclasses import dataclass
from functools import lru_cache

from .object_catalog import CATALOG_PATH, OBJECT_CATALOG


@dataclass(frozen=True)
class ArticulatedObjectAsset:
    asset_path: str
    tracked_body_name: str
    # Authored tracked-body pose relative to the articulation's physical root.
    initial_body_pos_b: tuple[float, float, float]
    initial_body_quat_b: tuple[float, float, float, float]


def get_articulated_object_asset() -> ArticulatedObjectAsset:
    """Select the only uncommented catalog object and validate its body name.

    This is called only by articulated-object tasks, so rigid-object catalogs
    can still contain multiple objects and omit tracked_body_name.
    """
    if len(OBJECT_CATALOG) != 1:
        raise ValueError(
            f"Articulated-object tasks require exactly one uncommented object in {CATALOG_PATH}; "
            f"found {len(OBJECT_CATALOG)}."
        )
    entry = OBJECT_CATALOG[0]
    if entry.tracked_body_name is None:
        raise ValueError(
            f"Object '{entry.object_id}' must specify tracked_body_name in {CATALOG_PATH} "
            "(for example, 'frame' for QiVi or 'chassis' for Movi)."
        )
    return _read_articulated_object_asset(entry.asset_path, entry.tracked_body_name)


@lru_cache(maxsize=None)
def _read_articulated_object_asset(asset_path: str, body_name: str) -> ArticulatedObjectAsset:
    """Read the initial body transform once, without launching a simulator."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(asset_path)
    if stage is None or not stage.GetDefaultPrim():
        raise ValueError(f"Articulated-object asset '{asset_path}' must have a valid default prim.")
    prims = list(Usd.PrimRange(stage.GetDefaultPrim()))
    bodies = [prim for prim in prims if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    matches = [prim for prim in bodies if prim.GetName() == body_name]
    if len(matches) != 1:
        raise ValueError(
            f"tracked_body_name='{body_name}' must identify exactly one rigid-body link in '{asset_path}'; "
            f"found {len(matches)}. Available bodies: {[prim.GetName() for prim in bodies]}."
        )
    roots = [prim for prim in prims if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"Articulated-object asset '{asset_path}' must contain exactly one articulation root.")
    root_body = roots[0]
    if not root_body.HasAPI(UsdPhysics.RigidBodyAPI):
        # Some USD exporters put ArticulationRootAPI on a container instead of
        # the physical root. Find the body with no incoming articulation joint.
        children = set()
        for prim in prims:
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                if not joint.GetExcludeFromArticulationAttr().Get():
                    children.update(joint.GetBody1Rel().GetTargets())
        candidates = [prim for prim in bodies if prim.GetPath() not in children]
        if len(candidates) != 1:
            raise ValueError(f"Cannot identify a unique physical root body in '{asset_path}'.")
        root_body = candidates[0]

    cache = UsdGeom.XformCache()
    relative = cache.GetLocalToWorldTransform(matches[0]) * cache.GetLocalToWorldTransform(root_body).GetInverse()
    position = relative.ExtractTranslation()
    orientation = relative.ExtractRotationQuat().GetNormalized()
    return ArticulatedObjectAsset(
        asset_path=asset_path,
        tracked_body_name=body_name,
        initial_body_pos_b=tuple(float(value) for value in position),
        initial_body_quat_b=(float(orientation.GetReal()), *(float(value) for value in orientation.GetImaginary())),
    )
