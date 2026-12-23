"""Discover RoboTwin scene objects and stable identity cues for rollout and repair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


_EXCLUDED_ATTR_NAMES = frozenset(
    {
        "wall",
        "table",
        "robot",
        "scene",
        "cameras",
        "viewer",
        "engine",
        "renderer",
        "cluttered_objs",
        "cluttered_obj",
        "last_actor",
    }
)
_EXCLUDED_ENTITY_NAMES = frozenset({"", "wall", "table", "ground"})


@dataclass
class DiscoveredObject:
    object_id: str
    attr_path: str
    model_name: str
    actor_type: str  # "Actor" | "ArticulationActor" | "Entity"
    wrapper: Any
    entity_ids: Tuple[int, ...]  # id(sapien.Entity) for identity-safe contact checks
    solid_color_rgb: Optional[Tuple[float, float, float]] = None


def _solid_color_rgb(entity: Any) -> Optional[Tuple[float, float, float]]:
    """Read the rendered identity cue for an object with a uniform, untextured material."""
    from sapien.render import RenderBodyComponent

    colors = set()
    for component in getattr(entity, "get_components", lambda: ())():
        if not isinstance(component, RenderBodyComponent):
            continue
        for shape in component.render_shapes:
            try:
                material = shape.get_material()
            except (AttributeError, RuntimeError):
                return None
            if material is None or material.base_color_texture is not None:
                return None
            r, g, b = (round(float(channel), 3) for channel in material.base_color[:3])
            colors.add((r, g, b))
            if len(colors) > 1:
                return None
    return next(iter(colors), None)


def _get_robot_entity_ids(task_env: Any) -> set[int]:
    ids: set[int] = set()
    robot = getattr(task_env, "robot", None)
    if robot is None:
        return ids
    for attr in ("left_entity", "right_entity", "_entity"):
        art = getattr(robot, attr, None)
        if art is not None:
            ids.add(id(art))
            if hasattr(art, "get_links"):
                for lk in art.get_links():
                    ids.add(id(lk))
                    ent = getattr(lk, "entity", None)
                    if ent is not None:
                        ids.add(id(ent))
    return ids


def _entity_ids_for_wrapper(wrapper: Any, actor_type: str) -> Tuple[int, ...]:
    if actor_type == "ArticulationActor":
        ids = [id(wrapper.actor)]
        if hasattr(wrapper.actor, "get_links"):
            for lk in wrapper.actor.get_links():
                ids.append(id(lk))
                ent = getattr(lk, "entity", None)
                if ent is not None:
                    ids.append(id(ent))
        return tuple(dict.fromkeys(ids))
    if actor_type == "Actor":
        return (id(wrapper.actor),)
    return (id(wrapper),)


def _normalize_point_matrices(wrapper: Any) -> None:
    """Keep procedural point transforms compatible with RoboTwin's in-place scaling.

    Handles both a list of 4x4 matrices and a single bare 4x4 matrix (e.g. an
    `orientation_point` stored without the enclosing list), which RoboTwin would
    otherwise index row-by-row.
    """
    config = getattr(wrapper, "config", None)
    point_keys = getattr(wrapper, "POINTS", {})
    if not isinstance(config, dict):
        return
    updates = {}
    for key in point_keys.values():
        points = config.get(key)
        if not isinstance(points, list):
            continue
        try:
            bare = np.asarray(points)
        except ValueError:
            bare = None
        if bare is not None and bare.shape == (4, 4) and bare.dtype.kind in "biuf":
            updates[key] = [bare.astype(np.float64).tolist()]
            continue
        normalized = list(points)
        changed = False
        for index, point in enumerate(points):
            matrix = point.get("matrix") if isinstance(point, dict) else point
            try:
                array = np.asarray(matrix)
            except ValueError:
                continue
            if array.shape == (4, 4) and array.dtype.kind in "biu":
                scaled = array.astype(np.float64).tolist()
                normalized[index] = {**point, "matrix": scaled} if isinstance(point, dict) else scaled
                changed = True
        if changed:
            updates[key] = normalized
    if updates:
        wrapper.config = {**config, **updates}


def _shape_local_vertices(shape: Any) -> Optional[np.ndarray]:
    """Return the collision shape's vertices in its own local frame (metres)."""
    import sapien.physx as px

    if isinstance(shape, px.PhysxCollisionShapeBox):
        h = np.asarray(shape.half_size, dtype=np.float64)
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
        return signs * h
    if isinstance(shape, px.PhysxCollisionShapeSphere):
        r = float(shape.radius)
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
        return signs * r
    if isinstance(shape, (px.PhysxCollisionShapeCapsule, px.PhysxCollisionShapeCylinder)):
        r = float(shape.radius)
        hl = float(shape.half_length)
        extra = r if isinstance(shape, px.PhysxCollisionShapeCapsule) else 0.0
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
        return signs * np.array([hl + extra, r, r])  # SAPIEN capsules/cylinders lie along local x
    if isinstance(shape, px.PhysxCollisionShapeConvexMesh):
        verts = np.asarray(shape.get_vertices(), dtype=np.float64).reshape(-1, 3)
        scale = np.asarray(shape.get_scale(), dtype=np.float64).reshape(-1)
        if scale.size == 1:
            scale = np.full(3, float(scale[0]))
        return verts * scale[:3]
    return None


def extract_collision_parts(obj: "DiscoveredObject", max_parts: int = 32) -> List[Dict[str, Any]]:
    """Read the live PhysX collision geometry of an object as world-frame convex parts.

    Each part reports its world vertices, centroid, an oriented bounding box from
    a PCA of the vertices (`axes_world` columns, `half_extents`), and its volume
    proxy. Works for plain actors, raw entities and articulation links, so callers
    can find solid walls, rims and handles instead of relying on one coarse box.
    """
    import sapien.physx as px

    entries: List[Tuple[np.ndarray, Any]] = []  # (world_T_body, shape)
    if obj.actor_type == "ArticulationActor":
        for link in obj.wrapper.actor.get_links():
            body_T = np.asarray(link.get_pose().to_transformation_matrix(), dtype=np.float64)
            for shape in link.get_collision_shapes():
                entries.append((body_T, shape))
    else:
        entity = getattr(obj.wrapper, "actor", obj.wrapper)
        if not hasattr(entity, "get_components"):
            return []
        body_T = np.asarray(entity.get_pose().to_transformation_matrix(), dtype=np.float64)
        for comp in entity.get_components():
            if isinstance(comp, (px.PhysxRigidDynamicComponent, px.PhysxRigidStaticComponent)):
                for shape in comp.get_collision_shapes():
                    entries.append((body_T, shape))

    parts: List[Dict[str, Any]] = []
    for body_T, shape in entries:
        try:
            local = _shape_local_vertices(shape)
        except Exception:
            local = None
        if local is None or len(local) < 4:
            continue
        shape_T = np.asarray(shape.get_local_pose().to_transformation_matrix(), dtype=np.float64)
        world_T = body_T @ shape_T
        world = (world_T[:3, :3] @ local.T).T + world_T[:3, 3]
        center = world.mean(axis=0)
        cov = np.cov((world - center).T) if len(world) > 3 else np.eye(3)
        try:
            _, vecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            vecs = np.eye(3)
        if np.linalg.det(vecs) < 0:
            vecs[:, 0] = -vecs[:, 0]
        proj = (world - center) @ vecs
        lo, hi = proj.min(axis=0), proj.max(axis=0)
        box_center = center + vecs @ ((lo + hi) / 2.0)
        half = (hi - lo) / 2.0
        parts.append(
            {
                "shape_type": type(shape).__name__,
                "vertices_world": world,
                "center_world": box_center,
                "axes_world": vecs,
                "half_extents": half,
                "volume_proxy": float(np.prod(np.maximum(2.0 * half, 1e-4))),
            }
        )
    parts.sort(key=lambda p: -p["volume_proxy"])
    return parts[: int(max_parts)]


def discover_scene_objects(task_env: Any) -> Dict[str, DiscoveredObject]:
    """Dynamically discover all task objects from `vars(task_env)` with zero task hardcoding."""
    from envs.utils.actor_utils import Actor, ArticulationActor
    import sapien

    robot_ids = _get_robot_entity_ids(task_env)
    seen_underlying: set[int] = set()
    found: Dict[str, DiscoveredObject] = {}

    def _register(attr_path: str, obj: Any) -> None:
        if isinstance(obj, ArticulationActor):
            actor_type = "ArticulationActor"
            underlying = obj.actor
        elif isinstance(obj, Actor):
            actor_type = "Actor"
            underlying = obj.actor
        else:
            return

        uid = id(underlying)
        if uid in seen_underlying or uid in robot_ids:
            return
        model_name = str(obj.get_name()) if hasattr(obj, "get_name") else ""
        if model_name.lower() in ("wall", "table", "ground"):
            return

        _normalize_point_matrices(obj)
        seen_underlying.add(uid)
        ent_ids = _entity_ids_for_wrapper(obj, actor_type)
        obj_id = attr_path
        if obj_id in found:
            idx = 2
            while f"{obj_id}_{idx}" in found:
                idx += 1
            obj_id = f"{obj_id}_{idx}"
        found[obj_id] = DiscoveredObject(
            object_id=obj_id,
            attr_path=attr_path,
            model_name=model_name,
            actor_type=actor_type,
            wrapper=obj,
            entity_ids=ent_ids,
            solid_color_rgb=_solid_color_rgb(underlying),
        )

    # Depth-2 inspection of vars(task_env): direct attributes, list/tuple elements, dict values
    for attr_name, val in vars(task_env).items():
        if attr_name.startswith("_") or attr_name in _EXCLUDED_ATTR_NAMES:
            continue
        if isinstance(val, (Actor, ArticulationActor)):
            _register(attr_name, val)
        elif isinstance(val, (list, tuple)):
            for i, item in enumerate(val):
                if isinstance(item, (Actor, ArticulationActor)):
                    _register(f"{attr_name}[{i}]", item)
        elif isinstance(val, dict):
            for k, item in val.items():
                if isinstance(item, (Actor, ArticulationActor)):
                    _register(f"{attr_name}[{k}]", item)

    # Fallback: raw sapien.Entity objects not wrapped in Actor (e.g. create_sphere)
    scene = getattr(task_env, "scene", None)
    if scene is not None and hasattr(scene, "get_all_actors"):
        for ent in scene.get_all_actors():
            uid = id(ent)
            if uid in seen_underlying or uid in robot_ids:
                continue
            ename = str(ent.get_name()) if hasattr(ent, "get_name") else ""
            if ename.lower() in _EXCLUDED_ENTITY_NAMES:
                continue
            if not isinstance(ent, sapien.Entity):
                continue
            seen_underlying.add(uid)
            obj_id = ename
            if obj_id in found:
                idx = 2
                while f"{obj_id}_{idx}" in found:
                    idx += 1
                obj_id = f"{obj_id}_{idx}"
            found[obj_id] = DiscoveredObject(
                object_id=obj_id,
                attr_path=f"scene:{ename}",
                model_name=ename,
                actor_type="Entity",
                wrapper=ent,
                entity_ids=(uid,),
                solid_color_rgb=_solid_color_rgb(ent),
            )

    return found
