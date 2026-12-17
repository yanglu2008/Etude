"""Discover RoboTwin scene objects and stable identity cues for rollout and repair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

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
    """Keep procedural point transforms compatible with RoboTwin's in-place scaling."""
    config = getattr(wrapper, "config", None)
    point_keys = getattr(wrapper, "POINTS", {})
    if not isinstance(config, dict):
        return
    updates = {}
    for key in point_keys.values():
        points = config.get(key)
        if not isinstance(points, list):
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
