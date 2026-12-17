"""Motion service world state for the G2 MuJoCo kitchen scene."""

import asyncio
import math

from viam.proto.common import Pose, PoseInFrame, WorldState
from viam.proto.service.motion import CollisionSpecification, Constraints

# Importing the service registers the client used by the module's parent connection.
from viam.services.worldstatestore import WorldStateStoreClient


async def scene(deps):
    store: WorldStateStoreClient = deps["world-state"]
    ids = await store.list_uuids(timeout=5)
    pose, room, kitchen, *props = await asyncio.gather(
        deps["base"].do_command({"command": "get_true_pose"}, timeout=5),
        deps["room"].get_geometries(timeout=5),
        deps["kitchen"].get_geometries(timeout=5),
        *(store.get_transform(uid, timeout=5) for uid in ids),
    )
    # The RDK base frame is fixed. Transform the simulator world into the current base frame.
    b = pose["pose"]
    yaw = math.radians(b["theta"])
    c, s = math.cos(yaw), math.sin(yaw)
    origin = Pose(x=-c * b["x"] - s * b["y"], y=s * b["x"] - c * b["y"], z=-b["z"], o_z=1, theta=-b["theta"])
    world = WorldState()
    world.transforms.add(
        reference_frame="sim-origin", pose_in_observer_frame=PoseInFrame(reference_frame="base", pose=origin)
    )
    for name, geometries in (("room", room), ("kitchen", kitchen)):
        if not geometries:
            raise RuntimeError(f"Missing {name} geometry")
        group = world.obstacles.add(reference_frame="sim-origin", geometries=geometries)
        for i, geom in enumerate(group.geometries):
            geom.label = f"sim-{name}-{i}-{geom.label}"
    block = None
    for i, prop in enumerate(props):
        pose = prop.pose_in_observer_frame
        if not prop.HasField("physical_object") or pose.reference_frame != "world":
            raise RuntimeError(f"Incomplete obstacle {prop.reference_frame}")
        frame = f"sim-prop-{i}"
        world.transforms.add(
            reference_frame=frame,
            pose_in_observer_frame=PoseInFrame(reference_frame="sim-origin", pose=pose.pose),
        )
        geom = world.obstacles.add(reference_frame=frame, geometries=[prop.physical_object]).geometries[0]
        geom.label = f"{frame}-{prop.reference_frame}"
        if prop.reference_frame == "block":
            block = geom.label
    if not block:
        raise RuntimeError("Missing block in world-state")
    return world, block


def contacts(block):
    # Permit only the mounting flange and finger pad contacts required for grasping.
    pairs = []
    for side in ("left", "right"):
        grip = f"gripper-{side}"
        pairs.append((f"arm-{side}:{side}-arm_end", grip))
        for jaw in ("left", "right"):
            pad = f"{grip}:gripper_{side[0]}_{jaw}_support_link_collision"
            pairs.extend((block, f"{pad}:{shape}") for shape in ("open", "closed"))
    spec = CollisionSpecification(
        allows=[CollisionSpecification.AllowedFrameCollisions(frame1=a, frame2=b) for a, b in pairs]
    )
    return Constraints(collision_specification=[spec])


async def motion_request(deps, path):
    capture, nav = await asyncio.gather(
        deps["capture-session"].get_readings(timeout=5),
        deps["navigation"].do_command({"command": "get_status"}, timeout=5),
    )
    if capture["active"] or nav["active"]:
        raise RuntimeError("Capture and navigation must be idle")
    world, block = await scene(deps)
    return {
        "component_name": "arm-left",
        "destination": None,
        "world_state": world,
        "constraints": contacts(block),
        "extra": {
            "waypoints": [{"configuration": goal} for goal in path[:-1]],
            "goal_state": {"configuration": path[-1]},
            "return_partial_plan": False,
        },
        "timeout": 60,
    }
