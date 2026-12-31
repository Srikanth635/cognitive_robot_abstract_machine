"""
CRAM's apartment with a PR2, and a carton of milk on the island.
"""

from types import SimpleNamespace

from kr_systems.coordinator import cram  # noqa: F401  it finds the systems


def make(*, with_floor: bool = False, with_vase: bool = False, carton=None, mug=None):
    """:param with_floor: needed to drive, but then it is one more thing that something can be put on, which the recorded answers do not know."""
    import semantic_digital_twin.semantic_annotations.semantic_annotations as S
    from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
    from cramph.context import StatechartContext
    from ..scene import (
        BodySpecification,
        SemanticAnnotationWithRootSpecification,
        T,
        Thing,
        build,
        lay_floor,
    )
    from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
    from semantic_digital_twin.world_description.geometry import Scale

    things = [
        Thing(
            carton or S.MilkCarton,
            "milk",
            2.37,
            2.0,
            0.034,
            0.19,
            noted={"fill_level": 0.5},
        )
    ]
    if mug is not None:
        things.append(Thing(mug, "mug", 2.35, 2.3))
    if with_vase:
        things.append(Thing(S.Vase, "vase", 2.45, 2.42, 0.04, 0.18))
    world, robot, made = build(things)
    with world.modify_world():
        WorldReasoner(world=world).reason()
    cupboard = next(
        each
        for each in world.get_semantic_annotations_by_type(
            semantic_annotation_type=S.Cabinet
        )
        if each.root.name.name == "cabinet3"
    )
    x, y, z = (
        cupboard.root.global_transform.inverse().to_np()
        @ T.from_xyz_rpy(x=0.29, y=2.465, z=1.0).to_np()
    )[:3, 3]
    SemanticAnnotationWithRootSpecification(
        name="fridge_shelf",
        semantic_annotation_type=S.ShelfLayer,
        root_specification=BodySpecification.box(
            name="fridge_shelf", scale=Scale(x=0.52, y=0.56, z=0.02)
        ),
    ).spawn(
        world=world, parent=cupboard.root, parent_T_self=T.from_xyz_rpy(x=x, y=y, z=z)
    )
    with world.modify_world():
        world.remove_semantic_annotation(semantic_annotation=cupboard)
        world.add_semantic_annotation(
            semantic_annotation=S.Fridge(root=cupboard.root, doors=list(cupboard.doors))
        )
    if with_floor:
        lay_floor(world, robot)
    context = StatechartContext.with_extensions(
        world=world,
        extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=0)],
    )
    return SimpleNamespace(
        world=world,
        robot=robot,
        context=context,
        milk=made["milk"],
        vase=made.get("vase"),
        mug=made.get("mug"),
        arm=robot.left_arm,
    )


def pull_arms_in(*, robot) -> None:
    """
    As before every drive, since the whole robot has to fit through.

    :param robot: The robot whose arms are pulled in.
    """
    from semantic_digital_twin.datastructures.definitions import StaticJointState

    for arm in robot.all_arms:
        parked = arm.get_joint_state_by_type(state_type=StaticJointState.PARK)
        for joint, position in zip(
            parked.connections, parked.target_values, strict=True
        ):
            joint.position = position
