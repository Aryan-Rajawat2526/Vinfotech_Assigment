"""Visible inspection regions in canonical plate pixels, not test-image rules.

Each measurement is (feature, inner radius, outer radius). Angular sectors
exclude surfaces hidden by another gear; angles increase clockwise from right.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    key: str
    name: str
    center: tuple[int, int]
    measurements: tuple[tuple[str, int, int], ...]
    sectors: tuple[tuple[int, int], ...] = ((0, 360),)
    tolerance: int = 8
    note: str = ""
    split_sectors: bool = False
    partial_visibility: bool = False


def component_specs() -> list[Component]:
    specs = []
    for location, center in [
        ("top_left", (61, 62)), ("top_right", (1228, 61)),
        ("bottom_left", (61, 835)), ("bottom_right", (1228, 835)),
    ]:
        specs.append(Component(f"bolt_{location}", f"Corner bolt: {location}", center,
                               (("gray", 0, 22), ("edge", 22, 35), ("metal", 0, 28)), tolerance=10))
        specs.append(Component(f"washer_{location}", f"Corner washer: {location}", center,
                               (("metal", 34, 39), ("metal", 41, 47))))
    specs += [
        Component("output_gear", "Large brass output gear", (344, 548),
                  (("brass", 155, 175), ("brass", 185, 200),
                   ("brass", 205, 218), ("brass", 225, 240))),
        Component("output_retainer", "Output gear washer and nut assembly", (336, 550),
                  (("yellow", 28, 38), ("yellow", 38, 48), ("yellow", 49, 58),
                   ("metal", 43, 50), ("metal", 50, 57), ("metal", 58, 66)),
                  note="A failed combined check does not independently identify a missing washer."),
        Component("idler_gear", "Middle (idler) gear", (696, 547),
                  (("metal", 105, 120), ("metal", 123, 135),
                   ("metal", 140, 149), ("metal", 155, 170)),
                  ((5, 40), (85, 160)), split_sectors=True),
        Component("idler_circlip", "Idler gear circlip", (692, 549),
                  (("clip", 0, 23), ("clip", 27, 35), ("clip", 35, 43), ("clip", 47, 54))),
        Component("compound_gear", "Compound gear (visible upper gear)", (819, 340),
                  (("metal", 130, 147), ("metal", 150, 163),
                   ("metal", 168, 180), ("metal", 185, 200)),
                  ((175, 218), (255, 300)), split_sectors=True),
        Component("compound_circlip", "Compound gear circlip", (814, 343),
                  (("clip", 0, 24), ("clip", 28, 36), ("clip", 36, 44), ("clip", 48, 55))),
        Component("bearing_idler", "Idler bearing block (visible ends)", (604, 414),
                  (("metal", 28, 38), ("metal", 40, 50)), ((150, 260),),
                  note="Only exposed support surfaces are observable.", partial_visibility=True),
        Component("bearing_compound", "Compound bearing block (visible ends)", (711, 190),
                  (("metal", 28, 38), ("metal", 40, 50)), ((160, 280),),
                  note="Only exposed support surfaces are observable.", partial_visibility=True),
    ]
    for key, center in [
        ("idler_upper", (611, 408)), ("idler_lower", (772, 682)),
        ("compound_upper", (711, 185)), ("compound_lower", (896, 514)),
    ]:
        specs.append(Component(f"bearing_screw_{key}", f"Bearing screw: {key}", center,
                               (("gray", 0, 13), ("edge", 14, 24), ("metal", 0, 18)),
                               tolerance=10))
    specs += [
        Component("motor", "Motor (visible housing rim)", (1049, 280),
                  (("metal", 88, 96), ("metal", 97, 104)), ((315, 360), (0, 75)),
                  note="Housing is partly hidden behind the pinion.", partial_visibility=True),
        Component("motor_mount", "Motor mounting plate (visible edge)", (1125, 352),
                  (("metal", 20, 32), ("metal", 32, 43)), ((330, 360), (0, 90))),
        Component("motor_screw_upper", "Upper motor mounting screw (visible portion)", (925, 225),
                  (("gray", 0, 9), ("edge", 7, 17)), tolerance=18,
                  note="Partly occluded by the compound gear; hidden area cannot be verified.", partial_visibility=True),
        Component("motor_screw_lower", "Lower motor mounting screw", (1127, 351),
                  (("gray", 0, 10), ("edge", 10, 19), ("metal", 0, 14))),
        Component("pinion", "Motor pinion gear", (1049, 280),
                  (("edge", 45, 58), ("edge", 63, 73),
                   ("edge", 74, 85), ("edge", 87, 96)),
                  ((280, 360), (0, 100))),
        Component("connector", "Cable connector seated at motor socket", (1049, 156),
                  (("gray", 0, 16), ("edge", 20, 28), ("metal", 32, 40))),
    ]
    return specs
