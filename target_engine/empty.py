"""Operation semantics for excluded operands and computed empty masks."""

# Each row gives the action on an empty first input and on later empty inputs.
# A drop with no surviving input also yields an empty step.
EMPTY_INPUTS = {
    "union": ("drop", "drop"),
    "slicewise_hull": ("drop", "drop"),
    "subtract": ("empty", "drop"),
    "preserve": ("empty", "drop"),
    "intersection": ("empty", "empty"),
    "limit_extent": ("empty", "block"),
    "split_side": ("empty", "block"),
    "keep_components_touching": ("empty", "empty"),
    "expand": ("empty", None),
    "contract": ("empty", None),
    "wall": ("empty", None),
    "keep_largest_component": ("empty", None),
    "fill_holes": ("empty", None),
}
