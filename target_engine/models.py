"""Which whole-body CT model supplies a structure.

This is not in spec.py because a change of that file invalidates every verification record of the protocols.
"""

# In TotalSegmentator's newer whole-body CT model the first sacral vertebra is part of the sacrum,
# and vertebrae_L6 takes its place in the list. These names do not stand for the same region in both.
SPINE_DIFFERS = {"sacrum", "vertebrae_S1", "vertebrae_L6"}


def model_for(source, tasks):
    """The model that supplies a structure when these models have results. total_v3 stands in for total."""
    if source["task"] == "total" and source["roi"] not in SPINE_DIFFERS and "total_v3" in tasks:
        return "total_v3"
    return source["task"]
