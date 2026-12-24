"""Shared export and viewer rules for marking incomplete structures."""


def partial_causes(item):
    annotations = item.get("annotations", {})
    causes = []
    if annotations.get("constructibility") == "partial":
        causes.append("protocol_partial")
    if item["truncated_inputs"]:
        causes.append("truncated_inputs")
    if item["outcome"] == "constructed_with_omissions":
        causes.append("omitted_inputs")
    if "target_part_missing" in annotations.get("part_of_target", {}).get("warnings", []):
        causes.append("target_part_missing")
    return causes
