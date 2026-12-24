"""Shared JSON shapes for the response format and local checks."""
def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def array(items):
    return dict(type="array", items=items)


STRING = dict(type="string")
VALUE = dict(oneOf=[dict(type="null"), dict(type="boolean"), STRING, array(STRING)])
ANSWERS = record(answers=array(record(id=STRING, value=VALUE, excerpts=array(STRING))))
SENTENCES = array(record(text=STRING, ids=array(STRING)))


def rows(answer, section, fields):
    items = answer.get(section)
    if not isinstance(items, list) or any(
            not isinstance(item, dict) or item.keys() != fields.keys() or
            any(not isinstance(item[key], kind) for key, kind in fields.items()) for item in items):
        raise ValueError(f"Missing or invalid fields in {section}")
    return items
