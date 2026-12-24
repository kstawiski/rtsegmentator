"""Draw icon.ico and icon.icns from the logo in static/index.html. Run it again when the logo changes."""
import re
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent


def subpaths(data, steps=24):
    """Points of the M, h, v, l, c, s and Z commands that the logo uses."""
    tokens = re.findall(r"[A-Za-z]|-?(?:\d+\.\d+|\.\d+|\d+)", data)
    paths, points, x, y, index, command = [], [], 0.0, 0.0, 0, ""
    control = None

    def numbers(count):
        nonlocal index
        values = [float(value) for value in tokens[index:index + count]]
        index += count
        return values

    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
        lower, relative = command.lower(), command.islower()
        dx, dy = (x, y) if relative else (0.0, 0.0)
        if lower == "z":
            points.append(points[0])
            continue
        if lower == "m":
            points = [tuple(numbers(2))]
            paths.append(points)
        elif lower == "h":
            points.append((numbers(1)[0] + dx, y))
        elif lower == "v":
            points.append((x, numbers(1)[0] + dy))
        elif lower == "l":
            a, b = numbers(2)
            points.append((a + dx, b + dy))
        elif lower in "cs":
            if lower == "c":
                a, b = numbers(2)
                first = a + dx, b + dy
            else:
                first = (2 * x - control[0], 2 * y - control[1]) if control else (x, y)
            a, b, c, d = numbers(4)
            second, end = (a + dx, b + dy), (c + dx, d + dy)
            for step in range(1, steps + 1):
                t = step / steps
                weights = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
                points.append(tuple(sum(w * p[axis] for w, p in zip(weights, ((x, y), first, second, end)))
                                    for axis in (0, 1)))
            control = second
        if lower not in "cs":
            control = None
        x, y = points[-1]
    return paths


def draw(size, margin):
    canvas = max(size * 4, 2048)  # Drawn larger, then reduced for smooth edges.
    image = Image.new("RGBA", (canvas, canvas))
    pen = ImageDraw.Draw(image)
    edge = margin * canvas
    pen.rounded_rectangle([edge, edge, canvas - edge, canvas - edge], (canvas - 2 * edge) * 0.22, fill="#ffffff",
                          outline="#cfe0e0", width=max(1, canvas // 256))
    inner = (canvas - 2 * edge) * 0.8
    unit, offset = inner / 52, (canvas - inner) / 2
    logo = re.search(r'<svg class="brand-mark" viewBox="0 0 52 52".*?</svg>',
                     (HERE.parent / "static/index.html").read_text(encoding="utf-8"), re.S).group(0)
    group = {}
    for tag in re.findall(r"<(?:g|path)[^>]*>", logo):
        style = {**group, **dict(re.findall(r'([\w-]+)="([^"]*)"', tag))}
        if tag.startswith("<g"):
            group = style
            continue
        width = float(style.get("stroke-width", 0)) * unit
        for path in subpaths(style["d"]):
            points = [(offset + x * unit, offset + y * unit) for x, y in path]
            if style.get("fill", "none") != "none":
                pen.polygon(points, fill=style["fill"])
            if "stroke" in style:
                pen.line(points, fill=style["stroke"], width=round(width), joint="curve")
                for x, y in (points[0], points[-1]):
                    pen.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=style["stroke"])
        group.pop("d", None)
        if "stroke-linecap" in group:  # The group holds only the first path.
            group = {}
    return image.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    sizes = [16, 24, 32, 48, 64, 128, 256]
    icons = [draw(size, 0.02) for size in sizes]
    icons[-1].save(HERE / "icon.ico", sizes=[(size, size) for size in sizes], append_images=icons[:-1])
    # Apple leaves about ten percent around the tile for the shadow.
    draw(1024, 0.1).save(HERE / "icon.icns")
