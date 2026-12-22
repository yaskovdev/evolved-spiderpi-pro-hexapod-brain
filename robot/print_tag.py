#!/usr/bin/env python3
"""
An A4 page to print: an AprilTag of family tag36h11 (as robot/tag_camera.py reads), its black square SIZE mm across
(the Tags session, robot/session.py --tags, wants 160), drawn as vector shapes, and a 100 mm line to check the print's
scale with a ruler. Print it at 100 % (actual size, not fitted to the page). Stood on its bottom edge, the page holds
the tag's centre 110 mm above the floor (the session wants 10-15 cm).

    python robot/print_tag.py OUT.pdf [id=0] [size=160]
"""
import sys

import cv2

A4 = (210.0, 297.0)
BOTTOM = 30.0
PT = 72 / 25.4


def cells(tag_id):
    """The tag's 8 x 8 cells, the top row first: True where black (the border and the code)."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.generateImageMarker(dictionary, tag_id, 8) < 128


def squares(tag_id=0, size=160.0):
    """The black rectangles (x, y, width, height; mm from the page's bottom left corner): each row's runs of black
    cells, the square's bottom BOTTOM mm above the page's."""
    grid = cells(tag_id)
    n, cell, left = len(grid), size / len(grid), (A4[0] - size) / 2
    out = []
    for r, row in enumerate(grid):
        c = 0
        while c < n:
            start = c
            while c < n and row[c]:
                c += 1
            if c > start:
                out.append((left + start * cell, BOTTOM + (n - 1 - r) * cell, (c - start) * cell, cell))
            c += 1
    return out


def text(x, y, words, points=11):
    words = words.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F1 {points} Tf {x * PT:.2f} {y * PT:.2f} Td ({words}) Tj ET\n"


def pdf(tag_id=0, size=160.0):
    """The page as a PDF file's bytes."""
    left, line = (A4[0] - size) / 2, BOTTOM + size + 35
    shapes = "".join(f"{x * PT:.3f} {y * PT:.3f} {w * PT:.3f} {h * PT:.3f} re\n" for x, y, w, h in squares(tag_id, size))
    ruler = "".join(f"{a * PT:.2f} {b * PT:.2f} m {c * PT:.2f} {d * PT:.2f} l\n" for a, b, c, d in
                    ((left, line, left + 100, line), (left, line - 3, left, line + 3),
                     (left + 100, line - 3, left + 100, line + 3)))
    content = ("0 g\n" + shapes + "f\n" + f"{0.4 * PT:.2f} w\n" + ruler + "S\n"
               + text(left, line + 20, f"tag36h11, id {tag_id}: the black square {size:g} mm across")
               + text(left, line + 13, "Print at 100 % (actual size): the line below must measure 100 mm.")
               + text(left, line + 6, "Stand the page on its bottom edge: the tag's centre is then "
                                      f"{BOTTOM + size / 2:g} mm above the floor."))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4[0] * PT:.2f} {A4[1] * PT:.2f}] /Contents 4 0 R "
               "/Resources << /Font << /F1 5 0 R >> >> >>",
               f"<< /Length {len(content)} >>\nstream\n{content}endstream",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("ascii")
    table = "".join(f"{o:010d} 00000 n \n" for o in offsets)
    return out + (f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
                  f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF\n").encode()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    with open(sys.argv[1], "wb") as f:
        f.write(pdf(int(opts.get("id", 0)), float(opts.get("size", 160))))
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
