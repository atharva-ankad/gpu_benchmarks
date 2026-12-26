"""Small deterministic demonstration library, loaded only on request."""

import math
from functools import lru_cache
from pathlib import Path

import pymupdf as pdf

HERE = Path(__file__).parent


def color(hexcode):
    return tuple(bytes.fromhex(hexcode)[i] / 255 for i in range(3))


def report(solar):
    with pdf.open() as book:

        def sheet():
            page = book.new_page(width=720, height=480)
            page.draw_rect(page.rect, color=None, fill=bg)
            return page

        def text(x, y, s, size, bold=False, c=None):
            page.insert_text(
                (x, y), s, fontname="hebo" if bold else "helv", fontsize=size, color=c or ink
            )

        bg, ink, accent = map(
            color, ("fff1d9", "45291e", "f3653a") if solar else ("123d48", "edfff8", "7ce5c4")
        )
        page = sheet()
        text(
            42,
            53,
            "FOLIO    /    FIELD NOTES                                         SERIES    0"
            + ("2" if solar else "1"),
            14,
            True,
        )
        page.draw_line((42, 72), (678, 72), color=ink, width=1)
        if solar:
            text(39, 155, "Solar energy", 58, True)
            text(42, 211, "Daily power output", 28)
            for i in range(33):
                x = 48 + i * 19
                h = 16 + 164 * math.sin(i * math.pi / 32) ** 2
                page.draw_rect((x, 419 - h, x + 11, 419), color=None, fill=accent)
            for i, label in enumerate(["06:00", "09:00", "12:00", "15:00", "18:00"]):
                text(42 + 147 * i, 451, label, 15, True)
            text(490, 201, "Peak at noon", 19, True, accent)
        else:
            text(39, 160, "Orbital", 61, True)
            text(39, 226, "mission", 61, True)
            text(42, 285, "Launch schedule", 25)
            center = pdf.Point(512, 232)
            for i in range(17):
                r = 140 - i * 4
                page.draw_oval(
                    (512 - r, 232 - r / 2, 512 + r, 232 + r / 2),
                    color=accent,
                    width=1.6,
                    morph=(center, pdf.Matrix(32 + i * 6)),
                )
            page.draw_circle((588, 137), 12, color=None, fill=color("ffac70"))
            text(42, 425, "Flight plan    /    Sample mission", 17)
            page = sheet()
            text(42, 66, "FLIGHT PLAN     /     02", 16, True, accent)
            text(42, 148, "Mission timeline", 50, True)
            for i, (t, event) in enumerate(
                [
                    ("09:45", "Rocket launch"),
                    ("10:16", "Enter orbit"),
                    ("13:30", "Deploy weather satellite"),
                ]
            ):
                y = 218 + 74 * i
                page.draw_line((42, y - 34), (660, y - 34), color=accent)
                text(42, y, t, 28, True, accent)
                text(204, y, event, 28)
            text(42, 440, "Illustrative schedule. All times in UTC.", 16)
        return book.tobytes(no_new_id=True, deflate=True)


@lru_cache(maxsize=1)
def samples():
    return {
        "Orbital mission.pdf": report(False),
        "Astronaut.png": (HERE.parent / "tests/fixtures/astronaut.png").read_bytes(),
        "Solar energy.pdf": report(True),
        "Tarantula Nebula.jpg": (HERE / "PIA23646.jpg").read_bytes(),
    }
