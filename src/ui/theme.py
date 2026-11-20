"""Shared colors and dimensions for a quiet, paper-like teaching interface."""

from ..model.environment import Tile


def _mix(a, b, t):
    """Blend hex colour a toward b by t (0..1)."""
    ca = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


LIGHT = {
    "BACKGROUND": "#f5f4f0",
    "SURFACE": "#ffffff",
    "BORDER": "#d6d7d2",
    "TEXT": "#292e30",
    "MUTED": "#60686b",
    "BLUE": "#326b87",
    "GREEN": "#34694c",
    "RED": "#a04438",
    "YELLOW": "#87671c",
    "BUTTON": "#ffffff",
    "BUTTON_HOVER": "#e9eeeb",
    "BUTTON_ACTIVE": "#dce9e1",
    "SELECTION": "#e4eef2",
    "VISIT_HIGH": "#accbb6",
    "TRAIL": "#7e9aa7",
    "TILE_COLORS": {
        Tile.EMPTY: "#ffffff",
        Tile.START: "#e4eee5",
        Tile.GOAL: "#f4ebc9",
        Tile.TRAP: "#f3e1dc",
        Tile.WALL: "#d9dcd9",
        Tile.WATER: "#e0edf2",
    },
}

# Same colours as the v2 presentation: warm dark grey, soft panels, blue / green / orange accents.
_SURFACE, _BLUE, _GREEN, _RED, _YELLOW = "#3c3741", "#41a6f6", "#38b764", "#ef7d57", "#d6b656"
DARK = {
    "BACKGROUND": "#332f35",
    "SURFACE": _SURFACE,
    "BORDER": "#4a444f",
    "TEXT": "#eaeaea",
    "MUTED": "#a198a9",
    "BLUE": _BLUE,
    "GREEN": _GREEN,
    "RED": _RED,
    "YELLOW": _YELLOW,
    "BUTTON": _SURFACE,
    "BUTTON_HOVER": "#46414b",
    "BUTTON_ACTIVE": _mix(_SURFACE, _GREEN, 0.28),
    "SELECTION": _mix(_SURFACE, _BLUE, 0.22),
    "VISIT_HIGH": _mix(_SURFACE, _GREEN, 0.65),
    "TRAIL": "#a198a9",
    "TILE_COLORS": {
        Tile.EMPTY: _SURFACE,
        Tile.START: _mix(_SURFACE, _GREEN, 0.18),
        Tile.GOAL: _mix(_SURFACE, _YELLOW, 0.2),
        Tile.TRAP: _mix(_SURFACE, _RED, 0.18),
        Tile.WALL: "#2b272e",
        Tile.WATER: _mix(_SURFACE, _BLUE, 0.18),
    },
}

# Route in the adventure view: strong yellow with a dark outline reads on every sprite.
ROUTE = "#ffd23f"
ROUTE_OUTLINE = "#1f1c23"
ROUTE_TILE = (255, 236, 160, 70)

DARK_MODE = False


def apply(dark):
    """Switch the module-level colours used by the dashboard."""
    global DARK_MODE
    DARK_MODE = dark
    globals().update(DARK if dark else LIGHT)


apply(False)

TILE_NAMES = {
    Tile.EMPTY: "Empty",
    Tile.START: "Start",
    Tile.GOAL: "Goal",
    Tile.TRAP: "Trap",
    Tile.WALL: "Wall",
    Tile.WATER: "Water",
}

DEFAULT_SIZE = (1240, 860)
MIN_SIZE = (1080, 720)
MARGIN = 24
GAP = 24
ROW_HEIGHT = 28
SPEEDS = (1, 5, 10, 20)
VIEWS = ("Policy", "Q-values", "Visits", "Table")
