"""Browser GUI for exploring signed-symmetric 2D directional coverage.

The live GUI is browser/SVG based to avoid native GUI backend issues on macOS.
It starts from one positive alphabet value. The user can add more values with
the plus button. The negative side is mirrored and zero is fixed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

DEFAULT_LEVELS = (1.0,)
DEFAULT_MODE = "signed"
DEFAULT_NEW_LEVEL = 1.0
DEFAULT_SNAPSHOT_PATH = (
    REPO_ROOT
    / "results"
    / "fp4_e2m1_unit_vectors_2d"
    / "interactive_fp4_e2m1_snapshot.png"
)


def parse_levels(raw_levels: str) -> tuple[float, ...]:
    try:
        levels = tuple(float(part.strip()) for part in raw_levels.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected comma-separated numeric levels, for example: 1 or 0.5,1,1.5,2,3,4,6"
        ) from exc

    if not levels:
        raise argparse.ArgumentTypeError("Expected at least one alphabet level.")
    return levels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Start a browser GUI for changing a 2D scalar "
            "alphabet and watching the grid/codebook update."
        )
    )
    parser.add_argument(
        "--levels",
        type=parse_levels,
        default=DEFAULT_LEVELS,
        help="Initial slider values, comma-separated (default: 1)",
    )
    parser.add_argument(
        "--mode",
        choices=("signed", "arbitrary"),
        default=DEFAULT_MODE,
        help=(
            "Alphabet mode: signed mirrors non-negative slider values and adds zero; "
            "arbitrary uses slider values exactly (default: signed)"
        ),
    )
    parser.add_argument(
        "--max-level",
        type=float,
        default=12.0,
        help="Absolute slider bound; arbitrary mode ranges from -max-level to +max-level (default: 12)",
    )
    parser.add_argument(
        "--dedup-decimals",
        type=int,
        default=12,
        help="Decimal places used before deduplicating normalized directions (default: 12)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local web-server port. If busy, the next free port is used (default: 8765)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser; just print the local URL.",
    )
    parser.add_argument(
        "--save-snapshot",
        type=Path,
        nargs="?",
        const=DEFAULT_SNAPSHOT_PATH,
        default=None,
        help=(
            "Save a non-interactive PNG snapshot instead of starting the browser GUI. "
            f"Default path when no value is supplied: {DEFAULT_SNAPSHOT_PATH}"
        ),
    )
    args = parser.parse_args()
    if args.max_level <= 0.0:
        parser.error("--max-level must be greater than zero.")
    if args.mode == "signed" and any(level < 0.0 for level in args.levels):
        parser.error("--levels cannot contain negative values in signed mode.")
    return args


def configure_matplotlib_backend() -> None:
    import matplotlib

    matplotlib.use("Agg")


def import_snapshot_modules() -> tuple[object, object, object, object]:
    try:
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Circle
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "Snapshot mode requires matplotlib and numpy. "
            f"Install them with: {REPO_ROOT / '.venv' / 'bin' / 'python'} -m pip install matplotlib numpy"
        ) from exc

    return LineCollection, Circle, plt, np


def unique_sorted(values: object, np: object) -> object:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    values[values == 0.0] = 0.0
    values = np.unique(values)
    values.sort()
    return values


def build_symmetric_alphabet(positive_levels: object, np: object) -> object:
    positive = np.asarray(positive_levels, dtype=np.float64)
    positive = positive[np.isfinite(positive)]
    positive = positive[positive > 0.0]
    positive = unique_sorted(positive, np)
    if positive.size == 0:
        return np.array([0.0], dtype=np.float64)

    values = np.concatenate((-positive[::-1], np.array([0.0]), positive))
    return unique_sorted(values, np)


def build_arbitrary_alphabet(levels: object, np: object) -> object:
    values = np.asarray(levels, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.array([0.0], dtype=np.float64)
    return unique_sorted(values, np)


def enumerate_grid_vectors(values: object, dimension: int, np: object) -> object:
    grid_iter = itertools.product(values.tolist(), repeat=dimension)
    grid = np.fromiter(
        (scalar for vector in grid_iter for scalar in vector),
        dtype=np.float64,
        count=(len(values) ** dimension) * dimension,
    )
    return grid.reshape(-1, dimension)


def deduplicate_directions_with_raw_endpoints(
    raw_vectors: object,
    *,
    decimals: int,
    np: object,
) -> tuple[object, object]:
    norms = np.linalg.norm(raw_vectors, axis=1)
    keep = norms > 0.0
    raw_vectors = raw_vectors[keep]
    norms = norms[keep]
    unit_candidates = raw_vectors / norms[:, None]
    rounded = np.round(unit_candidates, decimals=decimals)
    _, first_indices, inverse = np.unique(
        rounded,
        axis=0,
        return_index=True,
        return_inverse=True,
    )

    order = np.argsort(first_indices)
    representative_indices = []
    for group_index in inverse[first_indices[order]]:
        candidate_indices = np.flatnonzero(inverse == group_index)
        max_norm_index = candidate_indices[np.argmax(norms[candidate_indices])]
        representative_indices.append(max_norm_index)

    representative_indices = np.asarray(representative_indices, dtype=np.int64)
    unnormalized_vectors = raw_vectors[representative_indices]
    unit_vectors = unnormalized_vectors / norms[representative_indices, None]
    return unit_vectors, unnormalized_vectors


def build_codebook_geometry(
    levels: object,
    *,
    alphabet_mode: str,
    dedup_decimals: int,
    np: object,
) -> tuple[object, object, object, object, object]:
    if alphabet_mode == "signed":
        alphabet = build_symmetric_alphabet(levels, np)
    elif alphabet_mode == "arbitrary":
        alphabet = build_arbitrary_alphabet(levels, np)
    else:
        raise ValueError("alphabet_mode must be 'signed' or 'arbitrary'")

    raw_vectors = enumerate_grid_vectors(alphabet, dimension=2, np=np)
    unit_vectors, unnormalized_vectors = deduplicate_directions_with_raw_endpoints(
        raw_vectors,
        decimals=dedup_decimals,
        np=np,
    )
    scale = float(np.max(np.abs(alphabet)))
    if scale == 0.0:
        scaled_alphabet = np.array([], dtype=np.float64)
        scaled_unnormalized_vectors = np.empty((0, 2), dtype=np.float64)
        return (
            alphabet,
            scaled_alphabet,
            unit_vectors,
            unnormalized_vectors,
            scaled_unnormalized_vectors,
        )

    scaled_alphabet = alphabet / scale
    scaled_unnormalized_vectors = unnormalized_vectors / scale
    return alphabet, scaled_alphabet, unit_vectors, unnormalized_vectors, scaled_unnormalized_vectors


def draw_snapshot_plot(
    ax: object,
    *,
    levels: object,
    alphabet_mode: str,
    dedup_decimals: int,
    np: object,
    line_collection_cls: object,
    circle_cls: object,
) -> None:
    _, scaled_alphabet, unit_vectors, _, scaled_raw = build_codebook_geometry(
        levels,
        alphabet_mode=alphabet_mode,
        dedup_decimals=dedup_decimals,
        np=np,
    )

    ax.clear()
    for value in scaled_alphabet:
        ax.axhline(value, color="0.88", linewidth=0.8, zorder=0)
        ax.axvline(value, color="0.88", linewidth=0.8, zorder=0)

    ax.add_patch(
        circle_cls((0, 0), 1.0, fill=False, color="0.42", linewidth=1.4, zorder=2)
    )

    unit_segments = np.stack([np.zeros_like(unit_vectors), unit_vectors], axis=1)
    ax.add_collection(
        line_collection_cls(
            unit_segments,
            colors="#0d3a6d",
            linewidths=1.8,
            alpha=0.32,
            zorder=3,
        )
    )

    extension_mask = np.linalg.norm(scaled_raw, axis=1) > 1.0 + 1e-12
    extension_segments = np.stack(
        [unit_vectors[extension_mask], scaled_raw[extension_mask]],
        axis=1,
    )
    ax.add_collection(
        line_collection_cls(
            extension_segments,
            colors="#0d3a6d",
            linewidths=1.5,
            alpha=0.22,
            zorder=3,
        )
    )
    ax.scatter(
        scaled_raw[extension_mask, 0],
        scaled_raw[extension_mask, 1],
        s=14,
        color="#d08a20",
        edgecolor="white",
        linewidth=0.25,
        zorder=4,
    )
    ax.scatter(
        unit_vectors[:, 0],
        unit_vectors[:, 1],
        s=22,
        color="#b2382d",
        edgecolor="white",
        linewidth=0.35,
        zorder=5,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_title(
        "Directional Coverage Explorer",
        fontsize=20,
        fontfamily="Helvetica",
        fontweight="heavy",
        pad=16,
    )
    ax.axis("off")


def save_snapshot(
    path: Path,
    *,
    levels: object,
    alphabet_mode: str,
    dedup_decimals: int,
    plt: object,
    np: object,
    line_collection_cls: object,
    circle_cls: object,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    draw_snapshot_plot(
        ax,
        levels=levels,
        alphabet_mode=alphabet_mode,
        dedup_decimals=dedup_decimals,
        np=np,
        line_collection_cls=line_collection_cls,
        circle_cls=circle_cls,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def build_web_page(
    *,
    initial_levels: tuple[float, ...],
    alphabet_mode: str,
    max_level: float,
    dedup_decimals: int,
) -> str:
    config = {
        "initialLevels": list(initial_levels),
        "defaultLevels": list(DEFAULT_LEVELS),
        "initialMode": alphabet_mode,
        "defaultMode": DEFAULT_MODE,
        "newLevelDefault": DEFAULT_NEW_LEVEL,
        "maxLevel": max(max_level, max(abs(level) for level in initial_levels) * 1.2),
        "dedupDecimals": dedup_decimals,
    }
    config_json = json.dumps(config)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Directional Coverage Explorer</title>
  <style>
    :root {{
      color-scheme: light;
      --panel: #f6f7f8;
      --border: #d8dde3;
      --text: #1f2933;
      --muted: #66727f;
      --blue: #0d3a6d;
      --red: #b2382d;
      --orange: #d08a20;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--text);
      background: white;
      overflow: auto;
    }}
    main {{
      min-height: 100vh;
      display: grid;
      grid-template-columns: minmax(660px, 1fr) 360px;
    }}
    .plot-panel {{
      min-width: 0;
      padding: 22px 24px 24px;
      display: grid;
      grid-template-rows: auto auto auto;
      align-content: start;
      gap: 18px;
    }}
    h1 {{
      margin: 0;
      font-size: clamp(28px, 3.4vw, 48px);
      line-height: 1.05;
      font-weight: 800;
      letter-spacing: 0;
      text-align: center;
    }}
    #plot {{
      width: min(100%, 76vh, 920px);
      height: auto;
      aspect-ratio: 1;
      justify-self: center;
      display: block;
    }}
    .error-metric {{
      justify-self: center;
      text-align: center;
    }}
    .error-label {{
      color: var(--muted);
      font-size: 15.5px;
      font-weight: 700;
      letter-spacing: 0;
      text-transform: uppercase;
    }}
    .error-value {{
      color: var(--blue);
      font-size: clamp(36px, 6vw, 73px);
      font-weight: 800;
      letter-spacing: 0;
      line-height: 0.95;
      margin-top: 6px;
      font-variant-numeric: tabular-nums;
    }}
    aside {{
      border-left: 1px solid var(--border);
      background: var(--panel);
      padding: 22px 18px;
      overflow-y: auto;
      max-height: 100vh;
    }}
    @media (max-width: 1080px) {{
      body {{ overflow: auto; }}
      main {{
        grid-template-columns: 1fr;
      }}
      aside {{
        border-left: 0;
        border-top: 1px solid var(--border);
        max-height: none;
      }}
      #plot {{
        width: min(100%, 82vh, 760px);
      }}
    }}
    .section-title {{
      font-size: 15px;
      font-weight: 700;
      margin-bottom: 14px;
    }}
    .mode-control {{
      display: grid;
      gap: 8px;
      margin-bottom: 18px;
    }}
    .mode-option {{
      display: flex;
      align-items: flex-start;
      gap: 8px;
      padding: 9px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: white;
      color: var(--text);
      font-size: 13px;
      line-height: 1.25;
    }}
    .mode-option input {{
      margin-top: 1px;
    }}
    .mode-option span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-top: 2px;
    }}
    .slider-row {{
      display: grid;
      grid-template-columns: 34px minmax(0, 1fr) 70px 34px;
      align-items: center;
      gap: 8px;
      margin: 11px 0;
    }}
    label {{
      font-size: 13px;
      font-weight: 700;
      color: var(--muted);
    }}
    input[type="range"] {{
      width: 100%;
      accent-color: var(--blue);
    }}
    input[type="number"] {{
      width: 70px;
      padding: 5px 6px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font: inherit;
      background: white;
    }}
    .button-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 18px 0 20px;
    }}
    button {{
      border: 1px solid var(--border);
      border-radius: 6px;
      background: white;
      padding: 8px 10px;
      font: inherit;
      cursor: pointer;
    }}
    button:hover {{ background: #eef2f6; }}
    .remove-level {{
      width: 30px;
      height: 30px;
      padding: 0;
      font-size: 18px;
      line-height: 1;
      color: #8a3030;
    }}
    .remove-level:disabled {{
      color: #a9b0b8;
      cursor: not-allowed;
      background: #f3f5f7;
    }}
    .stats {{
      border-top: 1px solid var(--border);
      padding-top: 16px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      line-height: 1.45;
      white-space: pre-wrap;
      color: #29323d;
    }}
    .warning {{
      display: none;
      margin: 14px 0 0;
      padding: 10px 12px;
      border: 1px solid #e2a336;
      border-radius: 6px;
      background: #fff7e6;
      color: #6f4a00;
      font-size: 13px;
      line-height: 1.35;
    }}
    .legend {{
      display: grid;
      grid-template-columns: 16px 1fr;
      gap: 8px;
      margin-top: 14px;
      font-size: 12px;
      color: var(--muted);
    }}
    .swatch {{
      width: 14px;
      height: 14px;
      border-radius: 50%;
      margin-top: 1px;
    }}
    .red {{ background: var(--red); }}
    .orange {{ background: var(--orange); }}
    .line {{
      height: 3px;
      width: 14px;
      margin-top: 7px;
      background: rgba(13, 58, 109, 0.4);
      border-radius: 2px;
    }}
  </style>
</head>
<body>
  <main>
    <section class="plot-panel">
      <h1>Directional Coverage Explorer</h1>
      <svg id="plot" viewBox="0 0 900 900" role="img" aria-label="Directional coverage plot"></svg>
      <div id="error-metric" class="error-metric" aria-live="polite">
        <div class="error-label">Worst-case directional error</div>
        <div id="error-value" class="error-value">n/a</div>
      </div>
    </section>
    <aside>
      <div class="section-title">Alphabet mode</div>
      <div class="mode-control">
        <label class="mode-option">
          <input type="radio" name="alphabet-mode" value="signed">
          <div>Signed symmetric<span>Define nonzero positive values; negatives and zero are implicit.</span></div>
        </label>
        <label class="mode-option">
          <input type="radio" name="alphabet-mode" value="arbitrary">
          <div>Arbitrary<span>Define every alphabet value explicitly, including negatives or zero.</span></div>
        </label>
      </div>
      <div id="level-title" class="section-title">Positive alphabet levels</div>
      <div id="sliders"></div>
      <div class="button-row">
        <button id="add-level" title="Add alphabet value">+ Add value</button>
        <button id="reset">Reset</button>
        <button id="download-svg">Download SVG</button>
        <button id="download-png">Download PNG</button>
      </div>
      <div class="legend">
        <span class="line"></span><span>unit directions and outside-circle extensions</span>
        <span class="swatch red"></span><span>deduplicated unit codebook point</span>
        <span class="swatch orange"></span><span>scaled unnormalized FP4 grid endpoint outside unit circle</span>
      </div>
      <div id="warning" class="warning"></div>
      <div id="stats" class="stats"></div>
    </aside>
  </main>
  <script>
    const CONFIG = {config_json};
    const SVG_NS = "http://www.w3.org/2000/svg";
    const LIMIT = 1.08;
    const SIZE = 900;
    const EPS = 1e-12;
    const slidersContainer = document.getElementById("sliders");
    const levelTitle = document.getElementById("level-title");
    const svg = document.getElementById("plot");
    const errorValue = document.getElementById("error-value");
    const stats = document.getElementById("stats");
    const warning = document.getElementById("warning");
    const sliderState = [];
    let alphabetMode = CONFIG.initialMode;

    function uniqueSorted(values) {{
      const filtered = values
        .filter((value) => Number.isFinite(value))
        .map((value) => Math.abs(value) === 0 ? 0 : value);
      return Array.from(new Set(filtered)).sort((a, b) => a - b);
    }}

    function buildAlphabet(levels, mode) {{
      if (mode === "arbitrary") {{
        const explicit = uniqueSorted(levels);
        return explicit.length ? explicit : [0];
      }}

      const positive = uniqueSorted(levels.filter((value) => value > 0));
      if (positive.length === 0) {{
        return [0];
      }}
      const values = [...positive].reverse().map((value) => -value);
      values.push(0, ...positive);
      return uniqueSorted(values);
    }}

    function roundKey(x, y, decimals) {{
      return `${{x.toFixed(decimals)}},${{y.toFixed(decimals)}}`;
    }}

    function buildGeometry(levels, mode) {{
      const alphabet = buildAlphabet(levels, mode);
      const groups = new Map();
      const order = [];
      for (const x of alphabet) {{
        for (const y of alphabet) {{
          const norm = Math.hypot(x, y);
          if (norm <= 0) continue;
          const ux = x / norm;
          const uy = y / norm;
          const key = roundKey(ux, uy, CONFIG.dedupDecimals);
          if (!groups.has(key)) {{
            groups.set(key, {{ unit: [ux, uy], raw: [x, y], norm }});
            order.push(key);
          }} else if (norm > groups.get(key).norm) {{
            groups.get(key).raw = [x, y];
            groups.get(key).norm = norm;
          }}
        }}
      }}

      const unitVectors = [];
      const rawVectors = [];
      for (const key of order) {{
        const group = groups.get(key);
        const norm = Math.hypot(group.raw[0], group.raw[1]);
        unitVectors.push([group.raw[0] / norm, group.raw[1] / norm]);
        rawVectors.push(group.raw);
      }}

      const scale = Math.max(...alphabet.map((value) => Math.abs(value)));
      const scaledAlphabet = scale > 0 ? alphabet.map((value) => value / scale) : [];
      const scaledRaw = scale > 0 ? rawVectors.map(([x, y]) => [x / scale, y / scale]) : [];
      const rawVectorCount = alphabet.length ** 2 - (alphabet.includes(0) ? 1 : 0);
      return {{ alphabet, scaledAlphabet, unitVectors, rawVectors, scaledRaw, rawVectorCount }};
    }}

    function angularCoverageStats(unitVectors) {{
      if (unitVectors.length === 0) {{
        return {{ largestGapDegrees: null, worstErrorDegrees: null }};
      }}

      const fullCircle = 2 * Math.PI;
      const angles = unitVectors
        .map(([ux, uy]) => {{
          const angle = Math.atan2(uy, ux);
          return angle < 0 ? angle + fullCircle : angle;
        }})
        .sort((a, b) => a - b);

      let largestGap = fullCircle;
      if (angles.length > 1) {{
        largestGap = 0;
        for (let index = 0; index < angles.length; index += 1) {{
          const current = angles[index];
          const next = angles[(index + 1) % angles.length];
          const gap = index === angles.length - 1
            ? next + fullCircle - current
            : next - current;
          largestGap = Math.max(largestGap, gap);
        }}
      }}

      return {{
        largestGapDegrees: largestGap * 180 / Math.PI,
        worstErrorDegrees: largestGap * 90 / Math.PI,
      }};
    }}

    function sx(x) {{
      return ((x + LIMIT) / (2 * LIMIT)) * SIZE;
    }}

    function sy(y) {{
      return ((LIMIT - y) / (2 * LIMIT)) * SIZE;
    }}

    function makeElement(name, attrs = {{}}) {{
      const el = document.createElementNS(SVG_NS, name);
      for (const [key, value] of Object.entries(attrs)) {{
        el.setAttribute(key, value);
      }}
      return el;
    }}

    function line(x1, y1, x2, y2, attrs) {{
      return makeElement("line", {{
        x1: sx(x1), y1: sy(y1), x2: sx(x2), y2: sy(y2), ...attrs
      }});
    }}

    function circle(x, y, r, attrs) {{
      return makeElement("circle", {{ cx: sx(x), cy: sy(y), r, ...attrs }});
    }}

    function currentLevels() {{
      return sliderState.map((item) => Number(item.range.value));
    }}

    function sliderMinimum() {{
      return alphabetMode === "arbitrary" ? -CONFIG.maxLevel : 0;
    }}

    function clipValue(value) {{
      return Math.min(CONFIG.maxLevel, Math.max(sliderMinimum(), value));
    }}

    function normalizedSliderValue(value) {{
      const numeric = Number(value) || 0;
      return alphabetMode === "signed" ? Math.abs(numeric) : numeric;
    }}

    function formatValues(values) {{
      return values.map((value) => Number(value).toPrecision(4).replace(/\\.0+$/, "")).join(", ");
    }}

    function formatDegrees(value) {{
      return value === null ? "n/a" : `${{value.toFixed(2)}} deg`;
    }}

    function render() {{
      const geometry = buildGeometry(currentLevels(), alphabetMode);
      const coverage = angularCoverageStats(geometry.unitVectors);
      svg.replaceChildren();

      const gridGroup = makeElement("g", {{ "stroke": "#dfe2e5", "stroke-width": "1" }});
      for (const value of geometry.scaledAlphabet) {{
        gridGroup.appendChild(line(-LIMIT, value, LIMIT, value, {{}}));
        gridGroup.appendChild(line(value, -LIMIT, value, LIMIT, {{}}));
      }}
      svg.appendChild(gridGroup);

      svg.appendChild(makeElement("circle", {{
        cx: sx(0), cy: sy(0), r: (1 / (2 * LIMIT)) * SIZE,
        fill: "none", stroke: "#6a6a6a", "stroke-width": "2.2"
      }}));

      const baseGroup = makeElement("g", {{
        stroke: "#0d3a6d", "stroke-width": "2.1", "stroke-opacity": "0.32",
        "stroke-linecap": "round"
      }});
      for (const [ux, uy] of geometry.unitVectors) {{
        baseGroup.appendChild(line(0, 0, ux, uy, {{}}));
      }}
      svg.appendChild(baseGroup);

      const extensionGroup = makeElement("g", {{
        stroke: "#0d3a6d", "stroke-width": "1.8", "stroke-opacity": "0.22",
        "stroke-linecap": "round"
      }});
      const endpointGroup = makeElement("g");
      let extensionCount = 0;
      geometry.scaledRaw.forEach(([rx, ry], index) => {{
        if (Math.hypot(rx, ry) > 1 + EPS) {{
          extensionCount += 1;
          const [ux, uy] = geometry.unitVectors[index];
          extensionGroup.appendChild(line(ux, uy, rx, ry, {{}}));
          endpointGroup.appendChild(circle(rx, ry, 3.4, {{
            fill: "#d08a20", stroke: "white", "stroke-width": "0.6"
          }}));
        }}
      }});
      svg.appendChild(extensionGroup);
      svg.appendChild(endpointGroup);

      const unitPointGroup = makeElement("g");
      for (const [ux, uy] of geometry.unitVectors) {{
        unitPointGroup.appendChild(circle(ux, uy, 3.9, {{
          fill: "#b2382d", stroke: "white", "stroke-width": "0.7"
        }}));
      }}
      svg.appendChild(unitPointGroup);

      errorValue.textContent = formatDegrees(coverage.worstErrorDegrees);

      stats.textContent = [
        `unique directions: ${{geometry.unitVectors.length}}`,
        `raw nonzero vectors: ${{geometry.rawVectorCount}}`,
        `extensions: ${{extensionCount}}`,
        `largest angular gap: ${{formatDegrees(coverage.largestGapDegrees)}}`,
        `worst directional error: ${{formatDegrees(coverage.worstErrorDegrees)}}`,
        `mode: ${{alphabetMode === "signed" ? "signed symmetric" : "arbitrary"}}`,
        "",
        "alphabet:",
        formatValues(geometry.alphabet),
        "",
        "scaled alphabet:",
        geometry.scaledAlphabet.length ? formatValues(geometry.scaledAlphabet) : "none",
      ].join("\\n");

      if (geometry.unitVectors.length === 0) {{
        warning.textContent = "The alphabet contains no nonzero values, so the codebook has no nonzero representable vectors and no directions to plot.";
        warning.style.display = "block";
      }} else {{
        warning.textContent = "";
        warning.style.display = "none";
      }}
    }}

    function addSlider(index, initialValue) {{
      const row = document.createElement("div");
      row.className = "slider-row";

      const label = document.createElement("label");
      label.textContent = `a${{index + 1}}`;
      label.setAttribute("for", `level-${{index}}`);

      const range = document.createElement("input");
      range.type = "range";
      range.id = `level-${{index}}`;
      range.min = String(sliderMinimum());
      range.max = String(CONFIG.maxLevel);
      range.step = "0.01";
      range.value = String(clipValue(normalizedSliderValue(initialValue)));

      const number = document.createElement("input");
      number.type = "number";
      number.min = String(sliderMinimum());
      number.max = String(CONFIG.maxLevel);
      number.step = "0.01";
      number.value = range.value;

      const removeButton = document.createElement("button");
      removeButton.type = "button";
      removeButton.className = "remove-level";
      removeButton.textContent = "-";
      removeButton.title = "Remove this alphabet value";
      removeButton.setAttribute("aria-label", `Remove alphabet value a${{index + 1}}`);

      function syncFromRange() {{
        number.value = Number(range.value).toFixed(3).replace(/\\.0+$/, "");
        render();
      }}

      function syncFromNumber() {{
        const parsed = Number(number.value) || 0;
        const clipped = clipValue(parsed);
        range.value = String(clipped);
        number.value = String(clipped);
        render();
      }}

      range.addEventListener("input", syncFromRange);
      number.addEventListener("change", syncFromNumber);
      removeButton.addEventListener("click", () => removeSlider(row));

      row.append(label, range, number, removeButton);
      slidersContainer.appendChild(row);
      sliderState.push({{ row, label, range, number, removeButton, defaultValue: initialValue }});
      updateSliderLabels();
    }}

    function updateSliderLabels() {{
      sliderState.forEach((item, index) => {{
        const labelText = `a${{index + 1}}`;
        item.label.textContent = labelText;
        item.label.setAttribute("for", item.range.id);
        item.removeButton.setAttribute("aria-label", `Remove alphabet value ${{labelText}}`);
        item.removeButton.disabled = sliderState.length <= 1;
      }});
    }}

    function removeSlider(row) {{
      if (sliderState.length <= 1) {{
        return;
      }}
      const index = sliderState.findIndex((item) => item.row === row);
      if (index === -1) {{
        return;
      }}
      sliderState.splice(index, 1);
      row.remove();
      updateSliderLabels();
      render();
    }}

    function rebuildSliders(levels) {{
      slidersContainer.replaceChildren();
      sliderState.length = 0;
      levels.forEach((level, index) => addSlider(index, level));
      updateSliderLabels();
    }}

    function refreshModeControls() {{
      document
        .querySelectorAll('input[name="alphabet-mode"]')
        .forEach((input) => {{
          input.checked = input.value === alphabetMode;
        }});
      levelTitle.textContent = alphabetMode === "signed"
        ? "Positive alphabet levels"
        : "Explicit alphabet values";
    }}

    function setMode(nextMode) {{
      alphabetMode = nextMode;
      const levels = currentLevels().map(normalizedSliderValue);
      refreshModeControls();
      rebuildSliders(levels.length ? levels : [CONFIG.newLevelDefault]);
      render();
    }}

    document
      .querySelectorAll('input[name="alphabet-mode"]')
      .forEach((input) => {{
        input.addEventListener("change", () => setMode(input.value));
      }});

    refreshModeControls();
    rebuildSliders(CONFIG.initialLevels);

    document.getElementById("add-level").addEventListener("click", () => {{
      addSlider(sliderState.length, CONFIG.newLevelDefault);
      render();
    }});

    document.getElementById("reset").addEventListener("click", () => {{
      alphabetMode = CONFIG.defaultMode;
      refreshModeControls();
      rebuildSliders(CONFIG.defaultLevels);
      render();
    }});

    document.getElementById("download-svg").addEventListener("click", () => {{
      const clone = svg.cloneNode(true);
      clone.setAttribute("xmlns", SVG_NS);
      const blob = new Blob([new XMLSerializer().serializeToString(clone)], {{
        type: "image/svg+xml;charset=utf-8"
      }});
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "fp4_e2m1_alphabet_explorer.svg";
      link.click();
      URL.revokeObjectURL(link.href);
    }});

    document.getElementById("download-png").addEventListener("click", () => {{
      const clone = svg.cloneNode(true);
      clone.setAttribute("xmlns", SVG_NS);
      const svgText = new XMLSerializer().serializeToString(clone);
      const image = new Image();
      const blob = new Blob([svgText], {{ type: "image/svg+xml;charset=utf-8" }});
      const url = URL.createObjectURL(blob);
      image.onload = () => {{
        const canvas = document.createElement("canvas");
        canvas.width = 1800;
        canvas.height = 1800;
        const context = canvas.getContext("2d");
        context.fillStyle = "white";
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        URL.revokeObjectURL(url);
        const link = document.createElement("a");
        link.href = canvas.toDataURL("image/png");
        link.download = "fp4_e2m1_alphabet_explorer.png";
        link.click();
      }};
      image.src = url;
    }});

    render();
  </script>
</body>
</html>
"""


class GuiRequestHandler(BaseHTTPRequestHandler):
    html: bytes = b""

    def do_GET(self) -> None:
        if self.path not in {"/", "/index.html"}:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(self.html)))
        self.end_headers()
        self.wfile.write(self.html)

    def log_message(self, _format: str, *_args: object) -> None:
        return


def build_server(html: str, preferred_port: int) -> ThreadingHTTPServer:
    GuiRequestHandler.html = html.encode("utf-8")
    candidate_ports = [preferred_port] if preferred_port == 0 else range(preferred_port, preferred_port + 20)
    last_error: OSError | None = None
    for port in candidate_ports:
        try:
            return ThreadingHTTPServer(("127.0.0.1", port), GuiRequestHandler)
        except OSError as exc:
            last_error = exc
            continue
    raise SystemExit(f"Could not bind a local port starting at {preferred_port}: {last_error}")


def launch_browser_gui(args: argparse.Namespace) -> None:
    html = build_web_page(
        initial_levels=args.levels,
        alphabet_mode=args.mode,
        max_level=args.max_level,
        dedup_decimals=args.dedup_decimals,
    )
    server = build_server(html, args.port)
    host, port = server.server_address
    url = f"http://{host}:{port}/"
    print(f"Serving directional coverage explorer at {url}")
    print("Press Ctrl-C in this terminal to stop the server.")
    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


def main() -> None:
    args = parse_args()

    if args.save_snapshot is not None:
        configure_matplotlib_backend()
        LineCollection, Circle, plt, np = import_snapshot_modules()
        save_snapshot(
            args.save_snapshot,
            levels=np.asarray(args.levels, dtype=np.float64),
            alphabet_mode=args.mode,
            dedup_decimals=args.dedup_decimals,
            plt=plt,
            np=np,
            line_collection_cls=LineCollection,
            circle_cls=Circle,
        )
        print(f"Wrote {args.save_snapshot}")
        return

    launch_browser_gui(args)


if __name__ == "__main__":
    main()
