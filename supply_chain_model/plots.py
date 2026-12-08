"""Plotting functions for SCM's notebooks (example_code.ipynb and the REE example), all in one style. Import it as
``from supply_chain_model import plots``; the package itself doesn't import it, so matplotlib loads only when it is.

Call set_style() once before plotting. Every function draws data you pass it onto a matplotlib Axes
(or Figure) that you create, with plt.subplots or panels; none of them reads the model.

Every figure follows the same rules: one panel is PANEL inches and panels sit in one row (or, with
chain_panels, in the chain's shape, with a level's stages stacked in one column); each panel has
a centred title saying what it shows and its quantity on the y axis; lines and areas are named in the
plot itself (at the lines' right ends, or with add_labels), with no legend. A line that appears in several
panels, such as one run of the model, is named only in the leftmost one.
"""

import numpy as np
import pandas as pd
from matplotlib import patheffects, pyplot as plt, transforms
from matplotlib.colors import to_rgb
from matplotlib.path import Path

# The salad palette in its categorical (saladS) order: dark teal, gold, green, blue, cream, olive
COLOURS = ["#002c33", "#c6ae39", "#4e6e1d", "#01536a", "#f5da9e", "#838a03"]
DARK = "#0b0b0b"  # near-black, for titles and text inside light fills
GREY = "#52514e"  # axis labels, ticks and reference elements
GRID = "#e9e8e3"
PANEL = (4.6, 3.6)  # size of one panel in inches; four in a row fit a wide notebook

STYLE = {
    "figure.dpi": 100,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.constrained_layout.use": True,
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "axes.titlelocation": "center",
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 14,
    "legend.frameon": False,
    "text.color": DARK,
    "axes.titlecolor": DARK,
    "axes.labelcolor": GREY,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "axes.edgecolor": GREY,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "lines.linewidth": 2,
    "axes.prop_cycle": plt.cycler(color=COLOURS),
}
WHITE_EDGE = [patheffects.withStroke(linewidth=3, foreground="white")]


def set_style():
    """Apply STYLE to every figure drawn from now on. In a Jupyter notebook, also draw figures at
    double resolution, so they stay sharp on screens with display scaling."""
    plt.rcParams.update(STYLE)
    try:
        from IPython import get_ipython
    except ImportError:
        return
    if get_ipython() is not None:
        get_ipython().run_line_magic("config", "InlineBackend.figure_format = 'retina'")


def panels(names, sharex=True, sharey=False):
    """A figure with one panel per name, in one row.

    Args:
        names (list of str): One name per panel, e.g. stage names.
        sharex (bool, optional): Share the x axis between panels. Defaults to True.
        sharey (bool, optional): Share the y axis between panels. Defaults to False.

    Returns:
        tuple: The Figure, and a dict {name: Axes}.
    """
    fig, axes = plt.subplots(1, len(names), figsize=(PANEL[0]*len(names), PANEL[1]), sharex=sharex,
                             sharey=sharey, squeeze=False)
    return fig, dict(zip(names, axes.flat))


def chain_panels(layout, sharex=True, height_ratio=1.5):
    """A figure laid out like the chain: one column per level, left to right, with the stages of a level
    stacked on top of each other in their column. The panels of the tallest column share its height; a
    column with fewer panels makes them height_ratio times as tall as those (as far as the height allows)
    and centres them.

    The stacked panels of a column share one y label, the one set on its middle panel, so give them the
    same label.

    Args:
        layout (list): One list of stage names per column, e.g. [["Upstream"], ["Midstream"],
            ["Element A", "Element B"]]. None leaves that slot of its column empty, e.g. ["Upstream", None]
            puts Upstream in the top row with nothing under it.
        sharex (bool, optional): Share the x axis between panels, writing its tick labels only under the
            bottom panel of each column. Defaults to True.
        height_ratio (float, optional): Height of a panel in a shorter column, as a multiple of the
            tallest column's panels. Defaults to 1.5.

    Returns:
        tuple: The Figure, and a dict {stage name: Axes}.
    """
    rows = max(len(column) for column in layout)
    fig = plt.figure(figsize=(PANEL[0]*len(layout), PANEL[1]*(1 + 0.5*(rows - 1))))
    axes, first = {}, None
    # Each column is a grid of its own inside one row of columns; a shorter column has empty rows above and below
    outer = fig.add_gridspec(1, len(layout))
    for j, column in enumerate(layout):
        panel = 1.0 if len(column) == rows else min(height_ratio, rows/len(column))
        spare = (rows - panel*len(column))/2
        ratios = ([spare] if spare else []) + [panel]*len(column) + ([spare] if spare else [])
        grid = outer[0, j].subgridspec(len(ratios), 1, height_ratios=ratios)
        for i, name in enumerate(column):
            if name is not None:
                axes[name] = fig.add_subplot(grid[i + bool(spare), 0], sharex=first if sharex else None)
                first = first or axes[name]
    for column in layout:
        if sharex:
            # Tick labels only under a panel with no panel below it
            for i, name in enumerate(column):
                if name is not None and any(below is not None for below in column[i + 1:]):
                    axes[name].tick_params(labelbottom=False)
        column = [name for name in column if name is not None]
        if len(column) > 1:
            # One y label for a stacked column, centred on it: a half-height panel is too short for its own.
            # The middle panel's label (with an even count, the upper middle one's, at its bottom edge) is
            # written over the column without taking up room; the others are kept, invisible, so the
            # layout still leaves room for one beside the column.
            middle_ax = axes[column[(len(column) - 1)//2]]
            middle = middle_ax.yaxis.label
            if len(column) % 2 == 0:
                # Shifted through its transform, since set_ylabel puts the label back at the panel's middle
                middle.set_transform(transforms.blended_transform_factory(
                    transforms.IdentityTransform(), transforms.Affine2D().translate(0, -0.5) + middle_ax.transAxes))
            middle.set_in_layout(False)
            for name in column:
                if axes[name].yaxis.label is not middle:
                    axes[name].yaxis.label.set_color("none")
    return fig, {name: axes[name] for column in layout for name in column if name is not None}


def _spread(positions, gap):
    """Move label positions (in axes fraction) apart so neighbours are at least `gap` apart."""
    order = np.argsort(positions)
    placed = np.array(positions, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    placed -= max(placed[-1] - 1.0, 0.0)  # shift everything down if the top label left the axes
    result = np.empty_like(placed)
    result[order] = placed
    return result


def lines(ax, data, ylabel=None, colours=None, linestyle="-", label_at="end", ymin=0):
    """Draw one line per column.

    Args:
        ax (matplotlib.axes.Axes): Where to draw.
        data (pandas.DataFrame, pandas.Series or dict): One column per line, indexed by year; a single
            Series; or a dict {name: pandas.Series}.
        ylabel (str, optional): The y-axis label. Defaults to None (left as it is).
        colours (list, optional): One colour per line. Defaults to the palette in order.
        linestyle (str, optional): Matplotlib line style. Defaults to "-".
        label_at (str, optional): "end" writes the names, in each line's colour, right of the lines' last
            points, with room made for them (only when there are several lines). None leaves them for
            add_labels. Defaults to "end".
        ymin (float, optional): Bottom of the y axis; None lets matplotlib choose. Defaults to 0.
    """
    data = pd.DataFrame(data)
    colours = colours or COLOURS
    drawn = [ax.plot(data.index, data[column], color=colour, linestyle=linestyle, label=column)[0]
             for column, colour in zip(data.columns, colours)]
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if ymin is not None:
        ax.set_ylim(bottom=ymin)
    if label_at == "end" and data.shape[1] > 1:
        bottom, top = ax.get_ylim()
        heights = (data.iloc[-1].to_numpy() - bottom)/(top - bottom)
        x_last, span = data.index[-1], data.index[-1] - data.index[0]
        for column, colour, height in zip(data.columns, colours, _spread(heights, gap=0.08)):
            ax.text(x_last + 0.01*span, height, f" {column}", color=colour, va="center",
                    transform=ax.get_xaxis_transform(), path_effects=WHITE_EDGE)
        room = 0.022*max(len(str(column)) for column in data.columns)  # share of the axes width per name
        ax.set_xlim(right=max(ax.get_xlim()[1], x_last + span*room/(1 - room)))
        ax.set_xticks([tick for tick in ax.get_xticks() if ax.get_xlim()[0] <= tick <= x_last])
        for line in drawn:
            line.set_label(f"_{line.get_label()}")  # named already: add_labels skips it


def stacked(ax, data, ylabel=None):
    """Draw one stacked area per column. add_labels writes their names inside the bands.

    Args:
        ax (matplotlib.axes.Axes): Where to draw.
        data (pandas.DataFrame or dict): One column per area, indexed by year; or a dict
            {name: pandas.Series}.
        ylabel (str, optional): The y-axis label. Defaults to None (left as it is).
    """
    data = pd.DataFrame(data).fillna(0.0)
    ax.stackplot(data.index, data.T, colors=COLOURS[:data.shape[1]], labels=data.columns, linewidth=0)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.set_xlim(data.index[0], data.index[-1])


def bars(ax, data, ylabel=None):
    """Draw grouped bars: one group per row (e.g. a year), one bar per column, side by side. Negative
    values are drawn downwards, so a second call with negated data puts bars below the first ones.

    Args:
        ax (matplotlib.axes.Axes): Where to draw.
        data (pandas.DataFrame or dict): One column per series, indexed by a number such as the year; or
            a dict {name: pandas.Series}.
        ylabel (str, optional): The y-axis label. Defaults to None (left as it is).
    """
    data = pd.DataFrame(data).fillna(0.0)
    width = 0.8/data.shape[1]
    for i, (column, colour) in enumerate(zip(data.columns, COLOURS)):
        ax.bar(data.index + (i - (data.shape[1] - 1)/2)*width, data[column], width=width, color=colour, label=column)
    if ylabel is not None:
        ax.set_ylabel(ylabel)


def cost_curve(ax, capacity, cost, price, price_label="Price"):
    """Draw plants as a cost curve, cheapest first, with a price line.

    Each box is one plant: its width is the plant's capacity, its height its cost per unit.

    Args:
        ax (matplotlib.axes.Axes): Where to draw.
        capacity (array or pandas.Series): The plants' capacities.
        cost (array or pandas.Series): The plants' costs per unit, in the same order.
        price (float): The price to draw as a dashed line.
        price_label (str, optional): The name written on the price line. Defaults to "Price".
    """
    capacity, cost = np.asarray(capacity, dtype=float), np.asarray(cost, dtype=float)
    order = np.argsort(cost)
    edges = np.concatenate([[0], np.cumsum(capacity[order])])
    ax.bar(edges[:-1], cost[order], width=np.diff(edges), align="edge", color=COLOURS[3], edgecolor="white",
           linewidth=0.8)
    ax.axhline(price, color=DARK, linestyle="--", linewidth=1)
    ax.text(0.02, price, price_label, transform=ax.get_yaxis_transform(), va="bottom", color=DARK,
            path_effects=WHITE_EDGE)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, edges[-1])


def shade_years(ax, start, end, label=None):
    """Shade the years from `start` to `end`, e.g. a shock, and optionally name the band.

    Args:
        ax (matplotlib.axes.Axes): Where to draw.
        start (float): First year of the band.
        end (float): Last year of the band.
        label (str, optional): Text written at the bottom of the band. Defaults to None.
    """
    ax.axvspan(start, end, color=GREY, alpha=0.12, linewidth=0, zorder=1)
    if label:
        ax.text(start + 0.3, 0.04, label, transform=ax.get_xaxis_transform(), va="bottom", color=GREY)


# ---------------------------------------------------------------------------
# Naming lines and areas in the plot. All distances are in screen pixels, and grids are boolean arrays
# with one entry per pixel of a panel, counted from its lower left corner.

PAD = 3  # space around a name's text, inside its box
EDGE = 6  # space a name's box keeps from the panel's frame
GAPS = (2, 4, 7, 11, 16, 22)  # distances tried between a line and the box of its name, closest first
ENOUGH_ROOM = 25  # more room than this around a line's name does not make its spot better; above GAPS' largest


def _trace(xy, shape):
    """Grid of the pixels a polyline passes through, widened by one pixel on every side.

    Args:
        xy (array): The polyline's points, in pixels from the panel's corner; non-finite points break it.
        shape (tuple): The grid's (height, width).
    """
    grid = np.zeros(shape, dtype=bool)
    finite = np.isfinite(xy).all(axis=1)
    for run in np.split(xy, np.flatnonzero(np.diff(finite.astype(int))) + 1):
        run = run[np.isfinite(run).all(axis=1)]
        if len(run) < 2:
            continue
        step = np.diff(run, axis=0)
        n = np.maximum(np.ceil(np.hypot(*step.T)).astype(int), 1)
        t = np.concatenate([np.arange(m)/m for m in n])
        dense = np.vstack([np.repeat(run[:-1], n, axis=0) + np.repeat(step, n, axis=0)*t[:, None], run[-1:]])
        ix, iy = np.floor(dense).astype(int).T
        inside = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
        grid[iy[inside], ix[inside]] = True
    wide = grid.copy()
    wide[1:] |= grid[:-1]
    wide[:-1] |= grid[1:]
    wide[:, 1:] |= wide[:, :-1].copy()
    wide[:, :-1] |= wide[:, 1:].copy()
    return wide


def _summed(grid):
    """Summed-area table of a grid, so that _count can count any box's pixels with four lookups."""
    table = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), dtype=np.int32)
    table[1:, 1:] = grid.cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
    return table


def _count(table, centres, half_w, half_h):
    """Set pixels in boxes of half-size (half_w, half_h) around each of `centres`, cut off at the frame."""
    height, width = table.shape[0] - 1, table.shape[1] - 1
    x0 = np.clip(np.floor(centres[:, 0] - half_w).astype(int), 0, width)
    x1 = np.clip(np.ceil(centres[:, 0] + half_w).astype(int), 0, width)
    y0 = np.clip(np.floor(centres[:, 1] - half_h).astype(int), 0, height)
    y1 = np.clip(np.ceil(centres[:, 1] + half_h).astype(int), 0, height)
    return table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]


def _room(table, centres, half_w, half_h, most, frame=False):
    """How far each box can grow, up to `most`, before it reaches a set pixel of the table (or, with
    `frame`, the panel's frame)."""
    height, width = table.shape[0] - 1, table.shape[1] - 1
    to_frame = np.min([centres[:, 0] - half_w, width - centres[:, 0] - half_w,
                       centres[:, 1] - half_h, height - centres[:, 1] - half_h], axis=0)
    room = np.full(len(centres), most)
    for r in range(most - 1, -1, -1):
        room[_count(table, centres, half_w + r, half_h + r) > 0] = r
    return np.minimum(room, np.floor(to_frame).astype(int)) if frame else room


def add_labels(fig):
    """Name, in every panel of a figure, each stacked area inside its band and each named line beside it.

    An area's name goes where its band has the most room around it (the band's thickest part, nearest
    the middle), in white on dark fills and near-black
    on light ones, and is left out where the band is too thin for it. A line's name goes just above or
    below the line (or, where the line is too steep for that, beside it at right angles), in the line's
    colour with a thin white outline, where it touches no line, no edge of an area and no other text, is
    closer to its own line than to any other, and stays off filled areas if it can; among such spots,
    straight above or below before at right angles, then the closest to the line, then the one with the
    most room, then the one nearest the middle of the line. Where
    no spot is clear, the name goes where it covers the fewest lines.

    The figure is drawn to measure the text, so call this last, once the titles and axis labels are set.
    Each line name is written once per figure, in the leftmost panel that has a line of that name, so
    runs compared across panels are named only in the first. Lines named already (lines with
    label_at="end") and lines with no name (a label starting with "_") are left as they are, but names
    still keep clear of them.

    Args:
        fig (matplotlib.figure.Figure): The figure.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    named = set()
    for ax in sorted(fig.axes, key=lambda ax: ax.get_position().x0):
        frame = ax.get_window_extent(renderer)
        shape = (int(np.ceil(frame.height)), int(np.ceil(frame.width)))
        corner = np.array([frame.x0, frame.y0])
        to_data = ax.transData.inverted()
        pixel_centres = np.stack(np.meshgrid(np.arange(shape[1]) + 0.5, np.arange(shape[0]) + 0.5), axis=-1)

        # Obstacles: every line, every area's outline, and the space inside filled areas
        traces = {line: _trace(line.get_transform().transform(line.get_xydata()) - corner, shape)
                  for line in ax.lines if line.get_visible()}
        areas, edges, filled = [], np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
        for collection in ax.collections:
            for path in collection.get_paths():
                outline = path.transformed(collection.get_transform()).vertices - corner
                inside = Path(outline).contains_points(pixel_centres.reshape(-1, 2)).reshape(shape)
                edges |= _trace(np.vstack([outline, outline[:1]]), shape)
                filled |= inside
                if not collection.get_label().startswith("_"):
                    areas.append((collection, inside))
        taken = np.zeros(shape, dtype=bool)

        def take(centre, half_w, half_h):
            x0, x1 = (int(np.clip(v, 0, shape[1])) for v in (centre[0] - half_w, centre[0] + half_w + 1))
            y0, y1 = (int(np.clip(v, 0, shape[0])) for v in (centre[1] - half_h, centre[1] + half_h + 1))
            taken[y0:y1, x0:x1] = True

        for existing in ax.texts:
            box = existing.get_window_extent(renderer)
            take(((box.x0 + box.x1)/2 - frame.x0, (box.y0 + box.y1)/2 - frame.y0), box.width/2, box.height/2)

        def new_text(name, colour, **kwargs):
            text = ax.text(0, 0, name, ha="center", va="center", color=colour, zorder=3, **kwargs)
            box = text.get_window_extent(renderer)
            return text, box.width/2 + PAD, box.height/2 + PAD

        def place(text, centre, half_w, half_h):
            text.set_position(to_data.transform(centre + corner))
            take(centre, half_w, half_h)

        # Areas: inside their band, where it has the most room, then nearest the panel's middle
        step = 3
        grid = pixel_centres[::step, ::step].reshape(-1, 2)
        for collection, inside in areas:
            fill = to_rgb(collection.get_facecolor()[0][:3])
            text, half_w, half_h = new_text(collection.get_label(), "white" if sum(fill) < 1.5 else DARK)
            outside = _summed(~inside | taken)
            fits = ((grid[:, 0] - half_w > EDGE) & (grid[:, 0] + half_w < shape[1] - EDGE)
                    & (grid[:, 1] - half_h > EDGE) & (grid[:, 1] + half_h < shape[0] - EDGE)
                    & (_count(outside, grid, half_w, half_h) == 0))
            if not fits.any():
                text.remove()
                continue
            spots = grid[fits]
            room = _room(outside, spots, half_w, half_h, max(shape), frame=True)
            best = np.lexsort([np.abs(spots[:, 0] - shape[1]/2), -room])[0]
            place(text, spots[best], half_w, half_h)

        # Lines: just above or below, clear of everything, closest to their own line
        for line, own in traces.items():
            if line.get_label().startswith("_") or line.get_label() in named:
                continue
            named.add(line.get_label())
            text, half_w, half_h = new_text(line.get_label(), line.get_color(), path_effects=WHITE_EDGE)
            others = np.any([g for other, g in traces.items() if other is not line] + [edges, taken], axis=0)
            everything, others, filled_table = _summed(others | own), _summed(others), _summed(filled)

            xy = line.get_transform().transform(line.get_xydata()) - corner
            xy = xy[np.isfinite(xy).all(axis=1)]
            dense = np.vstack([np.interp(np.arange(xy[0, 0], xy[-1, 0], 4), xy[:, 0], xy[:, i]) for i in (0, 1)]).T
            dense = dense[(dense[:, 0] - half_w > xy[0, 0]) & (dense[:, 0] + half_w < xy[-1, 0])]
            if not len(dense):
                text.remove()
                continue
            middle = np.abs(np.linspace(-1, 1, len(dense)))
            # The line's direction under a name centred at each point, and the way out at right angles
            reach = int(np.ceil(half_w/4))
            index = np.arange(len(dense))
            chord = dense[np.minimum(index + reach, len(dense) - 1)] - dense[np.maximum(index - reach, 0)]
            chord /= np.maximum(np.hypot(*chord.T), 1e-12)[:, None]
            across = np.stack([-chord[:, 1], chord[:, 0]], axis=1)
            clearance = half_w*np.abs(across[:, :1]) + half_h*np.abs(across[:, 1:])
            # Boxes straight above or below the line, then pushed out at right angles to it, `gap` away
            centres, gap, offcentre, slanted = [], [], [], []
            for side in (1, -1):
                for g in GAPS:
                    for centre, is_slanted in ((dense + (0, side*(half_h + g)), False),
                                               (dense + side*across*(clearance + g), True)):
                        centres.append(centre)
                        gap.append(np.full(len(dense), g))
                        offcentre.append(middle)
                        slanted.append(np.full(len(dense), is_slanted))
            centres, gap, offcentre, slanted = (np.concatenate(v) for v in (centres, gap, offcentre, slanted))

            in_frame = ((centres[:, 0] - half_w > EDGE) & (centres[:, 0] + half_w < shape[1] - EDGE)
                        & (centres[:, 1] - half_h > EDGE) & (centres[:, 1] + half_h < shape[0] - EDGE))
            covered = _count(everything, centres, half_w, half_h)
            room = _room(others, centres, half_w, half_h, ENOUGH_ROOM)
            on_fill = _count(filled_table, centres, half_w, half_h) > 0
            clear = in_frame & (covered == 0) & (room > np.minimum(gap, ENOUGH_ROOM - 1))
            for pool in (clear & ~on_fill, clear, in_frame):
                if pool.any():
                    break
            else:
                text.remove()
                continue
            pool = np.flatnonzero(pool)
            best = pool[np.lexsort([offcentre[pool], -room[pool], gap[pool], slanted[pool], covered[pool]])[0]]
            place(text, centres[best], half_w, half_h)
