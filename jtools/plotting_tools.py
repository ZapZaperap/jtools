import matplotlib.colors as colors
import matplotlib.cm as cmx


def create_cmap(vmin=0, vmax=1, cmap="jet", norm=None):
    """Build a Matplotlib scalar mappable with linear or logarithmic scaling."""
    if norm is None:
        return cmx.ScalarMappable(norm=colors.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    elif norm == "log":
        return cmx.ScalarMappable(norm=colors.LogNorm(vmin=vmin, vmax=vmax),
                                  cmap=cmap)

def create_cmap_from_list(x_list, cmap="jet", norm=None):
    """Build a scalar mappable spanning the supplied nonempty values."""
    return create_cmap(vmin=min(x_list), vmax=max(x_list), cmap=cmap, norm=norm)

def cmap(x, vmin=0, vmax=1, cmap="jet", norm=None):
    """Map numeric values to RGBA colors using the supplied limits."""
    return create_cmap(vmin=vmin, vmax=vmax, cmap=cmap, norm=norm).to_rgba(x)

def copy_line_to_ax(line, ax):
    """Plot a line's data and visual properties on another axes."""
    line_properties = {
    'color': line.get_color(),
    'linestyle': line.get_linestyle(),
    'linewidth': line.get_linewidth(),
    'marker': line.get_marker(),
    'markersize': line.get_markersize(),
    'label': line.get_label(),
        "alpha": line.get_alpha(),
     #   "transform": line.get_transform()
    }

    # Re-create the line in the second axes
    ax.plot(line.get_xdata(), line.get_ydata(), **line_properties)
