import matplotlib.colors as colors
import matplotlib.cm as cmx


def create_cmap(vmin=0, vmax=1, cmap="jet", norm=None):
    if norm is None:
        return cmx.ScalarMappable(norm=colors.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    elif norm == "log":
        return cmx.ScalarMappable(norm=colors.LogNorm(vmin=vmin, vmax=vmax),
                                  cmap=cmap)

def create_cmap_from_list(x_list, cmap="jet", norm=None):
    return create_cmap(vmin=min(x_list), vmax=max(x_list), cmap=cmap, norm=norm)

def cmap(x, vmin=0, vmax=1, cmap="jet", norm=None):
    return create_cmap(vmin=vmin, vmax=vmax, cmap=cmap, norm=norm).to_rgba(x)

def copy_line_to_ax(line, ax):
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