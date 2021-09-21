import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib import pyplot as plt
from jet_tools import Components, CompareClusters, FormJets, PlottingTools, FormShower
import shapely
import alphashape
import descartes
    
    
def plot_background(ax, eventWise):
    points_size = 2*np.sqrt(eventWise.JetInputs_PT)+3
    ax.scatter(eventWise.JetInputs_Rapidity, eventWise.JetInputs_Phi, points_size, alpha=0.6, color='grey')
    ax.set_xlabel("Rapidity")
    ax.set_ylabel("$\\phi$")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-np.pi, np.pi)
    tags = eventWise.TagIndex
    ax.scatter(eventWise.Rapidity[tags], eventWise.Phi[tags], marker='x', color='red')


def largest_gap(cyclic_points):
    if len(cyclic_points) == 0:
        return None
    cyclic_points = sorted(cyclic_points)
    cycled_points = ([cyclic_points[-1]-2*np.pi] +
                     list(cyclic_points) +
                     [cyclic_points[0]+2*np.pi])
    cycled_points = np.array(cycled_points)
    gaps = cycled_points[1:] - cycled_points[:-1]
    max_gap = np.argmax(gaps)
    if max_gap == 0 or max_gap == len(gaps)-1:
        return None
    split_phi = 0.5*(cycled_points[max_gap] + cycled_points[max_gap+1])
    return split_phi


def cycle_about(points, cycle_phi):
    mask_abouve = points[:, 1] > cycle_phi
    shift_up = np.copy(points)
    shift_up[~mask_abouve, 1] += 2*np.pi
    shift_down = np.copy(points)
    shift_down[mask_abouve, 1] -= 2*np.pi
    return shift_up, shift_down


def hull_about(inside_points, outside_points, max_alpha, min_alpha):
    alpha = max_alpha
    shape = alphashape.alphashape(inside_points, alpha)
    caught = [shapely.geometry.point.Point(p) for p in outside_points]
    caught = [p for p in caught if shape.contains(p)]
    while caught:
        alpha *= 0.8
        if alpha < min_alpha:
            print("Min alpha reached")
            break
        shape = alphashape.alphashape(inside_points, alpha)
        caught = [p for p in caught if shape.contains(p)]
    return shape


def hull_jet(ax, eventWise, jet_name, jet_index, _, colour, hatch, label=None,
             max_alpha=0.1, min_alpha=0.001):
    if jet_index is not None:
        child1 = getattr(eventWise, jet_name + "_Child1")[jet_index]
        mask = child1 == -1
        inside_idxs = eventWise.JetInputs_SourceIdx[
            getattr(eventWise, jet_name + "_Label")[jet_index][mask]]
        inside_points = np.array([list(eventWise.Rapidity[inside_idxs]),
                                  list(eventWise.Phi[inside_idxs])]).T
        outside_idxs = [i for i in eventWise.JetInputs_SourceIdx
                        if i not in inside_idxs]
        outside_points = np.array([list(eventWise.Rapidity[outside_idxs]),
                                   list(eventWise.Phi[outside_idxs])]).T
    else:
        inside_points = np.empty((0, 2))
        outside_points = np.empty((0, 2))
    split_phi = largest_gap(inside_points[:, 1])
    if split_phi is None:
        insides = [inside_points]
        outsides = [outside_points]
    else:
        insides = cycle_about(inside_points, split_phi)
        outsides = cycle_about(outside_points, split_phi)
    for inside_points, outside_points in zip(insides, outsides):
        if len(inside_points) < 3:
            ax.plot(inside_points[:, 0], inside_points[:, 1],
                    color=colour, label=label, alpha=0.5)
            label = None
            continue
        shape = hull_about(inside_points, outside_points, max_alpha, min_alpha)
        ax.add_patch(descartes.PolygonPatch(shape, facecolor="none",
                                            edgecolor=colour, # hatch=hatch,
                                            alpha=0.5, label=label))
        label = None


def ring_jet(ax, eventWise, jet_name, jet_index, ring_radius, ring_colour, _, label=None):
    if jet_index is not None:
        child1 = getattr(eventWise, jet_name + "_Child1")[jet_index]
        mask = child1 == -1
        rapidity = getattr(eventWise, jet_name + "_Rapidity")[jet_index][mask]
        phi = getattr(eventWise, jet_name + "_Phi")[jet_index][mask]
    else:
        rapidity = []
        phi = []
    ax.scatter(rapidity, phi,
               s=ring_radius, color=(0., 0., 0., 0.),
               edgecolor=ring_colour, label=label)


def ring_series(ax, eventWise, jet_names, jet_indices, labels, colormap='brg'):
    cm = plt.get_cmap(colormap)
    colours = cm(np.linspace(0, 1, len(jet_names)), alpha=0.5)
    widths = np.linspace(20, 100, len(jet_names))
    hatches = ['/', '\\', '|', '-', '+', 'x', 'o', 'O', '.', '*']
    for i, name in enumerate(jet_names):
        hull_jet(ax, eventWise, name, jet_indices[i], widths[i], colours[i],
                 hatches[i], labels[i])
        #ring_jet(ax, eventWise, name, jet_indices[i], widths[i], colours[i],
        #         hatches[i], labels[i])


def get_series(eventWise, fixed_params, vary_param, tag_index, name_start=""):
    all_cols, var_cols, score_cols, table = CompareClusters.tabulate_scores(eventWise)
    name_mask = [CompareClusters.restring(name).startswith(name_start)
                 for name in table[:, all_cols.index("jet_name")]]
    table = table[name_mask]
    mask = CompareClusters.filter_matching(all_cols, table, approx=fixed_params)
    table = table[mask]
    vary_values = table[:, all_cols.index(vary_param)]
    if not len(set(vary_values)) == len(vary_values):
        import jet_tools
        jet_tools.st()
    values_dict = {v:i for i, v in enumerate(vary_values)}
    sorted_values = CompareClusters.generic_sort(vary_values)
    order = [values_dict[v] for v in sorted_values]
    jet_names = table[order, all_cols.index("jet_name")]
    jet_indices = get_jet_index(eventWise, jet_names, tag_index)
    labels = []
    for value in sorted_values:
        if isinstance(value, float):
            labels.append(f"{vary_param}={value:.1}")
        else:
            labels.append(f"{vary_param}={value}")
    return jet_names, jet_indices, labels


def get_jet_index(eventWise, jet_names, tag_index):
    jet_indices = [next((i for i, t in enumerate(getattr(eventWise, name + "_Tags"))
                         if tag_index in t), None)
                   for name in jet_names]
    return jet_indices


def get_eigenvalues(eventWise, jet_name):
    if "Spectral" in jet_name:
        jet_class = FormJets.Spectral
    else:
        raise NotImplementedError
    jet_params = FormJets.get_jet_params(eventWise, jet_name)
    n_inputs = len(eventWise.JetInputs_Energy)
    jet = jet_class(eventWise, dict_jet_params=jet_params, memory_cap=n_inputs+1)
    jet.setup_internal()
    return jet._eigenvalues


def plot_eigenvalues_series(ax, eventWise, jet_names, labels, colormap='brg'):
    cm = plt.get_cmap(colormap)
    colours = cm(np.linspace(0, 1, len(jet_names)))
    widths = np.linspace(20, 100, len(jet_names))
    for i, name in enumerate(jet_names):
        name = CompareClusters.restring(name)
        if "Spectral" not in name:
            continue
        eigenvalues = get_eigenvalues(eventWise, name)
        xs = range(len(eigenvalues))
        ax.scatter(xs, eigenvalues, widths[i], color=(0, 0, 0, 0),
                   edgecolor=colours[i], label=labels[i])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("index")
    ax.set_ylabel("Eigenvalue")
    leg = ax.legend()
    leg.set_draggable(state=True)


def plot_decendants(ax, eventWise, tag_idx, marker, colour='r'):
    all_decendants = FormShower.descendant_idxs(eventWise, tag_idx)
    decendants = sorted(all_decendants.intersection(eventWise.JetInputs_SourceIdx))
    ax.scatter(eventWise.Rapidity[decendants], eventWise.Phi[decendants], 100,
               edgecolor=colour, marker=marker, color=(0, 0, 0, 0), label=f"Index={tag_idx}")


def plot_info(ax, has_pileup, event_n, scan_param=None, fixed_params=None):
    PlottingTools.hide_axis(ax)
    text_string = ("With " if has_pileup else "Without ") + "pileup\n"
    text_string += f"Event number {event_n},"
    if scan_param is not None:
        text_string += f"scanning {scan_param}\n\n"
        for name, value in fixed_params.items():
            text_string += f"{name:25}= {value}\n"
    ax.text(0, 0, text_string, fontdict={"family": 'monospace'})


def event_pannel(eventWise, has_pileup, scan_variable=None, fixed_params=None, jet_names=None):
    n_tags = 4
    fig, rows = plt.subplots(2, n_tags, figsize=(16, 8))
    row = rows[0]
    plot_info(row[0], has_pileup, eventWise.selected_event, scan_variable, fixed_params)

    PlottingTools.hide_axis(row[1])

    plot_background(row[3], eventWise)
    markers = ['d', 'v', 's', 'X']
    for i in range(n_tags):
        tag_index = eventWise.TagIndex[i]
        plot_decendants(row[3], eventWise, tag_index, markers[i])

    # the barrels
    row = rows[1]
    for i in range(n_tags):
        ax = row[i]
        tag_index = eventWise.TagIndex[i]
        if scan_variable is None:
            jet_indices = get_jet_index(eventWise, jet_names, tag_index)
            labels = jet_names
        else:
            jet_names, jet_indices, labels = get_series(eventWise, fixed_params,
                                                        scan_variable, tag_index, "Spe")
        plot_background(ax, eventWise)
        ring_series(ax, eventWise, jet_names, jet_indices, labels)
    leg = ax.legend()
    leg.set_draggable(state=True)

    plot_eigenvalues_series(rows[0, 2], eventWise, jet_names, labels)
    plt.subplots_adjust(top=0.95, bottom=0.07, left=0.05,
                        right=0.97, hspace=0.2, wspace=0.2)


if __name__ == "__main__":
    signal = Components.EventWise.from_file("../megaIgnore/lightHiggs/mini_signal.parquet")
    signal = Components.EventWise.from_file("../megaIgnore/lightHiggs/00_01_signal_fragment/00_01_signal_fragment0.parquet")
    pileup = Components.EventWise.from_file("../megaIgnore/lightHiggs/mini_signal_pileup.parquet")

    has_pileup = False
    if has_pileup:
        ew = pileup
    else:
        ew = signal

    ew.selected_event = 0

    scan_variable = "Sigma"
    #params = {'CutoffKNN': None,
    #          'EigenvalueLimit': 0.4,
    #          'EmbedDistance': 'euclidiean',
    #          'EmbedHardness': 'pt',
    #          'ExpofPTAffinity': 0.0,
    #          'ExpofPTEmbedding': 2.0,
    #          'ExpofPTFormatAffinity': None,
    #          'ExpofPTFormatEmbedding': 'suppressedkt',
    #          'ExpofPTFormatInput': None,
    #          'ExpofPTInput': 0.0,
    #          'ExpofPhysDistance': 2.0,
    #          'Laplacian': 'symmetric',
    #          'MaxMeanDist': 0.2,
    #          'PhyDistance': 'angular',
    #          'Sigma': 0.4}
    scan_Spectral7 = dict(
                            MaxMeanDist=np.linspace(0.5, 0.8, 4),
                            Sigma=np.linspace(0.5, 1., 6),
                            CutoffKNN=[2, 4, 6, 8],
                           )

    params = {
              'Sigma': 0.6,
              'CutoffKNN': 4,
              'MaxMeanDist': 0.7,
              'EigenvalueLimit': 0.5,
              'EmbedDistance': 'angular',
              'EmbedHardness': None,
              'ExpofPTAffinity': 0.0,
              'ExpofPTEmbedding': 2.0,
              'ExpofPTFormatAffinity': None,
              'ExpofPTFormatEmbedding': 'suppressedkt',
              'ExpofPTFormatInput': None,
              'ExpofPTInput': 0.0,
              'ExpofPhysDistance': 2.0,
              'Laplacian': 'symmetric',
              'PhyDistance': 'angular',
              }
    #from best_scan4 import best_params
    #params = best_params
    del params[scan_variable]
    event_pannel(ew, has_pileup, scan_variable, params)
