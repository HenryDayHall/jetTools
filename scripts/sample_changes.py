import numpy as np
from matplotlib import pyplot as plt
from jet_tools import Components, CompareClusters, FormJets

# coding: utf-8
def get_series(eventWise, fixed_params, vary_param, tag_index, name_start=""):
    all_cols, var_cols, score_cols, table = CompareClusters.tabulate_scores(eventWise)
    name_mask = [name.startswith(name_start) for name in table[:, all_cols.index("jet_name")]]
    table = table[name_mask]
    mask = CompareClusters.filter_matching(all_cols, table, approx=fixed_params)
    table = table[mask]
    vary_values = table[:, all_cols.index(vary_param)]
    assert len(set(vary_values)) == len(vary_values)
    values_dict = {v:i for i, v in enumerate(vary_values)}
    sorted_values = CompareClusters.generic_sort(vary_values)
    order = [values_dict[v] for v in sorted_values]
    jet_names = table[order, all_cols.index("jet_names")]
    jet_indices = [next((i for i, t in enumerate(getattr(eventWise, name + "_Tags"))
                         if tag_index in t), None)
                   for name in jet_names]
    labels = [f"{vary_param}={value}" for value in sorted_values]
    return jet_names, jet_indices, labels
    
    
def plot_background(ax, eventWise):
    points_size = 2*np.sqrt(eventWise.JetInputs_PT)+3
    ax.scatter(eventWise.JetInputs_Rapidity, eventWise.JetInputs_Phi, points_size, alpha=0.6, color='grey')
    ax.set_xlabel("Rapidity")
    ax.set_ylabel("$\\phi$")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-np.pi, np.pi)
    tags = eventWise.TagIndex
    ax.scatter(eventWise.Rapidity[tags], eventWise.Phi[tags], marker='x', color='red')
    
def ring_jet(ax, eventWise, jet_name, jet_index, ring_radius, ring_colour, label=None):
    if jet_index is not None:
        rapidity = getattr(eventWise, jet_name + "_Rapidity")[jet_index]
        phi = getattr(eventWise, jet_name + "_Phi")[jet_index],
    else:
        rapidity = []; phi = []
    ax.scatter(rapidity, phi,
               s=ring_radius, color=(0.,0.,0.,0.), edgecolor=ring_colour, label=label)
               
def ring_series(ax, eventWise, jet_names, jet_indices, labels, colormap='viridis'):
    cm = plt.get_cm(colormap)
    colours = cm(np.linspace(0, 1, len(jet_names)))
    widths = np.linspace(15, 50, len(jet_names))
    for i, name in enumerate(jet_names):
        ring_jet(ax, eventWise, name, jet_indices[i], widths[i], colours[i], labels[i])
        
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
    jet_names = table[order, all_cols.index("jet_names")]
    jet_indices = [next((i for i, t in enumerate(getattr(eventWise, name + "_Tags"))
                         if tag_index in t), None)
                   for name in jet_names]
    labels = [f"{vary_param}={value}" for value in sorted_values]
    return jet_names, jet_indices, labels
    
signal = Components.EventWise.from_file("../megaIgnore/lightHiggs/mini_signal.parquet")
pileup = Components.EventWise.from_file("../megaIgnore/lightHiggs/mini_signal_pileup.parquet")


scan_variable = "MaxMeanDist"
pivot_jet = "Spectral1Jet"
params = FormJets.get_jet_params(signal, pivot_jet)
del params[scan_variable]

signal.selected_event = 0
tag_index = signal.TagIndex[0]

jet_names, jet_indices, labels = get_series(signal, params, scan_variable, tag_index, "Spe")


fig, ax = plt.subplots(1, 1)
plot_background(ax, signal)
