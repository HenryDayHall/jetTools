# coding: utf-8
import matplotlib
from matplotlib import pyplot as plt
import awkward
import numpy as np
from jet_tools import Components, ShapeVariables, FormJets

from_scratch = False
if from_scratch:
    nlo = Components.EventWise.from_file("../megaIgnore/IRCjet_nlo_params.awkd")
    lo = Components.EventWise.from_file("../megaIgnore/IRCjet_lo_params.awkd")

    n_events = len(nlo.SpectralFullJetJet100_Multiplicity)
    jet_names = FormJets.get_jet_names(nlo)
    jet_names = {n.split('_')[0] for n in nlo.columns if "JetJet" in n}
    traditional_names = [n for n in jet_names if "Trad" in n]
    spectral_names = [n for n in jet_names if "Spec" in n]
    iterative_names = [n for n in jet_names if "Iter" in n]

    desired = ["Mass", "Energy", "Px", "Py", "Pz"]
    show_names = ["Spectral", "GeneralisedKT", "IterativeCone"]

                    
    shapes = ["thrust", "sphericity", "spherocity", "oblateness"]
    kinematics = ["Mass", "Energy", "Px", "Py", "Pz"]

    all_kinematics = [np.full((2, len(kinematics), len(names), n_events, 4), np.nan) for names in [spectral_names, traditional_names, iterative_names]]
    all_shapes = [np.full((2, len(shapes), len(names), n_events), np.nan) for names in [spectral_names, traditional_names, iterative_names]]

    for j_class, names in enumerate([spectral_names, traditional_names, iterative_names]):
        print(j_class)
        for order, ew in enumerate([nlo, lo]):
            print(f"\t{order}")
            for j, j_name in enumerate(names):
                print(f"\t\t{j_name}", end='\r')
                for event_n in range(n_events):
                    if event_n % 100 == 0:
                        print(f"\t\t{j_name}  {event_n/n_events:.0%}  ", end='\r', flush=True)
                    ew.selected_event = event_n
                    pts = getattr(ew, j_name + "_Total_PT")
                    top_4 = np.argsort(pts)[-4:]
                    num_found = len(top_4)
                    for var_num, var_name in enumerate(kinematics):
                        wanted = j_name + "_Total_" + var_name
                        vals = getattr(ew, wanted)[top_4]
                        all_kinematics[j_class][order, var_num, j, event_n, :num_found] = vals
                    energy, px, py, pz = all_kinematics[j_class][order, 1:, j, event_n, :num_found]
                    if num_found > 1:
                        shape_vals = ShapeVariables.shape(energy, px, py, pz)[1]
                        for var_num, var_name in enumerate(shapes):
                            all_shapes[j_class][order, var_num, j, event_n] = shape_vals[var_name]
                        
    content = {"shape_names": shapes, "kinematic_names": kinematics, "orders": ["nlo", "lo"], "jet_names": [spectral_names, traditional_names, iterative_names], "kinematics" : awkward.fromiter(all_kinematics), "shapes": awkward.fromiter(all_shapes)}
    awkward.save("../megaIgnore/IRC_shapes.awkd", content)
else:
    data = awkward.load("../megaIgnore/IRC_shapes.awkd")
    shapes = data["shape_names"]
    kinematics = data["kinematic_names"]
    spectral_names, traditional_names, iterative_names = data["jet_names"]
    all_kinematics = data["kinematics"]
    all_shapes = data["shapes"]


def plot_jet_name(name, variable, bounds=None, ax=None):
    colours = ['blue', 'purple', 'orange']
    line_styles = ['--', '-', '-.']
    if variable in kinematics:
        table = all_kinematics
        v_index = kinematics.index(variable)
    elif variable in shapes:
        table = all_shapes
        v_index = shapes.index(variable)
    else:
        raise RuntimeError(f"Cannot find {variable}, options are {kinematics} or {shapes}")
    if name in spectral_names:
        col = colours[0]
        j_index = spectral_names.index(name)
        lo_table, nlo_table = table[0][:, v_index, j_index] 
    elif name in traditional_names:
        col = colours[1]
        j_index = traditional_names.index(name)
        lo_table, nlo_table = table[1][:, v_index, j_index]
    elif name in iterative_names:
        col = colours[2]
        j_index = iterative_names.index(name)
        lo_table, nlo_table = table[2][:, v_index, j_index]
    else:
        raise RuntimeError(f"cant find {name}")
    col = matplotlib.colors.to_rgba(col)
    facecol = (*col[:3], 0.3)

    lo_table = lo_table.flatten()
    nlo_table = nlo_table.flatten()
    hist_params = dict(density=True, bins=50)
    if bounds is not None:
        hist_params["range"] = bounds
    if ax is None:
        ax = plt.gca()
    ax.hist(lo_table.flatten(), linestyle='--', label="LO",
            histtype='stepfilled', color=facecol, edgecolor=col, **hist_params)
    ax.hist(nlo_table.flatten(), label="NLO", histtype='step',
            color=col, **hist_params)
    ax.set_xlabel(variable)


def plot_row(name, ax_arr=None, variables="shapes"):
    eps = 0.1
    ranges = {"thrust": (0-eps, 1+eps),
              "sphericity":(0-eps, 1+eps),
              "spherocity": (0.-10, 2e4),
              "oblateness": (0-eps, 1+eps)}
    if isinstance(variables, str):
        variables = shapes if variables == "shapes" else kinematics
    num_plots = len(variables)
    if ax_arr is None:
        has_fig = True
        fig, ax_arr = plt.subplots(1, num_plots)
    else:
        has_fig = False
        assert len(ax_arr) == num_plots
    for v, ax in zip(variables, ax_arr):
        bounds = ranges.get(v, None)
        plot_jet_name(name, v, ax=ax, bounds=bounds)
        if bounds is not None:
            ax.set_xlim(*bounds)
    leg = ax.legend()
    leg.set_draggable(True)
    for ax in ax_arr[1:]:
        ax.set_yticks([])
    ax_arr[0].set_ylabel(name)
    leg = ax_arr[-1].legend()
    leg.set_draggable(True)
    if has_fig:
        fig.set_size_inches(10, 4)
        fig.suptitle(name)
        fig.subplots_adjust(left=0.05, right=0.98, bottom=0.15, wspace=0.)
    ax_arr[0].set_ylabel("frequency")
    
