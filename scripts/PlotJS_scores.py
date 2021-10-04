"""For plotting JS scores"""
import awkward as ak1
import numpy as np
from matplotlib import pyplot as plt
from jet_tools import CompareDatasets, InputTools

irc_information = awkward1.load("../megaIgnore/IRC_shapes.awkd")

jet_names = irc_information["jet_names"]
jet_classes = [names[0].split("Jet", 1)[0] for names in jet_names]

orders = irc_information["orders"]

kinematic_names = irc_information["kinematic_names"]
shape_names = irc_information["shape_names"]

# chose the variable
chosen_var = InputTools.list_complete("Which variable? ",
                                      kinematic_names+shape_names)
chosen_var = chosen_var.strip()

is_kinematic = chosen_var in kinematic_names
js_scores = []

if is_kinematic:
    data = irc_information["kinematics"]
    var_index = kinematic_names.index(chosen_var)
    subsampled_js_scores = []
else:
    data = irc_information["shapes"]
    var_index = shape_names.index(chosen_var)

# run a loop computing the scores
for c, class_name in enumerate(jet_classes):
    print(f"{class_name}...", flush=True)
    lo_data = data[c, orders.index("lo"), var_index]
    nlo_data = data[c, orders.index("nlo"), var_index]
    num_configs = len(lo_data)
    js_here = [CompareDatasets.jensen_shannon(lo, nlo)[0]
               for lo, nlo in zip(nlo_data, lo_data)]
    js_scores.append(js_here)
    if is_kinematic:
        print("...", flush=True)
        subsampled_here = [CompareDatasets.subsample_js(lo, nlo)[0]
                           for lo, nlo in zip(nlo_data, lo_data)]
        subsampled_js_scores.append(subsampled_here)

def plot_scores(jet_classes, chosen_var, js_scores, subsampled_js_scores=None):
    is_kinematic = subsampled_js_scores is not None
    js_scores = awkward1.from_iter(js_scores)
    js_range = (np.nanmin(js_scores.flatten().flatten()),
                np.nanmax(js_scores.flatten().flatten()))

    if is_kinematic:
        fig, (js_ax, sjs_ax) = plt.subplots(1, 2)
        fig.set_size_inches(10, 4)
        subsampled_js_scores = awkward1.from_iter(subsampled_js_scores)
        subsampled_js_range = (np.nanmin(subsampled_js_scores.flatten().flatten()),
                               np.nanmax(subsampled_js_scores.flatten().flatten()))
        sjs_ax.set_xlabel("Subsampled Jensen Shannon")
        sjs_ax.set_ylabel("Frequncy density")
        sjs_ax.set_title(chosen_var)
    else:
        fig, js_ax = plt.subplots(1, 1)
        fig.set_size_inches(5, 4)
    js_ax.set_xlabel("Jensen Shannon")
    js_ax.set_ylabel("Frequncy density")
    js_ax.set_title(chosen_var.capitalize())

    colours = {"SpectralFull": 'blue', "Traditional": 'purple', "IterativeCone": 'orange'}
    line_styles = {"SpectralFull": '--', "Traditional": '-', "IterativeCone": '-.'}
    bins = 40
    show_names = {"SpectralFull": "Spectral", "Traditional": "GeneralisedKT", "IterativeCone":"IterativeCone"}
    for c, class_name in enumerate(jet_classes):
        show_name = show_names[class_name]
        js_ax.hist(js_scores[c].flatten(), ls=line_styles[class_name], color=colours[class_name],
                   lw=2., density=True, histtype='step', alpha=0.6, bins=bins, range=js_range, label=show_name)
        if is_kinematic:
            sjs_ax.hist(subsampled_js_scores[c].flatten(), ls=line_styles[class_name], color=colours[class_name],
                        lw=2., density=True, histtype='step', alpha=0.6, bins=bins, range=subsampled_js_range, label=show_name)
    leg = js_ax.legend()
    leg.set_draggable(True)
    if is_kinematic:
        leg = sjs_ax.legend()
        leg.set_draggable(True)
    title = "../images/IRCsafety_newJS/" + chosen_var
    if is_kinematic:
        title += "_subsampled"
    fig.set_tight_layout(True)
    fig.savefig(title + ".pdf")
    fig.savefig(title + ".png")

