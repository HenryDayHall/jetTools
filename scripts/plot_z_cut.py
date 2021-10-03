from jet_tools import Components, FormJets, RemovePileup
import numpy as np
from matplotlib import pyplot as plt
from jet_tools import ParallelFormJets
import os
#dirs = [f"../megaIgnore/newlightHiggs/00_0{i}_signal_pileup_fragment/" for i in [2]]

#paths = [os.path.join(d, n) for d in dirs for n in os.listdir(d) if n.endswith("arquet")]
#combined = ParallelFormJets.combine_completed(paths, True)
combined = Components.EventWise.from_file("../megaIgnore/lightHiggs/_joined.parquet")


ps_jets = {n.split('_', 1)[0] for n in combined.hyperparameter_columns if "0p" in n.split("_")[0]}
ps_jets = sorted(ps_jets)


ps_dissig = np.array([getattr(combined, n+"_SeperateAveDistanceSignal") for n in ps_jets])
ps_disbg = np.array([getattr(combined, n+"_SeperateAveDistanceBG") for n in ps_jets])
ps_zcut = [0.1*int(n.split("0p")[1][0]) for n in ps_jets]
ps_deltaR = [0.1*int(n.split("PS")[0][-1]) for n in ps_jets]
ps_type = np.array([n.split("p", 1)[0] for n in ps_jets])
ps_typeNum = [0 if t=="CA" else (1 if t == "KT" else -1) for t in ps_type]
ps_pstype = np.array([n.split("PS", 1)[1].split("0p")[0] for n in ps_jets])


fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize = (13, 6), sharey=True)
#im = ax1.scatter(ps_dissig, ps_disbg, c= ps_typeNum)
#cbar1 = plt.colorbar(im, ax=ax1,  ticks=[-1, 0, 1])
#cbar1.ax.set_xticks([-1, 0, 1])
#cbar1.ax.set_xticklabels(['AntiKT', 'CA', 'KT'])
for exponent in set(ps_type):
    mask = ps_type == exponent
    ax1.scatter(ps_dissig[mask], ps_disbg[mask], label=exponent)
ax1.legend()
ax1.set_title("Jet algorithm")

im = ax2.scatter(ps_dissig, ps_disbg, c= ps_deltaR)
cbar2 = plt.colorbar(im, ax=ax2)
cbar2.set_label("$\\Delta R$")

for tree in set(ps_pstype):
    mask = ps_pstype == tree
    ax3.scatter(ps_dissig[mask], ps_disbg[mask], label=tree)
ax3.legend()
ax3.set_title("Modifided mass drop tree")

im = ax4.scatter(ps_dissig, ps_disbg, c= ps_zcut)
cbar4 = plt.colorbar(im, ax=ax4)
cbar4.set_label("Z-cut")

fig.set_tight_layout(True)

for ax in [ax1, ax2, ax3, ax4]:
    ax.axis('equal')
    #old_x_lim = ax.get_xlim()
    #x_lim = (0., old_x_lim[1] - old_x_lim[0])
    x_lim = (0., np.nanmax(ps_dissig)*1.1)
    ax.set_xlim(x_lim)
    old_y_lim = ax.get_ylim()
    y_lim = (0., np.nanmax(ps_disbg)*1.1)
    ax.set_ylim(y_lim)
    ax.set_xlabel("Signal loss (GeV)")
    ax.set_ylabel("Background contamination (GeV)")
    
