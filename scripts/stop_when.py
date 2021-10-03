from jet_tools import TrueTag, FormJets, MassPeaks, PlottingTools
from matplotlib import pyplot as plt
import numpy as np


def get_seperate_jets(jet, tag_rapidities, tag_phis):
    jet_rapidities = jet.Available_Rapidity
    jet_phis = jet.Available_Phi
    closest = TrueTag.allocate(jet_phis, jet_rapidities, tag_phis, tag_rapidities, 0.4)
    # delete any doubbly tagged jets
    for i in range(len(closest)):
        if closest[i] == -1:
            continue
        if closest[i] in closest[i+1:]:
            closest[closest == closest[i]] = -1
    return closest


def get_jet_mass(jets, jet_idxs):
    if -1 in jet_idxs:
        return np.nan
    jet_energy = np.sum(jets.Available_Energy[jet_idxs])
    jet_px = np.sum(jets.Available_Px[jet_idxs])
    jet_py = np.sum(jets.Available_Py[jet_idxs])
    jet_pz = np.sum(jets.Available_Pz[jet_idxs])
    return np.sqrt(jet_energy**2 - jet_px**2 - jet_py**2 - jet_pz**2)


def get_distances(jets):
    distances2 = jets._distances2[jets._2d_avaliable_indices]
    distances = np.sqrt(distances2[np.tril_indices_from(distances2, -1)])
    return np.mean(distances), np.min(distances)


def get_jet_masses(jets, tag_rapidities, tag_phis, tag_pairs):
    masses = []
    distances = []
    while len(jets._avaliable_idxs) > 4:
        idx1, idx2 = jets.chose_pair()
        jets.step(idx1, idx2)
        distances.append(get_distances(jets))
        closest = get_seperate_jets(jets, tag_rapidities, tag_phis)
        masses.append([get_jet_mass(jets, closest[pair]) for pair in tag_pairs])
    return np.array(distances), np.array(masses)


def get_normed_points(eventWise, jet_params, first_event, last_event):
    eventWise.selected_event = None
    allocated_tags, tag_masses = MassPeaks.descendants_masses(eventWise, [25])
    allocated_tags, tag_masses = allocated_tags[25], tag_masses[25]
    events = []
    for event_n in range(first_event, last_event):
        eventWise.selected_event = event_n
        tag_idxs = list(eventWise.TagIndex)
        tag_pairs = [[tag_idxs.index(i) for i in pair] for pair in allocated_tags[event_n]]
        tag_rapidity = eventWise.Rapidity[tag_idxs]
        tag_phi = eventWise.Phi[tag_idxs]
        jets = FormJets.Spectral(eventWise, dict_jet_params=jet_params)
        jets.setup_internal()
        distances, masses = get_jet_masses(jets, tag_rapidity, tag_phi, tag_pairs)
        masses -= list(tag_masses[event_n])
        events.append((distances, masses))
    return events


def plt_events(events, jet_params):
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    PlottingTools.discribe_jet(properties_dict=jet_params, ax=ax0)
    for distances, masses in events:
        num_distances = len(distances)
        colours = np.linspace(0, 1, num_distances)
        params = {'c': colours, 'cmap': 'spring', 'alpha': 0.3}
        ax1.scatter(distances[:, 0], masses[:, 0], **params)
        ax1.scatter(distances[:, 0], masses[:, 1], **params)
        last_real0 = next((i for i in range(-1, -num_distances, -1)
                          if not np.isnan(masses[i, 0])), 0)
        last_real1 = next((i for i in range(-1, -num_distances, -1)
                          if not np.isnan(masses[i, 1])), 0)
        params = {'c': 'green', 'alpha': 1., 'marker': 'x'}
        ax1.scatter(distances[[last_real0, last_real1], [0, 0]],
                    masses[[last_real0, last_real1], [0, 1]], **params)
        params = {'c': colours, 'cmap': 'summer', 'alpha': 0.3}
        ax2.scatter(distances[:, 1], masses[:, 0], **params)
        ax2.scatter(distances[:, 1], masses[:, 1], **params)
        params = {'c': 'deeppink', 'alpha': 1., 'marker': 'x'}
        ax2.scatter(distances[[last_real0, last_real1], [1, 1]],
                    masses[[last_real0, last_real1], [0, 1]], **params)
    xlim1 = ax1.get_xlim()
    xlim2 = ax2.get_xlim()
    ax1.hlines([0], *xlim1, color='k')
    ax2.hlines([0], *xlim2, color='k')
    ax1.set_xlabel("Mean Distance")
    ax2.set_xlabel("Min Distance")
    ax1.set_ylabel("Mass error")
    ax2.set_ylabel("Mass error")
    ax1.set_xlim(xlim1)
    ax2.set_xlim(xlim2)
    ax1.set_ylim(-50, 250)
    fig.set_tight_layout(True)


