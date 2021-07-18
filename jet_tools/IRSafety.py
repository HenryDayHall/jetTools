""" Testing IR safety using ghost particles, may add collinear splitting later"""
from matplotlib import pyplot as plt
from jet_tools import GhostParticles, FormJets
import numpy as np


def check_same_groupings(groupings1, groupings2):
    # make a mask for groupings2
    not_seen2 = np.ones(len(groupings2), dtype=bool)
    # go thorough the groups of 1
    for group1 in groupings1:
        if not len(group1):
            continue
        element = group1[0]
        # every element shoudl exist somewhere
        try:
            idx, group2 = next((idx, group)
                               for idx, group in enumerate(groupings2)
                               if element in group)
        except StopIteration:
            msg = ("Both nested lists should contain the same elements." +
                   f" Found {element} in groupings1, but not in groupings2")
            raise ValueError(msg)
        not_seen2[idx] = False  # seen it
        if set(group1) != set(group2):
            return False
    for group2 in groupings2[not_seen2]:
        if len(group2):
            msg = ("Both nested lists should contain the same elements." +
                   f" Found {group2} in groupings2, but not in groupings1")
            raise ValueError(msg)
    return True
        
    

def check_leaf_changes(eventWise, jet_name1, jet_name2=None):
    """ Check if the jets are the same """
    eventWise.selected_index = None
    if jet_name2 is None:
        jet_name2 = "NoGhost" + jet_name1
    input_mask1 = getattr(eventWise, jet_name1 + "_Child1") == -1
    jets1 = getattr(eventWise, jet_name1 + "_InputIdx")[input_mask1]
    input_mask2 = getattr(eventWise, jet_name2 + "_Child1") == -1
    jets2 = getattr(eventWise, jet_name2 + "_InputIdx")[input_mask2]
    changed = np.fromiter((not check_same_groupings(j1, j2) for j1, j2 in
                           zip(jets1, jets2)), dtype=bool)
    return changed


def single_check(eventWise, jet_class, jet_name, jet_params={}, num_particles=10):
    print("Clustering without ghosts")
    jet_name_no = "NoGhost" + jet_name
    FormJets.cluster_multiapply(eventWise, jet_class, jet_params, jet_name_no,
                                np.inf, False)
    print("Clustering with ghosts")
    GhostParticles.cluster_multiapply_with_ghosts(eventWise, jet_class,
                                   dict_jet_params=jet_params, jet_name=jet_name,
                                   batch_length=np.inf, silent=False,
                                   variable=num_particles, on_grid=False)
    print("Comparing")
    changed = check_leaf_changes(eventWise, jet_name)
    if np.any(changed):
        print("Not IR safe")
    else:
        print("IR safe")
    eventWise.append(**{jet_name + "_GhostChanges": changed})


def plt_changed(eventWise):
    eventWise.selected_index = None
    columns = [name for name in eventWise.columns
               if name.endswith("_GhostChanges")]
    jet_name = [name.split('_', 1)[0] for name in columns]
    sums = [np.sum(getattr(eventWise, name)) for name in columns]
    plt.xticks(range(len(jet_name)), jet_name, rotation=90)
    plt.xlabel('Jet Name')
    plt.ylabel('Events with changes')
    plt.title('IR safety with ghosts')
    plt.bar(range(len(sums)), sums)
    plt.show()

