""" Testing IR safety using ghost particles, may add collinear splitting later"""
import awkward as ak
from matplotlib import pyplot as plt
from jet_tools import GhostParticles
from jet_tools.spectraljet import FormJets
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
    eventWise.selected_event = None
    if jet_name2 is None:
        jet_name2 = "NoGhost" + jet_name1
    input_mask1 = getattr(eventWise, jet_name1 + "_Child1") == -1
    jets1 = getattr(eventWise, jet_name1 + "_Label")[input_mask1]
    input_mask2 = getattr(eventWise, jet_name2 + "_Child1") == -1
    jets2 = getattr(eventWise, jet_name2 + "_Label")[input_mask2]
    changed = np.fromiter((not check_same_groupings(j1, j2) for j1, j2 in
                           zip(jets1, jets2)), dtype=bool)
    return changed


def check_tree_changes(eventWise, jet_name1, jet_name2=None):
    """ Check if the jets are the same """
    eventWise.selected_event = None
    if jet_name2 is None:
        jet_name2 = "NoGhost" + jet_name1
    label1 = getattr(eventWise, jet_name1 + "_Label")
    parent1 = getattr(eventWise, jet_name1 + "_Parent")
    label2 = getattr(eventWise, jet_name2 + "_Label")
    parent2 = getattr(eventWise, jet_name2 + "_Parent")
    changed = np.empty(len(label1), dtype=bool)
    for i, (l1, p1, l2, p2) in enumerate(zip(label1, parent1,
                                             label2, parent2)):
        changed[i] = not \
            check_same_trees(ak.flatten(l1), ak.flatten(p1),
                             ak.flatten(l2), ak.flatten(p2))
    return changed


def check_same_trees(labels_a, parents_a, labels_b, parents_b):
    """ Check that two binary trees have the same structure,
    ignoring the labels of non-leaf nodes"""
    # to remain insensitive to left right parities, it is enough
    # to start at the base, and for each join
    # the subgroups remain the same
    # this removes the left-right question
    nodes_a = [label for label in labels_a if label not in parents_a]
    nodes_b = [label for label in labels_b if label not in parents_b]
    if sorted(nodes_a) != sorted(nodes_b):
        return False
    # will need to call index
    labels_a = list(labels_a)
    labels_b = list(labels_b)
    # record of the children of that node
    leaves_a = [[node] for node in nodes_a]
    leaves_b = [[node] for node in nodes_b]
    while True:
        nodes_a, leaves_a, finished_a = \
            binary_tree_step_join(labels_a, parents_a, nodes_a, leaves_a)
        nodes_b, leaves_b, finished_b = \
            binary_tree_step_join(labels_b, parents_b, nodes_b, leaves_b)
        if finished_a and finished_b:
            return True
        elif finished_a or finished_b:
            return False
        match = check_same_groupings(ak.from_iter(leaves_a),
                                     ak.from_iter(leaves_b))
        if not match:
            return False


def binary_tree_step_join(all_labels, all_parents, old_nodes, old_leaves):
    new_nodes = []
    new_leaves = []
    # whenever two points have the same parent merge them
    stack = list(old_nodes)
    while stack:
        check_node = stack.pop()
        check_idx = all_labels.index(check_node)
        parent = all_parents[check_idx]
        if parent == -1:
            # then this is tree root
            new_nodes.append(check_node)
            new_leaves.append(old_leaves[old_nodes.index(check_node)])
            continue
        for other_node in stack:
            other_idx = all_labels.index(other_node)
            other_parent = all_parents[other_idx]
            if other_parent == parent:
                break
        else:  # if we don't hit the break,
            # then there is no there parent like this
            new_nodes.append(check_node)
            new_leaves.append(old_leaves[old_nodes.index(check_node)])
            continue
        stack.remove(other_node)
        new_nodes.append(parent)
        new_group = (old_leaves[old_nodes.index(check_node)] +
                     old_leaves[old_nodes.index(other_node)])
        new_leaves.append(new_group)
    finished = len(new_nodes) == len(old_nodes)
    return new_nodes, new_leaves, finished


def single_check(eventWise, jet_class, jet_name, jet_params={}, num_particles=10,
                 compare_tree=None):
    if compare_tree is None:
        # make a guess baes on the jet name
        if "SKM" in jet_name or "KMeans" in jet_name:
            compare_tree = False
        elif "Indicator" or "SI" in jet_name:
            compare_tree = False
        else:
            compare_tree = True
    print("Clustering without ghosts")
    jet_name_no = "NoGhost" + jet_name
    FormJets.cluster_multiapply(eventWise, jet_class, 
                                dict_jet_params=jet_params, 
                                jet_name=jet_name_no,
                                batch_length=np.inf, 
                                silent=False)
    print("Clustering with ghosts")
    GhostParticles.cluster_multiapply_with_ghosts(eventWise, jet_class,
                                   dict_jet_params=jet_params, jet_name=jet_name,
                                   batch_length=np.inf, silent=False,
                                   variable=num_particles, on_grid=False)
    print("Comparing")
    if compare_tree:
        changed = check_tree_changes(eventWise, jet_name)
    else:
        changed = check_leaf_changes(eventWise, jet_name)
    if np.any(changed):
        print("Not IR safe")
    else:
        print("IR safe")
    eventWise.append(**{jet_name + "_GhostChanges": changed})


def plt_changed(eventWise):
    eventWise.selected_event = None
    columns = [name for name in eventWise.columns
               if name.endswith("_GhostChanges")]
    jet_name = [name.split('_', 1)[0] for name in columns]
    sums = [np.sum(getattr(eventWise, name)) for name in columns]
    plt.xticks(range(len(jet_name)), jet_name, rotation=90)
    plt.xlabel('Jet Name')
    plt.ylabel('Events with changes')
    plt.title('IR safety with ghosts')
    plt.bar(range(len(sums)), sums)

    # als print how many jets
    text_height = np.max(sums)/2
    eventWise.selected_event = None
    multiplicity_colour = 'lime'
    counts_colour = 'grey'
    for i, name in enumerate(columns):
        child1_name = "NoGhost" + name.split('_', 1)[0] + "_Child1"
        mean_particles_in_jet = np.mean([len(j) for event in
                                 getattr(eventWise, child1_name)
                                 for j in event])
        plt.text(i, 0.3*text_height, str(int(np.round(mean_particles_in_jet))),
                 color=counts_colour, rotation=90)
        mean_num_jets = np.mean([len(event) for event in
                                 getattr(eventWise, child1_name)])
        plt.text(i, text_height, str(int(np.round(mean_num_jets))),
                 color=multiplicity_colour, rotation=90)
    plt.text(i/2, text_height*1.2, "Mean jets in event",
             color=multiplicity_colour)
    plt.text(i/2, text_height*0.5, "Mean particles in jet",
             color=counts_colour)
    plt.show()

