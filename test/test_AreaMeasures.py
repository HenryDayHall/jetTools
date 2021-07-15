""" Test the function in AreaMeasures.py """
from jet_tools import AreaMeasures, Components, FormShower, FormJets
import numpy as np
import os
import awkward as ak
import numpy.testing as tst
from test.tools import TempTestDir
from test.test_FormJets import make_simple_jets, SimpleClusterSamples, set_JetInputs

def test_width():
    linear = np.array([0, np.inf])
    cyclic = np.array([0., -1.5*np.pi])
    found = AreaMeasures.width(linear, cyclic)
    assert np.isinf(found)
    assert found > 0
    linear = np.array([0,  0.])
    cyclic = np.array([0., -1.5*np.pi])
    found = AreaMeasures.width(linear, cyclic)
    tst.assert_allclose(found, 0.5*np.pi)
    linear = np.array([0, 1.,      ])
    cyclic = np.array([0., 2*np.pi])
    found = AreaMeasures.width(linear, cyclic)
    tst.assert_allclose(found, 1.)
    linear = np.array([0, -1.,      ])
    cyclic = np.array([-np.pi, np.pi])
    found = AreaMeasures.width(linear, cyclic)
    tst.assert_allclose(found, 1.)
    linear = np.array([0, 0.,     1.,   ])
    cyclic = np.array([0., np.pi, 2*np.pi])
    expected = np.array([0., np.pi, 1., np.sqrt(1 + np.pi**2)])
    found = AreaMeasures.width(linear, cyclic)
    tst.assert_allclose(found, np.max(expected))


def test_descendant_widths():
    # check a normal case
    jetinputs_sourceidx = [0, 5, 6, 7]
    #           0   1       2    3       4   5   6          7   8   9   10
    children = [[], [2, 3], [5], [6, 5], [], [], [7, 8, 9], [], [], [], []]
    rapidity = [0,  -1,    -1,  -1,     -1,  1,  0,         0, -1, -1,  -1]
    phi      = [0,  -1,    -1,  -1,     -1,  1,  0,         0, -1, -1,  -1]
    content = {"JetInputs_SourceIdx": jetinputs_sourceidx,
               "Children": children,
               "Rapidity": rapidity,
               "Phi": phi}
    content = {k: ak.from_iter([v]) for k, v in content.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**content)
        eventWise.selected_index = 0
        root_idxs = [0, 1, 4, 10]
        found = AreaMeasures.decendants_width(eventWise, *root_idxs)
        tst.assert_allclose(found, np.sqrt(2))
        # check what happens if no decndants are found
        content["JetInputs_SourceIdx"]= ak.from_iter([[]])
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**content)
        eventWise.selected_index = 0
        root_idxs = [0, 1, 4, 10]
        found = AreaMeasures.decendants_width(eventWise, *root_idxs)
        tst.assert_allclose(found, 0.)


def test_append_tag_shower_widths():
    # check a normal case
    jetinputs_sourceidx = [0, 5, 6, 7]
    bquakidx = [0, 1, 4, 10]
    #           0   1       2    3       4   5   6          7   8   9   10
    children = [[], [2, 3], [5], [6, 5], [], [], [7, 8, 9], [], [], [], []]
    rapidity = [0,  -1,    -1,  -1,     -1,  1,  0,         0, -1, -1,  -1]
    phi      = [0,  -1,    -1,  -1,     -1,  1,  0,         0, -1, -1,  -1]
    content = {"JetInputs_SourceIdx": jetinputs_sourceidx,
               "TagIndex": bquakidx,
               "Children": children,
               "Rapidity": rapidity,
               "Phi": phi}
    content = {k: ak.from_iter([v]) for k, v in content.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**content)
        AreaMeasures.append_tag_shower_widths(eventWise)
        eventWise.selected_index = None
        expected = [0., np.sqrt(2), 0., 0.]
        tst.assert_allclose(eventWise.TagWidth[0], expected)


def test_append_tag_jet_widths():
    # check a normal case
    detectabletag_leaves = [0, 2, 3]
    #           0   1       2    3       4   5   6          7   8   9   10
    jetinputs_sourceidx =\
               [0,   7,       8,   9,     1,   2, 10,        3,    4,  5, 6]
    child1 = [[  -1, 1,      9,   2,      -1, -1, 4,         -1, -1, -1, -1]]
    rapidity = [[0,  -1,    -1,  -1,     -1,  1,  0,         0, -1, -1,  -1]]
    phi      = [[0,  -1,    -1,  -1,     -1,  1,  0,         0, -1, -1,  -1]]
    tags = [[0]]
    content = {"JetInputs_SourceIdx": jetinputs_sourceidx,
               "DogJet_InputIdx": [jetinputs_sourceidx],  # if there is only one jet...
               "DetectableTag_Leaves": detectabletag_leaves,
               "DogJet_Child1": child1,
               "DogJet_Rapidity": rapidity,
               "DogJet_Tags": tags,
               "DogJet_Phi": phi}
    content = {k: ak.from_iter([v]) for k, v in content.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**content)
        AreaMeasures.append_tag_jet_widths(eventWise, "DogJet", signal_only=False)
        AreaMeasures.append_tag_jet_widths(eventWise, "DogJet", signal_only=True)
        eventWise.selected_index = None
        tst.assert_allclose(eventWise.DogJet_TagWidth[0], np.sqrt(8))
        tst.assert_allclose(eventWise.DogJet_TagSigWidth[0], np.sqrt(2))


# ghost particle tricks

def test_create_jet_internals():
    # a set of empty lists should result in empty lists
    energy, px, py, pz, rapidity, phi =\
            np.array([]), np.array([]), \
            np.array([]), np.array([]), np.array([]), np.array([])
    inputidxs, ints, floats = AreaMeasures.create_jet_internals(
        energy, px, py, pz, rapidity, phi)
    assert len(inputidxs) == 0
    assert len(ints) == 0
    assert len(floats) == 0
    # anything else should produce some regular grids
    rows = 5
    energy, px, py, pz, rapidity, phi =\
            np.array([1]*rows), np.array([2]*rows), \
            np.array([3]*rows), np.array([4]*rows), \
            np.array([5]*rows), np.array([6]*rows)
    inputidxs, ints, floats = AreaMeasures.create_jet_internals(
        energy, px, py, pz, rapidity, phi)
    assert len(inputidxs) == rows
    assert len(ints) == rows
    assert len(floats) == rows
    for i in range(rows):
        tst.assert_allclose(floats[i][1:], [5, 6, 1, 2, 3, 4, 0, 1])
        tst.assert_allclose(ints[i], [inputidxs[i]] + [-1]*4)


#def test_add_particles_to_jets():
#    n_rows = 4
#    floats = np.zeros((n_rows, 8))
#    jets = make_simple_jets(floats, {}, FormJets.Spectral)
#    # adding nothing should not change the jets
#    new_ints = []
#    new_floats = []
#    AreaMeasures.add_particles_to_jets(jets, new_ints, new_floats,
#                                       massless_additions=True)
#    assert len(jets.Px) == n_rows
#    assert jets.currently_avalible == n_rows
#    # adding one row
#    new_ints = [[-1]*5]
#    new_floats = [[1]*9]
#    new_floats[0][3] = 10  # will fail is tachyonic
#    AreaMeasures.add_particles_to_jets(jets, new_ints, new_floats,
#                                       massless_additions=True)
#    assert len(jets.Px) == n_rows + 1
#    assert jets.currently_avalible == n_rows + 1
#    tst.assert_allclose(jets.Px, [0]*n_rows + [1])
#    tst.assert_allclose(jets.Parent, [-1]*(n_rows + 1))
#    tst.assert_allclose(jets.InputIdx, list(range(n_rows)) + [-1])
#

def jet_ghost_tests(pseudojets, initial_indices, ghost_indices):
    # check that what has been returned makes sense
    labels = list(pseudojets.InputIdx)
    set_labels = set(labels)
    assert len(set_labels) == len(labels)
    assert len(initial_indices - set_labels) == 0
    assert len(set(ghost_indices) - set_labels) == 0
    parent = pseudojets.Parent
    assert set(parent) - set_labels == {-1}
    child1 = pseudojets.Child1
    assert set(child1) - set_labels == {-1}
    child2 = pseudojets.Child2
    assert set(child2) - set_labels == {-1}
    # check the parent child relationships are correct
    remaining_labels = list(labels)
    for root in pseudojets.root_jetInputIdxs:
        root_index = labels.index(root)
        assert parent[root_index] == -1
        remaining_labels.remove(root)
        stack = [root_index]
        while stack:
            index = stack.pop()
            c1 = child1[index]
            if c1 == -1:
                continue
            c1_index = labels.index(c1)
            assert parent[c1_index] == labels[index]
            remaining_labels.remove(c1)
            stack.append(c1_index)
            c2 = child2[index]
            c2_index = labels.index(c2)
            assert parent[c2_index] == labels[index]
            remaining_labels.remove(c2)
            stack.append(c2_index)


def test_clustering_with_ghosts():
    with TempTestDir("pseudojet") as dir_name:
        # need a eventWise to call clustering
        name = "empty.parquet"
        ew = Components.EventWise(os.path.join(dir_name, name))
        ew.selected_index = 0
        ghost_indices, cluster_class = AreaMeasures.clustering_with_ghosts(
            FormJets.Traditional, 2)
        # start by finding some data to cluster
        floats = SimpleClusterSamples.two_degenerate['floats']
        # must put this into the eventwise as calling with
        # ints_floats causes the cluster to skip the ghosts
        set_JetInputs(ew, floats)
        ew.selected_index = 0
        initial_indices = set(range(len(ew.JetInputs_Energy)))
        # now call the clustering algorithm
        pseudojets = cluster_class(ew)
        jet_ghost_tests(pseudojets, initial_indices, ghost_indices)
        pseudojets.assign_parents()
        jet_ghost_tests(pseudojets, initial_indices, ghost_indices)



def test_generate_ghosts():
    """ Generate the kinematics of a set of ghost particles

    Parameters
    ----------
    spacing : float
        the spacing of the grid

    Returns
    -------
    energy : iterable of floats
        List of energy values of the the desired particles
    px : iterable of floats
        List of px values of the the desired particles
    py : iterable of floats
        List of py values of the the desired particles
    pz : iterable of floats
        List of pz values of the the desired particles
    rapidity : iterable of floats
        List of rapidity values of the the desired particles
    phi : iterable of floats
        List of phi values of the the desired particles
    
    """
    spacing = 10  # Only one point will fit
    output = AreaMeasures.generate_ghosts(spacing)
    for var in output:
        assert len(var) == 1
    massless = output[0]**2 - output[1]**2 - output[2]**2 - output[3]**2
    tst.assert_allclose(massless, 0, atol=1e-5)
    mask = np.abs(output[2]) > 0.001
    tst.assert_allclose(output[1][mask]/output[2][mask], np.cos(output[5][mask]))
    # many points
    spacing = 1  
    output = AreaMeasures.generate_ghosts(spacing)
    assert len(output[0]) > 1
    for var in output:
        assert len(var) == len(output[0])
    tst.assert_allclose(output[5][0], -np.pi)
    tst.assert_allclose(sorted(set(output[5]))[1], -np.pi+spacing)
    tst.assert_allclose(output[4][0], -2.5)
    tst.assert_allclose(sorted(set(output[4]))[1], -2.5+spacing)
    massless = output[0]**2 - output[1]**2 - output[2]**2 - output[3]**2
    tst.assert_allclose(massless, 0, atol=1e-5)
    mask = np.abs(output[2]) > 0.001
    tst.assert_allclose(output[1][mask]/output[2][mask], np.cos(output[5][mask]))


def test_extract_particles_from_tree():
    # empty events should return empty
    label, old_parents, old_child1, old_child2, remove = [[]]*5
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    assert len(keep_mask) + len(parents) + len(child1) + len(child2) == 0
    # even if things are specified to remove
    remove = [1]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    assert len(keep_mask) + len(parents) + len(child1) + len(child2) == 0
    # event with nothing from the remove list should return as it went in
    label = [1]
    old_parents = [-1]
    old_child1 = [-1]
    old_child2 = [-1]
    remove = [5]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [True])
    tst.assert_allclose(parents, [-1])
    tst.assert_allclose(child1, [-1])
    tst.assert_allclose(child2, [-1])
    # events asking the only element to be removes should disappear
    label = [1]
    old_parents = [-1]
    old_child1 = [-1]
    old_child2 = [-1]
    remove = [1]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [False])
    tst.assert_allclose(parents, [])
    tst.assert_allclose(child1, [])
    tst.assert_allclose(child2, [])
    # simple two child graph
    label = [1, 2, 3]
    old_parents = [2, -1, 2]
    old_child1 = [-1, 1, -1]
    old_child2 = [-1, 3, -1]
    remove = []
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [True, True, True])
    tst.assert_allclose(parents, old_parents)
    tst.assert_allclose(child1, old_child1)
    tst.assert_allclose(child2, old_child2)
    remove = [1]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [False, False, True])
    tst.assert_allclose(parents, [-1])
    tst.assert_allclose(child1, [-1])
    tst.assert_allclose(child2, [-1])
    remove = [1, 3]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [False, False, False])
    tst.assert_allclose(parents, [])
    tst.assert_allclose(child1, [])
    tst.assert_allclose(child2, [])
    # more complex graph
    label = [1, 2, 3, 4, 5]
    old_parents = [2, 4, 2, -1, 4]
    old_child1 = [-1, 1, -1, 2, -1]
    old_child2 = [-1, 3, -1, 5, -1]
    remove = []
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [True]*5)
    tst.assert_allclose(parents, old_parents)
    tst.assert_allclose(child1, old_child1)
    tst.assert_allclose(child2, old_child2)
    remove = [1]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [False, False, True, True, True])
    tst.assert_allclose(parents, [4, -1, 4])
    tst.assert_allclose(child1, [-1, 3, -1])
    tst.assert_allclose(child2, [-1, 5, -1])
    remove = [5]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [True, True, True, False, False])
    tst.assert_allclose(parents, [2, -1, 2])
    tst.assert_allclose(child1, [-1, 1, -1])
    tst.assert_allclose(child2, [-1, 3, -1])
    remove = [3, 5]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [True, False, False, False, False])
    tst.assert_allclose(parents, [-1])
    tst.assert_allclose(child1, [-1])
    tst.assert_allclose(child2, [-1])
    remove = [1, 3, 5]
    keep_mask, parents, child1, child2 = \
        AreaMeasures.extract_particles_from_tree(
                label, old_parents, old_child1, old_child2, remove)
    tst.assert_allclose(keep_mask, [False]*5)
    tst.assert_allclose(parents, [])
    tst.assert_allclose(child1, [])
    tst.assert_allclose(child2, [])


def test_remove_particles_from_jets():
    contents = {}
    # check it does the right thing with a non-empty event
    contents["Event_n"] = [0]
    contents["DogJet_Parent"] = [[[], [-1], [3, -1, 3]]]
    contents["DogJet_Child1"] = [[[], [-1], [-1, 2, -1]]]
    contents["DogJet_Child2"] = [[[], [-1], [-1, 4, -1]]]
    contents["DogJet_Rapidity"] = [[[], [0.5], [0.1, 0.3, 0.4]]]
    contents["DogJet_InputIdx"] = [[[], [1], [2, 3, 4]]]
    contents["DogJet_Tag"] = [[[], [10, 20], [34, 50]]]
    # check it manages an empty event
    contents["Event_n"] += [1]
    contents["DogJet_Parent"] += [[]]
    contents["DogJet_Child1"] += [[]]
    contents["DogJet_Child2"] += [[]]
    contents["DogJet_Rapidity"] += [[]]
    contents["DogJet_InputIdx"] += [[]]
    contents["DogJet_Tag"] += [[]]
    # what we want to remove
    remove = [1, 2]
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**contents)
        AreaMeasures.remove_particles_from_jets(eventWise, remove)
        eventWise.selected_index = 1
        assert "GhostDogJet_Rapidity" in eventWise.columns
        # the first event shoudl still be empty
        for name in eventWise.columns:
            value = getattr(eventWise, name)
            if name == "Event_n":
                assert value == 1
            else:
                assert len(value) == 0
        # the second event has a predictable structure
        eventWise.selected_index = 0
        assert eventWise.Event_n == 0
        # all relations will have the same format
        relations = [eventWise.DogJet_Parent,
                     eventWise.DogJet_Child1,
                     eventWise.DogJet_Child2]
        for values in relations:
            assert len(values[0]) == 0
            assert len(values[1]) == 0
            tst.assert_allclose(values[2], [-1])
        # only one value of rapidity/InputIdx should be left
        rapidity = eventWise.DogJet_Rapidity
        assert len(rapidity[0]) == 0
        assert len(rapidity[1]) == 0
        tst.assert_allclose(rapidity[2], [0.4])
        inputidx = eventWise.DogJet_InputIdx
        assert len(inputidx[0]) == 0
        assert len(inputidx[1]) == 0
        tst.assert_allclose(inputidx[2], [4])
        # the tags should be unchanged
        tags = eventWise.DogJet_Tag
        assert len(tags[0]) == 0
        tst.assert_allclose(tags[1], [10, 20])
        tst.assert_allclose(tags[2], [34, 50])
        # test the right ghosts have been added
        ghost_inputs = eventWise.GhostDogJet_InputIdx
        assert len(ghost_inputs[0]) == 0
        tst.assert_allclose(ghost_inputs[1], [1])
        tst.assert_allclose(ghost_inputs[2], [2])
        ghost_rapidity = eventWise.GhostDogJet_Rapidity
        assert len(ghost_rapidity[0]) == 0
        tst.assert_allclose(ghost_rapidity[1], [0.5])
        tst.assert_allclose(ghost_rapidity[2], [0.1])




