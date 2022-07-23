from jet_tools.spectraljet import Components
from jet_tools import IRSafety
import os
from test.tools import TempTestDir
import awkward as ak
import numpy as np
from numpy import testing as tst

def test_check_same_groupings():
    # should be fine with empty lists
    check = IRSafety.check_same_groupings(ak.from_iter([]), ak.from_iter([]))
    assert check
    # should be fine with soem empty sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[]]), ak.from_iter([]))
    assert check
    check = IRSafety.check_same_groupings(ak.from_iter([]), ak.from_iter([[]]))
    assert check
    # should raise an error with unequal lists
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([[]]), ak.from_iter([[1]]))
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([[1]]), ak.from_iter([[]]))
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([]), ak.from_iter([[1]]))
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([[1]]), ak.from_iter([]))
    # should give true with matching sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[1]]), ak.from_iter([[1]]))
    assert check
    check = IRSafety.check_same_groupings(ak.from_iter([[1], [2, 3]]), ak.from_iter([[], [2, 3], [1]]))
    assert check
    # shoudl give false with un matched sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[1, 2], [3]]), ak.from_iter([[], [2, 3], [1]]))
    assert not check
    # shoudl give false with un matched sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[1, 2], [3]]), ak.from_iter([[], [1, 2, 3], []]))
    assert not check


def test_check_leaf_changes():
    contents = {}
    # check it does the right thing with a non-empty event
    contents["DogJet_Child1"] = [[[], [-1], [-1, 2, -1]]]
    contents["DogJet_Label"] = [[[], [1], [2, 3, 4]]]
    # check it manages an empty event
    contents["DogJet_Child1"] += [[]]
    contents["DogJet_Label"] += [[]]
    # check it does the right thing with a non-empty event
    contents["NoGhostDogJet_Child1"] = [[[], [-1], [-1, 2, -1]]]
    contents["NoGhostDogJet_Label"] = [[[], [1], [2, 3, 4]]]
    # check it manages an empty event
    contents["NoGhostDogJet_Child1"] += [[]]
    contents["NoGhostDogJet_Label"] += [[]]
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**contents)
        checks = IRSafety.check_leaf_changes(eventWise, "DogJet")
        assert np.all(~checks)


def test_binary_tree_step_join():
    # it shouldn't choke on an empty event
    all_labels = []
    all_parents = []
    old_nodes = []
    old_leaves = []
    new_nodes, new_leaves, finished = \
        IRSafety.binary_tree_step_join(all_labels, all_parents,
                                       old_nodes, old_leaves)
    assert len(new_nodes) == 0
    assert len(new_leaves) == 0
    assert finished
    # adding parents and labels should make no diference
    all_labels = list(range(10))
    all_labels =  [0, 1, 2, 3,  4, 5, 6, 7, 8,  9]
    all_parents = [1, 3, 1, 9, -1, 3, 7, 9, 7, -1]
    new_nodes, new_leaves, finished = \
        IRSafety.binary_tree_step_join(all_labels, all_parents,
                                       old_nodes, old_leaves)
    assert len(new_nodes) == 0
    assert len(new_leaves) == 0
    assert finished
    # now adding some leaves and joining
    old_nodes = [0, 2, 4, 5, 6, 8]
    old_leaves = [[i] for i in old_nodes]
    new_nodes, new_leaves, finished = \
        IRSafety.binary_tree_step_join(all_labels, all_parents,
                                       old_nodes, old_leaves)
    assert not finished
    expected_nodes = [1, 4, 5, 7]
    assert sorted(expected_nodes) == sorted(new_nodes)
    expected_leaves = [[0, 2], [4], [5], [6, 8]]
    for node, leaves in zip(expected_nodes, expected_leaves):
        idx = new_nodes.index(node)
        assert sorted(leaves) == sorted(new_leaves[idx])
    # join again
    old_nodes, old_leaves = new_nodes, new_leaves
    new_nodes, new_leaves, finished = \
        IRSafety.binary_tree_step_join(all_labels, all_parents,
                                       old_nodes, old_leaves)
    assert not finished
    expected_nodes = [3, 4, 7]
    assert sorted(expected_nodes) == sorted(new_nodes)
    expected_leaves = [[0, 2, 5], [4], [6, 8]]
    for node, leaves in zip(expected_nodes, expected_leaves):
        idx = new_nodes.index(node)
        assert sorted(leaves) == sorted(new_leaves[idx])
    # join again
    old_nodes, old_leaves = new_nodes, new_leaves
    new_nodes, new_leaves, finished = \
        IRSafety.binary_tree_step_join(all_labels, all_parents,
                                       old_nodes, old_leaves)
    assert not finished
    expected_nodes = [9, 4]
    assert sorted(expected_nodes) == sorted(new_nodes)
    expected_leaves = [[0, 2, 5, 6, 8], [4]]
    for node, leaves in zip(expected_nodes, expected_leaves):
        idx = new_nodes.index(node)
        assert sorted(leaves) == sorted(new_leaves[idx])
    # join again
    old_nodes, old_leaves = new_nodes, new_leaves
    new_nodes, new_leaves, finished = \
        IRSafety.binary_tree_step_join(all_labels, all_parents,
                                       old_nodes, old_leaves)
    assert finished
    assert sorted(expected_nodes) == sorted(new_nodes)
    for node, leaves in zip(expected_nodes, expected_leaves):
        idx = new_nodes.index(node)
        assert sorted(leaves) == sorted(new_leaves[idx])
        
    
def test_check_same_trees():
    # shouldn't choke on empty events
    labels_a =  []
    parents_a = []
    labels_b =  []
    parents_b = []
    same = IRSafety.check_same_trees(labels_a, parents_a, labels_b, parents_b)
    assert same
    #  two same events
    labels_a =  [1, 2, 3, 4, 5, 6]
    parents_a = [2, 5, 2, 5, -1, -1]
    labels_b =  [1, 7, 3, 4, 8, 6]
    parents_b = [7, 8, 7, 8, -1, -1]
    same = IRSafety.check_same_trees(labels_a, parents_a, labels_b, parents_b)
    assert same
    # should know if we mix things around
    labels_b =  [4, 7, 3, 1, 8, 9]
    same = IRSafety.check_same_trees(labels_a, parents_a, labels_b, parents_b)
    assert not same
    # should also know if the leaves differ
    labels_b =  [1, 7, 3, 10, 8, 9]
    same = IRSafety.check_same_trees(labels_a, parents_a, labels_b, parents_b)
    assert not same
    

def test_check_tree_changes():
    contents = {}
    # check it does the right thing with a non-empty event
    contents["DogJet_Label"] = [[[], [1], [2, 3, 4]]]
    contents["DogJet_Parent"] = [[[], [-1], [3, -1, 3]]]
    # check it manages an empty event
    contents["DogJet_Parent"] += [[]]
    contents["DogJet_Label"] += [[]]
    # check it does the right thing with a non-empty event
    contents["NoGhostDogJet_Label"] = [[[], [1], [2, 3, 4]]]
    contents["NoGhostDogJet_Parent"] = [[[], [-1], [3, -1, 3]]]
    # check it manages an empty event
    contents["NoGhostDogJet_Parent"] += [[]]
    contents["NoGhostDogJet_Label"] += [[]]
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**contents)
        checks = IRSafety.check_tree_changes(eventWise, "DogJet")
        assert np.all(~checks)

