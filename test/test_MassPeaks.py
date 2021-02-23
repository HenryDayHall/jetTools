""" A module to test the code in MassPeaks.py """
import jet_tools
import os
import pytest
#from ipdb import set_trace as st
import numpy as np
import numpy.testing as tst
from test.tools import TempTestDir
import awkward
from jet_tools import MassPeaks, Components, Constants

# WARNING; this was not written with consistent angular/linear momentums
# if tests her start breaking, it could be that the functions are fine,
# just need to match th elinear and angular measures in the tests

def test_order_tagged_jets():
    # need Tags, InputIdx and RootInputIdx, and a ranking_variable, by default PT
    # try an empty event
    params = {}
    jet_name = "Jet"
    params['Jet_InputIdx'] = []
    params['Jet_RootInputIdx'] = []
    params['Jet_Tags'] = []
    params['Jet_PT'] = []
    params['Jet_Child1'] = []
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        filtered_event_idxs = []
        found = MassPeaks.order_tagged_jets(eventWise, jet_name, filtered_event_idxs)
        assert len(found) == 0
    # try a regular event
    params = {}
    params['Jet_InputIdx'] = [[0, 1, 2], [3, 4, 5], [7, 8, 9]]
    params['Jet_RootInputIdx'] = [[0], [4], [7]]
    params['Jet_Tags'] = [[0], [1], []]
    params['Jet_PT'] = [[60, 10, 40], [100, 40, 50], [40, 40, 40]]
    params['Jet_Bobble'] = [[-5, 1, 1], [0, 0, -10], [12, 20, 40]]
    params['Jet_Child1'] = [[1, -1, -1], [-1, 5, -1], [-1, -1, 7]]
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        filtered_event_idxs = [0, 1]
        found = MassPeaks.order_tagged_jets(eventWise, jet_name, filtered_event_idxs)
        tst.assert_allclose(found, [1, 0])
        found = MassPeaks.order_tagged_jets(eventWise, jet_name, filtered_event_idxs, "Bobble")
        tst.assert_allclose(found, [0, 1])

def test_combined_jet_mass():
    # need jet Px, Py, Pz, Energy, InputIdx, RootInputIdx
    # try an empty event
    params = {}
    jet_name = "Jet"
    params['Jet_RootInputIdx'] = []
    params['Jet_InputIdx'] = []
    params['Jet_Px'] = []
    params['Jet_Py'] = []
    params['Jet_Pz'] = []
    params['Jet_Energy'] = []
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        found = MassPeaks.combined_jet_mass(eventWise, jet_name, [])
        assert found == 0
    # try a regular event
    params = {}
    params['Jet_InputIdx'] = [[0, 1, 2], [3, 4, 5], [7, 8, 9], [10]]
    params['Jet_RootInputIdx'] = [[0], [4], [7], [10]]
    params['Jet_Px'] = [[0, 0, 0], [40, 0, 50], [40, 0, 0], [1]]
    params['Jet_Py'] = [[0, 0, 0], [100, 0, 50], [70, 0, 0], [0]]
    params['Jet_Pz'] = [[0, 0, 0], [100, 0, 50], [1, 0, 0], [0]]
    params['Jet_Energy'] = [[0, 0, 0], [10, 40, 10], [400, 40, 40], [10]]
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        for i, expected in enumerate([0, 40, np.sqrt(400**2 - 1 - 70**2 - 40**2), np.sqrt(99)]):
            found = MassPeaks.combined_jet_mass(eventWise, jet_name, [i])
            tst.assert_allclose(found, expected)
            found = MassPeaks.combined_jet_mass(eventWise, jet_name, [0, i])
            tst.assert_allclose(found, expected)

    
def test_cluster_mass():
    # need Px, Py, Pz, Energy
    # try an empty event
    params = {}
    params['Px'] = []
    params['Py'] = []
    params['Pz'] = []
    params['Energy'] = []
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        found = MassPeaks.cluster_mass(eventWise, [])
        assert found == 0
    # try a regular event
    params = {}
    params['Px'] = [0, 0, 40, 1]
    params['Py'] = [0, 0, -70, 0]
    params['Pz'] = [0, 0, 1, 0]
    params['Energy'] = [0, 40, 400, 10]
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        for i, expected in enumerate([0, 40, np.sqrt(400**2 - 1 - 70**2 - 40**2), np.sqrt(99)]):
            found = MassPeaks.cluster_mass(eventWise, [i])
            tst.assert_allclose(found, expected)
            found = MassPeaks.cluster_mass(eventWise, [0, i])
            tst.assert_allclose(found, expected)
        found = MassPeaks.cluster_mass(eventWise, [0, 1, 2, 3])
        expected = np.sqrt(450**2 - 41**2 - 70**2 - 1)
        tst.assert_allclose(found, expected)


def test_inverse_condensed_indices():
    assert MassPeaks.inverse_condensed_indices(0, 0) is None
    assert set(MassPeaks.inverse_condensed_indices(0, 2)) == {0, 1}
    assert set(MassPeaks.inverse_condensed_indices(3, 4)) == {1, 2}


def test_smallest_angle_parings():
    params = {}
    jet_name = "Jet"
    params['Jet_RootInputIdx'] = []
    params['Jet_InputIdx'] = []
    params['Jet_Phi'] = []
    params['Jet_PT'] = []
    params['Jet_Rapidity'] = []
    params['Jet_Tags'] = []
    params['Jet_Energy'] = []
    params['Jet_Child1'] = []
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        found = MassPeaks.smallest_angle_parings(eventWise, jet_name, [])
        assert len(found) == 0
    # try a regular event
    params = {}
    params['Jet_InputIdx'] = [[0, 1, 2], [3, 4, 5], [7, 8, 9], [10, 11]]
    params['Jet_RootInputIdx'] = [[0], [4], [7], [10]]
    params['Jet_Phi'] = [[0, 0, 0], [40, 0, 50], [40, 0, 0], [1, 3]]
    params['Jet_PT'] = [[10, 10, 10], [40, 50, 50], [40, 0, 0], [1, 7]]
    params['Jet_Rapidity'] = [[0, 0, 0], [100, 0, 50], [70, 0, 0], [0, 5]]
    params['Jet_Child1'] = [[1, -1, -1], [-1, 5, -1], [-1, -1, 7], [-1, -1]]
    params['Jet_Tags'] = [[0], [], [1], []]
    params = {key: [awkward.fromiter(v)] for key, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        found = MassPeaks.smallest_angle_parings(eventWise, jet_name, [0, 1, 2])
        assert len(found) == 1
        assert set(found[0]) == {0, 2}
        found = MassPeaks.smallest_angle_parings(eventWise, jet_name, [1, 2])
        assert len(found) == 0
    params['Jet_Tags'] = [awkward.fromiter([[0], [5], [1], [7]])]
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**params)
        eventWise.selected_index = 0
        found = MassPeaks.smallest_angle_parings(eventWise, jet_name, [0, 1, 2, 3])
        assert len(found) == 2
        found = [set(pair) for pair in found]
        assert {0, 1} in found
        assert {2, 3} in found


def test_all_smallest_angles():
    params = {}
    jet_name = "Jet"
    # event 0 is empty - no contribution
    params['Jet_RootInputIdx'] = [[]]
    params['Jet_InputIdx'] = [[]]
    params['Jet_Px'] = [[]]
    params['Jet_Py'] = [[]]
    params['Jet_Pz'] = [[]]
    params['Jet_Energy'] = [[]]
    params['Jet_Phi'] = [[]]
    params['Jet_PT'] = [[]]
    params['Jet_Rapidity'] = [[]]
    params['Jet_Tags'] = [[]]
    params['Jet_Child1'] = [[]]
    params['Jet_Parent'] = [[]]
    # event 1 has just 1 jet - no contribution
    params['Jet_RootInputIdx'] += [[[0]]]
    params['Jet_InputIdx'] += [[[0, 1, 2]]]
    params['Jet_Px'] += [[[1, 1, 1]]]
    params['Jet_Py'] += [[[1, 1, 1]]]
    params['Jet_Pz'] += [[[1, 1, 1]]]
    params['Jet_Energy'] += [[[10, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0]]]
    params['Jet_PT'] += [[[1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1]]]
    params['Jet_Tags'] += [[[1]]]
    params['Jet_Child1'] += [[[1, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0]]]
    # event 2 has one untagged and one tagged jet - no contribution
    params['Jet_RootInputIdx'] += [[[0], [3]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5]]]
    params['Jet_Px'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Py'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [10, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0]]]
    params['Jet_PT'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Tags'] += [[[1], []]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3]]]
    prep_params = {key: awkward.fromiter([awkward.fromiter(e) for e in v])for key, v in params.items()}
    # check this results in no masses
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**prep_params)
        found = MassPeaks.all_smallest_angles(eventWise, jet_name, 0)
        assert len(found) == 0
    # now start adding things that will contribute
    # event 3 has one untagged and two tagged jets - two tagged jets should combine
    params['Jet_RootInputIdx'] += [[[0], [3], [7]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5], [6, 7, 8]]]
    params['Jet_Px'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Py'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [10, 10, 10], [5, 5, 5]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0], [3, 3, 3]]]
    params['Jet_PT'] += [[[1, 1, 1], [1, 1, 1], [1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Tags'] += [[[1], [], [4]]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1], [-1, 8, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3], [7, -1, 7]]]
    expected_masses = [15.]
    # event 4 has two untagged and three tagged jets - two closest tagged jets should combine
    params['Jet_RootInputIdx'] += [[[0], [3], [7], [9], [12]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]]
    params['Jet_Px'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Py'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [10, 10, 10], [5, 5, 5], [6, 6, 6], [7, 7, 7]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0], [3, 3, 3], [3, 3, 3], [3, 3, 3]]]
    params['Jet_PT'] += [[[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Tags'] += [[[1], [], [4], [10, 11], []]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1], [-1, 8, -1], [10, -1, -1], [13, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3], [7, -1, 7], [-1, 9, 9], [12, -1, 12]]]
    expected_masses += [np.sqrt(11**2 - 3*4)]
    # event 5 has one untagged and four tagged jets - all tagged jets will combine
    params['Jet_RootInputIdx'] += [[[0], [3], [7], [9], [12]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]]
    params['Jet_Px'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Py'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [10, 10, 10], [5, 5, 5], [6, 6, 6], [7, 7, 7]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0], [3, 3, 3], [3, 3, 3], [3, 3, 3]]]
    params['Jet_PT'] += [[[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Tags'] += [[[1], [3], [4], [10, 11], []]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1], [-1, 8, -1], [10, -1, -1], [13, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3], [7, -1, 7], [-1, 9, 9], [12, -1, 12]]]
    expected_masses += [np.sqrt(20**2 - 3*4), np.sqrt(11**2 - 3*4)]
    prep_params = {key: awkward.fromiter([awkward.fromiter(e) for e in v])for key, v in params.items()}
    # check this results in the predicted masses
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**prep_params)
        found = MassPeaks.all_smallest_angles(eventWise, jet_name, 0)
        tst.assert_allclose(sorted(found), sorted(expected_masses))


def test_all_jet_masses():
    params = {}
    jet_name = "Jet"
    # event 0 is empty - should be 0
    params['Jet_RootInputIdx'] = [[]]
    params['Jet_InputIdx'] = [[]]
    params['Jet_Px'] = [[]]
    params['Jet_Py'] = [[]]
    params['Jet_Pz'] = [[]]
    params['Jet_Energy'] = [[]]
    params['Jet_Phi'] = [[]]
    params['Jet_PT'] = [[]]
    params['Jet_Rapidity'] = [[]]
    params['Jet_Tags'] = [[]]
    params['Jet_Child1'] = [[]]
    params['Jet_Parent'] = [[]]
    expected_masses = [0.]
    # event 1 has just 1 jet
    params['Jet_RootInputIdx'] += [[[0]]]
    params['Jet_InputIdx'] += [[[0, 1, 2]]]
    params['Jet_Px'] += [[[1, 1, 1]]]
    params['Jet_Py'] += [[[1, 1, 1]]]
    params['Jet_Pz'] += [[[1, 1, 1]]]
    params['Jet_Energy'] += [[[10, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0]]]
    params['Jet_PT'] += [[[1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1]]]
    params['Jet_Tags'] += [[[1]]]
    params['Jet_Child1'] += [[[1, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0]]]
    expected_masses += [np.sqrt(97)]
    # event 2 has just 1 jet but it is untagged - should be 0
    params['Jet_RootInputIdx'] += [[[0]]]
    params['Jet_InputIdx'] += [[[0, 1, 2]]]
    params['Jet_Px'] += [[[1, 1, 1]]]
    params['Jet_Py'] += [[[1, 1, 1]]]
    params['Jet_Pz'] += [[[1, 1, 1]]]
    params['Jet_Energy'] += [[[10, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0]]]
    params['Jet_PT'] += [[[1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1]]]
    params['Jet_Tags'] += [[[]]]
    params['Jet_Child1'] += [[[1, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0]]]
    expected_masses += [0.]
    # event 3 has one untagged and one tagged jet
    params['Jet_RootInputIdx'] += [[[0], [3]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5]]]
    params['Jet_Px'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Py'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [10, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0]]]
    params['Jet_PT'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Tags'] += [[[1], []]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3]]]
    expected_masses += [np.sqrt(10**2 - 3)]
    # event 4 has one untagged and two tagged jets
    params['Jet_RootInputIdx'] += [[[0], [3], [7]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5], [6, 7, 8]]]
    params['Jet_Px'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Py'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [10, 10, 10], [5, 5, 5]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0], [3, 3, 3]]]
    params['Jet_PT'] += [[[1, 1, 1], [1, 1, 1], [1, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Tags'] += [[[1], [], [4]]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1], [-1, 8, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3], [7, -1, 7]]]
    prep_params = {key: awkward.fromiter([awkward.fromiter(e) for e in v])for key, v in params.items()}
    expected_masses += [15.]
    # check this results in the predicted masses
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**prep_params)
        found = MassPeaks.all_jet_masses(eventWise, jet_name, 0)
        tst.assert_allclose(found, expected_masses)


def test_all_PT_pairs():
    params = {}
    jet_name = "Jet"
    # event 0 is empty - no pairs
    params['Jet_RootInputIdx'] = [[]]
    params['Jet_InputIdx'] = [[]]
    params['Jet_Px'] = [[]]
    params['Jet_Py'] = [[]]
    params['Jet_Pz'] = [[]]
    params['Jet_Energy'] = [[]]
    params['Jet_Phi'] = [[]]
    params['Jet_PT'] = [[]]
    params['Jet_Rapidity'] = [[]]
    params['Jet_Tags'] = [[]]
    params['Jet_Child1'] = [[]]
    params['Jet_Parent'] = [[]]
    # 0 1, 0 2, 0 3, 1 2, 1 3, 2 3
    expected_order = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    expected = [[] for _ in expected_order]
    # event 1 has one untagged and one tagged jet - no pairs
    params['Jet_RootInputIdx'] += [[[0], [3]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5]]]
    params['Jet_Px'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Py'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [11, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0]]]
    params['Jet_PT'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Tags'] += [[[1], []]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3]]]
    # event 2 has one untagged and two tagged jets - only the 0 1 pair
    params['Jet_RootInputIdx'] += [[[0], [3], [7], [9]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]]
    params['Jet_Px'] += [[[1, 1, 1], [3, 1, 1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Py'] += [[[1, 1, 1], [3, 1, 1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [3, 1, 1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [12, 12, 12], [5, 5, 5], [10, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0], [3, 3, 3], [1, 3, 3]]]
    params['Jet_PT'] += [[[4, 5, 4], [10, 10, 10], [1, 1, 1], [7, 7, 7]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [10, 10, 10]]]
    params['Jet_Tags'] += [[[1], [], [4], []]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1], [-1, 8, -1], [11, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3], [7, -1, 7], [-1, 9, 9]]]
    expected[expected_order.index((0, 1))].append(15)
    # event 3 has five tagged jet - the 4 with highest PT will contribute to every combination
    params['Jet_RootInputIdx'] += [[[0], [3], [7], [10], [13]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]]
    params['Jet_Px'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Py'] += [[[1, 1, 1], [2, 2, 2], [-1, -1, -1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [1, 1, 1], [3, 3, 3]]]
    params['Jet_Energy'] += [[[10, 10, 10], [10, 10, 10], [5, 5, 5], [10, 10, 10], [6, 6, 6]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0], [3, 3, 3], [0, 0, 0], [3, 3, 3]]]
    params['Jet_PT'] += [[[2.5, 2, 2], [2, 2, 2], [3, 3, 3], [1, 1, 4], [2, 1.5, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [1, 1, 1], [-1, -1, -1]]]
    params['Jet_Tags'] += [[[1], [2], [4], [5, 6], [10]]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1], [-1, 8, -1], [-1, 11, -1], [-1, 14, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3], [7, -1, 7], [-1, 9, 9], [12, -1, 12]]]
    # PT order is 2, 0, 1, 4
    expected[expected_order.index((0, 1))].append(15)
    mass = np.sqrt(15**2 - 1)
    expected[expected_order.index((0, 2))].append(mass)
    mass = np.sqrt(11**2 - 4*3)
    expected[expected_order.index((0, 3))].append(mass)
    mass = np.sqrt(20**2 - 4*2 - 3**2)
    expected[expected_order.index((1, 2))].append(mass)
    mass = np.sqrt(16**2 - 4**2)
    expected[expected_order.index((1, 3))].append(mass)
    mass = np.sqrt(16**2 - 4**2 - 1)
    expected[expected_order.index((2, 3))].append(mass)
    prep_params = {key: awkward.fromiter([awkward.fromiter(e) for e in v])for key, v in params.items()}
    # check this results in the predicted masses
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**prep_params)
        _, pairs, pair_masses = MassPeaks.all_PT_pairs(eventWise, jet_name, jet_pt_cut=0)
        err_start = f"All expected = {list(zip(expected_order, expected))}\n"
        err_start += f"All found = {list(zip(pairs, pair_masses))}\n"
        for found_pair, found_masses in zip(pairs, pair_masses):
            expected_mass = expected[expected_order.index(tuple(sorted(found_pair)))]
            err_msg = err_start + f"found pair = {found_pair}, found_masses = {found_masses}\n"
            err_msg = err_start + f"expected masses = {expected_mass}\n"
            tst.assert_allclose(found_masses, expected_mass, err_msg=err_msg)


def test_all_doubleTagged_jets():
    params = {}
    jet_name = "Jet"
    # event 0 is empty - no entries
    params['Jet_RootInputIdx'] = [[]]
    params['Jet_InputIdx'] = [[]]
    params['Jet_Px'] = [[]]
    params['Jet_Py'] = [[]]
    params['Jet_Pz'] = [[]]
    params['Jet_Energy'] = [[]]
    params['Jet_Phi'] = [[]]
    params['Jet_PT'] = [[]]
    params['Jet_Rapidity'] = [[]]
    params['Jet_Tags'] = [[]]
    params['Jet_Child1'] = [[]]
    params['Jet_Parent'] = [[]]
    # event 1 has one double tagged jet blow the pt cut and one tagged jet - no entries
    params['Jet_RootInputIdx'] += [[[0], [3]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5]]]
    params['Jet_Px'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Py'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [11, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0]]]
    params['Jet_PT'] += [[[1, 1, 1], [2, 1, 1]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1]]]
    params['Jet_Tags'] += [[[1, 2], []]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3]]]
    # event 2 has one single tagged and two double tagged jets - two entiries
    params['Jet_RootInputIdx'] += [[[0], [3], [7], [9]]]
    params['Jet_InputIdx'] += [[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]]
    params['Jet_Px'] += [[[1, 1, 1], [3, 1, 1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Py'] += [[[1, 1, 1], [3, 1, 1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Pz'] += [[[1, 1, 1], [3, 1, 1], [-1, -1, -1], [-1, -1, -1]]]
    params['Jet_Energy'] += [[[10, 10, 10], [12, 12, 12], [5, 5, 5], [10, 10, 10]]]
    params['Jet_Phi'] += [[[0, 0, 0], [0, 0, 0], [3, 3, 3], [1, 3, 3]]]
    params['Jet_PT'] += [[[4, 5, 4], [10, 10, 10], [11, 11, 11], [7, 7, 7]]]
    params['Jet_Rapidity'] += [[[1, 1, 1], [1, 1, 1], [-1, -1, -1], [10, 10, 10]]]
    params['Jet_Tags'] += [[[1, 12], [1], [4, 5], [3]]]
    params['Jet_Child1'] += [[[1, -1, -1], [4, -1, -1], [-1, 8, -1], [11, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0], [-1, 3, 3], [7, -1, 7], [-1, 9, 9]]]
    expected = sorted([np.sqrt(10**2 - 3), np.sqrt(5**2 - 3)])
    prep_params = {key: awkward.fromiter([awkward.fromiter(e) for e in v])for key, v in params.items()}
    # check this results in the predicted masses
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**prep_params)
        masses = MassPeaks.all_doubleTagged_jets(eventWise, jet_name, 2)
        tst.assert_allclose(sorted(masses), expected)

def test_link_tags_to_hard():
    # need TagCreators, TagIndex, Parents, Children, MCPID
    contents = {}
    # empty event
    for name in ["TagCreators", "TagIndex", "Parents", "Children", "MCPID"]:
        contents[name] = [[]]
    hard = [[]]
    expected_hard = [[]]
    expected_created = [[]]
    # one particle, not tagged
    contents["TagIndex"] += [[]]
    contents["TagCreators"] += [[]]
    contents["Parents"] += [[[]]]
    contents["Children"] += [[[]]]
    contents["MCPID"] += [[5]]
    hard += [[]]
    expected_hard += [[]]
    expected_created += [[]]
    # one particle, tagged
    contents["TagIndex"] += [[0]]
    contents["TagCreators"] += [[[]]]
    contents["Parents"] += [[[]]]
    contents["Children"] += [[[]]]
    contents["MCPID"] += [[5]]
    hard += [[5]]
    expected_hard += [[[0]]]
    expected_created += [[[[]]]]
    # two particles, one tagged
    contents["TagIndex"] += [[1]]
    contents["TagCreators"] += [[[0]]]
    contents["Parents"] += [[[], [0]]]
    contents["Children"] += [[[1], []]]
    contents["MCPID"] += [[10, 5]]
    hard += [[10, 1]]
    expected_hard += [[[0], []]]
    expected_created += [[[[1]], []]]
    # two particles, related but not hard
    contents["TagIndex"] += [[1]]
    contents["TagCreators"] += [[[0]]]
    contents["Parents"] += [[[], [0]]]
    contents["Children"] += [[[1], []]]
    contents["MCPID"] += [[1, 6]]
    hard += [[10, 5]]
    expected_hard += [[[], []]]
    expected_created += [[[], []]]
    # three particles, one hard creates two
    contents["TagIndex"] += [[1, 2]]
    contents["TagCreators"] += [[[0], [0]]]
    contents["Parents"] += [[[], [0], [0]]]
    contents["Children"] += [[[1, 2], [], []]]
    contents["MCPID"] += [[10, -5, -5]]
    hard += [[10, 6]]
    expected_hard += [[[0], []]]
    expected_created += [[[[1, 2]], []]]
    # three particles, two hard creates one
    contents["TagIndex"] += [[2]]
    contents["TagCreators"] += [[[0, 1]]]
    contents["Parents"] += [[[], [], [0, 1]]]
    contents["Children"] += [[[2], [2], []]]
    contents["MCPID"] += [[10, 5, -4]]
    hard += [[10, 5]]
    expected_hard += [[[0], [1]]]
    expected_created += [[[[2]], [[2]]]]
    # three particles, hard particle is up a chain
    contents["TagIndex"] += [[2]]
    contents["TagCreators"] += [[[1]]]
    contents["Parents"] += [[[], [0], [1], [2]]]
    contents["Children"] += [[[1], [2], [3], []]]
    contents["MCPID"] += [[10, 10, 5, -5]]
    hard += [[10]]
    expected_hard += [[[1]]]
    expected_created += [[[[2]]]]
    contents = {k: awkward.fromiter(v) for k, v in contents.items()}
    n_events = len(hard)
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**contents)
        for i in range(n_events):
            eventWise.selected_index = i
            found_hard, found_created = MassPeaks.link_tags_to_hard(eventWise,
                                                                    hard[i])
            for p, pid in enumerate(hard[i]):
                for h, c in zip(found_hard[p], found_created[p]):
                    assert h in expected_hard[i][p],\
                            f"{i}; Expected {expected_hard[i][p]}, found {h}"
                    position = expected_hard[i][p].index(h)
                    assert set(c) == set(expected_created[i][p][position]),\
                            f"{i}; Expected {expected_created[i][p][position]}, found {c}"
                        

def test_find_additional_decay_product():
    # need TagCreators, Children, MCPID
    contents = {}
    # empty event
    for name in ["TagCreators","Children", "MCPID"]:
        contents[name] = [[]]
    wanted = [1]
    expected = [[]]
    # one particle, not tagged
    contents["TagCreators"] += [[]]
    contents["Children"] += [[[]]]
    contents["MCPID"] += [[5]]
    wanted += [0]
    expected += [[]]
    # one particle, tagged
    contents["TagCreators"] += [[[]]]
    contents["Children"] += [[[]]]
    contents["MCPID"] += [[5]]
    wanted += [7]
    expected += [[[]]]
    # two particles, one tagged
    contents["TagCreators"] += [[[0]]]
    contents["Children"] += [[[1], []]]
    contents["MCPID"] += [[10, 5]]
    wanted += [4]
    expected += [[[]]]
    # three particles, one hard creates two, one tagged one wanted
    contents["TagCreators"] += [[[0]]]
    contents["Children"] += [[[1, 2], [], []]]
    contents["MCPID"] += [[10, -5, 7]]
    wanted = [7]
    expected += [[[2]]]
    # four particles, one hard creates three, one tagged two wanted
    contents["TagCreators"] += [[[0]]]
    contents["Children"] += [[[1, 2, 3], [], []]]
    contents["MCPID"] += [[10, -5, 7, 7]]
    wanted = [7]
    expected += [[[2, 3]]]
    contents = {k: awkward.fromiter(v) for k, v in contents.items()}
    n_events = len(wanted)
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**contents)
        for i in range(n_events):
            eventWise.selected_index = i
            additional = MassPeaks.find_additional_decay_product(eventWise, wanted[i])
            for add_idxs, exp_idxs in zip(additional, expected[i]):
                assert set(add_idxs) == set(exp_idxs[i])
        # doing it again should take the data from cache,
        # so the columns are not needed
        eventWise.remove("MCPID")
        for i in range(n_events):
            eventWise.selected_index = i
            additional = MassPeaks.find_additional_decay_product(eventWise, wanted[i])
            for add_idxs, exp_idxs in zip(additional, expected[i]):
                assert set(add_idxs) == set(exp_idxs[i])


def test_descendants_masses():
    # need TagCreators, TagIndex, Parents, Children, MCPID,
    # Px, Py, Px, Energy
    # JetInput_SourceIdx
    # also, Additional3
    contents = {}
    # empty event
    hard = [10, 6]
    # with jet inputs
    expected_tags_ji = {pid: [] for pid in hard}
    expected_mass_ji = {pid: [] for pid in hard}
    # with additional particles
    expected_tags_ad = {pid: [] for pid in hard}
    expected_mass_ad = {pid: [] for pid in hard}
    # with jet inputs and additional particles
    expected_tags_jiad  = {pid: [] for pid in hard}
    expected_mass_jiad  = {pid: [] for pid in hard}
    for name in ["TagCreators", "TagIndex", "Parents", "Children", "MCPID",
                 "Px", "Py", "Pz", "Energy", "Additional3",
                 "JetInputs_SourceIdx"]:
        contents[name] = [[]]
    for pid in hard:
        expected_tags_ji[pid] += [[]]
        expected_mass_ji[pid] += [[]]
        expected_tags_ad[pid] += [[]]
        expected_mass_ad[pid] += [[]]
        expected_tags_jiad[pid] += [[]]
        expected_mass_jiad[pid] += [[]]
    # four particles, one hard creates two tags, one additional
    contents["TagIndex"] += [[1, 2]]
    contents["TagCreators"] += [[[0], [0]]]
    contents["Parents"] += [[[], [0], [0], [0]]]
    contents["Children"] += [[[1, 2, 3], [], [], []]]
    contents["MCPID"] += [[10, -5, -5, 3]]
    contents["Additional3"] += [[[3], [3]]]
    # One tag is not in the jet inputs
    contents["JetInputs_SourceIdx"] += [[1]]
    # kinematics
    contents["Px"] += [[0., 1., 1., 1.]]
    contents["Py"] += [[0., 1., 1., 1.]]
    contents["Pz"] += [[0., 1., 1., 1.]]
    contents["Energy"] += [[0., 10., 10., 10.]]
    # one hard undetected
    expected_tags_ji[6] += [[]]
    expected_mass_ji[6] += [[]]
    expected_tags_ad[6] += [[]]
    expected_mass_ad[6] += [[]]
    expected_tags_jiad[6] += [[]]
    expected_mass_jiad[6] += [[]]
    # the tag will still be assocated with that hard pid, even if it is unseen
    expected_tags_ji[10] += [[{1, 2}]]
    expected_mass_ji[10] += [[np.sqrt(100 - 3)]]
    expected_tags_ad[10] += [[{1, 2}]]
    expected_mass_ad[10] += [[np.sqrt(30**2 - 3*3**2)]]
    expected_tags_jiad[10] += [[{1,2}]]
    expected_mass_jiad[10] += [[np.sqrt(20**2 - 3*2**2)]]
    # same again, but nothing is in the jet inputs
    contents["TagIndex"] += [[1, 2]]
    contents["TagCreators"] += [[[0], [0]]]
    contents["Parents"] += [[[], [0], [0], [0]]]
    contents["Children"] += [[[1, 2, 3], [], [], []]]
    contents["MCPID"] += [[10, -5, -5, 3]]
    contents["Additional3"] += [[[3], [3]]]
    # nothing in the jet inputs
    contents["JetInputs_SourceIdx"] += [[]]
    # kinematics
    contents["Px"] += [[0., 1., 1., 1.]]
    contents["Py"] += [[0., 1., 1., 1.]]
    contents["Pz"] += [[0., 1., 1., 1.]]
    contents["Energy"] += [[0., 10., 10., 10.]]
    # one hard undetected
    expected_tags_ji[6] += [[]]
    expected_mass_ji[6] += [[]]
    expected_tags_ad[6] += [[]]
    expected_mass_ad[6] += [[]]
    expected_tags_jiad[6] += [[]]
    expected_mass_jiad[6] += [[]]
    # the tag will still be assocated with that hard pid, even if it is unseen
    expected_tags_ji[10] += [[{1, 2}]]
    expected_mass_ji[10] += [[0.]]
    expected_tags_ad[10] += [[{1, 2}]]
    # still get mass from add
    expected_mass_ad[10] += [[np.sqrt(100 - 3)]]
    expected_tags_jiad[10] += [[{1, 2}]]
    expected_mass_jiad[10] += [[np.sqrt(100 - 3)]]
    contents = {k: awkward.fromiter(v) for k, v in contents.items()}
    n_events = len(hard)
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**contents)
        found_tags_ji, found_mass_ji = MassPeaks.descendants_masses(eventWise, hard,
                                                      additional_decay_pid=None,
                                                      use_jetInputs=True)
        for i in range(n_events):
            for pid in hard:
                for tags, mass in zip(found_tags_ji[pid][i],
                                      found_mass_ji[pid][i]):
                    tags = set(tags)
                    assert tags in expected_tags_ji[pid][i]
                    pos = expected_tags_ji[pid][i].index(tags)
                    err_message = f"Jet inputs, no additionals\n" + \
                            f"event = {i}, pid = {pid}, tags = {tags}\n" + \
                            f"expected_mass = {expected_mass_ji[pid][i][pos]}\n" + \
                            f"found mass = {mass}\n"
                    tst.assert_allclose(expected_mass_ji[pid][i][pos], mass,
                                        err_msg=err_message)
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**contents)
        found_tags_ad, found_mass_ad = MassPeaks.descendants_masses(eventWise, hard,
                                                      additional_decay_pid=3,
                                                      use_jetInputs=False)
        for i in range(n_events):
            for pid in hard:
                for tags, mass in zip(found_tags_ad[pid][i],
                                      found_mass_ad[pid][i]):
                    tags = set(tags)
                    assert tags in expected_tags_ad[pid][i]
                    pos = expected_tags_ad[pid][i].index(tags)
                    err_message = f"no Jet inputs, with additionals\n" + \
                            f"event = {i}, pid = {pid}, tags = {tags}\n" + \
                            f"expected_mass = {expected_mass_ad[pid][i][pos]}\n" + \
                            f"found mass = {mass}\n"
                    tst.assert_allclose(expected_mass_ad[pid][i][pos], mass,
                                        err_msg=err_message)
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.awkd"))
        eventWise.append(**contents)
        found_tags_jiad, found_mass_jiad = MassPeaks.descendants_masses(eventWise, hard,
                                                      additional_decay_pid=3,
                                                      use_jetInputs=True)
        for i in range(n_events):
            for pid in hard:
                for tags, mass in zip(found_tags_jiad[pid][i],
                                      found_mass_jiad[pid][i]):
                    tags = set(tags)
                    assert tags in expected_tags_jiad[pid][i]
                    pos = expected_tags_jiad[pid][i].index(tags)
                    err_message = f"Jet inputs, with additionals\n" + \
                            f"event = {i}, pid = {pid}, tags = {tags}\n" + \
                            f"expected_mass = {expected_mass_jiad[pid][i][pos]}\n" + \
                            f"found mass = {mass}\n"
                    tst.assert_allclose(expected_mass_jiad[pid][i][pos], mass,
                                        err_msg=err_message)
        
