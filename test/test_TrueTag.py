""" A module to test the TrueTag module """
import os
#from ipdb import set_trace as st
import jet_tools
import numpy as np
from jet_tools.spectraljet import Components, FormJets
from jet_tools import TrueTag, FormShower
import awkward as ak
from test.tools import TempTestDir
import numpy.testing as tst


def test_allocate():
    # try an empty event
    expected = np.array([]).reshape((0,0))
    closest = TrueTag.allocate(np.array([]),
                               np.array([]),
                               np.array([]),
                               np.array([]),
                               0.1)
    tst.assert_allclose(closest, expected)
    # try a regular event
    valid_jets = np.array([0, 1])
    expected = [0, 1]
    closest = TrueTag.allocate(np.array([0., np.pi]),
                               np.array([0., 2.]),
                               np.array([0., np.pi]),
                               np.array([0., 2.]),
                               0.1, valid_jets)
    tst.assert_allclose(closest, expected)
    # try an event where one tag gets cut off by the max angle
    valid_jets = None
    expected = [0, -1]
    closest = TrueTag.allocate(np.array([0., np.pi]),
                               np.array([0., 1.]),
                               np.array([0., np.pi]),
                               np.array([0., 2.]),
                               0.1, valid_jets)
    tst.assert_allclose(closest, expected)
    # try an event with th closest et declated invalid
    valid_jets = np.array([1])
    expected = [1, 1]
    closest = TrueTag.allocate(np.array([0., 1.]),
                               np.array([0., 1.]),
                               np.array([0., np.pi]),
                               np.array([0., 2.]),
                               6., valid_jets)
    tst.assert_allclose(closest, expected)


def test_tag_particle_indices():
    # will need an eventwise with Parents, Children, MCPID
    components = {}

    #                          0    1       2    3      4   5        6         7    8   9  10
    components["Children"] = [[[], [2, 3], [5], [6, 5], [], [],     [7, 8, 9], [], [], [], []]]
    components["Parents"] =  [[[], [],     [1], [1],    [], [2, 3], [3],       [6],[6],[6],[]]]
    components["MCPID"] =    [[1,  -5,     5101,10511,  5,  1,      -5,        -1, 7,  11, 12]]
    tag_pids = ['hadrons']
    hard_event_pids = [None]
    expected = [[1, 4, 6]]
    expected_creators = [[[], [], []]]
    #                          0    1       2    3      4   5        6         7    8   9  10
    components["Children"]+= [[[], [2, 3], [5], [6, 5], [], [],     [7, 8, 9], [], [], [], []]]
    components["Parents"] += [[[], [],     [1], [1],    [], [2, 3], [3],       [6],[6],[6],[]]]
    components["MCPID"] +=   [[1,  -6,     5101,10511,  5,  5,      -5,        -1, 7,  11, 12]]
    tag_pids.append([5])
    hard_event_pids.append([10511, 5101])
    expected.append([4, 5, 6])
    expected_creators.append([[], [2, 3], [3]])
    components = {k: ak.from_iter(v) for k, v in components.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**components)
        for i in range(2):
            eventWise.selected_event = i
            tag_idx, create_idx = TrueTag.tag_particle_indices(eventWise,
                                                               tag_pids=tag_pids[i],
                                                               hard_interaction_pids=hard_event_pids[i])
            for idx, create in zip(tag_idx, create_idx):
                assert idx in expected[i],\
                        f"Found {idx}, but tags should be {expected[i]}"
                pos = expected[i].index(idx)
                tst.assert_allclose(sorted(create), expected_creators[i][pos],
                                    err_msg=f"Tag {idx} should be created by "+
                                            f"{expected_creators[i][pos]} but " +
                                            f"{create} found")


def test_add_tags_particles():
    params = {}
    jet_name = "Jet"
    # event 0
    params['Jet_Label'] = [ak.from_iter([])]
    params['Jet_Parent'] = [ak.from_iter([])]
    params['Jet_Child1'] = [ak.from_iter([])]
    params['Jet_Phi'] = [ak.from_iter([])]
    params['Jet_Rapidity'] = [ak.from_iter([])]
    params['Jet_Energy'] = [ak.from_iter([])]
    params['Jet_PT'] = [ak.from_iter([])]
    params['Phi'] = [ak.from_iter([])]
    params['Rapidity'] = [ak.from_iter([])]
    params['Children'] = [ak.from_iter([])]
    params['Parents'] = [ak.from_iter([])]
    params['MCPID'] = [ak.from_iter([])]
    params['DetectableTag_Roots'] = [ak.from_iter([])]
    # event 1
    params['Jet_Label'] += [ak.from_iter([[0, 1, 2], [3, 4, 5]])]
    params['Jet_Parent'] += [ak.from_iter([[1, -1, 1], [1, -1, 1]])]
    params['Jet_Child1'] += [ak.from_iter([[-1, 0, -1], [-1, 0, -1]])]
    params['Jet_Phi'] += [ak.from_iter([[0., 1., 1.], [1., np.pi, 1.]])]
    params['Jet_Rapidity'] += [ak.from_iter([[0., 1., 1.], [1., 2., 1.]])]
    params['Jet_Energy'] += [ak.from_iter([[1., 1., 1.], [1., 1., 1.]])]
    params['Jet_PT'] += [ak.from_iter([[1., 5., 1.], [1., 5., 1.]])]
    params['Phi'] += [ak.from_iter([4., 0., -np.pi, -1., np.pi, 2.])]
    params['Rapidity'] += [ak.from_iter([0., 0., -2., 10., 2., 0.])]
    params['Children'] += [ak.from_iter([[], [2, 3], [5], [6, 5], [], [], [7, 8, 9], [], [], [], []])]
    #                                   0   1   2     3   4   5        6   7 
    params['Parents'] += [ak.from_iter([[], [], [1], [1], [], [2, 3], [3], [6],[6],[6],[]])]
    #                                 0   1  2  3   4  5   6   7  8
    params['MCPID'] += [ak.from_iter([4, -5, 5, 44, 2, 1, -5, -1, 7, 11, 12])]
    params['DetectableTag_Roots'] += [ak.from_iter([[2]])]
    params['X'] = [[], []]
    expected = [[], [1]]
    expected_creators = [np.array([]), np.array([[]])]
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        # try with append falst
        tag_angle = 8.
        hyperparameter_content, content =\
                TrueTag.add_tags(eventWise, jet_name, tag_angle,
                                 overwrite=True, append=False)
        assert hyperparameter_content[jet_name + "_TagAngle"] == tag_angle
        # as we didn't append the eventWise content should have stayed the same
        assert jet_name + "_Tags" not in eventWise.columns
        # the add tags method will call the add_tag_particles
        tag_angle = 10.
        TrueTag.add_tags(eventWise, jet_name, tag_angle, append=True)
        hyperparameter_content, content =\
                TrueTag.add_tags(eventWise, jet_name, tag_angle, overwrite=False, append=False)
        assert hyperparameter_content[jet_name + "_TagAngle"] == tag_angle
        # check the tagged jets
        eventWise.selected_event = 0
        tst.assert_allclose(eventWise.Jet_Tags.tolist(), [])
        # in event2 the only tag is particle 2
        # particle 2 has phi=-pi rap=-2 
        # this is closest to the first jet at 0. 0.
        eventWise.selected_event = 1
        assert len(ak.flatten(eventWise.Jet_Tags)) == 1
        assert eventWise.Jet_Tags[0][0] == 2
        assert content[jet_name + "_Tags"][1][0][0] == 2
        # add tag particles  ~ colud be a sperate test really....
        TrueTag.add_tag_particles(eventWise)
        # check the tag particles
        eventWise.selected_event = 0
        tst.assert_allclose(eventWise.TagIndex, expected[0])
        tst.assert_allclose(ak.flatten(eventWise.TagCreators),
                            expected_creators[0].flatten())
        eventWise.selected_event = 1
        tst.assert_allclose(eventWise.TagIndex, expected[1])
        tst.assert_allclose(ak.flatten(eventWise.TagCreators),
                            ak.flatten(expected_creators[1]))


def test_percent_pos():
    # try with an empty events
    found = TrueTag.percent_pos([], [], [])
    assert len(found) == 0
    # try with one positive and then one negative
    found = TrueTag.percent_pos([0], np.array([-1]), [0])
    tst.assert_allclose(found, [1])
    found = TrueTag.percent_pos([0], np.array([-1]), [], np.array([1]))
    tst.assert_allclose(found, [0])
    # test a weigted combination
    found = TrueTag.percent_pos([1, 0, 2], np.array([0, -1, 0]), [1], np.array([0.5, 1., 1.]))
    tst.assert_allclose(found, [1, 0.5/1.5, 0])
    # test generating the weights
    found = TrueTag.percent_pos([1, 0, 2], np.array([0, -1, 0]), [1])
    tst.assert_allclose(found, [1, 0.5, 0])


def test_get_root_rest_energies():
    # an empty event should return empty
    energy = ak.from_iter([])
    px = ak.from_iter([])
    py = ak.from_iter([])
    pz = ak.from_iter([])
    root_idxs = ak.from_iter([])
    #found = TrueTag.get_root_rest_energies(root_idxs, energy, px, py, pz)
    #assert len(found) == 0
    # and one trial event
    energy = ak.from_iter([[10., 10., 20.], [10., 10., 11.]])
    px = ak.from_iter([[1., 1., 2.], [1., 1., 1.]])
    py = ak.from_iter([[1., 2., 2.], [1., -1., 1.]])
    pz = ak.from_iter([[1., -1., 2.], [1., -1., 1.]])
    root_idxs = ak.from_iter([[2], [1]])
    #masses2 = ak.from_iter([[97, 94, 388], [97, 97, 118]])
    expected = ak.from_iter([np.sqrt([97 + 3, 94 + 10, 388]),
                                 np.sqrt([97 + 8, 97, 118 + 8])])
    found = TrueTag.get_root_rest_energies(root_idxs, energy, px, py, pz)
    tst.assert_allclose(found.tolist(), expected.tolist())

# add testing the taggging itself TODO
def test_add_inheritance():
    params = {}
    jet_name = "Jet"
    # event 0
    params['Jet_Label'] = [ak.from_iter([])]
    params['Jet_Parent'] = [ak.from_iter([])]
    params['Jet_Energy'] = [ak.from_iter([])]
    params['Jet_Px'] = [ak.from_iter([])]
    params['Jet_Py'] = [ak.from_iter([])]
    params['Jet_Pz'] = [ak.from_iter([])]
    params['Children'] = [ak.from_iter([])]
    params['Parents'] = [ak.from_iter([])]
    params['MCPID'] = [ak.from_iter([])]
    params['PT'] = [ak.from_iter([])]
    params['JetInputs_SourceIdx'] = [ak.from_iter([])]
    params['TagIndex'] = [ak.from_iter([])]
    # event 1
    params['JetInputs_SourceIdx'] += [ak.from_iter(np.arange(11))]
    params['Jet_Label'] += [ak.from_iter([[0, 101, 2], [102, 4, 5]])]
    params['Jet_Parent'] += [ak.from_iter([[101, -1, 101], [-1, 102, 102]])]
    params['Jet_Energy'] += [ak.from_iter([[30., 10., 20.], [70., 20., 10.]])]
    params['Jet_Px'] += [ak.from_iter([[3., 0., 2.], [1., 2., -1.]])]
    params['Jet_Py'] += [ak.from_iter([[3., 0., 2.], [2., 2., 1.]])]
    params['Jet_Pz'] += [ak.from_iter([[3., 0., 2.], [0., 2., 2.]])]
    # invarient_mass                      873  100  388   4859, 388, 94
    # shifted energy                       30   10   20   70 sqrt(393) sqrt(103)
    params['Children'] += [ak.from_iter([[], [3], [],  [5], [], [],  [2, 7, 8, 9], [], [], [], []])]
    params['Parents'] +=  [ak.from_iter([[], [],  [6], [1], [], [3], [],           [6],[6],[6],[]])]
    params['PT'] +=       [ak.from_iter([3,  1,   2,   1,   2,  1,    3,           1,  2,   1, 2])]
    params['MCPID'] +=    [ak.from_iter([4, -5,   5,   3,   2,  1,   -5,          -1,  7,  11, 12])]
    params['TagIndex'] += [ak.from_iter([1, 6])]
     
    # the positivity will be                 0   1    0    1    0   1       0          0   0    0   0 
    #                                        0   0    1    0    0   0       0          0   0    0   0 
    #                                        0   0    0    0    0   0       0          0   0    0   0 
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        FormShower.append_b_idxs(eventWise)
        TrueTag.add_inheritance(eventWise, jet_name)
        # the first event is empty
        eventWise.selected_event = 0
        assert len(eventWise.Jet_Inheritance) == 0
        assert len(eventWise.Jet_ITags) == 0
        # the second event has two jets
        eventWise.selected_event = 1
        expected0 = [[0, 0, 0], [np.sqrt(103)/(np.sqrt(393) + np.sqrt(103)), 0, 1]]
        expected1 = [[0, 2/5, 1], [0, 0, 0]]
        tst.assert_allclose(eventWise.Jet_Inheritance.tolist()[0], expected0)
        tst.assert_allclose(eventWise.Jet_Inheritance.tolist()[1], expected1)
        expected_tags = [[1], [6]]


def test_add_mass_share():
    params = {}
    jet_name = "Jet"
    # event 0
    params['Jet_Label'] = [ak.from_iter([])]
    params['Energy'] = [ak.from_iter([])]
    params['Px'] = [ak.from_iter([])]
    params['Py'] = [ak.from_iter([])]
    params['Pz'] = [ak.from_iter([])]
    params['Children'] = [ak.from_iter([])]
    params['Parents'] = [ak.from_iter([])]
    params['MCPID'] = [ak.from_iter([])]
    params['JetInputs_SourceIdx'] = [ak.from_iter([])]
    params['TagIndex'] = [ak.from_iter([])]
    # event 1
    params['JetInputs_SourceIdx'] += [ak.from_iter(np.arange(6))]
    params['Jet_Label'] += [ak.from_iter([[0, 101, 2], [102, 4, 5]])]
    params['Energy'] += [ak.from_iter([30., 10., 20., 70., 20., 10., 45., 56., 40., 25.])]
    params['Px'] += [ak.from_iter([3., 0., 2., 1., 2., -1., 0., 3., -1., 0.])]
    params['Py'] += [ak.from_iter([3., 0., 2., 2., 2., 1., -1., -3., 0., -1.])]
    params['Pz'] += [ak.from_iter([3., 0., 2., 0., 2., 2., -5., -2., 1., 0.])]
    # invarient_mass                      873  100  388   4859, 388, 94
    # shifted energy                       30   10   20   70 sqrt(393) sqrt(103)
    #                                        0   1    2    3    4   5    6             7   8   9   10
    params['Children'] += [ak.from_iter([[], [3], [],  [5], [], [],  [2, 7, 8, 9], [], [], [], []])]
    params['Parents'] +=  [ak.from_iter([[], [],  [6], [1], [], [3], [],           [6],[6],[6],[]])]
    params['MCPID'] +=    [ak.from_iter([4, -5,   5,   3,   2,  1,   -5,          -1,  7,  11, 12])]
    params['TagIndex'] += [ak.from_iter([1, 6])]
     
    # the positivity will be                 0   1    0    1    0   1       0          0   0    0   0 
    #                                        0   0    1    0    0   0       0          0   0    0   0 
    # in jet 1  are decendents 2 from tag 1
    # in jet 2 are decendents 5 from tag 0
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        FormShower.append_b_idxs(eventWise)
        TrueTag.add_mass_share(eventWise, jet_name)
        # the first event is empty
        eventWise.selected_event = 0
        assert len(eventWise.Jet_TagMass) == 0
        assert len(eventWise.Jet_MTags) == 0
        # the second event has two jets
        eventWise.selected_event = 1
        expected = [[0., np.sqrt(388.)], [np.sqrt(94.), 0.]]
        expected_tags = [[6], [1]]
        tst.assert_allclose(eventWise.Jet_TagMass.tolist(), expected)
        tst.assert_allclose(eventWise.Jet_MTags.tolist(), expected_tags)


def test_add_detectable_fourvector():
    # will need the TagIndex, Px, Py, Pz, Energy, JetInputs_SourceIdx, Child, Parent 
    # empty event should do nothing
    params = {}
    params["Children"] = [ak.from_iter([])]
    params["Parents"] = [ak.from_iter([])]
    params["Energy"] = [ak.from_iter([])]
    params["Px"] = [ak.from_iter([])]
    params["Py"] = [ak.from_iter([])]
    params["Pz"] = [ak.from_iter([])]
    params["TagIndex"] = [ak.from_iter([])]
    params["JetInputs_SourceIdx"] = [ak.from_iter([])]
    # idx       0   1       2    3       4   5       6          7   8   9   10
    # dtectable                          x   v                  v   v   v
    children = [[], [2, 3], [5], [6, 5], [], [],     [7, 8, 9], [], [], [], []]
    parents =  [[], [],     [1], [1],    [], [2, 3], [3],       [6],[6],[6],[]]
    energy  =  [0, 11,      9,  11,     10, 23,      1,         2,  0,  5,  0 ]
    px      =  [4,  2,     30,   0,      1,  0,      1,         0,  0, -4,  0 ]
    py      =  [0,  0,      2,   6,      0,  4,      1,         0,  0,  0,  0 ]
    pz      =  [0,  1,      0,   0,      0,  2,      0,         1,  0,  1,  0 ]
    bquark =   [2, 3, 4, 10]
    source = [0, 4, 5, 8, 9]
    expected_roots = [{2,3}, {4}]
    expected_leaves = [{5, 8, 9}, {4}]
    expected_px = [-4, 1]
    expected_py = [4, 0]
    expected_pz = [3, 0]
    expected_energy = [28, 10]
    params["Children"] += [ak.from_iter(children)]
    params["Parents"] += [ak.from_iter(parents)]
    params["Energy"] += [ak.from_iter(energy)]
    params["Px"] += [ak.from_iter(px)]
    params["Py"] += [ak.from_iter(py)]
    params["Pz"] += [ak.from_iter(pz)]
    params["TagIndex"] += [ak.from_iter(bquark)]
    params["JetInputs_SourceIdx"] += [ak.from_iter(source)]
    params = {k: ak.from_iter(v) for k, v in params.items()}
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        columns_before = [x for x in eventWise.columns]
        TrueTag.add_detectable_fourvector(eventWise)
        columns_after = [x for x in eventWise.columns]
        # the first event should contain nothing
        eventWise.selected_event = 0
        try:
            roots = eventWise.DetectableTag_Roots
        except Exception as e:
            message = f"Error; {e}\ncolumns_before={columns_before}\ncolumns_after={columns_after}"
            raise Exception(message)
        
        assert len(roots) == 0
        energy = eventWise.DetectableTag_Energy
        assert len(energy) == 0
        # the second event should contain the predicted values
        eventWise.selected_event = 1
        roots = [set(r) for r in eventWise.DetectableTag_Roots]
        assert len(roots) == len(expected_roots)
        # this will thro an error if anythign is missing
        order = [roots.index(r) for r in expected_roots]
        for e, f in enumerate(order):
            assert expected_leaves[e] == set(eventWise.DetectableTag_Leaves[f])
        tst.assert_allclose(expected_energy, eventWise.DetectableTag_Energy[order])
        tst.assert_allclose(expected_px, eventWise.DetectableTag_Px[order])
        tst.assert_allclose(expected_py, eventWise.DetectableTag_Py[order])
        tst.assert_allclose(expected_pz, eventWise.DetectableTag_Pz[order])


def test_tags_to_quarks():
    params = {}
    params['Phi'] = [ak.from_iter([])]
    params['Rapidity'] = [ak.from_iter([])]
    params['Children'] = [ak.from_iter([])]
    params['Parents'] = [ak.from_iter([])]
    params['MCPID'] = [ak.from_iter([])]
    # event 1
    params['Phi'] +=      [ak.from_iter([4., 0., -np.pi, -1.,  np.pi, 2., 1., 1., 1., 1., 1.])]
    params['Rapidity'] += [ak.from_iter([0., 0., -2.,     10., 2.,    0., 1., 1., 1., 1., 1.])]
    params['Children'] += [ak.from_iter([[], [3], [7],  [5], [],  [4],  [2, 7, 8, 9], [],    [], [], [4]])]
    params['Parents'] +=  [ak.from_iter([[], [],  [6],  [1], [5, 10], [3], [],           [2, 6],[6],[6],[]])]
    params['MCPID'] +=    [ak.from_iter([4, -5,   5,    3,   2,  1,  -5,           -1,     7,  11, 5])]
    # the positivity will be                 0   1       1    1       0   1       1          1   1    1   0 
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        eventWise.selected_event = 0
        found = TrueTag.tags_to_quarks(eventWise, [])
        assert len(found) == 0
        eventWise.selected_event = 1
        # the tag from 3 has only one b parent, number 1 with -5
        # the tag from 4 has b parents in 1 and 10, however 10 is closer than 1
        # the tag from 7 has b parents in 2 and 6, however 6 has other b quark children
        found = TrueTag.tags_to_quarks(eventWise, [3, 4, 7])
        tst.assert_allclose(found, [1, 10, 2])


