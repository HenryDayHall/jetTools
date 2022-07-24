""" test module for RemovePileup"""
import unittest.mock
import numpy as np
import numpy.testing as tst
import awkward as ak
from jet_tools.spectraljet import Components
from jet_tools import RemovePileup
import os
from test.tools import generic_equality_comp, TempTestDir, data_dir


def test_get_vertex_z():
    with TempTestDir("tst") as dir_name:
        # make a simple base with just one event
        content = {}
        content["Parents"] = [[[], [0]]]
        content["Children"] = [[[1], []]]
        content["Start_vertex_barcode"] = [[-1, 0]]
        content["Vertex_barcode"] = [[-1]]
        content["Z"] = [[0.]]
        content["Event_n"] = [0]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        simple.selected_event = 0

        # requesting no vertices shoudl return nothing
        returns = RemovePileup.get_vertex_z(simple, [])
        assert len(returns) == 0
        # both particle have the same vertex
        returns = RemovePileup.get_vertex_z(simple, [0, 1])
        tst.assert_allclose(returns, [0, 0])

        # simple loop
        content["Parents"] += [[[], [0], [0], [1, 2]]]
        content["Children"] += [[[1, 2], [3], [3], []]]
        content["Start_vertex_barcode"] += [[-1, -2, -3, -4]]
        content["Vertex_barcode"] += [[-3, -2, -1, -4]]
        content["Z"] += [[0., 10., 20., 30.]]
        content["Event_n"] += [1]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        simple.selected_event = 1

        # both particle have the same vertex
        returns = RemovePileup.get_vertex_z(simple, [0, 3])
        tst.assert_allclose(returns, [20., 20.])
        
        # two roots
        content["Parents"] += [[[], [0], [], [2, 0]]]
        content["Children"] += [[[1, 3], [], [3], []]]
        content["Start_vertex_barcode"] += [[-1, -2, -3, -4]]
        content["Vertex_barcode"] += [[-3, -2, -1, -4]]
        content["Z"] += [[0., 10., 20., 30.]]
        content["Event_n"] += [2]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        simple.selected_event = 2

        # both particle have the same vertex
        returns = RemovePileup.get_vertex_z(simple, [1, 3])
        tst.assert_allclose(returns, [20., 10.])


def test_charged_pileup_mask():
    mcpids = np.array([1, 23, 11,  12])
    returned = RemovePileup.charged_indices(mcpids)
    tst.assert_allclose(returned, np.array([0, 2]))


def test_filter_pileup():
    with TempTestDir("tst") as dir_name:
        # make a simple base with just one event
        content = {}
        content["Parents"] = [[[], [0]]]
        content["Children"] = [[[1], []]]
        content["Start_vertex_barcode"] = [[-1, 0]]
        content["Vertex_barcode"] = [[-1]]
        content["Z"] = [[0.]]
        content["MCPID"] = [[1, 3]]
        content["Event_n"] = [0]
        content["Parents"] += [[[], [0], [0], [1, 2]]]
        content["Children"] += [[[1,2], [3], [3], []]]
        content["Start_vertex_barcode"] += [[-1, -2, -3, -4]]
        content["Vertex_barcode"] += [[-3, -2, -1, -4]]
        content["Z"] += [[0., 10., 20., 30.]]
        content["MCPID"] += [[1, 23, 12, 11]]
        content["Event_n"] += [1]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)

        # an empty filter should always come back empty
        simple.selected_event = 0
        returns = RemovePileup.filter_pileup(simple, [])
        assert len(returns) == 0
        simple.selected_event = 1
        returns = RemovePileup.filter_pileup(simple, [])
        assert len(returns) == 0

        # otherwise it shoudl select indices that meet requirements
        simple.selected_event = 0
        returns = RemovePileup.filter_pileup(simple, [0, 1])
        tst.assert_allclose(returns, [0, 1])
        simple.selected_event = 1
        returns = RemovePileup.filter_pileup(simple, [1, 2, 3])
        tst.assert_allclose(returns, [1, 2])
        returns = RemovePileup.filter_pileup(simple, [1, 2, 3],
                                             vertex_resolution_mm=100)
        tst.assert_allclose(returns, [1, 2, 3])


def test_softdrop_from_tree():
    """ Create a mask that shows the particles that would be retained
    by softdrop for a given tree.

    Parameters
    ----------
    label : array of int (n,)
        labels identifying the particles in the tree
    parent : array of int (n,)
        label of the parent of each particles in the tree
        -1 for the the root
    pt : array of float (n,)
        pt of each particles in the tree
    z_cut : float
        algorithm parameter, larger values lead to more cutting
    beta : float (optional)
        algorithm parameter, larger values mean more distance dependance
        If equal to 0 the algorithm becomes modified mass drop
        (Default = 0)
    r0 : float (optional)
        algorithm parameter, should be equal to jet radius
        only needed if beta != 0
    distance : array of float (n,) (optional)
        join distance of the children of each particle in the tree
        only needed if beta != 0

    Returns
    -------
    retain_mask : array of bool (n,)
        the entries that pass the softdrop
    """
    # shouldn't choke on an empty list
    label = np.ones(0)
    parent = np.ones(0)
    pt = np.ones(0)
    z_cut = 0
    out = RemovePileup.softdrop_from_tree(label, parent, pt, z_cut)
    assert len(out) == 0
    # one particle should always pass
    label = np.ones(1)
    parent = -np.ones(1)
    pt = np.ones(1)
    z_cut = 10
    out = RemovePileup.softdrop_from_tree(label, parent, pt, z_cut)
    assert np.all(out)
    # make a more complex event
    label =  np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
    parent = np.array([2, 4, 2,-1, 4, 7,-1, 7,-1])
    pt =     np.array([1, 2, 2, 3, 3, 10, 3, 0, 1])
    # if z_cut is 0.35 this should cut some things
    z_cut = 0.35    #       1     2     3     4     5     6    7      8      9
    expected = np.array([False, True, True, True, True, True, True, False, True])
    out = RemovePileup.softdrop_from_tree(label, parent, pt, z_cut)
    assert np.all(out == expected)
    # if z_cut is 0.5 this should cut more things
    z_cut = 0.5    #       1     2     3     4     5     6    7      8      9
    expected = np.array([False, False, False, True, True, True, True, False, True])
    out = RemovePileup.softdrop_from_tree(label, parent, pt, z_cut)
    assert np.all(out == expected)
    # now add distances and beta
    beta = 2.
    r0 = 3.
    distance = np.array([0., 2., 0., 6., 0., 0., 0.1, 0., 0.])
    z_cut = 0.4    #       1     2     3     4     5     6    7      8      9
    expected = np.array([False, False, False, True, True, True, True, False, True])
    out = RemovePileup.softdrop_from_tree(label, parent, pt, z_cut, beta, r0, distance)
    assert np.all(out == expected)
    # having negative z cut should always make everything pass
    z_cut = -0.1    #       1     2     3     4     5     6    7      8      9
    out = RemovePileup.softdrop_from_tree(label, parent, pt, z_cut, beta, r0, distance)
    assert np.all(out)


def test_add_softdrop_mask():
    # the existing model is simple to test
    params = {}
    # event 0, empty
    params['Jet_Label'] = [[]]
    params['Jet_PT'] = [[]]
    params['Jet_JoinDistance'] = [[]]
    params['Jet_Child1'] = [[]]
    params['Jet_Parent'] = [[]]
    # event 1
    params['Jet_Label'] += [[[0, 1, 2]]]
    params['Jet_PT'] += [[[60, 10, 40]]]
    params['Jet_JoinDistance'] += [[[60, 10, 40]]]
    params['Jet_Child1'] += [[[1, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0]]]
    params = {name: ak.from_iter(params[name]) for name in params}
    with TempTestDir("tst") as dir_name:
        # try a normal mask
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        eventWise.append_hyperparameters(Jet_DeltaR=0.5)

        input_z_cut = 5.
        input_beta = 3.
        def fake_softdrop_existing(label, parent, pt, z_cut, beta, r0, distance):
            tst.assert_allclose(label, params["Jet_Label"][1, 0])
            tst.assert_allclose(parent, params["Jet_Parent"][1, 0])
            tst.assert_allclose(pt, params["Jet_PT"][1, 0])
            tst.assert_allclose(beta, input_beta)
            tst.assert_allclose(input_z_cut, z_cut)
            tst.assert_allclose(r0, eventWise.Jet_DeltaR)
            tst.assert_allclose(distance, params["Jet_JoinDistance"][1, 0])
            return np.ones(1, dtype=bool)
        with unittest.mock.patch('jet_tools.RemovePileup.softdrop_from_tree',
                                 new=fake_softdrop_existing):
            RemovePileup.add_softdrop_mask(eventWise, "Jet",
                                           input_z_cut, input_beta)
        tst.assert_allclose(eventWise.Jet_PSEx5p0Beta3p0R0p5ZCut, input_z_cut)
        tst.assert_allclose(eventWise.Jet_PSEx5p0Beta3p0R0p5Beta, input_beta)
        tst.assert_allclose(eventWise.Jet_PSEx5p0Beta3p0R0p5R0, eventWise.Jet_DeltaR)
        assert len(eventWise.Jet_PSEx5p0Beta3p0R0p5Mask) == 2
        assert len(eventWise.Jet_PSEx5p0Beta3p0R0p5Mask[1]) == 1
        assert len(eventWise.Jet_PSEx5p0Beta3p0R0p5Mask[1, 0]) == 1

        # try with beta=0
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        eventWise.append_hyperparameters(Jet_DeltaR=0.5)

        input_z_cut = 5.
        input_beta = 0.
        def fake_softdrop_existing(label, parent, pt, z_cut, beta, r0, distance):
            tst.assert_allclose(label, params["Jet_Label"][1, 0])
            tst.assert_allclose(parent, params["Jet_Parent"][1, 0])
            tst.assert_allclose(pt, params["Jet_PT"][1, 0])
            tst.assert_allclose(beta, input_beta)
            tst.assert_allclose(input_z_cut, z_cut)
            assert distance is None
            return np.ones(1, dtype=bool)
        with unittest.mock.patch('jet_tools.RemovePileup.softdrop_from_tree',
                                 new=fake_softdrop_existing):
            RemovePileup.add_softdrop_mask(eventWise, "Jet",
                                           input_z_cut, input_beta)
        tst.assert_allclose(eventWise.Jet_PSEx5p0ZCut, input_z_cut)
        tst.assert_allclose(eventWise.Jet_PSEx5p0Beta, input_beta)
        assert len(eventWise.Jet_PSEx5p0Mask) == 2
        assert len(eventWise.Jet_PSEx5p0Mask[1]) == 1
        assert len(eventWise.Jet_PSEx5p0Mask[1, 0]) == 1

    # testing with ca clustring will be more complex, as it requires almost all
    # jet parameters to be present
    # we can cheat a bit using add_all to get rapidity phi and pt
    params = {}
    # event 0, empty
    params['Jet_Label'] = [[]]
    params['Jet_Energy'] = [[]]
    params['Jet_Px'] = [[]]
    params['Jet_Py'] = [[]]
    params['Jet_Pz'] = [[]]
    params['Jet_Child1'] = [[]]
    params['Jet_Parent'] = [[]]
    # event 1
    params['Jet_Label'] += [[[0, 1, 2]]]
    params['Jet_Energy'] += [[[60., 10., 40.]]]
    params['Jet_Px'] += [[[6., 1., 4.]]]
    params['Jet_Py'] += [[[6., 1., 4.]]]
    params['Jet_Pz'] += [[[6., 1., 4.]]]
    params['Jet_Child1'] += [[[1, -1, -1]]]
    params['Jet_Parent'] += [[[-1, 0, 0]]]
    params = {name: ak.from_iter(params[name]) for name in params}
    with TempTestDir("tst") as dir_name:
        # try a normal mask
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**params)
        Components.add_all(eventWise, "Jet_")
        eventWise.append_hyperparameters(Jet_DeltaR=0.5)

        input_z_cut = 5.
        input_beta = 3.
        def fake_softdrop_existing(label, parent, pt, z_cut, beta, r0, distance):
            assert np.sum(label != -1) == 3
            # the leaves should make it into the label
            assert 1 in label
            assert 2 in label
            assert len(label) == len(parent)
            assert len(label) == len(pt)
            assert len(label) == len(distance)
            tst.assert_allclose(beta, input_beta)
            tst.assert_allclose(input_z_cut, z_cut)
            tst.assert_allclose(r0, eventWise.Jet_DeltaR)
            return np.ones(1, dtype=bool)
        with unittest.mock.patch('jet_tools.RemovePileup.softdrop_from_tree',
                                 new=fake_softdrop_existing):
            RemovePileup.add_softdrop_mask(eventWise, "Jet",
                                           input_z_cut, input_beta,
                                           existing=False)
        tst.assert_allclose(eventWise.Jet_PSCA5p0Beta3p0R0p5ZCut, input_z_cut)
        tst.assert_allclose(eventWise.Jet_PSCA5p0Beta3p0R0p5Beta, input_beta)
        tst.assert_allclose(eventWise.Jet_PSCA5p0Beta3p0R0p5R0, eventWise.Jet_DeltaR)
        assert len(eventWise.Jet_PSCA5p0Beta3p0R0p5Mask) == 2
        assert len(eventWise.Jet_PSCA5p0Beta3p0R0p5Mask[1]) == 1
        assert len(eventWise.Jet_PSCA5p0Beta3p0R0p5Mask[1, 0]) == 3

