from jet_tools.spectraljet import Components
from jet_tools import AddPileup
import numpy.testing as tst
import jet_tools
import numpy as np
from test.tools import generic_equality_comp, TempTestDir, data_dir
import awkward as ak
import os


def test_combine():
    with TempTestDir("tst") as dir_name:
        empty_path = os.path.join(dir_name, "empty.parquet")
        # an empty eventWise
        empty = Components.EventWise(empty_path)
        # putting in an empty eventwise should have no effect
        returns = AddPileup.combine(empty, empty, [])
        assert len(returns.columns) == 0
        assert len(returns.hyperparameter_columns) == 0
        
        # if the base ew has hyper params they should be held
        hypers = {"Dog": "woof"}
        hypers_path = os.path.join(dir_name, "hypers.parquet")
        # an hypers eventWise
        hyper_ew = Components.EventWise(hypers_path)
        hyper_ew.append_hyperparameters(**hypers)
        returns = AddPileup.combine(hyper_ew, empty, [])
        assert len(returns.columns) == 0
        assert len(returns.hyperparameter_columns) == 1
        assert returns.Dog == "woof"
        
        # alternativly, hyperparameters in the pileup don't get kept
        returns = AddPileup.combine(empty, hyper_ew, [])
        assert len(returns.columns) == 0
        assert len(returns.hyperparameter_columns) == 0
        
        # make a simple base with just one event
        content = {}
        content["Parents"] = [[[], [0]]]
        content["Children"] = [[[1], []]]
        content["Particle_barcode"] = [[1, 2]]
        content["Start_vertex_barcode"] = [[0, -1]]
        content["End_vertex_barcode"] = [[-1, 0]]
        content["Vertex_barcode"] = [[-1]]
        content["Px"] = [[0., 3.]]
        content["Z"] = [[0.]]
        content["MCPID"] = [[1, 2]]
        content["Event_n"] = [0]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        # putting it in with an empty pileup shoudl result in no change
        returns = AddPileup.combine(simple, empty, [[]])
        assert len(returns.Px) == 1
        for col in returns.columns:
            if col == "Is_pileup":
                continue
            found = getattr(returns, col)
            assert np.all(found == ak.from_iter(content[col]))
        assert not np.any(returns.Is_pileup[0])

        # simplist addition
        returns = AddPileup.combine(simple, simple, [[0]])
        returns.selected_event = 0
        parents = ak.from_iter([[], [0], [], [2]])
        assert np.all(returns.Parents == parents)
        children = ak.from_iter([[1], [], [3], []])
        assert np.all(returns.Children == children)
        particle_barcode = ak.from_iter([1, 2, 3, 4])
        assert np.all(returns.Particle_barcode == particle_barcode)
        start_vertex_barcode = ak.from_iter([0, -1, 0, -2])
        assert np.all(returns.Start_vertex_barcode == start_vertex_barcode)
        end_vertex_barcode = ak.from_iter([-1, 0, -2, 0])
        assert np.all(returns.End_vertex_barcode == end_vertex_barcode)
        vertex_barcode = ak.from_iter([-1, -2])
        assert np.all(returns.Vertex_barcode == vertex_barcode)
        px = ak.from_iter([0., 3., 0., 3.])
        assert np.all(returns.Px == px)
        MCPID = ak.from_iter([1, 2, 1, 2])
        assert np.all(returns.MCPID == MCPID)
        assert returns.Event_n == 0
        assert np.all(returns.Is_pileup ==
                      np.array([False, False, True, True]))

        # now make a more complex, 2 event pileup data
        content["Parents"] += [[[], [0], [1]]]
        content["Children"] += [[[1], [2], []]]
        content["Particle_barcode"] += [[2, 1, 3]]
        content["Start_vertex_barcode"] += [[0, -1, -2]]
        content["End_vertex_barcode"] += [[-1, -2, 0]]
        content["Vertex_barcode"] += [[-1, -2]]
        content["Px"] += [[2., 5., 6.]]
        content["Z"] += [[2., 5.]]
        content["MCPID"] += [[9, 8, 10]]
        content["Event_n"] += [1]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        complex_path = os.path.join(dir_name, "complex.parquet")
        comple = Components.EventWise(complex_path)
        comple.append(**ak_content)

        # check we can add it in a non trivial pattern
        returns = AddPileup.combine(comple, comple, [[], [1, 0]])
        # the first event should be unchanged
        returns.selected_event = 0
        for col in returns.columns:
            found = getattr(returns, col)
            if col == "Is_pileup":
                continue
            if col == "Event_n":
                assert found == content[col][0]
            else:
                assert np.all(found == ak.from_iter(content[col][0]))
        assert not np.any(returns.Is_pileup)
        # the second event shoudl have additions
        returns.selected_event = 1
        parents = ak.from_iter([[], [0], [1], [], [3], [4], [], [6]])
        assert np.all(returns.Parents == parents)
        children = ak.from_iter([[1], [2], [], [4], [5], [], [7], []])
        assert np.all(returns.Children == children)
        particle_barcode = ak.from_iter([2, 1, 3, 5, 4, 6, 7, 8])
        assert np.all(returns.Particle_barcode == particle_barcode)
        start_vertex_barcode = ak.from_iter([0, -1, -2,  0, -3, -4, 0, -5])
        assert np.all(returns.Start_vertex_barcode == start_vertex_barcode)
        end_vertex_barcode = ak.from_iter([-1, -2, 0, -3, -4, 0, -5, 0])
        assert np.all(returns.End_vertex_barcode == end_vertex_barcode)
        vertex_barcode = ak.from_iter([-1, -2, -3, -4, -5])
        assert np.all(returns.Vertex_barcode == vertex_barcode)
        px = ak.from_iter([2., 5., 6., 2., 5., 6., 0., 3])
        assert np.all(returns.Px == px)
        MCPID = ak.from_iter([9, 8, 10, 9, 8, 10, 1, 2])
        assert np.all(returns.MCPID == MCPID)
        assert returns.Event_n == 1
        assert np.all(returns.Is_pileup ==
                      np.array([False, False, False,
                                True, True, True,
                                True, True]))


def test_shifted_data():
    # check the shifted_data function on it's own
    # shouldn't choke on an empty list
    returns = AddPileup.displace_vertices(np.array([]), 0.)
    assert len(returns) == 0
    # shouldn't change anything with 0 shift
    returns = AddPileup.displace_vertices(np.ones(3), 0.)
    tst.assert_allclose(returns, np.ones(3))
    # nothing shoudl eb changed more than the shift
    max_z_shift = 0.2
    returns = AddPileup.displace_vertices(np.ones(3), max_z_shift)
    assert np.all(abs(returns - np.ones(3)) < max_z_shift)

    with TempTestDir("tst") as dir_name:
        # make a simple base with just one event
        content = {}
        content["Parents"] = [[[], [0]]]
        content["Children"] = [[[1], []]]
        content["Particle_barcode"] = [[1, 2]]
        content["Start_vertex_barcode"] = [[0, -1]]
        content["End_vertex_barcode"] = [[-1, 0]]
        content["Vertex_barcode"] = [[-1, -2]]
        content["Z"] = [[0., 3.]]
        content["Px"] = [[0.1, 3.]]
        content["Event_n"] = [0]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        # simplist addition
        max_z_shift = 3.
        returns = AddPileup.combine(simple, simple, [[0]], max_z_shift)
        returns.selected_event = 0
        z = ak.from_iter([0., 3., 0., 3.])
        assert np.all(abs(returns.Z - z) <= max_z_shift)


def test_sample_pileup():
    # 0 events should be a zeros lenght list
    returns = AddPileup.sample_pileup(0, 0, 0)
    assert len(returns) == 0
    returns = AddPileup.sample_pileup(0, 1, 1)
    assert len(returns) == 0
    # if the mean is zero, then all event should have 0 len
    returns = AddPileup.sample_pileup(5, 1, 0)
    assert len(returns) == 5
    assert np.all([len(r) == 0 for r in returns])
    # if the mean is greater than 0 things get varying lengths
    returns = AddPileup.sample_pileup(50, 4, 3)
    assert len(returns) == 50
    assert np.all([i >= 0 and i < 4 for r in returns for i in r])


def test_add_pileup():
    with TempTestDir("tst") as dir_name:
        # make an eventwise to test with
        content = {}
        content["Parents"] = [[[], [0]]]
        content["Children"] = [[[1], []]]
        content["Particle_barcode"] = [[1, 2]]
        content["Start_vertex_barcode"] = [[0, -1]]
        content["End_vertex_barcode"] = [[-1, 0]]
        content["Vertex_barcode"] = [[-1]]
        content["Z"] = [[0.]]
        content["Px"] = [[0., 3.]]
        content["MCPID"] = [[1, 2]]
        content["Event_n"] = [0]
        content["Parents"] += [[[], [0], [1]]]
        content["Children"] += [[[1], [2], []]]
        content["Particle_barcode"] += [[2, 1, 3]]
        content["Start_vertex_barcode"] += [[0, -1, -2]]
        content["End_vertex_barcode"] += [[-1, -2, 0]]
        content["Vertex_barcode"] += [[-1, -2]]
        content["Z"] += [[2., 5.]]
        content["Px"] += [[2., 5., 6.]]
        content["MCPID"] += [[9, 8, 10]]
        content["Event_n"] += [1]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        complex_path = os.path.join(dir_name, "complex.parquet")
        comple = Components.EventWise(complex_path)
        comple.append(**ak_content)

        returns = AddPileup.add_pileup(comple, comple, 3)
        assert len(returns.Z) == len(comple.Z)

