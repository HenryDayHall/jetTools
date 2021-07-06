""" test module for RemovePileup"""
import numpy as np
import numpy.testing as tst
import awkward as ak
from jet_tools import RemovePileup, Components
import os
from test.tools import generic_equality_comp, TempTestDir, data_dir


def test_get_vertex_z():
    with TempTestDir("tst") as dir_name:
        # make a simple base with just one event
        content = {}
        content["Parents"] = [[[], [0]]]
        content["Start_vertex_barcode"] = [[-1, 0]]
        content["Vertex_barcode"] = [[-1]]
        content["Z"] = [[0.]]
        content["Event_n"] = [0]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        simple.selected_index = 0

        # requesting no vertices shoudl return nothing
        returns = RemovePileup.get_vertex_z(simple, [])
        assert len(returns) == 0
        # both particle have the same vertex
        returns = RemovePileup.get_vertex_z(simple, [0, 1])
        tst.assert_allclose(returns, [0, 0])

        # simple loop
        content["Parents"] += [[[], [0], [0], [1, 2]]]
        content["Start_vertex_barcode"] += [[-1, -2, -3, -4]]
        content["Vertex_barcode"] += [[-3, -2, -1, -4]]
        content["Z"] += [[0., 10., 20., 30.]]
        content["Event_n"] += [1]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        simple.selected_index = 1

        # both particle have the same vertex
        returns = RemovePileup.get_vertex_z(simple, [0, 3])
        tst.assert_allclose(returns, [20., 20.])
        
        # two roots
        content["Parents"] += [[[], [0], [], [2, 0]]]
        content["Start_vertex_barcode"] += [[-1, -2, -3, -4]]
        content["Vertex_barcode"] += [[-3, -2, -1, -4]]
        content["Z"] += [[0., 10., 20., 30.]]
        content["Event_n"] += [2]
        ak_content = {name: ak.from_iter(val) for name, val in content.items()}
        simple_path = os.path.join(dir_name, "simple.parquet")
        simple = Components.EventWise(simple_path)
        simple.append(**ak_content)
        simple.selected_index = 2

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
        content["Start_vertex_barcode"] = [[-1, 0]]
        content["Vertex_barcode"] = [[-1]]
        content["Z"] = [[0.]]
        content["MCPID"] = [[1, 3]]
        content["Event_n"] = [0]
        content["Parents"] += [[[], [0], [0], [1, 2]]]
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
        simple.selected_index = 0
        returns = RemovePileup.filter_pileup(simple, [])
        assert len(returns) == 0
        simple.selected_index = 1
        returns = RemovePileup.filter_pileup(simple, [])
        assert len(returns) == 0

        # otherwise it shoudl select indices that meet requirements
        simple.selected_index = 0
        returns = RemovePileup.filter_pileup(simple, [0, 1])
        tst.assert_allclose(returns, [0, 1])
        simple.selected_index = 1
        returns = RemovePileup.filter_pileup(simple, [1, 2, 3])
        tst.assert_allclose(returns, [1, 2])
        returns = RemovePileup.filter_pileup(simple, [1, 2, 3],
                                             vertex_resolution_mm=100)
        tst.assert_allclose(returns, [1, 2, 3])
        

    
