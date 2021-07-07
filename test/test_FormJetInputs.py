from numpy import testing as tst
import pytest
import warnings
import os
import jet_tools
import numpy as np
from jet_tools import Components, FormJetInputs, FormJets
from test.tools import TempTestDir
from test.test_Components import AwkdArrays
from test.test_FormJets import SimpleClusterSamples
import awkward as ak
import itertools
import scipy.spatial


def test_filter_obs():
    with TempTestDir("filter_obs") as dir_name:
        name = "test.parquet"
        ew = Components.EventWise(os.path.join(dir_name, name),
                                  columns=["Particle_Tower", "Particle_Track"],
                contents={"Particle_Track": AwkdArrays.event_ints, "Particle_Tower": AwkdArrays.event_ints})
        ew.selected_index = 0
        input_outputs = [
                ([], []),
                ([0], [0]),
                ([0, 1], [0, 1])]
        for inp, expected in input_outputs:
            out = FormJetInputs.filter_obs(ew, np.array(inp))
            tst.assert_allclose(out, expected)
        all_unseen = ak.from_iter([[-1, -1], [-1]])
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=["Particle_Tower", "Particle_Track"],
                contents={"Particle_Track": AwkdArrays.event_ints, "Particle_Tower": all_unseen})
        ew.selected_index = 0
        input_outputs = [
                ([], []),
                ([0], [0]),
                ([0, 1], [0, 1])]
        for inp, expected in input_outputs:
            out = FormJetInputs.filter_obs(ew, np.array(inp))
            tst.assert_allclose(out, expected)
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=["Particle_Tower", "Particle_Track"],
                contents={"Particle_Track": all_unseen, "Particle_Tower": AwkdArrays.event_ints})
        ew.selected_index = 0
        input_outputs = [
                ([], []),
                ([0], [0]),
                ([0, 1], [0, 1])]
        for inp, expected in input_outputs:
            out = FormJetInputs.filter_obs(ew, np.array(inp))
            tst.assert_allclose(out, expected)
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=["Particle_Tower", "Particle_Track"],
                contents={"Particle_Track": all_unseen, "Particle_Tower": all_unseen})
        ew.selected_index = 0
        input_outputs = [
                ([], []),
                ([0], []),
                ([0, 1], [])]
        for inp, expected in input_outputs:
            out = FormJetInputs.filter_obs(ew, np.array(inp))
            tst.assert_allclose(out, expected)
        one_unseen = ak.from_iter([[-1, 1], [2]])
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=["Particle_Tower", "Particle_Track"],
                contents={"Particle_Track": one_unseen, "Particle_Tower": all_unseen})
        ew.selected_index = 0
        input_outputs = [
                ([], []),
                ([0], []),
                ([0, 1], [1])]
        for inp, expected in input_outputs:
            out = FormJetInputs.filter_obs(ew, np.array(inp))
            tst.assert_allclose(out, expected)


def test_filter_ends():
    with TempTestDir("filter_ends") as dir_name:
        name = "test.parquet"
        ew = Components.EventWise(os.path.join(dir_name, name), columns=["Children"],
                                  contents={"Children": AwkdArrays.empty_jets})
        ew.selected_index = 0
        input_outputs = [
                ([], []),
                ([0], [0]),
                ([0, 1], [0, 1])]
        for inp, expected in input_outputs:
            out = FormJetInputs.filter_ends(ew, np.array(inp))
            tst.assert_allclose(out, expected)
        ew = Components.EventWise(os.path.join(dir_name, name), columns=["Children"],
                                  contents={"Children": AwkdArrays.empty_jet})
        ew.selected_index = 0
        input_outputs = [
                ([], []),
                ([0], [0]),
                ([0, 1], [0])]
        for inp, expected in input_outputs:
            out = FormJetInputs.filter_ends(ew, np.array(inp))
            tst.assert_allclose(out, expected)


def test_filter_pt_eta():
    with TempTestDir("filter_pt_eta") as dir_name:
        name = "test.parquet"
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=["PT", "Pseudorapidity"],
                contents={"PT": AwkdArrays.event_floats, "Pseudorapidity": AwkdArrays.event_floats})
        ew.selected_index = 0
        input_outputs = [
                (0.05, 1., [], []),
                (0.05, 1., [0], [0]),
                (0.05, 1., [0, 1], [0, 1]),
                (0.15, 1., [], []),
                (0.15, 1., [0], []),
                (0.15, 1., [0, 1], [ 1])]
        for pt, eta, inp, expected in input_outputs:
            out = FormJetInputs.filter_pt_eta(ew, np.array(inp), pt, eta)
            tst.assert_allclose(out, expected)
        pt = ak.from_iter([[0.1, 0.1, 0.1, 0.1, 0.1]])
        pz = ak.from_iter([[0., 0.1, 100., -0.1, -100.]])
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=["PT", "Pz"],
                contents={"PT": pt, "Pz": pz})
        ew.selected_index = 0
        input_outputs = [
                (0.05, 1., [], []),
                (0.05, 1., [0, 1, 2, 3, 4], [0, 1, 3]),
                (0.05, .1, [], []),
                (0.05, .1, [0, 1, 2, 3, 4], [0])]
        for pt, eta, inp, expected in input_outputs:
            out = FormJetInputs.filter_pt_eta(ew, np.array(inp), pt, eta)
            tst.assert_allclose(out, expected)


def test_filter_neutrinos():
    with TempTestDir("filter_neutrinos") as dir_name:
        name = "test.parquet"
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=["MCPID"],
                contents={"MCPID": [[], [1, 12]]})
        ew.selected_index = 0
        out = FormJetInputs.filter_neutrinos(ew, np.array([]))
        assert len(out) == 0
        ew.selected_index = 1
        out = FormJetInputs.filter_neutrinos(ew, np.array([]))
        assert len(out) == 0
        out = FormJetInputs.filter_neutrinos(ew, np.array([1]))
        assert len(out) == 0
        out = FormJetInputs.filter_neutrinos(ew, np.array([0, 1]))
        assert len(out) == 1
        assert out[0] == 0


def test_create_JetInputs():
    with TempTestDir("create_JetInputs") as dir_name:
        name = "test.parquet"
        columns = [name[len("Pseudojet_"):] for name in FormJets.PseudoJet.float_columns
                   if "Distance" not in name and "Size" not in name]
        columns_unchanged = [c for c in columns]  # because the ew will change the columns list
        floats = SimpleClusterSamples.two_oposite['floats']
        contents = {name: ak.from_iter([x]) for name, x in zip(columns, floats.T)}
        def return_all(_, current_idx):
            return current_idx
        def return_second(_, current_idx):
            return current_idx[1:2]
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=columns, contents=contents)
        FormJetInputs.create_jetInputs(ew, filter_functions=[return_all])
        for name in columns_unchanged:
            ji_name = "JetInputs_" + name
            idx = columns.index(name)
            assert hasattr(ew, ji_name)
            tst.assert_allclose(getattr(ew, ji_name).tolist(), [floats.T[idx]],
                                err_msg=f"In two_oposite {name} not matching")
        ew.remove_prefix("JetInputs")
        FormJetInputs.create_jetInputs(ew, filter_functions=[return_second])
        for name in columns_unchanged:
            ji_name = "JetInputs_" + name
            idx = columns.index(name)
            assert hasattr(ew, ji_name)
            tst.assert_allclose(getattr(ew, ji_name).tolist(), [floats.T[idx][1:2]])
        # test batching
        columns = [name[len("Pseudojet_"):] for name in FormJets.PseudoJet.float_columns
                   if "Distance" not in name]
        contents = {name: ak.from_iter([x, x, x]) for name, x in zip(columns, floats.T)}
        ew = Components.EventWise(os.path.join(dir_name, name),
                columns=columns, contents=contents)
        FormJetInputs.create_jetInputs(ew, filter_functions=[return_all], batch_length=0)
        for name in columns_unchanged:
            ji_name = "JetInputs_" + name
            assert len(getattr(ew, ji_name)) == 0
        FormJetInputs.create_jetInputs(ew, filter_functions=[return_all], batch_length=1)
        for name in columns_unchanged:
            ji_name = "JetInputs_" + name
            assert hasattr(ew, ji_name)
            idx = columns.index(name)
            tst.assert_allclose(getattr(ew, ji_name).tolist(), [floats.T[idx]])
        FormJetInputs.create_jetInputs(ew, filter_functions=[return_all], batch_length=1)
        for name in columns_unchanged:
            ji_name = "JetInputs_" + name
            assert hasattr(ew, ji_name)
            idx = columns.index(name)
            tst.assert_allclose(getattr(ew, ji_name).tolist(), [floats.T[idx], floats.T[idx]])

