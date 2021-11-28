# For forming jets when IO is exspensive
import awkward as ak
import os
import numpy as np
from jet_tools import FormJetInputs, Components, FormJets, CompareClusters, \
                      ParallelFormJets, AddPileup


class NonwritingEventWise(Components.EventWise):
    def write(self, update_git_properties=False):
        """Write to disk - dummy method"""
        pass

    def split(self, lower_bounds, upper_bounds=None, per_event_component="Energy", part_name="part", **kwargs):
        """ unimplemnt this method """
        raise NotImplementedError

    @classmethod
    def recursive_combine(cls, dir_name, check_for_dups=False, del_fragments=True):
        """ unimplemnt this method """
        raise NotImplementedError

    @classmethod
    def combine(cls, dir_name, file_prefix, fragments=None, check_for_dups=False,
                del_fragments=False, check_weighted_average=None, check_wanted=None):
        """ unimplemnt this method """
        raise NotImplementedError



def cluster_sequence(file_name, names, classes, params, jet_pt_cut, dijet_mass, 
                     pileup_file=None, mean_pileup_per_event=50, z_cuts=[0.2, 0.4]):
    ew = NonwritingEventWise.from_file(file_name)

    print("Adding pileup")
    if pileup_file is not None:
        pileup = NonwritingEventWise.from_file(pileup_file)
        ew = AddPileup.add_pileup(ew, pileup, mean_pileup_per_event)

    print("Adding jet inputs")
    FormJetInputs.create_jetInputs(ew)

    print("Adding jets")
    for name, cla, param in zip(names, classes, params):
        finished = False
        while not finished:
            finished = FormJets.cluster_multiapply(ew, cla, param, name, np.inf)

    print("Doing z_cuts")
    n_jets = len(names)*20
    ParallelFormJets.batch_masks(ew, z_cuts, n_jets)
    ParallelFormJets.batch_filter(ew, n_jets)

    print("Calculating scores")
    CompareClusters.append_scores(ew, dijet_mass=dijet_mass, end_time=np.inf)
    ParallelFormJets.batch_correct_masses(ew, jet_pt_cut, n_jets)
    return ew


def get_minimal_jet_content(ew):
    ew.selected_event = None
    content = {}
    minimal_jet_variables = ["Label", "Parent", "PT", "Rapidity", "Phi", "Energy"]
    sample_ending = "Jet_" + minimal_jet_variables[0]
    len_sample_ending = len(sample_ending)
    beginings = [name[: -len_sample_ending] for name in ew.columns if name.endswith(sample_ending)]
    for begin in beginings:
        roots = getattr(ew, begin + "Jet_Parent") == -1
        for var_name in minimal_jet_variables:
            column = begin + "Jet_" + var_name
            values = getattr(ew, column)[roots]
            content[column] = values
    return content
        

def make_minimal(ew, minimal_name, with_jet_content=True):
    hyperparameter_columns = ew.hyperparameter_columns
    new_columns = [name for name in ew.columns
                   if ParallelFormJets.check_wanted_column(name)]
    new_contents = {name: getattr(ew, name) for name in new_columns+hyperparameter_columns}
    if with_jet_content:
        jet_content = get_minimal_jet_content(ew)
        new_contents.update(jet_content)
        new_columns += list(jet_content.keys())
    if os.sep in minimal_name:
        path = minimal_name
    else:
        path = os.path.join(ew.dir_name, minimal_name)
    minimal = Components.EventWise(path, new_columns, new_contents, hyperparameter_columns)
    return minimal


def make_full(ew, full_name):
    hyperparameter_columns = ew.hyperparameter_columns
    new_columns = ew.columns
    new_contents = {getattr(ew, name) for name in new_columns+hyperparameter_columns}
    if os.sep in full_name:
        path = full_name
    else:
        path = os.path.join(ew.dir_name, full_name)
    full = Components.EventWise(path, new_columns, new_contents, hyperparameter_columns)
    return full


def find_varients(path_base_name, ending=Components.EventWise.FILE_EXTENTION):
    dir_name, file_base = os.path.split(path_base_name)
    clip_begining = len(file_base)
    clip_ending = len(ending) + int('.' not in ending)
    varient_names = [name[clip_begining:-clip_ending] for name in os.listdir(dir_name)
                     if name.startswith(file_base) and name.endswith(ending)]
    return varient_names

default_pileup = "../megaIgnore/firsthalf_10000_pileup_events.parquet"
names = ["CAp4Jet", "CAp8Jet", "NewBSpectralJet"]
classes = [FormJets.GeneralisedKT, FormJets.GeneralisedKT, FormJets.Spectral]

AKTp4params = {"DeltaR":.4, "ExpofPTInput":-1, "ExpofPTFormatInput": 'genkt'}
CAp4params = {"DeltaR":.4, "ExpofPTInput":0, "ExpofPTFormatInput": None}
AKTp8params = {"DeltaR":.8, "ExpofPTInput":-1, "ExpofPTFormatInput": 'genkt'}
CAp8params = {"DeltaR":.8, "ExpofPTInput":0, "ExpofPTFormatInput": None}
params = [CAp4params, CAp8params, ParallelFormJets.new5Spectral]

def serial_run(path_base_name, data_type, pileup_file=default_pileup):
    ending = Components.EventWise.FILE_EXTENTION
    varent_names = find_varients(path_base_name, ending)
    if data_type == 'light':
        jet_pt_cut = 15
        dijet_mass = 40
        z_cuts = [0.2, 0.4]
    else:
        raise NotImplementedError

    minimals = []
    for varient in varent_names:
        input_name = path_base_name + varient + ending
        output_name = path_base_name + varient + "_minimOut" + ending
        nonwriting = cluster_sequence(input_name, names, classes, params,
                                      jet_pt_cut, dijet_mass,
                                      pileup_file=pileup_file,
                                      z_cuts=z_cuts)
        minimal = make_minimal(nonwriting, output_name)
        minimal.write()
        minimals.append(minimal)
    return minimals
    

