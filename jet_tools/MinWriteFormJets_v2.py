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
                     pileup_file=None, mean_pileup_per_event=50,
                     z_cuts=[0.2, 0.4]):
    if pileup_file is not None:
        ew = NonwritingEventWise.from_file(file_name)
    else:
        ew = Components.EventWise.from_file(file_name)

    if pileup_file is not None:
        print("Adding pileup")
        ew = remove_excess_data(ew)
        pileup = NonwritingEventWise.from_file(pileup_file)
        ew = AddPileup.add_pileup(ew, pileup, mean_pileup_per_event)
        filter_functions = "remove pileup"
    else:
        filter_functions = "ignore pileup"

    print("Adding jet inputs")
    FormJetInputs.create_jetInputs(ew, filter_functions=filter_functions)

    print("Adding jets")
    for name, cla, param in zip(names, classes, params):
        finished = False
        while not finished:
            finished = FormJets.cluster_multiapply(ew, cla, param,
                                                   name, np.inf)
    n_jets = len(names)*20
    if z_cuts:
        print("Doing z_cuts")
        ParallelFormJets.batch_masks(ew, z_cuts, n_jets)
        ParallelFormJets.batch_filter(ew, n_jets)

    print("Calculating scores")
    if 'top' in str(dijet_mass):
        ParallelFormJets.batch_semileptonic(ew, n_jets)
        ParallelFormJets.batch_correct_semileptonic_masses(ew, n_jets)
    else:
        CompareClusters.append_scores(ew, dijet_mass=dijet_mass,
                                      end_time=np.inf)
        ParallelFormJets.batch_correct_masses(ew, jet_pt_cut, n_jets)
    return ew


def get_minimal_jet_content(ew):
    ew.selected_event = None
    content = {}
    minimal_jet_variables = ["Label", "Parent", "PT",
                             "Rapidity", "Phi", "Energy"]
    sample_ending = "Jet_" + minimal_jet_variables[0]
    len_sample_ending = len(sample_ending)
    beginings = [name[: -len_sample_ending] for name in ew.columns
                 if name.endswith(sample_ending)]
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
    new_contents = {name: getattr(ew, name) for name in
                    new_columns+hyperparameter_columns}
    if with_jet_content:
        jet_content = get_minimal_jet_content(ew)
        new_contents.update(jet_content)
        new_columns += list(jet_content.keys())
    if os.sep in minimal_name:
        path = minimal_name
    else:
        path = os.path.join(ew.dir_name, minimal_name)
    minimal = Components.EventWise(path, new_columns, new_contents,
                                   hyperparameter_columns)
    return minimal


def make_full(ew, full_name):
    hyperparameter_columns = ew.hyperparameter_columns
    new_columns = ew.columns
    new_contents = {getattr(ew, name) for name in
                    new_columns+hyperparameter_columns}
    if os.sep in full_name:
        path = full_name
    else:
        path = os.path.join(ew.dir_name, full_name)
    full = Components.EventWise(path, new_columns,
                                new_contents, hyperparameter_columns)
    return full


default_pileup = "../megaIgnore/firsthalf_10000_pileup_events.parquet"
#names = ["CAp4Jet", "CAp8Jet", "NewCSpectralJet"]
#names = ["CAp4Jet", "CAp8Jet", "OldIRSpectralJet"]
names = ["AKTp4Jet", "AKTp8Jet"]
#names = ["OldIRSpectralJet"]
#classes = [FormJets.GeneralisedKT, FormJets.GeneralisedKT, FormJets.Spectral]
#classes = [FormJets.GeneralisedKT, FormJets.GeneralisedKT, FormJets.Spectral]
classes = [FormJets.GeneralisedKT, FormJets.GeneralisedKT]
#classes = [FormJets.Spectral]

AKTp4params = {"DeltaR":.4, "ExpofPTInput":-1, "ExpofPTFormatInput": 'genkt'}
CAp4params = {"DeltaR":.4, "ExpofPTInput":0, "ExpofPTFormatInput": None}
AKTp8params = {"DeltaR":.8, "ExpofPTInput":-1, "ExpofPTFormatInput": 'genkt'}
CAp8params = {"DeltaR":.8, "ExpofPTInput":0, "ExpofPTFormatInput": None}
#params = [CAp4params, CAp8params, ParallelFormJets.new6Spectral]
#params = [CAp4params, CAp8params, ParallelFormJets.oldSpectralarxivIRSafe]
params = [AKTp4params, AKTp8params]
#params = [ParallelFormJets.oldSpectralarxivIRSafe]


def serial_run(path_list, data_type, pileup=True, pileup_file=default_pileup):
    ending = Components.EventWise.FILE_EXTENTION
    if data_type == 'light':
        jet_pt_cut = 15
        dijet_mass = 40
    elif data_type == 'heavy':
        jet_pt_cut = 30
        dijet_mass = 125
    elif data_type == 'top':
        jet_pt_cut = 30
        dijet_mass = 'semileptonictop'
    else:
        raise NotImplementedError

    if pileup is False:
        z_cuts = []
        pileup_file = None
    else:
        #z_cuts = [0.2, 0.4]
        z_cuts = []

    minim_key_old = "_minimOut"
    minim_key_new = "_minim2Out"
    for input_name in path_list:
        if minim_key_new in input_name or minim_key_old in input_name:
            continue
        if pileup:
            input_start = input_name[:-len(ending)]
            output_name = input_start + minim_key_new + ending
            if os.path.exists(output_name):
                continue
        nonwriting = cluster_sequence(input_name, names, classes, params,
                                      jet_pt_cut, dijet_mass,
                                      pileup_file=pileup_file,
                                      z_cuts=z_cuts)
        if pileup:
            minimal = make_minimal(nonwriting, output_name)
            minimal.write()
        else:
            nonwriting.write()


def find_varients(path_base_name, ending=Components.EventWise.FILE_EXTENTION):
    dir_name, file_base = os.path.split(path_base_name)
    varient_names = [os.path.join(dir_name, name) for name in os.listdir(dir_name)
                     if name.startswith(file_base) and name.endswith(ending)]
    return varient_names


def remove_excess_data(ew):
    excess_content = [name for name in ew.columns + ew.hyperparameter_columns
                if "Jet" in name or "Tag" in name]
    for name in excess_content:
        ew.remove(name)
    return ew


def prepare_data(path, remove_excess=True, segment_length=20):
    ew = Components.EventWise.from_file(path)
    name_start, name_end = ew.file_name.split('.')
    ew.file_name = name_start + "_pileup" + name_end
    ew = remove_excess_data(ew)
    ew.write()
    if len(ew.Event_n) <= segment_length:
        return [ew.path_name]
    fragments = ew.fragment("Event_n", fragment_length=segment_length)
    return fragments



if __name__ == '__main__':
    from jet_tools import InputTools
    import sys
    args = sys.argv
    if len(args) > 1:
        if len(args) < 3 or len(args) > 6:
            print("Format of arguments is;")
            print("<input_data> <data_type> <use_pileup> (<pileup_file>)")
            sys.exit()
        use_pileup = InputTools.answer_to_bool(args[3])
        input_data = args[1]
        if input_data.endswith(Components.EventWise.FILE_EXTENTION):
            print(f"Preparing files from {input_data}")
            input_data = prepare_data(input_data, remove_excess=use_pileup)
        else:
            print(f"Using iles tarting with {input_data}")
            input_data = find_varients(input_data)
        data_type = args[2]
        if len(args) == 5:
            pileup_data = args[4]
        else:
            pileup_data = default_pileup
        print(f"Running on {len(input_data)} files, type {data_type}," +
              (" with {pileup_data}" if use_pileup else "without pileup"))
        serial_run(input_data, data_type, use_pileup, pileup_data)


