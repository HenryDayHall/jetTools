from jet_tools import ParallelFormJets, FormJets
import os, sys, time, shutil

end_time = int(sys.argv[1])*60*60 + time.time()
eventWise_path = sys.argv[2]
jet_pt_cut = float(sys.argv[3])
z_cuts = [float(x) for x in sys.argv[4:]]

def end_sequence(eventWise_path, end_time, z_cuts=None, dijet_mass=None, jet_pt_cut=None):
    """
    Scan over all combinations of a range of options. then score the result

    Parameters
    ----------
    eventWise_path : str
        Path to the dataset used for input and writing outputs.
    jet_class : str
    end_time : int
        time to stop scanning.
    scan_parameters : dict or str
    fix_parameters : dict
    dijet_mass : float
        mass of the dijets for scoring
        if not given the events are not scored
    irc_prep: bool
        should the file be preped for irc calculations?
    
    """
    # make pileup free jets
    if z_cuts is not None:
        #jet_names = ["AntiKTp4Jet", "AntiKTp8Jet", "CAp4Jet", "CAp8Jet", "KTp4Jet", "KTp8Jet"]
        jet_names = None
        ParallelFormJets.run_modified_mass_drop(eventWise_path, end_time, z_cuts, jet_names)
    if time.time() > end_time:
        return
    # score clusterings
    ParallelFormJets.run_score(eventWise_path, end_time, dijet_mass)
    if time.time() > end_time:
        return
    # calculate mass peaks
    if jet_pt_cut is not None:
        ParallelFormJets.run_correct_masses(eventWise_path, end_time, jet_pt_cut)
    if time.time() > end_time:
        return


end_sequence(eventWise_path, end_time, z_cuts, dijet_mass=40., jet_pt_cut=jet_pt_cut)
