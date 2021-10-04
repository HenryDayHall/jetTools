
from jet_tools import ParallelFormJets, FormJets, Components, CompareClusters
import os, sys, time, shutil

def fix_phis(eventWise, jet_name):
    eventWise.selected_event = None
    px = getattr(eventWise, jet_name + "_Px")
    py = getattr(eventWise, jet_name + "_Py")
    phis, _ = Components.pxpy_to_phipt(px, py)
    return {jet_name + "_Phi": phis}


def batch_fix(eventWise):
    problem_jets = [name for name in FormJets.get_jet_names(eventWise)
                    if "PS" in name]
    to_remove = []
    for name in eventWise.columns:
        if '_' not in name:
            continue
        jet_name, suffix = name.split('_', 1)
        if jet_name in problem_jets:
            if suffix in CompareClusters.SCORE_COLS:
                to_remove.append(name)
            elif suffix.startswith("Correct"):
                to_remove.append(name)
            elif "Tag" in suffix:
                to_remove.append(name)
    for name in to_remove:
        eventWise.remove(name)
    new_content = {}
    for name in problem_jets:
        new_content.update(fix_phis(eventWise, name))
    eventWise.append(**new_content)
    return True


def run_fix(eventWise_path, end_time):
    args = []
    ParallelFormJets.generate_pool(eventWise_path, batch_fix,
                                   function_args=args, end_time=end_time)


def end_sequence(eventWise_path, end_time, dijet_mass=None, jet_pt_cut=None):
    run_fix(eventWise_path, end_time)
    # score clusterings
    ParallelFormJets.run_score(eventWise_path, end_time, dijet_mass)
    if time.time() > end_time:
        return
    # calculate mass peaks
    if jet_pt_cut is not None:
        ParallelFormJets.run_correct_masses(eventWise_path, end_time, jet_pt_cut)
    if time.time() > end_time:
        return

if __name__ == "__main__":
    end_time = int(sys.argv[1])*60*60 + time.time()
    eventWise_path = sys.argv[2]
    jet_pt_cut = float(sys.argv[3])

    end_sequence(eventWise_path, end_time, dijet_mass=40., jet_pt_cut=jet_pt_cut)
