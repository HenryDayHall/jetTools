""" Module for tools to create and handle jets """
import os
import csv
import awkward as ak
from matplotlib import pyplot as plt
import jet_tools
import numpy as np
from .spectraljet import Components
from jet_tools import RemovePileup


def filter_obs(eventWise, existing_idx_selection):
    """
    Filter particle in an eventWise data structure to select only the observable particles
    those being the ones that left a trace in the detector.

    Parameters
    ----------
    eventWise : EventWise
        data structure
    existing_idx_selection : list of ints
        any preexisting selection results

    Returns
    -------
    new_selection : list of ints
        the indices of the selected particles
    """
    assert eventWise.selected_event is not None
    has_track = eventWise.Particle_Track[existing_idx_selection.tolist()] >= 0
    has_tower = eventWise.Particle_Tower[existing_idx_selection.tolist()] >= 0
    observable = np.logical_or(has_track, has_tower)
    new_selection = existing_idx_selection[observable]
    return new_selection


def filter_ends(eventWise, existing_idx_selection):
    """
    Filter particle in an eventWise data structure to select only the particles
    that have not decayed in the end state.

    Parameters
    ----------
    eventWise : EventWise
        data structure
    existing_idx_selection : list of ints
        any preexisting selection results

    Returns
    -------
    new_selection : list of ints
        the indices of the selected particles
    """
    assert eventWise.selected_event is not None
    is_end = [len(c) == 0 for c in
              eventWise.Children[existing_idx_selection.tolist()]]
    new_selection = existing_idx_selection[is_end]
    return new_selection


def filter_neutrinos(eventWise, existing_idx_selection):
    """
    Filter particles in an eventWise data structure to select only the particles
    that are not neutrinos.

    Parameters
    ----------
    eventWise : EventWise
        data structure
    existing_idx_selection : list of ints
        any preexisting selection results

    Returns
    -------
    new_selection : list of ints
        the indices of the selected particles
    """
    assert eventWise.selected_event is not None
    neutrio_pids = [12, 14, 16, 18]
    not_neutrio = [i not in neutrio_pids for i in
                   eventWise.MCPID[existing_idx_selection.tolist()]]
    new_selection = existing_idx_selection[not_neutrio]
    return new_selection


def filter_pt_eta(eventWise, existing_idx_selection, min_pt=.5, max_eta=2.5):
    """
    Filter particle in an eventWise data structure that have enough pt
    and a small enough barrel angle.

    Parameters
    ----------
    eventWise : EventWise
        data structure
    existing_idx_selection : list of ints
        any preexisting selection results
    min_pt : float
        smallest pt permissable in a particle
        (Default value = .5)
    max_eta : float
        larges abs value of pseudorapidity in a particle
        (Default value = 2.5)

    Returns
    -------
    new_selection : list of ints
        the indices of the selected particles
    """
    assert eventWise.selected_event is not None
    # filter PT
    sufficient_pt = eventWise.PT[existing_idx_selection.tolist()] > min_pt
    updated_selection = existing_idx_selection[sufficient_pt]
    if "Pseudorapidity" in eventWise.columns:
        pseudorapidity_here = eventWise.Pseudorapidity[updated_selection.tolist()]
    else:
        theta_here = Components.ptpz_to_theta(eventWise.PT[updated_selection.tolist()],
                                              eventWise.Pz[updated_selection.tolist()])
        pseudorapidity_here = Components.theta_to_pseudorapidity(theta_here)
    pseudorapidity_choice = np.abs(pseudorapidity_here) < max_eta
    updated_selection = updated_selection[pseudorapidity_choice.tolist()]
    return updated_selection



def mask_particles(eventWise, filter_functions=None, start_event=0, end_event=-1):
    """
    Determine the set of particles which pass all criteria required.

    Parameters
    ----------
    eventWise : EventWise
        data structure
    filter_functions : list of callabels
        callabels with the same signature as filter_pt_eta
        that should reduce down the list of list of particle indices
        to those that are sutable as jet inputs
        (Default value = [filter_obs, filter_neutrinos, filter_pt_eta, filter_pileup])
    start_event : int
        first event for mask
        (Default value = 0)
    end_event : int
        last event for mask
        (Default value = -1)

    Returns
    -------
    mask : list of lists of bools
        mask of Particles in each even that pass the filter functions
    idx_list : list of list of ints
        idxs of Particles in each even that pass the filter functions

    """
    eventWise.selected_event = None
    if filter_functions is None or filter_functions == "remove pileup":
        filter_functions = [filter_ends, filter_neutrinos, filter_pt_eta,
                            RemovePileup.filter_pileup]
    elif filter_functions == "ignore pileup":
        filter_functions = [filter_ends, filter_neutrinos, filter_pt_eta]
    if end_event == -1:
        end_event = len(eventWise.Energy)
    # ensure all the relevent information is present
    for source in ["PT", "Rapidity", "Phi", "Energy", "Px", "Py", "Pz"]:
        if not hasattr(eventWise, source):
            Components.add_all(eventWise)
            break
    mask = []
    idx_list = []
    for event_n in range(start_event, end_event):
        eventWise.selected_event = event_n
        idx_selection = np.arange(len(eventWise.PT))
        for filter_func in filter_functions:
            idx_selection = filter_func(eventWise, idx_selection)
        idx_list.append(idx_selection)
        mask_here = np.full_like(ak.to_numpy(eventWise.PT), False, dtype=bool)
        mask_here[idx_selection] = True
        mask.append(mask_here)
    mask = ak.from_iter(mask)
    eventWise.selected_event = None
    return mask, idx_list


def ungrouped(eventWise, mask, idx_list, start_event):
    """
    A no-op grouping function that puts each selected particle into it's own input.

    Parameters
    ----------
    eventWise : EventWise
        data structure
    mask : list of lists of bools
        mask of Particles in each even that pass the filter functions
    idx_list : list of list of ints
        idxs of Particles in each even that pass the filter functions
    start_event : int
        first event for mask
        (Default value = 0)

    Returns
    -------
    contents : dict
        dictionary to append to the eventWise containing
        all apropreate JetInputs after grouping
    
    """
    eventWise.selected_event = None
    end_event = start_event + len(mask)
    # get existing content
    contents = {}
    for source in ["PT", "Rapidity", "Phi", "Energy", "Px", "Py", "Pz"]:
        name = "JetInputs_" + source
        contents[name] = list(getattr(eventWise, name, []))
        contents[name] += list(getattr(eventWise, source)
                               [start_event:end_event][mask])
    sourceIdx = list(getattr(eventWise, "JetInputs_SourceIdx", []))
    sourceIdx += list(ak.Array(idx_list)[..., np.newaxis])
    contents["JetInputs_SourceIdx"] = sourceIdx
    return contents
    

def create_jetInputs(eventWise, filter_functions=None, batch_length=np.inf,
                     grouping_function=ungrouped, silent=False):
    """
    Add to the eventWise a set of particles prefixed by JetInputs
    which pass all criteria required to be used in jet clustering.

    Parameters
    ----------
    eventWise : EventWise
        data structure
    filter_functions : list of callabels
        callabels with the same signature as filter_pt_eta
        that should reduce down the list of list of particle indices
        to those that are sutable as jet inputs
        (Default value = [filter_obs, filter_neutrinos, filter_pt_eta, filter_pileup])
    batch_length : int
        how many particles to checks
        (Default value = np.inf)
    grouping_function : callable (optional)
        function to group particles to form collective jet inputs
        (Default; ungrouped)
    silent : bool (optional)
        don't print progress?
        (Default; False)

    """
    # decide on run range
    eventWise.selected_event = None
    n_events = len(eventWise.Energy)
    start_point = len(getattr(eventWise, "JetInputs_Energy", []))
    if start_point >= n_events:
        print("Finished")
        return True
    end_point = min(n_events, start_point+batch_length)
    if not silent:
        print(f" Will stop at {end_point/n_events:.1%}")
    # the source column gives indices in the origin
    # construct the observable filter in advance
    mask, idx_list = mask_particles(eventWise, filter_functions,
                                    start_point, end_point)
    contents = grouping_function(eventWise, mask, idx_list, start_point)
    eventWise.append(**contents)
    if not silent:
        print("Completed batch")
    return end_point == n_events


