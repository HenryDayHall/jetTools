"""This module is designed to add pileup to a data sample"""
import os
import numpy as np
import jet_tools
from jet_tools import Components, ReadHepmc
import awkward as ak

# pileup needs to be added to the eventWise
# a new combined file will be written
# only allow specific fields, becuase those are the onles we know how to handle
used_fields = ReadHepmc.Hepmc.event_information_cols +\
              ReadHepmc.Hepmc.cross_section_cols +\
              ReadHepmc.Hepmc.particle_cols +\
              ReadHepmc.Hepmc.vertex_cols +\
              ReadHepmc.Hepmc.weight_cols +\
              ReadHepmc.Hepmc.units_cols


def combine(base_eventWise, pileup_eventWise, combine_pattern,
            max_displacement=0.1):
    """
    Combine noise events from pileup_eventWise with the events in base_eventWise.

    Parameters
    ----------
    base_eventWise : EventWise
        Signal data file with N events.
    pileup_eventWise : EventWise
        Noise data file, containing K MPI events.
    combine_pattern : list of N lists of ints
        Each of the N sublists contains integers 0 <= i < K
        indicating the indices of the MPI events
        which should be combined with each signal event.
    max_displacement : float
        max z displacemtn of pileup
        http://www.lpthe.jussieu.fr/~soyez/data/gsoyez_HDR_pileup.pdf

    Returns
    -------
    new_eventWise : EventWise
        Combined signal and noise file
    """
    base_eventWise.selected_index = None
    pileup_eventWise.selected_index = None
    # the base eventwise defiens the number of events
    try:
        num_events = len(base_eventWise.Parents)
    except AttributeError:
        assert len(base_eventWise.columns) == 0
        return base_eventWise
    assert num_events == len(combine_pattern),\
        f"Combine pattern length {len(combine_pattern)}" +\
        f" not sutable for base_eventWise length {num_events}"
    # two kinds of field, hyper parameters and regular columns
    used_hyperparams = [name for name in used_fields
                        if name in base_eventWise.hyperparameter_columns]
    used_columns = [name for name in used_fields
                    if name in base_eventWise.columns]
    # the new data will be collected in new columns
    new_data = {col: ak.to_list(getattr(base_eventWise, col))
                for col in used_columns}
    new_data["Is_pileup"] = [[False for p in particles]
                             for particles in base_eventWise.Px]
    new_hyper= {col: getattr(base_eventWise, col)
                for col in used_hyperparams}
    # some columns need adjusting so the barcodes do not overlap in events
    vertex_barcode_cols = [col for col in base_eventWise.columns
                           if "vertex_barcode" in col.lower()]
    particle_barcode_col = "Particle_barcode"
    z_position_col = "Z"
    index_columns = ["Parents", "Children"]
    unaltered_cols = [col for col in used_columns
                      if col not in vertex_barcode_cols + index_columns
                      and col != particle_barcode_col
                      and col != z_position_col
                      and hasattr(new_data[col][0], '__iter__')]
    for event_n, combine_here in enumerate(combine_pattern):
        if event_n % 10 == 0:
            print(f"{event_n/num_events:.0%}", end='\r')
        base_eventWise.selected_index = event_n
        lowest_vertex_barcode = np.min(base_eventWise.Vertex_barcode)
        highest_particle_barcode = np.max(base_eventWise.Particle_barcode)
        index_shift = len(base_eventWise.Parents)
        # go through the pileup to add to this event
        for combine_idx in combine_here:
            pileup_eventWise.selected_index = combine_idx
            # add the pileup label
            new_data["Is_pileup"][event_n] += [True for _ in pileup_eventWise.Px]
            # add the vertex columns
            vertex_shift = lowest_vertex_barcode
            for col in vertex_barcode_cols:
                shifted_data = ak.to_numpy(getattr(pileup_eventWise, col))
                # zero is a special case, leave it alone
                shifted_data[shifted_data != 0] += vertex_shift
                new_data[col][event_n] += shifted_data.tolist()
            lowest_vertex_barcode = np.min(new_data["Vertex_barcode"][event_n])
            # add the particle barcode
            particle_shift = highest_particle_barcode
            shifted_data = pileup_eventWise.Particle_barcode + particle_shift
            highest_particle_barcode = np.max(shifted_data)
            new_data["Particle_barcode"][event_n] += ak.to_list(shifted_data)
            # now shift the index columns
            for col in index_columns:
                shifted_data = ak.to_list(getattr(pileup_eventWise, col)
                                          + index_shift)
                new_data[col][event_n] += shifted_data
            index_shift += len(shifted_data)
            # change the z positions
            try:
                shifted_z = displace_vertices(getattr(pileup_eventWise,
                                                      z_position_col),
                                              max_displacement)
                new_data[z_position_col][event_n] += ak.to_list(shifted_z)
            except AttributeError:
                pass  # a dataset not having a Z column is fine
            # then all the unaltered cols
            for col in unaltered_cols:
                new_data[col][event_n] += ak.to_list(getattr(pileup_eventWise,
                                                             col))
    base_eventWise.selected_index = None
    pileup_eventWise.selected_index = None
    # make a new eventWise and return it
    new_path = os.path.join(base_eventWise.dir_name,
                            base_eventWise.save_name.replace('.parquet',
                                                             '_pileup.parquet'))
    hyperparameter_columns = sorted(new_hyper.keys())
    columns = sorted(new_data.keys())
    contents = {**new_hyper, **new_data}
    new_eventWise = Components.EventWise(new_path, columns=columns,
                                         hyperparameter_columns=hyperparameter_columns,
                                         contents=contents)
    new_eventWise.write()
    return new_eventWise
            

def sample_pileup(num_events, num_pileup_samples, mean_pileup_per_event):
    num_to_select = np.random.poisson(mean_pileup_per_event, num_events)
    sampling = []
    for n in num_to_select:
        if n <= num_pileup_samples:
            sample = np.random.choice(num_pileup_samples, n, replace=False)
        else:
            sample = np.random.choice(num_pileup_samples, n, replace=True)
        sampling.append(sample)
    return sampling


# http://www.lpthe.jussieu.fr/~soyez/data/gsoyez_HDR_pileup.pdf
def displace_vertices(z_values, max_displacement):
    """ The z vertex of a pileup interaction has some distribution
    Should be applied once for each pileup interaction.

    Parameters
    ----------
    z_values : array of floats
        z values prior to displacement
    max_displacement : float
        max z displacemtn of pileup
        http://www.lpthe.jussieu.fr/~soyez/data/gsoyez_HDR_pileup.pdf

    Returns
    : array of floats
        z values with displacement
    """
    displacement = (2*max_displacement*np.random.rand()
                    - max_displacement)
    return z_values + displacement


def add_pileup(base_eventWise, pileup_eventWise, mean_pileup_per_event):
    base_eventWise.selected_index = None
    num_events = len(base_eventWise.Parents)
    pileup_eventWise.selected_index = None
    num_pileup_samples = len(pileup_eventWise.Parents)
    sampling = sample_pileup(num_events, num_pileup_samples, mean_pileup_per_event)
    return combine(base_eventWise, pileup_eventWise, sampling)


