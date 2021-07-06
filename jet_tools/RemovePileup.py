""" Module to remove pileup, both before and after jet formation """
from jet_tools import PDGNames, FormVertices
import awkward as ak
import numpy as np


def get_vertex_z(eventWise, indices):
    # make the hopeful assumption that vertex identification is perfect
    assert eventWise.selected_index is not None
    root_particles = []
    root_set = set()
    for idx in indices:
        stack = [idx]
        roots_here = set()
        while stack:
            next_idx = stack.pop()
            parents = list(eventWise.Parents[next_idx])
            stack += parents
            if not parents:
                roots_here.add(next_idx)
                root_set.add(next_idx)
        root_particles.append(sorted(roots_here))
    root_set = sorted(root_set)
    root_barcodes = ak.to_numpy(eventWise.Start_vertex_barcode[root_set])
    all_barcodes = ak.to_numpy(eventWise.Vertex_barcode)
    sorted_barcodes = np.argsort(all_barcodes)
    vertex_sort_idxs = np.searchsorted(all_barcodes, root_barcodes,
                                       side='left', sorter=sorted_barcodes)
    vertex_idxs = sorted_barcodes[vertex_sort_idxs]
    vertex_zs = eventWise.Z[vertex_idxs]
    # now average over the roots of each particle
    indices_mean_z = np.empty(len(indices))
    root_set = np.array(root_set)
    for i, roots in enumerate(root_particles):
        idx_in_root_set = np.searchsorted(root_set, roots)
        indices_mean_z[i] = np.mean(vertex_zs[idx_in_root_set])
    return indices_mean_z


def charged_indices(pids):
    """ Indicate charged tracks which can have their vertices reconstructed.

    Parameters
    ----------
    pids : listlike of int
        monte carlo particle ids of the particles;
        https://pdg.lbl.gov/2007/reviews/montecarlorpp.pdf
    """
    identifier = PDGNames.Identities()
    indices = [i for i, pid in enumerate(pids) if identifier.charges[pid]]
    return indices


def filter_pileup(eventWise, current_index_selection,
                  vertex_resolution_mm=75e-3, z_units='mm'):
    """ Filter charged pileup tracks.j

    before jet formation, chagred pileup tracks are removed acording to their
    vertex locaiton
    https://iopscience.iop.org/article/10.1088/1742-6596/523/1/012033/pdf
    z resolution of cms is about 75 micro meters
    https://arxiv.org/pdf/1405.6569.pdf

    Parameters
    ----------
    """
    if z_units.lower().strip() != 'mm':
        raise NotImplementedError(f"Need conversion to {z_units}")
    assert eventWise.selected_index is not None
    pids = eventWise.MCPID[current_index_selection]
    charged = np.array(current_index_selection)[charged_indices(pids)]
    zs = get_vertex_z(eventWise, charged)
    is_pileup = charged[np.abs(zs) > vertex_resolution_mm]
    current_index_selection = [i for i in current_index_selection if
                               i not in is_pileup]
    return current_index_selection
    
