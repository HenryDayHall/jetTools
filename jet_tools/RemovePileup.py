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


def filter_pileup(eventWise, existing_idx_selection,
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
    pids = eventWise.MCPID[existing_idx_selection]
    charged = np.array(existing_idx_selection)[charged_indices(pids)]
    zs = get_vertex_z(eventWise, charged)
    is_pileup = charged[np.abs(zs) > vertex_resolution_mm]
    existing_idx_selection = [i for i in existing_idx_selection if
                              i not in is_pileup]
    return existing_idx_selection


def softdrop_from_tree(label, parent, pt, z_cut,
                       beta=0, r0=None, distance=None):
    """ Create a mask that shows the particles that would be retained
    by softdrop for a given tree.

    Parameters
    ----------
    label : array of int (n,)
        labels identifying the particles in the tree
    parent : array of int (n,)
        label of the parent of each particles in the tree
        -1 for the the root
    pt : array of float (n,)
        pt of each particles in the tree
    z_cut : float
        algorithm parameter, larger values lead to more cutting
    beta : float (optional)
        algorithm parameter, larger values mean more distance dependance
        If equal to 0 the algorithm becomes modified mass drop
        (Default = 0)
    r0 : float (optional)
        algorithm parameter, should be equal to jet radius
        only needed if beta != 0
    distance : array of float (n,) (optional)
        join distance of the children of each particle in the tree
        only needed if beta != 0

    Returns
    -------
    retain_mask : array of bool (n,)
        the entries that pass the softdrop
    """
    if beta:
        assert r0 is not None
        assert distance is not None
    retain_mask = np.zeros_like(label, dtype=bool)
    retain_stack = [*np.where(parent == -1)[0]]
    while retain_stack:
        idx = retain_stack.pop()
        # if it was on the retain stack we keep it
        retain_mask[idx] = True
        # find the children
        children_idx = np.where(parent == label[idx])[0].tolist()
        if len(children_idx):  # otherwise reached a leaf
            # making this unpacking serves the double purpoise
            # of enusing thee are exactly 2 elements
            pt1, pt2 = pt[children_idx]
            lhs = min(pt1, pt2)/(pt1 + pt2)
            if beta:
                # the relevent distance is the parents join distance
                rhs = z_cut*(distance[idx]/r0)**beta
            else:
                rhs = z_cut
            if lhs > rhs:  # continue deslcutering
                retain_stack += children_idx
            else:
                retain_stack.append(children_idx[int(pt2 > pt1)])
    return retain_mask






