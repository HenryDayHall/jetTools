""" Module to remove pileup, both before and after jet formation """
from collections import defaultdict
from jet_tools.spectraljet import PDGNames, FormJets
import jet_tools
import awkward as ak
import numpy as np


def get_vertex_z(eventWise, indices):
    # make the hopeful assumption that vertex identification is perfect
    assert eventWise.selected_event is not None
    all_root_idxs = np.fromiter((i for i, parents in enumerate(eventWise.Parents)
                                 if len(parents) == 0), dtype=int)
    root_particles = [set() for _ in indices]
    list_indices = list(indices)
    root_set = set()
    for r_idx in all_root_idxs:
        location = None
        stack = [r_idx]
        while stack:
            next_r_idx = stack.pop()
            children = list(eventWise.Children[next_r_idx])
            stack += children
            if next_r_idx in indices:
                location = list_indices.index(next_r_idx)
                root_particles[location].add(r_idx)
        if location is not None:
            root_set.add(r_idx)
    root_set = sorted(root_set)
    root_particles = [sorted(roots) for roots in root_particles]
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
    if len(existing_idx_selection) == 0:
        # avoids any issues with empty input
        return existing_idx_selection
    if z_units.lower().strip() != 'mm':
        raise NotImplementedError(f"Need conversion to {z_units}")
    assert eventWise.selected_event is not None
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
    retain_mask = np.zeros_like(ak.to_numpy(label), dtype=bool)
    retain_stack = [*np.where((parent == -1)*(label != -1))[0]]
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


def get_base_name(jet_name, existing, z_cut, beta=0, r0=None):
    if existing:
        base_name = jet_name + "_PSEx"
    else:
        base_name = jet_name + "_PSCA"
    z_cut_string = f"{z_cut:.1f}".replace(".", "p")
    base_name += z_cut_string
    if beta != 0:
        beta_string = f"{beta:.1f}".replace(".", "p")
        base_name += "Beta" + beta_string
        r_string = f"{r0:.1f}".replace(".", "p")
        base_name += "R" + r_string
    return base_name


def add_softdrop_mask(eventWise, jet_name, z_cut, beta=0, r0=None,
                      existing=True, append=True, silent=False):
    """
    Make the specified softdrop mask and append it to the eventWise.
    

    Parameters
    ----------
    eventWise : EventWise
        data file with the particle data
    jet_name : string
        prefix of the relevent jet columns in the eventWise
    z_cut : float
        algorithm parameter, larger values lead to more cutting
    beta : float (optional)
        algorithm parameter, larger values mean more distance dependance
        If equal to 0 the algorithm becomes modified mass drop
        (Default = 0)
    r0 : float (optional)
        algorithm parameter, should be equal to jet radius
        only needed if beta != 0
    existing: bool (optional)
        Should the existing jet structure be used?
        Otherwise the jet will be reclustered using cambridge aachen.
        (Default = True)
    append: bool
        Write the mask, and related params straight to the eventWise,
        setting to False may be useful for batch runs.
        (Default = True)
    silent: bool
        Should print statemetns be suppressed?
        (Default = False)

    Returns
    -------
    hyperparameters: dict
        dictionary of hyperparameter content to be appended to the eventWise
        contains the parameters used for the mask
    columns: dict
        dictionary of content to be appended to the eventWise
        contains the mask

    """
    eventWise.selected_event = None
    if beta and r0 is None:
        if jet_name + "_DeltaR" in eventWise.hyperparameter_columns:
            r0 = getattr(eventWise, jet_name + "_DeltaR")
        else:  # havent thought of other ways to guess r0 yet
            raise NotImplementedError
    if not existing:
        ca_params = dict(DeltaR=np.inf, ExpofPTInput=0., PhyDistance='angular')
        cluster_params = dict(dict_jet_params=ca_params, run=True)
    mask = []
    labels = getattr(eventWise, jet_name + "_Label")
    n_events = len(labels)
    if existing:
        # if we set distance to an indexable infinite None we can replace it
        # when desired
        distance = defaultdict(lambda: None)
    else:
        distance = None
    for event_n, event_label in enumerate(labels):
        if not silent and event_n % 100 == 0:
            print(f"{event_n/n_events:.0%}", end='\r', flush=True)
        event_mask = []
        mask.append(event_mask)
        eventWise.selected_event = event_n
        if existing:
            parent = getattr(eventWise, jet_name + "_Parent")
            pt = getattr(eventWise, jet_name + "_PT")
            if beta:
                distance = getattr(eventWise, jet_name + "_JoinDistance")
            for jet_n, jet_label in enumerate(event_label):
                event_mask.append(softdrop_from_tree(jet_label, parent[jet_n],
                                                     pt[jet_n], z_cut, beta,
                                                     r0, distance[jet_n]))
        else:
            label = getattr(eventWise, jet_name + "_Label")
            energy = getattr(eventWise, jet_name + "_Energy")
            px = getattr(eventWise, jet_name + "_Px")
            py = getattr(eventWise, jet_name + "_Py")
            pz = getattr(eventWise, jet_name + "_Pz")
            pt = getattr(eventWise, jet_name + "_PT")
            rapidity = getattr(eventWise, jet_name + "_Rapidity")
            phi = getattr(eventWise, jet_name + "_Phi")
            child1 = getattr(eventWise, jet_name + "_Child1")
            for jet_n, leaf_mask in enumerate(child1 == -1):
                jet = FormJets.GeneralisedKT.from_kinematics(
                    energy[jet_n][leaf_mask], px[jet_n][leaf_mask],
                    py[jet_n][leaf_mask], pz[jet_n][leaf_mask],
                    pt[jet_n][leaf_mask], rapidity[jet_n][leaf_mask],
                    phi[jet_n][leaf_mask], **cluster_params)
                if beta:
                    distance = jet.JoinDistance
                # this will include many labels that are not part of
                # the orginal clustering, but the leaves are the same
                new_labels = jet.Label
                ca_mask = softdrop_from_tree(new_labels, jet.Parent, jet.PT,
                                             z_cut, beta, r0, distance)
                old_leaves = label[jet_n][leaf_mask]
                undropped_leaves = new_labels[ca_mask * (jet.Child1 == -1)]
                undropped_old_leaves = old_leaves[undropped_leaves]
                # we don't have a garantee that the order is the same
                original_mask = np.isin(ak.to_numpy(label[jet_n]),
                                        ak.to_numpy(undropped_old_leaves))
                event_mask.append(original_mask)
    base_name = get_base_name(jet_name, existing, z_cut, beta, r0)
    z_cut_name = base_name + "ZCut"
    beta_name = base_name + "Beta"
    r0_name = base_name + "R0"
    hyperparameters = {z_cut_name: z_cut, beta_name: beta, r0_name: r0}
    mask_name = base_name + "Mask"
    content = {mask_name: mask}
    if append:
        eventWise.append_hyperparameters(**hyperparameters)
        eventWise.append(**content)
    eventWise.selected_event = None
    return hyperparameters, content


def get_filtered_name(mask_name):
    jet_name, suffix = mask_name.split('_', 1)
    mask_key = suffix.replace("Mask", "")
    new_name = jet_name.replace('Jet', mask_key + 'Jet')
    return new_name, jet_name


def get_unfiltered_name(jet_name):
    prefix = jet_name.split("PS", 1)[0]
    return prefix + "Jet"


def filter_with_mask(eventWise, mask_name, append=True):
    new_name, jet_name = get_filtered_name(mask_name)
    eventWise.selected_event = None

    # copy the hyper parameters
    hyperparameters = {}
    # not all jets have all input parameters,
    # so filter for what really exists
    for suffix in FormJets.get_jet_input_params():
        name = jet_name + '_' + suffix
        if name in eventWise.hyperparameter_columns:
            hyperparameters[new_name + '_' + suffix] = getattr(eventWise, name)

    # not to copy the parameters
    ps_mask = getattr(eventWise, mask_name)
    jet_ints = ['_' + name for name in
                FormJets.Clustering.int_columns]
    label_column = FormJets.Clustering.int_columns.index("Label")
    jet_floats = ['_' + name for name in
                  FormJets.Clustering.float_columns]
    child_ps_mask = ps_mask * getattr(eventWise, jet_name + "_Child1") == -1
    # don't cut corners, make it using proper jets....
    content = {new_name + suffix: [[] for _ in child_ps_mask]
               for suffix in jet_ints + jet_floats}
    for event_n, event_mask in enumerate(child_ps_mask):
        eventWise.selected_event = event_n
        # thses are only the floats that have passed the mask
        event_floats = [ak.to_numpy(ak.flatten(getattr(
                        eventWise, jet_name + suffix)[event_mask]))
                        for suffix in jet_floats]
        event_floats = np.vstack(event_floats).T
        # the labels need to be preserved
        event_ints = -np.ones((len(event_floats),
                              len(FormJets.Clustering.int_columns)))
        event_labels = getattr(eventWise, jet_name + "_Label")[event_mask]
        event_ints[:, label_column] = ak.flatten(event_labels)
        # now make a partitional jet of these values
        jets = FormJets.ManualPartitional((event_ints, event_floats))
        # and make it cluster like the real jets
        for jet_n, labels in enumerate(event_labels):
            jets.create_jet(ak.to_list(labels))
        # split the partitional object, and read out the created values
        for jet in jets.split():
            mask = jet.Label != -1
            for suffix in jet_ints + jet_floats:
                new_content = getattr(jet, suffix[1:])[mask]
                content[new_name + suffix][event_n].append(new_content)
    eventWise.selected_event = None

    if append:
        eventWise.append_hyperparameters(**hyperparameters)
        eventWise.append(**content)
    return hyperparameters, content

