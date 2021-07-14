""" Compare physical properties of jets and showers """
import os
import scipy.spatial
import awkward as ak
from matplotlib import pyplot as plt
import numpy as np
from jet_tools import FormShower, TrueTag, FormJets, Components, PlottingTools
import jet_tools


def width(linear, cyclic):
    """
    Get the width of the widest point of the convex hull of the points.

    Parameters
    ----------
    linear : array of floats
        Coordinates in the linear dimension
        of the points in the convex hull.
        Presumably this is the rapidity dimension.
    cyclic : array of floats
        Coordinates in the cyclic dimension
        of the points in the convex hull.
        Presumably this is the phi dimension.

    Returns
    -------
    : float
        Width of the widest measurment of the convex hull.

    """
    if len(linear) < 2:
        return 0.
    # will need numpy features, so ensure everything is np
    cyclic = ak.to_numpy(cyclic)
    linear = ak.to_numpy(linear)
    cyclic_x = np.mean(np.cos(cyclic))
    cyclic_y = np.mean(np.sin(cyclic))
    mean_cyclic = np.arctan2(cyclic_y, cyclic_x)
    # then move all the cordinates so that the mean cyclic is 0
    cyclic_shift = cyclic - mean_cyclic
    cyclic_shift[cyclic_shift < -np.pi] += 2*np.pi
    cyclic_shift[cyclic_shift > np.pi] -= 2*np.pi
    cyclic_distances =\
        scipy.spatial.distance.pdist(cyclic_shift.reshape((-1, 1)),
                                     metric='sqeuclidean')
    linear_distances =\
        scipy.spatial.distance.pdist(linear.reshape((-1, 1)),
                                     metric='sqeuclidean')
    total_distances2 = cyclic_distances + linear_distances
    return np.sqrt(np.max(total_distances2))


def decendants_width(eventWise, *root_idxs, only_visible=True):
    """
    Get the width of the particals showered from the specified roots.

    Parameters
    ----------
    eventWise : EventWise
        object containting particle data

    *root_idxs : floats
        integers specifying the locations in the eventWise of
        the root particles of the shower

    only_visible : bool
        should only particles in eventWise.JetInputs_SourceIdx
        be used to measure the width?

    Returns
    -------
    : float
        width of the shower

    """
    assert eventWise.selected_index is not None
    decendants = list(FormShower.descendant_idxs(eventWise, *root_idxs))
    # select only the visible objects
    if only_visible:
        decendants = [d for d in decendants if d in
                      eventWise.JetInputs_SourceIdx]
    rapidity = eventWise.Rapidity
    phi = eventWise.Phi
    dwidth = width(rapidity[decendants], phi[decendants])
    return dwidth


def append_tag_shower_widths(eventWise, silent=True):
    """
    Calculate the widths of showers from the tag particles and 
    save the results in the eventWise.

    Parameters
    ----------
    eventWise : EventWise
        object containting particle data

    silent : bool
        should progress be printed?
         (Default value = True)

    """
    if "TagIndex" not in eventWise.columns:
        TrueTag.add_tag_particles(eventWise, silent=silent)
    eventWise.selected_index = None
    name = "TagWidth"
    n_events = len(eventWise.TagIndex)
    widths = list(getattr(eventWise, name, []))
    start_point = len(widths)
    if start_point >= n_events:
        print("Finished")
        return True
    end_point = n_events
    if not silent:
        print(f" Will stop at {100*end_point/n_events}%")
    for event_n in range(start_point, end_point):
        if event_n % 10 == 0 and not silent:
            print(f"{100*event_n/n_events}%", end='\r', flush=True)
        if os.path.exists("stop"):
            print(f"Completed event {event_n-1}")
            break
        eventWise.selected_index = event_n
        tag_idxs = eventWise.TagIndex
        widths_here = [decendants_width(eventWise, idx) for idx in tag_idxs]
        widths.append(widths_here)
    widths = ak.from_iter(widths)
    eventWise.append(**{name: widths})


def append_tag_jet_widths(eventWise, jet_name, signal_only=False, silent=True):
    """
    Calculate the widths of jets from the tag particles and 
    save the results in the eventWise.

    Parameters
    ----------
    eventWise : EventWise
        object containting particle data

    jet_name : string
        name of the jet in the eventWise

    signal_only : bool
        should only particles from the tag contribute to the width of the jet?

    silent : bool
        should progress be printed?
         (Default value = True)
    """
    eventWise.selected_index = None
    if signal_only and "DetectableTag_Leaves" not in eventWise.columns:
        TrueTag.add_detectable_fourvector(eventWise)
    if signal_only:
        name = jet_name + "_TagSigWidth"
    else:
        name = jet_name + "_TagWidth"
    n_events = len(eventWise.DetectableTag_Leaves)
    widths = list(getattr(eventWise, name, []))
    start_point = len(widths)
    if start_point >= n_events:
        print("Finished")
        return True
    end_point = n_events
    if not silent:
        print(f" Will stop at {100*end_point/n_events}%")
    for event_n in range(start_point, end_point):
        if event_n % 10 == 0 and not silent:
            print(f"{100*event_n/n_events}%", end='\r', flush=True)
        if os.path.exists("stop"):
            print(f"Completed event {event_n-1}")
            break
        eventWise.selected_index = event_n
        # find the tagged particles
        tagged = [i for i, t in enumerate(getattr(eventWise, jet_name+"_Tags"))
                  if len(t)]
        if not tagged:
            widths.append([])
            continue
        # obtain the leaf particles
        is_leaf = getattr(eventWise, jet_name + "_Child1")[tagged] == -1
        if signal_only:
            source_idx = eventWise.JetInputs_SourceIdx
            detectable = eventWise.DetectableTag_Leaves
            input_idxs = getattr(eventWise, jet_name+"_InputIdx")[tagged]
            signal = ak.from_iter([[False if idx >= len(source_idx)  # not signal if not source
                                        else source_idx[idx] in detectable
                                        for idx in jet]
                                       for jet in input_idxs])
            is_leaf = is_leaf*signal
        rapidity = getattr(eventWise, jet_name + "_Rapidity")[tagged][is_leaf]
        phi = getattr(eventWise, jet_name + "_Phi")[tagged][is_leaf]
        widths_here = [width(r, p) for r, p in zip(rapidity, phi)]
        widths.append(widths_here)
    widths = ak.from_iter(widths)
    eventWise.append(**{name: widths})


def plot_jet_v_shower(eventWise, jet_name, silent=False, colour='PT', ax=None, signal_only=False):
    """
    Plot the widths of the shower vs the jet.

    Parameters
    ----------
    eventWise : EventWise
        object containting particle data

    jet_name : string
        name of the jet in the eventWise

    silent : bool
        should progress be printed?
         (Default value = True)
    
    colour : string
        variable used to colour the points
         (Default value = 'PT')

    signal_only : bool
        should only particles from the tag contribute to the width of the jet?

    Returns
    -------
    jet_widths : array of float
        the width of each jet
        
    shower_widths : array of float
        the width of each shower

    colour_var : array of float
        the value of the colour var for each tag

    """
    eventWise.selected_index = None
    n_events = len(eventWise.MCPID)
    shower_name = "TagWidth"
    if shower_name not in eventWise.columns:
        append_tag_shower_widths(eventWise, silent=False)
    if signal_only:
        jet_wname = jet_name + "_TagSigWidth"
    else:
        jet_wname = jet_name + "_TagWidth"
    if jet_wname not in eventWise.columns:
        append_tag_jet_widths(eventWise, jet_name, signal_only=signal_only, silent=False)
    jet_widths, shower_widths = [], []
    colour_var = []
    end_point = n_events
    if not silent:
        print(f" Will stop at {100*end_point/n_events}%")
    for event_n in range(end_point):
        if event_n % 10 == 0 and not silent:
            print(f"{100*event_n/n_events}%", end='\r', flush=True)
        eventWise.selected_index = event_n
        # add the jet widths directly
        jet_widths_here = getattr(eventWise, jet_wname)
        n_jets_here = len(jet_widths_here)
        if colour == 'Event Energy':
            colour_var += n_jets_here*[np.sum(eventWise.JetInputs_Energy)]
        jet_widths += jet_widths_here.tolist()
        # some sorting is needed to add the shower widths
        tags = getattr(eventWise, jet_name + "_Tags")
        # use only the shoer widths that corrispond to tagged jets
        for jet_n, ts in enumerate(tags):
            if len(ts) == 0:
                continue
            quarks_in_jet = TrueTag.tags_to_quarks(eventWise, ts)
            # this is not relyably the last quark
            if len(quarks_in_jet) == 0:
                raise RuntimeError
            if not set(quarks_in_jet).issubset(eventWise.TagIndex):
                raise RuntimeError
            if colour == 'PT':
                input_root = getattr(eventWise, jet_name + "_RootInputIdx")[jet_n, 0]
                jet_root = getattr(eventWise, jet_name + "_InputIdx")[jet_n] == input_root
                colour_var.append(getattr(eventWise, jet_name + "_PT")[jet_n, jet_root][0])
            if colour == 'track multiplicity':
                child1 = getattr(eventWise, jet_name + "_Child1")[jet_n]
                colour_var.append(np.sum(child1 == -1))
            # if there is more than one tag calculate the width of the combined decendants
            if len(quarks_in_jet) > 1:
                shower_widths.append(decendants_width(eventWise, *quarks_in_jet))
            else:  # find the width in existing shower widths
                shower_mask = eventWise.TagIndex == quarks_in_jet[0]
                shower_widths.append(eventWise.TagIndex[shower_mask][0])
    if ax is None:
        fig, ax = PlottingTools.discribe_jet(eventWise, jet_name)
    scatter = ax.scatter(shower_widths, jet_widths, c=colour_var, alpha=0.1, linewidth=0, label=jet_name)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(colour)
    ax.set_xlabel("Shower width in deltaR")
    if signal_only:
        ax.set_ylabel("Found signal width in deltaR")
    else:
        ax.set_ylabel("Jet width in deltaR")
    #plt.title("Width of shower vs width of jet")
    #plt.show()
    return jet_widths, shower_widths, colour_var


# ghost particle tricks

def create_jet_internals(energy, px, py, pz, rapidity, phi):
    """ For a requested set of particle 4 momentum, rapidity, and phi
    create the list structure that would be needed to place those particles
    into FormJets.PseudoJet object

    Parameters
    ----------
    energy : array of floats
        List of energy values of the the desired particles
    px : array of floats
        List of px values of the the desired particles
    py : array of floats
        List of py values of the the desired particles
    pz : array of floats
        List of pz values of the the desired particles
    rapidity : array of floats
        List of rapidity values of the the desired particles
    phi : array of floats
        List of phi values of the the desired particles

    Returns
    -------
    particle_inputidxs : numpy array of ints
        the InputIdx given to the new particles, will always be < -1
    new_ints : list of list of ints
        the list of list of ints for the new particles,
        in the same format as in FormJets.PseudoJet._ints
    new_floats : list of list of floats
        the list of list of floats for the new particles,
        in the same format as in FormJets.PseudoJet._floats
    
    """
    # jets.int_columns = 
    #["Pseudojet_InputIdx",
    # "Pseudojet_Parent", "Pseudojet_Child1", "Pseudojet_Child2",
    # "Pseudojet_Rank"]
    # jets.float_columns = 
    #["Pseudojet_PT",
    # "Pseudojet_Rapidity",
    # "Pseudojet_Phi",
    # "Pseudojet_Energy",
    # "Pseudojet_Px",
    # "Pseudojet_Py",
    # "Pseudojet_Pz",
    # "Pseudojet_JoinDistance",
    # "Pseudojet_Size"]
    # check the jet interals have the shape you expected
    num_ints = 5
    # give the particles a set of inputidxs that are negative
    num_additions = px.shape[0]
    particle_inputidxs = np.arange(-2, -num_additions - 2, -1)
    #particle_inputidxs = np.arange(num_additions) + 10000
    new_ints = [[i] + [-1]*(num_ints-1) for i in particle_inputidxs]
    # work out the float values
    _, pt = Components.pxpy_to_phipt(px, py)
    new_floats = [pt, rapidity, phi, energy, px, py, pz,
                  np.zeros(num_additions),  # Join distance
                  np.ones(num_additions)]  # Size
    new_floats = list(map(list, zip(*new_floats)))
    # recreating jets from scratch might be safer....
    return particle_inputidxs, new_ints, new_floats


#def add_particles_to_jets(jets, new_ints, new_floats, massless_additions=True):
#    """ Given a set of inputs in the list structure needed to place 
#    into FormJets.PseudoJet object, and a jets object that inherits
#    from FormJets.PseudoJet, add the new particles
#
#    Parameters
#    ----------
#    jets : FormJets.PseudoJet
#        preexisting jets to add particles to
#    new_ints : list of list of ints
#        the list of list of ints for the new particles,
#        in the same format as in FormJets.PseudoJet._ints
#    new_floats : list of list of floats
#        the list of list of floats for the new particles,
#        in the same format as in FormJets.PseudoJet._floats
#    
#    Returns
#    -------
#    jets : FormJets.PseudoJet
#        jets with added particles
#    """
#    if jets.from_PseudoRapidity and not massless_additions:
#        # rapidity and pseudorapidity should be the same for massless particles
#        pt = np.fromiter((row[0] for row in new_floats),
#                         dtype=float)
#        pz = np.fromiter((row[6] for row in new_floats),
#                         dtype=float)
#        theta = Components.ptpz_to_theta(pt, pz)
#        rapidity_var = Components.theta_to_pseudorapidity(theta)
#        for i in range(len(new_floats)):
#            new_floats[i][1] = rapidity_var[i]
#    jets._ints += new_ints
#    jets._floats += new_floats
#    # recalculate some things
#    jets.event_mass = jets._get_event_mass()
#    jets.currently_avalible = jets._get_currently_avalible()
#    jets._set_distances()
#    return jets


def generate_ghosts(spacing):
    """ Generate the kinematics of a set of ghost particles

    Parameters
    ----------
    spacing : float
        the spacing of the grid

    Returns
    -------
    energy : iterable of floats
        List of energy values of the the desired particles
    px : iterable of floats
        List of px values of the the desired particles
    py : iterable of floats
        List of py values of the the desired particles
    pz : iterable of floats
        List of pz values of the the desired particles
    rapidity : iterable of floats
        List of rapidity values of the the desired particles
    phi : iterable of floats
        List of phi values of the the desired particles
    
    """
    phi = np.arange(-np.pi, np.pi, spacing)
    px = np.cos(phi)
    py = np.sin(phi)
    rapidity = np.arange(-2.5, 2.5, spacing)
    pz = 2*np.arctan(np.exp(-rapidity))
    energy = np.sqrt(3)  # make them massless
    # now make a grid
    repeat_rapidity = len(phi)
    repeat_phi = len(rapidity)
    pz, rapidity = np.repeat(pz, repeat_rapidity),\
                   np.repeat(rapidity, repeat_rapidity)
    px, py, phi = np.tile(px, repeat_phi),\
                  np.tile(py, repeat_phi),\
                  np.tile(phi, repeat_phi)
    energy = np.full_like(pz, energy)
    # now make them low momentum
    delta = 1e-20
    px *= delta
    py *= delta
    pz *= delta
    energy *= delta
    return energy, px, py, pz, rapidity, phi


def clustering_with_ghosts(clustering_algorithm, spacing):
    """ Alter the clustering algorithm so that the init
    method also adds ghost particles. It can then be used as before.

    Parameters
    ----------
    clustering_algorithm : class inheriting from FormJets.PseudoJet
        the clustering algorithm to be modified.
    spacing : float
        the spacing of the grid

    Returns
    -------
    particle_inputidxs : numpy array of ints
        the InputIdx given to the new particles, will always be negative
    clustering_algorithm : class inheriting from FormJets.PseudoJet
        the modified clustering algorithm
    
    """
    particles = generate_ghosts(spacing)
    particle_inputidxs, new_ints, new_floats = create_jet_internals(*particles)
    
    class GhostCluster(clustering_algorithm):
        def __init__(self, *args, **kwargs):
            # if the ints and floats are specified then
            # this jet is calling itself from split
            if 'ints_floats' not in kwargs:
                # if assign has been called, need to block it and call later
                assign = kwargs.get('assign', False)
                kwargs['assign'] = False
                # now do normal init
                super().__init__(*args, **kwargs)
                # using the ints and floats generated here, init again
                # it's very important to make a copy of new_ints and new_floats, 
                # or the behavior will be weird as fuck
                ints = self._ints + [row[:] for row in new_ints]
                floats = self._floats + [row[:] for row in new_floats]
                kwargs['ints_floats'] = (ints, floats)
                kwargs['assign'] = assign
            super().__init__(*args, **kwargs)
    return particle_inputidxs, GhostCluster


def extract_particles_from_tree(labels, old_parents, old_child1, old_child2,
                                to_extract):
    """ Given a binary tree, remove some leaf nodes, and then create a new binary tree.

    Parameters
    ----------
    labels : list of int
        integers by which the objects are refered
    old_parents : list of int
        parent of each object, -1 if root
    old_child1 : list of int
        one child of each object, -1 if leaf
    old_child2 : list of int
        other child of each object, -1 if leaf
    to_extract : list of int
        list of labels of the leaves that need deleting

    Returns
    -------
    keep_mask : numpy array of bool
        mask indicating which parts of the original tree have been retained
    new_parents : list of int
        parent of each object, -1 if root
    new_child1 : list of int
        one child of each object, -1 if leaf
    new_child2 : list of int
        other child of each object, -1 if leaf
    """
    new_parents = list(old_parents)
    new_child1 = list(old_child1)
    new_child2 = list(old_child2)
    ghost_stack = list(set(to_extract).intersection(labels))
    keep_indices = list(range(len(labels)))
    while ghost_stack:
        next_ghost = ghost_stack.pop()
        ghost_index = labels.index(next_ghost)
        keep_indices.remove(ghost_index)
        ghost_parent = new_parents[ghost_index]
        if ghost_parent == -1:
            # got to the root!
            continue
        # in the end the parent needs removing too
        ghost_parent_index = labels.index(ghost_parent)
        # if the other child a ghost?
        other_is_child1 = new_child1[ghost_parent_index] != next_ghost
        other_child = (new_child1[ghost_parent_index] if other_is_child1
                       else new_child2[ghost_parent_index])
        other_child_is_ghost = other_child in ghost_stack
        other_child_index = labels.index(other_child)
        if other_child_is_ghost:
            keep_indices.remove(other_child_index)
            # the parent is a ghost parent
            ghost_stack.remove(other_child)
            ghost_stack.append(ghost_parent)
        else:
            keep_indices.remove(ghost_parent_index)
            # the parent is part real,
            # need to skip through
            grandparent = new_parents[ghost_parent_index]
            new_parents[other_child_index] = grandparent
            # we only need to go back down if this vertex is not the root
            if grandparent != -1:
                grandparent_index = labels.index(grandparent)
                parent_is_child1 = new_child1[grandparent_index] == ghost_parent
                if parent_is_child1:
                    new_child1[grandparent_index] = other_child
                else:
                    new_child2[grandparent_index] = other_child
    # now filter the new lists
    new_child1 = [new_child1[i] for i in keep_indices]
    new_child2 = [new_child2[i] for i in keep_indices]
    new_parents = [new_parents[i] for i in keep_indices]
    keep_mask = np.zeros(len(labels), dtype=bool)
    keep_mask[keep_indices] = True
    return keep_mask, new_parents, new_child1, new_child2


def remove_particles_from_jets(eventWise, particle_inputidxs, prefix="Ghost",
                               silent=False):
    """ Assume that some of the jets in the eventWise contain ghost particles.
    Rewrite the eventwise to create seperate ghost lists.
    These particles must appear in all events.
    """
    jet_names = FormJets.get_jet_names(eventWise)
    new_content = {}
    remove_cols = []
    particle_inputidxs = set(particle_inputidxs)
    for jet_name in jet_names:
        if jet_name.startswith(prefix):
            continue
        print(jet_name)
        eventWise.selected_index = None
        # some columns
        input_col = jet_name + "_InputIdx"
        input_idxs = getattr(eventWise, input_col)
        # check this jet actually contains ghosts
        set_event_0 = set(ak.flatten(input_idxs[0]))
        if not set_event_0.intersection(particle_inputidxs):
            continue
        # else it contins ghosts and we should rewrite this
        # non trivial columns that need fixing
        parent_col = jet_name + "_Parent"
        child1_col = jet_name + "_Child1"
        child2_col = jet_name + "_Child2"
        old_parents = getattr(eventWise, parent_col)
        old_child1 = getattr(eventWise, child1_col)
        old_child2 = getattr(eventWise, child2_col)
        num_events = len(input_idxs)
        new_parents = [[] for _ in range(num_events)]
        new_child1 = [[] for _ in range(num_events)]
        new_child2 = [[] for _ in range(num_events)]
        # here is a full list of columns that will change
        remove_here = [name for name in eventWise.columns
                       if name.startswith(jet_name)]
        remove_cols += remove_here
        # a subset of these just need to be moved around
        trivial = [name for name in remove_here
                   if "Parent" not in name and "Child" not in name]
        # now go throught he events, to sort of the Parent and Child relations
        # make two masks, soem things are neither ghosts not real
        # they are the combinations of ghost and real
        ghosts = [[] for _ in range(num_events)]
        ghost_free = [[] for _ in range(num_events)]
        for event_n in range(num_events):
            print(f"{event_n/num_events:.0%}", end='\r')
            num_jets = len(input_idxs[event_n])
            for jet_n in range(num_jets):
                ghost_mask = [i in particle_inputidxs 
                              for i in input_idxs[event_n, jet_n]]
                ghosts[event_n].append(ghost_mask)
                try:
                    keep_mask, parents, child1, child2 =\
                        extract_particles_from_tree(list(input_idxs[event_n, jet_n]),
                                                    old_parents[event_n, jet_n],
                                                    old_child1[event_n, jet_n],
                                                    old_child2[event_n, jet_n],
                                                    particle_inputidxs)
                except:
                    jet_tools.st()
                ghost_free[event_n].append(keep_mask)
                new_parents[event_n].append(parents)
                new_child1[event_n].append(child1)
                new_child2[event_n].append(child2)
        # now the hard parts are sorted
        new_content[parent_col] = new_parents
        new_content[child1_col] = new_child1
        new_content[child2_col] = new_child2
        ghosts = ak.from_iter(ghosts)
        ghost_free = ak.from_iter(ghost_free)
        # now deal with the trivial quantities
        # put the jets without ghosts in
        for name in trivial:
            values = getattr(eventWise, name)
            try:
                new_content[name] = values[ghost_free]
            except ValueError:
                # this isn't a per-track variable
                # we can ignore it
                remove_cols.remove(name)
                trivial.remove(name)
            else:
                # put the ghost lists in
                new_content[prefix + name] = values[ghosts]
                # if the ghost_free worked, this really should work
        # ghosts don't need parents or children
    for name in remove_cols:
        eventWise.remove(name)
    eventWise.append(**new_content)


def cluster_multiapply_with_ghosts(eventWise, cluster_algorithm, dict_jet_params={},
                       jet_name=None, batch_length=100, silent=False, spacing=0.1):
    """
    Apply a clustering algorithm to many events, 
    also incluse ghost particles to get jet areas.

    Parameters
    ----------
    eventWise : EventWise
        data file with inputs, results are also written here
    cluster_algorithm: callable
        function or class that will create the jets
    dict_jet_params : dict
        dictionary of input parameters for clustering settings
        (Default value = {})
    jet_name : string
        Prefix name for the jet in eventWise
        (Default value = None)
    batch_length : int
        numebr of events to process
        (Default value = 100)
    silent : bool
        should print statments indicating progrss be suppressed?
        useful for running in parallel
        (Default value = False)
    spacing : float
        spacing of the ghost particles
        (Default value = 0.1)

    Returns
    -------
    : bool
        All events in the eventWise have been clustered

    """
    particle_inputidxs, cluster_algorithm = clustering_with_ghosts(cluster_algorithm, spacing)
    clustered = FormJets.cluster_multiapply(eventWise=eventWise,
                                            cluster_algorithm=cluster_algorithm,
                                            dict_jet_params=dict_jet_params,
                                            jet_name=jet_name,
                                            batch_length=batch_length,
                                            silent=silent)
    if not silent:
        print("Clustering finished, removing ghosts")
    remove_particles_from_jets(eventWise, particle_inputidxs, silent=silent)
    return clustered

