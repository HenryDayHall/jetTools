""" Compare physical properties of jets and showers """
import awkward as ak
import numpy as np
np.random.seed(1)  # 1 
from jet_tools import Components
from jet_tools import FormJetsv2 as FormJets
import jet_tools

def create_jet_internals(energy, px, py, pz,
                         rapidity=None, phi=None, labels=None):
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
    rapidity : array of floats (optional)
        List of rapidity values of the the desired particles
    phi : array of floats (optional)
        List of phi values of the the desired particles
    labels : array of ints (optional)
        List of labels to give the new particles,
        if not given negative numbers below -2 will be assigned

    Returns
    -------
    labels : numpy array of ints
        the Label given to the new particles
    new_ints : list of list of ints
        the list of list of ints for the new particles,
        in the same format as in the input to FormJets.Agglomerative
    new_floats : list of list of floats
        the list of list of floats for the new particles,
        in the same format as in the input to FormJets.Agglomerative
    
    """
    # jets.int_columns = 
    #["Pseudojet_Label",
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
    # give the particles a set of labels that are negative
    num_additions = px.shape[0]
    if labels is None:
        labels = np.arange(-2, -num_additions - 2, -1)
    new_ints = [[i] + [-1]*(num_ints-1) for i in labels]
    if phi is None:
        phi, pt = Components.pxpy_to_phipt(px, py)
    else:
        _, pt = Components.pxpy_to_phipt(px, py)
    if rapidity is None:
        rapidity = Components.ptpze_to_rapidity(pt, pz, energy)
    # work out the float values
    new_floats = [pt, rapidity, phi, energy, px, py, pz,
                  np.zeros(num_additions),  # Join distance
                  np.ones(num_additions)]  # Size
    new_floats = list(map(list, zip(*new_floats)))
    return labels, new_ints, new_floats


def generate_ghost_grid(spacing):
    """ Generate the kinematics of a grid of ghost particles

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


def generate_ghost_random(number):
    """ Generate the kinematics of rendomy located ghost particles

    Parameters
    ----------
    number : int
        the number of ghosts to create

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
    phi = np.random.random(number)*2*np.pi - np.pi
    rapidity_lim = 2.5
    px = np.cos(phi)
    py = np.sin(phi)
    rapidity = np.random.random(number)*2*rapidity_lim - rapidity_lim
    pz = 2*np.arctan(np.exp(-rapidity))
    energy = np.sqrt(3)  # make them massless
    energy = np.full_like(pz, energy)
    # now make them low momentum
    delta = 1e-10
    px *= delta
    py *= delta
    pz *= delta
    energy *= delta
    return energy, px, py, pz, rapidity, phi


def clustering_with_ghosts(clustering_algorithm, variable, on_grid=True):
    """ Alter the clustering algorithm so that the init
    method also adds ghost particles. It can then be used as before.

    Parameters
    ----------
    clustering_algorithm : class inheriting from FormJets.Agglomerative
        the clustering algorithm to be modified.
    variable : float
        if on_grid is True; the spacing of the grid
        else; the number of particles
    on_grid : bool
        should the ghosts be on a grid?
        if this is False they will be randomly distributed

    Returns
    -------
    particle_labels : numpy array of ints
        the Label given to the new particles, will always be negative
    clustering_algorithm : class inheriting from FormJets.Agglomerative
        the modified clustering algorithm
    
    """
    particle_labels = []
    if on_grid:
        # thent he floats and ints will be the same every time
        # so we can pre-generate
        particles = generate_ghost_grid(variable)
        particle_labels, grid_ints, grid_floats = \
            create_jet_internals(*particles)
    else:  # we still need input idxs, which wil not change
        particles = generate_ghost_random(variable)
        particle_labels, _, _ = create_jet_internals(*particles)
    
    class GhostCluster(clustering_algorithm):
        def create_int_float_tables(self, start_ints, start_floats):
            no_start_parent = [row[self._col_num["Parent"]] == -1
                               for row in start_ints]
            # if some partents have been assigned the clustering
            # is already complete
            if np.all(no_start_parent) and len(no_start_parent) > 1:
                # also, if there is only one particle it is either a 
                # single particle jet or unclusterable anyway,
                if not on_grid:
                    # then the floats and ints will differ each time
                    particles = generate_ghost_random(variable)
                    _, random_ints, random_floats = \
                        create_jet_internals(*particles)
                    start_ints = list(start_ints) + random_ints
                    start_floats = list(start_floats) + random_floats
                else:
                    # it's very important to make a copy of
                    # new_ints and new_floats,
                    # or the behavior will be weird as fuck
                    start_ints = start_ints + [row[:] for row in grid_ints]
                    start_floats = start_floats + [row[:]
                                                   for row in grid_floats]
            return super().create_int_float_tables(start_ints, start_floats)
    return particle_labels, GhostCluster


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


def remove_particles_from_jets(eventWise, particle_labels, prefix="Ghost",
                               silent=False):
    """ Assume that some of the jets in the eventWise contain ghost particles.
    Rewrite the eventwise to create seperate ghost lists.
    These particles must appear in all events.
    """
    jet_names = FormJets.get_jet_names(eventWise)
    new_content = {}
    remove_cols = []
    particle_labels = set(particle_labels)
    for jet_name in jet_names:
        if jet_name.startswith(prefix):
            continue
        eventWise.selected_index = None
        # some columns
        input_col = jet_name + "_Label"
        input_idxs = getattr(eventWise, input_col)
        # check this jet actually contains ghosts
        set_event_0 = set(ak.flatten(input_idxs[0]))
        if not set_event_0.intersection(particle_labels):
            continue
        print(jet_name)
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
                ghost_mask = [i in particle_labels 
                              for i in input_idxs[event_n, jet_n]]
                ghosts[event_n].append(ghost_mask)
                try:
                    keep_mask, parents, child1, child2 =\
                        extract_particles_from_tree(list(input_idxs[event_n, jet_n]),
                                                    old_parents[event_n, jet_n],
                                                    old_child1[event_n, jet_n],
                                                    old_child2[event_n, jet_n],
                                                    particle_labels)
                except Exception as e:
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


def cluster_multiapply_with_ghosts(eventWise, cluster_algorithm,
                                   dict_jet_params={}, jet_name=None,
                                   batch_length=100, silent=False,
                                   variable=0.1, on_grid=True):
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
    variable : float
        if on_grid is True; the spacing of the grid
        else; the number of particles
        (Default value = 0.1)
    on_grid : bool
        should the ghosts be on a grid?
        if this is False they will be randomly distributed
        (Default value = True)

    Returns
    -------
    : bool
        All events in the eventWise have been clustered

    """
    particle_labels, cluster_algorithm = clustering_with_ghosts(cluster_algorithm, variable, on_grid)
    clustered = FormJets.cluster_multiapply(eventWise=eventWise,
                                            cluster_algorithm=cluster_algorithm,
                                            dict_jet_params=dict_jet_params,
                                            jet_name=jet_name,
                                            batch_length=batch_length,
                                            silent=silent)
    if not silent:
        print("Clustering finished, removing ghosts")
    remove_particles_from_jets(eventWise, particle_labels, silent=silent)
    return clustered

