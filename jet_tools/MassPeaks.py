import numpy as np
import jet_tools
import awkward as ak
import itertools
from matplotlib import pyplot as plt
import matplotlib
import scipy.spatial
from .spectraljet import Constants, Components, FormJets, PDGNames
from jet_tools import FormShower, PlottingTools, FormShower, TrueTag, InputTools


def order_tagged_jets(eventWise, jet_name, filtered_event_idxs, ranking_variable="PT"):
    """
    Find the indices required to put only the valid jets into
    accending order as determined by some parameter.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    ranking_variable : str
        The name of the variable by which or order
        Should exist per consitiuent in the jet
         (Default value = "PT")
    filtered_event_idxs : listlike of int
        the indices of the jets that pass filters

    Returns
    -------
    jet_idxs : array like of int
        the ordered indices of the jets in this event to be considered

    """
    assert eventWise.selected_event is not None
    tagged_idxs = np.array([i for i, t in enumerate(getattr(eventWise, jet_name + '_Tags'))
                            if len(t) > 0 and i in filtered_event_idxs])
    if len(tagged_idxs) == 0:
        return tagged_idxs
    roots = getattr(eventWise, jet_name + "_Parent") == -1
    ranking_values = ak.flatten(getattr(eventWise, jet_name+'_'+ranking_variable)[roots])
    order = np.argsort(ranking_values[tagged_idxs])
    return tagged_idxs[order]


def combined_jet_mass(eventWise, jet_name, jet_idxs,
                      signal_background='both'):
    """
    calcualte the invarient mass of a combination of jets

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_idxs : array like of int
        the indices of the jets in this event to be considered

    Returns
    -------
    mass : float
        mass of the specified jets

    """
    assert eventWise.selected_event is not None
    if hasattr(jet_idxs, '__len__') and not len(jet_idxs):
        return 0.
    if signal_background == 'both':  # jsut use the jet roots
        jet_roots = getattr(eventWise, jet_name + "_Parent") == -1
        e = ak.flatten(getattr(eventWise, jet_name + "_Energy")[jet_roots])[jet_idxs]
        px = ak.flatten(getattr(eventWise, jet_name + "_Px")[jet_roots])[jet_idxs]
        py = ak.flatten(getattr(eventWise, jet_name + "_Py")[jet_roots])[jet_idxs]
        pz = ak.flatten(getattr(eventWise, jet_name + "_Pz")[jet_roots])[jet_idxs]
    else:  # either signal or background
        # need to start by getting jet inputs
        source_idx = eventWise.JetInputs_SourceIdx
        jet_inputs = ak.flatten(getattr(eventWise, jet_name + "_Label")[jet_idxs])
        # convert to source_idxs
        jet_inputs = jet_inputs[jet_inputs < len(source_idx)]
        jet_inputs = set(source_idx[jet_inputs])
        if signal_background == 'signal': 
            use_indices = jet_inputs.intersection(ak.flatten(eventWise.DetectableTag_Leaves))
        elif signal_background == 'background':
            use_indices = jet_inputs - set(ak.flatten(eventWise.DetectableTag_Leaves))
        else:
            raise ValueError(f"{signal_background} not recognised, should be 'both', 'signal' or 'background'")
        if not use_indices:
            return 0.
        use_indices = list(use_indices)
        px = eventWise.Px[use_indices]
        py = eventWise.Py[use_indices]
        pz = eventWise.Pz[use_indices]
        e = eventWise.Energy[use_indices]
    # need to clip the sum to prevent v small masses coming out nan
    mass = np.sqrt(np.clip(np.sum(e)**2 - np.sum(px)**2 - np.sum(py)**2 - np.sum(pz)**2,
                           0., None))
    return mass


def cluster_mass(eventWise, particle_idxs):
    """
    calculate the invarint mass of a group of particles

    Parameters
    ----------
    eventWise :
        
    particle_idxs :
        

    Returns
    -------

    """
    assert eventWise.selected_event is not None
    particle_idxs = list(particle_idxs)
    px = np.sum(eventWise.Px[particle_idxs])
    py = np.sum(eventWise.Py[particle_idxs])
    pz = np.sum(eventWise.Pz[particle_idxs])
    e = np.sum(eventWise.Energy[particle_idxs])
    return np.sqrt(e**2 - px**2 - py**2 - pz**2)


def inverse_condensed_indices(idx, n):
    """ Get the indices of the input points from a scipy distance vector

    Parameters
    ----------
    idx : int
        poition in the flat distance vector
    n : int
        number of points that made the distance vector

    Returns
    -------
    : int
     the first index this point originated from
    : int
     the second index this point originated from
    """
    k = 0
    for i in range(n):
        for j in range(i+1, n):
            if k == idx:
                return (i, j)
            k +=1
    else:
        return None


def smallest_angle_parings(eventWise, jet_name, filtered_event_idxs):
    """
    In a single event greedly pair the jets that are tagged and
    have the smallest angular distances.
    

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    filtered_event_idxs : listlike of int
        the indices of the jets that pass filters

    Returns
    -------
    pairs : list of tuples of ints
        each item in the list is a tuple containing two ints
        each int refering to a jet index in the eventWise

    """
    assert eventWise.selected_event is not None
    tagged_idxs = np.array([i for i, t in enumerate(getattr(eventWise, jet_name + '_Tags'))
                            if len(t) > 0 and i in filtered_event_idxs])
    num_tags = len(tagged_idxs)
    if num_tags < 2:
        return []
    elif num_tags == 2:
        return [tagged_idxs]
    elif num_tags < 6:
        jet_roots = getattr(eventWise, jet_name + "_Parent") == -1
        phi = ak.flatten(getattr(eventWise, jet_name + "_Phi")[jet_roots])[tagged_idxs]
        rapidity = ak.flatten(getattr(eventWise, jet_name + "_Rapidity")[jet_roots])[tagged_idxs]
        rap_distances2 = scipy.spatial.distance.pdist(ak.unflatten(rapidity,
                                                                   1, 0),
                                                      metric='sqeuclidean')
        rap_distances2 = scipy.spatial.distance.squareform(rap_distances2)
        phi_distances2 = Components.angular_distance(phi,
                                                     ak.unflatten(phi,
                                                                  1, 0))**2
        distances2 = rap_distances2 + phi_distances2
        np.fill_diagonal(distances2, np.inf)
        closest = np.unravel_index(np.argmin(distances2), distances2.shape)
        pairs = [closest]
        if num_tags == 4:
            pairs.append(tuple(set(range(num_tags)) - set(pairs[0])))
        pairs = [[tagged_idxs[p[0]], tagged_idxs[p[1]]] for p in pairs]
        return pairs
    else:
        raise NotImplementedError


def all_smallest_angles(eventWise, jet_name, jet_pt_cut):
    """
    In all events greedly pair the jets that are tagged and
    have the smallest angular distances.
    Find the masses of the combination and make a list.
    

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py

    Returns
    -------
    pair_masses : list of floats
        masses of the pairs

    """
    eventWise.selected_event = None
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    pair_masses = []
    filtered_idxs = FormJets.filter_jets(eventWise, jet_name, jet_pt_cut)
    for event_n in range(n_events):
        if event_n % 10 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        pairs = smallest_angle_parings(eventWise, jet_name, filtered_idxs[event_n])
        if len(pairs) == 0:
            continue
        for pair in pairs:
            pair_masses.append(combined_jet_mass(eventWise, jet_name, pair))
    eventWise.selected_event = None
    return pair_masses


def all_jet_masses(eventWise, jet_name, jet_pt_cut=None, require_seperate=False):
    """
    Calculate the mass of the combination of all tagged jets in each event.
    
    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)

    Returns
    -------
    all_masses : list of floats
        masses of the all the jets in each event

    """
    eventWise.selected_event = None
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    all_masses = []
    filtered_idxs = FormJets.filter_jets(eventWise, jet_name, jet_pt_cut)
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        tagged_idxs = np.array([i for i, t in enumerate(getattr(eventWise, jet_name + '_Tags'))
                                if len(t) > 0 and i in filtered_idxs[event_n]])
        all_masses.append(combined_jet_mass(eventWise, jet_name, tagged_idxs))
    eventWise.selected_event = None
    return all_masses


def plot_smallest_angles(eventWise, jet_name, jet_pt_cut, show=True):
    """
    Make a plot of masses of all the tagged jets grouped by smallest angle.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
    show : bool
        Should it call plt.show()?
         (Default value = True)

    """
    pair_masses = all_smallest_angles(eventWise, jet_name, jet_pt_cut)
    n_events = len(pair_masses)
    plt.hist(pair_masses, bins=50, label="Masses of single jets at smallest angles")
    plt.title("Masses of pair of single jets at smallest angles")
    plt.xlabel("Mass (GeV)")
    plt.ylabel(f"Counts in {n_events} events")
    if show:
        plt.show()


def all_PT_pairs(eventWise, jet_name, jet_pt_cut=None, max_tag_angle=0.8, track_cut=None, seperate_multi_tagged=False):
    """
    Gather all possible pairings of jets by PT order.
    Highest PT first.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
    track_cut : int
        required minimum number of tracks for the jet to be used
        if None the value s taken from Constants.py
         (Default value = None)
    max_tag_angle : float
        The maximum deltaR betweeen a tag and its jet
         (Default value = 0.8)
    seperate_multi_tagged: bool
        should multi tagged be put in a seperate list?

    Returns
    -------
    all_masses : list of floats
        the masses of all the tagged jets in each event.
    pairs : list of list of ints
        the indices refering to the combinations chosen
    pair_masses : list of list of floats
        the masses of the combinations chosen.
        Inner list may not have the same length as the number of events
        beuase for some event not all pairings are possble.


    """
    eventWise.selected_event = None
    if jet_name + "_Tags" not in eventWise.columns:
        TrueTag.add_tags(eventWise, jet_name, max_tag_angle, np.inf)
        TrueTag.add_mass_share(eventWise, jet_name, np.inf)
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    # becuase we will use these to take indices from a numpy array they need to be lists 
    # not tuples
    pairs = [list(pair) for pair in itertools.combinations(range(4), 2)]
    pair_masses = [[] for _ in pairs]
    all_masses = []
    multi_tagged_masses = []
    filtered_idxs = FormJets.filter_jets(eventWise, jet_name, jet_pt_cut, track_cut).tolist()
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        sorted_idx = order_tagged_jets(eventWise, jet_name, filtered_idxs[event_n], "PT")
        # this is accending order, we need decending
        sorted_idx = sorted_idx[::-1]
        n_jets = len(sorted_idx)
        if n_jets == 0:
            continue
        all_masses.append(combined_jet_mass(eventWise, jet_name, sorted_idx))
        for i, pair in enumerate(pairs):
            if max(pair) < n_jets:
                pair_masses[i].append(combined_jet_mass(eventWise, jet_name, sorted_idx[pair]))
    eventWise.selected_event = None
    return all_masses, pairs, pair_masses


def all_best_mass(eventWise, jet_name, jet_pt_cut=None, max_tag_angle=0.8, track_cut=None, dijet_mass=40., require_all=True):
    """
    Select pairings that have mass closest to the dijet_mass.
    REquires seperated jets.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
    track_cut : int
        required minimum number of tracks for the jet to be used
        if None the value s taken from Constants.py
         (Default value = None)
    max_tag_angle : float
        The maximum deltaR betweeen a tag and its jet
         (Default value = 0.8)

    Returns
    -------
    all_masses : list of floats
        the masses of all the tagged jets in each event.
    pairs : list of list of ints
        the indices refering to the combinations chosen
    pair_masses : list of list of floats
        the masses of the combinations chosen.
        Inner list may not have the same length as the number of events
        beuase for some event not all pairings are possble.


    """
    eventWise.selected_event = None
    tag_name = jet_name + "_Tags"
    if track_cut is None:
        track_cut = 2
    if tag_name not in eventWise.columns:
        TrueTag.add_tags(eventWise, jet_name, max_tag_angle, np.inf)
        TrueTag.add_mass_share(eventWise, jet_name, np.inf)
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    # becuase we will use these to take indices from a numpy array they need to be lists 
    # not tuples
    pairs = [list(pair) for pair in itertools.combinations(range(4), 2)]
    pair_masses = np.zeros(len(pairs))
    chosen_pairs = np.zeros((n_events, 2))
    chosen_tags = []
    tags_here = []
    all_masses = np.zeros(n_events)
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        tags = getattr(eventWise, tag_name)
        tagged_jets = np.fromiter((i for i, t in enumerate(tags) if len(t)),
                                  dtype=int)
        child1 = getattr(eventWise, jet_name + "_Child1")
        jet_size = np.fromiter((np.sum(child1[i] == -1) for i in tagged_jets),
                               dtype=int)
        tagged_jets = tagged_jets[jet_size >= track_cut]
        parent = getattr(eventWise, jet_name + "_Parent")
        pt = getattr(eventWise, jet_name + "_PT")
        jet_pt = ak.flatten(pt[tagged_jets][parent[tagged_jets] == -1])
        # this should happen after the tagging
        tagged_jets = tagged_jets[jet_pt > jet_pt_cut]
        n_jets = len(tagged_jets)
        tags_here = []
        # check if all 4 tags are present
        if n_jets == 4:
            all_masses[event_n] = combined_jet_mass(eventWise, jet_name,
                                                    tagged_jets)
        if (not require_all and n_jets >= 2) or n_jets == 4:
            pair_masses[:] = -1
            for i, pair in enumerate(pairs):
                if max(pair) < n_jets:
                    pair_masses[i] = combined_jet_mass(eventWise, jet_name, tagged_jets[pair])
            idxs = np.where(pair_masses > 0)[0]
            best_pair = idxs[np.argmin(np.abs(pair_masses[idxs] - dijet_mass))]
            chosen_pairs[event_n][0] = pair_masses[best_pair]
            if n_jets > 3:
                jet_a, jet_b = pairs[best_pair]
                other_pair = next(i for i, p in enumerate(pairs)
                                  if jet_a not in p and jet_b not in p)
                chosen_pairs[event_n][1] = pair_masses[other_pair]
            # now work out which tags the best pair was
            jet_pair = tagged_jets[pairs[best_pair]]
            tags_here = [ak.flatten(tags[jet_pair])]
            if n_jets > 3:
                jet_pair = tagged_jets[pairs[other_pair]]
                tags_here += [ak.flatten(tags[jet_pair])]
        chosen_tags.append(tags_here)
    chosen_tags = ak.from_iter(chosen_tags)
    eventWise.selected_event = None
    return all_masses, chosen_pairs, chosen_tags


def mass_tag_combinations(eventWise, jet_name, tag_combinations_list,
                          jet_pt_cut=None, track_cut=None,
                          tag_type="_Tags",
                          require_seperate=True, signal_background='both'):
    """
    Get the jet mass for specified tag combinations.


    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
    track_cut : int
        required minimum number of tracks for the jet to be used
        if None the value s taken from Constants.py
         (Default value = None)

    Returns
    -------
    masses_tagged : list of lists of floats
        the masses of each tag combination given in each event

    """
    eventWise.selected_event = None
    if jet_pt_cut is None:
        jet_pt_cut = 0.
    if track_cut is None:
        track_cut = 2
    tag_name = jet_name + tag_type
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    combination_masses = []
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        # filter the usable tagged jets
        tags = getattr(eventWise, tag_name)
        tagged_jets = np.fromiter((i for i, t in enumerate(tags) if len(t)),
                                  dtype=int)
        child1 = getattr(eventWise, jet_name + "_Child1")
        jet_size = np.fromiter((np.sum(child1[i] == -1) for i in tagged_jets),
                               dtype=int)
        tagged_jets = tagged_jets[jet_size >= track_cut]
        parent = getattr(eventWise, jet_name + "_Parent")
        pt = getattr(eventWise, jet_name + "_PT")
        jet_pt = np.fromiter((pt[i][parent[i] == -1][0] for i in tagged_jets),
                             dtype=float)
        tagged_jets = tagged_jets[jet_pt > jet_pt_cut]
        combination_masses.append([])
        for combination in tag_combinations_list[event_n]:
            in_jets = [next((j for j in tagged_jets if idx in tags[j]), -1)
                       for idx in combination]
            if -1 in in_jets:
                mass = 0.
            elif require_seperate and len(set(in_jets)) < len(combination):
                mass = 0.
            else:
                mass = combined_jet_mass(eventWise, jet_name,
                                         set(in_jets), signal_background)
            combination_masses[-1].append(mass)
    eventWise.selected_event = None
    combination_masses = ak.from_iter(combination_masses)
    return combination_masses


def multiplicities(eventWise, jet_name, jet_pt_cut=None, track_cut=None,
                   tag_type="_Tags", require_seperate=False):
    eventWise.selected_event = None
    col_name = jet_name + "_Multiplicity"
    if col_name in eventWise.columns:
        return getattr(eventWise, col_name)
    if jet_pt_cut is None:
        jet_pt_cut = 0.
    if track_cut is None:
        track_cut = 2
    tag_name = jet_name + tag_type
    n_events = len(getattr(eventWise, jet_name+'_Child1'))
    num_jets = np.zeros(n_events, dtype=int)
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        # filter the usable tagged jets
        tags = getattr(eventWise, tag_name)
        if require_seperate:
            tagged_jets = np.fromiter((i for i, t in enumerate(tags)
                                       if len(t)==1),
                                      dtype=int)
        else:
            tagged_jets = np.fromiter((i for i, t in enumerate(tags)
                                       if len(t)),
                                      dtype=int)
        child1 = getattr(eventWise, jet_name + "_Child1")
        jet_size = np.fromiter((np.sum(child1[i] == -1) for i in tagged_jets),
                               dtype=int)
        tagged_jets = tagged_jets[jet_size >= track_cut]
        parent = getattr(eventWise, jet_name + "_Parent")
        pt = getattr(eventWise, jet_name + "_PT")
        jet_pt = ak.flatten([pt[i][parent[i] == -1] for i in tagged_jets])
        tagged_jets = tagged_jets[jet_pt > jet_pt_cut]
        num_jets[event_n] = len(tagged_jets)
    eventWise.append(**{col_name: num_jets})
    eventWise.selected_event = None
    return num_jets


def plot_multiplicities(eventWise, jet_names=None, require_seperate=False, jet_pt_cut=None):
    colours = PlottingTools.get_colours(jet_names)
    hist_params = dict(range=(-0.5, 5.5), bins=6)
    hist_params['density'] = False
    # decide on linestyles
    jet_linestyles = {'AntiKT': '-.', 'SolJet': 'dotted', 'MeanStop': '-', 'Other': '--'}
    linestyles = [next((jet_linestyles[key] for key in jet_linestyles if key in name),
                       jet_linestyles['Other'])
                  for name in jet_names]
    # now plot the recod values
    hist_params['histtype'] = 'step'
    for i, name in enumerate(jet_names):
        num_jets = multiplicities(eventWise, name,
                                  require_seperate=require_seperate,
                                  jet_pt_cut=jet_pt_cut)
        plt.hist(num_jets, label=f"{name}", #, {percent_recod:.0%} reconstructed",
                 color=colours[i], ls=linestyles[i],
                 **hist_params)
    plt.xlim(-0.5, 5.5)
    plt.xlabel("Jet Multiplicity")
    eventWise.selected_event = None
    n_events = len(eventWise.Event_n)
    plt.ylabel(f"Counts in {n_events}")
    leg = plt.legend(loc='lower right')
    leg.set_draggable(True)


def all_b_mass(eventWise, jet_name, jet_pt_cut=None, track_cut=None,
               tag_type=None, signal_background='both'):
    """
    Gather all jets tagged by b-quarks.


    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
    track_cut : int
        required minimum number of tracks for the jet to be used
        if None the value s taken from Constants.py
         (Default value = None)

    Returns
    -------
    masses : list of floats
        the combined masses of the jets that captured all b-tags

    """
    eventWise.selected_event = None
    if tag_type is None:
        tag_type = "_Tags"
    if jet_pt_cut is None:
        jet_pt_cut = 0.
    if track_cut is None:
        track_cut = 2
    tag_name = jet_name + tag_type
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    all_tags = []
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        tags = getattr(eventWise, tag_name)
        tagged_jets = np.fromiter((i for i, t in enumerate(tags) if len(t)),
                                  dtype=int)
        child1 = getattr(eventWise, jet_name + "_Child1")
        jet_size = np.fromiter((np.sum(child1[i] == -1) for i in tagged_jets),
                               dtype=int)
        tagged_jets = tagged_jets[jet_size >= track_cut]
        parent = getattr(eventWise, jet_name + "_Parent")
        pt = getattr(eventWise, jet_name + "_PT")
        jet_pt = ak.flatten(np.fromiter((pt[i][parent[i] == -1])
                              for i in tagged_jets),
                             dtype=float)
        tagged_jets = tagged_jets[jet_pt > jet_pt_cut]
        all_tags.append(combined_jet_mass(eventWise, jet_name, tagged_jets,
                                          signal_background))
    eventWise.selected_event = None
    return all_tags


def plot_correct_scatter_axis(ax, jet_names, true_masses, recoed_masses, colours):
    scatter_params = dict(alpha=0.2, lw=0.)
    # decide on jet_shapes
    jet_shapes = {'Spectral': '^', 'IterativeCone': 'X', 'GeneralisedKT': 'o', 'Other': 'd'}
    shapes = [next(jet_shapes[key] for key in jet_shapes if key in name)
              for name in jet_names]
    for i, name in enumerate(jet_names):
        # get the average distancee
        average_distance = np.nanmean(np.abs(true_masses - recoed_masses[i]))
        ax.scatter(recoed_masses[i], true_masses,
                   color=colours[i], marker=shapes[i],
                   **scatter_params)
        # again for the legend
        ax.scatter([], [],
                   color=colours[i], marker=shapes[i],
                   label=f"{name},\nave inaccuracy={average_distance:.1f}GeV")
    # get the current upper limits
    x_min, x_max = ax.get_xlim()
    # plot a diagonal
    ax.plot([0, x_max], [0, x_max], alpha=.5, ls='--')
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, None)
    # label axis
    ax.set_xlabel("Reconstructed Mass (GeV)")
    ax.set_ylabel("True Mass (GeV)")
    ax.legend()


def plot_correct_means_axis(ax, jet_names, true_masses, recoed_masses, colours):
    scatter_params = dict(alpha=0.2, lw=0.)
    hist_params = dict(alpha=0.2, orientation='horizontal')
    # plot the missed jets as a histogram
    for i, name in enumerate(jet_names):
        ax.hist(true_masses[np.isnan(recoed_masses[i])], label=name+" missed jets",
                            color=colours[i],
                            **hist_params)
    # make the lines on the top
    max_x = np.nanmax([np.nanmax(r) for r in recoed_masses])
    xs = np.linspace(0, max_x, 30)
    window_width = max_x/20

    for i, name in enumerate(jet_names):
        exists = ~np.isnan(recoed_masses[i])*~np.isnan(true_masses)
        recoed = recoed_masses[i][exists]
        true = true_masses[exists]
        # make a sliding window
        averages = []
        lower = []
        upper = []
        print(f"Calculating sliding window for {name}")
        for x in xs:
            values = true[np.abs(recoed - x) < window_width]
            if len(values) == 0:
                mean, low, high = np.nan, np.nan, np.nan
            else:
                mean = np.mean(values)
                low, high = np.quantile(values, (0.1, 0.9))
            averages.append(mean)
            lower.append(low)
            upper.append(high)
        ax.plot(xs, averages, color=colours[i], label=name + " mean")
        ax.plot(xs, lower, ls='dotted', color=colours[i], label=name + " 0.1 quantile")
        ax.plot(xs, upper, ls='dotted', color=colours[i], label=name + " 0.9 quantile")
    # get the current upper limits
    x_min, x_max = ax.get_xlim()
    # plot a diagonal
    ax.plot([0, x_max], [0, x_max], alpha=.5, ls='--')
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, None)
    # label axis
    ax.set_xlabel("Reconstructed Mass (GeV)")
    ax.set_ylabel("True Mass (GeV)")
    #ax.legend()


def plot_correct_hist_axis(ax, jet_names, true_masses, recoed_masses, colours, n_events,
                           density=True, visible_mass=True, bounds=None, peak_mass=None):
    bins = 45
    if peak_mass is not None:
        bins = create_bins(peak_mass, bins)
        bounds = bins[0], bins[-1]
    elif bounds is None:
        bounds = 0, np.nanmax(true_masses)*1.2
    hist_params = dict(range=bounds, bins=bins, density=density)
    # decide on linestyles
    jet_linestyles = {'AntiKT': '-.', 'SolJet': 'dotted', 'MeanStop': '-', 'Other': '--'}
    linestyles = [next((jet_linestyles[key] for key in jet_linestyles if key in name),
                       jet_linestyles['Other'])
                  for name in jet_names]
    if visible_mass:
        # plot the true values
        true_masses = np.array(true_masses)[np.isfinite(true_masses)]
        ax.hist(true_masses, color='grey', label='Visible mass', alpha=0.4, **hist_params)
        hist_params['histtype'] = 'step'
    else:
        hist_params['histtype'] = 'stepfilled'
    # now plot the recod values
    for i, name in enumerate(jet_names):
        mask = np.isnan(recoed_masses[i])
        n_events = len(mask)  # TODO remove
        assert len(mask) == n_events
        percent_recod = (np.sum(~mask))/n_events
        edgecolour = colours[i]
        facecolour = list(colours[i])[:3] + [0.2]
        ax.hist(recoed_masses[i][~mask], label=f"{name}, {np.sum(~mask)}", #{percent_recod:.0%} reconstructed",
                edgecolor=edgecolour, facecolor=facecolour, ls=linestyles[i],
                **hist_params)
    ax.set_xlabel("Mass (GeV)")
    if density:
        ax.set_ylabel("Frequency density")
    else:
        ax.set_ylabel("Frequency")
    ax.set_xlim(*bounds)
    if peak_mass is not None:
        draw_mass_line(ax, peak_mass)
    #ax.legend()


def draw_mass_line(ax, value, text_height=0.1):
    colour = 'k'
    ylims = ax.get_ylim()
    line = ax.axvline(value, 0, 1, color=colour)
    
    text_y = (ylims[1] - ylims[0])*text_height + ylims[0]
    text_x = value*0.96
    text = ax.text(text_x, text_y, f"{value} GeV", color=colour, ha='center', va='center', rotation='vertical')
    return line, text


def create_bins(peak_value, max_bins):
    bin_at_peak = int(max_bins*0.5) + 0.5
    bin_width = peak_value/bin_at_peak
    bins = np.arange(max_bins, dtype=float)*bin_width
    return bins


def correct_pairs(eventWise, jet_names, hard_event_pids,
                  jet_pt_cut=None, signal_background='both',
                  recalculate=False, silent=False):
    """

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    
    """
    # get global inputs
    assigned_tags, _ = descendants_masses(eventWise, hard_event_pids)
    eventWise.selected_event = None
    results = {}
    new_content = {}
    for pid in hard_event_pids:
        pid_results = {}
        if not silent:
            print(f"calculating pair masses for {pid};")
        tag_combinations_list = assigned_tags[pid]
        for jet_name in jet_names:
            if not silent:
                print(jet_name, end=', ')
            save_name = f"{jet_name}_Correct{pid}{signal_background}Mass"
            if save_name in eventWise.columns and not recalculate:
                masses = getattr(eventWise, save_name)
            else:
                masses = mass_tag_combinations(
                    eventWise, jet_name, tag_combinations_list,
                    jet_pt_cut=jet_pt_cut, signal_background=signal_background)
                new_content[save_name] = masses
            pid_results[jet_name] = masses
        results[pid] = pid_results
    if new_content:
        eventWise.append(**new_content)
    eventWise.selected_event = None
    return results


def get_data_for_correct_pairs(eventWise, jet_names, hard_event_pids,
                               additional_decay_pid=None, jet_pt_cut=None,
                               signal_background='both'):
    if isinstance(eventWise, Components.EventWise):
        # get global inputs
        _, descendants_mass = descendants_masses(
            eventWise, hard_event_pids, additional_decay_pid=additional_decay_pid)
        # jet the actual jet masses
        masses = correct_pairs(eventWise, jet_names, hard_event_pids,
                               jet_pt_cut, signal_background)
        return descendants_mass, masses
    elif isinstance(eventWise, str):
        import os
        if Components.EventWise.pottential_file(eventWise):
            eventWise = Components.EventWise.from_file(eventWise)
            return get_data_for_correct_pairs(eventWise, jet_names, hard_event_pids,
                                              additional_decay_pid, jet_pt_cut,
                                              signal_background)
        elif os.path.isdir(eventWise):
            files = [os.path.join(eventWise, name) for name in os.listdir(eventWise)
                     if Components.EventWise.pottential_file(name)]
            return get_data_for_correct_pairs(files, jet_names, hard_event_pids,
                                              additional_decay_pid, jet_pt_cut,
                                              signal_background)
        else:
            raise ValueError("eventWise should be a path to an eventWise or directory")
    elif hasattr(eventWise, '__iter__'):
        descendants_mass = {}
        masses = {}
        # assume it is a list of eventWises
        for item in eventWise:
            print(item)
            desc_mass, mass = get_data_for_correct_pairs(item, jet_names, hard_event_pids,
                                                         additional_decay_pid, jet_pt_cut,
                                                         signal_background)
            for key in desc_mass:
                if key not in descendants_mass:
                    descendants_mass[key] = desc_mass[key]
                else:
                    descendants_mass[key] = \
                        ak.concatenate([descendants_mass[key], desc_mass[key]])
            for key in mass:
                if key not in masses:
                    masses[key] = mass[key]
                else:
                    for jet_key in mass[key]:
                        existing = masses[key][jet_key]
                        masses[key][jet_key] = ak.concatenate([existing, mass[key][jet_key]])
        return descendants_mass, masses
    else:
        raise TypeError(f"eventWise type {type(eventWise)} not understood")





def plt_correct_pairs(eventWise, jet_names, hard_event_pids,
                      hard_event_peak_masses=None,
                      jet_pt_cut=None, show=True,
                      plot_type='hist', signal_background='both',
                      additional_decay_pid=None,
                      ax_array=None, density=True, visible_mass=False):
    """
    Plot all possible pairings of jets by PT order.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets, or list of filenames
    jet_name : str
        prefix of the jet's variables in the eventWise
    
    """
    if plot_type == 'hist':
        ax_function = plot_correct_hist_axis
    elif plot_type == 'scatter':
        ax_function = plot_correct_scatter_axis
    else:
        ax_function = plot_correct_means_axis
    descendants_mass, masses = get_data_for_correct_pairs(eventWise, jet_names, hard_event_pids,
                                                          additional_decay_pid, jet_pt_cut,
                                                          signal_background)
    # work out the maximum counts for each pid in the data
    max_seperate = {pid: max(len(m) for m in descendants_mass[pid])
                    for pid in hard_event_pids}
    num_plots = sum(max_seperate.values())

    n_events = len(descendants_mass[hard_event_pids[0]])
    if hard_event_peak_masses is None:
        hard_event_peak_masses = [None for _ in hard_event_pids]
    # prepare the hist parameters
    colours = PlottingTools.get_colours(jet_names)
    if ax_array is None:
        fig, ax_array = plt.subplots(1, num_plots)
        if num_plots == 1:
            ax_array = [ax_array]
        has_fig = True
    else:
        assert num_plots == len(ax_array)
        has_fig = False
    # go through the hard pid
    ax_num = 0
    for pid, mass in zip(hard_event_pids, hard_event_peak_masses):
        print(f"calculating pair masses for {pid};")
        jet_masses = [[] for _ in range(max_seperate[pid])]
        for jet_name in jet_names:
            print(jet_name, end=', ')
            for i in range(max_seperate[pid]):
                mass_here = np.fromiter((m[i] if len(m) > i else np.nan
                                         for m in masses[pid][jet_name]),
                                        dtype=float)
                mass_here[mass_here <= 0] = np.nan
                jet_masses[i].append(mass_here)
        for i in range(max_seperate[pid]):
            truth = np.fromiter((m[i] if len(m) > i else np.nan
                                 for m in descendants_mass[pid]),
                                dtype=float)
            truth[truth <= 0] = np.nan
            ax_function(ax_array[ax_num], jet_names,
                        truth, jet_masses[i],
                        colours, n_events,
                        density=density, visible_mass=visible_mass,
                        peak_mass=mass)
            ax_array[ax_num].set_title(f"PID={pid}, mass_order={i}")
            ax_num += 1
        print()
    leg = ax_array[-1].legend(loc='lower right')
    leg.set_draggable(True)
    for ax in ax_array[1:]:
        ax.set_ylabel(None)
    if has_fig:
        fig.subplots_adjust(top=0.93,
                            bottom=0.1,
                            left=0.08,
                            right=0.97,
                            hspace=0.2,
                            wspace=0.2)
        fig.set_size_inches(12, 5)
    if show:
        plt.show()


def plot_correct_top(eventWise, jet_names, show=True,
                     plot_type='hist', signal_background='both',
                     ax_array=None, density=True, visible_mass=False):
    """
    Plot all possible pairings of jets by PT order.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    
    """
    if plot_type == 'hist':
        ax_function = plot_correct_hist_axis
    elif plot_type == 'scatter':
        ax_function = plot_correct_scatter_axis
    else:
        ax_function = plot_correct_means_axis
    num_plots = 3
    n_events = len(getattr(eventWise, jet_names[0]+'_Tags'))
    # prepare the hist parameters
    if len(jet_names) == 3:
        colours = ['red', 'gray', 'blue']
        colours = [matplotlib.colors.to_rgba(c) for c in colours]
    else:
        cmap = matplotlib.cm.get_cmap('tab10')
        colours = [cmap(x) for x in np.linspace(0, 1, len(jet_names))]
    if ax_array is None:
        fig, ax_array = plt.subplots(1, num_plots)
        if num_plots == 1:
            ax_array = [ax_array]
        has_fig = True
    else:
        assert num_plots == len(ax_array)
        has_fig = False
    if visible_mass:
        # get truth values
        eventWise.selected_event = None
        semi_desc_content = semileptonic_descendants_masses(eventWise)
        leptonic_truth = semi_desc_content["LeptonicMass"]
        hadronic_truth = semi_desc_content["HadronicMass"]
        w_truth = semi_desc_content["WMass"]
    else:
        leptonic_truth, hadronic_truth, w_truth =\
            None, None, None
    # get recod values
    leptonic_reco, hadronic_reco, w_reco = [], [], []
    eventWise.selected_event = None
    for jet_name in jet_names:
        print(jet_name, end=', ')
        content = semileptonic_reconstructed_masses(eventWise, jet_name)
        lep = content[jet_name + "_LeptonicMass"]
        non = content[jet_name + "_HadronicMass"]
        w = content[jet_name + "_WMass"]
        lep = np.array(lep)
        non = np.array(non)
        w = np.array(w)
        lep[lep == 0] = np.nan
        non[non == 0] = np.nan
        w[w == 0] = np.nan
        leptonic_reco.append(lep)
        hadronic_reco.append(non)
        w_reco.append(w)
    ax_function(ax_array[0], jet_names,
                w_truth, w_reco,
                colours, n_events,
                density=density, visible_mass=visible_mass,
                peak_mass=Constants.W_mass)
    ax_array[0].set_title("W decay")
    ax_function(ax_array[1], jet_names,
                leptonic_truth, leptonic_reco,
                colours, n_events,
                density=density, visible_mass=visible_mass,
                peak_mass=Constants.t_mass)
    ax_array[1].set_title("Leptonic top decay")
    ax_function(ax_array[2], jet_names,
                hadronic_truth, hadronic_reco,
                colours, n_events,
                density=density, visible_mass=visible_mass,
                peak_mass=Constants.t_mass)
    ax_array[2].set_title("Hadronic top decay")
    leg = ax_array[-1].legend(loc='lower right')
    leg.set_draggable(True)
    for ax in ax_array[1:]:
        ax.set_ylabel(None)
    if has_fig:
        fig.subplots_adjust(top=0.93,
                            bottom=0.1,
                            left=0.08,
                            right=0.97,
                            hspace=0.2,
                            wspace=0.2)
        fig.set_size_inches(12, 5)
    if show:
        plt.show()


def plot_all_jets(eventWise, jet_names, show=True, require_seperate=True):
    """
    Plot all possible pairings of jets by PT order.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    
    """
    fig, ax = plt.subplots(1, 1)
    # get lobal inputs
    eventWise.selected_event = None
    n_events = len(getattr(eventWise, jet_names[0]+'_Label'))
    # prepare the hist parameters
    colours = PlottingTools.get_colours(jet_names)
    hist_params = dict(bins=120, density=False, histtype='step')
    # get the jet data
    all_masses = []
    for name in jet_names:
        all_masses.append(all_jet_masses(eventWise, name, require_seperate=require_seperate))
    hist_params['range'] = np.nanmin(all_masses[0]), np.nanmax(all_masses[0])
    ax.set_title(f"Total b-jet mass")
    for i, name in enumerate(jet_names):
        linewidth = 1+i/2
        alpha = 1-i/(len(jet_names)+1)
        ax.hist(all_masses[i], label=name, linewidth=linewidth, alpha=alpha,
                         color=colours[i], **hist_params)
    ax.set_xlabel("Mass (GeV)")
    ax.set_ylabel(f"Counts in {n_events}")
    ax.legend()
    height = 800
    ax.vlines(40, 0, height, ls='--', colors='r')
    ax.text(40+2., 0.5*height, "Light higgs",
                  rotation='vertical', c='r')
    ax.vlines(125, 0, height, ls='--', colors='r')
    ax.text(125.+2, 0.5*height, "Heavy higgs",
                  rotation='vertical', c='r')
    if show:
        plt.show()


def plot_PT_pairs(eventWise, jet_names, jet_pt_cut=None, show=True, max_tag_angle=0.8):
    """
    Plot all possible pairings of jets by PT order.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
    max_tag_angle : float
        The maximum deltaR betweeen a tag and its jet
         (Default value = 0.8)
    
    """
    fig, ax_array = plt.subplots(3, 3)
    # get lobal inputs
    eventWise.selected_event = None
    heavy, light1, light2 = descendants_masses(eventWise)
    #PlottingTools.make_inputs_table(eventWise, jet_names, ax_array[2, 1], input_names)
    labels = jet_names + ["heavy descendants", "light descendants 1", "light descendants 2"]
    colours = PlottingTools.get_colours(labels)
    all_masses = []
    all_pair_masses = [[], [], [], [], [], [], []]
    for name in jet_names:
        masses, pairs, pair_masses = all_PT_pairs(eventWise, name, jet_pt_cut, max_tag_angle=max_tag_angle)
        all_masses.append(masses)
        for i in range(6):
            all_pair_masses[i].append(pair_masses[i])
    all_masses += [heavy, light1, light2]
    for i in range(6):
        all_pair_masses[i] += [heavy, light1, light2]
    ax_array[0, 0].hist(all_masses, bins=100, density=True, histtype='step', label=labels, color=colours)
    ax_array[0, 0].set_xlabel("Mass (GeV)")
    ax_array[0, 0].set_ylabel(f"Density")

    ax_array[0, 1].set_title(f"Highest and second highest $p_T$ jets")
    ax_array[0, 2].set_title(f"Highest and third highest $p_T$ jets")
    ax_array[1, 0].set_title(f"Highest and lowest $p_T$ jets")
    ax_array[1, 1].set_title(f"Second and third highest $p_T$ jets")
    ax_array[1, 2].set_title(f"Second highest and lowest $p_T$ jets")
    ax_array[2, 0].set_title(f"Third highest and lowest $p_T$ jets")
    for ax, pair in zip(ak.flatten(ax_array)[1:-2], all_pair_masses):
        ax.set_xlabel("Mass (GeV)")
        ax.set_ylabel(f"Density")
        ax.hist(pair, bins=100, histtype='step', label=labels, density=True, color=colours)
    PlottingTools.hide_axis(ax_array[2,1])
    PlottingTools.hide_axis(ax_array[2,2])
    ax_array[2, 2].hist([[]]*len(labels), color=colours, label=labels)
    ax_array[2, 2].legend()
    if show:
        plt.show()
    return all_masses, pair_masses


def plot_best_mass_pairs(eventWise, jet_names, jet_pt_cut=None, show=True, max_tag_angle=0.8,
                         dijet_mass=40):
    """
    Plot a pair that best forms the dijet mass, and the remaining pair.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
    max_tag_angle : float
        The maximum deltaR betweeen a tag and its jet
         (Default value = 0.8)
    
    """
    fig, ax_array = plt.subplots(1, 3)
    # get lobal inputs
    eventWise.selected_event = None
    n_events = len(getattr(eventWise, jet_names[0]+'_Label'))
    colours = PlottingTools.get_colours(jet_names)
    all_masses = []
    all_pair_masses = [[], []]
    for name in jet_names:
        masses, pairs, _ = all_best_mass(eventWise, name, jet_pt_cut, max_tag_angle=max_tag_angle)
        masses = masses[masses>0]
        pairs0 = pairs[:, 0][pairs[:, 0]>0]
        pairs1 = pairs[:, 1][pairs[:, 1]>0]
        all_masses.append(masses.tolist())
        all_pair_masses[0].append(pairs0.tolist())
        all_pair_masses[1].append(pairs1.tolist())
    hist_params = dict(histtype='step', color=colours, bins=50, ls='--')

    #labels = [f"{name}, {len(val)/n_events:.0%} reconstructed" for name, val in zip(jet_names, all_masses)]
    labels = jet_names
    ax_array[0].hist(all_masses, label=labels, **hist_params)
    ax_array[0].set_title(f"All tagged mass")

    #labels = [f"{name}, {len(val)/n_events:.0%} reconstructed" for name, val in zip(jet_names, all_pair_masses[0])]
    labels = jet_names
    ax_array[1].hist(all_pair_masses[0], label=labels, **hist_params)
    ax_array[1].set_title(f"Best matched pair")

    #labels = [f"{name}, {len(val)/n_events:.0%} reconstructed" for name, val in zip(jet_names, all_pair_masses[1])]
    labels = [f"{name}" for name, val in zip(jet_names, all_pair_masses[1])]
    ax_array[2].hist(all_pair_masses[1], label=labels, **hist_params)
    ax_array[2].set_title(f"Remaining pair")
    
    ax_array[2].legend()

    for ax in ax_array:
        ax.set_xlabel("Mass (GeV)")
        ax.set_ylabel(f"Counts in {n_events}")
    if show:
        plt.show()
    return all_masses, all_pair_masses


def all_doubleTagged_jets(eventWise, jet_name, jet_pt_cut=None):
    """
    Calculate the masses of all jets that have been allocated exactly 2 tags.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    jet_pt_cut : float
        required minimum jet PT for the jet to be selected
        if None the value s taken from Constants.py
        (Default = None)
        

    Returns
    -------
    masses : list of floats
        the masses of all jets with 2 tags

    """
    eventWise.selected_event = None
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    masses = []
    filtered_idxs = FormJets.filter_jets(eventWise, jet_name, jet_pt_cut).tolist()
    for event_n in range(n_events):
        if event_n % 10 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        tagged_idxs = np.array([i for i, t in enumerate(getattr(eventWise, jet_name + '_Tags'))
                                if len(t) == 2 and i in filtered_idxs[event_n]])
        if len(tagged_idxs) == 0:
            continue
        for idx in tagged_idxs:
            masses.append(combined_jet_mass(eventWise, jet_name, idx))
    eventWise.selected_event = None
    return masses


def plot_doubleTagged_jets(eventWise, jet_name, show=True):
    """
    Plot the masses of all jets that have been allocated exactly 2 tags.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    jet_name : str
        prefix of the jet's variables in the eventWise
    show : bool
        should this call plt.show()
         (Default value = True)

    """
    eventWise.selected_event = None
    n_events = len(getattr(eventWise, jet_name+'_Label'))
    masses = all_doubleTagged_jets(eventWise, jet_name)
    plt.hist(masses, bins=50, label="Masses of fat jets")
    plt.title("Masses of fat jets")
    plt.xlabel("Mass (GeV)")
    plt.ylabel(f"Counts in {n_events} events")
    if show:
        plt.show()


def link_tags_to_hard(eventWise, hard_process_pids):
    assert eventWise.selected_event is not None
    creators_in_event = eventWise.TagCreators.tolist()
    tags_in_event = eventWise.TagIndex.tolist()
    # get a full list of parents for each tag
    tag_parents = [set() for _ in creators_in_event]
    for i, stack in enumerate(creators_in_event):
        while stack:
            parent = stack.pop()
            if parent not in tag_parents[i]:
                tag_parents[i].add(parent)
                stack += eventWise.Parents[parent].tolist()
    all_created_tags = []
    all_hard_idxs = []
    for pid in hard_process_pids:
        # for each index of the pid find the assocated tags
        hard_idxs1 = np.where(eventWise.MCPID == pid)[0]
        hard_idxs2 = np.where(eventWise.MCPID == -pid)[0]
        # ensure we don't take chains
        hard_idxs = Components.edge_instance(eventWise, *hard_idxs1,
                                             first=True)
        hard_idxs.update(Components.edge_instance(eventWise, *hard_idxs2,
                                                  first=True))
        hard_idxs = sorted(hard_idxs)
        all_hard_idxs.append(hard_idxs)
        created_tags = [[idx for idx, parents in zip(tags_in_event, tag_parents)
                         if hard_idx in parents]
                        for hard_idx in hard_idxs]
        all_created_tags.append(created_tags)
    return all_hard_idxs, all_created_tags


def find_additional_decay_product(eventWise, wanted_pid):
    """ Finds additional pids from the particles that created the tags """
    wanted_pid = int(wanted_pid)
    eventWise.selected_event = None
    name = f"Additional{wanted_pid}"
    if name in eventWise.columns:
        return getattr(eventWise, name)
    n_events = len(eventWise.MCPID)
    additional = []
    for event_n in range(n_events):
        if event_n % 100 == 20:
            print(f"{event_n/n_events:.1%}", end='\r', flush=True)
        eventWise.selected_event = event_n
        creators = eventWise.TagCreators
        additional.append([])
        # check for the additional pid that is wanted
        for hard_idxs in creators:
            children = ak.flatten(eventWise.Children[hard_idxs])
            is_wanted = children[np.abs(eventWise.MCPID[children]) == wanted_pid].tolist()
            additional[-1].append(is_wanted)
    eventWise.selected_event = None
    additional = ak.from_iter(additional)
    eventWise.append(**{name: additional})
    return additional


def descendants_masses(eventWise, hard_process_pids, additional_decay_pid=None, use_jetInputs=True, batch_length=np.inf):
    """
    From the JetInputs, calculate the masses of tags 
    as grouped by had process pid, or speperatly if no hard process pid given.
    Effectivly shows the mass that would eb obtained by perfect clustering.

    Parameters
    ----------
    eventWise : EventWise
        dataset containing the jets
    hard_process_pids : list of int
       the hard proccess pids that should be used to group tags
    use_jetInputs : bool
        should only the particle in JetInputs be considered
         (Default value = True)
    

    Returns
    -------
    allocated_tags : dict of list of list of float
        Dictionary keys are the hard pid.
        Outer list is a list of events.
        Inner list is the tags attributed to each incedent of a hard_process pid,
        sorted by most observable.
    descendants_mass : dict of list of list of float
        Same format as allocated tags.
        Dictionary keys are the hard pid.
        Outer list is a list of events.
        Inner list is the observable mass to each incedent of a hard_process pid,
        sorted by most observable.

    """
    eventWise.selected_event = None
    tag_names = [f"DescendantTags{int(pid)}" for pid in hard_process_pids]
    mass_names = [f"DescendantMass{int(pid)}" for pid in hard_process_pids]
    n_events = len(eventWise.JetInputs_SourceIdx)
    allocated_tags = {pid: getattr(eventWise, k, [])
                      for pid, k in zip(hard_process_pids, tag_names)}
    descendants_mass = {pid: getattr(eventWise, k, [])
                        for pid, k in zip(hard_process_pids, mass_names)}
    # check they all have the same number
    num_completed = len(descendants_mass[hard_process_pids[0]])
    for pid in hard_process_pids:
        num_tags = len(allocated_tags[pid])
        num_masses = len(descendants_mass[pid])
        if num_masses != num_completed or num_tags != num_completed:
            # eraise all
            num_completed = 0
            allocated_tags = {pid: [] for pid in allocated_tags}
            descendants_mass = {pid: [] for pid in descendants_mass}
            break
    # if we finished return now
    if num_completed == n_events:
        return allocated_tags, descendants_mass
    # if we haven't finished, work out how far to go
    end_point = min(n_events, num_completed + batch_length)
    print(f"Starting at {num_completed/n_events:.0%}, ending at {end_point/n_events:.0%}")
    # and turn the dicts into dicts of lists
    allocated_tags = {pid: ak.to_list(allocated_tags[pid])
                      for pid in allocated_tags}
    descendants_mass = {pid: ak.to_list(descendants_mass[pid])
                        for pid in descendants_mass}
    if additional_decay_pid is not None:
        additional = find_additional_decay_product(eventWise,
                                                   additional_decay_pid)
    for event_n in range(num_completed, end_point):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r', flush=True)
        eventWise.selected_event = event_n
        tags_in_event = eventWise.TagIndex.tolist()
        # get the decendants from each tag
        tag_decendants = [FormShower.descendant_idxs(eventWise, idx)
                          for idx in tags_in_event]
        if use_jetInputs:
            # select only particles that have already been used in sourceidx
            valid = eventWise.JetInputs_SourceIdx
            tag_decendants = [decends.intersection(valid) for decends
                              in tag_decendants]
        if additional_decay_pid is not None:
            tag_decendants = [decends.union(other) for decends, other in
                              zip(tag_decendants, additional[event_n])]
        tag_decendants = np.array(tag_decendants)
        _, all_created_tags = link_tags_to_hard(eventWise, hard_process_pids)
        for pid, created_tags in zip(hard_process_pids, all_created_tags):
            created_mass = np.zeros(len(created_tags))
            for i, hard_instance in enumerate(created_tags):
                idx_in_tag_list = [tags_in_event.index(idx) for idx in hard_instance]
                descendants = set().union(*tag_decendants[idx_in_tag_list])
                mass = cluster_mass(eventWise, descendants)
                created_mass[i] = mass
            order = np.argsort(created_mass)[::-1]
            # add these to arrays
            allocated_tags[pid].append(np.array(created_tags)[order])
            descendants_mass[pid].append(created_mass[order])
    allocated_tags = {k: ak.from_iter(v) for k, v in allocated_tags.items()}
    descendants_mass = {k: ak.from_iter(v) for k, v in descendants_mass.items()}
    eventWise.selected_event = None
    append_content = {f"DescendantTags{int(k)}": v
                      for k, v in allocated_tags.items()}
    append_content.update({f"DescendantMass{int(k)}": v 
                          for k, v in descendants_mass.items()})
    eventWise.append(**append_content)
    return allocated_tags, descendants_mass


def identify_leptonic_top(eventWise, append=True):
    eventWise.selected_event = None
    leptonic_name = "LeptonicTop"
    hadronic_name = "HadronicTop"
    if leptonic_name in eventWise.columns:
        content = {name: getattr(eventWise, name)
                   for name in [leptonic_name, hadronic_name]}
        return content
    leptonic = []
    hadronic = []
    n_events = len(eventWise.MCPID)
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r', flush=True)
        eventWise.selected_event = event_n
        tops = [i for i in ak.flatten(eventWise.TagCreators)
                if abs(eventWise.MCPID[i]) == 6]
        # one of these has a W below it
        w = next(i[0] for i in eventWise.TagCreators
                 if i not in tops)
        # search for the hadronic top
        stack = eventWise.Parents[w].tolist()
        while stack:
            check = stack.pop()
            if check in tops:
                hadronic.append(check)
                leptonic.append(next(t for t in tops if t != check))
                break
            else:
                stack += eventWise.Parents[check].tolist()
    leptonic = ak.from_iter(leptonic)
    hadronic = ak.from_iter(hadronic)
    new_content = {leptonic_name: leptonic,
                   hadronic_name: hadronic}
    if append:
        eventWise.append(**new_content)
    eventWise.selected_event = None
    return new_content


def semileptonic_descendants_masses(eventWise, use_jetInputs=True, append=True):
    """ Find the observable mass of leptonic and the non leptonic top """
    eventWise.selected_event = None
    leptonic_name = "LeptonicMass"
    hadronic_name = "HadronicMass"
    w_name = "WMass"
    if leptonic_name in eventWise.columns:
        content = {name: getattr(eventWise, name) for name in
                   [leptonic_name, hadronic_name, w_name]}
        return content
    top_content = identify_leptonic_top(eventWise)
    leptonic_top = top_content["LeptonicTop"]
    hadronic_top = top_content["HadronicTop"]
    n_events = len(leptonic_top)
    leptonic = np.zeros(n_events, dtype=float)
    hadronic = np.zeros(n_events, dtype=float)
    w = np.zeros(n_events, dtype=float)
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r', flush=True)
        eventWise.selected_event = event_n
        # the non leptonic top wil 
        # get the decendants from each tag
        lep_decendants = FormShower.descendant_idxs(eventWise,
                                                    leptonic_top[event_n])
        non_decendants = FormShower.descendant_idxs(eventWise,
                                                    hadronic_top[event_n])
        # get the w from the hadronic_top
        w_idx = next(idx for idx in eventWise.Children[hadronic_top[event_n]]
                     if abs(eventWise.MCPID[idx]) == 24)
        w_decendants = FormShower.descendant_idxs(eventWise, w_idx)
        if use_jetInputs:
            # select only particles that have already been used in sourceidx
            valid = set(eventWise.JetInputs_SourceIdx)
            lep_decendants = lep_decendants.intersection(valid)
            non_decendants = non_decendants.intersection(valid)
            w_decendants = w_decendants.intersection(valid)
        leptonic[event_n] = cluster_mass(eventWise, lep_decendants)
        hadronic[event_n] = cluster_mass(eventWise, non_decendants)
        w[event_n] = cluster_mass(eventWise, w_decendants)
    content = {leptonic_name: leptonic,
               hadronic_name: hadronic,
               w_name: w}
    content.update(top_content)
    if append:
        eventWise.append(**content)
    eventWise.selected_event = None
    return content
   

def semileptonictop_jet_cuts(eventWise, leptonic_top, jet_name, require_w_seperate=False):
    assert eventWise.selected_event is not None
    # we will return some kinematics too
    # if they have been calculated before the return
    lepton_data = [None, None]
    # start by checking if the jets pass cuts
    # the b jets must be seperate
    mcpid = eventWise.MCPID
    # bjets are created by the tops
    b_mask = np.abs(mcpid[ak.flatten(eventWise.TagCreators)]) == 6
    b_jet_tags = set(eventWise.TagIndex[b_mask])
    jet_tags = getattr(eventWise, jet_name + "_Tags")
    b_jets = [i for i, tags in  enumerate(jet_tags)
              if b_jet_tags.intersection(tags)]
    if len(b_jets) < 2:
        #return 0
        return False, lepton_data
    if require_w_seperate:
        w_jet_tags = set(eventWise.TagIndex[~b_mask])
        w_jets = [i for i, tags in  enumerate(jet_tags)
                  if w_jet_tags.intersection(tags)]
        if len(w_jets) < 2:
            return False, lepton_data
    # now check all jets pass the pt and eta requirments
    jet_parent = getattr(eventWise, jet_name + "_Parent")
    jet_pt = getattr(eventWise, jet_name + "_PT")
    jet_px = getattr(eventWise, jet_name + "_Px")
    jet_py = getattr(eventWise, jet_name + "_Py")
    jet_pz = getattr(eventWise, jet_name + "_Pz")
    jet_phi = getattr(eventWise, jet_name + "_Phi")
    jet_rapidity = getattr(eventWise, jet_name + "_Rapidity")
    # also record the locations for later
    jet_angular = []
    jet_linear = []
    for i, tags in enumerate(jet_tags):
        if len(tags):
            root = np.where(jet_parent[i] == -1)[0][0]
            if jet_pt[i][root] < 30:
                # don't return a partial jet_linear
                return False, lepton_data
                #return 1
            if abs(jet_rapidity[i][root]) > 2.4:
                return False, lepton_data
                #return 2
            jet_angular.append([jet_rapidity[i][root],
                                jet_phi[i][root]])
            jet_linear.append([jet_px[i][root],
                               jet_py[i][root],
                               jet_pz[i][root]])
    jet_angular = np.array(jet_angular)
    jet_linear = np.array(jet_linear)
    # now the cuts depend on the leptonic decay
    rapidity = eventWise.Rapidity
    phi = eventWise.Phi
    pt = eventWise.PT
    jet_inputs = eventWise.JetInputs_SourceIdx
    # get the w that decays from the top
    leptonic_w = next(idx for idx in eventWise.Children[leptonic_top]
                      if abs(mcpid[idx]) == 24)
    # move to the end of it's chain
    leptonic_w = Components.edge_instance(eventWise, leptonic_w, first=False).pop()
    # then check the missing PT requierment
    neutrino = [idx for idx in eventWise.Children[leptonic_w]
                if abs(mcpid[idx]) in [12, 14]]
    if pt[neutrino] < 50:
        # as we don't have the lepton yet we cannot return it
        return False, lepton_data
        #return 3
    # was the event was a muon decay of an electron decay?
    lepton = [idx for idx in eventWise.Children[leptonic_w]
              if abs(mcpid[idx]) in [11, 13]]
    assert len(lepton) == 1, "Leptonic W appears to decay to more than one lepton"
    lepton = lepton[0]
    lepton_data[0] = lepton
    # simplest lepton requirment is rapidity, start there
    if abs(rapidity[lepton]) > 2.4:
        return False, lepton_data
        #return 4
    # check that the lepton is well enough spaced from the closest jet
    lepton_angular = np.array([rapidity[lepton], phi[lepton]])
    lepton_linear = np.array([eventWise.Px[lepton],
                              eventWise.Py[lepton], 
                              eventWise.Pz[lepton]])
    lepton_data[1] = lepton_linear
    angular_seperation2 = np.sum((jet_angular - lepton_angular)**2, axis=1)
    jet_magnitude2 = np.sum(jet_linear**2, axis=1)
    lepton_magnitude2 = np.sum(lepton_linear**2)
    relative_pt2 = lepton_magnitude2 - jet_linear.dot(lepton_linear)/jet_magnitude2
    if np.min(relative_pt2) < 40**2 and np.min(angular_seperation2) < 0.4:
        # lepton is too close to a jet
        return False, lepton_data
        #return 5
    # work out the pt min requirment
    if abs(mcpid[lepton]) == 11:
        # the lepton is an electron
        # we need to know if it is isolated
        cone_mask = ((lepton_angular[0] - rapidity[jet_inputs])**2 
                     + (lepton_angular[0] - phi[jet_inputs])**2) < 0.3**2
        in_cone = jet_inputs[cone_mask]
        # we only want uncharged particles
        particle_database = PDGNames.Identities()
        charge_mask = [particle_database.charges[mcpid[idx]] == 0
                       for idx in in_cone]
        in_cone = in_cone[charge_mask].tolist()
        cone_pt2 = (np.sum(eventWise.Px[in_cone])**2
                    + np.sum(eventWise.Py[in_cone]**2))
        if cone_pt2 < 0.05**2:
            # its an isolated electron
            lepton_pt_min = 55
        else:
            lepton_pt_min = 120
    else:
        # it's a muon
        lepton_pt_min = 55
    if pt[lepton] < lepton_pt_min:
        return False, lepton_data
        #return 6
    # if we got here event passes
    return True, lepton_data
    #return 7


def semileptonic_reconstructed_masses(eventWise, jet_name, recalculate=False,
                                      append=True):
    eventWise.selected_event = None
    leptonic_name = jet_name + "_LeptonicMass"
    hadronic_name = jet_name + "_HadronicMass"
    w_name = jet_name + "_WMass"
    if leptonic_name in eventWise.columns and not recalculate:
        content = {name: getattr(eventWise, name) for name in
                   [leptonic_name, hadronic_name, w_name]}
        return content
    top_content = identify_leptonic_top(eventWise, append=False)
    leptonic_top = top_content["LeptonicTop"]
    hadronic_top = top_content["HadronicTop"]
    n_events = len(leptonic_top)
    leptonic = np.zeros(n_events, dtype=float)
    hadronic = np.zeros(n_events, dtype=float)
    w = np.zeros(n_events, dtype=float)
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r', flush=True)
        eventWise.selected_event = event_n
        passes, (lepton, lepton_linear) = \
            semileptonictop_jet_cuts(eventWise,
                                     leptonic_top[event_n],
                                     jet_name)
        if not passes:
            continue
        # start with the hadronic w mass
        nontop_tags = {tag for tag, tag_creator in
                       zip(eventWise.TagIndex, eventWise.TagCreators)
                       if tag_creator != leptonic_top[event_n]
                       and tag_creator != hadronic_top[event_n]}
        nontop_jets = np.fromiter((i for i, tags in
                                   enumerate(getattr(eventWise,
                                                     jet_name + "_Tags"))
                                   if nontop_tags.intersection(tags)),
                                  dtype=int)
        nontop_mass = combined_jet_mass(eventWise, jet_name, nontop_jets)
        w[event_n] = nontop_mass
        # the nonleptoic top is easy,
        # it is just the combination of the three jets
        nonlep_tags = {tag for tag, tag_creator in
                       zip(eventWise.TagIndex, eventWise.TagCreators)
                       if tag_creator != leptonic_top[event_n]}
        nonlep_jets = np.fromiter((i for i, tags in
                                   enumerate(getattr(eventWise,
                                                     jet_name + "_Tags"))
                                   if nonlep_tags.intersection(tags)),
                                  dtype=int)
        nonlep_mass = combined_jet_mass(eventWise, jet_name, nonlep_jets)
        hadronic[event_n] = nonlep_mass
        # the leptonic mass is more fussy
        # start by getting the missing Px Py
        missing_px = -np.sum(eventWise.JetInputs_Px)
        missing_py = -np.sum(eventWise.JetInputs_Py)
        missing_pt = np.array([missing_px, missing_py])
        mag_missing_pt2 = np.sum(missing_pt**2)
        mag_lepton_pt2 = np.sum(lepton_linear[:2]**2)
        lepton_dot_missing_pt = np.sum(lepton_linear[:2]*missing_pt)
        # this is then the neutrinos px py
        # a quadratic is used to solve for the pz f the neutrino
        w_mass2 = Constants.W_mass
        quad_a = mag_lepton_pt2
        quad_b = -(w_mass2*lepton_linear[2]**2 
                   + 2*lepton_dot_missing_pt*lepton_linear[2])
        quad_c = (lepton_linear[2]**2 * mag_missing_pt2
                  - (w_mass2/2)**2
                  - w_mass2*lepton_dot_missing_pt
                  + mag_lepton_pt2*mag_missing_pt2
                  - lepton_dot_missing_pt**2)
        # if the quadratic is complex give up, or both negative
        quad_det = quad_b**2 - 4*quad_a*quad_c
        if quad_det < quad_b:
            continue
        quad_det_root = np.sqrt(quad_det)
        # now we have two roots
        pz_roots = np.array([(-quad_b + quad_det_root)/(2*quad_a),
                             (-quad_b - quad_det_root)/(2*quad_a)])
        # if either of these produce a tachonic top we can rule them out
        neutrino_momentums = np.array([np.concatenate((missing_pt, [pz_roots[0]])),
                                       np.concatenate((missing_pt, [pz_roots[1]]))])
        w_momentums = lepton_linear + neutrino_momentums
        lepton_energy = eventWise.Energy[lepton]
        w_energies = np.sqrt(np.sum(neutrino_momentums**2, axis=1)) + lepton_energy
        # w may be off it's mass shell
        # get the jet from the leptonic top
        leptonic_tag = next(tag for tag, creator in
                            zip(eventWise.TagIndex, eventWise.TagCreators)
                            if creator==leptonic_top[event_n])
        lep_jet = next(i for i, tags in
                       enumerate(getattr(eventWise, jet_name + "_Tags"))
                       if leptonic_tag in tags)
        jet_root = getattr(eventWise, jet_name + "_Parent")[lep_jet] == -1
        jet_root = np.where(jet_root)[0][0]
        jet_energy = getattr(eventWise, jet_name + "_Energy")[lep_jet][jet_root]
        jet_px = getattr(eventWise, jet_name + "_Px")[lep_jet][jet_root]
        jet_py = getattr(eventWise, jet_name + "_Py")[lep_jet][jet_root]
        jet_pz = getattr(eventWise, jet_name + "_Pz")[lep_jet][jet_root]
        jet_momentum = np.array([jet_px, jet_py, jet_pz])
        # decide which w reconstruction to use
        top_momentums = w_momentums + jet_momentum
        top_energies = w_energies + jet_energy
        top_masses2 = top_energies**2 - np.sum(top_momentums**2, axis=1)
        if np.all(top_masses2 > 0):
            # pick the mass that best recon
            real_top_mass2 = Constants.t_mass**2
            chose = np.argmin(np.abs(top_masses2 - real_top_mass2))
            leptonic[event_n] = np.sqrt(top_masses2[chose])
        elif np.any(top_masses2 > 0):
            # pick the non tachionic mass
            leptonic[event_n] = np.sqrt(top_masses2[top_masses2>0])
        # else just continue to the next event
    content = {leptonic_name: leptonic,
               hadronic_name: hadronic,
               w_name: w}
    content.update(top_content)
    if append:
        eventWise.append(**content)
    eventWise.selected_event = None
    return content


if __name__ == '__main__':
    from jet_tools import Components
    best_name = InputTools.get_file_name("Name the eventWise file? ", 'awkd').strip()
    if best_name:
        ew = Components.EventWise.from_file(best_name)
        jet_names = FormJets.get_jet_names(ew)
        
        if len(jet_names) > 4:
            sel_jet_names = []
            next_name = True
            while next_name:
                next_name = InputTools.list_complete(f"Add jet {len(sel_jet_names)+1} to plot; (blank to stop, 'all' for all) ", jet_names).strip()
                if next_name == 'all':
                    break
                elif next_name == '':
                    if sel_jet_names:
                        jet_names = sel_jet_names
                else:
                    sel_jet_names.append(next_name)
        #plot_PT_pairs(ew, jet_names, True)
        options = ['means', 'hist', 'scatter']
        choice = InputTools.list_complete("Which kind of plot? ", options).strip()
        plot_correct_pairs(ew, jet_names, True, choice)
        input()


