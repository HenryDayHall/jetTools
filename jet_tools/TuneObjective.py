from . import TrueDenominator, FormJets

def GetStages(eventWise, n_steps_back=1, n_steps_forward=None):
    """
    Get lists representing the perfect cluster, and a chosen number of stages either side.

    If the clustering process has a stopping parameter, then different clusters
    can be seen as points in a linear progression from many small jets to
    a few large jets. The perfect clusters exist somewhere along that path.
    This function returns the prefect clusters, chosen by looking at the showers in
    MC truth, and a chosen number of steps before and after them.

    Parameters
    ----------
    eventWise : EventWise
        data object, should have an event selected.
    n_steps_back : int
        number of steps before the perfect clustering to include
        default is 1
    n_steps_forward : int
        number of steps after the perfect clustering to include
        default is equal to n_steps_back

    Returns
    -------
    perfect_clusters : list of ints
        Each list represents a jet in the event.
        The numbers are the indices in the JetInput lists.
    steps_before : list of list of ints
        Outer list represents each step, starting from earliest,
        progressing towards the prefect clusters.
        Inner lists are structured as in perfect_clusters
    steps_after : list of list of ints
        Outer list represents each step, starting from point
        following the perfect clusters, progressing towards
        more overclustering.
        Inner lists are structured as in perfect_clusters
    """
    if n_steps_forward is None:
        n_steps_forward = n_steps_back

    assert ew.selected_event is not None

    if not hasattr(ew, "Solution"):
        event_n = ew.selected_event
        ew.selected_event = None
        TrueDenominator.append_solution_and_weights(ew)
        ew.selected_event = event_n

    source_idx = ew.JetInputs_SourceIdx
    solutions = ew.Solution
    perfect_clusters = [np.where(np.in1d(sol_jet, source_idx))[0]
                        for sol_jet in solutions]


    return perfect_clusters, steps_before, steps_after

def get_default_clustering():
    cluster_class = FormJets.GeneralisedKT
    params = {"DeltaR": 1000., "ExpofPTInput": -1, 
              "ExpofPTFormatInput": "genkt", "PhyDistance": "angular"}
    return cluster_class, params


def get_prior_steps(ew, perfect_clusters):
    n_clusters = len(perfect_clusters)
    distances = []
    in_which_cluster = []
    pseudojet_label = []
    cluster_class, params = get_default_clustering()
    jets = []
    for cluster_n, indices in enumerate(perfect_clusters):
        energies = ew.JetInputs_Energy[indices]
        pxs = ew.JetInputs_Px[indices]
        pys = ew.JetInputs_Py[indices]
        pzs = ew.JetInputs_Pz[indices]
        pts = ew.JetInputs_PT[indices]
        raps = ew.JetInputs_Rapidity[indices]
        phis = ew.JetInputs_Phi[indices]
        jet = cluster_class.from_kinematics(
                energies, pxs, pys, pzs,
                pts, raps, phis,
                dict_jet_params = params)
        jet.run()
        jets.append(jet)
        to_use = (jet.Rank != -1) * (jet.Label != -1)
        pseudojet_label += list(jet.Label[to_use])
        in_which_cluster += [cluster_n] * sum(to_use)
        distances += list(jet.JoinDistance[to_use])
    distance_order = np.argsort(distances)[::-1]
    prior_steps = []
    n_splits_in_cluster = np.zeros(n_clusters)
    last_jets = perfect_clusters
    for split_index in distance_order[:n_steps_back]:
        splitting_jet = jets[in_which_cluster[split_index]]
        labels = splitting_jet.Label
        pseudojet_that_splits = pseudojet_label[split_index]
        idx = np.where(labels == pseudojet_that_splits)[0][0]
        child1 = jets.Child1[idx]
        child2 = jets.Child2[idx]
        if child1 == -1:
            prior_steps.append(last_jets)
            continue
        part1 = jet.get_decendants(last_only, start_idx=child1)



        

    pass
    

