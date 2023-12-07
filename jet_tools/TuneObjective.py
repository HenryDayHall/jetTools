from . import TrueDenominator
from .spectraljet import FormJets, CALEFunctions, Components
import numpy as np
from matplotlib import pyplot as plt
import awkward as ak

def append_PerfectBeforeAfter(eventWise):
    eventWise.selected_event = None
    n_events = len(eventWise.JetInputs_SourceIdx)
    perfect_clusters = []
    before = []
    after = []
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        perfect, bfr, aft = GetStages(eventWise)
        perfect_clusters.append(perfect)
        before.append(bfr[0])
        after.append(aft[0])
    eventWise.append(JetInputs_Solution=perfect_clusters,
                     JetInputs_BeforeSolution=before,
                     JetInputs_AfterSolution=after)
    return perfect_clusters, before, after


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

    assert eventWise.selected_event is not None

    if not hasattr(eventWise, "Solution"):
        event_n = eventWise.selected_event
        eventWise.selected_event = None
        TrueDenominator.append_solution_and_weights(eventWise)
        eventWise.selected_event = event_n

    source_idx = eventWise.JetInputs_SourceIdx
    solutions = eventWise.Solution
    perfect_clusters = [np.where(np.isin(source_idx, sol_jet))[0]
                        for sol_jet in solutions]
    perfect_clusters = [c for c in perfect_clusters if len(c)]
    steps_before = get_prior_steps(eventWise, perfect_clusters, n_steps_back)
    steps_after = get_next_steps(eventWise, perfect_clusters, n_steps_forward)
    return perfect_clusters, steps_before, steps_after


def get_default_clustering():
    """
    Get default clustering class and parameters.
    Used to determine steps before and after

    Returns
    -------
    cluster_class : class
        Clustering class derived from FormJets.Clustering
    params : dict
        Parameters for the clustering
    """
    cluster_class = FormJets.GeneralisedKT
    params = {"DeltaR": 1000., "ExpofPTInput": -1, 
              "ExpofPTFormatInput": "genkt", "PhyDistance": "angular"}
    return cluster_class, params


def get_prior_steps(eventWise, perfect_clusters, n_steps_back):
    """
    Get lists representing the steps before the specified clusters.


    If the clustering process has a stopping parameter, then different clusters
    can be seen as points in a linear progression from many small jets to
    a few large jets. The perfect clusters exist somewhere along that path.
    This function returns the steps before the specified clusters
    would be formed, by reclustering each cluster with 
    Cambridge-Aachen and splitting.

    Parameters
    ----------
    eventWise : EventWise
        data object, should have an event selected.
    perfect_clusters : list of ints
        Each list represents a jet in the event.
        The numbers are the indices in the JetInput lists.
    n_steps_back : int
        number of steps before the perfect clustering to include

    Returns
    -------
    steps_before : list of list of ints
        Outer list represents each step, starting from earliest,
        progressing towards the prefect clusters.
        Inner lists are structured as in perfect_clusters

    """
    n_clusters = len(perfect_clusters)
    distances = []
    in_which_cluster = []
    pseudojet_label = []
    cluster_class, params = get_default_clustering()
    jets = []
    for cluster_n, indices in enumerate(perfect_clusters):
        energies = eventWise.JetInputs_Energy[indices]
        pxs = eventWise.JetInputs_Px[indices]
        pys = eventWise.JetInputs_Py[indices]
        pzs = eventWise.JetInputs_Pz[indices]
        pts = eventWise.JetInputs_PT[indices]
        raps = eventWise.JetInputs_Rapidity[indices]
        phis = eventWise.JetInputs_Phi[indices]
        jet = cluster_class.from_kinematics(
                energies, pxs, pys, pzs,
                pts, raps, phis,
                dict_jet_params=params,
                run=True)
        jets.append(jet)
        to_use = (jet.Rank != -1) * (jet.Label != -1)
        pseudojet_label += list(jet.Label[to_use])
        in_which_cluster += [cluster_n] * sum(to_use)
        distances += list(jet.JoinDistance[to_use])
    distance_order = np.argsort(distances)[::-1]
    prior_steps = []
    n_splits_in_cluster = np.zeros(n_clusters)
    last_clusters = perfect_clusters
    for split_index in distance_order[:n_steps_back]:
        cluster_that_splits = in_which_cluster[split_index]
        splitting_jet = jets[cluster_that_splits]
        labels = splitting_jet.Label
        pseudojet_that_splits = pseudojet_label[split_index]
        idx = np.where(labels == pseudojet_that_splits)[0][0]
        child1 = splitting_jet.Child1[idx]
        child2 = splitting_jet.Child2[idx]
        if child1 == -1:
            prior_steps.append(last_clusters)
            continue
        part1 = splitting_jet.get_decendants(last_only=True, start_idx=child1)
        part1 = perfect_clusters[cluster_that_splits][part1]
        part2 = splitting_jet.get_decendants(last_only=True, start_idx=child2)
        part2 = perfect_clusters[cluster_that_splits][part2]
        test_idx = part1[0]
        next_clusters = [part for part in last_clusters
                         if test_idx not in part]
        next_clusters.append(part1)
        next_clusters.append(part2)
        prior_steps.append(next_clusters)
        last_clusters = next_clusters
    for _ in range(len(prior_steps), n_steps_back):
        prior_steps.append(last_clusters)
    return prior_steps


def get_next_steps(eventWise, perfect_clusters, n_steps_forward):
    """
    Get lists representing the clusters formed after the specified confuguration.

    If the clustering process has a stopping parameter, then different clusters
    can be seen as points in a linear progression from many small jets to
    a few large jets. The perfect clusters exist somewhere along that path.
    This function returns the steps following perfect clusters.

    Parameters
    ----------
    eventWise : EventWise
        data object, should have an event selected.
    perfect_clusters : list of ints
        Each list represents a jet in the event.
        The numbers are the indices in the JetInput lists.
    n_steps_forward : int
        number of steps after the perfect clustering to include
        default is equal to n_steps_back

    Returns
    -------
    steps_after : list of list of ints
        Outer list represents each step, starting from point
        following the perfect clusters, progressing towards
        more overclustering.
        Inner lists are structured as in perfect_clusters
    """
    cluster_class, params = get_default_clustering()
    n_clusters = len(perfect_clusters)
    energies = np.zeros(n_clusters)
    pxs = np.zeros(n_clusters)
    pys = np.zeros(n_clusters)
    pzs = np.zeros(n_clusters)
    for cluster_n, indices in enumerate(perfect_clusters):
        energies[cluster_n] = np.sum(eventWise.JetInputs_Energy[indices])
        pxs[cluster_n] = np.sum(eventWise.JetInputs_Px[indices])
        pys[cluster_n] = np.sum(eventWise.JetInputs_Py[indices])
        pzs[cluster_n] = np.sum(eventWise.JetInputs_Pz[indices])
    jet = cluster_class.from_kinematics(energies, pxs, pys, pzs,
                                        dict_jet_params=params,
                                        run=False)
    jet.setup_internal()
    jet_labels = jet.Label
    group_labels = [l for l in jet_labels[jet_labels != -1]]
    last_clusters = [list(c) for c in perfect_clusters]
    steps_after = []
    for step_n in range(n_steps_forward):
        if len(group_labels) < 2:
            steps_after += [last_clusters]*(n_steps_forward-step_n)
            break
        idx1, idx2 = jet.chose_pair()
        jet.step(idx1, idx2)
        cluster_idx1 = group_labels.index(idx1)
        cluster_idx2 = group_labels.index(idx2)
        next_clusters = [c for i, c in enumerate(last_clusters)
                         if i != cluster_idx1 and i != cluster_idx2]
        next_clusters.append(last_clusters[cluster_idx1] + last_clusters[cluster_idx2])
        next_group_label = np.nanmax(group_labels) + 1
        group_labels = [l for i, l in enumerate(group_labels)
                        if i != cluster_idx1 and i != cluster_idx2]
        group_labels.append(next_group_label)
        steps_after.append(next_clusters)
        last_clusters = next_clusters
    return steps_after


def generalised_distance2(rapidity, phi, exponent):
    rapidity_column = np.expand_dims(rapidity, 1)
    rapidity_distances = np.abs(rapidity - rapidity_column)
    phi_column = np.expand_dims(phi, 1)
    phi_distances = Components.angular_distance(phi, phi_column)
    distances2 = (phi_distances**exponent + rapidity_distances**exponent)**(2./exponent)
    return distances2


def pt_weight(pts, distances2, exponent):
    pts = ak.to_numpy(pts)
    pt_col = pts.reshape(-1, 1)
    weight = pts * np.sum(pt_col * distances2**0.5, axis=0)**exponent
    return weight


def exp_affinity(distances2, exponent, sigma):
    affinity = np.exp(-distances2**(0.5*exponent) / (2*sigma**2))
    return affinity


def inverse_affinity(distances2, exponent):
    affinity = distances2**(-0.5*exponent)
    return affinity


def ncut_metric(indices, eventWise,
                get_distance2=generalised_distance2, distance_params={'exponent':2.},
                get_affinity=exp_affinity, affinity_params={'sigma':1., 'exponent':1.},
                get_weight=pt_weight, weight_params={'exponent':0.}):
    """
    Calculate the normalised cut metric for a set of clusters.

    Parameters
    ----------
    indices : iterable of iterable of ints
        Each iterable of ints represents a cluster.
        The numbers are the indices in the JetInput lists.
    eventWise : EventWise
        data object, should have an event selected.

    Returns
    -------
    ncut : float
        the ncut metric for the clusters
    """
    rapidities = eventWise.JetInputs_Rapidity
    phis = eventWise.JetInputs_Phi
    pts = eventWise.JetInputs_PT
    distance2 = get_distance2(rapidities, phis, **distance_params)
    affinities = get_affinity(distance2, **affinity_params)
    weights = get_weight(pts, distance2, **weight_params)
    ncut = 0.
    n_points = len(pts)
    all_points = range(n_points)
    for cluster in indices:
        connection = np.sum(affinities[p_in, p_out] for p_in in cluster
                            for p_out in all_points if p_out not in cluster)
        weight = np.sum(weights[cluster])
        ncut += connection/weight
    return ncut


def apply_metric(eventWise, metric):
    """
    Apply a metric to the clusters before, after and at the solution.

    Parameters
    ----------
    eventWise : EventWise
        data object
    metric : function
        function that of the form;
        metric(indices : iterable of iterable of ints,
               eventWise : EventWise) -> iterable of floats

    Returns
    -------
    metric_solution : list of floats
        the metric applied on the solution step
    metric_before : list of floats
        the metric applied to the step before the solution
    metric_after : list of floats
        the metric applied to the step after the solution
    """
    eventWise.selected_event = None
    n_events = len(eventWise.JetInputs_SourceIdx)
    metric_solution = np.empty(n_events)
    metric_before = np.empty(n_events)
    metric_after = np.empty(n_events)
    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:.1%}", end='\r')
        eventWise.selected_event = event_n
        solution = metric(eventWise.JetInputs_Solution, eventWise)
        before = metric(eventWise.JetInputs_BeforeSolution, eventWise)
        after = metric(eventWise.JetInputs_AfterSolution, eventWise)
        metric_solution[event_n] = solution
        metric_before[event_n] = before
        metric_after[event_n] = after
    return metric_solution, metric_before, metric_after


def fall_rise(metric_solution, metric_before, metric_after):
    fall = metric_before - metric_solution
    average_fall = np.nanmean(fall)
    std_fall = np.nanstd(fall)
    rise = metric_after - metric_solution
    average_rise = np.nanmean(rise)
    std_rise = np.nanstd(rise)
    return average_fall, std_fall, average_rise, std_rise


def get_metric_hypers(eventWise, metric_name, distance_params, affinity_params, weight_params):
    if "JetInputs_Solution" not in eventWise.columns:
        append_PerfectBeforeAfter(eventWise)
    def metric(indices, eventWise):
        return ncut_metric(indices, eventWise,
                           distance_params=distance_params,
                           affinity_params=affinity_params,
                           weight_params=weight_params)
    metric_solution, metric_before, metric_after = apply_metric(eventWise, metric)
    average_fall, std_fall, average_rise, std_rise = fall_rise(metric_solution, metric_before, metric_after)
    hypers = {metric_name+'_AverageFall': average_fall,
              metric_name+'_StdFall': std_fall,
              metric_name+'_AverageRise': average_rise,
              metric_name+'_StdRise': std_rise}
    for part, param_dict in {'Affinity':affinity_params, 'Distance': distance_params,
                             'Weight':weight_params}.items():
        for key, value in param_dict.items():
            hypers[f"{metric_name}_{part}{key.capitalize()}"] = value
    return hypers


def scan(eventWise):
    all_hypers = {}
    i = 0

    for distance_exponent in [0.1, 0.5, 1., 1.5, 2., 10.]:
        for sigma in [0.001, 0.01, 0.1, 0.5, 1., 1.5, 2.]:
            for affinity_exponent in [0.1, 0.5, 1., 1.5, 2., 10.]:
                for weight_exponent in [0., 0.5, 1., 1.5, 2.]:
                    name = f"NCut{i}"
                    i += 1
                    if name + "_AverageRise" in eventWise.hyperparameter_columns:
                        continue
                    print(name)
                    hypers = get_metric_hypers(eventWise, name,
                                               distance_params={'exponent': distance_exponent},
                                               affinity_params={'sigma':sigma, 'exponent': affinity_exponent},
                                               weight_params={'exponent':weight_exponent})
                    all_hypers = {**hypers, **all_hypers}
                eventWise.append_hyperparameters(**all_hypers)
                print("Written")
                all_hypers = {}


def plot_objectives(ew, objective_prefix="NCut"):
    prefixes, score_metrics, params = extract_data(ew, objective_prefix)
    param_scales = ScaleLabeling()
    for i, name in enumerate(prefixes):
        param_here = {name: params[name][i] for name in params}
        param_scales.add_point(score_metrics["AverageRise"][i],
                               score_metrics["AverageFall"][i],
                               param_here)
    ax = plt.subplot()
    param_scales.draw(ax)
    



def extract_data(ew, objective_prefix):
    score_metrics = {"AverageRise": [],
                     "AverageFall": [],
                     "StdRise": [],
                     "StdFall": []}

    objective_cols = [c for c in ew.hyperparameter_columns if c.startswith(objective_prefix)]
    objective_prefixes = sorted({c.split('_')[0] for c in objective_cols})
    objective_suffixes = {c.split('_')[1] for c in objective_cols}
    params = {s:[] for s in objective_suffixes if s not in score_metrics}
    for prefix in objective_prefixes:
        for metric in score_metrics:
            value = getattr(ew, f"{prefix}_{metric}", None)
            score_metrics[metric].append(value)
        for param in params:
            value = getattr(ew, f"{prefix}_{param}", None)
            params[param].append(value)
    return objective_prefix, score_metrics, params



class ScaleLabeling:
    SCALE_TO_SCATTER = 0.5
    SCALE_THICKNESS = 1.
    CONNECTION_THICKNESS = 0.4

    def __init__(self):
        self.ordered_scales = []
        self.points_xs = []
        self.points_ys = []
        self.points_scale_values = {}

    def add_point(self, point_x, point_y, scale_values={}):
        n_prior_points = len(self.points_xs)
        self.points_xs.append(point_x)
        self.points_ys.append(point_y)
        for name in self.points_scale_values:
            value = scale_values.get(name, None)
            self.points_scale_values[name].append(value)
        for name in scale_values:
            if name not in self.points_scale_values:
                self.ordered_scales.append(name)
                self.points_scale_values[name] = n_prior_points*[None]
            self.points_scale_values[name].append(scale_values[name])

    @property
    def scale_heights(self):
        min_point_y = np.nanmin(self.points_ys)
        max_point_y = np.nanmax(self.points_ys)
        max_scale_y = (max_point_y - min_point_y)*self.SCALE_TO_SCATTER + max_point_y
        heights = np.linspace(max_point_y, max_scale_y, len(self.ordered_scales)+1)[1:]
        return heights

    @property
    def scale_colours(self):
        from matplotlib import cm
        n_scales = len(self.ordered_scales)
        colours = cm.rainbow_r(np.linspace(0, 1, n_scales))
        return colours

    @property
    def rescaled_point_values(self):
        x_min = np.nanmin(self.points_xs)
        x_max = np.nanmax(self.points_xs)
        x_range = x_max - x_min
        rescaled = {}
        for name in self.ordered_scales:
            values = np.array(self.points_scale_values[name])
            values_min = np.nanmin(values)
            value_range = np.nanmax(values) - values_min
            if value_range == 0:
                value_range = 1
            rescaled[name] = x_min + (values - values_min) * x_range/value_range
        return rescaled

    def draw(self, ax):
        self.ordered_scales = sorted(self.ordered_scales)
        heights = self.scale_heights
        colours = self.scale_colours

        # start by drawing the bars
        x_min = np.nanmin(self.points_xs)
        x_max = np.nanmax(self.points_xs)
        for i, name in enumerate(self.ordered_scales):
            height = heights[i]
            colour = colours[i]
            ax.plot([x_min, x_max], [height, height],
                    lw=self.SCALE_THICKNESS, c=colour,
                    label=name)
            ax.text(x_min-0.1, height,
                    np.nanmin(self.points_scale_values[name]),
                    c=colour)
            ax.text(x_max+0.1, height,
                    np.nanmax(self.points_scale_values[name]),
                    c=colour)
        # then connect the points
        rescaled_values = self.rescaled_point_values
        for i, (x, y) in enumerate(zip(self.points_xs, self.points_ys)):
            for s, name in enumerate(self.ordered_scales):
                height = heights[s]
                colour = colours[s]
                value = rescaled_values[name][i]
                if value is not None:
                    ax.plot([x, value], [y, height],
                            lw=self.CONNECTION_THICKNESS,
                            c=colour)


        
def inflection_plot(path):
    ew = Components.EventWise.from_file(path)
    prefix, metrics, params = extract_data(ew, "NCut")
    plt.ion()
    ratio = np.array(metrics['AverageFall'])/np.array(metrics['AverageRise'])
    sum_std = np.array(metrics['StdFall']) + np.array(metrics['StdRise'])
    sum_std[np.isnan(sum_std)] = 0.
    fig, ax_arr = plt.subplots(1, 4)
    ax_arr[0].set_ylabel("(before_optimum - optimum)/(after_optimum - optimum)")
    for i, name in enumerate(params):
        ax = ax_arr[i]
        ax.set_xlabel(name)
        points = ax.scatter(params[name], ratio, c=sum_std)
    plt.colorbar(points)
    fig.suptitle("Objective inflection")
