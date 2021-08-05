"""Plot what changes the number of dimensions in the embedding space"""
from jet_tools import FormJets, InputTools, Components
import matplotlib
from matplotlib import pyplot as plt
from ipdb import set_trace as st
import numpy as np
import warnings
warnings.filterwarnings('ignore')


eventWise_path = InputTools.get_file_name("Where is the eventwise of collection fo eventWise? ", '.awkd').strip()
c_class = FormJets.SpectralFull
spectral_jet_params = dict(ExpofPTMultiplier=0,
                           ExpofPTPosition='input',
                           ExpofPTFormat='Luclus',
                           NumEigenvectors=np.inf,
                           StoppingCondition='meandistance',
                           EigNormFactor=1.4,
                           EigenvalueLimit=0.4,
                           Laplacien='symmetric',
                           DeltaR=np.inf,  # don't stop!
                           AffinityType='exponent',
                           AffinityExp=2.,
                           Sigma=.15,
                           CombineSize='sum',
                           EigDistance='abscos',
                           CutoffKNN=None,
                           CutoffDistance=None,
                           PhyDistance='angular')
max_particles = 140
max_dimensions = 140
R = 1.26

def recalculate(eventWise_path):
    eventWise = Components.EventWise.from_file(eventWise_path)
    n_events = len(eventWise.X)
    #n_events = 200
    mean_distance = np.full((n_events, max_particles), np.nan)
    dimension_remove = np.zeros((n_events, max_particles))
    dimension_add = np.zeros((n_events, max_particles))
    merged_change = np.zeros((n_events, max_particles))
    eigenvalues = np.full((n_events, max_particles, max_particles), np.nan)
    break_point = np.full(n_events, -1)

    for event_n in range(n_events):
        if event_n % 100 == 0:
            print(f"{event_n/n_events:%}   ", end='\r', flush=True)
        eventWise.selected_index = event_n
        # make the jets
        jets = FormJets.SpectralFull(eventWise, assign=False,
                                     dict_jet_params=spectral_jet_params)
        # get the initial embedding
        embedding = np.copy(jets._eigenspace)
        num_particles = embedding.shape[0]
        num_dims = embedding.shape[1]
        if len(jets._distances2):
            mean = np.nanmean(np.sqrt(jets._distances2[np.tril_indices_from(jets._distances2, -1)]))
        else:
            continue
        mean_distance[event_n, jets.currently_avalible] = mean
        p = 1
        while jets.currently_avalible:
            p = jets.currently_avalible
            #p+=1
            np.fill_diagonal(jets._distances2, np.inf)
            row, column = np.unravel_index(np.argmin(jets._distances2), jets._distances2.shape)
            jets._merge_pseudojets(row, column, jets._distances2[row, column])
            new_embedding = np.copy(jets._eigenspace)
            new_mean = np.nanmean(np.sqrt(jets._distances2[np.tril_indices_from(jets._distances2, -1)]))
            if new_mean > R and break_point[event_n] < 0:
                break_point[event_n] = p
            mean_distance[event_n, p-1] = new_mean
            new_num_dims = jets._eigenspace.shape[1]
            eigenvalues[event_n, p, :new_num_dims] = jets.eigenvalues[-1]
            if new_num_dims > num_dims:
                lower_dim = jets.eigenspace_distance2(new_embedding[:, :num_dims],
                        new_embedding[:, :num_dims], [], [])
                lower_mean = np.nanmean(np.sqrt(lower_dim[np.tril_indices_from(lower_dim, -1)]))
                dimension_shift = new_mean - lower_mean
                dimension_add[event_n, p] = dimension_shift
            elif new_num_dims < num_dims:
                # old embedding had more particles
                lower_dim = jets.eigenspace_distance2(embedding[:, :new_num_dims],
                        embedding[:, :new_num_dims], [], [])
                lower_mean = np.nanmean(np.sqrt(lower_dim[np.tril_indices_from(lower_dim, -1)]))
                dimension_shift = lower_mean - mean
                dimension_remove[event_n, p] = dimension_shift
            remaining_shift = new_mean - mean - dimension_shift
            merged_change[event_n, p] = remaining_shift
            mean = new_mean
            embedding = new_embedding
            num_dims = new_num_dims
    return mean_distance, dimension_remove, dimension_add, merged_change, break_point, eigenvalues

if eventWise_path:
    mean_distance, dimension_remove, dimension_add, merged_change, break_point, eigenvalues = recalculate(eventWise_path)


def plot_line(ax, xs, ys, colour, label=None):
    colour = np.array(matplotlib.colors.to_rgb(colour))
    for line in ys:
        soft = np.clip(colour + 0.4, 0., 1.)
        ax.plot(xs, line, color=soft, alpha=0.01)
    mean_ys = np.nanmean(ys, axis=0)
    ax.plot(xs, mean_ys, color=colour, label=label, ls='dotted')


def plot_split_line(ax, xs, ys, colour1, colour2, change_point, label=None):
    colour1 = np.array(matplotlib.colors.to_rgb(colour1))
    colour2 = np.array(matplotlib.colors.to_rgb(colour2))
    soft1 = np.clip(colour1 + 0.4, 0., 1.)
    soft2 = np.clip(colour2 + 0.4, 0., 1.)
    label1 = "After cut off"
    label2 = "Before cut off"
    ax.plot([], [], color=soft1, label=label1)
    ax.plot([], [], color=soft2, label=label2)
    for line, change in zip(ys, change_point):
        ax.plot(xs[:change], line[:change], color=soft1, alpha=0.01)
        ax.plot(xs[change-1:], line[change-1:], color=soft2, alpha=0.01)
        label1 = label2 = None
    mean_ys = np.nanmean(ys, axis=0)
    ax.plot(xs, mean_ys, color='grey', ls='dotted', label="Mean")


def plot(mean_distance, dimension_remove, dimension_add, merged_change,
         break_point, cut_at=60):
    xs = np.arange(1, cut_at, 1)
    xxs = np.arange(1.5, cut_at-0.6, 1)

    fig, ax_arr = plt.subplots(2, 1)

    plot_split_line(ax_arr[0], xs, mean_distance[:, 1:cut_at],
                    'green', 'orange', break_point-1)
    ax_arr[0].set_ylabel("Mean Distance")
    ax_arr[0].set_xlabel("Jets remaining")
    ax_arr[0].invert_xaxis()
    ax_arr[0].set_xlim(xs[-1], xs[0])
    #ax_arr[0].set_xlabel("Clustering step")
    ax_arr[0].hlines(R, 0, cut_at, color='orange')
    ax_arr[0].text(cut_at-5, R+0.05, f"$R={R}$", color='orange')
    ax_arr[0].legend(loc='lower left')


    plot_line(ax_arr[1], xxs, merged_change[:, 2:cut_at], colour='b',
              label="Jets merge")
    plot_line(ax_arr[1], xxs, dimension_remove[:, 2:cut_at], colour='r',
              label="Dimension removed")
    #plot_line(ax_arr[1], xxs, dimension_add[:, 2:cut_at], colour='g',
    #          label="Dimension added")
    ax_arr[1].legend()
    ax_arr[1].set_ylabel("Change in Mean Distance")
    ax_arr[1].set_xlabel("Jets remaining")
    ax_arr[1].invert_xaxis()
    ax_arr[1].set_xlim(xs[-1], xs[0])
    ax_arr[1].set_ylim(-0.6, 0.6)
    fig.set_size_inches(7, 6)
    fig.tight_layout()

def plot_evs(eigenvalues, num_evs=10, cut_at=60):
    fig, ax = plt.subplots()
    colours = matplotlib.cm.get_cmap('Spectral')
    colours = [colours(x) for x in np.linspace(0., 1., num_evs)]
    xs = np.arange(1, cut_at, 1)
    for i, c in enumerate(colours):
        ev = num_evs - i
        label = f"Eigenvalue {ev}"
        ev_here = eigenvalues[:, 1:cut_at, ev]
        plot_line(ax, xs, ev_here, c, label)
    ax.invert_xaxis()
    ax.set_xlim(xs[-1], xs[0])
    ax.set_ylim(-.2, 1.2)
    ax.legend()
