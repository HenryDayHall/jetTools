from jet_tools import FormJets, InputTools, Components
from ipdb import set_trace as st
import numpy as np
import warnings
warnings.filterwarnings('ignore')


eventWise_path = InputTools.get_file_name("Where is the eventwise of collection fo eventWise? ", '.awkd').strip()
eventWise = Components.EventWise.from_file(eventWise_path)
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
n_events = len(eventWise.X)
max_particles = 140
max_dimensions = 140

falling_dimensions = np.full((n_events, max_dimensions), np.nan)
merging_particles = np.full((n_events, max_particles), np.nan)
particles_merged = np.full((n_events, max_particles), np.nan)
clustering = np.full((n_events, max_particles), np.nan)
dimensions_at_clustering_step = np.full((n_events, max_particles), np.nan)
dimension_step = np.full((n_events, max_particles), np.nan)

for event_n in range(n_events):
    if event_n % 100 == 0:
        print(f"{event_n/n_events:%}   ", end='\r', flush=True)
    eventWise.selected_index = event_n
    # make the jets
    jets = FormJets.SpectralMean(eventWise, assign=False,
                                 dict_jet_params=spectral_jet_params)
    # get the initial embedding
    initial_embedding = np.copy(jets._eigenspace)
    num_particles = initial_embedding.shape[0]
    num_dimensions = initial_embedding.shape[1]
    if len(jets._distances2):
        mean_distance = np.nanmean(np.sqrt(jets._distances2[np.tril_indices_from(jets._distances2, -1)]))
    else:
        continue
    falling_dimensions[event_n, num_dimensions-1] = mean_distance
    merging_particles[event_n, num_particles-1] = mean_distance
    particles_merged[event_n, 0] = mean_distance
    # reduce the number of dimensions
    for d in range(num_dimensions-2, 0, -1):
        distance2 = jets.eigenspace_distance2(initial_embedding[:d],
                                              initial_embedding[:d], [], [])
        mean_distance = np.nanmean(np.sqrt(distance2[np.tril_indices(d)]))
        falling_dimensions[event_n, d] = mean_distance
    falling_dimensions[event_n, 0] = 0.
    # clustering with spectral mean will give the merging changes
    for p in range(num_particles-1):
        np.fill_diagonal(jets._distances2, np.inf)
        row, column = np.unravel_index(np.argmin(jets._distances2), jets._distances2.shape)
        jets._merge_pseudojets(row, column, jets._distances2[row, column])
        mean_distance = np.nanmean(np.sqrt(jets._distances2[np.tril_indices_from(jets._distances2, -1)]))
        merging_particles[event_n, num_particles-1-p] = mean_distance
        particles_merged[event_n, p] = mean_distance
    # remake the jets as spectral full and do again
    jets = FormJets.SpectralFull(eventWise, assign=False,
                                 dict_jet_params=spectral_jet_params)
    assert np.allclose(jets._eigenspace, initial_embedding)
    dimensions_at_clustering_step[event_n, 0] = num_dimensions
    for p in range(num_particles-1):
        np.fill_diagonal(jets._distances2, np.inf)
        row, column = np.unravel_index(np.argmin(jets._distances2), jets._distances2.shape)
        jets._merge_pseudojets(row, column, jets._distances2[row, column])
        mean_distance = np.nanmean(np.sqrt(jets._distances2[np.tril_indices_from(jets._distances2, -1)]))
        clustering[event_n, p] = mean_distance
        num_dimensions = jets._eigenspace.shape[1]
        dimensions_at_clustering_step[event_n, p] = num_dimensions
        dimension_step[event_n, p] = falling_dimensions[event_n, num_dimensions]
    

from matplotlib import pyplot as plt
fig, ax_arr = plt.subplots(2, 3, sharey=True)
ax_arr[0, 0].plot(np.nanmean(falling_dimensions, axis=0), label="Dimensions v.s. Distance")
ax_arr[0, 0].invert_xaxis()
ax_arr[0, 0].set_ylabel("Mean Distance")
ax_arr[0, 0].set_xlabel("Dimensions")
ax_arr[0, 1].plot(np.nanmean(merging_particles, axis=0), label="Particles remaining v.s. Distance")
ax_arr[0, 1].invert_xaxis()
ax_arr[0, 1].set_ylabel("Mean Distance")
ax_arr[0, 1].set_xlabel("Particles remaining")
ax_arr[0, 2].plot(np.nanmean(particles_merged, axis=0), label="Particles merged v.s. Distance")
ax_arr[0, 2].set_ylabel("Mean Distance")
ax_arr[0, 2].set_xlabel("Particles merged")
ax_arr[1, 0].plot(np.nanmean(clustering, axis=0), label="Clustering step v.s. Distance")
ax_arr[1, 0].set_ylabel("Mean Distance")
ax_arr[1, 0].set_xlabel("Clustering step")
ax_arr[1, 1].plot(np.nanmean(dimensions_at_clustering_step, axis=0), label="Dimensions v.s. clustering step")
ax_arr[1, 1].set_ylabel("Dimensions")
ax_arr[1, 1].set_xlabel("Clustering step")
ax_arr[1, 2].plot(np.nanmean(dimension_step, axis=0), label="Clustering step v.s. dimension distance")
ax_arr[1, 2].set_ylabel("Distance for original config")
ax_arr[1, 2].set_xlabel("Clustering step")

first_nan = [next(i for i, v in enumerate(line) if np.isnan(v)) for line in clustering]
fig, ax = plt.subplots()
max_steps = 60
min_steps = 10
r = 1.3
for i, line in enumerate(clustering):
    zero_point = first_nan[i]
    if zero_point < min_steps:
        continue
    start_point = max(0, zero_point-max_steps)
    break_point = next(i for i, v in enumerate(line) if v > r)
    break_jets = zero_point - break_point
    start_jets = zero_point - start_point
    ax.plot(range(start_jets, break_jets, -1), line[start_point:break_point], alpha=0.02, c='b')
    if break_jets > 0:
        ax.plot(range(break_jets, 0, -1), line[break_point: zero_point], alpha=0.02, c='r')
ax.invert_xaxis()
ax.hlines(r, 0, 60, color='k')
ax.set_xlabel("Jets remaining")
ax.set_ylabel("Distance")
