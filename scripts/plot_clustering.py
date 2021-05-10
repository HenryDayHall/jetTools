from jet_tools import Components, InputTools, FormJets
import matplotlib
from matplotlib import pyplot as plt
import jet_tools
import numpy as np


fig = plt.figure(figsize=(6.4, 3.25))

eventWise_path = "../megaIgnore/basis_2k.parquet"
eventWise = Components.EventWise.from_file(eventWise_path)
event_num = InputTools.get_literal("Event number? ", int)
eventWise.selected_index = event_num
spectral_jet_params = dict(ExpofPTMultiplier=0,
                           ExpofPTPosition='input',
                           ExpofPTFormat='Luclus',
                           NumEigenvectors=np.inf,
                           StoppingCondition='meandistance',
                           EigNormFactor=1.4,
                           EigenvalueLimit=0.4,
                           #BaseJump=0.05,
                           #JumpEigenFactor=10,
                           #MaxCutScore=0.2, 
                           Laplacien='symmetric',
                           DeltaR=1.26,
                           AffinityType='exponent',
                           AffinityExp=2.,
                           Sigma=.15,
                           CombineSize='sum',
                           EigDistance='abscos',
                           CutoffKNN=5,
                           CutoffDistance=None,
                           PhyDistance='angular')

jets = FormJets.SpectralFull(eventWise, assign=False, dict_jet_params=spectral_jet_params)

solution = eventWise.Solution
source = eventWise.JetInputs_SourceIdx
truth = np.fromiter((next(j for j, jet in enumerate(solution) if i in jet)
                     for i in source), dtype=int)

affinities = jets._affinity
energies = [jets.Energy]
showers = [truth]

cm = matplotlib.cm.get_cmap('viridis')
num_showers = np.max(truth) + 1

ax1 = fig.add_subplot(121)
colour = [cm((t+1)/num_showers) for t in truth]
ax1.scatter(jets.Rapidity, jets.Phi, jets.Energy, c=colour)

input_idxs = [jets.InputIdx[:jets.currently_avalible]]
embedding_coordinates = [jets._eigenspace]

continuations = []
continuation_showers = []
joins = []
join_showers = []

step = 0
take_steps = np.inf
while jets.currently_avalible:
    if step > take_steps:
        break
    step += 1

    jets._step_assign_parents()
    if jets.currently_avalible == 0:
        break

    input_idxs.append(jets.InputIdx[:jets.currently_avalible])
    carried_to = np.fromiter((i in input_idxs[-2] for i in input_idxs[-1]), dtype=bool)
    carried_from = np.fromiter((i in input_idxs[-1] for i in input_idxs[-2]), dtype=bool)

    new_embedding = jets._eigenspace

    new_showers = np.empty(new_embedding.shape[0], dtype=int)
    new_showers[carried_to] = showers[-1][carried_from]
    
    merged_showers = showers[-1][~carried_from]
    heavier = np.argmax(energies[-1][~carried_from])
    if len(set(merged_showers)) == 1:
        new_showers[~carried_to] = merged_showers[0]
        join_showers.append((0., 0., 0.))
    else:
        # bad merge!
        new_showers[~carried_to] = merged_showers[heavier]
        join_showers.append((1., 0., 0.))
    showers.append(new_showers)
    energies.append(jets.Energy)
    
    orientations = FormJets.parity(input_idxs[-2], embedding_coordinates[-1],
                                   input_idxs[-1], new_embedding)
    new_embedding[:, :len(orientations)] *= orientations[np.newaxis]
    embedding_coordinates.append(new_embedding)

    continuations += [list(zip(embedding_coordinates[-2][carried_from],
                               embedding_coordinates[-1][carried_to]))
                      + [[embedding_coordinates[-2][~carried_from][heavier],
                          embedding_coordinates[-1][~carried_to][0]]]]
    continuation_showers += [list(showers[-2][carried_from])
                             + [merged_showers[heavier]]]

    joins += [[embedding_coordinates[-2][~carried_from][0],
               embedding_coordinates[-2][~carried_from][1]]]


x1s = np.array([x for step in embedding_coordinates for x in step[:, 0]])
x2s = np.array([x for step in embedding_coordinates for x in step[:, 1]])
rs = np.sqrt(x1s**2 + x2s**2)
rs = np.log(rs)

thetas = np.arctan2(x2s, x1s)

sizes = [x+5 for step in energies for x in step]
num_steps = len(energies)
colours = np.array([cm((c+1)/num_showers, alpha=a+1/num_steps)
                    for a, step in enumerate(showers) for c in step])
alpha = np.array([(a+1)/num_steps
                  for a, step in enumerate(showers) for c in step])

ax2 = fig.add_subplot(122, polar=True)

ax2.scatter(thetas, rs, sizes, c=colours, lw=0., alpha=alpha)

jets_formed = len(embedding_coordinates[-1])
ax2.scatter(thetas[-jets_formed:], rs[-jets_formed:], edgecolor=(0., 0., 0., 1.),
           color=(0., 0., 0., 0.), marker='o')

# lines
continuation_lines = np.array([[start[:2], end[:2]] for step in continuations
                               for start, end in step])
continuation_thetas = np.arctan2(continuation_lines[:, :, 1],
                                 continuation_lines[:, :, 0])
continuation_rs = np.sqrt(continuation_lines[:, :, 1]**2 +
                          continuation_lines[:, :, 0]**2)
continuation_rs = np.log(continuation_rs)


continuation_polars = np.stack((continuation_thetas, continuation_rs), axis=2)

continuation_colours = np.array([cm((c+1)/num_showers, alpha=a+1/num_steps)
                                 for a, step in enumerate(continuation_showers)
                                 for c in step])
continuation_alphas = np.array([(a+1)/num_steps
                                for a, step in enumerate(continuation_showers)
                                for c in step])

lines = matplotlib.collections.LineCollection(continuation_polars,
                                              color=continuation_colours,
                                              alpha=continuation_alphas)
ax2.add_collection(lines)

# joins
join_lines = np.array([[start[:2], end[:2]] for start, end in joins])
join_thetas = np.arctan2(join_lines[:, :, 1], join_lines[:, :, 0])
join_rs = np.sqrt(join_lines[:, :, 1]**2 + join_lines[:, :, 0]**2)
join_rs = np.log(join_rs)


join_polars = np.stack((join_thetas, join_rs), axis=2)

join_colours = join_showers

join_alpha = np.linspace(0.1, 1., int(len(join_colours)))

lines = matplotlib.collections.LineCollection(join_polars,
                                              color=join_colours,
                                              alpha=join_alpha)
ax2.add_collection(lines)
