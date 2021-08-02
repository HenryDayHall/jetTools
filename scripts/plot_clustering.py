"""Make pretty polar timelapses of the clustering """
from jet_tools import Components, InputTools, FormJets
import matplotlib
from matplotlib import pyplot as plt
import jet_tools
import numpy as np


def get_data(eventWise): 
    spectral_jet_params = dict(ExpofPTMultiplier=0,
                               ExpofPTPosition='input',
                               ExpofPTFormat='Luclus',
                               NumEigenvectors=np.inf,
                               StoppingCondition='meandistance',
                               EigNormFactor=0.,
                               EigenvalueLimit=0.4,
                               #  BaseJump=0.05,
                               #  JumpEigenFactor=10,
                               #  MaxCutScore=0.2,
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

    jets = FormJets.SpectralFull(eventWise, assign=False,
                                 dict_jet_params=spectral_jet_params)

    solution = eventWise.Solution
    source = eventWise.JetInputs_SourceIdx
    truth = np.fromiter((next(j for j, jet in enumerate(solution) if i in jet)
                         for i in source), dtype=int)

    affinities = [jets._affinity]
    energies = [jets.Energy]
    pts = [jets.PT]
    rapidities = [jets.Rapidity]
    phis = [jets.Phi]
    showers = [truth]
    old_phys_space = np.array(list(zip(rapidities[-1], phis[-1])))

    num_showers = np.max(truth) + 1
    input_idxs = [jets.InputIdx[:jets.currently_avalible]]
    embedding_coordinates = [jets._eigenspace]

    continuations = []
    joins = []
    embedding_continuations = []
    continuation_showers = []
    embedding_joins = []
    join_types = []

    while True:
        jets._step_assign_parents()
        if jets.currently_avalible == 0:
            break

        input_idxs.append(jets.InputIdx[:jets.currently_avalible])
        carried_to = np.fromiter((i in input_idxs[-2] for i in input_idxs[-1]),
                                 dtype=bool)
        carried_from = np.fromiter((i in input_idxs[-1]
                                    for i in input_idxs[-2]),
                                   dtype=bool)

        new_embedding = jets._eigenspace

        new_showers = np.empty(new_embedding.shape[0], dtype=int)
        new_showers[carried_to] = showers[-1][carried_from]
        
        merged_showers = showers[-1][~carried_from]
        heavier = np.argmax(energies[-1][~carried_from])
        good_merge = len(set(merged_showers)) == 1
        join_types.append(good_merge)
        # in a good merge it won't matter
        new_showers[~carried_to] = merged_showers[heavier]
        showers.append(new_showers)
        energies.append(jets.Energy)

        pts.append(jets.PT)
        rapidities.append(jets.Rapidity)
        phis.append(jets.Phi)
        phys_space = np.array(list(zip(rapidities[-1], phis[-1])))
        affinities.append(jets._affinity)
        
        orientations = FormJets.parity(input_idxs[-2],
                                       embedding_coordinates[-1],
                                       input_idxs[-1], new_embedding)
        new_embedding[:, :len(orientations)] *= orientations[np.newaxis]
        embedding_coordinates.append(new_embedding)

        continuations += [[[old_phys_space[~carried_from][0],
                            phys_space[~carried_to][0]]],
                          [[old_phys_space[~carried_from][1],
                            phys_space[~carried_to][0]]]]

        embedding_continuations += [
                        list(zip(embedding_coordinates[-2][carried_from],
                                 embedding_coordinates[-1][carried_to]))
                        + [[embedding_coordinates[-2][~carried_from][heavier],
                            embedding_coordinates[-1][~carried_to][0]]]]
        continuation_showers += [list(showers[-2][carried_from])
                                 + [merged_showers[0], merged_showers[1]]]

        embedding_joins += [[embedding_coordinates[-2][~carried_from][0],
                             embedding_coordinates[-2][~carried_from][1]]]
        joins += [[old_phys_space[~carried_from][0],
                   old_phys_space[~carried_from][1]]]
        old_phys_space = phys_space
    data = {'num_showers': num_showers,
            'PT': pts,
            'Rapidity': rapidities,
            'Phi': phis,
            'Energy': energies,
            'affinity': affinities,
            'embed_coords': embedding_coordinates,
            'shower': showers,
            'embed_cont': embedding_continuations,
            'cont': continuations,
            'cont_shower': continuation_showers,
            'join': joins,
            'embed_join': embedding_joins,
            'join_type': join_types,
            }
    return data


def plot_realspace(ax, data, steps, rings=False):
    ax.set_aspect('equal')

    if isinstance(steps, int):
        colours = make_colours(data['num_showers'], data['shower'][steps:steps+1])
        ax.scatter(data['Rapidity'][steps], data['Phi'][steps],
                   #data['Energy'][steps],
                   c=colours,
                   lw=0)
                   # edgecolor=(0., 0., 0., 0.5),
                   # marker='o')
    else:
        #if len(data) >= steps.stop:
        #    trace_steps = slice(steps.start, steps.stop-1)
        #else:
        #    trace_steps = steps
        #shower = [evt[-len(steps):] for steps, evt in
        #          zip(data['cont'][trace_steps], data['cont_shower'][trace_steps])]
        #plot_traces(ax, data['cont'][trace_steps],
        #            shower,
        #        # data['join'][trace_steps], data['join_type'][trace_steps],
        #            polar=False)

        colours = make_colours(data['num_showers'], data['shower'][steps])
        rapidity = [r for step in data['Rapidity'][steps] for r in step]
        phi = [p for step in data['Phi'][steps] for p in step]
        energy = [e for step in data['Energy'][steps] for e in step]
        ax.scatter(rapidity, phi, #energy,
                   c=colours, lw=0.)

        if rings:
            jets_formed = len(data['Energy'][steps][-1])
            ax.scatter(rapidity[-jets_formed:], phi[-jets_formed:],
                       #energy[-jets_formed:],
                       edgecolor=(0., 0., 0., 0.8),
                       color=(0., 0., 0., 0.), marker='o')
    ax.set_xlabel("Rapidity")
    ax.set_ylabel("$\\phi$")
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xlim(-2.5, 2.5)


def plot_embedding(ax, data, steps, rings=False, x1=0, x2=1):

    if isinstance(steps, int):
        colours = make_colours(data['num_showers'], data['shower'][steps:steps+1])
        x1s = data['embed_coords'][steps][:, x1]
        x2s = data['embed_coords'][steps][:, x2]
        polars = to_polar(x1s, x2s)
        sizes = data['Energy'][steps] + 5

        ax.scatter(polars[:, 0], polars[:, 1],
                   #sizes,
                   c=colours,
                   lw=0.)
                   #edgecolor=(0., 0., 0., 0.5),
                   #marker='o')

    else:
        colours = make_colours(data['num_showers'], data['shower'][steps])

        if len(data) >= steps.stop:
            trace_steps = slice(steps.start, steps.stop-1)
        else:
            trace_steps = steps
        cont_lines = np.array([[start[[x1, x2]], end[[x1, x2]]] for step in
                               data['embed_cont'][trace_steps]
                               for start, end in step])
        shower = [evt[:len(steps)] for steps, evt in
                  zip(data['embed_cont'][trace_steps], data['cont_shower'][trace_steps])]
        join_lines = np.array([[start[[x1, x2]], end[[x1, x2]]] for start, end in
                               data['embed_join'][trace_steps]])
        plot_traces(ax, cont_lines, shower,
                    join_lines, data['join_type'][trace_steps])

        x1s = np.array([x for step in data['embed_coords'][steps] for x in step[:, x1]])
        x2s = np.array([x for step in data['embed_coords'][steps] for x in step[:, x2]])
        polars = to_polar(x1s, x2s)
        sizes = [x+5 for step in data['Energy'][steps] for x in step]

        ax.scatter(polars[:, 0], polars[:, 1],
                   #sizes,
                   c=colours,
                   lw=0.)

        if rings:
            jets_formed = len(data['embed_coords'][steps][-1])
            ax.scatter(polars[-jets_formed:, 0], polars[-jets_formed:, 1],
                       #sizes[-jets_formed:],
                       edgecolor=(0., 0., 0., 0.8),
                       color=(0., 0., 0., 0.), marker='o')

    ax.set_rgrids(np.linspace(ax.get_rmin(), ax.get_rmax(), 5), ['']*5)


def plot_traces(ax, lines, showers, joins=None, join_types=None, polar=True):
    flat_showers = [s for line in showers for s in line]
    num_showers = np.max(flat_showers) + 1
    step_len = 0.1

    to_plot = [[[], []] for _ in range(num_showers)]

    if polar:
        flat = to_polar(lines[:, :, 0], lines[:, :, 1])
    else:
        flat = [[start, finish] for step in lines for start, finish in step]
    assert len(flat) == len(flat_showers)
    for shower, (start, finish) in zip(flat_showers, flat):
        seperation = abs(finish[0] - start[0])
        if polar and seperation > np.pi:
            seperation = 2*np.pi - seperation
            if start[0] > finish[0]:
                finish[0] = start[0] + seperation
            else:
                start[0] = finish[0] + seperation
        steps = max(int(seperation/step_len), 2)
        x1s = np.linspace(start[0], finish[0], steps)
        x2s = np.linspace(start[1], finish[1], steps)
        to_plot[shower][0] += list(x1s) + [None]
        to_plot[shower][1] += list(x2s) + [None]

    colours = make_colours(num_showers)
    for colour, (x1s, x2s) in zip(colours, to_plot):
        ax.plot(x1s, x2s, c=colour, alpha=0.3)

    if joins is not None:
        if polar:
            flat = to_polar(joins[:, :, 0], joins[:, :, 1])
        else:
            flat = joins
        to_plot = [[[], []] for _ in [True, False]]
        for good_join, (start, finish) in zip(join_types, flat):
            seperation = abs(finish[0] - start[0])
            if polar and seperation > np.pi:
                seperation = 2*np.pi - seperation
                if start[0] > finish[0]:
                    finish[0] = start[0] + seperation
                else:
                    start[0] = finish[0] + seperation
            steps = max(int(seperation/step_len), 2)
            x1s = np.linspace(start[0], finish[0], steps)
            x2s = np.linspace(start[1], finish[1], steps)
            to_plot[int(good_join)][0] += list(x1s) + [None]
            to_plot[int(good_join)][1] += list(x2s) + [None]

        colours = [(1., 0., 0.), (0., 0., 0.)]
        for colour, (x1s, x2s) in zip(colours, to_plot):
            ax.plot(x1s, x2s, c=colour, alpha=0.8)


def make_colours(num_showers, showers=None):
    cm = matplotlib.cm.get_cmap('viridis')
    if showers is None:
        colours = np.array([cm((c+1)/num_showers) for c in range(num_showers)])
    else:
        colours = np.array([cm((c+1)/num_showers)  #, alpha=a+1/num_steps)
                            for a, step in enumerate(showers) for c in step])
        last_step = len(showers[-1])
        colours[:-last_step] *= 1.5
        colours[:-last_step] = np.clip(colours[:-last_step], 0.8, 1.)
    return colours


def to_polar(xs, ys):
    thetas = np.arctan2(ys, xs)
    rs = np.sqrt(xs**2 + ys**2)
    rs = np.log(rs)
    polars = np.stack((thetas, rs), axis=len(xs.shape))
    return polars


def plot_event(event_num, eventWise, steps=slice(0, -1), rings=True,
               axes=None):
    eventWise.selected_index = event_num
    print(f"Event number {event_num}")

    if axes is None:
        plt.ioff()
        fig = plt.figure(figsize=(10., 5.))
        ax1 = fig.add_subplot(141)
        ax2 = fig.add_subplot(142, polar=True)
        ax3 = fig.add_subplot(143, polar=True)
        ax4 = fig.add_subplot(144, polar=True)
    else:
        ax1, ax2, ax3, ax4 = axes

    data = get_data(eventWise)
    plot_realspace(ax1, data, steps, rings)
    plot_embedding(ax2, data, steps, rings)
    try:
        plot_embedding(ax3, data, steps, rings, x1=2, x2=3)
    except Exception as e:
        print(e)
    try:
        plot_embedding(ax4, data, steps, rings, x1=4, x2=5)
    except Exception as e:
        print(e)

    if axes is None:
        fig.set_tight_layout(True)
    return data


def plot_barrel(event_num, eventWise):
    plt.ioff()
    from arbitary_3d_disk import draw_event
    eventWise.selected_index = event_num
    solution = eventWise.Solution

    source = eventWise.JetInputs_SourceIdx
    truth = np.fromiter((next(j for j, jet in enumerate(solution) if i in jet)
                         for i in source), dtype=int)
    colours = make_colours(len(set(truth)), [truth])

    draw_event(eventWise.JetInputs_Px, eventWise.JetInputs_Py,
               eventWise.JetInputs_Pz, eventWise.JetInputs_Energy,
               colours)
    plt.show()
    input("Hit enter")

eventWise_path = "../megaIgnore/basis_2k.parquet"
eventWise = Components.EventWise.from_file(eventWise_path)

event_num = InputTools.get_literal("Event number? ", int)
#plot_barrel(event_num, eventWise)
try:
    data = plot_event(event_num, eventWise, slice(0, 17), True)
except (IndexError, TypeError):
    plt.close()
#plt.close()
#fig, ax1 = plt.subplots()
#plot_realspace(ax1, data, 0, False)
num_showers = data['num_showers']
num_steps = len(data['shower'])
num_correct = sum(data['join_type'])
num_incorrect = len(data['join_type']) - sum(data['join_type'])
print(f"Event num: {event_num}")
print(f"\tnum showers: {num_showers}")
print(f"\tnum steps: {num_steps}")
print(f"\tnum correct: {num_correct}")
print(f"\tnum incorrect: {num_incorrect}")
plt.show()


