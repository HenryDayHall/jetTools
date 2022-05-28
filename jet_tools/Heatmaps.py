from .spectraljet import Components, InputTools, FormJets
from jet_tools import ReadHepmc, TrueTag, FormShower
import scipy.stats
import jet_tools
from matplotlib import pyplot as plt
import matplotlib
import numpy as np
import awkward as ak
import os


def first_points(eventWise, mcpid, created_by=None):
    if not hasattr(mcpid, '__iter__'):
        mcpid = [mcpid]
    all_idxs = [i for i, pid in enumerate(eventWise.MCPID)
                if pid in mcpid]
    firsts = []
    try:
        created_by = set(created_by)
    except TypeError:
        created_by = {created_by, }
    for idx in all_idxs:
        parent_pids = eventWise.MCPID[eventWise.Parents[idx]]
        if created_by is None:
            if mcpid not in parent_pids:
                firsts.append(idx)
        else:
            if created_by.intersection(parent_pids):
                firsts.append(idx)
    return firsts


def get_bg_tags(eventWise, tag_idxs):
    stack = set(tag_idxs)
    tag_parents = set()
    while stack:
        particle = stack.pop()
        parents = list(eventWise.Parents[particle])
        tag_parents.update(parents)
        stack.update(parents)
    # go down from the root, looking for the first leaves that are not 
    background = set()
    stack = set(eventWise.Is_root)
    while stack:
        particle = stack.pop()
        children = list(eventWise.Children[particle])
        for child in children:
            if child not in tag_parents:
                background.add(child)
            elif child not in tag_idxs:
                stack.add(child)
    return background


def get_paired_tags(eventWise, mcpid=5, created_by=None):
    is_particle = first_points(eventWise, mcpid, created_by)
    is_particle = is_particle[np.argmax(eventWise.Energy[is_particle])]
    is_antiparticle = first_points(eventWise, -mcpid, created_by)
    is_antiparticle = is_antiparticle[np.argmax(eventWise.Energy[is_antiparticle])]
    # they need to equal
    if abs(eventWise.MCPID[is_particle]) != \
            abs(eventWise.MCPID[is_antiparticle]):
        lower_idx, higher_idx = sorted([is_particle, is_antiparticle], 
                                       key=lambda x:  eventWise.Energy[x])
        lower_pid = eventWise.MCPID[lower_idx]
        higher_pid = eventWise.MCPID[higher_idx]

        try:
            return get_paired_tags(eventWise, higher_pid, created_by)
        except ValueError:
            pass
        try:
            return get_paired_tags(eventWise, lower_pid, created_by)
        except ValueError:
            pass
        for pid in mcpid:
            if pid not in [lower_pid, higher_pid]:
                try:
                    return get_paired_tags(eventWise, pid, created_by)
                except ValueError:
                    pass
        raise RuntimeError("Cannot find any particle-antiparticle pairs in "
                           + f"{eventWise.file_name} event {eventWise.selected_event}"
                           + f" with MCPID in {mcpid}")
    return np.array([is_particle, is_antiparticle])


def bin_events(bins, x1_edges, x2_edges, var, x1, x2):
    var = np.array(var)
    n_x1_bins, n_x2_bins = bins.shape
    for x1_bin in range(0, n_x1_bins):
        x1_start = x1_edges[x1_bin]
        x1_end = x1_edges[x1_bin+1]
        x1_location = (x1 < x1_end) * (x1 >= x1_start)
        for x2_bin in range(0, n_x2_bins):
            here = (x1_location *
                    (x2 < x2_edges[x2_bin+1]) * (x2 >= x2_edges[x2_bin]))
            bins[x1_bin, x2_bin] += np.nansum(ak.to_numpy(var[here]))
    return bins


def center_points(angles_to_center, all_angles, cyclic_range=(-np.pi, np.pi)):
    # convert the angles to center into x and y
    angles_to_center = ak.to_numpy(angles_to_center)
    center_x = np.sum(np.sin(angles_to_center))
    center_y = np.sum(np.sin(angles_to_center))
    center_angle = np.arctan2(center_y, center_x)
    # now find the new range
    new_range = (center_angle-np.pi, center_angle+np.pi)
    # shift the points into the range
    all_angles = ak.to_numpy(all_angles)
    all_angles[all_angles < new_range[0]] += 2*np.pi
    all_angles[all_angles > new_range[1]] -= 2*np.pi
    return new_range, all_angles


def plt_bins(ax, x_lims, y_lims, xs, ys, weights, cmap='viridis'):
    n_bins = 40
    bins = np.zeros((n_bins, n_bins), dtype=float)
    x_edges = np.linspace(*x_lims, n_bins + 1)
    y_edges = np.linspace(*y_lims, n_bins + 1)
    bins = bin_events(bins, x_edges, y_edges, weights, xs, ys)

    bins = np.log(bins)/np.log(2)

    ax.imshow(np.rot90(bins), cmap=cmap, extent=[*x_lims, *y_lims])


def plt_kde(ax, x_lims, y_lims, xs, ys, weights, cmap='viridis'):
    xmin, xmax = x_lims
    ymin, ymax = y_lims
    X, Y = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]
    positions = np.vstack([X.ravel(), Y.ravel()])

    values = np.vstack([xs, ys])
    kernel = scipy.stats.gaussian_kde(values, 0.1, weights=weights)
    Z = np.reshape(kernel(positions).T, X.shape)
    Z = np.log(Z)/np.log(2)

    #ax.imshow(np.rot90(Z), cmap=cmap, extent=[xmin, xmax, ymin, ymax])
    contour = ax.contourf(X, Y, Z, cmap=cmap)
    # the simplist way to label the contours is the invert the log
    def label_fmt(log2_value):
        value = 2**log2_value
        return f"{value:.1g}"
    ax.clabel(contour, fmt=label_fmt, colors='w', fontsize=8., inline=False)
    levels = contour.levels
    values = 2**np.array(levels)
    return levels, values


def get_data_file(input_file):
    hepmc_extention = ".hepmc"
    if input_file.endswith("hepmc"):
        read_file = input_file.replace(
            hepmc_extention, Components.EventWise.FILE_EXTENTION)
    else:
        read_file = input_file
    if os.path.exists(read_file):
        input_file = read_file
        data = Components.EventWise.from_file(input_file)
        Components.add_all(data)
        return data
    else:
        data = ReadHepmc.Hepmc(input_file)
        data.file_name = data.file_name.replace(
            hepmc_extention, Components.EventWise.FILE_EXTENTION)
        data.write()
        del data
        return get_data_file(input_file)


def calculate_roots_showers(data, bcreator=25, lcreator=23):
    n_events = len(data.X)
    b_root_name = "Is_BRoot"
    l_root_name = "Is_lRoot"
    bg_root_name = "Is_BGRoot"
    name_pids = [(b_root_name, 5, bcreator),
                 (l_root_name, np.array([11, 13, 15]), lcreator)]
    for name, pid, creator in name_pids:
        if name in data.columns:
            continue
        print(f"\n\n{name}\n\n")
        root_idxs, shower_idxs = [], []
        for event_n in range(n_events):
            if event_n % 10 == 0:
                print(f"\t\t{event_n/n_events:.0%}   ", end="\r")
            data.selected_event = event_n
            try:
                roots = get_paired_tags(data, pid, creator)
            except:
                jet_tools.st()
                roots = get_paired_tags(data, pid, creator)
            shower = FormShower.descendant_idxs(data, *roots)
            root_idxs.append(list(roots))
            shower_idxs.append(list(shower))
        data.append(**{name: root_idxs,
                       name.replace("Root", "Shower"): shower_idxs})

    if bg_root_name not in data.columns:
        print(f"\n\n{bg_root_name}\n\n")
        root_idxs, shower_idxs = [], []
        for event_n in range(n_events):
            if event_n % 10 == 0:
                print(f"{event_n/n_events:.0%}   ", end="\r")
            data.selected_event = event_n
            tag_idxs = np.concatenate([getattr(data, name)
                                       for name, _, _ in name_pids])
            roots = get_bg_tags(data, tag_idxs)
            shower = FormShower.descendant_idxs(data, *roots)
            root_idxs.append(list(roots))
            shower_idxs.append(list(shower))
        data.append(**{bg_root_name: root_idxs,
                       bg_root_name.replace("Root", "Shower"): shower_idxs})



def get_vars_from_masks(eventWise, mask_names, var_names,
                        exclude_mask_names=None):
    if exclude_mask_names is None:
        exclude_mask_names = []

    var = [[] for _ in var_names]

    eventWise.selected_event = None
    n_events = len(eventWise.X)
    for event_n in range(n_events):
        if event_n % 10 == 0:
            print(f"{event_n/n_events:.0%}   ", end="\r")
        eventWise.selected_event = event_n
        mask = set()
        for name in mask_names:
            mask.update(getattr(eventWise, name))
        for name in exclude_mask_names:
            mask = mask.difference(getattr(eventWise, name))
        mask = list(mask)
        for i, name in enumerate(var_names):
            var[i] += list(getattr(eventWise, name)[mask])
    return var


def calculate_plot(data_dir, data_type, events, ax_list,
                   with_background=False):
    for i, event_num in enumerate(events):
        print(f"Event {event_num}\n")

        input_file = os.path.join(data_dir, data_type + f"_1k_{event_num}.hepmc")
        input_files = [input_file]
        if "pt2_" in input_file:
            input_files += [input_file.replace('pt2_', '')]
        pt_heatmap_from_files(input_files, ax_list[i], with_background)


def pt_heatmap_from_files(input_files, ax=None, with_background=True,
                          skip_unreadable=True, jet_creator=25):
    rapidity, phi, pt = [], [], []
    if ax is None:
        ax = plt.gca()
    num_inputs = len(input_files)
    if num_inputs > 4:
        print()
    problems = []
    errors = []
    for i, input_file in enumerate(input_files):
        if num_inputs > 4:
            if i % 4 == 0:
                print(f"'\t\t{i/num_inputs:.0%}", end="\r")
        try:
            data = get_data_file(input_file)
        except Exception as e:
            if skip_unreadable:
                problems.append(input_file)
                errors.append(e)
                continue
            else:
                print(input_file)
                raise e
        calculate_roots_showers(data, bcreator=jet_creator)

        mask_names = ["Is_BShower"]
        exclude_mask_names = []
        if with_background:
            mask_names += ["Is_BGShower", "Is_lShower"]
            exclude_mask_names += ["Is_lShower"]
        var_names = ["Rapidity", "Phi", "PT"]
        rap_here, phi_here, pt_here = get_vars_from_masks(data, mask_names,
                                                          var_names,
                                                          exclude_mask_names)
        rapidity += ak.to_list(rap_here)
        phi += ak.to_list(phi_here)
        pt += ak.to_list(pt_here)
    if skip_unreadable:
        print(f"\n problems in {len(problems)} out of {num_inputs} files")
    rapidity = np.fromiter(rapidity, dtype=float)
    phi = np.fromiter(phi, dtype=float)
    pt = np.fromiter(pt, dtype=float)

    rapidity_lims = [-2.5, 2.5]

    # shift the b quarks to the center of the image
    data.selected_event = 0
    b_quarks = data.Is_BRoot
    b_quarks = b_quarks[np.abs(data.Rapidity[b_quarks]) < 2.5]
    b_phi = ak.to_numpy(data.Phi[b_quarks])
    phi_lims = [-np.pi, np.pi]
    phi_lims, phi = center_points(b_phi, phi, phi_lims)

    plt_kde(ax, rapidity_lims, phi_lims, rapidity, phi, pt)
    ax.set_xlabel("Rapidity")
    ax.set_ylabel("$\\phi$")

    matplotlib.rc('text', usetex=True)
    data.selected_event = 0
    if len(b_quarks):
        b_phi[b_phi > phi_lims[1]] -= 2*np.pi
        b_phi[b_phi < phi_lims[0]] += 2*np.pi
        ax.scatter(data.Rapidity[b_quarks], b_phi,
                   marker="$b$", color='red')

    leptons = data.Is_lRoot
    leptons = leptons[np.abs(data.Rapidity[leptons]) < 2.5]
    if len(leptons):
        lepton_phi = ak.to_numpy(data.Phi[leptons])
        lepton_phi[lepton_phi > phi_lims[1]] -= 2*np.pi
        lepton_phi[lepton_phi < phi_lims[0]] += 2*np.pi
        ax.scatter(data.Rapidity[leptons], lepton_phi,
                   marker="$e$", color='orange')
    return problems, errors



def process_all(jet_creator):
    data_dir = "/home/henry/Programs/pythia8304/reshowered_restricted_long/"
    if isinstance(jet_creator, str):
        if jet_creator.lower() == 'g':
            jet_creator = {1, 2}
        elif jet_creator.lower() == 'h':
            jet_creator = 25
        else:
            raise ValueError
    start_key = "gz" if jet_creator == {1, 2} else "hz"
    paths = [os.path.join(data_dir, name) for name in os.listdir(data_dir)
             if name.endswith("hepmc") and name.startswith(start_key)]
    n_paths = len(paths)
    for i, input_file in enumerate(paths):
        print(f"\t{i/n_paths:.0%}\n")
        try:
            data = get_data_file(input_file)
        except Exception as e:
            print(f"Problem with {input_file}")
            print(e)
            continue
        calculate_roots_showers(data, bcreator=jet_creator)
        del data


def basic_run():
    #data_dir = "/home/henry/Programs/pythia8304/reshowered_restricted/"
    data_dir = "/home/henry/Programs/pythia8304/reshowered_restricted_smalldr/"
    suffix = ".lhe"
    data_types = [name.replace(suffix, "") for name in os.listdir(data_dir)
                  if name.endswith(suffix)]
    print(data_types)
    data_type = InputTools.list_complete("Which data type? ", data_types).strip()

    if "hz_to_bbee" in data_type:
        #events = [6589, 675, 5028]
        events = [4657, 9785, 4081]
    elif "gz_to_bbee" in data_type:
        #events = [5334, 4210, 1394]
        events = [40036, 2422, 35096]
    else:
        events = [0, 1, 2, 3]

    fig, ax_arr = plt.subplots(2, 2, figsize=(10, 10))
    ax_list = ax_arr.flatten()

    calculate_plot(data_dir, data_type, events, ax_list)

    matplotlib.rc('text', usetex=False)

    fig.suptitle(f"{data_type} reshowered a thousand times")
    fig.set_tight_layout(True)


def all_pt_heatmaps():
    data_dir_lst = ["/home/henry/Programs/pythia8304/reshowered_restricted/",
                    "/home/henry/Programs/pythia8304/reshowered_restricted_smalldr/"]
    data_type_lst = [["hz_to_bbee_pt2", "gz_to_bbee"], ["hz_to_bbee", "gz_to_bbee"]]
    event_lst = [[[6589, 675, 5028], [5334, 4210, 1394]], 
                 [[4657, 9785, 4081], [40036, 2422, 35096]]]

    fig, ax_arr = plt.subplots(3, 4, figsize=(10, 15))
    for dir_num in range(2):
        data_dir = data_dir_lst[dir_num]
        for type_num in range(2):
            data_type = data_type_lst[dir_num][type_num]
            events = event_lst[dir_num][type_num]
            ax_list = ax_arr[:, 2*dir_num + type_num]

            calculate_plot(data_dir, data_type, events, ax_list, True)
            ax_list[0].set_title(data_type.replace('_pt2', ''))

    matplotlib.rc('text', usetex=False)

    fig.suptitle("$p_T$ heatmap, reshowered at least a thousand times")
    fig.set_tight_layout(True)



# this tags based on the pre shower position
def tag_jets(data_dir, data_type, events):
    for i, event_num in enumerate(events):
        print(f"Event {event_num}\n")

        input_file = os.path.join(data_dir, data_type + f"_1k_{event_num}.hepmc")
        input_files = [input_file]
        if "pt2_" in input_file:
            input_files += [input_file.replace('pt2_', '')]
        for inp in input_files:
            data = get_data_file(input_file)
            TrueTag.add_detectable_fourvector(data, "Is_BRoot")
            for name in FormJets.get_jet_names(data):
                TrueTag.add_tags(data, name, np.inf, batch_length=np.inf,
                                 min_tracks=2, silent=True, append=True,
                                 overwrite=False)



def get_displacements(data, jet_name):
    n_events = len(data.X)
    rap_displacements = []
    phi_displacements = []
    num_merged = 0
    for event_n in range(n_events):
        if event_n % 10 == 0:
            print(f"{event_n/n_events:.0%}   ", end="\r")
        data.selected_event = event_n
        jet_tags = getattr(data, jet_name + "_Tags")
        for i, tags in enumerate(jet_tags):
            if len(tags) == 0:
                continue
            if len(tags) == 2:
                num_merged += 1
            jet_root = getattr(data, jet_name + "_Parent")[i] == -1
            jet_rap = getattr(data, jet_name + "_Rapidity")[i][jet_root]
            jet_phi = getattr(data, jet_name + "_Phi")[i][jet_root]
            for tag in tags:
                rap = data.Rapidity[tag]
                rap_displacements.append(jet_rap - rap)
            

def all_displacements(data_dir, data_type, events, jet_name, colour, ax_list):
    for i, event_num in enumerate(events):
        print(f"Event {event_num}\n")

        input_file = os.path.join(data_dir, data_type + f"_1k_{event_num}.hepmc")
        input_files = [input_file]
        if "pt2_" in input_file:
            input_files += [input_file.replace('pt2_', '')]
        for inp in input_files:
            data = get_data_file(input_file)
            
            tagged_jets = getattr(data, jet_name + "_Tags")


def things():
    data_dir_lst = ["/home/henry/Programs/pythia8304/reshowered_restricted/",
                    "/home/henry/Programs/pythia8304/reshowered_restricted_smalldr/"]
    data_type_lst = [["hz_to_bbee_pt2", "gz_to_bbee"], ["hz_to_bbee", "gz_to_bbee"]]
    event_lst = [[[6589, 675, 5028], [5334, 4210, 1394]], 
                 [[4657, 9785, 4081], [40036, 2422, 35096]]]

    fig, ax_arr = plt.subplots(3, 4, figsize=(10, 15))
    for dir_num in range(2):
        data_dir = data_dir_lst[dir_num]
        for type_num in range(2):
            data_type = data_type_lst[dir_num][type_num]
            events = event_lst[dir_num][type_num]
            ax_list = ax_arr[:, 2*dir_num + type_num]
            tag_jets(data_dir, data_type, events)
