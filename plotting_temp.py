from jet_tools import FormJets, Components, ParallelFormJets, MassPeaks, InputTools

def show_2d(eventWise, jet_name_base, show_params=None, take_best_slice=True, ax_arr=None):
    if isinstance(eventWise, str):
        eventWise = Components.EventWise.from_file("../megaIgnore/iridis_ScanAffinity_SpectralFull.awkd")
    jet_names = [name for name in FormJets.get_jet_names(eventWise)
                 if name.startswith(jet_name_base)]
    score_sg = np.array([getattr(eventWise, jet_name + "_SeperateAveDistanceSignal") for jet_name in jet_names])
    score_bg = np.array([getattr(eventWise, jet_name + "_SeperateAveDistanceBG") for jet_name in jet_names])
    possible_parameters = {getattr(FormJets, cluster_class).default_params.keys()
                           for cluster_class in FormJets.cluster_classes}
    varying_names = []
    varying_params = []
    mappings = []
    fixed_params = {}
    for name in possible_parameters:
        values = [getattr(eventWise, f"{jet_name}_{name}")
                  for jet_name in jet_names]
        set_values = set(values)
        if len(set_values) == 1:
            fixed_params[name] = values[0]
        else:
            varying_names.append(name)
            varying_params.append(values)
            mappings.append({val: i for i, val in
                             enumerate(sorted(set_values))})
    varying_params = np.array(varying_params)
    num_configurations = varying_params.shape[1]
    num_params = varying_params.shape[0]
    image_dimensions = tuple(len(m) for m in mappings)
    image_sg = np.empty(image_dimensions)
    image_bg = np.empty(image_dimensions)
    for i in range(num_configurations):
        coordinates = tuple(mapping[values[i]] for mapping, values in
                            zip(mappings, varying_params))
        image_bg[coordinates] = score_bg[i]
        image_sg[coordinates] = score_sg[i]
    combined = np.sqrt(image_bg**2 + image_sg**2)
    # now turn this 2d
    if show_params is None:
        if len(varying_params) == 2:
            show_params = varying_params
        else:
            first = InputTools.list_complete("Chose first parameter; ", varying_params)
            second = InputTools.list_complete("Chose second parameter; ", varying_params)
            show_params = [first.strip(), second.strip()]
    show_params = [varying_names.index(s) for s in show_params]
    assert len(show_params) == 2
    if len(show_params) == len(varying_params):
        pass
    elif take_best_slice:
        indices = [slice(None) for _ in varying_params]
        for i in range(num_params):
            if i not in show_params:
                other_axis = tuple(j for j in range(num_params) if i!=j)
                best = np.argmin(np.sum(combined, axis=other_axis))
                indices[i] = best
        image_sg = image_sg[indices]
        image_bg = image_bg[indices]
        combined = combined[indices]
    else:
        other_axis = tuple(i for i in range(num_params)
                           if i not in show_params)
        image_sg = np.mean(image_sg, axis=other_axis)
        image_bg = np.mean(image_bg, axis=other_axis)
        combined = np.mean(combined, axis=other_axis)

    if ax_arr is None:    
        fig, ax_arr = plt.subplots(1, 3)
    ax1, ax2, ax3 = ax_arr
    ax1.imshow(image_sg[indices].T, origin='lower')
    ax3.imshow(image_bg[indices].T, origin='lower')
    img = ax2.imshow(combined[indices].T, origin='lower')
    plt.colorbar(img, ax=ax2)

    x_mapping = mappings[show_params[0]]
    y_mapping = mappings[show_params[1]]
    for ax in ax_arr:
        ax.set_xticks(sorted(x_mapping.values()))
        ax.set_xticklabels(sorted(x_mapping.keys()))
        ax.set_yticks(sorted(y_mapping.values()))
        ax.set_yticklabels(sorted(y_mapping.keys()))
        ax.set_xlabel(varying_params[show_params[0]])
        ax.set_ylabel(varying_params[show_params[1]])
    ax1.set_title("Signal lost")
    ax3.set_title("Background contamination")
    ax2.set_title("Euclidien combination")
