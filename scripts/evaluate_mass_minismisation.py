from jet_tools import MassPeaks
import awkward as ak
import numpy as np
from matplotlib import pyplot as plt
from jet_tools import Components, MassPeaks, TrueTag
if __name__ == '__main__':
    print("Getting mass gap tags")
    ew = Components.EventWise.from_file("../megaIgnore/run_01/clustered.parquet")
    jet_pt_cut = 0
    all_masses4, chosen_pairs4, chosen_tags4 = MassPeaks.all_best_mass(ew, "AntiKTp4Jet", jet_pt_cut, 0.4, require_all=False, dijet_mass=60)
    #all_masses8, chosen_pairs8, chosen_tags8 = MassPeaks.all_best_mass(ew, "AntiKTp8Jet", jet_pt_cut, 0.8, require_all=False)

    chosen_tags4 = [[set(t) for t in event] for event in chosen_tags4]
    #chosen_tags8 = [[set(t) for t in event] for event in chosen_tags8]

    #assert len(chosen_tags4) == len(chosen_tags8)


    print("Getting correct found tags")
    assigned_tags, decendant_masses = MassPeaks.descendants_masses(ew, [25, 35])

    n_events = len(chosen_tags4)
    found_correct_tags4 = [[] for _ in range(n_events)]
    #found_correct_tags8 = [[] for _ in range(n_events)]
    for event_n, event_correct in enumerate(assigned_tags[25]):
        ew.selected_event = event_n
        tags = ew.AntiKTp4Jet_Tags
        pt = ew.AntiKTp4Jet_PT
        parent = ew.AntiKTp4Jet_Parent
        heavy_jets = ak.flatten(pt[parent == -1]) > jet_pt_cut
        large_jets = np.array([len(x) > 1 for x in pt])
        jet_tags = ak.to_list(tags[heavy_jets*large_jets])
        for pair in event_correct:
            found = 0
            remove = []
            for jet_tag in jet_tags:
                if (int(pair[0] in jet_tag) or int(pair[1] in jet_tag)):
                    found += 1
                    remove.append(jet_tag)
            for match in remove:
                jet_tags.remove(match)
            if found == 2:
                found_correct_tags4[event_n].append(set(pair))
        #ew.selected_event = event_n
        #tags = ew.AntiKTp8Jet_Tags
        #pt = ew.AntiKTp8Jet_PT
        #parent = ew.AntiKTp8Jet_Parent
        #heavy_jets = ak.flatten(pt[parent == -1]) > jet_pt_cut
        #large_jets = np.array([len(x) > 1 for x in pt])
        #jet_tags = ak.to_list(tags[heavy_jets*large_jets])
        #for pair in event_correct:
        #    found = 0
        #    remove = []
        #    for jet_tag in jet_tags:
        #        if (int(pair[0] in jet_tag) or int(pair[1] in jet_tag)):
        #            found += 1
        #            remove.append(jet_tag)
        #    for match in remove:
        #        jet_tags.remove(match)
        #    if found == 2:
        #        found_correct_tags8[event_n].append(set(pair))

    assert len(found_correct_tags4) == n_events
    #assert len(found_correct_tags8) == n_events
    for i in range(n_events):
        assert len(found_correct_tags4[i]) <= len(chosen_tags4[i])
        #assert len(found_correct_tags8[i]) <= len(chosen_tags8[i])

    print("sorting catigories")
    # TODO maybe remove the len(event) criteria
    matched_parings4 = [[t for t in event if t in correct_event] for event, correct_event in zip(chosen_tags4, found_correct_tags4)]
    #matched_parings8 = [[t for t in event if t in correct_event] for event, correct_event in zip(chosen_tags8, found_correct_tags8) if len(event)==2]
    #incorrect_parings8 = [[t for t in event if t not in correct_event] for event, correct_event in zip(chosen_tags8, found_correct_tags8) if len(event)==2]
    incorrect_parings4 = [[t for t in event if t not in correct_event] for event, correct_event in zip(chosen_tags4, found_correct_tags4)]
    missed_parings4 = [[t for t in correct_event if t not in event] for event, correct_event in zip(chosen_tags4, found_correct_tags4)]
    #missed_parings8 = [[t for t in correct_event if t not in event] for event, correct_event in zip(chosen_tags8, found_correct_tags8) if len(event)==2]
                
    #for i in range(n_events):
    #    assert len(missed_parings4[i]) <= len(incorrect_parings4[i])
    #    assert len(missed_parings8[i]) <= len(incorrect_parings8[i])

def convert_to_mass(pairings, p4):
    masses = []
    for event_n, event in enumerate(pairings):
        masses.append([])
        ew.selected_event = event_n
        if p4:
            tags = ew.AntiKTp4Jet_Tags
            child1 = ew.AntiKTp4Jet_Child1
            energy = ew.AntiKTp4Jet_Energy[child1 == -1]
            px = ew.AntiKTp4Jet_Px[child1 == -1]
            py = ew.AntiKTp4Jet_Py[child1 == -1]
            pz = ew.AntiKTp4Jet_Pz[child1 == -1]
        else:
            tags = ew.AntiKTp8Jet_Tags
            child1 = ew.AntiKTp8Jet_Child1
            energy = ew.AntiKTp8Jet_Energy[child1 == -1]
            px = ew.AntiKTp8Jet_Px[child1 == -1]
            py = ew.AntiKTp8Jet_Py[child1 == -1]
            pz = ew.AntiKTp8Jet_Pz[child1 == -1]
        for pair in event:
            pair = list(pair)
            jet_idxs = [i for i, t in enumerate(tags) if pair[0] in t or pair[1] in t]
            mass = np.sqrt(np.sum(energy[jet_idxs])**2 - np.sum(px[jet_idxs])**2 - 
                           np.sum(py[jet_idxs])**2 - np.sum(pz[jet_idxs])**2)
            masses[-1].append(mass)
    return masses

if __name__ == '__main__':
    print("Getting masses")
    def tidy(data):
        return ak.to_list(ak.flatten(data))
    #masses8 = [tidy(convert_to_mass(pairings, False)) for pairings in [matched_parings8, missed_parings8, incorrect_parings8]]
    masses4 = [tidy(convert_to_mass(pairings, True)) for pairings in [matched_parings4, missed_parings4, incorrect_parings4]]
    reconstructed4 = [tidy(convert_to_mass(pairings, True)) for pairings in [chosen_tags4, found_correct_tags4]]
    #reconstructed8 = [tidy(convert_to_mass(pairings, False)) for pairings in [chosen_tags8, found_correct_tags8]]
    label = ["Correct pairings", "Missed Pairings", "Incorrect pairings"]
    reco_label = ["min$(m_{bb}, m_h)$", "Monte Carlo"]

def plot_peaks():
    print("Plotting")
    #fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
    n, bins, patches = ax1.hist(reconstructed4, histtype='step', label=[l + f", {len(m)}" for m, l in zip(reconstructed4, reco_label)], bins=30)
    ax1.set_xlabel("Dijet mass (GeV)")
    ax1.set_ylabel("Counts")
    ax1.legend()
    ax1.set_title("Anti-$k_T$; $R = 0.4$")
    ax2.set_title("Anti-$k_T$; $R = 0.4$")
    ax2.hist(masses4, histtype='step', label=[l + f", {len(m)}" for m, l in zip(masses4, label)], bins=bins)
    ax2.set_xlabel("Dijet mass (GeV)")
    ax2.set_ylabel("Counts")
    ax2.legend()
    ax3.hist(ak.flatten(decendant_masses[25]), histtype='step', bins=bins, color='k')
    ax3.set_xlabel("Mass (GeV)")
    ax3.set_ylabel("Counts")
    ax3.set_title("All reconstructed particles from $h$")
    
    #ax3.hist(reconstructed8, histtype='step', label=[l + f", {len(m)}" for m, l in zip(reconstructed8, reco_label)], bins=50)
    #ax3.set_xlabel("Dijet mass (GeV)")
    #ax3.set_ylabel("Counts")
    #ax3.legend()
    #ax3.set_title("$R = 0.8$")
    #ax4.hist(masses8, histtype='step', label=[l + f", {len(m)}" for m, l in zip(masses8, label)], bins=50)
    #ax4.set_xlabel("Dijet mass (GeV)")
    #ax4.set_ylabel("Counts")
    #ax4.legend()
plot_peaks()
