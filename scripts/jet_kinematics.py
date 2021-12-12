import awkward as ak
import os
from jet_tools import FormJetInputs, Components, ParallelFormJets, ShapeVariables
import time

print("Getting jet names")
ew = Components.EventWise.from_file("../megaIgnore/IRCchecks_noPTcut1/iridis_pp_to_jjj_lo1_fragment/iridis_pp_to_jjj_lo1_fragment0.parquet")
spectral_jets = list({name.split('_')[0] for name in ew.columns if name.startswith("Spect") and "IRC" not in name})


def get_event(ew, jet_name):
    """ Get the kinematics of a single event"""
    roots = getattr(ew, jet_name + "_Parent") == -1
    pts = ak.flatten(getattr(ew, jet_name + "_PT")[roots])
    top_4 = np.argsort(pts)[-4:]
    values = []
    variables = ["Energy", "Px", "Py", "Pz"]
    for variable in variables:
        vals = ak.flatten(getattr(ew, jet_name + "_" + variable)[roots])[top_4]
        values.append(vals)
        
    mass = np.sqrt(values[0]**2 - values[1]**2 - values[2]**2 - values[3]**2)
    values = [mass] + values
    return values

# expected output file name
file_name = "../megaIgnore/IRCchecks_noPTcut{}/iridis_pp_to_jjj_{}{}_fragment/_joined.parquet"
end_time = time.time() + 60*60*36
ew_shapes = Components.EventWise.from_file("../megaIgnore/IRC_shapes2.parquet")


for n in range(1, 5):
    spectral_kinematics = [[[[] for _ in spectral_jets] for _ in ew_shapes.kinematic_names] for _ in ew_shapes.orders]

    for order in ["nlo", "lo"]:
        o_idx = list(ew_shapes.orders).index(order)
        name = file_name.format(n, order, n)
        print(name)
        dir_name = os.path.split(name)[0]
        if os.path.exists(name):
            ew = Components.EventWise.from_file(name)
        else:
            print("Joining...", end='')
            ew = ParallelFormJets.combine_completed(dir_name, False)
            print("joined.", flush=True)
        
        print("Getting jet kinematics")
        for j_idx, jname in enumerate(spectral_jets):
            print('.', end='', flush=True)
            ew.selected_event = None
            for event_n in range(len(ew.Event_n)):
                ew.selected_event = event_n
                kinematics = get_event(ew, jname)
                for i, vals in enumerate(kinematics):
                    spectral_kinematics[o_idx][i][j_idx].append(vals)
        print("Saving", flush=True)
        save_name = os.path.join(dir_name, "kinematics.parquet")
        spectral_kinematics = ak.from_iter(spectral_kinematics)
        ak.to_parquet(spectral_kinematics, save_name)

