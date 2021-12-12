import awkward as ak
import numpy as np
from jet_tools import FormJetInputs, Components, ParallelFormJets, ShapeVariables
import os
import time

print("Getting jet names")
ew = Components.EventWise.from_file("../megaIgnore/IRCchecks_noPTcut1/iridis_pp_to_jjj_lo1_fragment/iridis_pp_to_jjj_lo1_fragment0.parquet")
spectral_jets = list({name.split('_')[0] for name in ew.columns if name.startswith("Spect") and "IRC" not in name})

# files that contian kinematic info
file_name = "../megaIgnore/IRCchecks_noPTcut{}/iridis_pp_to_jjj_{}{}_fragment/kinematics.parquet"
end_time = time.time() + 60*60*36
ew_shapes = Components.EventWise.from_file("../megaIgnore/IRC_shapes2.parquet")


for n in range(1, 5):
    spectral_shapes = [[[[] for _ in spectral_jets] for _ in ew_shapes.shape_names] for _ in ew_shapes.orders]

    for order in ["nlo", "lo"]:
        o_idx = list(ew_shapes.orders).index(order)
        name = file_name.format(n, order)
        kinematics = ak.from_parquet(name)
        print(name)
        
        print("Getting jet shapes")
        for j_idx, jname in enumerate(spectral_jets):
            print('.', end='', flush=True)
            ew.selected_event = None
            for event_n in range(len(kinematics[o_idx, 0, 0])):
                ew.selected_event = event_n
                event_kinematics = ak.to_numpy(kinematics[o_idx, 1:, j_idx, event_n, :])
                if np.any(np.isnan(event_kinematics)) or len(event_kinematics) != 4:
                    shapes = [np.nan for _ in ew_shapes.shape_names]
                else:
                    shape_dict = ShapeVariables.shape(*event_kinematics)[1]
                    shapes = [shape_dict[name] for name in ew_shapes.shape_names]
                for i, val in enumerate(shapes):
                    spectral_shapes[o_idx][i][j_idx].append(val)
        print("Saving")
        save_name = name.replace("kinematics", "shapes")
        spectral_shapes = ak.from_iter(spectral_shapes)
        ak.to_parquet(spectral_shapes, save_name)
