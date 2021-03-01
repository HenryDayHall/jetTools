from jet_tools import Components, ReadHepmc, FormJets
import numpy as np

print("Reading hepmc")
hepmc = ReadHepmc.Hepmc("../base_data/billy_tag_3_pythia8_events.hepmc")
print("Writing awkd")
hepmc.write()
print("Adding from components")
Components.add_all(hepmc)
print("Adding jet inputs")
FormJets.create_jet_inputs(hepmc, [FormJets.filter_obs, FormJets.filter_pt_eta], batch_length=np.inf)
print("Done")

