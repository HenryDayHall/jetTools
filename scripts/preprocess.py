from jet_tools import Components, ReadHepmc, AddPileup, FormJetInputs
import sys
import os

hepmc_name = sys.argv[1]
pileup_name = sys.argv[2]

higgs_weight = hepmc_name.split('/')[-2]
hepmc_save_dir = os.path.join(
    os.path.split(pileup_name)[0],
    higgs_weight)

ew = ReadHepmc.Hepmc(hepmc_name)
ew.selected_index = None
num_events = len(ew.X)
ew.dir_name = hepmc_save_dir
ew.save_name = f"{num_events}_signal_events.parquet"
ew.write()

Components.add_all(ew)

pileup = Components.EventWise.from_file(pileup_name)
noised = AddPileup.add_pileup(ew, pileup, 50)
noised.write()

