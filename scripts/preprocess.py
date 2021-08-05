"""For turning a hepmc into an event that includes pileup"""
from jet_tools import Components, ReadHepmc, AddPileup, FormJetInputs
import sys
import os

hepmc_name = sys.argv[1]
pileup_name = sys.argv[2]

higgs_weight = hepmc_name.split('/')[-2]
print(f"Working on a {higgs_weight} event")
hepmc_save_dir = os.path.join(
    os.path.split(pileup_name)[0],
    higgs_weight)
print(f"Will be saving in {hepmc_save_dir}")

print("Reading hepmc")
ew = ReadHepmc.Hepmc(hepmc_name)
ew.selected_index = None
num_events = len(ew.X)
print(f"Contains {num_events} events")
ew.dir_name = hepmc_save_dir
ew.save_name = f"{num_events}_signal_events.parquet"
ew.write()
print("Adding components")
Components.add_all(ew)

print(f"Taking pileup from {pileup_name}")
pileup = Components.EventWise.from_file(pileup_name)
average_count = 50
print(f"Adding an average of {average_count} pileup events")
noised = AddPileup.add_pileup(ew, pileup, average_count)
noised.write()
print("done")

