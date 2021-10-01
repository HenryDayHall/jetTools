"""For turning a hepmc into an event that includes pileup"""
from jet_tools import Components, ReadHepmc, AddPileup, FormJetInputs
import sys
import os

hepmc_name = sys.argv[1]
pileup_name = sys.argv[2]

# don't be too stiff about the name of the file
file_num = int('0' + ''.join((c for c in os.path.split(hepmc_name)[1]
                              if c.isdigit())))
# but try to find a number in it

higgs_weight = hepmc_name.split('/')[-2]
print(f"Working on a {higgs_weight} event")
hepmc_save_dir = os.path.join(
    os.path.split(pileup_name)[0],
    higgs_weight)
print(f"Will be saving in {hepmc_save_dir}")

print("Reading hepmc")
ew = ReadHepmc.Hepmc(hepmc_name)
ew.selected_event = None
num_events = len(ew.X)
print(f"Contains {num_events} events")
ew.dir_name = hepmc_save_dir
i=0
while True:
    ew.file_name = f"{i:02}_{file_num:02}_signal.parquet"
    try:
        # will throw an error if the fiel exists
        open(ew.path_name, 'x').close()
        # otherwise, works like touch
        break
    except FileExistsError:
        i+=1
ew.write()
print("Adding components")
Components.add_all(ew)

#print(f"Taking pileup from {pileup_name}")
#pileup = Components.EventWise.from_file(pileup_name)
#average_count = 50
#print(f"Adding an average of {average_count} pileup events")
#noised = AddPileup.add_pileup(ew, pileup, average_count)
#noised.write()
#print("done")

