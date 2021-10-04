from jet_tools import ParallelFormJets, FormJets, Components
import os, sys, time, shutil

user_name=sys.argv[1]
end_time = int(sys.argv[2])*60*60 + time.time()

directory = f"/scratch/hadh1g17/container2/{user_name}"

unfinished = []
for name in os.listdir(directory):
    if not Components.EventWise.pottential_file(name):
        continue
    data_file = os.path.join(directory, name)
    fragment_name = name.replace(Components.EventWise.FILE_EXTENTION, "_fragment")
    if not os.path.exists(fragment_name):
        unfinished.append(data_file)
        continue
    for name in os.listdir(fragment_name):
        if name.endswith("_finished_batch_masks"):
            break
    else:
        unfinished.append(data_file)
if len(unfinished) == 0:
    raise RuntimeError(f"Couldn't find unfinished data in {directory}")
print(f"Found {len(unfinished)} data files to process,")
print(f" starting with {unfinished[0]}")
eventWise_path = unfinished[0]

scan_parameters = None
fix_parameters = None
z_cut = [0.2, 0.4]

jet_class = FormJets.GeneralisedKT
ParallelFormJets.complete_sequence(eventWise_path, jet_class,
                                   end_time, scan_parameters,
                                   fix_parameters=fix_parameters,
                                   dijet_mass=40, z_cuts=z_cut)
