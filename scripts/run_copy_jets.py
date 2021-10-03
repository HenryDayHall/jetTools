from jet_tools import ParallelFormJets, FormJets
import os, sys, time, shutil
jet_class_name = sys.argv[1].strip()
end_time = time.time() + int(sys.argv[2])
order = sys.argv[3].strip()
iteration = sys.argv[4].strip()

jet_class = getattr(FormJets, jet_class_name)

jet_source = f"../megaIgnore/IRCchecks_noPTcut1/iridislo_Scan_{jet_class_name}.awkd"
# copy the eventWise
source = f"../megaIgnore/IRCchecks_noPTcut{iteration}/iridis_pp_to_jjj_{order}{iteration}.awkd"
eventWise_path = f"../megaIgnore/IRCchecks_noPTcut{iteration}/iridis{order}_Scan_{jet_class_name}.awkd"
shutil.copyfile(source, eventWise_path)

# get the jet params, changeing the combination method
jet_params = 
ParallelFormJets.scan_score(eventWise_path, jet_class, end_time, jet_source)
