from jet_tools import ParallelFormJets, FormJets
import os, sys, time, shutil
#jet_class_name = sys.argv[1].strip()
#jet_class = getattr(FormJets, jet_class_name)
#if jet_class_name in ["Traditional", "IterativeCone"]:
#    scan_parameters = ParallelFormJets.scan_Traditional
#    fix_parameters = ParallelFormJets.fix_Traditional
#else:
#    scan_parameters = ParallelFormJets.scan_spectral
#    fix_parameters = ParallelFormJets.fix_spectral
#
# copy the eventWise
#order = 'lo'
#source = f"../megaIgnore/IRCchecks_noPTcut1/iridis_pp_to_jjj_{order}1.awkd"
#eventWise_path = f"../megaIgnore/IRCchecks_noPTcut1/iridis{order}_Scan_{jet_class_name}.awkd"
end_time = 14*60*60 + time.time()
#num = sys.argv[1].strip()
#var = sys.argv[2].strip()
#source = f"../megaIgnore/IRCchecks_noPTcut{num}/iridis_pp_to_jjj_{var}{num}.awkd"
#eventWise_path = f"../megaIgnore/IRCchecks_noPTcut{num}/iridis{var}_Scan_SpectralFull.awkd"
source = "../megaIgnore/basis_2k.awkd"
eventWise_path = "../megaIgnore/iridis_ScanAffinity10_SpectralFull.awkd"
scan_parameters = ParallelFormJets.scan_include
fix_parameters = ParallelFormJets.fix_include
shutil.copyfile(source, eventWise_path)
#end_time = time.time() + int(sys.argv[2])
jet_class = FormJets.SpectralFull
ParallelFormJets.scan_score(eventWise_path, jet_class, end_time, scan_parameters, fix_parameters=fix_parameters, dijet_mass=40)
