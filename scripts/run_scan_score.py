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

end_time = int(sys.argv[1])*60*60 + time.time()
eventWise_path = sys.argv[2]
jet_pt_cut = float(sys.argv[3])
z_cuts = [float(x) for x in sys.argv[4:]]

#scan_parameters = ParallelFormJets.scan_oldSpectralarxiv
#fix_parameters = ParallelFormJets.fix_oldSpectralarxiv
scan_parameters = None
fix_parameters = None

jet_class = FormJets.Spectral
ParallelFormJets.complete_sequence(eventWise_path, jet_class,
                                   end_time, scan_parameters,
                                   fix_parameters=fix_parameters,
                                   dijet_mass=40, z_cuts=z_cuts,
                                   jet_pt_cut=jet_pt_cut,
                                   recombine=False)
