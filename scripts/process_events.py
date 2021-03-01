#hepmc_dir = "/scratch/hadh1g17/MG5_aMC_v2_6_7/ttsemileptonic/Events/run_02/tag_1_pythia8_events.hepmc"
hepmc_dir = "../megaIgnore/ttsemileptonic_mini.hepmc"
from jet_tools import ReadHepmc, Components, FormJets
import numpy as np

hepmc = ReadHepmc.Hepmc(hepmc_dir, 0, 10000)
hepmc.save_name = "ttsemileptonic_pt1.awkd"
#hepmc.dir_name = "/home/hadh1g17/jets/megaIgnore"
hepmc.dir_name = "../megaIgnore"
hepmc.write()

Components.add_all(hepmc)

FormJets.create_jetInputs(hepmc, [FormJets.filter_ends, FormJets.filter_pt_eta], np.inf)

jet_name = "AntiKTp8Jet"
jet_class = FormJets.Traditional
jet_params = {'DeltaR': 0.8,
 'ExpofPTFormat': 'min',
 'ExpofPTMultiplier': 0,
 'PhyDistance': 'angular'}
FormJets.cluster_multiapply(hepmc, jet_class, jet_params, jet_name, np.inf)

jet_name = "AntiKTp4Jet"
jet_class = FormJets.Traditional
jet_params = {'DeltaR': 0.4,
 'ExpofPTFormat': 'min',
 'ExpofPTMultiplier': 0,
 'PhyDistance': 'angular'}
FormJets.cluster_multiapply(hepmc, jet_class, jet_params, jet_name, np.inf)

jet_name = "SpectralJet"
jet_class = FormJets.SpectralFull
jet_params = {'AffinityExp': 2.0,
 'AffinityType': 'exponent',
 'CombineSize': 'sum',
 'CutoffDistance': None,
 'CutoffKNN': 5,
 'DeltaR': 1.26,
 'EigDistance': 'abscos',
 'EigNormFactor': 1.4,
 'EigenvalueLimit': 0.4,
 'ExpofPTFormat': 'Luclus',
 'ExpofPTMultiplier': 0,
 'ExpofPTPosition': 'input',
 'Laplacien': 'symmetric',
 'NumEigenvectors': np.inf,
 'PhyDistance': 'angular',
 'Sigma': 0.15,
 'StoppingCondition': 'meandistance'}


FormJets.cluster_multiapply(hepmc, jet_class, jet_params, jet_name, np.inf)
