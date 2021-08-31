"""Processing events in version 1 of the paper"""
#hepmc_dir = "/scratch/hadh1g17/MG5_aMC_v2_6_7/ttsemileptonic/Events/run_02/tag_1_pythia8_events.hepmc"
#hepmc_dir = "../megaIgnore/ttsemileptonic_pt4.hepmc"
hepmc_dir = "/home/henry/Programs/MG5_aMC_v2_9_2/ttsemileptonic3/Events/run_03/tag_1_pythia8_events.hepmc"
from jet_tools import ReadHepmc, Components, FormJets, TrueTag, MassPeaks, FormJetInputs
import numpy as np

hepmc = ReadHepmc.Hepmc(hepmc_dir, 0, np.inf)
hepmc.file_name = "ttsemileptonic_pt7.awkd"
#hepmc.dir_name = "/home/hadh1g17/jets/megaIgnore"
hepmc.dir_name = "../megaIgnore"
hepmc.write()
print()
print("Adding components")
print()
Components.add_all(hepmc)
print()
print("Creating jet inputs")
print()
FormJetInputs.create_jetInputs(hepmc)
jet_names = []
jet_name = "AntiKTp8Jet"
jet_names.append(jet_name)
jet_class = FormJets.Traditional
jet_params = {'DeltaR': 0.8,
 'ExpofPTFormat': 'min',
 'ExpofPTMultiplier': 0,
 'PhyDistance': 'angular'}
print()
print(f"Clustering {jet_name}")
print()
FormJets.cluster_multiapply(hepmc, jet_class, jet_params, jet_name, np.inf)

jet_name = "AntiKTp4Jet"
jet_names.append(jet_name)
jet_class = FormJets.Traditional
jet_params = {'DeltaR': 0.4,
 'ExpofPTFormat': 'min',
 'ExpofPTMultiplier': 0,
 'PhyDistance': 'angular'}
print()
print(f"Clustering {jet_name}")
print()
FormJets.cluster_multiapply(hepmc, jet_class, jet_params, jet_name, np.inf)

jet_name = "SpectralJet"
jet_names.append(jet_name)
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
print()
print(f"Clustering {jet_name}")
print()
FormJets.cluster_multiapply(hepmc, jet_class, jet_params, jet_name, np.inf)
print()
print("Adding tags")
print()
TrueTag.semileptonic_top_tag_particles(hepmc)
for name in jet_names:
    print(name)
    TrueTag.add_tags(hepmc, name, 0.8, np.inf)

print()
print("Calculating mass peaks")
print()
hepmc.selected_event = None
MassPeaks.semileptonic_descendants_masses(hepmc)
for name in jet_names:
    print(name)
    hepmc.selected_event = None
    MassPeaks.semileptonic_reconstructed_masses(hepmc, name)

print()
print("Done")
