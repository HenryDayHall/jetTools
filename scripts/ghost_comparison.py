# coding: utf-8
import awkward as ak
from jet_tools import Components, FormJets

spectral_jet_params = dict(ExpofPTMultiplier=0,
                               ExpofPTPosition='input',
                               ExpofPTFormat='Luclus',
                               NumEigenvectors=np.inf,
                               StoppingCondition='meandistance',
                               EigNormFactor=1.4,
                               EigenvalueLimit=0.4,
                               Laplacien='symmetric',
                               DeltaR=1.26,
                               AffinityType='exponent',
                               AffinityExp=2.,
                               Sigma=.15,
                               CombineSize='sum',
                               EigDistance='abscos',
                               CutoffKNN=5,
                               CutoffDistance=None,
                               PhyDistance='angular')

#data.selected_index = 1
#jet = FormJets.SpectralFull(data, dict_jet_params=spectral_jet_params, assign=False)

antikt_p4_params = dict(DeltaR=.4, ExpofPTMultiplier=-1, ExpofPTFormat='min')
get_ipython().run_line_magic('run', 'jet_tools/Components.py')
data = EventWise.from_file("../megaIgnore/test_ghost.parquet.bk2")
get_ipython().run_line_magic('run', 'jet_tools/FormJets.py')
get_ipython().run_line_magic('run', 'jet_tools/FormJetInputs')

#create_jetInputs(data)
#cluster_multiapply(data, SpectralFull, spectral_jet_params, "NoGhostSpectralJet", np.inf, False)

get_ipython().run_line_magic('run', 'jet_tools/AreaMeasures.py')

#cluster_multiapply_with_ghosts(data, SpectralFull, spectral_jet_params, "SpectralJet", 3, False, spacing=0.1)
data.selected_index = 0
fig, (ax1, ax2) = plt.subplots(1, 2, sharex=True, sharey=True)
#ax0.scatter(data.JetInputs_Rapidity, data.JetInputs_Phi, 10 + np.sqrt(data.JetInputs_PT), alpha=0.5, lw=0, c='k')
fig.suptitle("Each jet given unique colour")
colours = ['r', 'g', 'b', 'y', 'k', 'm', 'orange', 'grey', 'pink', 'cyan']
n_jet = len(data.NoGhostSpectralJet_Energy)
print(n_jet)
# 
for j in range(n_jet):
    if len(data.NoGhostSpectralJet_Child1[j]) < 1:
        continue
    mask = data.NoGhostSpectralJet_Child1[j] == -1
    size = 10 + np.sqrt(data.NoGhostSpectralJet_PT[j])[mask]
    ax1.scatter(data.NoGhostSpectralJet_Rapidity[j][mask], data.NoGhostSpectralJet_Phi[j][mask], size, lw=0, alpha=0.5, c=colours[j])
ax1.set_xlabel("Rapidity")
ax1.set_ylabel("$\\phi$")
ax1.set_title("clustering without ghosts")
n_jet = len(data.SpectralJet_Energy)
print(n_jet)
i = 0
for j in range(n_jet):
    if len(data.SpectralJet_Child1[j]) < 1:
        continue
    i+= 1
    mask = data.SpectralJet_Child1[j] == -1
    size = 10 + np.sqrt(data.SpectralJet_PT[j])[mask]
    ax2.scatter(data.SpectralJet_Rapidity[j][mask], data.SpectralJet_Phi[j][mask], size, alpha=0.5, lw=0, c=colours[i-1])
print(i) 
ax2.set_xlabel("Rapidity")
ax2.set_ylabel("$\\phi$")
ax2.set_title("clustering with ghosts")
