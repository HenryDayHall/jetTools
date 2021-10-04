# coding: utf-8
# the scripts used to make the data
import numpy as np
import awkward as ak
from jet_tools import Components, FormJets
from jet_tools import FormJetInputs
from jet_tools import IRSafety

spectral_jet_params = dict(ExpofPTMultiplier=0,
                           ExpofPTPosition='input',
                           ExpofPTFormat='min',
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

spectral_kt_jet_params = {key: value for key, value in spectral_jet_params.items()}
spectral_kt_jet_params['ExpofPTFormat'] = 1
spectral_antikt_jet_params = {key: value for key, value in spectral_jet_params.items()}
spectral_antikt_jet_params['ExpofPTFormat'] = -1

antikt_p4_params = dict(DeltaR=.4, ExpofPTMultiplier=-1, ExpofPTFormat='min')
antikt_p8_params = dict(DeltaR=.8, ExpofPTMultiplier=-1, ExpofPTFormat='min')
kt_p4_params = dict(DeltaR=.4, ExpofPTMultiplier=1, ExpofPTFormat='min')
kt_p8_params = dict(DeltaR=.8, ExpofPTMultiplier=1, ExpofPTFormat='min')
ca_p4_params = dict(DeltaR=.4, ExpofPTMultiplier=0, ExpofPTFormat='min')
ca_p8_params = dict(DeltaR=.8, ExpofPTMultiplier=0, ExpofPTFormat='min')
data = Components.EventWise.from_file("../megaIgnore/ghost_ir_samples3.parquet")

            
#IRSafety.single_check(data, FormJets.Traditional, "AntiKTp4Jet", antikt_p4_params)
#IRSafety.single_check(data, FormJets.Traditional, "AntiKTp8Jet", antikt_p8_params)
#IRSafety.single_check(data, FormJets.Traditional, "KTp4Jet", kt_p4_params)
#IRSafety.single_check(data, FormJets.Traditional, "KTp8Jet", kt_p8_params)
#IRSafety.single_check(data, FormJets.Traditional, "CAp4Jet", ca_p4_params)
#IRSafety.single_check(data, FormJets.Traditional, "CAp8Jet", ca_p8_params)
#IRSafety.single_check(data, FormJets.SpectralFull, "SpectralPaperJet", spectral_jet_params)

#alternative = {name: value for name, value in spectral_jet_params.items()}
simple_jet_params = dict(ExpofPTMultiplier=0,
                         ExpofPTPosition='input',
                         ExpofPTFormat='min',
                         NumEigenvectors=np.inf,
                         StoppingCondition='meandistance',
                         EigNormFactor=0,
                         EigenvalueLimit=0.4,
                         Laplacien='symmetric',
                         DeltaR=1.26,
                         AffinityType='exponent',
                         AffinityExp=2.,
                         Sigma=.15,
                         CombineSize='recalculate',
                         EigDistance='abscos',
                         CutoffKNN=5,
                         CutoffDistance=None,
                         PhyDistance='angular')

#skm_alternative = {name: value for name, value in spectral_jet_params.items()
#                   if name in FormJets.SpectralKMeans.permited_values}
current_names = FormJets.get_jet_names(data)
for position in FormJets.SpectralFull.permited_values["ExpofPTPosition"]:
    if position != 'eigenspace':
        continue
    for pname, pvalue in [("AKT", -1), ("KT", 1)]:
        for knn_name, knn_value in [("", None), ("KNN5", 5)]:
            simple_jet_params["ExpofPTPosition"] = position
            simple_jet_params["ExpofPTMultiplier"] = pvalue
            simple_jet_params["CutoffKNN"] = knn_value
            jet_name = f"SFBetazero{position}{pname}{knn_name}Jet"
            if jet_name in current_names:
                continue
            IRSafety.single_check(data, FormJets.SpectralFull,
                                  jet_name, simple_jet_params,
                                  num_particles=100)
            #skm_alternative["ExpofPTPosition"] = position
            #skm_alternative["ExpofPTMultiplier"] = pvalue
            #skm_jet_name = f"SKM{position}{pname}Jet"
            #IRSafety.single_check(data, FormJets.SpectralKMeans,
            #                      skm_jet_name, skm_alternative)

        
IRSafety.plt_changed(data)
