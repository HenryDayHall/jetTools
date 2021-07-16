# coding: utf-8
# the scripts used to make the data
import awkward as ak
from jet_tools import Components, FormJets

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
simplespectral_jet_params = dict(ExpofPTMultiplier=0,
                               ExpofPTPosition='input',
                               ExpofPTFormat='min',
                               NumEigenvectors=4,
                               StoppingCondition='beamparticle',
                               EigNormFactor=0.,
                               EigenvalueLimit=np.inf,
                               Laplacien='symmetric',
                               DeltaR=1.,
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
get_ipython().run_line_magic('run', 'jet_tools/Components')
get_ipython().run_line_magic('run', 'jet_tools/FormJetInputs.py')
data = EventWise.from_file("../megaIgnore/ghost_ir_samples.parquet")
%run jet_tools/FormJets
%run jet_tools/IRSafety
options = {key: value for key, value in SpectralFull.permited_values.items()}
del options['EigenvalueLimit']
del options['NumEigenvectors']
del options['AffinityExp']
del options['Sigma']
del options['CutoffDistance']
del options['EigNormFactor']
del options['DeltaR']
del options["CutoffKNN"]
options['ExpofPTMultiplier'] = [-1, 0, 1]
options['Laplacien'] = options['Laplacien'][:-1]
existing_jet_names = get_jet_names(data)
exceptions = []
for option_name in options:
    print(option_name)
    param_copy = {key: value for key, value in simplespectral_jet_params.items()}
    for value in options[option_name]:
        if simplespectral_jet_params[option_name] == value:
            continue
        print(value)
        jet_name = f"SF{option_name}{value}Jet"
        jet_name = jet_name.replace('.', '').replace('-1', 'antikt')
        jet_name = jet_name.replace('+', '').replace('-', '')
        jet_name = jet_name.replace('1', 'kt').replace('0', 'ca')
        if jet_name in existing_jet_names:
            print("Done")
            continue
        param_copy[option_name] = value
        try:
            single_check(data, SpectralFull, jet_name, param_copy)
        except Exception as e:
            print(e)
            exceptions.append((jet_name, e))
            
single_check(data, Traditional, "AntiKTp4Jet", antikt_p4_params)
single_check(data, Traditional, "AntiKTp8Jet", antikt_p8_params)
single_check(data, Traditional, "KTp4Jet", kt_p4_params)


single_check(data, Traditional, "KTp8Jet", kt_p8_params)
single_check(data, Traditional, "CAp4Jet", ca_p4_params)
single_check(data, Traditional, "CAp8Jet", ca_p8_params)
single_check(data, SpectralFull, "SpectralPaperJet", spectral_jet_params)

plt_changed(data)
