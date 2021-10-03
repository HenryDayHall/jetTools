import numpy as np
from matplotlib import pyplot as plt
from jet_tools import FormJets, FastJetPython, Components
from test import test_FormJets
from numpy import testing as tst


def make_values(rapidities, phis):
    floats = np.zeros((len(rapidities), 9))
    energy = 50
    pt = 1
    floats[:, 3] = energy
    floats[:, 1] = pt
    for i, (r, p) in enumerate(zip(rapidities, phis)):
        floats[i, 1] = r
        floats[i, 2] = p
        floats[i, 4] = pt*np.cos(p)
        floats[i, 5] = pt*np.sin(p)
        exponent = np.exp(2*r)
        floats[i, 6] = energy*(exponent-1)/(exponent+1)
        test_FormJets.fill_angular(floats[i], change_energy=False)
    ew = Components.EventWise("temp.parquet")
    test_FormJets.set_JetInputs(ew, floats)
    tst.assert_allclose(rapidities, ew.JetInputs_Rapidity[0])
    tst.assert_allclose(phis, ew.JetInputs_Phi[0])
    return ew
    
    
def check_joins(ew, deltaR, exp):
    genkt = FormJets.GeneralisedKT(ew,
        dict_jet_params={"DeltaR": deltaR, "ExpofPTInput": exp},
        run=True, memory_cap=len(ew.JetInputs_Energy)*2)
    genkt_joins = np.sum((genkt.Child1 != -1)*(genkt.Label != -1))
    fastjet = FastJetPython.run_applyfastjet(ew, deltaR, exp, "Jet")
    fastjet_joints = np.sum((fastjet.Label != -1)*(fastjet.Child1 != -1))
    return fastjet_joints, genkt_joins
    
    
def make_images(fixed_rapidities, fixed_phis, deltaR=0.4, exp=0):
    rapidities = np.linspace(-2.5, 2.5, 50)
    phis = np.linspace(-np.pi, np.pi, 50)
    genkt_image = np.zeros((len(rapidities), len(phis)))
    fast_image = np.zeros((len(rapidities), len(phis)))
    for i, r in enumerate(rapidities):
        print(f"{i/50:.0%}", end='\r')
        for j, p in enumerate(phis):
            ew = make_values([*fixed_rapidities, r],
                             [*fixed_phis, p])
            ew.selected_event = 0
            f, g = check_joins(ew, deltaR, exp)
            fast_image[i, j] = f
            genkt_image[i, j] = g
    return fast_image, genkt_image


def plot_images(fast_image, genkt_image):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    vmax = max(np.max(fast_image), np.max(genkt_image))
    plt_params = dict(origin='lower', extent=(-2.5, 2.5, -np.pi, np.pi),
                      vmin=0, vmax=vmax)
    ax1.set_title("GenKT joins")
    img = ax1.imshow(genkt_image.T, **plt_params)
    plt.colorbar(img, ax=ax1)
    ax1.set_xlabel("Rapidity")
    ax1.set_ylabel("$\\phi$")
    ax2.set_title("FastJet joins")
    img = ax2.imshow(fast_image.T, **plt_params)
    plt.colorbar(img, ax=ax2)
    ax2.set_xlabel("Rapidity")
    ax2.set_ylabel("$\\phi$")
    fig.set_tight_layout(True)

if __name__ == "__main__":
    fast, gen = make_images([0, 0.3], [0., 0.], 0.3)
    plot_images(fast, gen)
