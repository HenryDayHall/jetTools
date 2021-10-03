from matplotlib import pyplot as plt
fig, ax_arr = plt.subplots(2, 2)
invisible = (0., 0., 0., 0.)
black = (0., 0., 0., 1.)
for mask_n, ax in enumerate(ax_arr.flatten()):
    mask = f"CA0p{mask_n+1}"
    ax.set_xlabel("Rapidity")
    ax.set_ylabel("Phi")
    ax.set_title(mask)
    for jet_n, labels in enumerate(example.CAp8Jet_Label):
        rap = example.CAp8Jet_Rapidity[jet_n]
        phi = example.CAp8Jet_Phi[jet_n]
        size = 2+ 4*np.sqrt(example.CAp8Jet_PT[jet_n])
        mask_rap = getattr(example, f"CAp8PS{mask}Jet_Rapidity")[jet_n]
        mask_phi = getattr(example, f"CAp8PS{mask}Jet_Phi")[jet_n]
        ax.scatter(rap, phi, size)
        ax.scatter(mask_rap, mask_phi, marker='o', edgecolor=[black for _ in mask_rap],
                   color=[invisible for _ in mask_rap])
    ax.scatter(example.Rapidity[example.TagIndex], example.Phi[example.TagIndex], marker='x', color=[black]*4)
                   
    
