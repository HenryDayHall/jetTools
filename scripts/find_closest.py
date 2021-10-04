"""Lookign for events in two lhe's that have the same kinematics"""
# coding: utf-8
import numpy as np
from jet_tools.Components import pxpy_to_phipt, ptpze_to_rapidity, angular_distance
import lhereader
from matplotlib import pyplot as plt

hz = lhereader.LHEReader("/home/henry/Programs/pythia8304/reshowered_restricted/hz_to_bbee.lhe")
b_hz, a_hz = [], []
for i, event in enumerate(hz):
    if i != 5027:
        continue
    for particle in event.particles:
        if particle.pdgid == 5:
            put_in = b_hz
        elif particle.pdgid == -5:
            put_in = a_hz
        else:
            continue
        put_in.append([particle.energy, particle.px, particle.py, particle.pz])

b_hz = np.array(b_hz)
a_hz = np.array(a_hz)
assert len(b_hz) == len(a_hz)
hz_len = len(b_hz)

gz = lhereader.LHEReader("/home/henry/Programs/pythia8304/reshowered_restricted/gz_to_bbee.lhe")
b_gz, a_gz = [], []
for event in gz:
    for particle in event.particles:
        if particle.pdgid == 5:
            put_in = b_gz
        elif particle.pdgid == -5:
            put_in = a_gz
        else:
            continue
        put_in.append([particle.energy, particle.px, particle.py, particle.pz])

b_gz = np.array(b_gz)
a_gz = np.array(a_gz)
assert len(b_gz) == len(a_gz)
        

b_gz_phi, b_gz_pt = pxpy_to_phipt(b_gz[:, 1], b_gz[:, 2])
a_gz_phi, a_gz_pt = pxpy_to_phipt(a_gz[:, 1], a_gz[:, 2])
b_gz_rap = ptpze_to_rapidity(b_gz_pt, b_gz[:, 3], b_gz[:, 0])
a_gz_rap = ptpze_to_rapidity(a_gz_pt, a_gz[:, 3], a_gz[:, 0])

b_hz_phi, b_hz_pt = pxpy_to_phipt(b_hz[:, 1], b_hz[:, 2])
a_hz_phi, a_hz_pt = pxpy_to_phipt(a_hz[:, 1], a_hz[:, 2])
b_hz_rap = ptpze_to_rapidity(b_hz_pt, b_hz[:, 3], b_hz[:, 0])
a_hz_rap = ptpze_to_rapidity(a_hz_pt, a_hz[:, 3], a_hz[:, 0])


good_cis_matches = []
good_cis_distance = []
good_trans_matches = []
good_trans_distance = []
eps = 0.05

phi_distance_gz = angular_distance(a_gz_phi, b_gz_phi)
for i in range(hz_len):
    print(f"{i/hz_len:.0%}", end="\r")
    phi_distance_hz = angular_distance(a_hz_phi[i], b_hz_phi[i])
    phi_distance = np.abs(phi_distance_hz - phi_distance_gz)
    phi_good = np.where(phi_distance < eps)[0]
    
    rap_distance1 = a_gz_rap[phi_good] - a_hz_rap[i]
    rap_good1 = phi_good[np.abs(rap_distance1) < eps]
    
    rap_distance2 = b_gz_rap[rap_good1] - b_hz_rap[i]
    rap_good2 = rap_good1[np.abs(rap_distance2) < eps]

    for j in rap_good2:
        distance1 = np.sqrt(phi_distance[j]**2 +
                            (b_gz_rap[j] - b_hz_rap[i])**2)
        distance2 = np.sqrt(phi_distance[j]**2 +
                            (a_gz_rap[j] - a_hz_rap[i])**2)
        good_cis_distance.append((distance1, distance2))
        
        good_cis_matches.append((i, j))
    
    rap_distance1 = b_gz_rap[phi_good] - a_hz_rap[i]
    rap_good1 = phi_good[np.abs(rap_distance1) < eps]
    
    rap_distance2 = a_gz_rap[rap_good1] - b_hz_rap[i]
    rap_good2 = rap_good1[np.abs(rap_distance2) < eps]

    for j in rap_good2:
        distance1 = np.sqrt(phi_distance[j]**2 +
                            (a_gz_rap[j] - b_hz_rap[i])**2)
        distance2 = np.sqrt(phi_distance[j]**2 +
                            (b_gz_rap[j] - a_hz_rap[i])**2)
        good_trans_distance.append((distance1, distance2))
        
        good_trans_matches.append((i, j))

good_cis_distance = np.array(good_cis_distance)
good_trans_distance = np.array(good_trans_distance)

best_cis = np.argsort(np.sum(good_cis_distance**2, axis=1))
best_trans = np.argsort(np.sum(good_trans_distance**2, axis=1))
assert len(best_cis) == len(good_cis_distance)

fig, (ax1, ax2) = plt.subplots(1, 2, sharex=True, sharey=True)
#fig, ax1 = plt.subplots(1, 1, sharex=True, sharey=True)
for b in range(10):
    if len(best_cis) > b:
        cis_hz, cis_gz = good_cis_matches[best_cis[b]]
        # phi first
        cis_phi = [0, 0, None,
                   angular_distance(a_hz_phi[cis_hz], b_hz_phi[cis_hz]),
                   angular_distance(a_gz_phi[cis_gz], b_gz_phi[cis_gz]), None]
        cis_rap = [b_hz_rap[cis_hz], b_gz_rap[cis_gz], None, a_hz_rap[cis_hz], a_gz_rap[cis_gz], None]
        ax1.plot(cis_rap, cis_phi, label=f"hz = {cis_hz}, gz = {cis_gz}, {b}")
    if len(best_trans) > b:
        trans_hz, trans_gz = good_trans_matches[best_trans[b]]
        # phi first
        trans_phi = [0, 0, None,
                   angular_distance(a_hz_phi[trans_hz], b_hz_phi[trans_hz]),
                   angular_distance(a_gz_phi[trans_gz], b_gz_phi[trans_gz]), None]
        trans_rap = [b_hz_rap[trans_hz], a_gz_rap[trans_gz], None, a_hz_rap[trans_hz], b_gz_rap[trans_gz], None]
        ax2.plot(trans_rap, trans_phi, label=f"hz = {trans_hz}, gz = {trans_gz}, {b}")

ax1.set_title("b to b matches")
ax2.set_title("b to anti b matches")
ax1.set_xlim(-4., 4)
ax2.set_xlim(-4., 4)
ax1.set_ylim(-np.pi, np.pi)
ax2.set_ylim(-np.pi, np.pi)
ax1.set_xlabel("Rapidity")
ax1.set_ylabel("$\\delta\\phi$")
ax2.set_xlabel("Rapidity")
ax2.set_ylabel("$\\delta\\phi$")
leg = ax1.legend()
leg.set_draggable(True)
leg = ax2.legend()
leg.set_draggable(True)
