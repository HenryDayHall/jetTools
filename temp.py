# coding: utf-8
import lhereader
thing = lhereader.LHEReader("/home/henry/Programs/pythia8304/reshowered_restricted/hz_to_bbee.lhe")
b_quarks, anti_quarks = [], []
for event in thing:
    for particle in event.particles:
        if particle.pdgid == 5:
            put_in = b_quarks
        elif particle.pdgid == -5:
            put_in = anti_quarks
        else:
            continue
        put_in.append([particle.energy, particle.px, particle.py, particle.pz])
        
