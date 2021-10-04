""" A script to check the contents/status of all data in a folder """
import os
from jet_tools import Components, FormJets
import numpy as np
FILE_ENDING = ".parquet"
BASE_DIR = "/scratch/hadh1g17/jets/megaIgnore/"

def check_path(path):
    # check for fragments, these would contain raw jets
    fragment_dir = path.replace(FILE_ENDING, "_fragment")
    if os.path.exists(fragment_dir):
        in_fragments = [name for name in os.listdir(fragment_dir)
                        if Components.EventWise.pottential_file(name)]
        jets_in_fragments = 0
        for name in in_fragments:
            try:
                frag = Components.EventWise.from_file(os.path.join(fragment_dir, name))
            except Exception:
                jets_in_fragments = np.nan
            else:
                jets_in_fragments += len(FormJets.get_jet_names(frag))
                del frag
    else:
        jets_in_fragments = -1
    # check it can be loaded
    try:
        ew = Components.EventWise.from_file(path)
        local_jets = len(FormJets.get_jet_names(ew))
        working = True
        git_message = ew.git_properties.latest_message
        # if it is a string this is a no-op
        git_message = "".join(git_message)
    except Exception:  # any error at all here means there is a break
        working = False
        local_jets = -1
        scored_jets = -1
        git_message = ""
    else:
        scored_jets = len([name for name in ew.hyperparameter_columns
                           if name.endswith("SeperateAveSignalMassRatio")])
    return working, local_jets, scored_jets, jets_in_fragments, git_message


def check_dir(dir_name=BASE_DIR):
    col_names = "file_name, working, local_jets, scored_jets, jets_in_fragments, git_message"
    output = col_names + os.linesep
    for name in os.listdir(dir_name):
        if not name.endswith(FILE_ENDING):
            continue
        evaluation = check_path(os.path.join(dir_name, name))
        row = [name] + [str(x) for x in evaluation]

        output += ", ".join(row) + os.linesep
    return output

        
if __name__ == '__main__':
    output = check_dir()
    output += check_dir(BASE_DIR + "lightHiggs")
    output += check_dir(BASE_DIR + "heavyHiggs")
    print(output)
    with open("evaluation.csv", 'w') as outfile:
        outfile.write(output)

