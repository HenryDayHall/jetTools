from jet_tools import IRSafety, Components
import os
from test.tools import TempTestDir
import awkward as ak
import numpy as np
from numpy import testing as tst

def test_check_same_groupings():
    # should be fine with empty lists
    check = IRSafety.check_same_groupings(ak.from_iter([]), ak.from_iter([]))
    assert check
    # should be fine with soem empty sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[]]), ak.from_iter([]))
    assert check
    check = IRSafety.check_same_groupings(ak.from_iter([]), ak.from_iter([[]]))
    assert check
    # should raise an error with unequal lists
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([[]]), ak.from_iter([[1]]))
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([[1]]), ak.from_iter([[]]))
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([]), ak.from_iter([[1]]))
    tst.assert_raises(ValueError, IRSafety.check_same_groupings,
                      ak.from_iter([[1]]), ak.from_iter([]))
    # should give true with matching sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[1]]), ak.from_iter([[1]]))
    assert check
    check = IRSafety.check_same_groupings(ak.from_iter([[1], [2, 3]]), ak.from_iter([[], [2, 3], [1]]))
    assert check
    # shoudl give false with un matched sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[1, 2], [3]]), ak.from_iter([[], [2, 3], [1]]))
    assert not check
    # shoudl give false with un matched sublists
    check = IRSafety.check_same_groupings(ak.from_iter([[1, 2], [3]]), ak.from_iter([[], [1, 2, 3], []]))
    assert not check


def test_check_leaf_changes():
    contents = {}
    # check it does the right thing with a non-empty event
    contents["DogJet_Child1"] = [[[], [-1], [-1, 2, -1]]]
    contents["DogJet_InputIdx"] = [[[], [1], [2, 3, 4]]]
    # check it manages an empty event
    contents["DogJet_Child1"] += [[]]
    contents["DogJet_InputIdx"] += [[]]
    # check it does the right thing with a non-empty event
    contents["NoGhostDogJet_Child1"] = [[[], [-1], [-1, 2, -1]]]
    contents["NoGhostDogJet_InputIdx"] = [[[], [1], [2, 3, 4]]]
    # check it manages an empty event
    contents["NoGhostDogJet_Child1"] += [[]]
    contents["NoGhostDogJet_InputIdx"] += [[]]
    with TempTestDir("tst") as dir_name:
        eventWise = Components.EventWise(os.path.join(dir_name, "tmp.parquet"))
        eventWise.append(**contents)
        checks = IRSafety.check_leaf_changes(eventWise, "DogJet")
        assert np.all(~checks)

