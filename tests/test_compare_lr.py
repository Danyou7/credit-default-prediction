"""Transformed LR column names must map back to the right original feature."""

from credit.compare_lr import original_feature

CATS = ["NAME_TYPE_SUITE", "NAME_TYPE", "OCCUPATION_TYPE"]


def test_numeric_and_missing_flag_map_to_feature():
    assert original_feature("num__EXT_SOURCE_1", CATS) == "EXT_SOURCE_1"
    assert original_feature("num__missingindicator_EXT_SOURCE_1", CATS) == "EXT_SOURCE_1"


def test_one_hot_maps_to_longest_matching_category():
    assert original_feature("cat__NAME_TYPE_SUITE_Family", CATS) == "NAME_TYPE_SUITE"
    assert original_feature("cat__NAME_TYPE_X", CATS) == "NAME_TYPE"
    assert original_feature("cat__OCCUPATION_TYPE_missing", CATS) == "OCCUPATION_TYPE"
