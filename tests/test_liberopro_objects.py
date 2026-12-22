"""LIBERO-PRO object replacement (L4/X2 suite generation): upstream ObjectReplacePerturbator applies str.replace
sequentially, so porcelain_mug -> white_porcelain_mug also rewrites the white_porcelain_mug it just produced
(LIVING_ROOM_SCENE5: KeyError 'white_white_porcelain_mug', job 423427)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flowbased_aac"))
from flowbased_aac.liberopro_objects import replace_objects  # noqa: E402

SCENE5 = """(define (problem LIBERO_Living_Room_Tabletop_Manipulation)
  (:language put the white mug on the left plate and put the yellow and white mug on the right plate)
  (:objects
    porcelain_mug_1 - porcelain_mug
    white_yellow_mug_1 - white_yellow_mug
    plate_1 plate_2 - plate
  )
  (:init (On porcelain_mug_1 main_table_porcelain_mug_init_region) (On plate_1 main_table_plate_left_region))
  (:goal (And (On porcelain_mug_1 plate_1) (On white_yellow_mug_1 plate_2)))
)"""


def test_colliding_targets_are_skipped_and_others_applied():
    out, applied, skipped = replace_objects(
        SCENE5,
        {"plate": "yellow_plate", "white_yellow_mug": "white_porcelain_mug", "porcelain_mug": "white_porcelain_mug"},
    )
    assert applied == {"plate": "yellow_plate"}
    assert set(skipped) == {"white_yellow_mug", "porcelain_mug"}
    assert "white_white" not in out and "yellow_plate_1 yellow_plate_2 - yellow_plate" in out
    assert "porcelain_mug_1 - porcelain_mug" in out and "white_yellow_mug_1 - white_yellow_mug" in out


def test_whole_identifiers_only_and_simultaneous():
    out, applied, _ = replace_objects(SCENE5, {"porcelain_mug": "white_porcelain_mug"})
    assert applied == {"porcelain_mug": "white_porcelain_mug"}
    assert "white_porcelain_mug_1 - white_porcelain_mug" in out
    assert "main_table_white_porcelain_mug_init_region" not in out  # inside another identifier: untouched
    assert "white_yellow_mug_1 - white_yellow_mug" in out


def test_language_block_is_kept():
    out, _, _ = replace_objects(SCENE5, {"plate": "yellow_plate"})
    assert "(:language put the white mug on the left plate and put the yellow and white mug on the right plate)" in out


def test_target_already_in_scene_is_skipped():
    text = "(:objects white_porcelain_mug_1 - white_porcelain_mug porcelain_mug_1 - porcelain_mug)"
    out, applied, skipped = replace_objects(text, {"porcelain_mug": "white_porcelain_mug"})
    assert applied == {} and skipped == ["porcelain_mug"] and out == text
