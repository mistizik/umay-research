import unittest

from prepare_umay_nemo_bilingual import identify_rows, select


class BilingualSelectionTests(unittest.TestCase):
    def test_shared_group_gets_stable_distinct_row_ids(self):
        rows = [{"case_id": "group", "messages": [{"content": text}]} for text in ("one", "two")]
        identified, collisions = identify_rows(rows)
        self.assertEqual(collisions, 1)
        self.assertEqual({row["source_group_id"] for row in identified}, {"group"})
        self.assertEqual(len({row["case_id"] for row in identified}), 2)
        self.assertEqual(identify_rows(rows[::-1])[0], identified[::-1])

    def test_replaces_in_place_and_falls_back_to_original_if_too_long(self):
        old = {"case_id": "one", "language": "en", "source": "openassistant_oasst1",
               "messages": [{"role": "user"}, {"role": "assistant"}]}
        alt = {**old, "messages": old["messages"] * 2}
        overlong = {**old, "case_id": "two", "messages": old["messages"] * 3}
        encode = lambda messages: len(messages) * 700
        result, counts = select([old, overlong], {"one": alt}, encode)
        self.assertEqual(result, [old])
        self.assertEqual(counts, {"overlong_alternatives": 1, "overlong_originals_excluded": 1})

        result, counts = select([old], {"one": alt}, lambda messages: 2048)
        self.assertEqual(result, [alt])
        self.assertEqual(counts, {"two_turn_replacements": 1})

    def test_rejects_an_alternative_that_changes_the_first_turn(self):
        old = {"case_id": "one", "language": "en", "source": "openassistant_oasst1", "messages": [{"content": "A"}]}
        alt = {**old, "messages": [{"content": "Changed"}, {"content": "B"}, {"content": "C"}]}
        with self.assertRaisesRegex(ValueError, "does not extend"):
            select([old], {"one": alt}, lambda messages: 20)
