"""editbench.py's report reads rank 0's per-request drafts lines as the served engine prints them."""
import importlib.util
import os
import unittest

spec = importlib.util.spec_from_file_location("editbench", os.path.join(os.path.dirname(os.path.abspath(__file__)), "editbench.py"))
editbench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(editbench)

LINES = [  # as served (6..7 counts, the copy counter, the long-step counter) and the older form
    "serve: req 3570 drafts: 144 verify steps, 2.57 drafts verified and 1.98 accepted per step, steps verifying 0..5: 14 39 30 25 10 26; "
    "6..7: 0 0; gate 0.280 (0.147-0.407), copied rows past the first reject 1 of 26 (sampled); GPU ms by rows: 1:3.1",
    "serve: req 3571 drafts: 10 verify steps, 2.00 drafts verified and 1.00 accepted per step, steps verifying 0..5: 1 2 3 4 0 0; "
    "6..7: 0 0; gate 0.300 (0.147-0.400), copied rows past the first reject 0 of 0 (sampled), long copy steps: rows past the first "
    "reject 3 of 60, of 700 verify rows; GPU ms by rows: 1:3.0",
    "serve: req 12 drafts: 5 verify steps, 1.00 drafts verified and 1.00 accepted per step, steps verifying 0..5: 1 1 1 1 1 0; "
    "gate 0.250 (0.147-0.300); GPU ms by rows: 1:2.0",
]


class Drafts(unittest.TestCase):
    def test_every_form_of_the_line_is_read(self):
        for line in LINES:
            m = editbench.RE_DRAFTS.search(line)
            self.assertIsNotNone(m, line)
            self.assertEqual(m.group(1), line.split()[2])
            self.assertTrue(m.group(14).strip().startswith("1:"), line)


if __name__ == "__main__":
    unittest.main()
