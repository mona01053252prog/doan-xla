import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ui.sidebar import select_dataset


class SidebarSelectionTests(unittest.TestCase):
    def test_hrf_selection_returns_without_split(self):
        selected_task = []
        streamlit = MagicMock()

        def select_option(label, options, **kwargs):
            if kwargs.get("key") == "task_selector":
                selected_task.append(options[1])
                return options[1]
            return options[0]

        streamlit.sidebar.selectbox.side_effect = select_option
        hrf_items = [{"id": "sample_h", "group": "h"}]

        with (
            patch("ui.sidebar.st", streamlit),
            patch("ui.sidebar.list_hrf", return_value=hrf_items),
            patch(
                "ui.sidebar.load_hrf_item",
                return_value={"id": "sample_h"},
            ),
        ):
            result = select_dataset(Path("archive"), Path("output"))

        self.assertEqual(result[0], selected_task[0])
        self.assertIsNone(result[1])
        self.assertEqual(result[2], "sample_h")
        self.assertEqual(
            result[5],
            Path("output") / "medical_reports" / "HRF" / "external",
        )
        self.assertTrue(result[6])


if __name__ == "__main__":
    unittest.main()
