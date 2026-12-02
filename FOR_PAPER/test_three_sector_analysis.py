import importlib
import unittest


class ThreeSectorFigureContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = importlib.import_module("plot_three_sector_analysis")

    def test_sector_order_and_palette(self):
        self.assertEqual([r["key"] for r in self.mod.RUNS],
                         ["y_agri", "y_resident", "y_proxy_industry"])
        self.assertEqual([r["color"] for r in self.mod.RUNS],
                         ["#59A14F", "#4E79A7", "#E15759"])

    def test_correlation_rows_are_weather_only_and_equal_length(self):
        frames = self.mod.load_correlation_rows(top_k=8)
        self.assertEqual(set(frames), {"y_agri", "y_resident", "y_proxy_industry"})
        self.assertTrue(all(len(frame) == 8 for frame in frames.values()))
        self.assertTrue(all(not feature.startswith("y_")
                            for frame in frames.values() for feature in frame["feature"]))

    def test_recent_fit_uses_exactly_120_valid_rows(self):
        for run in self.mod.RUNS:
            frame = self.mod.load_recent_fit(run, n=120)
            self.assertEqual(len(frame), 120)
            self.assertTrue(frame[["date", "y_true", "y_fit_1step"]].notna().all().all())

    def test_future_forecast_has_seven_rows_per_sector(self):
        for run in self.mod.RUNS:
            _, future = self.mod.load_future_forecast(run)
            self.assertEqual(len(future), 7)
            self.assertTrue((future["pred_p10"] <= future["pred_point"]).all())
            self.assertTrue((future["pred_point"] <= future["pred_p90"]).all())

    def test_style_requires_times_new_roman(self):
        style = self.mod.style_contract()
        self.assertEqual(style["latin_font"], "Times New Roman")
        self.assertEqual(style["dpi"], 360)


if __name__ == "__main__":
    unittest.main()
