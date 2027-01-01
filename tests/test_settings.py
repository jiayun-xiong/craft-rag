from unittest import TestCase

from src.model_settings import effective_config, select_settings, use_settings


class ModelSettingsTests(TestCase):
    defaults = {"USTC_API_BASE":"https://chat.test/v1", "USTC_API_KEY":"chat-token",
                "SILICONFLOW_API_BASE":"https://search.test/v1", "SILICONFLOW_API_KEY":"search-token"}

    def select(self, base, key="", prior=None):
        return select_settings(self.defaults, prior, base, "chat-model", key,
                               "https://search.test/v1", "rank-model", "")

    def test_custom_address_requires_its_own_key(self):
        with self.assertRaises(ValueError):
            self.select("https://other.test/v1")
        values = self.select("https://other.test/v1", "own-token")
        self.assertEqual(self.select("https://other.test/v1", prior=values)["USTC_API_KEY"], "own-token")

    def test_preset_reuses_only_matching_service_credentials(self):
        values = self.select("https://search.test/v1")
        self.assertEqual(values["USTC_API_KEY"], "search-token")
        with use_settings(values):
            self.assertEqual(effective_config(self.defaults)["USTC_MODEL"], "chat-model")
        self.assertEqual(effective_config(self.defaults), self.defaults)
