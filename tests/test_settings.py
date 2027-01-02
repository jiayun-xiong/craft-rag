from unittest import TestCase
from unittest.mock import Mock, patch

from src.model_settings import effective_config, fetch_available_models, select_settings, use_settings


class ModelSettingsTests(TestCase):
    defaults = {
        "USTC_API_BASE": "https://chat.test/v1",
        "USTC_API_KEY": "chat-token",
        "SILICONFLOW_API_BASE": "https://search.test/v1",
        "SILICONFLOW_API_KEY": "search-token",
    }

    def select(self, base, key="", prior=None):
        return select_settings(
            self.defaults,
            prior,
            base,
            "chat-model",
            key,
            "https://search.test/v1",
            "rank-model",
            "",
        )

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

    def test_fetch_available_models_filters_chat_and_rerank(self):
        fake_resp = Mock()
        fake_resp.raise_for_status = Mock()
        fake_resp.json.return_value = {
            "data": [
                {"id": "qwen3.8-flash-next"},
                {"id": "glm-5.3-flash"},
                {"id": "BAAI/bge-m3"},
                {"id": "BAAI/bge-reranker-v2-m3"},
                {"id": "qwen-image-2.1"},
            ]
        }
        with patch("src.model_settings.httpx.get", return_value=fake_resp) as mocked:
            chats = fetch_available_models(self.defaults, {}, "https://chat.test/v1", kind="chat")
            self.assertEqual(chats, ["glm-5.3-flash", "qwen3.8-flash-next"])
            self.assertEqual(mocked.call_args.kwargs["headers"]["Authorization"], "Bearer chat-token")

            reranks = fetch_available_models(self.defaults, {}, "https://search.test/v1", role="SILICONFLOW", kind="rerank")
            self.assertEqual(reranks, ["BAAI/bge-reranker-v2-m3"])

        with self.assertRaises(ValueError):
            fetch_available_models(self.defaults, {}, "https://unknown.test/v1", api_key="")
