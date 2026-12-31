import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, call

from trendradar.ai.filter import AIFilter
from trendradar.ai.filter_pipeline import AIFilterPipeline


class TestAIFilterParseClassifyResponse(unittest.TestCase):
    def setUp(self):
        self.ai_filter = object.__new__(AIFilter)
        self.ai_filter.debug = False
        self.ai_filter.classify_system = ""
        self.ai_filter.classify_user = "{tags_list}\n{news_list}"
        self.ai_filter.client = MagicMock()
        self.titles = [
            {"id": 1, "title": "News A"},
            {"id": 2, "title": "News B"},
        ]
        self.tags = [{"id": 10, "tag": "AI"}]

    def test_parse_failure_returns_none_and_logs_without_debug(self):
        cases = (
            ("", "响应为空"),
            ("   ", "响应为空"),
            ("```json\n```", "无法从响应中提取 JSON"),
            ("not json at all", "JSON 解析失败"),
            ('[{"id": 1, "tag_id":', "JSON 解析失败"),
            ('{"id": 1, "tag_id": 10}', "顶层不是数组"),
        )
        for response, reason in cases:
            with self.subTest(response=response), redirect_stdout(io.StringIO()) as buf:
                result = self.ai_filter._parse_classify_response(response, self.titles, self.tags)
                self.assertIsNone(result)
                self.assertIn(reason, buf.getvalue())

    def test_valid_empty_array_returns_empty_list(self):
        with redirect_stdout(io.StringIO()) as buf:
            result = self.ai_filter._parse_classify_response("[]", self.titles, self.tags)
        self.assertEqual(result, [])
        self.assertEqual(buf.getvalue(), "")

    def test_valid_matches_returned(self):
        for response in (
            '[{"id": 1, "tag_id": 10, "score": 0.9}]',
            '[{"id": 1, "tags": [{"tag_id": 10, "score": 0.9}]}]',
        ):
            with self.subTest(response=response):
                result = self.ai_filter._parse_classify_response(response, self.titles, self.tags)
                self.assertEqual(result, [{"news_item_id": 1, "tag_id": 10, "relevance_score": 0.9}])

    def test_only_successful_batches_marked_analyzed_for_hotlist_and_rss(self):
        storage = MagicMock()
        pipeline = AIFilterPipeline({}, storage, MagicMock())
        self.ai_filter.client.chat.side_effect = ["", "[]", "[]", "not json"]
        with redirect_stdout(io.StringIO()):
            results, succeeded_news, succeeded_rss = pipeline._classify_batches(
                ai_filter=self.ai_filter,
                pending_news=self.titles,
                pending_rss=[{"id": 3, "title": "RSS A"}, {"id": 4, "title": "RSS B"}],
                active_tags=self.tags,
                interests_content="AI",
                filter_config={"BATCH_SIZE": 1, "BATCH_INTERVAL": 0},
            )
            pipeline._save_results(results, succeeded_news, succeeded_rss, "interests.txt", "hash")

        self.assertEqual(self.ai_filter.client.chat.call_count, 4)
        self.assertEqual(results, [])
        storage.save_ai_filter_results.assert_not_called()
        self.assertEqual(storage.save_analyzed_news.call_args_list, [
            call([2], "hotlist", "interests.txt", "hash", set()),
            call([3], "rss", "interests.txt", "hash", set()),
        ])


if __name__ == "__main__":
    unittest.main()
