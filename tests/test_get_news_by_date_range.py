"""Regression tests for MCP get_news_by_date date-range support (#1277)."""

import json
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from mcp_server.services.cache_service import CacheService
from mcp_server.tools.data_query import DataQueryTools
from mcp_server.utils.errors import DataNotFoundError


def _headlines(*ranks):
    return {
        f"Headline {rank}": {
            "ranks": [rank],
            "url": f"https://example.com/{rank}",
            "mobileUrl": f"https://m.example.com/{rank}",
        }
        for rank in ranks
    }


class GetNewsByDateRangeTest(unittest.TestCase):
    def setUp(self):
        self.today = date.today()
        self.d2, self.d1, self.d0 = (self.ago(n) for n in (2, 1, 0))
        self.span = {"start": self.d2, "end": self.d0}
        self.day_map = {
            self.d2: {"zhihu": _headlines(1, 2)},
            self.d1: {"zhihu": _headlines(1, 3)},
            self.d0: {"zhihu": _headlines(2, 4)},
        }
        self.tools = DataQueryTools()
        self.tools.data_service.cache = CacheService()
        self.read_day = self.enterContext(patch.object(
            self.tools.data_service.parser, "read_all_titles_for_date",
            side_effect=self._read_day,
        ))
        self.enterContext(patch(
            "mcp_server.utils.validators.get_supported_platforms",
            return_value=["zhihu", "weibo"],
        ))

    def ago(self, days):
        return (self.today - timedelta(days=days)).isoformat()

    def _read_day(self, date, platform_ids=None):
        titles = self.day_map.get(date.date().isoformat(), {})
        if platform_ids:
            titles = {k: v for k, v in titles.items() if k in platform_ids}
        if not titles:
            raise DataNotFoundError(f"未找到 {date.date()} 的 news 数据")
        return titles, {"zhihu": "知乎", "weibo": "微博"}, {}

    def query(self, value, **kwargs):
        result = self.tools.get_news_by_date(date_range=value, **kwargs)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["summary"]["returned"], len(result["data"]))
        return result

    def test_range_object_and_json_return_all_days_in_rank_order(self):
        for value in (self.span, json.dumps(self.span)):
            with self.subTest(value=value):
                result = self.query(value)
                summary = result["summary"]
                self.assertEqual(summary["date"], f"{self.d2} 至 {self.d0}")
                self.assertEqual(summary["date_range"], self.span)
                self.assertEqual(summary["missing_dates"], [])
                self.assertEqual(summary["total"], 6)
                self.assertEqual(
                    [(item["rank"], item["date"]) for item in result["data"]],
                    [(1, self.d2), (1, self.d1), (2, self.d2),
                     (2, self.d0), (3, self.d1), (4, self.d0)],
                )

    def test_missing_start_and_end_reported(self):
        del self.day_map[self.d0]
        result = self.query({"start": self.ago(3), "end": self.d0})
        self.assertEqual(result["summary"]["missing_dates"], [self.ago(3), self.d0])
        self.assertEqual(result["summary"]["returned"], 4)
        self.assertEqual({item["date"] for item in result["data"]}, {self.d2, self.d1})

    def test_range_with_no_data_returns_data_not_found(self):
        self.day_map.clear()
        result = self.tools.get_news_by_date(date_range=self.span)
        self.assertFalse(result["success"])
        self.assertEqual(result["error"]["code"], "DATA_NOT_FOUND")

    def test_natural_language_range_expressions(self):
        self.day_map = {self.ago(n): {"zhihu": _headlines(1)} for n in range(8)}
        for value, days in (("最近7天", 7), ("本周", self.today.weekday() + 1)):
            with self.subTest(value=value):
                result = self.query(value)
                self.assertEqual([item["date"] for item in result["data"]],
                                 [self.ago(n) for n in reversed(range(days))])

    def test_single_day_backward_compatibility(self):
        self.day_map[self.ago(365)] = {"zhihu": _headlines(1)}
        for value, expected in (
            (None, self.d0), (self.d1, self.d1), ("昨天", self.d1), ("前天", self.d2),
            ({"start": self.d1}, self.d1), ({"start": "昨天"}, self.d1),
            (self.ago(365), self.ago(365)),
        ):
            with self.subTest(value=value):
                result = self.query(value)
                self.assertEqual(result["summary"]["date"], expected)
                self.assertEqual({item["date"] for item in result["data"]}, {expected})

    def test_invalid_dates_rejected_before_reading_news(self):
        self.enterContext(patch(
            "mcp_server.services.data_service.DataService.get_available_date_range",
            return_value=(None, None),
        ))
        for value in (
            self.ago(-1), self.ago(366), "最近0天",
            {"start": self.d0, "end": self.d2},
            {"start": self.d1, "end": self.ago(-1)},
            {"start": self.ago(366), "end": self.d0},
        ):
            with self.subTest(value=value):
                result = self.tools.get_news_by_date(date_range=value)
                self.assertFalse(result["success"])
                self.assertEqual(result["error"]["code"], "INVALID_PARAMETER")
                self.read_day.assert_not_called()

    def test_limit_applied_only_after_ranking_all_days(self):
        self.day_map = {
            self.d2: {"zhihu": _headlines(*range(2, 52))},
            self.d1: {"zhihu": _headlines(1)},
        }
        for kwargs, limit in (({}, 50), ({"limit": 3}, 3)):
            with self.subTest(limit=limit):
                result = self.query(self.span, **kwargs)
                self.assertEqual(result["summary"]["missing_dates"], [self.d0])
                self.assertEqual(result["data"][0]["date"], self.d1)
                self.assertEqual([item["rank"] for item in result["data"]],
                                 list(range(1, limit + 1)))

    def test_platform_filter_and_optional_links(self):
        for titles in self.day_map.values():
            titles["weibo"] = _headlines(5)
        for include_url in (False, True):
            with self.subTest(include_url=include_url):
                result = self.query(self.span, platforms=["weibo"], include_url=include_url)
                self.assertEqual(len(result["data"]), 3)
                for item in result["data"]:
                    self.assertEqual(item["platform"], "weibo")
                    if include_url:
                        self.assertEqual(item["url"], "https://example.com/5")
                        self.assertEqual(item["mobileUrl"], "https://m.example.com/5")
                    else:
                        self.assertNotIn("url", item)
                        self.assertNotIn("mobileUrl", item)


if __name__ == "__main__":
    unittest.main()
