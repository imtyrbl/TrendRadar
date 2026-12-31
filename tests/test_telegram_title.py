import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from trendradar.notification.senders import send_to_telegram
from trendradar.notification.splitter import split_content_into_batches
from trendradar.report.formatter import format_title_for_platform


class TelegramTitleTests(unittest.TestCase):
    def test_special_characters_round_trip_in_headlines_and_links(self):
        title = "New R&D <preview>"
        source = "News & analysis"
        url = 'https://example.org/?topic=a&title="preview"'
        for link in ("", url):
            with self.subTest(link=link):
                data = {
                    "title": title, "source_name": source, "url": link, "mobile_url": "",
                    "ranks": [], "rank_threshold": 3, "time_display": "", "count": 1,
                }
                rendered = format_title_for_platform("telegram", data, show_source=True)
                root = ElementTree.fromstring(f"<root>{rendered}</root>")
                self.assertEqual("".join(root.itertext()), f"[{source}] {title}")
                if link:
                    self.assertEqual(root.find("a").get("href"), link)

    @patch("trendradar.notification.senders.requests.post")
    def test_combined_report_escapes_text_before_splitting(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"ok": True}
        url = 'https://example.org/?q=R&D&name="test"'
        hot = {
            "title": "Hot <preview>", "source_name": "Hot & Co", "url": "", "mobile_url": url,
            "ranks": [1], "rank_threshold": 3, "time_display": "Time <now>", "count": 1,
        }
        rss = dict(hot, title="RSS <preview>", source_name="Feed & Co", mobile_url="")
        report = {
            "stats": [{"word": "Tech & AI", "count": 1, "titles": [hot]}],
            "new_titles": [{"source_name": hot["source_name"], "titles": [hot]}],
            "total_new_count": 1, "failed_ids": ["Failed <feed>"],
        }
        rss_stats = [{"word": "R&D <news>", "count": 1, "titles": [rss]}]
        standalone = {
            "platforms": [{"name": "Platform & Co", "items": [{"title": "A < B", "url": url}]}],
            "rss_feeds": [{"name": "Stream & Co", "items": [{"title": "C > D", "author": "E & F"}]}],
        }
        self.assertTrue(send_to_telegram(
            "mock", "mock", report, "Report <today>",
            update_info={"remote_version": "2 <beta>", "current_version": "1"},
            split_content_func=split_content_into_batches, batch_size=850, batch_interval=0,
            rss_items=rss_stats, rss_new_items=rss_stats, standalone_data=standalone,
        ))
        self.assertGreater(post.call_count, 1)
        roots = []
        for call in post.call_args_list:
            payload = call.kwargs["json"]
            self.assertEqual(payload["parse_mode"], "HTML")
            self.assertLessEqual(len(payload["text"].encode("utf-8")), 850)
            roots.append(ElementTree.fromstring(f"<root>{payload['text']}</root>"))
        text = "\n".join("".join(root.itertext()) for root in roots)
        for label in (
            "Report <today>", "2 <beta>", "Failed <feed>", "Tech & AI", "R&D <news>",
            "Hot & Co (1 条)", "Feed & Co (1 条)", "Time <now>",
            "Platform & Co", f"A < B ({url})", "Stream & Co", "C > D - E & F",
        ):
            self.assertIn(label, text)
        self.assertEqual(text.count(hot["title"]), 2)
        self.assertEqual(text.count(rss["title"]), 2)
        self.assertEqual([a.get("href") for root in roots for a in root.iter("a")], [url, url])
        self.assertIn("[1]", [b.text for root in roots for b in root.iter("b")])

    def test_rendered_html_is_preserved_and_other_channels_keep_plain_text(self):
        report = {"stats": [], "new_titles": [], "failed_ids": ["R&D"]}
        analysis = "<b>AI</b> A &amp; B"
        telegram = split_content_into_batches(report, "telegram", ai_content=analysis)[0]
        self.assertIn(analysis, telegram)
        self.assertIn("R&amp;D", telegram)
        dingtalk = split_content_into_batches(report, "dingtalk")[0]
        self.assertIn("**R&D**", dingtalk)
