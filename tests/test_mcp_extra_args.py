"""Regression tests for n8n metadata on MCP tool calls (issue #768)."""

import asyncio
import json
import unittest
from unittest.mock import patch

from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from mcp_server.server import N8nMetadataMiddleware, mcp


class MCPExtraArgumentsTests(unittest.TestCase):
    def test_ignores_n8n_metadata(self):
        async def run():
            async with Client(mcp) as client:
                result = await client.call_tool(
                    "get_current_config",
                    {
                        "section": "keywords",
                        "sessionId": "sess-0",
                        "action": "sendMessage",
                        "chatInput": "触发一次抓取",
                        "toolCallId": "call_123",
                    },
                )
                return json.loads(result.content[0].text)

        payload = asyncio.run(run())
        self.assertTrue(payload.get("success"), payload)

    def test_zero_arg_tool_ignores_n8n_metadata(self):
        async def run():
            async with Client(mcp) as client:
                result = await client.call_tool(
                    "get_system_status",
                    {
                        "sessionId": "sess-1",
                        "action": "sendMessage",
                        "chatInput": "check status",
                        "toolCallId": "call_456",
                    },
                )
                return json.loads(result.content[0].text)

        payload = asyncio.run(run())
        self.assertTrue(payload.get("success"), payload)
        self.assertIn("system", payload.get("data", {}))

    def test_declared_field_with_same_name_is_preserved(self):
        server = FastMCP("test-declared-fields")
        server.add_middleware(N8nMetadataMiddleware())

        @server.tool
        def echo(action: str) -> str:
            return action

        async def run():
            async with Client(server) as client:
                result = await client.call_tool("echo", {"action": "read", "sessionId": "sess-4"})
                return result.content[0].text

        self.assertEqual(asyncio.run(run()), "read")

    @patch("mcp_server.server._get_tools")
    def test_crawl_keeps_requested_platforms_and_flags(self, get_tools):
        crawl = get_tools.return_value["system"].trigger_crawl
        crawl.return_value = {"success": True}

        async def run():
            async with Client(mcp) as client:
                await client.call_tool("trigger_crawl", {
                    "platforms": ["zhihu"], "include_url": True,
                    "action": "sendMessage", "chatInput": "news",
                    "sessionId": "sess-5", "toolCallId": "call_789",
                })

        asyncio.run(run())
        crawl.assert_called_once_with(platforms=["zhihu"], save_to_local=False, include_url=True)

    @patch("mcp_server.server._get_tools")
    def test_typos_fail_before_notification_or_crawl(self, get_tools):
        async def run():
            async with Client(mcp) as client:
                for name, args, typo in [
                    ("send_notification", {"message": "test", "channel": ["email"], "sessionId": "sess-5"}, "channel"),
                    ("trigger_crawl", {"platform": ["zhihu"]}, "platform"),
                ]:
                    with self.subTest(tool=name), self.assertRaisesRegex(ToolError, typo):
                        await client.call_tool(name, args)
            get_tools.assert_not_called()

        asyncio.run(run())

    def test_invalid_declared_argument_still_fails_validation(self):
        async def run():
            async with Client(mcp) as client:
                await client.call_tool(
                    "get_latest_news",
                    {
                        "limit": "not-an-integer",
                        "sessionId": "sess-2",
                    },
                )

        with self.assertRaises(ToolError) as ctx:
            asyncio.run(run())
        self.assertIn("not-an-integer", str(ctx.exception))

    def test_unknown_tool_still_raises_error(self):
        async def run():
            async with Client(mcp) as client:
                await client.call_tool(
                    "nonexistent_trendradar_tool",
                    {"sessionId": "sess-3"},
                )

        with self.assertRaises(ToolError) as ctx:
            asyncio.run(run())
        self.assertIn("Unknown tool", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
