"""Offline: Eden's Abraham tools refuse every Covenant write before doing any work.

The real handler files run with all their imports stubbed, so no Mongo, IPFS,
chain, credentials or ~/.eve is touched. Any stubbed call other than loading the
agent fails the test.
"""

import asyncio
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "eve/tools/abraham"
CLOSED = runpy.run_path(str(TOOLS / "covenant_closed.py"))
Closed = CLOSED["CovenantClosedError"]


def load(tool, username="abraham"):
    """Run one handler file with stubbed imports; return its globals and the I/O spy."""
    io = MagicMock(side_effect=AssertionError("work was done before the refusal"))
    agent = MagicMock()
    agent.from_mongo.return_value = types.SimpleNamespace(
        username=username, id="a", owner="o"
    )
    closed = types.ModuleType("covenant_closed")
    closed.refuse_covenant_write = CLOSED["refuse_covenant_write"]

    def stub(**values):
        m = types.ModuleType("stub")
        m.__dict__.update(values)
        return m

    chain = stub(
        BlockchainError=type("BlockchainError", (Exception,), {}),
        Network=MagicMock(),
        load_contract=io,
        safe_send=io,
    )
    base = "eve.tools.abraham."
    modules = {
        "web3": stub(Web3=io),
        "bson": stub(ObjectId=io),
        "jinja2": stub(Template=MagicMock()),
        "eve": stub(),
        "eve.agent": stub(Agent=agent),
        "eve.agent.session": stub(),
        "eve.agent.session.models": stub(Session=io),
        "eve.tool": stub(ToolContext=object),
        "eve.user": stub(User=io),
        "eve.tools": stub(),
        "eve.tools.abraham": stub(),
        "eve.tools.session_post": stub(),
        "eve.tools.session_post.handler": stub(handler=io),
        "eve.utils": stub(),
        "eve.utils.chain_utils": chain,
        "eve.utils.ipfs_utils": stub(pin=io),
        base + "covenant_closed": closed,
        base + "guardrails": stub(
            DISQUALIFIED_FIELD="x", validate_session_not_disqualified=io
        ),
        base + "abraham_covenant": stub(),
        base + "abraham_covenant.guardrails": stub(
            extract_media_urls=io, validate_creation=io, validate_ipfs_bundle=io
        ),
        base + "abraham_rest": stub(),
        base + "abraham_rest.handler": stub(rest=io),
        base + "abraham_seed": stub(),
        base + "abraham_seed.handler": stub(AbrahamCreation=io),
    }
    with patch.dict(sys.modules, modules):
        return runpy.run_path(str(TOOLS / f"abraham_{tool}" / "handler.py")), io


def context():
    args = {k: "x" for k in ("title", "tagline", "poster_image", "post", "video")}
    return types.SimpleNamespace(agent="a", session="s", args=args, user="u")


@pytest.mark.parametrize("tool", ["covenant", "rest", "daily"])
def test_tool_refuses_before_any_work(tool):
    handler, io = load(tool)
    with pytest.raises(Closed, match="can no longer be minted from Eden"):
        asyncio.run(handler["handler"](context()))
    io.assert_not_called()


@pytest.mark.parametrize("tool", ["covenant", "rest", "daily"])
def test_other_agents_still_get_the_old_refusal(tool):
    handler, io = load(tool, username="verdelis")
    with pytest.raises(Exception, match="Agent is not Abraham"):
        asyncio.run(handler["handler"](context()))
    io.assert_not_called()


def test_functions_that_send_transactions_refuse_too():
    covenant, io = load("covenant")
    with pytest.raises(Closed):
        covenant["commit_daily_work"](1, "t", "t", "p", "b", "v", "s")
    rest, io2 = load("rest")
    with pytest.raises(Closed):
        rest["rest"]()
    io.assert_not_called()
    io2.assert_not_called()
