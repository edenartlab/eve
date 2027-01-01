"""Eden no longer mints to the Abraham Covenant.

The first Covenant contract closed for good on 2026-12-13 (every commit reverts
with CovenantBroken()), and Abraham now mints from outside Eden. The tools that
wrote to it raise this error before doing any work.
"""


class CovenantClosedError(Exception):
    """Raised by every Eden tool that used to write to the Covenant contract."""


COVENANT_CLOSED_MESSAGE = (
    "The Abraham Covenant can no longer be minted from Eden: its first contract "
    "closed on 13 December 2026. Nothing was minted or sent. Do not retry, and do "
    "not make a reel, poster or post for it here."
)


def refuse_covenant_write() -> None:
    raise CovenantClosedError(COVENANT_CLOSED_MESSAGE)
