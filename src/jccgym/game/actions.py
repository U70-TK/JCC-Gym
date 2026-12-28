"""The flat action space of one player.

Every action is one integer, so a policy can emit it as a single token:

====================  =====  ==========================================================
block                 size   meaning
====================  =====  ==========================================================
PASS                  1      end the turn
REROLL                1      refresh the shop
BUY_XP                1      buy experience
BUY + i               5      buy shop slot i
SELL + s              37     sell the unit in slot s
MOVE + s * 37 + d     1369   move the unit in slot s to slot d (swap if d is occupied)
EQUIP + i * 37 + s    370    put item i on (or use it on) the unit in slot s
USE + i               10     use item i that needs no target (anvils, shop refreshes)
CHOOSE + k            16     pick option k of a pending choice (augment, armory, carousel)
OPT + k               8      trait switches: 0/1 真实伤害 side A/B, 2..6 大触打击乐 mix preset
====================  =====  ==========================================================

Unit slots: 0..27 are the player's board hexes (row * 7 + column, row 0 in front), 28..36 the
bench. Item slots are the first ten entries of the item bench.
"""

from __future__ import annotations

from jccgym.game.state import ITEM_SLOTS, SHOP_SLOTS, SLOTS

N_CHOOSE = 16
N_OPT = 8

PASS = 0
REROLL = 1
BUY_XP = 2
BUY = 3
SELL = BUY + SHOP_SLOTS
MOVE = SELL + SLOTS
EQUIP = MOVE + SLOTS * SLOTS
USE = EQUIP + ITEM_SLOTS * SLOTS
CHOOSE = USE + ITEM_SLOTS
OPT = CHOOSE + N_CHOOSE
N_ACTIONS = OPT + N_OPT


def decode(action: int) -> tuple[str, int, int]:
    """Split an action id into ``(kind, a, b)``."""
    if action == PASS:
        return "pass", 0, 0
    if action == REROLL:
        return "reroll", 0, 0
    if action == BUY_XP:
        return "buy_xp", 0, 0
    if action < SELL:
        return "buy", action - BUY, 0
    if action < MOVE:
        return "sell", action - SELL, 0
    if action < EQUIP:
        return "move", *divmod(action - MOVE, SLOTS)
    if action < USE:
        return "equip", *divmod(action - EQUIP, SLOTS)
    if action < CHOOSE:
        return "use", action - USE, 0
    if action < OPT:
        return "choose", action - CHOOSE, 0
    return "opt", action - OPT, 0


def encode(kind: str, a: int = 0, b: int = 0) -> int:
    return {
        "pass": PASS, "reroll": REROLL, "buy_xp": BUY_XP, "buy": BUY + a, "sell": SELL + a,
        "move": MOVE + a * SLOTS + b, "equip": EQUIP + a * SLOTS + b, "use": USE + a,
        "choose": CHOOSE + a, "opt": OPT + a,
    }[kind]  # fmt: skip


def describe(action: int) -> str:
    kind, a, b = decode(action)
    return {"move": f"move {a}->{b}", "equip": f"equip item{a}->slot{b}"}.get(kind, f"{kind} {a}" if kind not in ("pass", "reroll", "buy_xp") else kind)
