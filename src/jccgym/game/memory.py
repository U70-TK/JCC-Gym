"""What a player remembers of a game: finished rounds, earlier shops, this round's own actions.

The game state shows only the present. This log is the part of the past that a player at the
table would also know, kept with the player so that it is cloned with the game and any model
can read it. ``jccgym.tokens.encode_player`` writes it into the policy's input.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SHOPS_KEPT = 8
ACTIONS_KEPT = 64  # a round allows fewer; this only bounds a log that is never read in full


@dataclass
class RoundMemory:
    """One finished round, from one player's side."""

    stage: int
    round: int
    kind: str  # pvp | pve | carousel
    result: str  # win | loss | draw (player combat), pve, carousel
    opponent: int  # seat of the player fought, -1 if none
    hp: float  # health after the round
    lost: float  # health lost in it
    gold: int  # gold when the planning phase ended
    level: int
    rerolls: int
    xp_buys: int
    bought: tuple[str, ...] = ()  # champions bought (or picked from the carousel), in order
    sold: tuple[str, ...] = ()


@dataclass
class Memory:
    rounds: list[RoundMemory] = field(default_factory=list)  # oldest first
    shops: list[tuple] = field(default_factory=list)  # shops shown before the current one, oldest first
    actions: list[tuple[int, tuple]] = field(default_factory=list)  # this round: (action, ((kind, name), ...))
    outcome: tuple[str, int] | None = None  # set by the fight of the round that is being resolved
    extra: list[str] = field(default_factory=list)  # champions gained outside the shop in this round

    def copy(self) -> Memory:
        return Memory(list(self.rounds), list(self.shops), list(self.actions), self.outcome, list(self.extra))

    # -- writing -------------------------------------------------------------------------------
    def saw_shop(self, shop: list) -> None:
        """A shop is about to be replaced: remember what it offered."""
        if any(k is not None for k in shop):
            self.shops.append(tuple(shop))
            del self.shops[:-SHOPS_KEPT]

    def did(self, action: int, objects: tuple) -> None:
        self.actions.append((action, objects))
        del self.actions[:-ACTIONS_KEPT]

    def close_round(self, stage: int, rnd: int, kind: str, hp_before: float, hp_after: float, gold: float, level: int) -> None:
        """The round is over: fold this round's actions and its outcome into one record."""
        from jccgym.game import actions as A

        rerolls = xp_buys = 0
        bought: list[str] = []
        sold: list[str] = []
        for action, objects in self.actions:
            what = A.decode(action)[0]
            if what == "reroll":
                rerolls += 1
            elif what == "buy_xp":
                xp_buys += 1
            elif what == "buy" and objects:
                bought.append(objects[0][1])
            elif what == "sell" and objects:
                sold.append(objects[0][1])
        result, opponent = self.outcome or (kind if kind != "pvp" else "draw", -1)
        self.rounds.append(RoundMemory(stage, rnd, kind, result, opponent, hp_after, max(0.0, hp_before - hp_after), int(gold), level,
                                       rerolls, xp_buys, tuple(bought + self.extra), tuple(sold)))  # fmt: skip
        self.actions.clear()
        self.extra.clear()
        self.outcome = None

    # -- reading -------------------------------------------------------------------------------
    def rounds_since_fought(self, opponent: int) -> int | None:
        """How many player combats ago this opponent was last met (1 = the last one); None if never."""
        n = 0
        for r in reversed(self.rounds):
            if r.kind != "pvp":
                continue
            n += 1
            if r.opponent == opponent:
                return n
        return None


def objects_of(game, p, action: int) -> tuple:
    """What an action is about to touch, as ``(kind, name)`` pairs: ``c`` champion, ``i`` item, ``a`` augment."""
    from jccgym.game import actions as A

    what, a, b = A.decode(action)
    if what == "buy":
        key = p.shop[a]
        return (("c", key),) if key is not None else ()
    if what in ("sell", "move"):
        u = p.slots[a]
        return (("c", u.key),) if u is not None else ()
    if what == "equip":
        u = p.slots[b]
        name = p.items[a] if a < len(p.items) else None
        return tuple(x for x in ((("i", name) if name else None), (("c", u.key) if u is not None else None)) if x)
    if what == "use":
        return (("i", p.items[a]),) if a < len(p.items) else ()
    if what == "choose" and p.pending:
        ch = p.pending[0]
        opt = ch.options[min(a, len(ch.options) - 1)]
        if ch.kind == "augment":
            return (("a", opt),)
        if ch.kind == "item":
            return (("i", opt),)
        if ch.kind == "unit":
            return (("c", opt),)
        if ch.kind == "carousel":
            return (("c", opt[0]), ("i", opt[1]))
    return ()
