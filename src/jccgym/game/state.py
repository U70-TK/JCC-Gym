"""Game state: the shared unit pool and what each player owns."""

from __future__ import annotations

from dataclasses import dataclass, field

from jccgym.game.memory import Memory

BOARD = 28  # own hexes: 4 rows of 7, row 0 is the front row
BENCH = 9
SLOTS = BOARD + BENCH  # unit slots: 0..27 board hexes, 28..36 bench
ITEM_SLOTS = 10
SHOP_SLOTS = 5
MAX_ITEMS = 3
COPIES = (1, 3, 9, 27)  # 1-star copies inside a unit of each star level


@dataclass
class OwnedUnit:
    uid: int
    key: str
    star: int = 1
    items: list[str] = field(default_factory=list)
    perm: dict[str, float] = field(default_factory=dict)  # permanent stat gains
    flags: dict[str, float] = field(default_factory=dict)  # per-unit counters and choices

    def copy(self) -> OwnedUnit:
        return OwnedUnit(self.uid, self.key, self.star, list(self.items), dict(self.perm), dict(self.flags))


@dataclass
class Choice:
    """A decision the player must make before doing anything else."""

    kind: str  # augment | item | unit | carousel | option
    options: list  # what CHOOSE k picks from
    data: dict = field(default_factory=dict)


class Pool:
    """Copies of each champion left for the shops. Shared by all players."""

    def __init__(self, gd):
        self.total: dict[str, int] = {c.key: gd.pool_size(c.cost) for c in gd.roster}
        self.count: dict[str, int] = dict(self.total)

    def take(self, key: str, n: int = 1) -> int:
        """Remove up to ``n`` copies; returns how many were there to take."""
        got = min(n, self.count.get(key, 0))
        if got:
            self.count[key] -= got
        return got

    def give(self, key: str, n: int = 1) -> None:
        """Return copies. Copies made outside the pool (duplicators, rewards from an empty pool) are not added."""
        if key in self.count:
            self.count[key] = min(self.total[key], self.count[key] + n)

    def copy(self) -> Pool:
        p = Pool.__new__(Pool)
        p.total = self.total
        p.count = dict(self.count)
        return p


class Player:
    def __init__(self, pid: int, hp: int, gold: int = 0):
        self.pid = pid
        self.hp = float(hp)
        self.gold = float(gold)
        self.level = 1
        self.xp = 0.0
        self.alive = True
        self.placement = 0  # 1..8 once out (or at the end)
        self.slots: list[OwnedUnit | None] = [None] * SLOTS
        self.items: list[str] = []
        self.shop: list[str | None] = [None] * SHOP_SLOTS
        self.last_shop: list[str | None] = [None] * SHOP_SLOTS
        self.augments: list[str] = []
        self.pending: list[Choice] = []
        self.streak = 0  # > 0 wins in a row, < 0 losses in a row
        self.ctx: dict = {}  # trait progress and choices; copied into every fight
        self.unlocked: set[str] = set()
        self.progress: dict[str, float] = {}  # mission counters (unlocks, quests)
        self.mods: dict[str, float] = {}  # rule modifiers set by augments
        self.timers: list[dict] = []  # delayed rewards: {"left", "pvp", "grant", "every", "times"}
        self.passed = False
        self.actions_left = 0
        self.free_rerolls = 0
        self.opponents: list[int] = []
        self.stats: dict[str, float] = {}
        self.memory = Memory()  # finished rounds, earlier shops, this round's actions
        self.next_uid = pid * 100_000

    # -- queries ------------------------------------------------------------------------------
    def board(self) -> list[tuple[int, OwnedUnit]]:
        return [(i, u) for i, u in enumerate(self.slots[:BOARD]) if u is not None]

    def bench(self) -> list[tuple[int, OwnedUnit]]:
        return [(i, u) for i, u in enumerate(self.slots) if i >= BOARD and u is not None]

    def units(self) -> list[tuple[int, OwnedUnit]]:
        return [(i, u) for i, u in enumerate(self.slots) if u is not None]

    def free_bench(self) -> int:
        for i in range(BOARD, SLOTS):
            if self.slots[i] is None:
                return i
        return -1

    def mod(self, name: str, default: float = 0.0) -> float:
        return self.mods.get(name, default)

    def add_mod(self, name: str, amount: float) -> None:
        self.mods[name] = self.mods.get(name, 0.0) + amount

    def new_uid(self) -> int:
        self.next_uid += 1
        return self.next_uid

    def copy(self) -> Player:
        p = Player.__new__(Player)
        p.__dict__.update(self.__dict__)
        p.slots = [u.copy() if u is not None else None for u in self.slots]
        p.items = list(self.items)
        p.shop = list(self.shop)
        p.last_shop = list(self.last_shop)
        p.augments = list(self.augments)
        p.pending = [Choice(c.kind, list(c.options), dict(c.data)) for c in self.pending]
        p.ctx = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in self.ctx.items()}
        p.unlocked = set(self.unlocked)
        p.progress = dict(self.progress)
        p.mods = dict(self.mods)
        p.timers = [dict(x) for x in self.timers]
        p.opponents = list(self.opponents)
        p.stats = dict(self.stats)
        p.memory = self.memory.copy()
        return p
