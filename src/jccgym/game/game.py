"""The eight-player game: shop, economy, boards, items, rounds and fights.

One :class:`Game` holds a whole lobby. Players act one action at a time (:meth:`Game.act`) until
they pass; when everybody has passed, :meth:`Game.resolve_round` plays the round out and opens the
next planning phase. The state is plain Python, seeded and copyable (:meth:`Game.clone`).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from jccgym.data.gamedata import GameData
from jccgym.game import actions as A
from jccgym.game.memory import objects_of
from jccgym.game.rewards import BASIC_COMPONENTS, ITEM_ALIASES, Rewards, english_to_entries, pick_weighted
from jccgym.game.state import (
    BOARD,
    COPIES,
    ITEM_SLOTS,
    MAX_ITEMS,
    SHOP_SLOTS,
    SLOTS,
    Choice,
    OwnedUnit,
    Player,
    Pool,
)
from jccgym.sim.engine import Combat, CombatResult, SimConfig, count_traits
from jccgym.sim.unit import TeamSpec, UnitSpec

ITEM_KINDS = ("completed", "radiant", "artifact", "support", "emblem")
TARGETLESS = {
    "基础装备锻造器": "component", "成装锻造器": "completed", "神器装备锻造器": "artifact", "辅助装锻造器": "support",
    "纹章之书": "emblem", "战利品": "completed", "免费刷新道具": "", "五费刷新道具": "",
}  # fmt: skip
GUEST_BANDS = ("K/DA", "五杀乐队", "真实伤害", "离子火花", "心之钢")
MIX_PRESETS = ("hp", "ad", "ap", "gold", "even")


@dataclass
class GameRules:
    """Switches and numbers of the game loop that are not in the dataset. See configs/game."""

    players: int = 8
    start_hp: int = 100
    start_gold: int = 0
    actions_per_round: int = 30  # a player who has used them all passes automatically
    max_stage: int = 8  # after this stage the survivors are ranked by health
    carousel: bool = True
    augments: bool = True
    unlocks: bool = True
    trait_rewards: bool = True
    auto_fill: bool = True  # free board slots are filled from the bench when a fight starts
    star_cap: int = 3
    log_boards: bool = True
    only_implemented_augments: bool = True
    augment_choices: int = 3
    armory_choices: int = 4
    first_carousel_size: int = 9  # 1-1: one-cost champions each holding a component (assumed)
    instrument_shop_chance: float = 0.1  # 作曲家: chance that a shop slot shows a mystical instrument (assumed)
    ghost_base_damage: bool = False  # a mirror opponent deals no stage damage (official beginner site)

    @classmethod
    def from_config(cls, cfg=None) -> GameRules:
        if cfg is None:
            return cls()
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in dict(cfg).items() if k in known})


@dataclass
class RoundRecord:
    stage: int
    round: int
    kind: str
    players: list[dict] = field(default_factory=list)


class Game:
    def __init__(
        self,
        gd: GameData,
        rules: GameRules | None = None,
        seed: int = 0,
        sim_cfg: SimConfig | None = None,
        registry=None,
        fight=None,
    ):
        if registry is None:
            from jccgym.content import REGISTRY as registry  # noqa: N811
        self.gd = gd
        self.rules = rules or GameRules()
        self.rng = random.Random(seed)
        self.seed = seed
        self.sim_cfg = sim_cfg or SimConfig()
        self.reg = registry
        self.fight = fight  # optional replacement for the simulator: fn(game, team0, team1, seed) -> CombatResult
        self.pool = Pool(gd)
        self.players = [Player(i, self.rules.start_hp, self.rules.start_gold) for i in range(self.rules.players)]
        self.stage, self.round = 1, 1
        self.kind = "carousel"
        self.done = False
        self.out: list[int] = []  # eliminated players, first out first
        self.log: list[RoundRecord] = []
        self.rewards = Rewards(self)
        self.fights = 0
        self.carousel: list | None = None
        self.cost = {c.key: c.cost for c in gd.champions}
        self.by_cost: dict[int, list[str]] = {}
        for c in gd.roster:
            self.by_cost.setdefault(c.cost, []).append(c.key)
        self.unlockable = {c.key for c in gd.roster if c.unlockable}
        self._item_pool: dict[str, list[str]] = {}
        groups = gd.collab.get("groups") or []
        self.collab_group: tuple[str, ...] = tuple(self.rng.choice(groups)["members"]) if groups else ()
        seqs = gd.rounds.get("augment_tier_odds", {}).get("sequences") or [{"tiers": ["gold"] * 3, "weight": 1}]
        self.augment_tiers: list[str] = list(pick_weighted(self.rng, seqs, "weight")["tiers"])
        self.stage_loot: dict[int, list] = {}
        from jccgym.game import trait_meta, unlocks

        self.meta = trait_meta.TraitMeta(self)
        self.unlock = unlocks.Unlocks(self)
        self._begin_round()

    # ------------------------------------------------------------------ helpers
    @property
    def alive(self) -> list[Player]:
        return [p for p in self.players if p.alive]

    def label(self) -> str:
        return f"{self.stage}-{self.round}"

    def item_pool(self, kind: str) -> list[str]:
        if kind not in self._item_pool:
            pool = [i.name for i in self.gd.items_of(kind)]
            if kind == "completed":
                pool = [n for n in pool if "冠冕" not in n]
            self._item_pool[kind] = pool
        return self._item_pool[kind]

    def unit_traits(self, u: OwnedUnit) -> set[str]:
        cdef = self.gd.champion(u.key)
        traits = set(cdef.traits)
        for name in u.items:
            t = self.gd.item(name).grants_trait
            if t:
                traits.add(t)
        traits.update(self.extra_traits(u))
        return traits

    def extra_traits(self, u: OwnedUnit, p: Player | None = None) -> tuple[str, ...]:
        """Traits a unit has beyond its own and its emblems: the 合奏 group and 娑娜's guest band."""
        cdef = self.gd.champion(u.key)
        extra = []
        if cdef.name in self.collab_group and "合奏" not in cdef.traits:
            extra.append("合奏")
        if p is not None:
            if cdef.name == "娑娜":
                band = p.ctx.get("客串")
                if band:
                    extra.append(band)
            elif cdef.name == "萨勒芬妮":
                three = sum(1 for _i, x in p.units() if x.star >= 3)
                if three >= 4:
                    extra.append("超级巨星")
                elif three >= 1:
                    extra.append("明日新星")
        return tuple(extra)

    def traits(self, p: Player) -> dict[str, int]:
        """Trait counts of the player's board."""
        units = []
        for _i, u in p.board():
            cdef = self.gd.champion(u.key)
            traits = set(cdef.traits)
            for name in u.items:
                t = self.gd.item(name).grants_trait
                if t:
                    traits.add(t)
            traits.update(self.extra_traits(u, p))
            units.append((cdef.name, u.star, traits))
        return count_traits(self.gd, units, p.ctx.get("trait_bonus"), self.reg)

    def trait_tiers(self, p: Player) -> dict[str, int]:
        return {name: self.gd.trait(name).tier(count) for name, count in self.traits(p).items()}

    def board_cap(self, p: Player) -> int:
        crowns = sum(1 for _i, u in p.board() for name in u.items if "冠冕" in name)
        return int(p.level + crowns + p.mod("team_size"))

    def board_size(self, p: Player) -> int:
        return sum(2 if self.gd.champion(u.key).name == "纳什男爵" else 1 for _i, u in p.board())

    def price(self, key: str) -> int:
        return int(self.cost[key])

    def sell_value(self, u: OwnedUnit) -> int:
        table = self.gd.shop["sell_price_by_cost"].get(str(self.cost[u.key]))
        if not table:
            return 0
        return int(table["gold"][min(u.star, len(table["gold"])) - 1])

    def level_cap(self, p: Player) -> int:
        return int(self.gd.economy.get("level_cap", 10) + p.mod("level_cap"))

    def xp_needed(self, p: Player) -> float | None:
        if p.level >= self.level_cap(p):
            return None
        need = self.gd.xp_to_next(p.level)
        if need is None and p.mod("level_cap") > 0:
            need = self.gd.economy.get("xp_to_reach_level_11_with_item", 999)
        return need

    # ------------------------------------------------------------------ giving things
    def give_gold(self, p: Player, amount: float) -> None:
        p.gold = max(0.0, p.gold + amount)
        if amount > 0:
            p.stats["gold_earned"] = p.stats.get("gold_earned", 0.0) + amount

    def give_xp(self, p: Player, amount: float) -> None:
        p.xp += amount
        while True:
            need = self.xp_needed(p)
            if need is None or p.xp < need:
                break
            p.xp -= need
            p.level += 1
            self.hooks("level_up", p, level=p.level)

    def heal_player(self, p: Player, amount: float) -> None:
        p.hp = min(float(self.rules.start_hp + p.mod("max_hp")), p.hp + amount)

    def give_item(self, p: Player, name: str) -> None:
        name = ITEM_ALIASES.get(name, name)
        if name not in self.gd.item_by_name:
            named = self.gd.tables.get("named_loot", {}).get(name)
            if named is not None:
                self.rewards.grant(p, named)
                return
            if name in ("component", "Random Component"):
                name = self.rng.choice(BASIC_COMPONENTS)
            elif name.isascii():  # an English name from the loot and carousel tables
                self.rewards.grant(p, english_to_entries(name))
                return
            else:
                raise KeyError(f"unknown item {name!r}: not in the item list, the aliases or configs/game named_loot")
        p.items.append(name)

    def give_random_item(self, p: Player, kind: str, n: int = 1) -> None:
        for _ in range(n):
            p.items.append(self.rewards.random_item(kind))

    def give_unit(self, p: Player, key: str, star: int = 1, from_pool: bool = False, items: tuple[str, ...] = ()) -> OwnedUnit | None:
        """Put a champion on the player's bench (or board, or sell it if there is no room).

        Returns the unit, which may already have merged into a higher star; ``None`` if it was sold.
        """
        if key not in self.cost or self.gd.champion(key).special:
            return None
        if from_pool:
            self.pool.take(key, COPIES[star - 1])
        u = OwnedUnit(p.new_uid(), key, star)
        u.items.extend(items)
        slot = p.free_bench()
        if slot < 0 and self.board_size(p) < self.board_cap(p):
            slot = next((i for i in range(BOARD) if p.slots[i] is None), -1)
        if slot < 0:
            if self._would_merge(p, key, star):
                slot = self._merge_into(p, u)
                return p.slots[slot] if slot >= 0 else None
            self.give_gold(p, self.sell_value(u))  # no room: sold on the spot (carousel overflow rule)
            self.pool.give(key, COPIES[star - 1])
            p.items.extend(u.items)
            return None
        p.slots[slot] = u
        self._merge(p, key)
        return u if u in p.slots else next((x for _i, x in p.units() if x.key == key and x.star > star), None)

    def available(self, p: Player | None, cost: int) -> list[str]:
        keys = self.by_cost.get(cost, [])
        return [k for k in keys if k not in self.unlockable or (p is not None and k in p.unlocked)]

    def give_random_unit(self, p: Player, cost: int, n: int = 1, star: int = 1) -> None:
        for _ in range(n):
            keys = self.available(p, cost)
            if keys:
                self.give_unit(p, self.rng.choice(keys), star, from_pool=True)

    def grant(self, p: Player, entries) -> None:
        self.rewards.grant(p, entries)

    def key_of(self, name: str) -> str | None:
        """Champion key for a name as texts write it (``安妮``); for a two-version champion, the first."""
        if name in self.cost:
            return name
        return next((c.key for c in self.gd.roster if c.name == name), None)

    def give_unit_named(self, p: Player, name: str, star: int = 1, n: int = 1) -> None:
        """``获得1个【安妮】``: copies come out of the shared pool while it has them."""
        key = self.key_of(name)
        for _ in range(n if key else 0):
            self.give_unit(p, key, star, from_pool=True)

    def unlock_champion(self, p: Player, name: str) -> None:
        key = self.key_of(name)
        if key and key in self.unlockable and key not in p.unlocked:
            p.unlocked.add(key)
            p.ctx.setdefault("_force_shop", []).append(key)

    def add_augment(self, p: Player, key: str) -> None:
        """Give an augment outside the normal offers and run its ``pick`` hook."""
        p.augments.append(key)
        self.hooks_one("pick", p, key)

    def after_rounds(self, p: Player, rounds: int, entries: list, pvp: bool = False, every: int = 0, times: int = 1) -> None:
        """Grant reward entries ``rounds`` rounds from now (``pvp``: count player combats only).

        ``every`` > 0 repeats the grant that many rounds apart, ``times`` times in total (0 = forever).
        """
        p.timers.append({"left": int(rounds), "pvp": bool(pvp), "grant": entries, "every": int(every), "times": int(times)})

    def _tick_timers(self, p: Player, pvp: bool) -> None:
        keep = []
        for tm in p.timers:
            if tm["pvp"] != pvp:
                keep.append(tm)
                continue
            tm["left"] -= 1
            if tm["left"] > 0:
                keep.append(tm)
                continue
            self.grant(p, tm["grant"])
            if tm["every"] > 0 and tm["times"] != 1:
                tm["left"] = tm["every"]
                tm["times"] = tm["times"] - 1 if tm["times"] > 1 else 0
                keep.append(tm)
        p.timers = keep

    def offer(self, p: Player, kind: str, options: list, **data) -> None:
        if options:
            p.pending.append(Choice(kind, list(options)[: A.N_CHOOSE], data))

    def ask(self, p: Player, aug, options: list) -> None:
        """Let the player pick one of ``options`` for an augment; the answer reaches its ``choice`` hook."""
        self.offer(p, "ask", options, aug=aug.key)

    def offer_items(self, p: Player, kind: str, pool: list[str] | None = None) -> None:
        pool = list(pool) if pool is not None else (list(BASIC_COMPONENTS) if kind == "component" else list(self.item_pool(kind)))
        self.rng.shuffle(pool)
        self.offer(p, "item", pool[: self.rules.armory_choices])

    def hooks(self, event: str, p: Player, **info) -> None:
        table = self.reg.game_hooks.get(event)
        if not table or not p.augments:
            return
        for key in list(p.augments):
            aug = self.gd.augment_by_key.get(key)
            if aug is None:
                continue
            fn = table.get(key) or table.get(aug.name)
            if fn is not None:
                fn(self, p, aug, aug.desc_nums(), **info)

    # ------------------------------------------------------------------ units: merging, selling
    def _same(self, p: Player, key: str, star: int) -> list[int]:
        return [i for i, u in p.units() if u.key == key and u.star == star]

    def _would_merge(self, p: Player, key: str, star: int) -> bool:
        return star < self.rules.star_cap and len(self._same(p, key, star)) >= 2

    def _merge_into(self, p: Player, extra: OwnedUnit) -> int:
        """Merge a unit that has no slot with two owned copies. Returns the slot of the result."""
        idx = self._same(p, extra.key, extra.star)[:2]
        keep = min(idx)
        self._combine(p, keep, [i for i in idx if i != keep], [extra])
        self._merge(p, extra.key)
        return keep

    def _combine(self, p: Player, keep: int, others: list[int], loose: list[OwnedUnit]) -> None:
        base = p.slots[keep]
        parts = [p.slots[i] for i in others] + loose
        for i in others:
            p.slots[i] = None
        base.star += 1
        for u in parts:
            for name in u.items:
                if self.gd.slots_used(base.items) + self.gd.item(name).slots <= MAX_ITEMS:
                    base.items.append(name)
                else:
                    p.items.append(name)
            for k, v in u.perm.items():
                base.perm[k] = max(base.perm.get(k, 0.0), v)
            for k, v in u.flags.items():
                base.flags[k] = max(base.flags.get(k, 0.0), v)
        p.stats["star_ups"] = p.stats.get("star_ups", 0) + 1

    def _merge(self, p: Player, key: str) -> None:
        for star in range(1, self.rules.star_cap):
            while True:
                idx = self._same(p, key, star)
                if len(idx) < 3:
                    break
                on_board = [i for i in idx if i < BOARD]
                keep = on_board[0] if on_board else idx[0]
                others = [i for i in idx if i != keep][:2]
                self._combine(p, keep, others, [])

    def sell(self, p: Player, slot: int) -> None:
        u = p.slots[slot]
        if u is None:
            return
        p.slots[slot] = None
        self.give_gold(p, self.sell_value(u) + p.mod("sell_bonus"))
        self.pool.give(u.key, COPIES[u.star - 1])
        items = list(u.items)
        self.hooks("sell", p, unit=u, items=items)  # a hook may edit the list of items that come back
        p.items.extend(items)

    # ------------------------------------------------------------------ shop
    def _draw(self, p: Player, cost_weights: list[float], only_cost: int | None = None, trait: str | None = None) -> str | None:
        columns = (1, 2, 3, 4, 5)
        for _ in range(12):
            if only_cost is not None:
                cost = only_cost
            else:
                x = self.rng.random() * sum(cost_weights)
                cost = columns[-1]
                for c, w in zip(columns, cost_weights):
                    x -= w
                    if x <= 0:
                        cost = c
                        break
            costs = (5, 7) if cost == 5 else (cost,)
            keys = [k for c in costs for k in self.available(p, c) if self.pool.count.get(k, 0) > 0]
            if trait is not None:
                keys = [k for k in keys if trait in self.gd.champion(k).traits]
            if keys:
                weights = [self.pool.count[k] for k in keys]
                return self.rng.choices(keys, weights)[0]
            if only_cost is not None and trait is None:
                return None
            if trait is not None and only_cost is None:
                trait = None if _ > 6 else trait
        return None

    def roll_shop(self, p: Player, only_cost: int | None = None, trait: str | None = None, same: bool = False) -> None:
        p.memory.saw_shop(p.last_shop)
        for key in p.shop:
            if key is not None and key in self.pool.count:
                self.pool.give(key)
        if same:  # 商店回溯器: the same five champions again
            new = [k if (k is not None and self.pool.count.get(k, 0) > 0) else None for k in p.last_shop]
        else:
            odds = self.gd.shop_odds(max(1, min(p.level, 11)))
            new = [self._draw(p, odds, only_cost, trait) for _ in range(SHOP_SLOTS)]
            forced = p.ctx.get("_force_shop")
            if forced:  # a newly unlocked champion shows up in the rightmost slot
                key = forced.pop(0)
                if self.pool.count.get(key, 0) > 0:
                    new[-1] = key
            if "作曲家" in self.traits(p):
                self.meta.maybe_instrument(p, new)
        for key in new:
            if key is not None and key in self.pool.count:
                self.pool.take(key)
        p.shop = new
        p.last_shop = list(new)

    def reroll_cost(self, p: Player) -> int:
        return max(0, int(self.gd.shop.get("refresh_cost", 2) + p.mod("reroll_cost")))

    def xp_cost(self, p: Player) -> int:
        return max(0, int(self.gd.economy["xp_purchase"]["gold"] + p.mod("xp_cost")))

    def can_buy(self, p: Player, i: int) -> bool:
        key = p.shop[i]
        if key is None or p.gold < self.price(key) + p.mod("buy_cost"):
            return False
        if key not in self.pool.count:  # a mystical instrument: no bench slot needed
            return True
        return p.free_bench() >= 0 or self._would_merge(p, key, 1)

    def buy(self, p: Player, i: int) -> None:
        key = p.shop[i]
        p.shop[i] = None
        self.give_gold(p, -(self.price(key) + p.mod("buy_cost")))
        if key not in self.pool.count:
            self.meta.bought_instrument(p, key)
            return
        u = OwnedUnit(p.new_uid(), key, 1)
        slot = p.free_bench()
        if slot >= 0:
            p.slots[slot] = u
            self._merge(p, key)
        else:
            self._merge_into(p, u)
        self.hooks("buy", p, unit=u)

    # ------------------------------------------------------------------ items
    def _fits(self, u: OwnedUnit, it) -> bool:
        """Whether the unit has the item slots for one more item (秘法手套 takes all three)."""
        return self.gd.slots_used(u.items) + it.slots <= MAX_ITEMS

    def can_equip(self, p: Player, name: str, u: OwnedUnit) -> bool:
        it = self.gd.item(name)
        cat = it.category
        cdef = self.gd.champion(u.key)
        if cat == "component":
            if any(self.gd.item(x).category == "component" for x in u.items):
                other = next(x for x in u.items if self.gd.item(x).category == "component")
                made = self.gd.craft(other, name)
                if made is None:
                    return False
                trait = self.gd.item(made).grants_trait
                return not (trait and trait in self.unit_traits(u))
            return self._fits(u, it)
        if cat in ITEM_KINDS:
            if not self._fits(u, it):
                return False
            if it.grants_trait and it.grants_trait in self.unit_traits(u):
                return False
            return not (it.unique and name in u.items)
        if cat == "special":
            if name.startswith("本命选择器"):
                return "心之钢" in self.unit_traits(u) and not u.flags.get("本命")
            if name == "蒙多医生的唱片合约":
                return not u.flags.get("唱片合约")
            if name in ("天祈绘卷", "异兽绘卷"):
                return "国风" in self.unit_traits(u) and self._fits(u, it) and name not in u.items
            if name == "巴德的旅者号角":
                return cdef.name == "巴德" and self._fits(u, it) and name not in u.items
            if name == "黎明核心":
                return self._fits(u, it)
            if name == "小型安可应援":
                return cdef.cost <= 3 and "离子火花" in self.unit_traits(u)
            return name == "幸运装备宝箱"
        if cat == "consumable":
            if name in TARGETLESS or name == "已没收！":
                return False
            if name == "次级英雄复制器":
                return cdef.cost <= 3
            if name in ("装备重铸器", "装备拆卸器", "金制拆卸器", "打捞术"):
                return bool(u.items)
            if name == "杰作升级":
                return any(self._radiant_of(x) for x in u.items)
            if name.endswith("护符"):
                return "离子火花" in self.unit_traits(u)
            return True
        return False

    def _radiant_of(self, name: str) -> str | None:
        for i in self.gd.items_of("radiant"):
            if i.base_item == name:
                return i.name
        return None

    def equip(self, p: Player, idx: int, slot: int) -> None:
        name = p.items.pop(idx)
        u = p.slots[slot]
        it = self.gd.item(name)
        cat = it.category
        cdef = self.gd.champion(u.key)
        if cat == "component":
            other = next((x for x in u.items if self.gd.item(x).category == "component"), None)
            if other is not None:
                u.items[u.items.index(other)] = self.gd.craft(other, name)
                p.stats["crafted"] = p.stats.get("crafted", 0) + 1
            else:
                u.items.append(name)
        elif cat in ITEM_KINDS:
            u.items.append(name)
        elif cat == "special":
            if name.startswith("本命选择器"):
                u.flags["本命"] = 1
            elif name == "蒙多医生的唱片合约":
                u.flags["唱片合约"] = 1
            elif name == "幸运装备宝箱":
                self.offer_items(p, "completed")
            elif name == "小型安可应援":
                self.give_unit(p, u.key, 1)
            else:
                u.items.append(name)
                if name == "异兽绘卷" and not p.ctx.get("异兽"):
                    p.ctx["异兽"] = 1
                    p.add_mod("level_cap", 1)
                    self.give_xp(p, p.hp * it.desc_nums()[0] / 100.0)
        else:
            self._consume(p, name, u, slot, cdef)

    def _consume(self, p: Player, name: str, u: OwnedUnit, slot: int, cdef) -> None:
        gd = self.gd
        if name in ("英雄复制器", "次级英雄复制器"):
            self.give_unit(p, u.key, 1)
        elif name == "装备重铸器":
            new = []
            for x in u.items:
                cat = gd.item(x).category
                pool = [n for n in (BASIC_COMPONENTS if cat == "component" else self.item_pool(cat) if cat in ITEM_KINDS else [x]) if n != x]
                new.append(self.rng.choice(pool) if pool else x)
            u.items = []
            p.items.extend(new)
        elif name in ("装备拆卸器", "金制拆卸器"):
            p.items.extend(u.items)
            u.items = []
            if name == "金制拆卸器":
                p.items.append(name)  # unlimited uses
        elif name == "打捞术":
            for x in u.items:
                recipe = gd.item(x).recipe or (gd.item(gd.item(x).base_item).recipe if gd.item(x).base_item else None)
                p.items.extend(recipe if recipe else [x])
            u.items = []
        elif name == "灌铅骰子":
            traits = [t for t in cdef.traits if not gd.trait(t).unique] or list(cdef.traits)
            self.roll_shop(p, trait=self.rng.choice(traits) if traits else None)
        elif name == "商店回溯器":
            self.roll_shop(p, same=True)
        elif name == "推荐装备选择器":
            self.offer_items(p, "completed")
        elif name == "杰作升级":
            options = [x for x in u.items if self._radiant_of(x)]
            pick = options[0]
            u.items.remove(pick)
            p.items.append(self._radiant_of(pick))
        elif name.endswith("护符"):
            stat = {"喜悦护符": "hp_pct", "热情护符": "ap", "元气护符": "as_pct", "无畏护符": "ad_pct"}[name]
            u.perm[stat] = u.perm.get(stat, 0.0) + gd.item(name).desc_nums()[0]

    def use(self, p: Player, idx: int) -> None:
        name = p.items.pop(idx)
        kind = TARGETLESS[name]
        if name == "免费刷新道具":
            self.roll_shop(p)
        elif name == "五费刷新道具":
            self.roll_shop(p, only_cost=5)
        elif name == "战利品":
            pool = list(self.item_pool("completed")) + list(self.item_pool("artifact"))
            self.offer_items(p, "item", pool)
        else:
            self.offer_items(p, kind)

    # ------------------------------------------------------------------ actions
    def mask(self, pid: int) -> np.ndarray:
        """Which actions the player may take now."""
        m = np.zeros(A.N_ACTIONS, dtype=bool)
        p = self.players[pid]
        if self.done or not p.alive or p.passed:
            m[A.PASS] = True
            return m
        if p.pending:
            n = min(len(p.pending[0].options), A.N_CHOOSE)
            m[A.CHOOSE : A.CHOOSE + n] = True
            return m
        m[A.PASS] = True
        if p.actions_left <= 0 or self.kind == "carousel":
            return m
        gold = p.gold
        if p.free_rerolls > 0 or gold >= self.reroll_cost(p):
            m[A.REROLL] = True
        if self.xp_needed(p) is not None and gold >= self.xp_cost(p):
            m[A.BUY_XP] = True
        for i in range(SHOP_SLOTS):
            if self.can_buy(p, i):
                m[A.BUY + i] = True
        room = self.board_size(p) < self.board_cap(p)
        slots = p.slots
        for s in range(SLOTS):
            u = slots[s]
            if u is None:
                continue
            m[A.SELL + s] = True
            base = A.MOVE + s * SLOTS
            wide = self.gd.champion(u.key).name == "纳什男爵"
            for d in range(SLOTS):
                if d == s or (s >= BOARD and d >= BOARD):
                    continue
                if slots[d] is None and d < BOARD <= s and not (room and (not wide or self.board_size(p) + 2 <= self.board_cap(p))):
                    continue
                if slots[d] is not None and d < s:
                    continue  # a swap is listed once, from the lower slot
                m[base + d] = True
            for i, name in enumerate(p.items[:ITEM_SLOTS]):
                if self.can_equip(p, name, u):
                    m[A.EQUIP + i * SLOTS + s] = True
        for i, name in enumerate(p.items[:ITEM_SLOTS]):
            if name in TARGETLESS:
                m[A.USE + i] = True
        tiers = self.trait_tiers(p)
        if tiers.get("真实伤害", -1) >= 0:
            m[A.OPT + (1 if p.ctx.get("真实伤害面", "A") == "A" else 0)] = True
        if tiers.get("大触打击乐", -1) >= 0:
            for k, preset in enumerate(MIX_PRESETS):
                if p.ctx.get("混音预设") != preset:
                    m[A.OPT + 2 + k] = True
        return m

    def act(self, pid: int, action: int) -> bool:
        """Apply one action. Returns False (and passes the turn) if the action was not legal."""
        p = self.players[pid]
        if self.done or not p.alive or p.passed:
            return action == A.PASS
        if not self.mask(pid)[action]:
            p.stats["illegal"] = p.stats.get("illegal", 0) + 1
            if not p.pending:
                p.passed = True
            else:
                self._choose(p, 0)
            return False
        kind, a, b = A.decode(action)
        if kind != "pass":
            p.memory.did(action, objects_of(self, p, action))
        if kind == "choose":
            self._choose(p, a)
            return True
        p.actions_left -= 1
        if kind == "pass":
            p.passed = True
        elif kind == "reroll":
            if p.free_rerolls > 0:
                p.free_rerolls -= 1
            else:
                self.give_gold(p, -self.reroll_cost(p))
            self.roll_shop(p)
            p.progress["rerolls"] = p.progress.get("rerolls", 0) + 1
            p.progress["rerolled_round"] = 1
            self.hooks("reroll", p)
        elif kind == "buy_xp":
            self.give_gold(p, -self.xp_cost(p))
            self.give_xp(p, self.gd.economy["xp_purchase"]["xp"] + p.mod("xp_per_buy"))
        elif kind == "buy":
            self.buy(p, a)
        elif kind == "sell":
            self.sell(p, a)
        elif kind == "move":
            p.slots[a], p.slots[b] = p.slots[b], p.slots[a]
        elif kind == "equip":
            self.equip(p, a, b)
        elif kind == "use":
            self.use(p, a)
        elif kind == "opt":
            self._option(p, a)
        if p.actions_left <= 0 and not p.pending:
            p.passed = True
        return True

    def _option(self, p: Player, k: int) -> None:
        if k < 2:
            p.ctx["真实伤害面"] = "A" if k == 0 else "B"
            return
        preset = MIX_PRESETS[k - 2]
        p.ctx["混音预设"] = preset

    def _choose(self, p: Player, k: int) -> None:
        choice = p.pending.pop(0)
        k = min(k, len(choice.options) - 1)
        opt = choice.options[k]
        if choice.kind == "augment":
            p.augments.append(opt)
            self.hooks_one("pick", p, opt)
        elif choice.kind == "item":
            self.give_item(p, opt)
        elif choice.kind == "unit":
            self.give_unit(p, opt, int(choice.data.get("star", 1)))
        elif choice.kind == "carousel":
            p.ctx["_carousel_pick"] = k
            p.passed = True
        elif choice.kind == "ask":
            self.hooks_one("choice", p, choice.data["aug"], option=opt, index=k)
        elif choice.kind == "option":
            fn = choice.data.get("apply")
            if fn is not None:
                getattr(self.meta, fn)(p, opt)
        if self.kind == "carousel" and not p.pending:
            p.passed = True

    def hooks_one(self, event: str, p: Player, key: str, **info) -> None:
        aug = self.gd.augment_by_key.get(key)
        table = self.reg.game_hooks.get(event, {})
        if aug is not None:
            fn = table.get(key) or table.get(aug.name)
            if fn is not None:
                fn(self, p, aug, aug.desc_nums(), **info)

    def all_passed(self) -> bool:
        return all(p.passed or not p.alive for p in self.players)

    # ------------------------------------------------------------------ rounds
    def round_kind(self) -> str:
        r = self.gd.rounds
        if self.stage == 1:
            return r["stage_1"]["types"].get(self.label(), "pve")
        return r["later_stages"]["types_by_round"].get(str(self.round), "pvp")

    def _begin_round(self) -> None:
        self.kind = self.round_kind()
        if self.kind == "carousel" and not self.rules.carousel:
            self._advance()
            return
        first = self.stage == 1 and self.round == 1
        eco = self.gd.economy
        for p in self.alive:
            p.passed = False
            p.actions_left = self.rules.actions_per_round
            p.progress["rerolled_round"] = 0
            if not first:
                income = {"base": self._base_gold(), "interest": self._interest(p), "streak": self._streak_gold(p), "bonus": p.mod("income")}
                self.hooks("income", p, income=income)
                self.give_gold(p, sum(income.values()))
                p.stats["interest"] = p.stats.get("interest", 0.0) + income["interest"]
                p.progress["interest_round"] = income["interest"]
                self.give_xp(p, eco.get("passive_xp_per_round", 2) + p.mod("passive_xp"))
            p.free_rerolls += int(p.mod("free_rerolls_per_round"))
            if not first and p.timers:
                self._tick_timers(p, pvp=False)
            if self.kind != "carousel":
                self.roll_shop(p)
        if self.kind == "carousel":
            self._open_carousel()
        if self.rules.augments and self.label() in self.gd.rounds.get("augment_rounds", ()):
            index = list(self.gd.rounds["augment_rounds"]).index(self.label())
            for p in self.alive:
                self._offer_augments(p, self.augment_tiers[min(index, len(self.augment_tiers) - 1)])
        if self.rules.trait_rewards:
            for p in self.alive:
                self.meta.round_start(p)
        for p in self.alive:
            self.hooks("round_start", p, stage=self.stage, round=self.round, kind=self.kind)

    def _base_gold(self) -> float:
        table = self.gd.economy["round_income"]["base_gold_by_round"]
        return table.get(self.label(), table["default"])

    def _interest(self, p: Player) -> float:
        i = self.gd.economy["interest"]
        cap = i["cap"] + p.mod("interest_cap")
        return min(cap, int(p.gold // i["gold_per_step"]) * i["interest_per_step"])

    def _streak_gold(self, p: Player) -> float:
        table = self.gd.economy["streak_rewards"]["gold_by_streak"]
        n = abs(p.streak)
        return table.get(str(n), table.get("6+", 0) if n >= 6 else 0)

    def _offer_augments(self, p: Player, tier: str) -> None:
        order = ("silver", "gold", "prismatic")
        shift = int(p.mods.pop("augment_tier_shift", 0))  # e.g. -1: "你的下一个强化符文阶位降低一级"
        if shift and tier in order:
            tier = order[max(0, min(2, order.index(tier) + shift))]
        owned = {self.gd.augment_by_key[k].name for k in p.augments if k in self.gd.augment_by_key}
        pool = [a for a in self.gd.augments if a.tier == tier and a.name not in owned]
        if self.rules.only_implemented_augments:
            done = [a for a in pool if self.augment_implemented(a)]
            pool = done or pool
        self.rng.shuffle(pool)
        self.offer(p, "augment", [a.key for a in pool[: self.rules.augment_choices]])

    def augment_implemented(self, aug) -> bool:
        reg = self.reg
        if aug.key in reg.augments or aug.name in reg.augments:
            return True
        if aug.key in reg.no_effect["augment"] or aug.name in reg.no_effect["augment"]:
            return True
        return any(aug.key in t or aug.name in t for t in reg.game_hooks.values())

    def _advance(self) -> None:
        last = 4 if self.stage == 1 else int(self.gd.rounds["later_stages"]["rounds_per_stage"])
        if self.round >= last:
            self.stage += 1
            self.round = 1
        else:
            self.round += 1
        if self.stage > self.rules.max_stage:
            self._finish()
            return
        self._begin_round()

    def resolve_round(self) -> None:
        """Play the round out once every player has passed, then open the next planning phase."""
        if self.done:
            return
        record = RoundRecord(self.stage, self.round, self.kind)
        before = [(p, p.hp, p.gold, p.level) for p in self.alive]
        if self.kind == "pvp":
            self._pvp(record)
        elif self.kind == "pve":
            self._pve(record)
        else:
            self._close_carousel(record)
        for p, hp, gold, level in before:
            p.memory.close_round(self.stage, self.round, self.kind, hp, p.hp, gold, level)
        if self.rules.log_boards:
            self.log.append(record)
        self._eliminate()
        if not self.done:
            self._advance()

    # ------------------------------------------------------------------ carousel and loot
    def _open_carousel(self) -> None:
        data = self.gd.carousel.get("by_stage", {}).get(str(self.stage))
        options: list[tuple[str, str]] = []
        if data is None:
            for _ in range(self.rules.first_carousel_size):
                options.append((self.rng.choice(self.available(None, 1)), self.rng.choice(BASIC_COMPONENTS)))
        else:
            size = int(pick_weighted(self.rng, data["size_odds"])["champions"])
            champs = pick_weighted(self.rng, data["champion_arrangements"])["contents"][:size]
            items = pick_weighted(self.rng, data["item_arrangements"])["contents"]
            for i, c in enumerate(champs):
                cost = int(c.split()[1][0])
                keys = self.available(None, cost) or self.available(None, 1)
                entry = english_to_entries(items[i % len(items)])[0]
                if "item" in entry:
                    item = entry["item"]
                else:
                    kind = next(k for k in ("component", "completed", "radiant", "artifact", "support", "emblem") if k in entry)
                    item = self.rewards.random_item(kind)
                options.append((self.rng.choice(keys), item))
        self.carousel = options
        for p in self.alive:
            p.ctx.pop("_carousel_pick", None)
            self.offer(p, "carousel", options)

    def _close_carousel(self, record: RoundRecord) -> None:
        options = list(self.carousel or [])
        taken: set[int] = set()
        for p in sorted(self.alive, key=lambda q: (q.hp, q.pid)):  # lowest health picks first
            want = int(p.ctx.pop("_carousel_pick", 0))
            p.pending = [c for c in p.pending if c.kind != "carousel"]
            k = next((j % len(options) for j in range(want, want + len(options)) if j % len(options) not in taken), None)
            if k is None:
                continue
            taken.add(k)
            key, item = options[k]
            cat = self.gd.item(item).category if item in self.gd.item_by_name else ""
            if cat == "component" or cat in ITEM_KINDS:
                self.give_unit(p, key, 1, from_pool=True, items=(item,))  # the champion arrives holding it
            else:
                self.give_unit(p, key, 1, from_pool=True)
                self.give_item(p, item)
            p.memory.extra.append(key)
            record.players.append({"pid": p.pid, "picked": key, "item": item})
        self.carousel = None

    def _pve(self, record: RoundRecord) -> None:
        """PvE rounds are won automatically; they pay the stage's loot."""
        stages = self.gd.loot.get("stages", {})
        table = stages.get(str(self.stage)) or (stages.get("6+") if self.stage >= 6 else None)
        if table and self.stage not in self.stage_loot:
            if "loot" in table:
                row = pick_weighted(self.rng, table["loot"])
                drops = [{"item": d["item"], "count": 1} for d in row["drops"] for _ in range(int(d.get("count", 1)))]
            else:  # stage 5 and later: the monster drops everything on its list as it loses health
                drops = [{"item": d["drop"], "count": 1} for d in table.get("drops_at_monster_health_pct", ())]
            self.stage_loot[self.stage] = drops
        drops = self.stage_loot.get(self.stage, [])
        if self.stage == 1:
            share = [d for i, d in enumerate(drops) if i % 3 == (self.round - 2) % 3]
        else:
            share = drops
        for p in self.alive:
            self.rewards.from_english(p, share)
            record.players.append({"pid": p.pid, "loot": [d["item"] for d in share]})

    # ------------------------------------------------------------------ fights
    def auto_fill(self, p: Player) -> None:
        cap = self.board_cap(p)
        while self.board_size(p) < cap:
            bench = p.bench()
            if not bench:
                return
            i, u = max(bench, key=lambda x: (x[1].star, self.cost[x[1].key], -x[0]))
            if self.gd.champion(u.key).name == "纳什男爵" and self.board_size(p) + 2 > cap:
                return
            cdef = self.gd.champion(u.key)
            rows = (0, 1) if cdef.attack_range <= 1 else (3, 2)
            spot = next((r * 7 + c for r in rows for c in (3, 2, 4, 1, 5, 0, 6) if p.slots[r * 7 + c] is None), None)
            if spot is None:
                spot = next((h for h in range(BOARD) if p.slots[h] is None), None)
            if spot is None:
                return
            p.slots[spot], p.slots[i] = u, None

    def team_spec(self, p: Player, pvp: bool = True, opponent: Player | None = None) -> TeamSpec:
        units = []
        for hex_, u in p.board():
            items = list(u.items)
            if u.flags.get("唱片合约"):
                items.append("蒙多医生的唱片合约")
            units.append(UnitSpec(u.key, u.star, tuple(items), hex_, dict(u.perm), self.extra_traits(u, p), dict(u.flags), u.uid))
        ctx = dict(p.ctx)
        preset = ctx.get("混音预设")
        if preset and preset != "even":
            ctx["混音"] = {preset: 10, "hp" if preset != "hp" else "ad": 10}
        team = TeamSpec(units, tuple(p.augments), p.level, self.stage, int(p.gold), int(p.hp), ctx)
        self.hooks("combat_start", p, team=team, pvp=pvp, opponent=opponent)
        return team

    def _simulate(self, t0: TeamSpec, t1: TeamSpec, seed: int) -> CombatResult:
        if self.fight is not None:
            return self.fight(self, t0, t1, seed)
        return Combat(self.gd, t0, t1, seed=seed, cfg=self.sim_cfg, registry=self.reg).run()

    def _pairs(self) -> list[tuple[Player, Player, bool]]:
        alive = self.alive
        self.rng.shuffle(alive)
        if len(alive) > 3:  # avoid an immediate rematch where a different order allows it
            for _ in range(8):
                if all(alive[i + 1].pid not in alive[i].opponents[-1:] for i in range(0, len(alive) - 1, 2)):
                    break
                self.rng.shuffle(alive)
        pairs = [(alive[i], alive[i + 1], False) for i in range(0, len(alive) - 1, 2)]
        if len(alive) % 2:
            odd = alive[-1]
            others = [q for q in alive if q is not odd]
            if others:
                pairs.append((odd, self.rng.choice(others), True))  # the second player is only mirrored
        return pairs

    def stage_damage(self) -> float:
        table = self.gd.combat["player_damage"]["stage_base"]
        return float(table.get(str(self.stage), table[max(table, key=int)] if self.stage > 8 else 0))

    def _pvp(self, record: RoundRecord) -> None:
        if self.rules.auto_fill:
            for p in self.alive:
                self.auto_fill(p)
        if self.rules.unlocks:
            for p in self.alive:
                self.unlock.at_combat_start(p)
        if self.rules.trait_rewards:
            for p in self.alive:
                self.meta.combat_start(p)
        per_unit = self.gd.combat["player_damage"].get("per_surviving_enemy_unit", 1)
        base = self.stage_damage()
        for a, b, ghost in self._pairs():
            ta, tb = self.team_spec(a, opponent=b), self.team_spec(b, opponent=a)
            self.fights += 1
            res = self._simulate(ta, tb, self.rng.getrandbits(32))
            sides = ((a, 0, b), (b, 1, a)) if not ghost else ((a, 0, b),)
            for p, side, other in sides:
                won, lost = res.winner == side, res.winner == 1 - side
                taken = 0.0
                if not won:
                    stage_part = base if (not ghost or self.rules.ghost_base_damage) else 0.0
                    taken = stage_part + per_unit * res.units_left[1 - side] + other.mod("player_damage") - p.mod("damage_reduction")
                    taken = max(0.0, taken)
                    p.hp -= taken
                    if not ghost or p is b:
                        other.stats["player_damage"] = other.stats.get("player_damage", 0.0) + taken
                        other.progress["player_damage_round"] = taken
                if won:
                    p.streak = p.streak + 1 if p.streak > 0 else 1
                    self.give_gold(p, self.gd.economy["round_income"].get("pvp_win_bonus", 1))
                    p.stats["wins"] = p.stats.get("wins", 0) + 1
                elif lost:
                    p.streak = p.streak - 1 if p.streak < 0 else -1
                    p.stats["losses"] = p.stats.get("losses", 0) + 1
                else:
                    p.streak = 0
                p.opponents.append(other.pid)
                p.memory.outcome = ("win" if won else "loss" if lost else "draw", other.pid)
                self._apply_fight(p, side, res)
                if self.rules.trait_rewards:
                    self.meta.combat_end(p, side, res, won, lost)
                if self.rules.unlocks:
                    self.unlock.after_combat(p, side, res, won, lost)
                self.hooks("combat_end", p, won=won, lost=lost, pvp=True, result=res, side=side, opponent=other)
                if p.timers:
                    self._tick_timers(p, pvp=True)
                if self.rules.log_boards:
                    record.players.append(self._snapshot(p, side, res, other, won, lost, taken, ta if side == 0 else tb, ghost))

    def _apply_fight(self, p: Player, side: int, res: CombatResult) -> None:
        """Carry over what effects produced during the fight."""
        r = res.rewards[side]
        if not r:
            return
        if r.get("gold"):
            self.give_gold(p, r["gold"])
        if r.get("xp"):
            self.give_xp(p, r["xp"])
        if r.get("player_heal"):
            self.heal_player(p, r["player_heal"])
        for name in r.get("items", ()):
            self.give_item(p, name)
        for key, star in r.get("units", ()):
            self.give_unit(p, key, star)
        by_uid = {u.uid: u for _i, u in p.units()}
        for uid, stat, amount in r.get("perm", ()):
            u = by_uid.get(uid)
            if u is not None:
                u.perm[stat] = u.perm.get(stat, 0.0) + amount
        for uid, key, delta in r.get("flags", ()):
            u = by_uid.get(uid)
            if u is not None:
                u.flags[key] = u.flags.get(key, 0.0) + delta
        for key, delta in r.get("ctx", {}).items():
            p.ctx[key] = p.ctx.get(key, 0) + delta

    def _snapshot(self, p, side, res, other, won, lost, taken, team: TeamSpec, ghost: bool) -> dict:
        stats = [s for s in res.unit_stats if s["team"] == side and not s["summoned"]]
        return {
            "pid": p.pid, "opponent": other.pid, "ghost": ghost, "result": "win" if won else "loss" if lost else "draw",
            "hp": p.hp, "damage_taken": taken, "gold": p.gold, "level": p.level, "streak": p.streak,
            "duration": res.duration, "units_left": res.units_left[side], "hp_left": res.hp_left[side],
            "traits": {k: v for k, v in self.traits(p).items()},
            "augments": list(p.augments),
            "board": [
                {"key": u.champ, "star": u.star, "items": list(u.items), "hex": u.hex,
                 "damage": s["damage"] if s else 0.0, "taken": s["taken"] if s else 0.0}
                for u, s in zip(team.units, stats + [None] * len(team.units))
            ],
        }  # fmt: skip

    # ------------------------------------------------------------------ elimination and end
    def _eliminate(self) -> None:
        dead = sorted((p for p in self.alive if p.hp <= 0), key=lambda q: (q.hp, self.rng.random()))
        for p in dead:
            p.alive = False
            p.passed = True
            p.placement = len(self.alive) + 1
            self.out.append(p.pid)
            for _i, u in p.units():
                self.pool.give(u.key, COPIES[u.star - 1])
            for key in p.shop:
                if key is not None:
                    self.pool.give(key)
            p.shop = [None] * SHOP_SLOTS
            p.pending = []
        if len(self.alive) <= 1:
            self._finish()

    def _finish(self) -> None:
        rest = sorted(self.alive, key=lambda q: (-q.hp, self.rng.random()))
        for rank, p in enumerate(rest, start=1):
            p.placement = rank
            p.passed = True
        self.done = True

    def placements(self) -> list[int]:
        return [p.placement for p in self.players]

    # ------------------------------------------------------------------ copying
    def clone(self) -> Game:
        """An independent copy that continues identically (same random stream)."""
        g = Game.__new__(Game)
        g.__dict__.update(self.__dict__)
        g.rng = random.Random()
        g.rng.setstate(self.rng.getstate())
        g.pool = self.pool.copy()
        g.players = [p.copy() for p in self.players]
        g.out = list(self.out)
        g.log = list(self.log)
        g.carousel = list(self.carousel) if self.carousel is not None else None
        g.stage_loot = {k: list(v) for k, v in self.stage_loot.items()}
        g.rewards = Rewards(g)
        g.meta = type(self.meta)(g)
        g.unlock = type(self.unlock)(g)
        for p in g.players:  # carousel offers share one option list
            for c in p.pending:
                if c.kind == "carousel" and g.carousel is not None:
                    c.options = g.carousel
        return g
