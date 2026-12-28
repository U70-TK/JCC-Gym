"""Turning reward descriptions into things a player receives.

Three vocabularies end up here: the reward entries of ``configs/game/tables.yaml``, the English
names of the loot and carousel tables in the dataset (they were recorded from a TFT reference),
and the names effects pass to ``sim.give_item``.
"""

from __future__ import annotations

import re

COMPONENT_EN = {
    "B.F. Sword": "暴风之剑", "Recurve Bow": "反曲之弓", "Needlessly Large Rod": "无用大棒", "Tear Of The Goddess": "女神之泪",
    "Chain Vest": "锁子甲", "Negatron Cloak": "负极斗篷", "Giant's Belt": "巨人腰带", "Sparring Gloves": "拳套",
    "Spatula": "金铲铲", "Frying Pan": "金锅锅",
}  # fmt: skip
NAMED_EN = {
    "Item Remover": "装备拆卸器", "Reforger": "装备重铸器", "Lesser Champion Duplicator": "次级英雄复制器",
    "Champion Duplicator": "英雄复制器", "Component Anvil": "基础装备锻造器", "Completed Item Anvil": "成装锻造器",
    "Artifact Item Anvil": "神器装备锻造器", "Masterwork Upgrade": "杰作升级", "Tacticians Crown": "金铲铲冠冕",
    "Tactician's Cape": "金锅锅冠冕", "Tacticians Shield": "金锅铲冠冕",
}  # fmt: skip
# Names the augment texts use for items the item list spells differently.
ITEM_ALIASES = {
    "暴风大剑": "暴风之剑", "神器锻造器": "神器装备锻造器", "光明秘法手套": "光明版秘法手套", "窃贼手套": "秘法手套",
    "灭世者的死亡之帽": "班克斯的魔法帽",
}  # fmt: skip
ANVIL = {"component": "基础装备锻造器", "completed": "成装锻造器", "artifact": "神器装备锻造器", "support": "辅助装锻造器"}
BASIC_COMPONENTS = ("暴风之剑", "反曲之弓", "无用大棒", "女神之泪", "锁子甲", "负极斗篷", "巨人腰带", "拳套")


def english_to_entries(name: str, count: int = 1) -> list[dict]:
    """Translate one English loot or carousel name into reward entries."""
    m = re.match(r"Random (\d)-cost", name)
    if m:
        return [{"unit": {"cost": int(m.group(1)), "n": count}}]
    if name == "Gold Coin":
        return [{"gold": count}]
    if name in ("Random Component", "Component"):
        return [{"component": count}]
    if name in COMPONENT_EN:
        return [{"item": COMPONENT_EN[name], "n": count}]
    if name in NAMED_EN:
        return [{"item": NAMED_EN[name], "n": count}]
    if name == "Emblem":
        return [{"emblem": count}]
    if name == "Thief's Gloves":
        return [{"item": "秘法手套", "n": count}]
    if "Radiant" in name:
        return [{"radiant": count}]
    if "Orb" in name:
        return [{"orb": name, "n": count}]
    return [{"completed": count}]  # a named completed item of the reference: any completed item


def pick_weighted(rng, rows, weight_key="odds_pct"):
    total = sum(r[weight_key] for r in rows)
    if total <= 0:
        return rng.choice(rows)
    x = rng.random() * total
    for r in rows:
        x -= r[weight_key]
        if x <= 0:
            return r
    return rows[-1]


class Rewards:
    """Gives reward entries to a player of a :class:`~jccgym.game.game.Game`."""

    def __init__(self, game):
        self.g = game

    def grant(self, p, entries) -> None:
        for e in entries or ():
            self._one(p, e)

    def _one(self, p, e: dict) -> None:
        g, rng = self.g, self.g.rng
        if "gold" in e:
            g.give_gold(p, e["gold"])
        elif "xp" in e:
            g.give_xp(p, e["xp"])
        elif "unit" in e:
            spec = e["unit"]
            if "name" in spec:  # a named champion: {unit: {name: 安妮, n: 2, star: 1}}
                g.give_unit_named(p, spec["name"], int(spec.get("star", 1)), int(spec.get("n", 1)))
            else:
                for _ in range(int(spec.get("n", 1))):
                    g.give_random_unit(p, int(spec["cost"]), star=int(spec.get("star", 1)))
        elif "free_rerolls" in e:
            p.free_rerolls += int(e["free_rerolls"])
        elif "item" in e:
            for _ in range(int(e.get("n", 1))):
                g.give_item(p, e["item"])
        elif "anvil" in e:
            for _ in range(int(e.get("n", 1))):
                g.give_item(p, ANVIL[e["anvil"]])
        elif "orb" in e:
            orbs = g.gd.loot.get("orbs", {})
            for _ in range(int(e.get("n", 1))):
                orb = orbs.get(e["orb"])
                if orb:
                    row = pick_weighted(rng, orb["contents"])
                    for c in row["contents"]:
                        self.grant(p, english_to_entries(c["item"], int(c.get("count", 1))))
        elif "any" in e:
            total = sum(w for w, _ in e["any"])
            x = rng.random() * total
            for w, entries in e["any"]:
                x -= w
                if x <= 0:
                    self.grant(p, entries)
                    return
            self.grant(p, e["any"][-1][1])
        else:
            for kind in ("component", "completed", "radiant", "artifact", "support", "emblem"):
                if kind in e:
                    for _ in range(int(e[kind])):
                        g.give_item(p, self.random_item(kind))
                    return
            raise KeyError(f"unknown reward entry {e!r}")

    def random_item(self, kind: str) -> str:
        g = self.g
        if kind == "component":
            return g.rng.choice(BASIC_COMPONENTS)
        pool = g.item_pool(kind)
        return g.rng.choice(pool)

    def from_english(self, p, drops: list[dict]) -> None:
        for d in drops:
            self.grant(p, english_to_entries(d["item"], int(d.get("count", 1))))
