"""Typed view of the JCC dataset (``related/jcc_19_2_partial.json``).

The JSON keeps its provenance fields; this module keeps only what the simulator, the game loop
and the tokenizer need, and gives every entity a stable integer index.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from jccgym.data.formula import SkillVar, Stars, check_against_description, compile_skill_vars
from jccgym.data.text import names_in, nums, parse_stats

ITEM_CATEGORY = {
    "基础装备": "component",
    "成型装备": "completed",
    "光明武器": "radiant",
    "神器装备": "artifact",
    "辅助装备": "support",
    "转职纹章": "emblem",
    "特殊装备": "special",
    "消耗品/其他": "consumable",
}
ROLES = ("tank", "fighter", "assassin", "marksman", "caster", "specialist")
RADIANT_PREFIX = "光明版"
DUMMY_KEY = "召唤:训练假人"


@dataclass(frozen=True)
class ChampionDef:
    idx: int
    key: str  # unique: the name, or "name(variant)" for units with two versions
    name: str
    variant: str | None
    cost: int
    traits: tuple[str, ...]
    role: str
    damage_type: str
    hp: Stars
    ad: Stars
    attack_speed: float
    armor: float
    mr: float
    attack_range: int
    mana_start: float
    mana_max: float
    crit: float
    sell: tuple[int, int, int, int]
    unlockable: bool
    unlock: dict | None
    skill_name: str
    skill_desc: str
    vars: dict[str, SkillVar] = field(compare=False)
    special: bool = False  # summons and other units that never appear in the shop
    as_by_star: Stars = (0.0, 0.0, 0.0, 0.0)  # base attack speed per star (a few units change with stars)
    # The official text as printed for each star level. Constants such as the number of missiles
    # can differ between stars; ``desc_nums(star)`` reads them from the right text.
    desc_by_star: tuple[str, ...] = field(default=(), compare=False)
    _nums: dict = field(default_factory=dict, compare=False, repr=False)

    def desc_nums(self, star: int = 1) -> tuple[float, ...]:
        """Numbers of the skill description as printed for a unit of that star level.

        Falls back to the 1-star numbers if that star's text has a different number of values
        (so that an index always means the same thing).
        """
        cached = self._nums.get(star)
        if cached is not None:
            return cached
        base = nums(self.skill_desc)
        out = base
        if star > 1 and len(self.desc_by_star) >= star and self.desc_by_star[star - 1]:
            other = nums(self.desc_by_star[star - 1])
            if len(other) == len(base):
                out = other
        self._nums[star] = out
        return out


@dataclass(frozen=True)
class ItemDef:
    idx: int
    name: str
    category: str
    stats: dict[str, float] = field(compare=False)
    desc: str = ""
    grants_trait: str | None = None
    recipe: tuple[str, str] | None = None
    base_item: str | None = None  # for a radiant item: the completed item it upgrades
    unique: bool = False
    slots: int = 1  # item slots it takes on its carrier (秘法手套: all three)

    def desc_nums(self) -> tuple[float, ...]:
        return nums(self.desc)


@dataclass(frozen=True)
class TraitDef:
    idx: int
    name: str
    kind: str  # "origin" or "class"
    members: tuple[str, ...]  # champion keys
    breakpoints: tuple[int, ...]
    effects: tuple[str, ...]  # effect text per breakpoint
    desc: str
    unique: bool  # a one-unit trait

    def tier(self, count: int) -> int:
        """Index of the highest breakpoint reached, or -1 when the trait is inactive."""
        tier = -1
        for i, need in enumerate(self.breakpoints):
            if count >= need:
                tier = i
        return tier

    def tier_nums(self, tier: int) -> tuple[float, ...]:
        return nums(self.effects[tier])


@dataclass(frozen=True)
class AugmentDef:
    idx: int
    key: str  # official id; names repeat across tiers and variants
    name: str
    tier: str  # silver / gold / prismatic
    desc: str

    def desc_nums(self) -> tuple[float, ...]:
        return nums(self.desc)


@dataclass
class GameData:
    patch: str
    champions: list[ChampionDef]
    items: list[ItemDef]
    traits: list[TraitDef]
    augments: list[AugmentDef]
    recipes: dict[frozenset[str], str]
    components: tuple[str, ...]
    shop: dict
    economy: dict
    combat: dict
    rounds: dict
    carousel: dict
    loot: dict
    collab: dict
    formula_notes: dict[str, list[str]]
    tables: dict = field(default_factory=dict)  # trait reward tables and other fallbacks (configs/game/tables.yaml)
    champion_by_key: dict[str, ChampionDef] = field(default_factory=dict)
    item_by_name: dict[str, ItemDef] = field(default_factory=dict)
    trait_by_name: dict[str, TraitDef] = field(default_factory=dict)
    augment_by_key: dict[str, AugmentDef] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.champion_by_key = {c.key: c for c in self.champions}
        self.item_by_name = {i.name: i for i in self.items}
        self.trait_by_name = {t.name: t for t in self.traits}
        self.augment_by_key = {a.key: a for a in self.augments}

    # -- lookups -------------------------------------------------------------------------
    def champion(self, key: str) -> ChampionDef:
        return self.champion_by_key[key]

    def item(self, name: str) -> ItemDef:
        return self.item_by_name[name]

    def trait(self, name: str) -> TraitDef:
        return self.trait_by_name[name]

    def augments_named(self, name: str) -> list[AugmentDef]:
        return [a for a in self.augments if a.name == name]

    @property
    def roster(self) -> list[ChampionDef]:
        """Units that can be bought: everything except summons."""
        return [c for c in self.champions if not c.special]

    def roster_by_cost(self, cost: int) -> list[ChampionDef]:
        return [c for c in self.champions if not c.special and c.cost == cost]

    def items_of(self, category: str) -> list[ItemDef]:
        return [i for i in self.items if i.category == category]

    def slots_used(self, items) -> int:
        return sum(self.item_by_name[i].slots for i in items)

    def can_hold(self, items, max_slots: int = 3) -> bool:
        """Whether one unit may carry these items together (slots, and unique items only once)."""
        if self.slots_used(items) > max_slots:
            return False
        return all(not self.item_by_name[i].unique or list(items).count(i) == 1 for i in set(items))

    def craft(self, a: str, b: str) -> str | None:
        """Result of combining two components, or None if the pair makes nothing."""
        return self.recipes.get(frozenset((a, b)) if a != b else frozenset((a,)))

    # -- rules ---------------------------------------------------------------------------
    def shop_odds(self, level: int) -> list[float]:
        table = self.shop["odds_by_level"]
        level = max(1, min(level, max(int(k) for k in table)))
        return [x / 100.0 for x in table[str(level)]]

    def pool_size(self, cost: int) -> int:
        return int(self.shop["pool_size_by_cost"][str(cost)])

    def xp_to_next(self, level: int) -> int | None:
        """XP needed to go from ``level`` to ``level + 1``; None at the cap."""
        return self.economy["xp_by_level"].get(str(level + 1))


def _stars(values, fallback: float) -> Stars:
    vals = [float(v) for v in (values or [fallback] * 4)]
    while len(vals) < 4:
        vals.append(vals[-1])
    return (vals[0], vals[1], vals[2], vals[3])


def _champion(idx: int, raw: dict, key: str, special: bool, star_texts: dict | None = None) -> tuple[ChampionDef, list[str]]:
    base = raw["base_stats"]
    stars = raw.get("star_stats") or {}
    texts = (star_texts or {}).get(str(raw.get("official_id"))[1:], {}) if raw.get("official_id") else {}
    role = raw.get("role") or {}
    if special:
        variables, notes = {}, []
        vals = nums(raw.get("skill_description"))
        if vals:
            variables = {"伤害": SkillVar(label="伤害", ap=(vals[0],) * 4)}
    else:
        variables, notes = compile_skill_vars(raw)
        missing = check_against_description(raw, variables)
        if missing:
            notes.append("1-star values not found in the description: " + ", ".join(missing))
    sell = tuple(int(x) for x in (stars.get("sell_price") or [0, 0, 0, 0]))
    champ = ChampionDef(
        idx=idx,
        key=key,
        name=raw["name"],
        variant=raw.get("variant"),
        cost=int(raw.get("cost") or 0),
        traits=tuple(raw.get("traits") or ()),
        role=role.get("class") or "fighter",
        damage_type=role.get("damage_type") or "physical",
        hp=_stars(stars.get("hp"), base["hp"]),
        ad=_stars(stars.get("ad"), base["ad"]),
        attack_speed=float(base["as"]),
        armor=float(base["armor"]),
        mr=float(base["mr"]),
        attack_range=int(base["range"]),
        mana_start=float(base["mana"]["initial"]),
        mana_max=float(base["mana"]["max"]),
        crit=float(base.get("crit_chance", 0.25)),
        sell=sell,  # type: ignore[arg-type]
        unlockable=bool(raw.get("unlockable")),
        unlock=None,
        skill_name=raw.get("skill_name") or "",
        skill_desc=raw.get("skill_description") or "",
        vars=variables,
        special=special,
        as_by_star=_stars(stars.get("as"), base["as"]),
        desc_by_star=tuple(texts.get(s, "") for s in (1, 2, 3, 4)),
    )
    if texts:
        n1 = len(nums(champ.skill_desc))
        odd = [s for s in (2, 3, 4) if texts.get(s) and len(nums(texts[s])) != n1]
        if odd:
            notes.append(f"the description for star level(s) {odd} has a different number of values; 1-star constants are used there")
    return champ, notes


def champion_key(name: str, variant: str | None) -> str:
    return name if not variant else f"{name}({variant})"


def load_star_texts(chess_json: str | Path) -> dict[str, dict[int, str]]:
    """Per-star skill texts from the official champion file: id without its star digit -> star -> text."""
    path = Path(chess_json)
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh).get("data", [])
    rows = data if isinstance(data, list) else list(data.values())
    out: dict[str, dict[int, str]] = {}
    for r in rows:
        rid = str(r.get("id") or "")
        if len(rid) >= 2 and rid[0] in "1234" and r.get("skillDesc"):
            out.setdefault(rid[1:], {})[int(rid[0])] = _clean_desc(r["skillDesc"])
    return out


def _clean_desc(text: str) -> str:
    import re

    text = re.sub(r"<br\s*/?>", "\n", text)
    return re.sub(r"<[^>]+>", "", text).strip()


def build_game_data(raw: dict, star_texts: dict | None = None) -> GameData:
    champions: list[ChampionDef] = []
    notes: dict[str, list[str]] = {}
    unlocks = {champion_key(u["champion"], u.get("variant")): u for u in raw.get("unlock_conditions", [])}
    for c in raw["champions"]:
        key = champion_key(c["name"], c.get("variant"))
        champ, champ_notes = _champion(len(champions), c, key, False, star_texts)
        if key in unlocks:
            champ = ChampionDef(**{**champ.__dict__, "unlock": unlocks[key]})
        champions.append(champ)
        if champ_notes:
            notes[key] = champ_notes
    seen: dict[str, int] = {}
    for s in raw.get("special_units", []):
        n = seen.get(s["name"], 0)
        seen[s["name"]] = n + 1
        key = f"召唤:{s['name']}" + (f"#{n + 1}" if n else "")
        champ, _ = _champion(len(champions), s, key, True, star_texts)
        champions.append(champ)
    if not any(c.key == DUMMY_KEY for c in champions):
        # 训练假人 (augments): the data has no entry for it. It cannot act; whoever spawns it sets its health.
        dummy = {"name": "训练假人", "base_stats": {"hp": 1, "ad": 0, "as": 0.5, "armor": 0, "mr": 0, "range": 1, "mana": {"initial": 0, "max": 0}}}
        champions.append(_champion(len(champions), dummy, DUMMY_KEY, True, None)[0])
    assert len({c.key for c in champions}) == len(champions), "champion keys must be unique"

    recipe_of: dict[str, tuple[str, str]] = {}
    recipes: dict[frozenset[str], str] = {}
    for pair, entry in raw["item_recipes"]["table"].items():
        a, b = (p.strip() for p in pair.split("+"))
        recipes[frozenset((a, b))] = entry["result"]
        recipe_of[entry["result"]] = (a, b)

    items: list[ItemDef] = []
    names = {i["name"] for i in raw["items"]}
    for i in raw["items"]:
        name = i["name"]
        category = ITEM_CATEGORY[i["category"]]
        desc = i.get("description") or ""
        grants = i.get("grants_trait")
        if category == "emblem" and not grants:
            found = [n for n in names_in(desc) if n]
            grants = found[0] if found else None
        base = name[len(RADIANT_PREFIX) :] if name.startswith(RADIANT_PREFIX) and name[len(RADIANT_PREFIX) :] in names else None
        items.append(
            ItemDef(
                idx=len(items),
                name=name,
                category=category,
                stats=parse_stats(i.get("stats")),
                desc=desc,
                grants_trait=grants,
                recipe=recipe_of.get(name),
                base_item=base,
                unique="唯一" in desc,
                slots=3 if "3个装备格" in desc else 1,
            )
        )
    assert len({i.name for i in items}) == len(items), "item names must be unique"

    members: dict[str, list[str]] = {}
    for c in champions:
        for t in c.traits:
            members.setdefault(t, []).append(c.key)
    traits: list[TraitDef] = []
    collab: dict = {}
    for t in raw["traits"]:
        tiers = t.get("tier_effects") or []
        own = tuple(members.get(t["name"], ()))
        traits.append(
            TraitDef(
                idx=len(traits),
                name=t["name"],
                kind=t.get("type") or "origin",
                members=own,
                breakpoints=tuple(int(e["count"]) for e in tiers),
                effects=tuple(e.get("effect") or "" for e in tiers),
                desc=t.get("description") or "",
                unique=bool(t.get("unique")) or (len(own) <= 1 and len(tiers) <= 1),
            )
        )
        if t.get("variable_members"):
            collab = t["variable_members"]

    augments: list[AugmentDef] = []
    for a in raw["augments"]:
        key = str(a.get("official_id") or f"x:{a['name']}")
        augments.append(AugmentDef(idx=len(augments), key=key, name=a["name"], tier=a.get("tier") or "gold", desc=a.get("description") or ""))
    assert len({a.key for a in augments}) == len(augments), "augment keys must be unique"

    meta = raw.get("metadata", {})
    return GameData(
        patch=str(meta.get("patch") or meta.get("version") or "19.2d"),
        champions=champions,
        items=items,
        traits=traits,
        augments=augments,
        recipes=recipes,
        components=tuple(raw["item_recipes"]["components"]),
        shop=raw["shop"],
        economy=raw["economy"],
        combat=raw["combat"],
        rounds=raw["rounds"],
        carousel=raw["carousel"],
        loot=raw["loot_tables"],
        collab=collab,
        formula_notes=notes,
    )


@lru_cache(maxsize=4)
def _load(path: str, tables_path: str) -> GameData:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    version = str(raw.get("metadata", {}).get("data_version") or "19.19.4")
    folder = Path(path).parent / "sources"
    chess = folder / f"official_{version}" / "chess.json"
    if not chess.is_file():
        chess = next(iter(sorted(folder.glob("official_*/chess.json"))), chess)
    gd = build_game_data(raw, load_star_texts(chess))
    if tables_path and Path(tables_path).is_file():
        import yaml

        with open(tables_path, encoding="utf-8") as fh:
            gd.tables = yaml.safe_load(fh) or {}
        # further tables next to it (configs/game/tables/*.yaml); a top-level key may be defined once
        for extra in sorted(Path(tables_path).with_suffix("").glob("*.yaml")):
            with open(extra, encoding="utf-8") as fh:
                more = yaml.safe_load(fh) or {}
            clash = set(more) & set(gd.tables)
            if clash:
                raise KeyError(f"{extra.name}: table(s) defined twice: {sorted(clash)}")
            gd.tables.update(more)
    return gd


def load_game_data(path: str | Path | None = None, tables: str | Path | None = None) -> GameData:
    """Load and cache the dataset plus the fallback tables.

    Defaults: ``related/jcc_19_2_partial.json`` and ``configs/game/tables.yaml`` in the repository.
    """
    from jccgym.runtime import repo_root

    root = repo_root()
    path = root / "related" / "jcc_19_2_partial.json" if path is None else Path(path)
    tables = root / "configs" / "game" / "tables.yaml" if tables is None else Path(tables)
    if not path.is_absolute():
        path = root / path
    if not tables.is_absolute():
        tables = root / tables
    return _load(str(path.resolve()), str(tables.resolve()))
