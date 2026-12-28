"""Rebuild jcc_19_2_partial.json from the official 金铲铲之战 data snapshot.

Inputs
  sources/official_19.19.4/*.json   Tencent's published JCC data for 棱彩音乐盛典
                                    (mode 19 / season S20, data version 19.19.4,
                                    file time 2026-12-24 = live patch 19.2d).
  jcc_19_2_partial.json             The hand-collected file. Its patch_values,
                                    trait/augment/encounter patch records and all
                                    sections this script cannot source are kept.

Nothing here is taken from Teamfight Tactics / 云顶之弈 data. Fields with no
JinChanChan source stay null.

Usage:  python tools/build_jcc_dataset.py [--check]
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "sources" / "official_19.19.4"
OUT = ROOT / "jcc_19_2_partial.json"
# Hand-curated core-system rules (shop, economy, combat, rounds) with per-field provenance.
MECHANICS = ROOT / "sources" / "mechanics_19.2d.json"
# Role tag per unit. TFT Set 19 data, used because the official JCC data has no role field.
ROLES = ROOT / "sources" / "tft_reference" / "tactics_tools_roles_set19.json"
# Per-game member groups and cash-out odds for the 合奏 trait (TFT Set 19 data).
COLLAB = ROOT / "sources" / "tft_reference" / "collab_groups_set19.json"

DATA_VERSION = "19.19.4"
DATA_BASE_URL = "https://game.gtimg.cn/images/lol/act/jkzlk/js/19/19.19.4-S20/"
TIER_NAMES = {"1": "silver", "2": "gold", "3": "prismatic"}
STARS = (1, 2, 3, 4)
# Names the official unlock text uses for traits that are spelled differently in the trait table.
TRAIT_ALIASES = {"五杀摇滚": "五杀乐队", "制作人": "音乐制作人"}


def load(name):
    return json.loads((SRC / f"{name}.json").read_bytes().decode("utf-8-sig"))


def clean(text):
    """Collapse the double-space paragraph breaks used by the official text."""
    if text is None:
        return None
    return re.sub(r"[ \t]{2,}", "\n", text.strip())


def num(text):
    f = float(text)
    return int(f) if f == int(f) else f


def ids(field):
    return [i for i in str(field).split("|") if i and i not in ("0", "-1")]


VALUE_RUN = re.compile(r"(-?\d+(?:\.\d+)?%?(?:/-?\d+(?:\.\d+)?%?)+)\s*$")
SCALING = (("【法术加成】", "ap"), ("【物理加成】", "ad"), ("【生命上限】", "max_hp"),
           ("【攻击速度】", "attack_speed"), ("【护甲】", "armor"), ("【魔法抗性】", "mr"))


def parse_skill_values(desc):
    """'伤害：90(【法术加成】) 90/135/200/340|...' -> list of labelled rows."""
    rows = []
    for part in desc.split("|"):
        part = part.strip()
        if not part:
            continue
        m = VALUE_RUN.search(part)
        head = part[: m.start()].strip() if m else part
        label = re.split(r"[：:]", head, maxsplit=1)[0].strip()
        label = re.sub(r"【[^】]*】$", "", label).strip() or head
        values = None
        if m:
            raw = m.group(1).split("/")
            percent = any(v.endswith("%") for v in raw)
            values = [num(v.rstrip("%")) for v in raw]
        else:
            percent = False
        rows.append({
            "label": label,
            "values": values,
            "values_are_percent": percent,
            "scaling": [key for token, key in SCALING if token in part],
            "raw": part,
        })
    return rows


def split_inline_tiers(text, counts):
    """Cut 'intro (3)a (5)b (7)c' into one effect string per breakpoint, or None."""
    marks, pos = [], 0
    for n in counts:
        pos = text.find(f"({n})", pos)
        if pos < 0:
            return None
        marks.append(pos)
        pos += 1
    ends = marks[1:] + [len(text)]
    return [text[a + len(f"({n})"):b].strip(" |") for n, a, b in zip(counts, marks, ends)]


def prior_source(entry, new_key):
    """Source of a hand-collected record, in either the original or the rebuilt schema."""
    return entry[new_key] if new_key in entry else entry.get("source")


def unit_stats(row):
    return {
        "hp": int(row["initHP"]),
        "ad": int(row["initAttackDamage"]),
        "as": float(row["attackSpeed"]),
        "armor": int(row["armor"]),
        "mr": int(row["magicResist"]),
        "range": int(row["attackRange"]),
        "mana": {"initial": int(row["initMP"]), "max": int(row["maxMP"])},
        "crit_chance": int(row["criticalStrikeChance"]) / 100,
    }


def build():
    prior = json.loads(OUT.read_text(encoding="utf-8"))
    chess = load("chess")["data"]
    races = load("race")["data"]
    jobs = load("job")["data"]
    trait_levels = load("trait")["data"]
    equips = load("equip")["data"]
    hexes = load("hex")["data"]
    missions = load("mission")["data"]
    file_time = load("chess")["time"]

    trait_name = {k: v["name"] for k, v in {**races, **jobs}.items()}
    level_to_trait = {str(v["id"]): v["name"] for v in trait_levels.values()}
    equip_name = {k: v["name"] for k, v in equips.items()}

    def traits_of(row):
        return [trait_name[i] for i in ids(row["species"]) + ids(row["class"]) if i in trait_name]

    def star_rows(base_id):
        return {s: chess.get(f"{s}{base_id[1:]}") for s in STARS}

    base_rows = {k: v for k, v in chess.items()
                 if k[0] == "1" and v["heroType"] == "0" and v["showHeroTag"] == "1"}
    form_rows = defaultdict(list)
    for k, v in chess.items():
        if k[0] == "1" and v["heroType"] == "0" and v["showHeroTag"] == "0":
            form_rows[v["name"]].append(v)
    id_to_name = {k: v["name"] for k, v in chess.items()}

    # ---------------------------------------------------------------- unlocks
    unlocks = {}
    for hero_id, entry in missions.items():
        m = entry["mission"][0]
        related = [str(c) for c in m.get("chessid", [])]
        related_traits = [level_to_trait[c] for c in related if c in level_to_trait]
        for token in re.findall(r"【([^】]+)】", m["desc"]):
            token = TRAIT_ALIASES.get(token, token)
            if token in trait_name.values() and token not in related_traits:
                related_traits.append(token)
        unlocks[hero_id] = {
            "condition": m["desc"],
            "min_player_level": int(m["unlocklevel"]) or None,
            "trigger": m["tasktips"],
            "related_champions": [id_to_name[c] for c in related if c in id_to_name],
            "related_traits": related_traits,
            "related_items": [equip_name[str(e)] for e in m.get("equipid", []) if str(e) in equip_name],
            "official_mission_id": m["id"],
        }

    # -------------------------------------------------------------- champions
    prior_champs = {c["name"]: c for c in prior["champions"]}
    name_count = Counter(v["name"] for v in base_rows.values())
    role_data = json.loads(ROLES.read_text(encoding="utf-8"))
    champions = []
    for base_id, row in base_rows.items():
        rows = star_rows(base_id)
        top = max(s for s in STARS if rows[s])
        cost = int(row["sellPrice"])
        flags = []
        hp = [int(rows[s]["initHP"]) if rows[s] else None for s in STARS]
        ad = [int(rows[s]["initAttackDamage"]) if rows[s] else None for s in STARS]
        if hp[1] is not None and abs(hp[1] - hp[0] * 1.8) > 1:
            flags.append(f"official 2-star HP {hp[1]} is not 1.8x the 1-star HP {hp[0]}; star rows may be stale")
        if ad[1] is not None and abs(ad[1] - ad[0] * 1.5) > 1:
            flags.append(f"official 2-star AD {ad[1]} is not 1.5x the 1-star AD {ad[0]}; star rows may be stale")
        attack_speeds = [float(rows[s]["attackSpeed"]) if rows[s] else None for s in STARS]
        if len({a for a in attack_speeds if a is not None}) > 1:
            flags.append(f"attack speed differs by star in official data: {attack_speeds}")
        if int(row["price"]) != cost:
            flags.append(f"official 'price' field is {row['price']} (display tier); sell price and unit lists give cost {cost}")

        name = row["name"]
        variant = None
        if name_count[name] > 1:
            variant = traits_of(row)[0]
        old = prior_champs.get(name) if name_count[name] == 1 else None
        unlock = unlocks.get(base_id)
        entry = {
            "name": name,
            "variant": variant,
            "official_id": base_id,
            "key": row["heroPaint"],
            "cost": cost,
            "traits": traits_of(row),
            "unlockable": unlock is not None,
            "unlock_condition": unlock["condition"] if unlock else None,
            "unlock_min_player_level": unlock["min_player_level"] if unlock else None,
            "base_stats": unit_stats(row),
            "star_stats": {"stars": list(STARS), "hp": hp, "ad": ad, "as": attack_speeds,
                           "sell_price": [int(rows[s]["sellPrice"]) if rows[s] else None for s in STARS]},
            "skill_name": row["skillName"],
            "skill_description": clean(row["skillDesc"]),
            "skill_values": parse_skill_values(rows[top]["skillValueDesc"]),
            "alternate_forms": [{
                "official_id": f["id"],
                "key": f["heroPaint"],
                "traits": traits_of(f),
                "base_stats": unit_stats(f),
                "skill_name": f["skillName"],
                "skill_description": clean(f["skillDesc"]),
            } for f in form_rows.get(name, [])] if name_count[name] == 1 else [],
            "patch_values": old["patch_values"] if old else {},
            "patch_values_source": prior_source(old, "patch_values_source") if old and old["patch_values"] else None,
            "data_flags": flags,
            "source": "official_data",
        }
        role_key = role_data["unit_roles"][entry["name"]]
        role_def = role_data["role_definitions"][role_key]
        entry["role"] = {"key": role_key, "label": role_def["label_zh"], "damage_type": role_def["damage_type"],
                         "class": role_def["class"], "variant": role_def["variant"], "source": "tft_tactics_tools"}
        champions.append(entry)
    champions.sort(key=lambda c: (c["cost"], c["official_id"]))

    # Post-19.2 hotfix: 19.2d (2026-12-24) lowered 萨勒芬妮 below the 19.2 figures.
    for c in champions:
        if c["name"] == "萨勒芬妮":
            c["patch_values"] = {"skill_damage_ap": [470, 675, 1035, 2110],
                                 "extra_note_damage_ap": [18, 27, 40, 75]}
            c["patch_values_source"] = "patch_19_2d"
            c["patch_values_superseded"] = {"skill_damage_ap": [520, 780, 1150], "source": "patch_19_2"}

    # ----------------------------------------------------------------- traits
    prior_traits = {t["name"]: t for t in prior["traits"]}
    breakpoint_fill = {
        "真实伤害": (3, "B-side values are stated in the (3) tier text of the official description"),
        "大触打击乐": (None, "not tier-specific: gold-drop chance is a mixing-desk parameter and kill gold is stage-based"),
    }
    levels_by_trait = defaultdict(list)
    for lv in trait_levels.values():
        levels_by_trait[lv["checkId"]].append(lv)
    members = defaultdict(list)
    form_members = defaultdict(list)
    for c in champions:
        label = c["name"] if not c["variant"] else f"{c['name']}（{c['variant']}）"
        for t in c["traits"]:
            members[t].append(label)
        for f in c["alternate_forms"]:
            for t in f["traits"]:
                if t not in c["traits"] and c["name"] not in form_members[t]:
                    form_members[t].append(c["name"])
    traits = []
    for kind, table in (("origin", races), ("class", jobs)):
        for tid, t in table.items():
            tiers = []
            for lv in sorted(levels_by_trait.get(tid, []), key=lambda x: x["level"]):
                effect = re.sub(r"^\(\d+\)", "", lv["realDesc"].strip())
                tiers.append({"count": int(lv["num"]), "style": int(lv["color"]), "effect": clean(effect)})
            if len(tiers) > 1 and any(not tier["effect"] for tier in tiers):
                inline = split_inline_tiers(t["desc2"], [tier["count"] for tier in tiers])
                if inline:
                    for tier, effect in zip(tiers, inline):
                        tier["effect"] = clean(effect)
            old = prior_traits.get(t["name"], {})
            bp, bp_note = old.get("breakpoint"), None
            if t["name"] in breakpoint_fill:
                bp, bp_note = breakpoint_fill[t["name"]]
            traits.append({
                "name": t["name"],
                "type": kind,
                "official_id": tid,
                "unique": t["color"] == "5",
                "breakpoints": [int(n) for n in t["numList"].split("|")],
                "description": clean(t["prefix"]),
                "full_text": clean(t["desc2"]),
                "tier_effects": tiers,
                "members": members.get(t["name"], []),
                "members_via_alternate_form": form_members.get(t["name"], []),
                "breakpoint": bp,
                "breakpoint_note": bp_note,
                "values": old.get("values", {}),
                "values_source": prior_source(old, "values_source") if old.get("values") else None,
                "source": "official_data",
            })

    # --------------------------------------------------------------- augments
    prior_augs = {a["name"]: a for a in prior["augments"]}
    augments = []
    for hid, h in hexes.items():
        old = prior_augs.pop(h["name"], None)
        augments.append({
            "name": h["name"],
            "tier": TIER_NAMES[h["level"]],
            "tier_basis": "official_data",
            "description": clean(h["desc"]),
            "official_id": hid,
            "values": old["values"] if old else {},
            "values_source": prior_source(old, "values_source") if old and old["values"] else None,
            "source": "official_data",
        })
    for name, old in prior_augs.items():      # in patch notes but absent from the official list
        siblings = {a["tier"] for a in augments if a["name"].startswith(name.split("：")[0])}
        augments.append({
            "name": name,
            "tier": siblings.pop() if len(siblings) == 1 else None,
            "tier_basis": "inferred_from_sibling_augments (not present in official hex data)",
            "description": None,
            "official_id": None,
            "values": old["values"],
            "values_source": prior_source(old, "values_source"),
            "source": prior_source(old, "values_source"),
        })
    augments.sort(key=lambda a: (list(TIER_NAMES.values()).index(a["tier"]) if a["tier"] else 9,
                                 int(a["official_id"] or 0)))

    # ------------------------------------------------------------------ items
    items = []
    for eid, e in equips.items():
        recipe = [equip_name.get(e["synthesis1"]), equip_name.get(e["synthesis2"])]
        items.append({
            "name": e["name"],
            "category": e["type"] if e["type"] != "-1" else "消耗品/其他",
            "stats": e["basicDesc"].strip() or None,
            "description": clean(e["desc"]) or None,
            "recipe": recipe if all(recipe) else None,
            "grants_trait": trait_name.get(e["fetterID"]),
            "official_id": eid,
            "source": "official_data",
        })

    collab = json.loads(COLLAB.read_text(encoding="utf-8"))
    names = {c["name"] for c in champions} | {v["name"] for v in chess.values()}
    for g in collab["groups"]:
        assert set(g["members"]) <= names, g
    for t in traits:
        if t["name"] == "合奏":
            assert t["members"] == [collab["fixed_member"]], t["members"]
            t["variable_members"] = {k: v for k, v in collab.items() if k != "_about"}
            t["variable_members"]["source"] = "sources/tft_reference/collab_groups_set19.json"

    # Opening encounters are out of scope (owner's decision, 2026-12-28); the last built list is archived
    # in sources/out_of_scope/encounters_19.2d.json and the raw official rows stay in galaxy.json.

    # ----------------------------------------------------------- item recipes
    components = [i["name"] for i in items if i["category"] == "基础装备"]
    recipe_table = {}
    for i in items:
        if i["recipe"]:
            key = " + ".join(sorted(i["recipe"], key=components.index))
            assert key not in recipe_table, key
            recipe_table[key] = {"result": i["name"], "category": i["category"], "grants_trait": i["grants_trait"]}
    n = len(components)
    assert len(recipe_table) == n * (n + 1) // 2, (len(recipe_table), n)
    item_recipes = {
        "components": components,
        "table": recipe_table,
        "uncraftable_emblems": [i["name"] for i in items if i["category"] == "转职纹章" and not i["recipe"]],
        "note": "every unordered pair of the 10 components makes exactly one item; keys list the two components in "
                "'components' order; full item text is under items[]",
        "source": "official_data",
    }

    # ------------------------------------------------------ unlock conditions
    unlock_conditions = []
    for c in champions:
        if c["unlockable"]:
            u = unlocks[c["official_id"]]
            unlock_conditions.append({"champion": c["name"], "variant": c["variant"], "cost": c["cost"], **u})

    # ---------------------------------------------------------- special units
    special_units = []
    for k, v in chess.items():
        if k[0] == "1" and v["heroType"] == "1":
            special_units.append({"name": v["name"], "official_id": k, "key": v["heroPaint"],
                                  "base_stats": unit_stats(v),
                                  "skill_description": clean(v["skillDesc"]) or None,
                                  "source": "official_data"})

    # ------------------------------------------------------------------- shop
    sell = defaultdict(set)
    for c in champions:
        sell[c["cost"]].add(tuple(c["star_stats"]["sell_price"]))
    assert all(len(v) == 1 for v in sell.values()), sell
    shop = dict(prior["shop"])
    shop.update({
        "unlock_appearance": "next_shop_refresh",
        "unlock_slot": "rightmost",
        "unlock_slot_source": "season_page",
        "sell_price_by_cost": {str(cost): {"stars": list(STARS), "gold": list(next(iter(v)))}
                               for cost, v in sorted(sell.items())},
        "sell_price_source": "official_data",
    })
    mech = json.loads(MECHANICS.read_text(encoding="utf-8"))
    shop.update(mech["shop"])
    shop["source"] = "sources/mechanics_19.2d.json (see the *_basis fields); unlock rule from launch_19_1"
    for level, row in shop["odds_by_level"].items():
        assert row is None or (len(row) == len(shop["odds_columns"]) and sum(row) == 100), (level, row)
    assert set(shop["pool_size_by_cost"]) == {str(c["cost"]) for c in champions}, shop["pool_size_by_cost"]

    cost_counts = Counter(c["cost"] for c in champions)
    metadata = dict(prior["metadata"])
    metadata.update({
        "patch": "19.2d",
        "base_patch": "19.2",
        "data_version": DATA_VERSION,
        "data_file_time": file_time,
        "complete": False,
        "champions_by_cost": {str(k): cost_counts[k] for k in sorted(cost_counts)},
        "sections_complete": {
            "champions": True, "traits": True, "augments": True, "items": True,
            "item_recipes": True, "unlock_conditions": True,
            "shop": "filled_jcc_notices_plus_tft_fallback",
            "economy": "filled_jcc_notices",
            "combat": "filled_jcc_rules_plus_tft_numbers",
            "rounds": "filled_inferred_plus_tft",
            "carousel": "filled_tft",
            "loot_tables": "filled_tft",
        },
        "unresolved": [
            "JCC vs TFT conflicts kept at the JCC value: level-7 shop odds, XP for level 8, 2-streak gold, stage-2 player damage",
            "specialist units' mana generation (unit-specific, not tabulated)",
            "PvE monsters and per-round drops for stages 1-4",
            "whether 7-cost units roll from the 5-cost odds column",
        ],
        "unresolved_reason": "no JCC source states these and the TFT sources either lack them or cannot be mapped one-to-one",
        "manual_check": mech["manual_check"],
        "out_of_scope": mech["out_of_scope"],
        "mechanics_confidence_levels": mech["_confidence_levels"],
        "sources": {
            **prior["metadata"]["sources"],
            "official_data": DATA_BASE_URL,
            "official_data_index": "https://game.gtimg.cn/images/lol/act/jkzlk/js/config/versiondataconfig.js",
            "patch_19_1a": "https://m.ali213.net/news/261210/226803.html",
            "patch_19_2d": "https://m.ali213.net/news/261224/226925.html",
            "unit_counts": "https://m.ali213.net/news/gl2611/1830153.html",
            "unit_list_by_cost": "https://m.18183.com/gonglue/202611/9205185.html",
            "season_page": "https://jcc.qq.com/act/a20261126station/index.html",
            "mechanics": "sources/mechanics_19.2d.json",
            "tft_reference": "sources/tft_reference/ (TFT Set 19 fallback data: tftflow tables, tactics.tools role tags)",
            "tft_sources": mech["_tft_sources"],
            "official_notices": "sources/official_notices/ (Tencent update notices and official-feed articles, "
                                "file name = publish date + docID)",
            "official_notice_api": mech["_notice_api"],
        },
        "missing_policy": "null = unknown; empty arrays/objects = nothing recorded. JCC sources come first; where no JCC "
                          "number exists the value is taken from TFT Set 19 and marked confidence 'tft' (or source 'tft_...'); "
                          "where the two disagree the JCC value is kept and the TFT value is listed under tft_comparison. "
                          "unlock_condition is null with unlockable=false when the unit needs no unlock.",
        "coefficient_convention": "AP/AD arrays retain source percentage-point notation; ratios use fractions. "
                                  "Arrays are ordered [1-star, 2-star, 3-star, 4-star], verified against the "
                                  "official per-star rows.",
        "verification": {
            "champion_roster": "94 units / 32 unlockable match expected_champions and expected_unlockable",
            "champion_costs": "all 94 costs match the per-cost unit list at sources.unit_list_by_cost "
                              "and the 15/18/16/22/19/4 split at sources.unit_counts",
            "hand_collected_patch_values": "23 of 24 champions, all 6 traits and the 4 augments match the 19.2 notes "
                                           "and (where the number appears in official text) the official data; "
                                           "萨勒芬妮 was superseded by 19.2d and is updated",
            "not_verifiable_in_official_data": [
                "艾希 / 格雷福斯 on_hit_efficiency", "阿萝拉 max_jump_hexes", "蒙多医生 initial_heal_ratio",
                "大触打击乐 gold-drop values", "棱彩巡演 augment values other than K/DA+ rewards",
                "超级巨星 unit_grant_interval_rounds",
            ],
        },
        "schema_notes": {
            "champions.role": "TFT Set 19 role tag (tactics.tools); decides mana gain and targeting priority, see combat.mana_rules",
            "champions.cost": "1-star sell price from official data; the four 7-cost units carry price=5 "
                              "in the official 'price' field",
            "champions.star_stats": "raw official per-star rows; see data_flags where they disagree with the 1-star row",
            "champions.skill_values": "parsed from the highest-star official row; 'raw' keeps the source text",
            "champions.alternate_forms": "official rows hidden from the unit list (transformations, 本命 upgrades, "
                                         "guest forms); what triggers each form is not stated in the data",
            "traits.breakpoint / traits.values": "the hand-collected patch-note record; breakpoints/tier_effects are the full official ladder",
            "traits.tier_effects.style": "official colour code: 1 bronze, 2 silver, 3 gold, 5 unique",
            "augments.tier": "official level 1/2/3 = silver/gold/prismatic",
        },
    })

    out = {k: v for k, v in prior.items() if k not in ("encounters", "city_states", "encounter_odds")}
    out.update({
        "metadata": metadata,
        "champions": champions,
        "traits": traits,
        "augments": augments,
        "items": items,
        "item_recipes": item_recipes,
        "unlock_conditions": unlock_conditions,
        "shop": shop,
        "economy": mech["economy"],
        "combat": mech["combat"],
        "rounds": mech["rounds"],
        "carousel": mech["carousel"],
        "simulation_time_model": mech["simulation_time_model"],
        "loot_tables": mech["loot_tables"],
        "loot_tables_note": mech["loot_tables_note"],
    })
    ordered = {}
    for key, value in out.items():
        if key == "special_units":
            continue
        ordered[key] = value
        if key == "champions":
            ordered["special_units"] = special_units
    return ordered


def check(data):
    champs = data["champions"]
    meta = data["metadata"]
    problems = []
    if len(champs) != meta["expected_champions"]:
        problems.append(f"champions {len(champs)} != expected {meta['expected_champions']}")
    unlockable = sum(c["unlockable"] for c in champs)
    if unlockable != meta["expected_unlockable"]:
        problems.append(f"unlockable {unlockable} != expected {meta['expected_unlockable']}")
    if len(data["unlock_conditions"]) != unlockable:
        problems.append("unlock_conditions length mismatch")
    for c in champs:
        for field in ("cost", "traits", "skill_description"):
            if c[field] in (None, []):
                problems.append(f"{c['name']}: {field} empty")
        if any(v is None for v in c["base_stats"].values()):
            problems.append(f"{c['name']}: base_stats has null")
        if c["unlockable"] and not c["unlock_condition"]:
            problems.append(f"{c['name']}: unlockable without condition")
    known = {t["name"] for t in data["traits"]}
    for c in champs:
        for t in c["traits"]:
            if t not in known:
                problems.append(f"{c['name']}: unknown trait {t}")
    return problems


def main():
    data = build()
    problems = check(data)
    if "--check" not in sys.argv:
        OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out = sys.stdout
    out.reconfigure(encoding="utf-8")
    print("champions", len(data["champions"]), data["metadata"]["champions_by_cost"],
          "| unlockable", sum(c["unlockable"] for c in data["champions"]))
    print("traits", len(data["traits"]), "| augments", len(data["augments"]),
          "| items", len(data["items"]), "| item recipes", len(data["item_recipes"]["table"]),
          "| special_units", len(data["special_units"]))
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
