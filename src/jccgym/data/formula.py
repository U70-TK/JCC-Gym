"""Compile the official skill tooltips into formulas the simulator can evaluate.

Each champion's ``skill_values`` rows look like::

    伤害：485=410(【物理加成】)+75(【法术加成】) 105/160/240/410

The left part is the tooltip rendered for the 4-star unit, the four numbers on the right are one
term of it per star level. The conventions, checked against the 1-star numbers that the skill
descriptions print, are:

* ``X(【物理加成】)``  scales with the attack-damage multiplier (1.0 with no bonus).
* ``X(【法术加成】)``  scales with ability power / 100.
* ``p%【生命上限】``   p percent of the caster's maximum health.
* ``p%【护甲】+p%【魔法抗性】``  p percent of armor plus magic resist.
* ``T=K的p%``          p percent of another variable of the same skill.
* a bare number        constant.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from jccgym.data.text import nums

Stars = tuple[float, float, float, float]
ZERO: Stars = (0.0, 0.0, 0.0, 0.0)

_TAGS = {"物理加成": "ad", "法术加成": "ap", "生命上限": "hp", "护甲": "armor", "魔法抗性": "mr", "攻击速度": "as"}
_VALUES = re.compile(r"\s*((?:\d+(?:\.\d+)?%?)(?:/\d+(?:\.\d+)?%?){3})\s*$")
_TERM = re.compile(r"^(\d+(?:\.\d+)?)?(%?)\(?((?:【[^】]+】)*)\)?$")
_RATIO = re.compile(r"=?(\d+(?:\.\d+)?)的(\d+(?:\.\d+)?)%")


@dataclass(frozen=True)
class SkillVar:
    """One named quantity of a skill, per star level (index 0 = 1 star)."""

    label: str
    ad: Stars = ZERO  # times the attack-damage multiplier
    ap: Stars = ZERO  # times ability power / 100
    const: Stars = ZERO
    hp_pct: Stars = ZERO  # percent of the caster's maximum health
    res_pct: Stars = ZERO  # percent of (armor + magic resist)
    adaptive: Stars = ZERO  # times the higher of the AD multiplier and AP / 100
    percent: bool = False  # the result is a percentage, not an amount
    ratio_of: str | None = None  # this variable is `ratio` times another variable
    ratio: float = 1.0
    as_scale: float = 0.0  # extra share per 100% bonus attack speed
    notes: tuple[str, ...] = field(default=(), compare=False)

    def value(
        self,
        star: int,
        *,
        ad_mult: float = 1.0,
        ap: float = 100.0,
        max_hp: float = 0.0,
        armor: float = 0.0,
        mr: float = 0.0,
        bonus_as: float = 0.0,
        lookup=None,
    ) -> float:
        """Evaluate for a unit. ``lookup(label)`` resolves ``ratio_of`` references."""
        if self.ratio_of is not None:
            if lookup is None:
                raise ValueError(f"{self.label} needs a lookup for {self.ratio_of}")
            return self.ratio * lookup(self.ratio_of)
        i = min(max(star, 1), 4) - 1
        apf = ap / 100.0
        total = (
            self.ad[i] * ad_mult
            + self.ap[i] * apf
            + self.const[i]
            + self.hp_pct[i] * max_hp / 100.0
            + self.res_pct[i] * (armor + mr) / 100.0
            + self.adaptive[i] * max(ad_mult, apf)
        )
        if self.as_scale:
            total *= 1.0 + self.as_scale * bonus_as
        return total


# Variables the tooltips do not determine. 芮尔's two slam rows are quoted only as "2000% of the
# sound-wave damage" for the 4-star unit, while the 1-star description prints 125 and 187 against a
# sound wave of 104 (96% and 144% of armor + magic resist at 65/65). The 2-star values are assumed
# to grow by 1.5x like the sound wave does (80% -> 120%).
OVERRIDES: dict[str, dict[str, "SkillVar"]] = {}


def _stars(values) -> Stars:
    vals = [float(v) for v in values]
    while len(vals) < 4:
        vals.append(vals[-1])
    return (vals[0], vals[1], vals[2], vals[3])


def _parse_term(term: str) -> tuple[float | None, bool, tuple[str, ...]]:
    m = _TERM.match(term)
    if not m:
        raise ValueError(f"cannot parse term {term!r}")
    number = float(m.group(1)) if m.group(1) else None
    tags = tuple(_TAGS[t] for t in re.findall(r"【([^】]+)】", m.group(3)))
    return number, m.group(2) == "%", tags


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 0.01 * max(1.0, abs(b))


def compile_skill_vars(champion: dict) -> tuple[dict[str, SkillVar], list[str]]:
    """Return the champion's variables by label, plus notes about anything unusual."""
    rows = champion.get("skill_values") or []
    notes: list[str] = []
    parsed = []
    for row in rows:
        raw = (row.get("raw") or "").strip()
        label = row["label"]
        m = _VALUES.search(raw)
        head = raw[: m.start()] if m else raw
        head = head.replace(" ", "").replace(label + "：", "").replace(label, "", 1 if head.startswith(label) else 0)
        values = _stars(row["values"]) if row.get("values") else None
        parsed.append({"label": label, "head": head, "values": values, "percent": bool(row.get("values_are_percent")), "used": False})

    out: dict[str, SkillVar] = {}

    def add(var: SkillVar) -> None:
        label = var.label
        n = 2
        while label in out:
            label = f"{var.label}#{n}"
            n += 1
        out[label] = replace(var, label=label)

    def sibling_values(label: str, number: float, kind: str, me: dict) -> Stars | None:
        for other in parsed:
            if other is me or other["used"] or other["label"] != label or other["values"] is None:
                continue
            if "=" in other["head"] or not _close(other["values"][3], number):
                continue
            _, _, tags = _parse_term(other["head"]) if other["head"] else (None, False, ())
            if tags in ((kind,), ()):
                other["used"] = True
                return other["values"]
        return None

    # Pass 1: rows with a full formula ("total = term + term").
    for row in parsed:
        head, values, label = row["head"], row["values"], row["label"]
        ratio = _RATIO.search(head)
        if ratio:
            row["used"] = True
            row["ratio"] = (float(ratio.group(1)), float(ratio.group(2)) / 100.0)
            continue
        if "=" not in head:
            continue
        row["used"] = True
        lhs, rhs = head.split("=", 1)
        _, lhs_pct, lhs_tags = _parse_term(lhs) if _TERM.match(lhs) else (None, False, ())
        terms = [_parse_term(t) for t in rhs.split("+")]
        parts: dict[str, Stars] = {}
        as_scale = 0.0
        matched_main = False
        for number, is_pct, tags in terms:
            number = 0.0 if number is None else number
            if "as" in lhs_tags and not tags:
                # 金克丝: "16(【攻击速度】)=16+35%": a count that grows with bonus attack speed.
                if is_pct:
                    as_scale = number / 100.0
                else:
                    parts["const"] = (number,) * 4
                continue
            kind = "const"
            if tags:
                kind = {"ad": "ad", "ap": "ap", "hp": "hp_pct", "armor": "res_pct", "mr": "res_pct"}[tags[0]]
            if kind == "res_pct" and "res_pct" in parts:
                continue  # armor and magic resist carry the same percentage
            if values is not None and not matched_main and _close(values[3], number):
                parts[kind] = values
                matched_main = True
                continue
            if kind in ("ad", "ap"):
                sib = sibling_values(label, number, kind, row)
                if sib is None and values is not None and values[3]:
                    sib = tuple(number * v / values[3] for v in values)  # type: ignore[assignment]
                    notes.append(f"{label}: {kind} part known only at 4 stars ({number:g}); scaled like the main part")
                parts[kind] = sib if sib is not None else (number,) * 4
            else:
                parts[kind] = (number,) * 4
        if values is not None and not matched_main:
            notes.append(f"{label}: per-star values {values} match no term of {head!r}")
        add(SkillVar(label=label, percent=row["percent"] or lhs_pct, as_scale=as_scale, **parts))

    # Pass 2: single-term rows that no formula absorbed.
    for row in parsed:
        if row["used"]:
            continue
        head, values, label = row["head"], row["values"], row["label"]
        row["used"] = True
        if values is None:
            notes.append(f"{label}: no values and no formula ({head!r})")
            continue
        two = re.findall(r"(\d+(?:\.\d+)?)\(【([^】]+)】\)", head)
        if len(two) == 2 and {t for _, t in two} == {"物理加成", "法术加成"} and two[0][0] == two[1][0]:
            add(SkillVar(label=label, adaptive=values, percent=row["percent"]))
            continue
        try:
            _, is_pct, tags = _parse_term(head)
        except ValueError:
            notes.append(f"{label}: unparsed formula {head!r}; treated as plain values")
            is_pct, tags = False, ()
        kind = {"ad": "ad", "ap": "ap", "hp": "hp_pct", "armor": "res_pct", "mr": "res_pct"}.get(tags[0], "const") if tags else "const"
        add(SkillVar(label=label, percent=row["percent"] or is_pct, **{kind: values}))

    # Pass 3: "p% of another variable" rows, resolved by the 4-star total they quote.
    base = champion["base_stats"]
    stats4 = _base_stats(champion, 4)
    for row in parsed:
        if "ratio" not in row:
            continue
        quoted, ratio = row["ratio"]
        target = None
        for name, var in out.items():
            if var.ratio_of is None and _close(var.value(4, **stats4), quoted):
                target = name
                break
        if target is None:
            notes.append(f"{row['label']}: no variable totals {quoted:g} at 4 stars; left unresolved")
            continue
        add(SkillVar(label=row["label"], ratio_of=target, ratio=ratio))

    # Pass 4: max-health percentages are printed only for 4 stars; recover the 1-star value from
    # the description, which is rendered for the 1-star unit.
    desc_numbers = nums(champion.get("skill_description"))
    stats1 = _base_stats(champion, 1)
    for name, var in list(out.items()):
        if not any(var.hp_pct) or var.ratio_of is not None:
            continue
        total = var.value(1, **stats1)
        if any(abs(total - n) <= 1.0 for n in desc_numbers):
            continue
        rest = total - var.hp_pct[0] * stats1["max_hp"] / 100.0
        fixed = None
        for n in desc_numbers:
            p = (n - rest) / stats1["max_hp"] * 100.0
            if 0 < p < var.hp_pct[3] and abs(p * 2 - round(p * 2)) < 0.06:
                fixed = round(p * 2) / 2
                break
        if fixed is None:
            notes.append(f"{name}: 1-star total {total:.0f} is not in the description; max-health share unverified")
            continue
        main = next((t for t in (var.const, var.ap, var.ad) if any(t)), None)
        per_star = tuple(var.hp_pct[3] if main is not None and main[i] == main[3] else fixed for i in range(4))
        out[name] = replace(var, hp_pct=per_star)  # type: ignore[arg-type]
        notes.append(f"{name}: max-health share is {fixed:g}% below the top star tier and {var.hp_pct[3]:g}% at it")
    del base
    for label, var in OVERRIDES.get(champion["name"], {}).items():
        out[label] = replace(var, label=label)
        notes.append(f"{label}: hand-set, see jccgym.data.formula.OVERRIDES")
    return out, notes


def _base_stats(champion: dict, star: int) -> dict:
    base = champion["base_stats"]
    stars = champion.get("star_stats") or {}
    hp = (stars.get("hp") or [base["hp"]] * 4)[star - 1]
    return {"ad_mult": 1.0, "ap": 100.0, "max_hp": float(hp), "armor": float(base["armor"]), "mr": float(base["mr"])}


def check_against_description(champion: dict, variables: dict[str, SkillVar]) -> list[str]:
    """Variables whose 1-star value does not appear in the description text."""
    desc_numbers = nums(champion.get("skill_description"))
    stats1 = _base_stats(champion, 1)

    def lookup(label: str) -> float:
        return variables[label].value(1, lookup=lookup, **stats1)

    missing = []
    for name, var in variables.items():
        value = var.value(1, lookup=lookup, **stats1)
        if not any(abs(value - n) <= max(1.0, 0.006 * abs(n)) for n in desc_numbers):
            missing.append(f"{name}={value:g}")
    return missing


OVERRIDES["芮尔"] = {
    "猛击中心伤害": SkillVar(label="猛击中心伤害", res_pct=(96.0, 144.0, 30000.0, 30000.0)),
    "猛击分摊伤害": SkillVar(label="猛击分摊伤害", res_pct=(144.0, 216.0, 30000.0, 30000.0)),
}
