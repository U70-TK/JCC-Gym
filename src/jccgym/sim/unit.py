"""Combat units and the board descriptions a fight is built from."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from jccgym.data.gamedata import ChampionDef, ItemDef

PHYS, MAGIC, TRUE = 0, 1, 2
ROLE_PRIORITY = {"tank": 0, "fighter": 1, "marksman": 1, "caster": 1, "specialist": 1, "assassin": 2}


@dataclass
class UnitSpec:
    """One unit as a player fields it."""

    champ: str  # champion key
    star: int = 1
    items: tuple[str, ...] = ()
    hex: int = 0  # own-board hex: row * 7 + col, row 0 = front row
    perm: dict[str, float] = field(default_factory=dict)  # permanent bonuses earned during the game
    extra_traits: tuple[str, ...] = ()  # traits granted outside emblems (合奏 group, guest band, ...)
    flags: dict[str, float] = field(default_factory=dict)  # per-unit choices such as 本命
    uid: int = -1  # id of the unit in the game state; effects report permanent gains against it


@dataclass
class TeamSpec:
    """One side of a fight: its units plus the player state that effects read."""

    units: list[UnitSpec] = field(default_factory=list)
    augments: tuple[str, ...] = ()  # augment keys
    level: int = 1
    stage: int = 2
    gold: int = 0
    player_hp: int = 100
    ctx: dict = field(default_factory=dict)  # trait progress and choices carried between rounds


class Unit:
    """A unit inside one combat. Plain attributes, no properties on the hot path."""

    __slots__ = (
        "uid", "team", "cdef", "key", "name", "star", "cost", "items", "traits", "role", "hex", "alive",
        "summoned", "owner", "spec",
        "base_hp", "base_ad", "base_as", "range",
        "hp_flat", "hp_pct", "ad_pct", "ap", "as_pct", "armor", "mr", "crit", "crit_dmg", "amp", "dr",
        "flat_dr", "omnivamp", "mana_regen", "heal_amp", "shield_amp", "mana_mult", "move_mult",
        "max_hp", "hp", "mana", "max_mana", "mana_on_attack", "mana_lock_until",
        "shields", "stun_until", "untargetable_until", "attack_immune_until", "invuln_until", "cc_immune_until", "silence_until",
        "burn_pct", "burn_until", "burn_src", "wound_pct", "wound_until", "shred_pct", "shred_until",
        "sunder_pct", "sunder_until", "chill_pct", "chill_until", "weak_pct", "weak_until",
        "vuln_pct", "vuln_until", "taunt_by", "taunt_until", "marks",
        "target", "next_attacks", "attack_count", "cast_count", "ability_crit", "can_attack", "can_cast",
        "h_attack", "h_deal", "h_hurt", "h_out", "h_in", "h_cast", "h_kill", "h_takedown", "h_death",
        "h_ally_death", "h_heal", "h_shield", "thresholds",
        "dmg_phys", "dmg_magic", "dmg_true", "dmg_skill", "dmg_taken", "healed", "shielded", "kills", "damagers", "state",
    )  # fmt: skip

    def __init__(
        self, uid: int, team: int, cdef: ChampionDef, star: int, combat_hex: int, spec: UnitSpec | None = None
    ):
        self.uid = uid
        self.team = team
        self.cdef = cdef
        self.key = cdef.key
        self.name = cdef.name
        self.star = max(1, min(4, star))
        self.cost = cdef.cost
        self.items: list[ItemDef] = []
        self.traits: set[str] = set(cdef.traits)
        self.role = cdef.role
        self.hex = combat_hex
        self.alive = True
        self.summoned = False
        self.owner: Unit | None = None
        self.spec = spec

        i = self.star - 1
        self.base_hp = cdef.hp[i]
        self.base_ad = cdef.ad[i]
        self.base_as = cdef.as_by_star[i] or cdef.attack_speed
        self.range = cdef.attack_range

        self.hp_flat = 0.0
        self.hp_pct = 0.0
        self.ad_pct = 0.0
        self.ap = 100.0
        self.as_pct = 0.0
        self.armor = cdef.armor
        self.mr = cdef.mr
        self.crit = cdef.crit * 100.0  # percent
        self.crit_dmg = 0.0  # bonus percent on top of the base multiplier
        self.amp = 0.0
        self.dr = 0.0
        self.flat_dr = 0.0
        self.omnivamp = 0.0
        self.mana_regen = 0.0
        self.heal_amp = 0.0
        self.shield_amp = 0.0
        self.mana_mult = 1.0
        self.move_mult = 1.0

        self.max_hp = self.base_hp
        self.hp = self.base_hp
        self.mana = cdef.mana_start
        self.max_mana = cdef.mana_max
        self.mana_on_attack = 0.0
        self.mana_lock_until = -1.0

        self.shields: list[list] = []  # [amount, expiry, tag]
        self.stun_until = -1.0
        self.untargetable_until = -1.0
        self.attack_immune_until = -1.0  # cannot be chosen as a basic-attack target
        self.invuln_until = -1.0
        self.cc_immune_until = -1.0
        self.silence_until = -1.0
        self.burn_pct = 0.0
        self.burn_until = -1.0
        self.burn_src: Unit | None = None
        self.wound_pct = 0.0
        self.wound_until = -1.0
        self.shred_pct = 0.0
        self.shred_until = -1.0
        self.sunder_pct = 0.0
        self.sunder_until = -1.0
        self.chill_pct = 0.0
        self.chill_until = -1.0
        self.weak_pct = 0.0
        self.weak_until = -1.0
        self.vuln_pct = 0.0
        self.vuln_until = -1.0
        self.taunt_by: Unit | None = None
        self.taunt_until = -1.0
        self.marks: dict[str, float] = {}  # named timed marks such as 沉醉: name -> expiry

        self.target: Unit | None = None
        self.next_attacks: deque = deque()  # replacement attacks queued by skills
        self.attack_count = 0
        self.cast_count = 0
        self.ability_crit = 0  # number of 技能暴击 sources
        self.can_attack = True
        self.can_cast = True

        self.h_attack: list = []
        self.h_deal: list = []
        self.h_hurt: list = []
        self.h_out: list = []
        self.h_in: list = []
        self.h_cast: list = []
        self.h_kill: list = []
        self.h_takedown: list = []
        self.h_death: list = []
        self.h_ally_death: list = []
        self.h_heal: list = []
        self.h_shield: list = []
        self.thresholds: list[list] = []  # [hp fraction, fn, fired]

        self.dmg_phys = 0.0
        self.dmg_magic = 0.0
        self.dmg_true = 0.0
        self.dmg_skill = 0.0
        self.dmg_taken = 0.0
        self.healed = 0.0
        self.shielded = 0.0
        self.kills = 0
        self.damagers: set[int] = set()
        self.state: dict = {}  # scratch space for effects

    # -- derived values --------------------------------------------------------------------
    @property
    def ad_mult(self) -> float:
        return 1.0 + self.ad_pct / 100.0

    @property
    def ad(self) -> float:
        return self.base_ad * (1.0 + self.ad_pct / 100.0)

    @property
    def bonus_hp(self) -> float:
        return self.max_hp - self.base_hp

    @property
    def missing_hp(self) -> float:
        return max(0.0, self.max_hp - self.hp)

    @property
    def hp_frac(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0

    @property
    def damage_dealt(self) -> float:
        return self.dmg_phys + self.dmg_magic + self.dmg_true

    def shield_total(self, now: float) -> float:
        return sum(s[0] for s in self.shields if s[1] > now)

    def marked(self, name: str, now: float) -> bool:
        return self.marks.get(name, -1.0) > now

    def has_debuff(self, now: float) -> bool:
        return (
            self.burn_until > now
            or self.wound_until > now
            or self.shred_until > now
            or self.sunder_until > now
            or self.chill_until > now
            or self.weak_until > now
            or self.vuln_until > now
        )

    def __repr__(self) -> str:
        return f"<{self.name}{'★' * self.star} t{self.team} hex{self.hex} {self.hp:.0f}/{self.max_hp:.0f}>"
