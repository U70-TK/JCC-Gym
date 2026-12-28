"""Registry of executable effects, and the conventions the content modules follow.

Registration
------------
``@skill("安妮")``            ``fn(c: Cast)``            runs when the unit casts (mana full)
``@passive("凯南")``          ``fn(sim, u)``             runs once per unit when the fight is set up
``@item("鬼索的狂暴之刃")``    ``fn(sim, u, item, n)``    runs once per carried copy
``@trait("法师")``            ``fn(sim, tc: TraitCtx)``  runs once per team whose trait is active
``@augment("飞升")``          ``fn(sim, team, aug, n)``  runs once per team that owns the augment

A champion is registered under its key (``ChampionDef.key``: the name, or ``name(variant)``).
``n`` is the tuple of numbers in the entity's own official text, in reading order
(``jccgym.data.text.nums``): a radiant item runs its base item's function with its own numbers,
and the tiers of an augment share one function. ``no_effect(kind, reason, *names)`` declares that
an entity needs no combat code, so the coverage report can tell "done" from "missing".

Where numbers come from
-----------------------
Only from the dataset: ``c.v(label)`` / ``sim.skill_value(u, label)`` for the per-star skill
formulas (they already scale with attack damage, ability power, health ...), ``c.nums`` or
``u.cdef.desc_nums(u.star)`` for the constants printed in the description of that star level
(durations, counts, percentages), ``n`` for items, traits and augments. Never type in a value from memory or from
another game. Where the text is ambiguous, implement the most literal reading and say what was
assumed in ``note=...``; the note ends up in the coverage report.

Hooks on a unit (lists of functions; append to them)
----------------------------------------------------
``h_attack``      ``fn(sim, u, target)``                                  after each basic attack
``h_deal``        ``fn(sim, u, target, dealt, kind, attack, skill, crit)`` after u damages a unit
``h_hurt``        ``fn(sim, u, source, dealt, kind, attack, skill)``       after u is damaged
``h_out``         ``fn(sim, u, target, amount, kind, attack, skill) -> amount``  outgoing, before armor
``h_in``          ``fn(sim, u, source, amount, kind, attack, skill) -> amount``  incoming, after armor
``h_cast``        ``fn(sim, u)``                                          when u starts a cast
``h_kill``        ``fn(sim, u, victim)``
``h_takedown``    ``fn(sim, u, victim)``                                  kill or assist
``h_death``       ``fn(sim, u, killer) -> bool``   return True to cancel the death (restore u.hp first)
``h_ally_death``  ``fn(sim, u, dead_ally)``
``h_heal``        ``fn(sim, u, source, healed, overheal)``
``h_shield``      ``fn(sim, u, source, amount)``
Team wide: ``sim.team_death[team]`` ``fn(sim, dead, killer)``, ``sim.team_cast[team]``
``fn(sim, caster)``, ``sim.team_spawn[team]`` ``fn(sim, unit)`` for units summoned during the fight.
``sim.at_hp_below(u, fraction, fn(sim, u))`` fires once.

``kind`` is ``PHYS``, ``MAGIC`` or ``TRUE``. ``attack`` marks a basic attack and ``skill`` an
ability hit. Damage dealt from inside a hook must carry neither flag (the default), and hooks
that add damage must test ``attack or skill`` first; otherwise two hooks trigger each other.

State
-----
``u.state``           scratch dict for one fight.
``flag(u, key)``      per-unit value kept between rounds (``本命`` is 1 on a chosen 心之钢 unit);
                      change it with ``sim.bump_flag(u, key, delta)``.
``sim.ctx[team]``     per-player dict kept between rounds (trait progress such as ``热度``);
                      change it with ``sim.bump_ctx(team, key, delta)``.
``sim.grant_perm(u, stat, amount)``   permanent stat gain ("永久获得").
``sim.give_gold / give_item / give_unit / reward(team, "xp" | "player_heal", x)`` record what the
fight produced for the player. Effects never touch the game state directly.

Traits seen from other content
------------------------------
``trait_active(sim, u, "电子舞曲")`` tells whether the team's trait is active; a trait that only
its own champion has (``明日新星`` ...) is tested with ``"明日新星" in u.traits``.
``sim.mark(enemy, "沉醉", seconds, source)`` applies 沉醉. ``c.encore`` is the strength of the
extra missile of 安可. Bounces of 花式射手 are added by the trait itself; skills do nothing.

Stats (``sim.add(u, stat, amount)`` / ``sim.buff(u, stat, amount, seconds)``)
---------------------------------------------------------------------------
``hp`` flat health, ``hp_pct`` % health, ``ad_pct`` 物理加成 %, ``ap`` 法术加成, ``as_pct`` 攻击速度 %,
``armor``, ``mr``, ``crit`` %, ``crit_dmg`` %, ``amp`` 伤害增幅 %, ``dr`` 伤害减免 %, ``flat_dr``,
``omnivamp`` %, ``mana_regen`` per second, ``heal_amp`` %, ``shield_amp`` %.
"""

from __future__ import annotations

from collections.abc import Callable


class Registry:
    def __init__(self) -> None:
        self.skills: dict[str, Callable] = {}
        self.passives: dict[str, Callable] = {}
        self.items: dict[str, Callable] = {}
        self.traits: dict[str, Callable] = {}
        self.augments: dict[str, Callable] = {}
        self.on_stun: list[Callable] = []  # fn(sim, src, tgt, duration)
        self.on_mark: dict[str, list[Callable]] = {}  # mark name -> fn(sim, src, tgt, duration)
        self.no_effect: dict[str, dict[str, str]] = {"skill": {}, "item": {}, "trait": {}, "augment": {}}
        self.notes: dict[str, dict[str, str]] = {"skill": {}, "item": {}, "trait": {}, "augment": {}}
        self.load_errors: dict[str, str] = {}
        # trait name -> fn(list of (champion name, star)) -> count, for traits not counted per unit
        self.trait_count: dict[str, Callable] = {}
        # effects outside combat: event -> entity name or key -> function (see ``game_hook``)
        self.game_hooks: dict[str, dict[str, Callable]] = {}

    def _register(self, table: dict, names: tuple[str, ...], fn: Callable, kind: str, note: str | None) -> Callable:
        for name in names:
            if name in table:
                raise ValueError(f"{kind} {name!r} registered twice")
            table[name] = fn
            if note:
                self.notes[kind][name] = note
        return fn


REGISTRY = Registry()


def skill(*names: str, note: str | None = None):
    """Register a cast function. ``note`` records what is approximated, for the coverage report."""
    return lambda fn: REGISTRY._register(REGISTRY.skills, names, fn, "skill", note)


def passive(*names: str, note: str | None = None):
    return lambda fn: REGISTRY._register(REGISTRY.passives, names, fn, "skill", None if names[0] in REGISTRY.notes["skill"] else note)


def item(*names: str, note: str | None = None):
    return lambda fn: REGISTRY._register(REGISTRY.items, names, fn, "item", note)


def trait(*names: str, note: str | None = None):
    return lambda fn: REGISTRY._register(REGISTRY.traits, names, fn, "trait", note)


def augment(*names: str, note: str | None = None):
    return lambda fn: REGISTRY._register(REGISTRY.augments, names, fn, "augment", note)


def no_effect(kind: str, reason: str, *names: str) -> None:
    """Declare that these entities need no combat code, and why."""
    for name in names:
        REGISTRY.no_effect[kind][name] = reason


def on_mark(name: str):
    return lambda fn: REGISTRY.on_mark.setdefault(name, []).append(fn) or fn


def on_stun(fn: Callable) -> Callable:
    REGISTRY.on_stun.append(fn)
    return fn


def trait_counter(name: str):
    """Register how a trait is counted when it is not "one per distinct champion" (K/DA: total stars)."""
    return lambda fn: REGISTRY.trait_count.__setitem__(name, fn) or fn


GAME_EVENTS = ("pick", "round_start", "combat_start", "combat_end", "level_up", "buy", "sell", "reroll", "income", "choice")


def game_hook(event: str, *names: str, note: str | None = None):
    """Register what an augment (or trait item) does outside combat.

    ``event`` is one of :data:`GAME_EVENTS`; the function is called for each player who owns the
    augment, as ``fn(g, p, aug, n, **info)`` with ``g`` the :class:`~jccgym.game.game.Game`, ``p`` the
    :class:`~jccgym.game.state.Player`, ``aug`` the augment definition and ``n`` its text numbers:

    ``pick``          once, when the augment is chosen
    ``round_start``   at the start of every planning phase (``info``: stage, round, kind)
    ``combat_start``  before a fight is built (``info``: team, the TeamSpec to adjust; pvp; opponent)
    ``combat_end``    after a fight (``info``: won, lost, pvp, result, opponent)
    ``level_up``      after the player gains a level (``info``: level)
    ``buy`` / ``sell``  after a champion is bought or sold (``info``: unit)
    ``reroll``        after a shop refresh the player paid for or used a free one on
    ``income``        when round income is computed (``info``: income, a dict the hook may edit)
    ``choice``        the player answered ``g.ask(p, aug, options)`` (``info``: option, index)

    Hooks change the game only through ``g``'s public methods (``give_gold``, ``give_xp``,
    ``heal_player``, ``give_item``, ``give_random_item``, ``offer_items``, ``give_unit``,
    ``give_unit_named``, ``give_random_unit``, ``unlock_champion``, ``grant``, ``after_rounds``,
    ``offer``, ``ask``, ``add_augment``) and the player's ``mods`` / ``ctx`` / ``progress`` dicts.
    Everything stored there must be plain data (numbers, strings, lists, dicts): a game is cloned by
    copying it. Rule modifiers read by the game (``p.add_mod(name, amount)``): ``team_size``,
    ``level_cap``, ``max_hp``, ``income``, ``interest_cap``, ``passive_xp``, ``xp_cost``,
    ``xp_per_buy``, ``reroll_cost``, ``free_rerolls_per_round``, ``buy_cost``, ``sell_bonus``,
    ``player_damage`` (extra damage to the loser), ``damage_reduction`` (less damage taken),
    ``augment_tier_shift`` (applies to the next offer). ``p.free_rerolls`` holds one-off free refreshes.
    """
    if event not in GAME_EVENTS:
        raise ValueError(f"unknown game event {event!r}")

    def deco(fn):
        table = REGISTRY.game_hooks.setdefault(event, {})
        for name in names:
            if name in table:
                raise ValueError(f"{event} hook for {name!r} registered twice")
            table[name] = fn
            if note:
                REGISTRY.notes["augment"].setdefault(name, note)
        return fn

    return deco
