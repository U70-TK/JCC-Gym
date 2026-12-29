"""Game states as token sequences.

The models are language-model architectures (ModernBERT, ModernBERT-decoder) trained from scratch
on a vocabulary of game tokens instead of words: one token per champion, item, trait, augment,
board hex and action, plus small sets of number buckets. Two encoders build the sequences:

``encode_player``  one player's view of a game, for the policy. Left-padded, so the last position
                   is always the ``<act>`` token whose output chooses the next action. With
                   ``memory`` it also holds what the player remembers (``jccgym.game.memory``):
                   the last finished rounds, earlier shops and this round's own actions.
``encode_duel``    two boards, for the scorer. ``[CLS] side A [SEP] side B [SEP]``, right-padded.

Any other model can use the same encoders (ids in, ids out) or read ``Vocab`` to build its own.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from jccgym.data.gamedata import GameData
from jccgym.game import actions as A
from jccgym.game.state import BENCH, BOARD, ITEM_SLOTS, SHOP_SLOTS
from jccgym.sim.unit import TeamSpec

SPECIALS = ("[PAD]", "[BOS]", "[EOS]", "[CLS]", "[SEP]", "[UNK]", "[MASK]")
PAD, BOS, EOS, CLS, SEP, UNK, MASK = range(7)
SECTIONS = (
    "<game>", "<me>", "<aug>", "<traits>", "<board>", "<bench>", "<shop>", "<items>", "<choice>",
    "<unlocked>", "<opp>", "<act>", "<a>", "<b>", "<none>", "<out>",
)  # fmt: skip
KINDS = ("pvp", "pve", "carousel")
CHOICES = ("augment", "item", "unit", "carousel", "option", "ask")
# Tokens of the memory sections. They are appended to the vocabulary, after the action tokens and
# only when memory is on, so that a vocabulary without memory is the one earlier checkpoints used.
MEMORY_SECTIONS = ("<past>", "<r>", "<seen>", "<did>")
RESULTS = ("win", "loss", "draw", "pve", "carousel")
SEATS = 8


@dataclass
class MemoryConfig:
    """What of ``Player.memory`` is written into the policy's input."""

    enabled: bool = True
    rounds: int = 8  # finished rounds described, most recent last
    round_buys: int = 3  # champions bought in a finished round that are named
    shops: int = 3  # earlier shops, most recent last
    actions: int = 30  # this round's own actions so far, each with what it touched
    opponents: bool = True  # a seat token on every opponent and in every past fight, and how long ago each was met


@dataclass
class TokenConfig:
    policy_max_len: int = 768
    duel_max_len: int = 256
    action_markers: bool = True  # announce each slot with the token of the action that targets it
    unit_detail: bool = True  # per own unit: copies held and its traits; per shop champion: copies held and its traits
    opponents: str = "boards"  # boards | summary | none
    opponent_units: int = 10
    opponent_items: bool = False
    gold_exact_to: int = 20
    gold_step: int = 5
    gold_max: int = 150
    hp_step: int = 5
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    @classmethod
    def from_config(cls, cfg=None) -> TokenConfig:
        if cfg is None:
            return cls()
        own = {k: v for k, v in dict(cfg).items() if k in cls.__dataclass_fields__}
        memory = own.pop("memory", None)
        out = cls(**own)
        if isinstance(memory, MemoryConfig):
            out.memory = memory
        elif memory is not None:
            out.memory = MemoryConfig(**{k: v for k, v in dict(memory).items() if k in MemoryConfig.__dataclass_fields__})
        return out


def _safe(name: str) -> str:
    return name.replace(" ", "_")


class Vocab:
    """The token vocabulary of one dataset version. Built in a fixed order, so ids are stable."""

    def __init__(self, gd: GameData, cfg: TokenConfig | None = None):
        self.cfg = cfg or TokenConfig()
        c = self.cfg
        tokens: list[str] = list(SPECIALS) + list(SECTIONS)
        tokens += [f"kind:{k}" for k in KINDS] + [f"ch:{k}" for k in CHOICES]
        tokens += [f"st{i}" for i in range(1, 10)] + [f"rd{i}" for i in range(1, 8)]
        tokens += [f"lv{i}" for i in range(1, 12)] + [f"cap{i}" for i in range(0, 16)]
        self.gold_values = list(range(c.gold_exact_to)) + list(range(c.gold_exact_to, c.gold_max + 1, c.gold_step))
        tokens += [f"g{v}" for v in self.gold_values]
        self.hp_buckets = 100 // c.hp_step + 2
        tokens += [f"hp{i}" for i in range(self.hp_buckets)]
        tokens += [f"xp{i}" for i in range(11)] + [f"sk{i}" for i in range(-6, 7)] + [f"n{i}" for i in range(0, 17)]
        tokens += [f"fr{i}" for i in range(0, 4)] + [f"al{i}" for i in range(0, 7)]
        tokens += [f"*{i}" for i in range(1, 5)]
        tokens += [f"h{i}" for i in range(BOARD)] + [f"b{i}" for i in range(BENCH)]
        tokens += [f"s{i}" for i in range(SHOP_SLOTS)] + [f"it{i}" for i in range(ITEM_SLOTS)]
        tokens += [f"tr{i}" for i in range(0, 8)] + [f"opt{i}" for i in range(A.N_CHOOSE)]
        tokens += ["side:A", "side:B"] + [f"mix:{m}" for m in ("hp", "ad", "ap", "gold", "even")]
        tokens += ["f:本命", "f:唱片合约", "alive", "dead", "me:passed"]
        tokens += [f"c:{_safe(ch.key)}" for ch in gd.champions]
        tokens += [f"i:{_safe(it.name)}" for it in gd.items]
        tokens += [f"t:{_safe(t.name)}" for t in gd.traits]
        tokens += [f"a:{a.key}" for a in gd.augments]
        tokens += [f"A{i}" for i in range(A.N_ACTIONS)]
        if c.memory.enabled:
            tokens += list(MEMORY_SECTIONS) + [f"res:{r}" for r in RESULTS] + [f"seat{i}" for i in range(SEATS)]
        assert len(set(tokens)) == len(tokens), "duplicate tokens"
        self.tokens = tokens
        self.id = {t: i for i, t in enumerate(tokens)}
        g = self.id
        self.champ = {ch.key: g[f"c:{_safe(ch.key)}"] for ch in gd.champions}
        self.item = {it.name: g[f"i:{_safe(it.name)}"] for it in gd.items}
        self.trait = {t.name: g[f"t:{_safe(t.name)}"] for t in gd.traits}
        self.aug = {a.key: g[f"a:{a.key}"] for a in gd.augments}
        self.star = [0] + [g[f"*{i}"] for i in range(1, 5)]
        self.hex = [g[f"h{i}"] for i in range(BOARD)] + [g[f"b{i}"] for i in range(BENCH)]
        self.shop = [g[f"s{i}"] for i in range(SHOP_SLOTS)]
        self.itslot = [g[f"it{i}"] for i in range(ITEM_SLOTS)]
        self.level = [0] + [g[f"lv{i}"] for i in range(1, 12)]
        self.stage = [0] + [g[f"st{i}"] for i in range(1, 10)]
        self.round = [0] + [g[f"rd{i}"] for i in range(1, 8)]
        self.cap = [g[f"cap{i}"] for i in range(16)]
        self.n = [g[f"n{i}"] for i in range(17)]
        self.tier = [g[f"tr{i}"] for i in range(8)]
        self.opt = [g[f"opt{i}"] for i in range(A.N_CHOOSE)]
        self.sec = {s: g[s] for s in SECTIONS}
        self.kind = {k: g[f"kind:{k}"] for k in KINDS}
        self.choice = {k: g[f"ch:{k}"] for k in CHOICES}
        self.action_base = g["A0"]  # token id of action a is action_base + a
        if c.memory.enabled:
            self.mem = {s: g[s] for s in MEMORY_SECTIONS}
            self.result = {r: g[f"res:{r}"] for r in RESULTS}
            self.seat = [g[f"seat{i}"] for i in range(SEATS)]
        self.size = len(tokens)

    # ------------------------------------------------------------------ number buckets
    def gold(self, x: float) -> int:
        c = self.cfg
        v = int(max(0, x))
        if v >= c.gold_exact_to:
            v = min(c.gold_max, v - (v - c.gold_exact_to) % c.gold_step)
        return self.id[f"g{v}"]

    def hp(self, x: float) -> int:
        bucket = int(-(-max(0.0, x) // self.cfg.hp_step))  # rounded up, so only a dead player is in bucket 0
        return self.id[f"hp{min(self.hp_buckets - 1, bucket)}"]

    def xp(self, have: float, need: float | None) -> int:
        return self.id[f"xp{10 if not need else max(0, min(10, int(10 * have / need)))}"]

    def streak(self, s: int) -> int:
        return self.id[f"sk{max(-6, min(6, s))}"]

    # ------------------------------------------------------------------ export
    def save_tokenizer(self, folder: str | Path) -> None:
        """Write a Hugging Face tokenizer that maps a space-separated token string to these ids.

        A serving engine (vLLM) or any ``AutoTokenizer`` user can then feed ``" ".join(tokens)``.
        """
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        tok = Tokenizer(models.WordLevel(vocab=dict(self.id), unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", cls_token="[CLS]",
            sep_token="[SEP]", unk_token="[UNK]", mask_token="[MASK]", model_max_length=max(self.cfg.policy_max_len, self.cfg.duel_max_len),
        )  # fmt: skip
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        fast.save_pretrained(folder)
        with open(folder / "game_vocab.json", "w", encoding="utf-8") as fh:
            json.dump({"tokens": self.tokens, "config": asdict(self.cfg)}, fh, ensure_ascii=False)

    def text(self, ids) -> str:
        return " ".join(self.tokens[i] for i in ids if i != PAD)


# ---------------------------------------------------------------------- the policy's view
def _units(v: Vocab, out: list[int], units, flags: bool = True, markers: list[int] | None = None, copies: dict | None = None, gd=None) -> None:
    markers = markers or v.hex
    for slot, u in units:
        out.append(markers[slot])
        out.append(v.champ[u.key])
        out.append(v.star[u.star])
        if copies is not None:  # how many units of this champion and star level the player holds
            out.append(v.n[min(16, copies[(u.key, u.star)])])
        if gd is not None:  # its traits, so that "fits what I am building" can be read off
            out += [v.trait[name] for name in gd.champion(u.key).traits if name in v.trait]
        for name in u.items:
            out.append(v.item.get(name, UNK))
        if flags and u.flags:
            if u.flags.get("本命"):
                out.append(v.id["f:本命"])
            if u.flags.get("唱片合约"):
                out.append(v.id["f:唱片合约"])


def _named(v: Vocab, objects) -> list[int]:
    """Tokens of what an action touched (``jccgym.game.memory.objects_of``)."""
    out = []
    for kind, name in objects:
        tok = (v.champ if kind == "c" else v.item if kind == "i" else v.aug).get(name)
        if tok is not None:  # a mystical instrument bought from the shop has no token
            out.append(tok)
    return out


def _past(v: Vocab, p) -> list[int]:
    """The finished rounds and earlier shops a player remembers, oldest first."""
    m = v.cfg.memory
    out = [v.mem["<past>"]]
    for r in p.memory.rounds[-m.rounds :] if m.rounds > 0 else ():
        out += [v.mem["<r>"], v.stage[min(r.stage, 9)], v.round[min(r.round, 7)], v.result[r.result]]
        if m.opponents and r.opponent >= 0:
            out.append(v.seat[min(r.opponent, SEATS - 1)])
        out += [v.hp(r.hp), v.hp(r.lost), v.gold(r.gold), v.level[min(r.level, 11)], v.n[min(16, r.rerolls)], v.n[min(16, r.xp_buys)]]
        out += [v.champ[k] for k in r.bought[: m.round_buys] if k in v.champ]
    for shop in p.memory.shops[-m.shops :] if m.shops > 0 else ():
        out.append(v.mem["<seen>"])
        out += [v.champ[k] for k in shop if k in v.champ]
    return out


def _did(v: Vocab, p) -> list[int]:
    """This round's own actions so far: each as its action token followed by what it touched."""
    m = v.cfg.memory
    out = [v.mem["<did>"]]
    for action, objects in p.memory.actions[-m.actions :] if m.actions > 0 else ():
        out.append(v.action_base + action)
        out += _named(v, objects)
    return out


def encode_player(v: Vocab, game, pid: int) -> list[int]:
    """Token ids of what player ``pid`` knows. Ends with ``<act>``; not padded."""
    p = game.players[pid]
    s = v.sec
    memory = v.cfg.memory.enabled
    out = [BOS, s["<game>"], v.stage[min(game.stage, 9)], v.round[min(game.round, 7)], v.kind[game.kind], v.n[min(16, len(game.alive))]]
    out += [s["<me>"], v.level[min(p.level, 11)], v.xp(p.xp, game.xp_needed(p)), v.gold(p.gold), v.hp(p.hp), v.streak(p.streak)]
    out += [v.cap[min(15, game.board_cap(p))], v.id[f"fr{min(3, p.free_rerolls)}"], v.id[f"al{min(6, (p.actions_left + 4) // 5)}"]]
    side = p.ctx.get("真实伤害面")
    if side:
        out.append(v.id[f"side:{side}"])
    mix = p.ctx.get("混音预设")
    if mix:
        out.append(v.id[f"mix:{mix}"])
    if p.augments:
        out.append(s["<aug>"])
        out += [v.aug.get(k, UNK) for k in p.augments]
    counts = game.traits(p)
    if counts:
        out.append(s["<traits>"])
        gd = game.gd
        for name, count in sorted(counts.items(), key=lambda kv: -kv[1])[:12]:
            out += [v.trait[name], v.n[min(16, count)], v.tier[gd.trait(name).tier(count) + 1]]
    if memory:
        out += _past(v, p)
    # With ``action_markers`` every slot is announced by the token of the action that targets it
    # (sell that unit, buy that shop slot, use that item, pick that option). The policy's output
    # layer is tied to the token embeddings, so choosing a target becomes copying a token that
    # is in the context instead of recalling which action number belongs to which slot.
    am = v.cfg.action_markers
    base = v.action_base
    slot_mark = [base + A.SELL + i for i in range(len(v.hex))] if am else v.hex
    # ``unit_detail`` spells out what a player reads off the screen at a glance: for each own unit
    # how many like it are held (pairs matter), for each shop champion how many are held and
    # which traits it has. Without it those relations have to be discovered through embeddings.
    copies = None
    owned: dict[str, int] = {}
    if v.cfg.unit_detail:
        copies = {}
        for _slot, u in p.units():
            copies[(u.key, u.star)] = copies.get((u.key, u.star), 0) + 1
            owned[u.key] = owned.get(u.key, 0) + 1
    out.append(s["<board>"])
    detail_gd = game.gd if v.cfg.unit_detail else None
    _units(v, out, p.board(), markers=slot_mark, copies=copies, gd=detail_gd)
    out.append(s["<bench>"])
    _units(v, out, p.bench(), markers=slot_mark, copies=copies, gd=detail_gd)
    out.append(s["<shop>"])
    for i, key in enumerate(p.shop):
        if key is not None:
            out += [base + A.BUY + i if am else v.shop[i], v.champ.get(key, UNK)]
            if v.cfg.unit_detail and key in v.champ:
                out.append(v.n[min(16, owned.get(key, 0))])
                out += [v.trait[name] for name in game.gd.champion(key).traits if name in v.trait]
    if p.items:
        out.append(s["<items>"])
        for i, name in enumerate(p.items[:ITEM_SLOTS]):
            out += [base + A.USE + i if am else v.itslot[i], v.item.get(name, UNK)]
    if p.unlocked:
        out.append(s["<unlocked>"])
        out += [v.champ[k] for k in sorted(p.unlocked)]
    if p.pending:
        ch = p.pending[0]
        out += [s["<choice>"], v.choice.get(ch.kind, UNK)]
        for i, opt in enumerate(ch.options[: A.N_CHOOSE]):
            out.append(base + A.CHOOSE + i if am else v.opt[i])
            if ch.kind == "augment":
                out.append(v.aug.get(opt, UNK))
            elif ch.kind == "item":
                out.append(v.item.get(opt, UNK))
            elif ch.kind == "unit":
                out.append(v.champ.get(opt, UNK))
            elif ch.kind == "carousel":
                out += [v.champ.get(opt[0], UNK), v.item.get(opt[1], UNK)]
            elif isinstance(opt, str):
                out.append(v.id.get(opt, v.item.get(opt, v.champ.get(opt, UNK))))
    cfg = v.cfg
    tail = _did(v, p) if memory else []  # the last thing before <act>: what this player just did
    budget = cfg.policy_max_len - 1 - len(tail)
    if cfg.opponents != "none":
        for q in game.players:
            if q.pid == pid or not q.alive:
                continue
            part = [s["<opp>"]]
            if memory and cfg.memory.opponents:
                ago = p.memory.rounds_since_fought(q.pid)
                part += [v.seat[min(q.pid, SEATS - 1)], v.n[min(16, ago)] if ago is not None else s["<none>"]]
            part += [v.hp(q.hp), v.level[min(q.level, 11)], v.streak(q.streak)]
            if cfg.opponents == "boards":
                board = sorted(q.board(), key=lambda su: (-game.cost[su[1].key], -su[1].star))[: cfg.opponent_units]
                for _slot, u in board:
                    part += [v.champ[u.key], v.star[u.star]]
                    if cfg.opponent_items:
                        part += [v.item.get(name, UNK) for name in u.items]
            if len(out) + len(part) > budget:
                break
            out += part
    out = out[:budget] + tail
    out.append(s["<act>"])
    return out


def pad_left(seqs: list[list[int]], length: int) -> tuple[np.ndarray, np.ndarray]:
    """Left-pad to ``length``; returns ids and the attention mask."""
    ids = np.zeros((len(seqs), length), dtype=np.int32)
    mask = np.zeros((len(seqs), length), dtype=bool)
    for i, s in enumerate(seqs):
        s = s[-length:]
        ids[i, length - len(s) :] = s
        mask[i, length - len(s) :] = True
    return ids, mask


def pad_right(seqs: list[list[int]], length: int) -> tuple[np.ndarray, np.ndarray]:
    ids = np.zeros((len(seqs), length), dtype=np.int32)
    mask = np.zeros((len(seqs), length), dtype=bool)
    for i, s in enumerate(seqs):
        s = s[:length]
        ids[i, : len(s)] = s
        mask[i, : len(s)] = True
    return ids, mask


# ---------------------------------------------------------------------- two boards for the scorer
def _side(v: Vocab, team: TeamSpec, marker: int) -> list[int]:
    out = [marker, v.level[max(1, min(team.level, 11))]]
    if team.augments:
        out.append(v.sec["<aug>"])
        out += [v.aug.get(k, UNK) for k in team.augments]
    out.append(v.sec["<board>"])
    for u in sorted(team.units, key=lambda x: x.hex):
        out += [v.hex[u.hex], v.champ[u.champ], v.star[u.star]]
        out += [v.item.get(name, UNK) for name in u.items]
        if u.flags.get("本命"):
            out.append(v.id["f:本命"])
        for t in u.extra_traits:
            out.append(v.trait.get(t, UNK))
    return out


def encode_duel(v: Vocab, team_a: TeamSpec, team_b: TeamSpec) -> list[int]:
    """``[CLS] stage side-A [SEP] side-B [SEP]``; not padded. The scorer answers for side A."""
    out = [CLS, v.stage[max(1, min(team_a.stage, 9))]]
    out += _side(v, team_a, v.sec["<a>"])
    out.append(SEP)
    out += _side(v, team_b, v.sec["<b>"])
    out.append(SEP)
    return out[: v.cfg.duel_max_len]
