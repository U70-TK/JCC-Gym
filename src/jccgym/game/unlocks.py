"""Unlock conditions of the 32 unlockable champions (19.2d).

Each condition is the official mission text turned into a test. "在战斗中登场" conditions are read
off the fielded board when a player combat starts; the others are counters that fights and rounds
add to. An unlocked champion joins that player's shop odds and shows up in the rightmost shop slot
at the next refresh.
"""

from __future__ import annotations

from jccgym.game.state import BOARD


class Unlocks:
    def __init__(self, game):
        self.g = game
        gd = game.gd
        self.keys = [c.key for c in gd.roster if c.unlockable]
        self.min_level = {c.key: int((c.unlock or {}).get("min_player_level") or 0) for c in gd.roster if c.unlockable}

    # ------------------------------------------------------------------ board readers
    def _board(self, p):
        g = self.g
        out = []
        for hex_, u in p.board():
            cdef = g.gd.champion(u.key)
            traits = g.unit_traits(u) | set(g.extra_traits(u, p))
            out.append((hex_, u, cdef, traits))
        return out

    @staticmethod
    def _distinct(board, traits) -> dict[str, int]:
        """Champion name -> highest star, over fielded units having any of the traits."""
        best: dict[str, int] = {}
        for _h, u, cdef, ts in board:
            if ts & traits and u.star > best.get(cdef.name, 0):
                best[cdef.name] = u.star
        return best

    def _has(self, board, name: str, star: int = 1, items: int = 0) -> bool:
        return any(cdef.name == name and u.star >= star and len(u.items) >= items for _h, u, cdef, _t in board)

    # ------------------------------------------------------------------ checks
    def at_combat_start(self, p) -> None:
        g = self.g
        board = self._board(p)
        if not board:
            return
        pr = p.progress
        xayah = self._has(board, "霞")
        pr["_xayah"] = 1.0 if xayah else 0.0
        if xayah:
            pr["xayah_interest"] = pr.get("xayah_interest", 0.0) + pr.get("interest_round", 0.0)
        tiers = g.trait_tiers(p)
        active = sum(1 for name, t in tiers.items() if t >= 0 and not g.gd.trait(name).unique)
        front = sum(1 for h, *_ in board if h // 7 <= 1)
        d = self._distinct
        tests = {
            "可酷伯": lambda: self._has(board, "吉格斯", 2, 1),
            "艾希": lambda: any("海之歌" in ts and len(u.items) >= 2 for _h, u, _c, ts in board),
            "莎弥拉": lambda: any(ts & {"古典乐", "非主流", "花式射手"} and len(u.items) >= 2 for _h, u, _c, ts in board),
            "伊芙琳": lambda: len(d(board, {"K/DA", "非主流"})) >= 3,
            "提伯斯": lambda: self._has(board, "安妮", 2, 1),
            "拉露恩": lambda: len(d(board, {"心之钢", "天才"})) >= 4,
            "阿利斯塔": lambda: any(c.role in ("caster", "marksman") and "锁子甲" in u.items for _h, u, c, _t in board),
            "金克丝": lambda: any(ts & {"离子火花", "音乐制作人"} and len(u.items) >= 3 for _h, u, _c, ts in board),
            "凯尔": lambda: len(d(board, {"五杀乐队", "迅击鼓手"})) >= 4,
            "薇恩": lambda: sum(d(board, {"摇滚恶魔", "花式射手"}).values()) >= 5,
            "亚索": lambda: sum(d(board, {"真实伤害", "舞者"}).values()) >= 7,
            "扎克": lambda: len(d(board, {"海之歌", "主宰"})) >= 5,
            "阿卡丽(K/DA)": lambda: sum(d(board, {"K/DA"}).values()) >= 12 and "阿卡丽(真实伤害)" not in p.unlocked,
            "厄斐琉斯": lambda: self._has(board, "拉露恩", 2) or self._has(board, "永恩", 2),
            "莫德凯撒": lambda: sum(d(board, {"五杀乐队"}).values()) >= 10,
            "派克": lambda: p.gold >= 85,
            "弗拉基米尔": lambda: front == 1,
            "史密奇": lambda: active >= 8,
        }
        for key, test in tests.items():
            self._try(p, key, test)
        self._counters(p)

    def after_combat(self, p, side: int, res, won: bool, lost: bool) -> None:
        g = self.g
        pr = p.progress
        ev = res.events[side]
        tiers = g.trait_tiers(p)
        if tiers.get("高能流行", -1) >= 0:
            for s in res.unit_stats:
                if s["team"] == side and not s["summoned"] and "高能流行" in g.gd.champion(s["key"]).traits:
                    pr["hyperpop_casts"] = pr.get("hyperpop_casts", 0) + s["casts"]
                    pr["hyperpop_kills"] = pr.get("hyperpop_kills", 0) + s["kills"]
        pr["drunk_seconds"] = pr.get("drunk_seconds", 0.0) + ev.get("沉醉秒", 0.0)
        pr["gifts"] = pr.get("gifts", 0) + ev.get("礼物", 0)
        pr["inspired"] = pr.get("inspired", 0) + res.rewards[side].get("ctx", {}).get("合奏灵光", 0)
        costs = ev.get("海之歌费用")
        if costs:
            seen = set(p.ctx.get("_海之歌费用", ())) | set(costs)
            p.ctx["_海之歌费用"] = sorted(seen)
        if pr.get("_xayah"):
            pr["xayah_damage"] = pr.get("xayah_damage", 0.0) + ev.get("damage", 0.0)
            pr["xayah_player_damage"] = pr.get("xayah_player_damage", 0.0) + pr.pop("player_damage_round", 0.0)
        if p.level >= 8:
            pr["streak8"] = p.streak
        self._counters(p)

    def _counters(self, p) -> None:
        g, pr, ctx = self.g, p.progress, p.ctx
        before_carousel = g.stage < 2 or (g.stage == 2 and g.round <= int(g.gd.carousel.get("round_in_stage", 4)))
        if before_carousel:
            pr["early_rerolls"] = pr.get("rerolls", 0)
        bling = pr.get("bling_total", 0) + ctx.get("珠光贵气", 0)
        tests = {
            "璐璐": lambda: pr.get("hyperpop_casts", 0) >= 10,
            "崔丝塔娜": lambda: pr.get("hyperpop_kills", 0) >= 5,
            "萨勒芬妮": lambda: pr.get("early_rerolls", 0) >= 4,
            "锤石": lambda: pr.get("drunk_seconds", 0) >= 300,
            "孙悟空": lambda: pr.get("xayah_damage", 0) >= 25000,
            "阿卡丽(真实伤害)": lambda: bling >= 375 and "阿卡丽(K/DA)" not in p.unlocked,
            "格温": lambda: pr.get("gifts", 0) >= 250,
            "李青": lambda: pr.get("xayah_player_damage", 0) >= 40,
            "塔莉垭": lambda: len(ctx.get("_海之歌费用", ())) >= 5,
            "迦娜": lambda: pr.get("xayah_interest", 0) >= 20,
            "提莫": lambda: ctx.get("热度", 0) >= 900,
            "纳什男爵": lambda: ctx.get("乐器", 0) >= 5 and ctx.get("作曲家伤害", 0) >= 60000,
            "娑娜": lambda: pr.get("inspired", 0) >= 15,
            "洛": lambda: pr.get("streak8", 0) >= 4 or pr.get("streak8", 0) <= -3,
        }
        for key, test in tests.items():
            self._try(p, key, test)

    def _try(self, p, key: str, test) -> None:
        if key in p.unlocked or key not in self.min_level:
            return
        if p.level < self.min_level[key]:
            return
        if test():
            p.unlocked.add(key)
            p.ctx.setdefault("_force_shop", []).append(key)
            p.stats["unlocked"] = p.stats.get("unlocked", 0) + 1


__all__ = ["Unlocks", "BOARD"]
