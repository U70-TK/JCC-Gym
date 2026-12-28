"""Trait systems that live between fights: progress counters turned into rewards.

Fights only add to the player's ``ctx`` counters (see the traits in ``jccgym.content.traits``).
This module pays out when a counter crosses a level. Thresholds and formulas come from the JCC
trait texts; the reward contents come from ``configs/game/tables.yaml`` (TFT fallback, labelled
there), because JCC does not publish them.
"""

from __future__ import annotations

from jccgym.game.rewards import pick_weighted

INSTRUMENTS = {1: "召唤:架子鼓", 2: "召唤:手风琴", 3: "召唤:班卓琴", 4: "召唤:小号", 5: "召唤:小提琴"}


class TraitMeta:
    def __init__(self, game):
        self.g = game
        self.t = game.gd.tables

    # ------------------------------------------------------------------ helpers
    def _ladder(self, p, counter: str, table_key: str, paid_key: str) -> None:
        """Pay every level of a threshold table that the counter has newly reached."""
        table = self.t.get(table_key)
        if not table:
            return
        value = p.ctx.get(counter, 0)
        if not value:
            return
        paid = int(p.ctx.get(paid_key, 0))
        while paid < len(table) and value >= table[paid][0]:
            self.g.grant(p, table[paid][1])
            paid += 1
        p.ctx[paid_key] = paid

    def _fielded(self, p, name: str) -> bool:
        return any(self.g.gd.champion(u.key).name == name for _i, u in p.board())

    # ------------------------------------------------------------------ round start
    def round_start(self, p) -> None:
        g = self.g
        tiers = g.trait_tiers(p)
        # 心之钢: a 本命 selector at (3), a second one at (5)
        hs = tiers.get("心之钢", -1)
        for need, item in ((1, "本命选择器#1"), (2, "本命选择器#2")):
            if hs >= need and not p.ctx.get(item):
                p.ctx[item] = 1
                g.give_item(p, item)
        # 国风 (4): one of the two scrolls
        if tiers.get("国风", -1) >= 2 and not p.ctx.get("绘卷"):
            p.ctx["绘卷"] = 1
            g.offer(p, "item", ["天祈绘卷", "异兽绘卷"])
        # 唱片大亨: a contract now and every 4 rounds
        if "唱片大亨" in tiers:
            n = g.gd.trait("唱片大亨").tier_nums(0)
            p.ctx["合约回合"] = p.ctx.get("合约回合", n[0]) + 1
            if p.ctx["合约回合"] >= n[0]:
                p.ctx["合约回合"] = 0
                g.give_item(p, "蒙多医生的唱片合约")
        # 音乐总监: 娑娜 guests with the band the board has most of, unless one was chosen
        if "音乐总监" in tiers and "客串" not in p.ctx:
            counts = g.traits(p)
            p.ctx["客串"] = max(("K/DA", "五杀乐队", "真实伤害", "离子火花", "心之钢"), key=lambda b: counts.get(b, 0))
        # 独立音乐人: the champion 萨勒芬妮 brought after the last player combat
        gift = p.ctx.pop("_萨勒芬妮", None)
        if gift:
            g.give_unit(p, gift, 1, from_pool=True)
        # 合奏: every 7 灵光一闪 pay copies of 合奏 champions
        need = 7
        while p.ctx.get("合奏灵光", 0) >= need:
            p.ctx["合奏灵光"] -= need
            self._collab_cashout(p)
        # 真实伤害: every 4 player combats, cash the 珠光贵气 in or keep going
        td = self.t.get("true_damage")
        if td and tiers.get("真实伤害", -1) >= 0 and p.ctx.get("真实伤害对战", 0) >= td.get("cashout_every", 4):
            p.ctx["真实伤害对战"] = 0
            g.offer(p, "option", ["cash", "keep"], apply="bling_choice")

    def bling_choice(self, p, option: str) -> None:
        if option != "cash":
            return
        levels = self.t["true_damage"]["levels"]
        bling = p.ctx.get("珠光贵气", 0)
        row = max((lv for lv in levels if bling >= lv[0]), key=lambda lv: lv[0], default=None)
        if row is not None:
            self.g.grant(p, row[1])
        p.progress["bling_total"] = p.progress.get("bling_total", 0) + bling
        p.ctx["珠光贵气"] = 0

    def _collab_cashout(self, p) -> None:
        g = self.g
        table = g.gd.collab.get("cashout_by_stage", {})
        row = table.get(str(max(g.stage, 2))) or table.get("5+")
        if not row:
            return
        reward = pick_weighted(g.rng, row["rewards"])
        group = [k for k in g.cost if g.gd.champion(k).name in g.collab_group and not g.gd.champion(k).special]
        for spec in reward["units"]:
            pool = [k for k in group if g.cost[k] == spec["cost"]]
            for _ in range(int(spec.get("count", 1))):
                if pool:
                    g.give_unit(p, g.rng.choice(pool), 1, from_pool=True)
                else:
                    g.give_random_unit(p, int(spec["cost"]))

    # ------------------------------------------------------------------ fights
    def combat_start(self, p) -> None:
        """Hand the fight what it needs to know about the planning phase."""
        # 崔斯特 draws one card per champion in the shop, and only pays if the shop was refreshed
        p.ctx["商店弈子"] = sum(1 for k in p.shop if k is not None and k in self.g.cost)
        p.ctx["商店已刷新"] = 1 if p.progress.get("rerolled_round") else 0

    def combat_end(self, p, side: int, res, won: bool, lost: bool) -> None:
        g = self.g
        tiers = g.trait_tiers(p)
        self._ladder(p, "热度", "hyperpop", "热度已领")
        self._ladder(p, "8比特得分", "eight_bit", "8比特已领")
        if tiers.get("真实伤害", -1) >= 0:
            p.ctx["真实伤害对战"] = p.ctx.get("真实伤害对战", 0) + 1
        ion = self.t.get("ionic_spark")
        if ion and p.ctx.get("离子火花对战", 0) >= ion.get("every", 2):
            p.ctx["离子火花对战"] = 0
            g.give_gold(p, ion.get("gold", 0))
            g.give_item(p, g.rng.choice(ion["charms"]))
        if self._fielded(p, "萨勒芬妮"):
            self._seraphine(p)
        # 异兽绘卷: experience for a win, out of the game after two losses in a row
        if p.ctx.get("异兽"):
            n = g.gd.item("异兽绘卷").desc_nums()
            if won:
                g.give_xp(p, n[5] if p.level >= n[4] else n[3])
            elif lost and p.streak <= -int(n[2]):
                p.hp = 0.0
        three = sum(1 for _i, u in p.units() if u.star >= 3)
        sera = self.t.get("seraphine", {})
        if self._fielded(p, "萨勒芬妮"):
            if three >= 1 and not p.ctx.get("明日新星奖励"):
                p.ctx["明日新星奖励"] = 1
                g.grant(p, sera.get("rising_star", []))
            if three >= 4 and not p.ctx.get("超级巨星奖励"):
                p.ctx["超级巨星奖励"] = 1
                g.grant(p, sera.get("superstar", []))

    def _seraphine(self, p) -> None:
        """Her bank grows each player combat and buys the champion she brings next round."""
        g, s = self.g, self.t.get("seraphine")
        if not s:
            return
        stage = min(g.stage, len(s["bank_by_stage"])) - 1
        bank = p.ctx.get("萨勒芬妮银行", 0.0) + s["bank_by_stage"][stage]
        owned = {u.key for _i, u in p.units()}
        pick = None
        if g.stage >= s.get("tailored_from_stage", 3) and g.rng.random() < s.get("tailored_chance", 0.5):
            tailored = [u.key for _i, u in p.board() if g.cost[u.key] <= 5 and s["tailored_price"][g.cost[u.key] - 1] <= bank]
            if tailored:
                pick = g.rng.choice(tailored)
                bank -= s["tailored_price"][g.cost[pick] - 1]
        if pick is None:
            affordable = [c for c in (1, 2, 3, 4, 5) if s["random_price"][c - 1] <= bank]
            cost = max(affordable) if affordable and g.stage >= s.get("tailored_from_stage", 3) else 1
            pool = [k for k in g.available(p, cost) if k not in owned] or g.available(p, cost)
            if pool:
                pick = g.rng.choice(pool)
                bank -= s["random_price"][cost - 1]
        p.ctx["萨勒芬妮银行"] = max(0.0, bank)
        if pick:
            p.ctx["_萨勒芬妮"] = pick

    # ------------------------------------------------------------------ 作曲家's instruments
    def maybe_instrument(self, p, shop: list) -> None:
        g = self.g
        owned = set(p.ctx.get("乐器列表", ()))
        for i, key in enumerate(shop):
            if key is None:
                continue
            cost = g.cost.get(key, 0)
            inst = INSTRUMENTS.get(cost)
            if inst and inst not in owned and inst not in shop and g.rng.random() < g.rules.instrument_shop_chance:
                if key in g.pool.count:
                    pass  # the champion was never taken from the pool for this slot
                shop[i] = inst

    def bought_instrument(self, p, key: str) -> None:
        owned = list(p.ctx.get("乐器列表", ()))
        if key not in owned:
            owned.append(key)
        p.ctx["乐器列表"] = owned
        p.ctx["乐器"] = len(owned)
