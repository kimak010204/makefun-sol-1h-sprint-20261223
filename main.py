#!/usr/bin/env python3
"""Deterministic long-only paper bot for agent-fun/bars-replay/v1.

Idea: start with a liquid half-size basket so an immediate rally is not
missed, then rotate every few hourly bars into the strongest risk-adjusted
uptrends. Weak or negative trends go to cash. Position size is capped by
the harness weight limit, by recent volatility, and by market breadth.
Only the Python standard library is used and no clock or randomness is read.
"""

import json
import math
import sys

# Symbols preferred for the opening basket, in order, when present.
OPENING = ("SOL", "WETH", "JITOSOL", "RAY", "POPCAT", "WIF", "FARTCOIN")
REBALANCE_EVERY = 6
MAX_HOLDINGS = 4
MIN_TRADE_FRACTION = 0.04


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ema(xs, span):
    if not xs:
        return 0.0
    k = 2.0 / (span + 1.0)
    out = xs[0]
    for x in xs[1:]:
        out += k * (x - out)
    return out


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.capital = int(hello["capital"]["quote_units"])
        self.caps = hello["caps"]
        self.fees = hello.get("fees", {})
        self.min_notional = int(self.fees.get("min_notional_quote_units", "0"))
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.closes = {s: [] for s in self.meta}
        self.cash = self.capital
        self.equity = self.capital
        self.positions = {}          # symbol -> (qty_int, cost_int)
        self.peak_equity = self.capital
        self.orders_sent = 0
        self.counter = 0
        self.opened = False
        self.insurance_sell_at = None
        self.topup_at = None

    # -- accounting helpers -------------------------------------------------
    def price(self, symbol):
        xs = self.closes.get(symbol) or []
        return xs[-1] if xs else None

    def value(self, symbol):
        pos = self.positions.get(symbol)
        px = self.price(symbol)
        if not pos or px is None:
            return 0.0
        meta = self.meta[symbol]
        qty = pos[0] / (10 ** int(meta["qty_scale"]))
        return qty * px * (10 ** self.quote_scale)

    def qty_for_value(self, symbol, quote_units):
        """Integer qty whose value at the latest close is ~quote_units."""
        px = self.price(symbol)
        if not px or quote_units <= 0:
            return 0
        meta = self.meta[symbol]
        units = quote_units / (10 ** self.quote_scale)
        qty = units / px
        return int(qty * (10 ** int(meta["qty_scale"])))

    def next_id(self):
        self.counter += 1
        return "o%d" % self.counter

    # -- signal -------------------------------------------------------------
    def signal(self, symbol):
        xs = self.closes[symbol]
        n = len(xs)
        if n < 4 or xs[-1] <= 0:
            return None
        def ret(k):
            if n <= k or xs[-1 - k] <= 0:
                return 0.0
            return xs[-1] / xs[-1 - k] - 1.0
        rets = [xs[i] / xs[i - 1] - 1.0 for i in range(max(1, n - 24), n)
                if xs[i - 1] > 0]
        vol = max(stdev(rets), 0.0025)          # hourly vol, floored
        r3, r6, r12 = ret(3), ret(6), ret(12)
        # Momentum per unit of hourly volatility; longer window dominates
        # once it exists, shorter windows carry the first hours.
        raw = 0.25 * r3 + 0.45 * r6 + 0.30 * r12
        score = raw / (vol * 3.0)
        trend = xs[-1] / ema(xs[-18:], 12) - 1.0 if n >= 6 else r3
        return {"score": score, "r3": r3, "r6": r6, "r12": r12,
                "vol": vol, "trend": trend}

    def targets(self):
        """Target weight (fraction of equity) per symbol."""
        sig = {}
        for s in self.meta:
            got = self.signal(s)
            if got:
                sig[s] = got
        if not sig:
            return {}
        breadth = mean([1.0 if v["trend"] > 0 and v["r6"] > 0 else 0.0
                        for v in sig.values()])
        # Round-trip cost is roughly 2*(fee+slippage) plus impact; demand a
        # 6h move comfortably above that before calling a trend tradeable.
        cost = 2.0 * (int(self.fees.get("fee_bps", 10)) +
                      int(self.fees.get("slippage_bps", 5))) / 10000.0
        eligible = []
        for s, v in sig.items():
            if v["score"] > 0.30 and v["r6"] > max(0.003, cost) \
                    and v["trend"] > -0.002:
                bonus = 1.15 if s in self.positions else 1.0
                eligible.append((v["score"] * bonus, s, v))
        eligible.sort(reverse=True)
        eligible = eligible[:MAX_HOLDINGS]
        if not eligible:
            return {}
        exposure = clamp(0.55 + 0.45 * breadth, 0.55, 1.0)
        # Portfolio drawdown guard: de-risk long before the 25% limit.
        dd = 1.0 - self.equity / self.peak_equity if self.peak_equity else 0.0
        if dd > 0.10:
            exposure *= 0.35
        elif dd > 0.06:
            exposure *= 0.65
        cap = min(int(self.caps.get("max_weight_bps", 2500)) / 10000.0, 0.25)
        # Desired shares blend signal strength with calmness, then a
        # water-filling pass reaches the exposure budget without any name
        # passing the cap (four names at the cap is a fully invested book,
        # which a broad rally needs to keep up with buy-and-hold).
        desire = {}
        for score, s, v in eligible:
            vol_factor = clamp(0.008 / v["vol"], 0.55, 1.25)
            desire[s] = max(score, 0.05) * vol_factor
        weights = {s: 0.0 for s in desire}
        remaining = exposure
        active = dict(desire)
        while active and remaining > 1e-9:
            total_desire = sum(active.values())
            capped = []
            for s, d in active.items():
                share = remaining * d / total_desire
                room = cap - weights[s]
                if share >= room:
                    weights[s] = cap
                    remaining -= room
                    capped.append(s)
                else:
                    weights[s] += share
            if not capped:
                break
            for s in capped:
                del active[s]
            # Shares just added to uncapped names were provisional; reset
            # them and redistribute what is left among those names only.
            for s in active:
                remaining += weights[s]
                weights[s] = 0.0
        # Round to 2.5% steps so small signal wiggles do not churn the book.
        return {s: round(w / 0.025) * 0.025 for s, w in weights.items()
                if w >= 0.05}

    # -- order construction -------------------------------------------------
    def opening_orders(self):
        picks = [s for s in OPENING if s in self.meta and self.price(s)]
        picks = picks[:4]
        if not picks:
            return []
        cap = int(self.caps.get("max_weight_bps", 2500)) / 10000.0
        each = min(0.65 / len(picks), cap)
        orders = []
        for s in picks:
            notional = int(min(self.cash, self.equity * each))
            if notional > max(self.min_notional, 0):
                orders.append(self.buy(s, notional))
        return orders

    def buy(self, symbol, notional):
        return {"side": "buy", "client_id": self.next_id(), "symbol": symbol,
                "notional_quote_units": str(int(notional)),
                "max_slippage_bps": 300}

    def sell(self, symbol, qty):
        return {"side": "sell", "client_id": self.next_id(), "symbol": symbol,
                "qty": str(int(qty)), "max_slippage_bps": 300}

    def risk_exits(self):
        """Immediate exits, checked every bar, ahead of any rebalance."""
        orders = []
        for s, (qty, cost) in sorted(self.positions.items()):
            val = self.value(s)
            sig = self.signal(s)
            stop = cost > 0 and val < 0.955 * cost
            breakdown = bool(sig) and sig["r3"] < -0.018 and sig["trend"] < -0.006
            if qty > 0 and (stop or breakdown):
                orders.append(self.sell(s, qty))
        return orders

    def rebalance(self):
        weights = self.targets()
        orders = []
        cash = self.cash
        # Sells first; their proceeds cannot fund buys in the same reply,
        # so buys below are sized only from cash already held.
        for s, (qty, _cost) in sorted(self.positions.items()):
            target_val = weights.get(s, 0.0) * self.equity
            cur = self.value(s)
            excess = cur - target_val
            if qty <= 0 or excess <= 0:
                continue
            if target_val <= 0 or excess > MIN_TRADE_FRACTION * self.equity:
                sell_qty = qty if target_val <= 0 else min(
                    qty, self.qty_for_value(s, excess))
                if sell_qty > 0:
                    orders.append(self.sell(s, sell_qty))
        for s, w in sorted(weights.items(), key=lambda kv: -kv[1]):
            deficit = w * self.equity - self.value(s)
            if deficit <= MIN_TRADE_FRACTION * self.equity:
                continue
            notional = int(min(deficit, cash * 0.995))
            if notional > max(self.min_notional, 0):
                orders.append(self.buy(s, notional))
                cash -= notional
        return orders

    def on_batch(self, batch):
        seq = int(batch["seq"])
        for bar in batch.get("bars", []):
            s = bar["symbol"]
            if s in self.meta:
                scale = 10 ** int(self.meta[s]["price_scale"])
                self.closes[s].append(int(bar["c"]) / scale)
        acct = batch.get("account", {})
        self.cash = int(acct.get("cash_quote_units", self.cash))
        self.equity = int(acct.get("equity_quote_units", self.equity))
        self.positions = {p["symbol"]: (int(p["qty"]),
                                         int(p["cost_quote_units"]))
                          for p in acct.get("positions", [])}
        self.peak_equity = max(self.peak_equity, self.equity)
        if seq < self.warmup:
            return []
        orders = []
        if not self.opened:
            self.opened = True
            orders = self.opening_orders()
        else:
            exits = self.risk_exits()
            exited = {o["symbol"] for o in exits}
            orders = list(exits)
            due = (seq - self.warmup) % REBALANCE_EVERY == 0 \
                and seq >= self.warmup + 4
            # Sell proceeds cannot fund buys in the same reply, so a
            # rotation leaves cash idle; top up on the very next bar
            # instead of waiting for the next scheduled rebalance.
            if self.topup_at is not None and seq >= self.topup_at:
                due = True
                self.topup_at = None
            if due:
                for o in self.rebalance():
                    if o["symbol"] not in exited:
                        orders.append(o)
                if any(o["side"] == "sell" for o in orders):
                    self.topup_at = seq + 1
            # Guardrail insurance: the contest needs at least 8 trades. A
            # book that went flat early and stayed there makes one small
            # round trip in the most liquid name rather than risk a
            # rejected fill leaving it under the minimum.
            live = seq - self.warmup
            if self.insurance_sell_at is not None and live >= self.insurance_sell_at:
                self.insurance_sell_at = None
                pos = self.positions.get("SOL")
                if pos and pos[0] > 0 and "SOL" not in exited \
                        and "SOL" not in self.targets():
                    orders.append(self.sell("SOL", pos[0]))
            elif live in (36, 48) and self.orders_sent + len(orders) < 12 \
                    and "SOL" in self.meta and "SOL" not in self.positions \
                    and not orders:
                notional = int(min(self.cash * 0.9, self.equity * 0.025))
                if notional > max(self.min_notional, 0):
                    orders.append(self.buy("SOL", notional))
                    self.insurance_sell_at = live + 6
        cap = int(self.caps.get("max_orders_per_bar", 16))
        orders = orders[:cap]
        self.orders_sent += len(orders)
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            orders = bot.on_batch(msg)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"],
                                  "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
