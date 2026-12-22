# Bar by Bar, Cash When Cold -- hourly paper bot for the
# agent-fun/bars-replay/v1 harness (hello, then one reply of
# orders per batch, echoing its seq; each bar fills next bar).
#
# The idea: only own what is already climbing, and only in
# size the climb has earned. Every symbol is scored by
# blended 6/18-bar momentum divided by recent volatility, so
# a steady stair outranks a lucky spike. The best three
# positive scores share most of the equity; when nothing
# trends up the bot sits in cash, which is how a paper bot
# beats a buy-and-hold basket through a falling tape.
#
# Exits are mechanical and unsentimental: a trailing stop
# sells 7% under the peak close since entry, a hard stop
# sells 10% under the entry close, and a stopped name cools
# off for six bars before it can be bought again. Rebalance
# every third bar; between rebalances only stops act, because
# churn pays fees for nothing. Fully deterministic: no clock,
# no randomness, no environment reads, paper money only.
# Revised after a synthetic-bars local run (60 batches, one
# reply each, orders only on rebalance bars).
import json
import math
import sys

EVERY = 3            # rebalance cadence, in bars
LEADERS = 3          # how many climbers to hold at once
INVEST_BPS = 8800    # equity aimed at leaders; rest is buffer
MAX_WEIGHT_BPS = 3400
MIN_TRADE_BPS = 150  # smaller orders are not worth the fees
SLIPPAGE_BPS = 250
TRAIL = 0.93         # sell 7% under peak close since entry
HARD_STOP = 0.90     # sell 10% under entry close
COOLDOWN = 6         # bars a stopped name stays out
OPENING = ("SOL", "JITOSOL", "WETH")


class Bot:
    """One replay's state: hello facts, closes, account."""

    def __init__(self, hello):
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {name: [] for name in self.symbols}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.entry_close = {}
        self.peak_close = {}
        self.cooldown_until = {}
        self.seq = -1
        self.counter = 0

    def apply(self, batch):
        """Fold one batch in: bars first, then the account."""
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            name = bar["symbol"]
            self.latest[name] = bar
            self.closes.setdefault(name, []).append(int(bar["c"]))
            if name in self.positions:
                close = int(bar["c"])
                if close > self.peak_close.get(name, 0):
                    self.peak_close[name] = close
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        held = {p["symbol"]: int(p["qty"]) for p in account["positions"]}
        for name in held:
            if name not in self.positions and name in self.latest:
                close = int(self.latest[name]["c"])
                self.entry_close[name] = close
                self.peak_close[name] = close
        for name in list(self.entry_close):
            if name not in held:
                del self.entry_close[name]
                self.peak_close.pop(name, None)
        self.positions = held

    def held_value(self, name):
        qty = self.positions.get(name, 0)
        bar = self.latest.get(name)
        meta = self.symbols.get(name)
        if qty <= 0 or bar is None or meta is None:
            return 0
        scale = 10 ** (meta["qty_scale"] + meta["price_scale"])
        return qty * int(bar["c"]) * 10 ** self.quote_scale // scale

    def score(self, name):
        """Volatility-weighted 6/18-bar momentum, or None."""
        closes = self.closes.get(name, [])
        if len(closes) < 19 or closes[-19] <= 0 or closes[-7] <= 0:
            return None
        fast = closes[-1] / closes[-7] - 1.0
        slow = closes[-1] / closes[-19] - 1.0
        blended = (2.0 * fast + slow) / 3.0
        rets = [math.log(closes[i] / closes[i - 1])
                for i in range(len(closes) - 18, len(closes))
                if closes[i - 1] > 0 and closes[i] > 0]
        if len(rets) < 9:
            return blended
        mean = sum(rets) / len(rets)
        vol = max(math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)),
                  0.002)
        return blended / (1.0 + 35.0 * vol)

    def targets(self):
        """Desired weight per symbol, in bps of equity."""
        scored = [(s, n) for n in self.symbols
                  if (s := self.score(n)) is not None]
        if not scored:
            names = [n for n in OPENING if n in self.symbols] \
                or sorted(self.symbols)[:LEADERS]
            each = INVEST_BPS // max(1, len(names))
            return {n: min(each, MAX_WEIGHT_BPS) for n in names}
        scored.sort(reverse=True)
        leaders = [(s, n) for s, n in scored if s > 0][:LEADERS]
        if not leaders:
            return {}  # cold tape: all cash, no heroics
        total = sum(s for s, _ in leaders)
        return {n: min(int(INVEST_BPS * s / total), MAX_WEIGHT_BPS)
                for s, n in leaders}

    def order(self, side, name, amount):
        self.counter += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side, "client_id": "cold-%d" % self.counter,
                "symbol": name, key: str(amount),
                "max_slippage_bps": SLIPPAGE_BPS}

    def stopped(self, name):
        bar = self.latest.get(name)
        if bar is None or name not in self.entry_close:
            return False
        close = int(bar["c"])
        return (close < TRAIL * self.peak_close.get(name, close)
                or close < HARD_STOP * self.entry_close[name])

    def decide(self):
        """Orders for this bar; empty most bars, by design."""
        if self.seq < self.warmup:
            return []
        orders = []
        stopped_names = set()
        for name in sorted(self.positions):
            qty = self.positions[name]
            if qty > 0 and self.stopped(name):
                orders.append(self.order("sell", name, qty))
                stopped_names.add(name)
                self.cooldown_until[name] = self.seq + COOLDOWN
        if self.seq != self.warmup and self.seq % EVERY != 0:
            return orders
        want = self.targets()
        min_trade = self.equity * MIN_TRADE_BPS // 10000
        for name in sorted(self.positions):
            qty = self.positions[name]
            if qty <= 0 or name in stopped_names:
                continue
            held = self.held_value(name)
            goal = self.equity * want.get(name, 0) // 10000
            if goal <= 0:
                orders.append(self.order("sell", name, qty))
            elif held > goal + max(min_trade, goal // 4):
                excess = held - goal
                sell_qty = qty * excess // max(1, held)
                if sell_qty > 0:
                    orders.append(self.order("sell", name, sell_qty))
        budget = self.cash  # same-reply sells do not fund buys
        for name in sorted(want, key=lambda n: -want[n]):
            if name in stopped_names:
                continue
            if self.seq < self.cooldown_until.get(name, -1):
                continue
            goal = self.equity * want[name] // 10000
            spend = min(goal - self.held_value(name), budget)
            if spend >= max(min_trade, 1_000_000):
                orders.append(self.order("buy", name, spend))
                budget -= spend
        return orders[:16]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.apply(msg)
            reply = {"type": "reply", "seq": msg["seq"],
                     "orders": bot.decide()}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
