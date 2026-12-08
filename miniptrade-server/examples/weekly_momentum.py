"""Original demo: rebalance once a week using real daily closes."""


def initialize(context):
    g.symbol = "000001.SZ"
    g.lookback = 20
    set_universe([g.symbol])
    run_weekly(context, rebalance, 1, time="09:35")


def rebalance(context):
    history = get_history(g.lookback, "1d", ["close"], g.symbol)
    if history is None or len(history) < g.lookback:
        return
    close = history["close"]
    target = 10000 if close.iloc[-1] > close.iloc[0] else 0
    order_target_value(g.symbol, target)


def handle_data(context, data):
    pass
