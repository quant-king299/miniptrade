"""Original demo: compare two moving averages on real daily bars."""


def initialize(context):
    g.symbol = "000001.SZ"
    g.short_window = 10
    g.long_window = 30
    set_universe([g.symbol])


def handle_data(context, data):
    history = get_history(g.long_window, "1d", ["close"], g.symbol)
    if history is None or len(history) < g.long_window:
        return
    close = history["close"]
    if close.tail(g.short_window).mean() > close.mean():
        order_target_value(g.symbol, 10000)
    else:
        order_target(g.symbol, 0)
