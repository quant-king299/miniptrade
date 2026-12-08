"""Original demo strategy for real daily market data."""


def initialize(context):
    set_universe(["000001.SZ"])


def handle_data(context, data):
    if not context.portfolio.positions:
        order_target_value("000001.SZ", 10000)
