"""Regression checks for source-aware JoinQuant conversion warnings."""

import unittest

from ptrade_gen import _check_faithfulness


SOURCE = """
def initialize(context):
    run_daily(func=trade, time="every_bar")

def trade(context):
    pass
"""


class ScheduleFaithfulnessTests(unittest.TestCase):
    def test_reports_fixed_time_replacing_every_bar(self):
        for registration in (
            'run_daily(context, trade, "09:35")',
            'run_daily(context, func=trade, time="09:35")',
        ):
            with self.subTest(registration=registration):
                target = SOURCE.replace('run_daily(func=trade, time="every_bar")', registration)
                warnings = _check_faithfulness(target, SOURCE)
                self.assertIn("回调 trade 从逐 Bar 执行改为固定时点 09:35", warnings)

    def test_preserving_every_bar_does_not_raise_schedule_warning(self):
        target = SOURCE.replace("run_daily(func=", "run_daily(context, func=")
        warnings = _check_faithfulness(target, SOURCE)
        self.assertTrue(any("国金 PTrade" in warning for warning in warnings))
        self.assertFalse(any("固定时点" in warning for warning in warnings))


class MovingAverageFaithfulnessTests(unittest.TestCase):
    def test_history_window_requires_explicit_current_bar_policy(self):
        source = (
            "def initialize(context): pass\n"
            "def handle_data(context, data):\n"
            "    average = data[g.security].mavg(5, 'close')\n"
        )
        target = (
            "def initialize(context): pass\n"
            "def handle_data(context, data):\n"
            "    average = get_history(5, '1d', ['close'], g.security)['close'].mean()\n"
        )
        self.assertTrue(any("未明确当前 Bar" in warning
                            for warning in _check_faithfulness(target, source)))
        explicit = target.replace("g.security)", "g.security, include=True)")
        self.assertFalse(any("未明确当前 Bar" in warning
                             for warning in _check_faithfulness(explicit, source)))


class ConversionEntryTests(unittest.TestCase):
    def test_offline_daily_history_preserves_count_and_symbol(self):
        from ptrade_gen import convert_joinquant_ptrade

        source = """def initialize(context):
    g.security = '000333.XSHE'
def handle_data(context, data):
    security = g.security
    daily = attribute_history(security, 20, '1d', ['close'])
    record(price=daily['close'][-1])
"""
        result = convert_joinquant_ptrade(source, engine="easyxt_rules")
        self.assertIn("get_history(20, '1d', ['close'], security)", result["code"])
        self.assertIn("['close'].iloc[-1]", result["code"])
        self.assertEqual(result["warnings"], [])

    def test_offline_preserves_every_bar_registration(self):
        from ptrade_gen import convert_joinquant_ptrade

        source = """def initialize(context):
    run_daily(probe, time='every_bar')

def probe(context):
    pass

def handle_data(context, data):
    pass
"""
        result = convert_joinquant_ptrade(source, engine="easyxt_rules")
        self.assertIn("    probe(context)", result["code"])
        self.assertNotIn("run_daily(", result["code"])
        self.assertEqual(result["warnings"], [])

    def test_offline_exchange_valuation_requires_equivalent_data(self):
        from ptrade_gen import convert_joinquant_ptrade

        source = (
            "def initialize(context): pass\n"
            "def handle_data(context, data):\n"
            "    finance.run_query(query(finance.STK_EXCHANGE_TRADE_INFO))\n"
        )
        with self.assertRaisesRegex(ValueError, "缺少等价数据接口.*STK_EXCHANGE_TRADE_INFO"):
            convert_joinquant_ptrade(source, engine="easyxt_rules")

    def test_api_output_normalizes_exchange_and_position_index(self):
        from ptrade_gen import convert_joinquant_ptrade

        class ResponseModel:
            def chat(self, messages, max_tokens):
                return """def initialize(context):
    set_benchmark('000300.SH')
def handle_data(context, data):
    prices = get_history(20, '1d', ['close'], '000333.XSHE')
    last = prices['close'][-1]
"""

        result = convert_joinquant_ptrade("def initialize(context): pass", llm=ResponseModel())
        self.assertIn("set_benchmark('000300.SS')", result["code"])
        self.assertIn("'000333.SZ'", result["code"])
        self.assertIn("['close'].iloc[-1]", result["code"])
        self.assertEqual(result["warnings"], [])


if __name__ == "__main__":
    unittest.main()
