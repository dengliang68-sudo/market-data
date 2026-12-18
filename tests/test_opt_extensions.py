"""Offline: python -m unittest discover -s tests -p test_opt_extensions.py"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from md import opt, opt_extensions as ext, opt_rules as rules


def sample(**changes):
    values = dict(state="震荡", ma20=10., ma60=9., atr=.4, hi20=11., low10=9.,
                  vol=110., vol20_prev=100., close=9.6, open=9.5, prev_close=8.9,
                  high=10.6, low=9.4, boxlo=9., boxhi=11., eff=.35, flatslope=1.,
                  top=11., bottom=9., prev_top=11., prev_bottom=9., ma60_ok=True,
                  ma60_dn=True, ext_up=False, ext_dn=False, touch60=True, held60=True,
                  narrow=False, fresh_up=True, crossbb=False, ivp=69.)
    return pd.Series({**values, **changes})


class ExtensionTest(unittest.TestCase):
    def test_base_priority_even_if_no_contract(self):
        old = [dict(strat="R1", dir=1)]
        self.assertIs(ext.extended_signals(sample(), old), old)
        self.assertEqual(ext.metadata("R1", "510050.SH")["priority"], 0)

    def test_breakout_boundaries(self):
        row = dict(close=11.2, vol=100.)
        self.assertTrue(ext.extended_signals(sample(**row), [])[0]["strat"].startswith("L2V"))
        self.assertTrue(ext.extended_signals(sample(**row, held60=False), [])[0]["strat"].startswith("L1V"))
        for vol in (99.999, 120.):
            self.assertFalse(ext.extended_signals(sample(close=11.2, vol=vol), []))
        r = sample(**row, narrow=True, crossbb=True)
        self.assertTrue(ext.extended_signals(r, [])[0]["strat"].startswith("L2V"))
        r.fresh_up = False
        self.assertTrue(ext.extended_signals(r, [])[0]["strat"].startswith("SQ"))
        r.narrow = False
        self.assertFalse(ext.extended_signals(r, []))

    def test_range(self):
        s = ext.extended_signals(sample(), [])[0]
        self.assertEqual(s["dir"], 1)
        self.assertAlmostEqual(s["stop"], 9.2)
        self.assertAlmostEqual(s["target"], 10.4)
        for override in (dict(eff=.351), dict(flatslope=1.01), dict(ext_up=True),
                         dict(close=9.81), dict(prev_close=9.), dict(state="上升")):
            self.assertFalse(ext.extended_signals(sample(**override), []))
        put = dict(close=10.4, prev_close=11.1, open=10.5)
        s = ext.extended_signals(sample(**put), [])[0]
        self.assertEqual(s["dir"], -1)
        self.assertAlmostEqual(s["stop"], 10.8)
        self.assertAlmostEqual(s["target"], 9.6)
        for override in (dict(ma60_dn=False), dict(ext_dn=True), dict(ivp=70), dict(ivp=np.nan)):
            self.assertFalse(ext.extended_signals(sample(**put, **override), []))

    def test_exit_and_order(self):
        diag = ext.diagnostics(sample(close=10.), 180)
        self.assertTrue(diag["br_exit_call"] and diag["br_exit_put"])
        diag = ext.diagnostics(sample(close=9.9999), 180)
        self.assertFalse(diag["br_exit_call"])
        order = [ext.metadata(s, "510500.SH") for s in ("S4", "L1V", "SQ", "BR")]
        self.assertEqual([x["priority"] for x in order], [0, 1, 1, 2])
        self.assertEqual(order[-1]["exit_policy"], "BR_MA20_D3")

    def test_no_lookahead(self):
        c = pd.Series(10. + np.cos(np.arange(190)) * np.linspace(.5, .01, 190))
        bars = pd.DataFrame(dict(close=c, ma20=c.rolling(20).mean(), low=c-.1, high=c+.1, atr=.2))
        short = ext.add_features(bars.iloc[:140])
        bars.loc[140:, "close"] = 42.
        pd.testing.assert_frame_equal(short, ext.add_features(bars).iloc[:140])
        self.assertTrue(short.narrow.iloc[-1])
        self.assertFalse(short.narrow.iloc[:-1].any())

    def test_contract_selection_and_risk(self):
        ct = dict(cp="认购", maturity="20270127", days_left=40, price=.0743,
                  unit=10000, vol=20, oi=10, delta=.50)
        alt = dict(ct, delta_raw=.504)
        best = dict(ct, delta_raw=.501)
        self.assertIs(rules._pick([dict(ct, price=0), dict(ct, unit=10100), alt, best], "认购"), best)
        self.assertEqual(rules.entry_plan(ct, .5), dict(limit_price=.0891, loss_per_lot=445.5, lots_demo=4))
        with patch.object(opt, "call", return_value=pd.DataFrame(
                dict(opt_code=["510050OP.SH"]*3, per_unit=[10000, 10000, 10200],
                     name=["购1月2500", "购1月2500A", "购1月2500"]))):
            self.assertEqual(opt._contracts().adjusted.tolist()[:3], [False, True, True])


if __name__ == "__main__":
    unittest.main()
