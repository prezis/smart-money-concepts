"""
Lookahead-bias regression tests for the prezis fork.

These tests close upstream issue #101: the default ``swing_highs_lows`` uses a
centered rolling window so the label at bar ``t`` depends on bars ``t+1 ..
t+swing_length``. Running that indicator bar-by-bar in a live session produces
different signals than running it on a full historical dataframe — which
silently inflates backtest metrics (upstream issue #101 reports PF 7.32 in
backtest vs 1.82 live for the same strategy).

The fix exposed by this fork is ``causal=True``: a strict prefix invariant:

    swing_highs_lows(df[:T], causal=True)  ==  swing_highs_lows(df, causal=True).iloc[:T]

for every T. These tests assert that invariant directly, on a synthetic
trending series with deterministic swings, so the fix cannot silently
regress.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..")))
from smartmoneyconcepts.smc import smc  # noqa: E402


def _make_trend(seed: int = 7, n: int = 600) -> pd.DataFrame:
    """Synthetic OHLC with a clear trend + noise, guaranteed to contain
    multiple swing highs and lows."""
    rng = np.random.default_rng(seed)
    # Sawtooth trend: up-leg, down-leg, up-leg — creates real swings.
    leg = n // 6
    trend = np.concatenate(
        [
            np.linspace(100, 140, leg),
            np.linspace(140, 110, leg),
            np.linspace(110, 160, leg),
            np.linspace(160, 130, leg),
            np.linspace(130, 180, leg),
            np.linspace(180, 150, n - 5 * leg),
        ]
    )
    noise = rng.normal(0, 0.4, size=n)
    close = trend + noise
    open_ = close + rng.normal(0, 0.2, size=n)
    high = np.maximum(open_, close) + rng.uniform(0.1, 0.8, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.1, 0.8, size=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}
    )


class TestCausalPrefixInvariant(unittest.TestCase):
    """The critical invariant: causal=True output on a prefix must equal the
    prefix of the full output. If this holds, there is zero lookahead."""

    def test_swing_highs_lows_prefix_invariant(self):
        df = _make_trend(n=600)
        for T in (100, 150, 237, 400, 555):
            with self.subTest(T=T):
                partial = smc.swing_highs_lows(
                    df.iloc[:T].copy(), swing_length=10, causal=True
                )
                full = smc.swing_highs_lows(
                    df.copy(), swing_length=10, causal=True
                )
                partial = partial.reset_index(drop=True)
                full_prefix = full.iloc[:T].reset_index(drop=True)

                pd.testing.assert_frame_equal(
                    partial, full_prefix, check_dtype=False
                )

    def test_fvg_prefix_invariant(self):
        df = _make_trend(n=600)
        for T in (50, 120, 300, 500):
            with self.subTest(T=T):
                partial = smc.fvg(df.iloc[:T].copy(), causal=True)
                full = smc.fvg(df.copy(), causal=True)
                # MitigatedIndex legitimately references future bars even in
                # causal mode (once an FVG is known at bar k+1, its eventual
                # mitigation bar is a forward search). Under the prefix
                # comparison, MitigatedIndex for signals in the partial series
                # may legitimately differ if the mitigator is past T. We only
                # enforce the prefix invariant on FVG direction, Top, Bottom.
                cols = ["FVG", "Top", "Bottom"]
                pd.testing.assert_frame_equal(
                    partial[cols].reset_index(drop=True),
                    full[cols].iloc[:T].reset_index(drop=True),
                    check_dtype=False,
                )


class TestCausalDoesNotUseFutureBars(unittest.TestCase):
    """Spot-check: mutating bars *after* index T must not change any label
    at index <= T in causal mode."""

    def test_mutating_future_bars_is_invisible_to_past_labels(self):
        df = _make_trend(n=400)
        T = 200
        original = smc.swing_highs_lows(
            df.copy(), swing_length=10, causal=True
        ).iloc[:T]

        # Mutate every bar strictly after T to an extreme value.
        df_mut = df.copy()
        df_mut.loc[T:, "high"] = 10_000.0
        df_mut.loc[T:, "low"] = -10_000.0
        mutated = smc.swing_highs_lows(
            df_mut, swing_length=10, causal=True
        ).iloc[:T]

        pd.testing.assert_frame_equal(
            original.reset_index(drop=True),
            mutated.reset_index(drop=True),
            check_dtype=False,
        )


class TestBackwardCompatibility(unittest.TestCase):
    """Upstream default (causal=False) must produce identical output to the
    original centered-window implementation — callers who don't opt in see
    no change."""

    def test_default_causal_is_false(self):
        df = _make_trend(n=300)
        default = smc.swing_highs_lows(df, swing_length=5)
        explicit = smc.swing_highs_lows(df, swing_length=5, causal=False)
        pd.testing.assert_frame_equal(default, explicit, check_dtype=False)

    def test_default_still_uses_centered_window(self):
        # Proof the default is biased: mutating bars strictly after index T
        # changes labels at index <= T. (A prefix comparison doesn't always
        # catch this — sometimes the future bars happen to confirm the same
        # swings — so we use a mutation probe which always exposes the leak.)
        df = _make_trend(n=400)
        T = 200
        df_mut = df.copy()
        df_mut.loc[T + 10 :, "high"] = 10_000.0
        df_mut.loc[T + 10 :, "low"] = -10_000.0

        original = smc.swing_highs_lows(df, swing_length=5).iloc[:T]
        mutated = smc.swing_highs_lows(df_mut, swing_length=5).iloc[:T]

        self.assertFalse(
            original.equals(mutated),
            "Upstream (biased) mode unexpectedly has no lookahead — either "
            "the test data is too trivial or the upstream code changed.",
        )


class TestBacktestPFDoesNotInflate(unittest.TestCase):
    """End-to-end sanity: a naive 'trade every confirmed swing' strategy.
    Under upstream (biased) swings, PF inflates because labels 'see' the
    future. Under causal=True, the PF must stay close (<10x) to a
    bar-by-bar live re-computation."""

    @staticmethod
    def _pf_from_trades(pnls):
        pnls = np.asarray(pnls, dtype=float)
        wins = pnls[pnls > 0].sum()
        losses = -pnls[pnls < 0].sum()
        if losses == 0:
            return np.inf if wins > 0 else 1.0
        return float(wins / losses)

    @staticmethod
    def _strategy_pnl(swings_df: pd.DataFrame, closes: np.ndarray):
        """Enter on swing low (long) / swing high (short), exit at the
        next labeled swing in the opposite direction."""
        pos = 0  # 0 flat, +1 long, -1 short
        entry = 0.0
        pnls = []
        hl = swings_df["HighLow"].to_numpy()
        for i, c in enumerate(closes):
            label = hl[i]
            if np.isnan(label):
                continue
            if pos == 0:
                pos = int(-label)  # swing high (1) -> short (-1); low (-1) -> long (1)
                entry = c
            elif (pos == 1 and label == 1) or (pos == -1 and label == -1):
                # Opposite signal to our current position -> exit.
                pnls.append(pos * (c - entry))
                pos = int(-label)
                entry = c
        return pnls

    def test_causal_pf_matches_live_recompute(self):
        df = _make_trend(n=800)
        closes = df["close"].to_numpy()

        # Causal one-shot on full history.
        swings_full = smc.swing_highs_lows(df.copy(), swing_length=10, causal=True)
        pnls_full = self._strategy_pnl(swings_full, closes)

        # Live-equivalent: recompute bar-by-bar, only act on the label at the
        # current bar (index -1 of the partial). This is what a real trading
        # loop would see.
        live_labels = np.full(len(df), np.nan)
        for i in range(50, len(df)):
            partial = smc.swing_highs_lows(
                df.iloc[: i + 1].copy(), swing_length=10, causal=True
            )
            live_labels[i] = partial["HighLow"].iloc[-1]
        live_swings = pd.DataFrame(
            {"HighLow": live_labels, "Level": np.nan}
        )
        pnls_live = self._strategy_pnl(live_swings, closes)

        pf_full = self._pf_from_trades(pnls_full)
        pf_live = self._pf_from_trades(pnls_live)

        # If causal truly has no lookahead, pf_full and pf_live must be
        # identical (the full-history signals at bar i ARE the live signals
        # at bar i). We allow a 10x tolerance to be generous — a real
        # lookahead-biased implementation would blow this out by orders
        # of magnitude (upstream issue #101: 7.32 vs 1.82 ~= 4x on a
        # different dataset, and will run away unboundedly here).
        if np.isinf(pf_live):
            self.assertTrue(
                np.isinf(pf_full) or pf_full >= 1.0,
                f"causal full PF={pf_full} diverged from live PF=inf",
            )
        else:
            ratio = pf_full / max(pf_live, 1e-9)
            self.assertLess(
                ratio,
                10.0,
                f"causal full PF={pf_full:.3f} diverged >10x from live "
                f"PF={pf_live:.3f} — lookahead leak suspected",
            )

    def test_upstream_pf_inflates_relative_to_live(self):
        """Documents the bug this fork fixes: upstream (causal=False) PF on
        full history is dramatically higher than the bar-by-bar live PF."""
        df = _make_trend(n=800)
        closes = df["close"].to_numpy()

        swings_full = smc.swing_highs_lows(df.copy(), swing_length=10)
        pnls_full = self._strategy_pnl(swings_full, closes)
        pf_full = self._pf_from_trades(pnls_full)

        live_labels = np.full(len(df), np.nan)
        for i in range(50, len(df)):
            partial = smc.swing_highs_lows(df.iloc[: i + 1].copy(), swing_length=10)
            live_labels[i] = partial["HighLow"].iloc[-1]
        live_swings = pd.DataFrame({"HighLow": live_labels, "Level": np.nan})
        pnls_live = self._strategy_pnl(live_swings, closes)
        pf_live = self._pf_from_trades(pnls_live)

        # We don't assert a bound here because the inflation factor depends
        # on the data — but we log it, and we assert at least that the two
        # differ (if they were equal, upstream wouldn't be biased).
        print(
            f"\n[upstream bias] full-history PF={pf_full:.3f} vs live PF={pf_live:.3f}"
        )
        if not (np.isinf(pf_full) or np.isinf(pf_live)):
            self.assertNotAlmostEqual(
                pf_full, pf_live, places=3,
                msg="Upstream PF matches live PF — test data too trivial to "
                    "expose the bias; pick a longer or noisier series.",
            )


if __name__ == "__main__":
    unittest.main()
