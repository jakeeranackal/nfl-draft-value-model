"""
NFL Draft Pick Value Model
===========================
Fits an empirical draft value curve from Pro Football Reference career AV data
(2000-2020) and compares to the Jimmy Johnson trade chart.

Usage:
    python draft_value_model.py --use-sample              # run on included data
    python draft_value_model.py --scrape --years 2000 2020 # scrape PFR (slow)
    python draft_value_model.py --use-sample --trade 3 --for 10 42
"""

import argparse
import time
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Jimmy Johnson chart (pick -> points)
# ---------------------------------------------------------------------------
# Values for picks 1-255. Beyond 100, approximately follows the decay trend.

JOHNSON_CHART = {
    1: 3000, 2: 2600, 3: 2200, 4: 1800, 5: 1700,
    6: 1600, 7: 1500, 8: 1400, 9: 1350, 10: 1300,
    11: 1250, 12: 1200, 13: 1150, 14: 1100, 15: 1050,
    16: 1000, 17: 950, 18: 900, 19: 875, 20: 850,
    21: 800, 22: 780, 23: 760, 24: 740, 25: 720,
    26: 700, 27: 680, 28: 660, 29: 640, 30: 620,
    31: 600, 32: 590, 33: 580, 34: 560, 35: 550,
    36: 540, 37: 530, 38: 520, 39: 510, 40: 500,
    41: 490, 42: 480, 43: 470, 44: 460, 45: 450,
    46: 440, 47: 430, 48: 420, 49: 410, 50: 400,
    51: 390, 52: 380, 53: 370, 54: 360, 55: 350,
    56: 340, 57: 330, 58: 320, 59: 310, 60: 300,
    61: 292, 62: 284, 63: 276, 64: 270, 65: 265,
    66: 260, 67: 255, 68: 250, 69: 245, 70: 240,
    71: 235, 72: 230, 73: 225, 74: 220, 75: 215,
    76: 210, 77: 205, 78: 200, 79: 196, 80: 193,
    81: 190, 82: 187, 83: 185, 84: 183, 85: 181,
    86: 179, 87: 177, 88: 175, 89: 173, 90: 171,
    91: 170, 92: 168, 93: 166, 94: 164, 95: 162,
    96: 160, 97: 159, 98: 158, 99: 157, 100: 156,
}

# Extend to 255 with a simple decay (halves every ~50 picks beyond 100)
for _pick in range(101, 256):
    JOHNSON_CHART[_pick] = max(1, int(JOHNSON_CHART[100] * (0.99 ** (_pick - 100))))


# ---------------------------------------------------------------------------
# Decay model
# ---------------------------------------------------------------------------


def av_decay(pick: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exponential decay: AV = a * exp(-b * pick) + c"""
    return a * np.exp(-b * pick) + c


# ---------------------------------------------------------------------------
# PFR scraper
# ---------------------------------------------------------------------------


def scrape_pfr_draft(start_year: int, end_year: int) -> pd.DataFrame:
    """
    Scrape Pro Football Reference draft tables for a range of years.
    Respects a 1-second delay between requests.

    Parameters
    ----------
    start_year : first season to scrape (e.g., 2000)
    end_year   : last season to scrape (inclusive)

    Returns
    -------
    DataFrame with columns: year, pick, player, position, team, career_av
    """
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("Install: pip install requests beautifulsoup4 lxml")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (research project; NFL draft analytics; "
            "contact: jakeeranackal@gmail.com)"
        )
    }
    all_rows = []

    for year in range(start_year, end_year + 1):
        url = f"https://www.pro-football-reference.com/years/{year}/draft.htm"
        print(f"Scraping {year}... ", end="", flush=True)

        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
        except Exception as e:
            print(f"ERROR: {e}")
            time.sleep(2)
            continue

        soup = BeautifulSoup(resp.text, "lxml")
        table = soup.find("table", {"id": "drafts"})
        if table is None:
            print("table not found, skipping")
            time.sleep(1)
            continue

        rows = table.find("tbody").find_all("tr")
        year_rows = []
        for row in rows:
            if row.get("class") and "thead" in row.get("class"):
                continue
            cells = row.find_all(["td", "th"])
            if len(cells) < 7:
                continue
            try:
                pick = int(cells[1].get_text(strip=True))
                player = cells[3].get_text(strip=True)
                position = cells[4].get_text(strip=True)
                team = cells[2].get_text(strip=True)
                # Career AV is typically column index 6 in the table
                av_text = cells[6].get_text(strip=True)
                career_av = float(av_text) if av_text else 0.0
                year_rows.append({
                    "year": year,
                    "pick": pick,
                    "player": player,
                    "position": position,
                    "team": team,
                    "career_av": career_av,
                })
            except (ValueError, IndexError):
                continue

        all_rows.extend(year_rows)
        print(f"{len(year_rows)} picks")
        time.sleep(1)  # rate limit

    return pd.DataFrame(all_rows)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class TradeResult:
    """Result of compare_trade()."""
    picks_a: list[int]
    picks_b: list[int]
    value_a_empirical: float
    value_b_empirical: float
    value_a_johnson: int
    value_b_johnson: int
    winner_empirical: str
    winner_johnson: str
    margin_empirical: float
    margin_johnson: int

    def __str__(self) -> str:
        a_str = " + ".join(f"#{p}" for p in self.picks_a)
        b_str = " + ".join(f"#{p}" for p in self.picks_b)
        lines = [
            f"\nTrade Analysis",
            f"  Side A ({a_str}): empirical={self.value_a_empirical:.2f}  Johnson={self.value_a_johnson}",
            f"  Side B ({b_str}): empirical={self.value_b_empirical:.2f}  Johnson={self.value_b_johnson}",
            f"",
            f"  Winner (empirical model): {self.winner_empirical}  (margin: {self.margin_empirical:+.2f})",
            f"  Winner (Johnson chart)  : {self.winner_johnson}  (margin: {self.margin_johnson:+d})",
        ]
        if self.winner_empirical != self.winner_johnson:
            lines.append("  ** Models DISAGREE — market pricing may be inefficient **")
        return "\n".join(lines)


class DraftValueModel:
    """
    Empirical NFL draft value curve fit from PFR career AV data.
    """

    def __init__(self) -> None:
        self._fitted = False
        self._params: Optional[tuple] = None  # (a, b, c)
        self._data: Optional[pd.DataFrame] = None
        self._position_avgs: Optional[pd.DataFrame] = None

    def fit(
        self,
        use_sample: bool = False,
        csv_path: str = "data/draft_data.csv",
        start_year: int = 2000,
        end_year: int = 2020,
    ) -> "DraftValueModel":
        """
        Load data and fit the decay curve.

        Parameters
        ----------
        use_sample : load from data/draft_sample.csv
        csv_path   : path to a previously scraped CSV
        start_year, end_year : used if neither flag is set (will scrape PFR)
        """
        if use_sample:
            print("Loading sample data from data/draft_sample.csv...")
            df = pd.read_csv("data/draft_sample.csv")
        else:
            try:
                print(f"Loading from {csv_path}...")
                df = pd.read_csv(csv_path)
            except FileNotFoundError:
                print(f"{csv_path} not found. Scraping PFR for {start_year}-{end_year}...")
                df = scrape_pfr_draft(start_year, end_year)
                df.to_csv(csv_path, index=False)
                print(f"Saved to {csv_path}")

        df = df.dropna(subset=["pick", "career_av"])
        df["pick"] = df["pick"].astype(int)
        df["career_av"] = df["career_av"].astype(float)
        df = df[(df["pick"] >= 1) & (df["pick"] <= 255)]
        self._data = df

        print(f"Fitting decay curve on {len(df)} picks...")
        self._params = self._fit_curve(df)
        print(f"  a={self._params[0]:.2f}, b={self._params[1]:.4f}, c={self._params[2]:.2f}")

        self._position_avgs = self._compute_position_averages(df)
        self._fitted = True
        print("Model ready.")
        return self

    def _fit_curve(self, df: pd.DataFrame) -> tuple:
        """Fit AV = a*exp(-b*pick) + c to binned pick averages."""
        binned = (
            df.groupby("pick")["career_av"]
            .mean()
            .reset_index()
            .sort_values("pick")
        )
        picks = binned["pick"].values.astype(float)
        avs = binned["career_av"].values.astype(float)

        p0 = [50.0, 0.02, 2.0]
        bounds = ([0, 0.001, 0], [200, 0.2, 20])
        try:
            popt, _ = curve_fit(av_decay, picks, avs, p0=p0, bounds=bounds, maxfev=5000)
        except RuntimeError:
            popt = np.array(p0)

        return tuple(popt)

    def _compute_position_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Average AV by position group and pick range."""
        df = df.copy()
        df["pick_range"] = pd.cut(
            df["pick"],
            bins=[0, 32, 64, 100, 160, 255],
            labels=["1-32 (R1)", "33-64 (R2)", "65-100 (R3)", "101-160 (R4-5)", "161+ (R6-7)"],
        )
        pos_map = {
            "QB": "QB", "LT": "OL", "LG": "OL", "C": "OL", "RG": "OL", "RT": "OL",
            "T": "OL", "G": "OL", "WR": "WR", "TE": "TE", "RB": "RB", "FB": "RB",
            "DE": "EDGE", "OLB": "EDGE", "DT": "DT", "NT": "DT",
            "CB": "CB", "S": "S", "SS": "S", "FS": "S",
            "ILB": "LB", "MLB": "LB", "LB": "LB",
        }
        df["pos_group"] = df["position"].map(pos_map).fillna("OTHER")
        return (
            df.groupby(["pos_group", "pick_range"], observed=True)["career_av"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "avg_av", "count": "n_picks"})
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def pick_value(self, pick: int) -> float:
        """Return empirical expected career AV for a given pick number."""
        if not self._fitted or self._params is None:
            raise RuntimeError("Call fit() first.")
        a, b, c = self._params
        return float(av_decay(np.array([pick]), a, b, c)[0])

    def johnson_value(self, pick: int) -> int:
        """Return Jimmy Johnson chart value for a given pick."""
        return JOHNSON_CHART.get(pick, 1)

    def compare_trade(self, picks_a: list[int], picks_b: list[int]) -> TradeResult:
        """
        Evaluate a trade between two sides.

        Parameters
        ----------
        picks_a : list of pick numbers side A gives up
        picks_b : list of pick numbers side B gives up

        Returns
        -------
        TradeResult with empirical and Johnson chart verdicts
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first.")

        val_a_emp = sum(self.pick_value(p) for p in picks_a)
        val_b_emp = sum(self.pick_value(p) for p in picks_b)
        val_a_joh = sum(self.johnson_value(p) for p in picks_a)
        val_b_joh = sum(self.johnson_value(p) for p in picks_b)

        winner_emp = "SIDE A" if val_a_emp > val_b_emp else ("SIDE B" if val_b_emp > val_a_emp else "EVEN")
        winner_joh = "SIDE A" if val_a_joh > val_b_joh else ("SIDE B" if val_b_joh > val_a_joh else "EVEN")

        return TradeResult(
            picks_a=picks_a,
            picks_b=picks_b,
            value_a_empirical=round(val_a_emp, 3),
            value_b_empirical=round(val_b_emp, 3),
            value_a_johnson=val_a_joh,
            value_b_johnson=val_b_joh,
            winner_empirical=winner_emp,
            winner_johnson=winner_joh,
            margin_empirical=round(val_a_emp - val_b_emp, 3),
            margin_johnson=val_a_joh - val_b_joh,
        )

    def print_curve_comparison(self, picks: Optional[list[int]] = None) -> pd.DataFrame:
        """Compare empirical vs Johnson chart at key pick numbers."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")

        if picks is None:
            picks = [1, 5, 10, 16, 32, 33, 48, 64, 65, 80, 100, 128, 160, 200]

        # Normalize both to pick 1 = 1.0
        emp_1 = self.pick_value(1)
        joh_1 = self.johnson_value(1)

        rows = []
        for p in picks:
            emp_raw = self.pick_value(p)
            joh_raw = self.johnson_value(p)
            rows.append({
                "pick": p,
                "empirical_av": round(emp_raw, 2),
                "johnson_pts": joh_raw,
                "empirical_norm": round(emp_raw / emp_1, 3),
                "johnson_norm": round(joh_raw / joh_1, 3),
                "delta_pct": round((emp_raw / emp_1 - joh_raw / joh_1) / (joh_raw / joh_1) * 100, 1),
            })

        df = pd.DataFrame(rows)
        print("\n=== Empirical vs Johnson Chart (normalized to pick 1 = 1.000) ===")
        print(df.to_string(index=False))
        print("\nPositive delta: empirical values pick MORE than Johnson. Negative: LESS.")
        return df

    def position_value_report(self) -> None:
        """Print position-by-pick-range AV averages."""
        if not self._fitted or self._position_avgs is None:
            raise RuntimeError("Call fit() first.")
        print("\n=== Average Career AV by Position Group and Pick Range ===")
        print(self._position_avgs.pivot_table(
            index="pos_group", columns="pick_range", values="avg_av"
        ).round(1).to_string())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="NFL Draft Pick Value Model")
    parser.add_argument("--use-sample", action="store_true")
    parser.add_argument("--scrape", action="store_true", help="Scrape PFR data")
    parser.add_argument("--years", nargs=2, type=int, default=[2000, 2020],
                        metavar=("START", "END"))
    parser.add_argument("--trade", nargs="+", type=int, dest="picks_a",
                        help="Picks on side A of trade")
    parser.add_argument("--for", nargs="+", type=int, dest="picks_b",
                        help="Picks on side B of trade")
    parser.add_argument("--curve", action="store_true", help="Print curve comparison")
    parser.add_argument("--positions", action="store_true", help="Print position value report")
    args = parser.parse_args()

    model = DraftValueModel()
    if args.scrape:
        df = scrape_pfr_draft(args.years[0], args.years[1])
        df.to_csv("data/draft_data.csv", index=False)
        print(f"Saved {len(df)} picks to data/draft_data.csv")
        model.fit(csv_path="data/draft_data.csv")
    else:
        model.fit(use_sample=args.use_sample)

    if args.curve:
        model.print_curve_comparison()

    if args.positions:
        model.position_value_report()

    if args.picks_a and args.picks_b:
        result = model.compare_trade(args.picks_a, args.picks_b)
        print(result)


if __name__ == "__main__":
    main()
