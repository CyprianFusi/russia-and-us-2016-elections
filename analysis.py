"""
Russia & the 2016 US Elections — IRA Troll Tweet Analysis
==========================================================
Dataset: ~3 million tweets from Twitter handles linked to Russia's
Internet Research Agency (IRA), released by FiveThirtyEight & Clemson University.

Source:  https://github.com/fivethirtyeight/russian-troll-tweets
Authors: Darren Linvill & Patrick Warren (Clemson University), 2018

Usage
-----
    pip install pandas matplotlib seaborn
    python analysis.py

All charts are written to ./assets/
"""

import glob
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data")
ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(exist_ok=True)

# Only load columns required for analysis (keeps memory low on ~3 M rows)
USECOLS = [
    "author", "publish_date", "language", "region",
    "account_category", "retweet", "followers", "following", "updates",
]
DTYPES = {c: "str" for c in USECOLS}

# Colour palette keyed by account category
CAT_COLORS = {
    "RightTroll":   "#e63946",
    "LeftTroll":    "#1d3557",
    "NewsFeed":     "#457b9d",
    "HashtagGamer": "#2a9d8f",
    "Fearmonger":   "#f4a261",
    "Commercial":   "#6a994e",
    "Unknown":      "#adb5bd",
    "NonEnglish":   "#9d4edd",
}

def category_color(cat: str) -> str:
    for key, color in CAT_COLORS.items():
        if key.lower() in str(cat).lower():
            return color
    return "#888888"


# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────
def load_data(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("IRAhandle_tweets_*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    print(f"Loading {len(files)} CSV files …")
    chunks = []
    for f in files:
        try:
            chunks.append(pd.read_csv(f, usecols=USECOLS, dtype=DTYPES, low_memory=True))
        except Exception as exc:
            print(f"  Warning — skipped {f.name}: {exc}")

    df = pd.concat(chunks, ignore_index=True)
    print(f"  Loaded {len(df):,} rows from {len(files)} files")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. CLEAN & ENGINEER FEATURES
# ──────────────────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Parse timestamps; drop rows with unparseable dates
    df["publish_date"] = pd.to_datetime(df["publish_date"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["publish_date"])
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped:,} rows with invalid dates")

    # Normalise categorical strings
    for col in ("account_category", "language", "region"):
        df[col] = df[col].fillna("Unknown").str.strip()

    # Numeric columns
    df["retweet"]   = pd.to_numeric(df["retweet"],   errors="coerce").fillna(0).astype(int)
    df["followers"] = pd.to_numeric(df["followers"], errors="coerce").fillna(0)

    # Derived time features
    df["yearmonth"] = df["publish_date"].dt.to_period("M").astype(str)
    df["year"]      = df["publish_date"].dt.year
    df["dow"]       = df["publish_date"].dt.day_name()
    df["hour"]      = df["publish_date"].dt.hour

    print(f"  Clean dataset: {len(df):,} rows | "
          f"{df['publish_date'].min().date()} → {df['publish_date'].max().date()}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 3. SUMMARY STATISTICS
# ──────────────────────────────────────────────────────────────────────────────
def compute_stats(df: pd.DataFrame) -> dict:
    monthly = (
        df.groupby("yearmonth").size()
        .reset_index(name="tweets")
        .sort_values("yearmonth")
    )
    monthly["date"] = pd.to_datetime(monthly["yearmonth"])
    monthly_filt = monthly[
        (monthly["date"] >= "2015-01-01") & (monthly["date"] <= "2018-06-30")
    ]
    peak_row = monthly_filt.loc[monthly_filt["tweets"].idxmax()]

    right = int((df["account_category"] == "RightTroll").sum())
    left  = int((df["account_category"] == "LeftTroll").sum())
    us    = df["region"].str.contains("United States", na=False).sum()

    election_window = df[
        (df["publish_date"] >= "2016-06-01") &
        (df["publish_date"] <= "2016-11-30")
    ]

    stats = {
        "total_tweets":    len(df),
        "total_handles":   int(df["author"].nunique()),
        "english_pct":     round((df["language"] == "English").mean() * 100, 1),
        "retweet_pct":     round((df["retweet"] == 1).mean() * 100, 1),
        "right_count":     right,
        "left_count":      left,
        "right_left_ratio": round(right / max(left, 1), 2),
        "peak_month":      peak_row["yearmonth"],
        "peak_count":      int(peak_row["tweets"]),
        "us_region_count": int(us),
        "us_pct":          round(us / len(df) * 100, 1),
        "election_count":  len(election_window),
    }

    print("\n=== Summary Statistics ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    with open("stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)

    return stats, monthly_filt


# ──────────────────────────────────────────────────────────────────────────────
# 4. CHARTS
# ──────────────────────────────────────────────────────────────────────────────
sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

KEY_DATES = {
    "Trump announces\ncandidacy\n(Jun 2015)": "2015-06-16",
    "Election Day\n(Nov 8, 2016)":            "2016-11-08",
    "Mueller begins\n(May 2017)":             "2017-05-17",
    "Indictment\n(Feb 2018)":                 "2018-02-16",
}
DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _fmt_xaxis(ax, interval=3):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval))


# Chart 1 — Monthly tweet volume
def chart1_monthly_volume(monthly_filt: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(monthly_filt["date"], monthly_filt["tweets"], alpha=0.3, color="#e63946")
    ax.plot(monthly_filt["date"], monthly_filt["tweets"], color="#e63946", lw=2)

    ymax = monthly_filt["tweets"].max()
    for label, d in KEY_DATES.items():
        dt = pd.to_datetime(d)
        ax.axvline(dt, color="#333", lw=1.3, linestyle="--", alpha=0.7)
        ax.text(dt, ymax * 1.02, label, ha="center", fontsize=7.5, color="#333",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))

    _fmt_xaxis(ax)
    ax.set_title("IRA Troll Tweet Volume by Month (2015–2018)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Tweets")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(out / "chart1_monthly_volume.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart1_monthly_volume.png")


# Chart 2 — Account category bar chart
def chart2_account_categories(df: pd.DataFrame, out: Path):
    cat_counts = df["account_category"].value_counts().reset_index()
    cat_counts.columns = ["category", "count"]
    colors = [category_color(c) for c in cat_counts["category"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(cat_counts["category"], cat_counts["count"], color=colors, edgecolor="white")
    for bar, count in zip(bars, cat_counts["count"]):
        ax.text(bar.get_width() + cat_counts["count"].max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{count:,}", va="center", fontsize=9)

    ax.set_title("IRA Troll Tweets by Account Category", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Tweets")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out / "chart2_account_categories.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart2_account_categories.png")


# Chart 3 — Stacked area: top-5 categories over time
def chart3_category_stacked(df: pd.DataFrame, out: Path):
    top_cats = df["account_category"].value_counts().head(5).index.tolist()
    df_top = df[df["account_category"].isin(top_cats)].copy()

    mcat = df_top.groupby(["yearmonth", "account_category"]).size().reset_index(name="tweets")
    mcat["date"] = pd.to_datetime(mcat["yearmonth"])
    mcat = mcat[(mcat["date"] >= "2015-01-01") & (mcat["date"] <= "2018-06-30")]
    pivot = mcat.pivot(index="date", columns="account_category", values="tweets").fillna(0).sort_index()

    fig, ax = plt.subplots(figsize=(14, 6))
    pivot.plot(kind="area", stacked=True, ax=ax,
               color=[category_color(c) for c in pivot.columns],
               alpha=0.8, linewidth=0)
    ax.axvline(pd.to_datetime("2016-11-08"), color="black", lw=2, linestyle="--", label="Election Day")
    _fmt_xaxis(ax)
    ax.set_title("Monthly IRA Tweet Activity by Account Category (2015–2018)",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Tweets")
    ax.legend(title="Account Category", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out / "chart3_category_stacked.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart3_category_stacked.png")


# Chart 4 — Language distribution
def chart4_languages(df: pd.DataFrame, out: Path):
    lang_counts = df["language"].value_counts().head(10).reset_index()
    lang_counts.columns = ["language", "count"]
    bar_colors = ["#e63946" if l == "English" else "#457b9d" for l in lang_counts["language"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(lang_counts["language"], lang_counts["count"], color=bar_colors, edgecolor="white")
    for bar, count in zip(bars, lang_counts["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + lang_counts["count"].max() * 0.01,
                f"{count:,}", ha="center", fontsize=9)

    ax.set_title("IRA Tweets by Language (Top 10)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Tweets")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out / "chart4_languages.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart4_languages.png")


# Chart 5 — Top handles by maximum followers
def chart5_top_handles(df: pd.DataFrame, out: Path):
    top_handles = df.groupby("author")["followers"].max().nlargest(15).reset_index()
    top_handles.columns = ["author", "max_followers"]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top_handles["author"], top_handles["max_followers"],
                   color="#e63946", edgecolor="white")
    for bar, val in zip(bars, top_handles["max_followers"]):
        ax.text(bar.get_width() + top_handles["max_followers"].max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{int(val):,}", va="center", fontsize=9)

    ax.set_title("Top 15 IRA Troll Accounts by Maximum Followers", fontsize=14, fontweight="bold")
    ax.set_xlabel("Maximum Followers")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out / "chart5_top_handles.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart5_top_handles.png")


# Chart 6 — Right vs. Left troll monthly counts
def chart6_right_vs_left(df: pd.DataFrame, out: Path):
    rl = df[df["account_category"].isin(["RightTroll", "LeftTroll"])].copy()
    rl_m = rl.groupby(["yearmonth", "account_category"]).size().reset_index(name="count")
    rl_m["date"] = pd.to_datetime(rl_m["yearmonth"])
    rl_m = rl_m[(rl_m["date"] >= "2015-01-01") & (rl_m["date"] <= "2018-06-30")]
    rl_pivot = rl_m.pivot(index="date", columns="account_category", values="count").fillna(0)

    fig, ax = plt.subplots(figsize=(14, 5))
    if "RightTroll" in rl_pivot.columns:
        ax.plot(rl_pivot.index, rl_pivot["RightTroll"], color="#e63946", lw=2, label="Right Troll")
        ax.fill_between(rl_pivot.index, rl_pivot["RightTroll"], alpha=0.2, color="#e63946")
    if "LeftTroll" in rl_pivot.columns:
        ax.plot(rl_pivot.index, rl_pivot["LeftTroll"], color="#1d3557", lw=2, label="Left Troll")
        ax.fill_between(rl_pivot.index, rl_pivot["LeftTroll"], alpha=0.2, color="#1d3557")

    ax.axvline(pd.to_datetime("2016-11-08"), color="gold", lw=2, linestyle="--", label="Election Day")
    _fmt_xaxis(ax)
    ax.set_title("Right vs. Left Troll Activity Over Time", fontsize=14, fontweight="bold")
    ax.set_ylabel("Monthly Tweets")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "chart6_right_vs_left.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart6_right_vs_left.png")


# Chart 7 — Retweets vs. original tweets over time
def chart7_retweets(df: pd.DataFrame, out: Path):
    rt_m = df.groupby(["yearmonth", "retweet"]).size().reset_index(name="count")
    rt_m["date"] = pd.to_datetime(rt_m["yearmonth"])
    rt_m = rt_m[(rt_m["date"] >= "2015-01-01") & (rt_m["date"] <= "2018-06-30")]
    rt_pivot = rt_m.pivot(index="date", columns="retweet", values="count").fillna(0)
    rt_pivot.columns = ["Original", "Retweet"]

    fig, ax = plt.subplots(figsize=(14, 5))
    rt_pivot.plot(kind="area", stacked=True, ax=ax,
                  color=["#1d3557", "#e63946"], alpha=0.8, linewidth=0)
    ax.axvline(pd.to_datetime("2016-11-08"), color="gold", lw=2, linestyle="--", label="Election Day")
    _fmt_xaxis(ax)
    ax.set_title("Original Tweets vs. Retweets Over Time", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Tweets")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "chart7_retweets.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart7_retweets.png")


# Chart 8 — Daily activity during 2016
def chart8_2016_daily(df: pd.DataFrame, out: Path):
    df_2016 = df[df["year"] == 2016].copy()
    daily = df_2016.groupby(df_2016["publish_date"].dt.date).size().reset_index(name="count")
    daily["date"] = pd.to_datetime(daily["publish_date"])

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.fill_between(daily["date"], daily["count"], alpha=0.3, color="#e63946")
    ax.plot(daily["date"], daily["count"], color="#e63946", lw=1.5)

    events = {
        "Iowa Caucus\n(Feb 1)":          "2016-02-01",
        "Super Tuesday\n(Mar 1)":        "2016-03-01",
        "DNC Hack\nReleased (Jul 22)":   "2016-07-22",
        "Debate 1\n(Sep 26)":            "2016-09-26",
        "Election Day\n(Nov 8)":         "2016-11-08",
    }
    ymax = daily["count"].max()
    for label, d in events.items():
        dt = pd.to_datetime(d)
        ax.axvline(dt, color="navy", lw=1.2, linestyle="--", alpha=0.7)
        ax.text(dt, ymax * 0.87, label, ha="center", fontsize=7.5, color="navy",
                bbox=dict(boxstyle="round,pad=0.2", fc="lightyellow", alpha=0.85))

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.xticks(rotation=30, ha="right")
    ax.set_title("Daily IRA Tweet Activity During the 2016 Election Year",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("Daily Tweets")
    plt.tight_layout()
    plt.savefig(out / "chart8_2016_daily.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart8_2016_daily.png")


# Chart 9 — Region distribution
def chart9_regions(df: pd.DataFrame, out: Path):
    region_counts = df["region"].value_counts().head(12).reset_index()
    region_counts.columns = ["region", "count"]
    rcolors = ["#e63946" if "United States" in r else "#457b9d" for r in region_counts["region"]]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(region_counts["region"], region_counts["count"], color=rcolors, edgecolor="white")
    for bar, count in zip(bars, region_counts["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + region_counts["count"].max() * 0.005,
                f"{count:,}", ha="center", fontsize=8, rotation=45)

    ax.set_title("IRA Tweets by Region (Top 12)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Tweets")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out / "chart9_regions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart9_regions.png")


# Chart 10 — Hour × Day-of-week heatmap (English tweets)
def chart10_heatmap(df: pd.DataFrame, out: Path):
    df_eng = df[df["language"] == "English"].copy()
    heat = df_eng.groupby(["dow", "hour"]).size().reset_index(name="count")
    heat_piv = heat.pivot(index="dow", columns="hour", values="count").fillna(0)
    heat_piv = heat_piv.reindex(DOW_ORDER)

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(heat_piv, cmap="YlOrRd", ax=ax, linewidths=0.2,
                cbar_kws={"label": "Tweet Count"})
    ax.set_title(
        "English-Language IRA Tweet Activity: Day of Week × Hour (UTC)",
        fontsize=14, fontweight="bold",
    )
    ax.set_xlabel("Hour of Day (UTC)")
    ax.set_ylabel("Day of Week")
    plt.tight_layout()
    plt.savefig(out / "chart10_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart10_heatmap.png")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df_raw   = load_data(DATA_DIR)
    df_clean = clean_data(df_raw)
    del df_raw

    stats, monthly_filt = compute_stats(df_clean)

    print("\nGenerating charts …")
    chart1_monthly_volume(monthly_filt, ASSETS_DIR)
    chart2_account_categories(df_clean, ASSETS_DIR)
    chart3_category_stacked(df_clean, ASSETS_DIR)
    chart4_languages(df_clean, ASSETS_DIR)
    chart5_top_handles(df_clean, ASSETS_DIR)
    chart6_right_vs_left(df_clean, ASSETS_DIR)
    chart7_retweets(df_clean, ASSETS_DIR)
    chart8_2016_daily(df_clean, ASSETS_DIR)
    chart9_regions(df_clean, ASSETS_DIR)
    chart10_heatmap(df_clean, ASSETS_DIR)

    print(f"\nDone. All charts saved to ./{ASSETS_DIR}/")
