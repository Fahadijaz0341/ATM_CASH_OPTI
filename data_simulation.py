"""
Data Simulation Module
======================
Generates realistic synthetic ATM withdrawal data for 152 ATMs in Istanbul
with proper seasonality, holidays, location effects, and noise patterns.

Data Schema
-----------
Each row represents one ATM-day:
- atm_id         : str   — unique ATM identifier (ATM_001 … ATM_152)
- date           : str   — YYYY-MM-DD
- withdrawal     : float — total cash withdrawn that day (TRY)
- latitude       : float — ATM latitude (Istanbul area)
- longitude      : float — ATM longitude (Istanbul area)
- district       : str   — district name
- atm_type       : str   — 'residential' | 'commercial' | 'touristic' | 'mixed'
- poi_count_500m : int   — points of interest within 500m radius
- other_atms_1km : int   — competitor ATMs within 1km
- population     : int   — estimated street population
- uni_graduates  : int   — university graduates in street
- is_salary_day  : int   — 1 if 1st or 15th of month
- is_holiday     : int   — 1 if national/religious holiday
- is_weekend     : int   — 1 if Saturday/Sunday
- is_before_holiday: int — 1 if day before a holiday
- is_special_day : int   — 1 if Valentine's, Mother's Day, etc.
- week_number    : int   — ISO week number (1-52)
- day_of_week    : int   — 0=Monday … 6=Sunday
- month          : int   — 1-12

Real-World Data Sources (if available):
- Turkish Bank ATM transaction logs
- Istanbul Municipality GIS data (districts, POIs)
- TÜİK (Turkish Statistical Institute) demographics
- Google Places API for POI counts
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Istanbul district configuration ──────────────────────────────────────────
ISTANBUL_DISTRICTS = {
    # district: (lat_center, lon_center, type, avg_daily_withdrawal_base)
    "Kadikoy":       (40.990, 29.030, "commercial",  45000),
    "Besiktas":      (41.070, 29.010, "commercial",  52000),
    "Sisli":         (41.060, 28.980, "commercial",  48000),
    "Beyoglu":       (41.030, 28.980, "touristic",   55000),
    "Fatih":         (41.020, 28.940, "touristic",   42000),
    "Uskudar":       (41.020, 29.020, "mixed",       38000),
    "Bakirkoy":      (40.980, 28.870, "residential", 32000),
    "Atasehir":      (40.990, 29.110, "residential", 28000),
    "Maltepe":       (40.950, 29.150, "residential", 25000),
    "Kartal":        (40.910, 29.190, "residential", 22000),
    "Pendik":        (40.880, 29.270, "residential", 20000),
    "Sariyer":       (41.150, 29.050, "residential", 30000),
    "Eyupsultan":    (41.070, 28.940, "mixed",       26000),
    "Gungoren":      (41.020, 28.890, "residential", 18000),
    "Bahcelievler":  (41.010, 28.860, "residential", 22000),
    "Bagcilar":      (41.040, 28.850, "residential", 19000),
    "Basaksehir":    (41.090, 28.800, "residential", 17000),
    "Kucukcekmece":  (41.010, 28.790, "residential", 16000),
    "Beylikduzu":    (41.000, 28.680, "residential", 15000),
    "Esenler":       (41.050, 28.880, "residential", 14000),
}

# Turkish holidays (2020-2022 range)
TURKISH_HOLIDAYS = [
    # National holidays (fixed)
    "01-01",  # New Year
    "04-23",  # National Sovereignty Day
    "05-01",  # Labour Day
    "05-19",  # Youth and Sports Day
    "07-15",  # Democracy Day
    "08-30",  # Victory Day
    "10-29",  # Republic Day
    # Religious holidays (approximate for 2020-2022)
    "05-24", "05-25", "05-26",  # Ramadan Bayramı 2020
    "07-31", "08-01", "08-02",  # Kurban Bayramı 2020
    "05-13", "05-14", "05-15",  # Ramadan Bayramı 2021
    "07-20", "07-21", "07-22",  # Kurban Bayramı 2021
    "05-02", "05-03", "05-04",  # Ramadan Bayramı 2022
    "07-09", "07-10", "07-11",  # Kurban Bayramı 2022
]

SPECIAL_DAYS = [
    "02-14",  # Valentine's Day
    "03-08",  # Women's Day
    "05-11",  # Mother's Day (2nd Sunday of May — approximate)
    "06-21",  # Father's Day (3rd Sunday of June — approximate)
    "10-29",  # Republic Day (also a holiday)
    "12-31",  # New Year's Eve
]


def generate_atm_locations(n_atms: int = 152, seed: int = 42) -> pd.DataFrame:
    """
    Generate ATM locations spread across Istanbul districts.
    Each ATM gets a lat/lon jittered around its district center.
    """
    rng = np.random.default_rng(seed)
    districts = list(ISTANBUL_DISTRICTS.keys())
    atms_per_district = {d: 0 for d in districts}

    # Distribute ATMs proportionally to base withdrawal (proxy for density)
    total_base = sum(v[3] for v in ISTANBUL_DISTRICTS.values())
    for d in districts:
        atms_per_district[d] = max(2, round(n_atms * ISTANBUL_DISTRICTS[d][3] / total_base))

    # Adjust to match exact n_atms
    diff = n_atms - sum(atms_per_district.values())
    top_districts = sorted(districts,
                           key=lambda d: ISTANBUL_DISTRICTS[d][3], reverse=True)
    i = 0
    while diff > 0:
        atms_per_district[top_districts[i % len(top_districts)]] += 1
        diff -= 1
        i += 1
    while diff < 0:
        atms_per_district[top_districts[i % len(top_districts)]] -= 1
        diff += 1
        i += 1

    rows = []
    atm_id = 1
    for district in districts:
        lat_c, lon_c, atm_type, base = ISTANBUL_DISTRICTS[district]
        count = atms_per_district[district]
        for _ in range(count):
            lat = lat_c + rng.normal(0, 0.015)
            lon = lon_c + rng.normal(0, 0.015)
            poi_count = rng.poisson(lam={"commercial": 12, "touristic": 15,
                                          "mixed": 8, "residential": 5}[atm_type])
            other_atms = rng.poisson(lam=3)
            population = rng.integers(500, 15000)
            uni_grads = rng.integers(50, 3000)
            rows.append({
                "atm_id": f"ATM_{atm_id:03d}",
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "district": district,
                "atm_type": atm_type,
                "poi_count_500m": poi_count,
                "other_atms_1km": other_atms,
                "population": population,
                "uni_graduates": uni_grads,
                "base_withdrawal": base,
            })
            atm_id += 1

    return pd.DataFrame(rows)


def generate_withdrawals(atm_info: pd.DataFrame,
                         start_date: str = "2020-01-01",
                         end_date: str = "2022-06-30",
                         seed: int = 42) -> pd.DataFrame:
    """
    Generate daily withdrawal amounts for each ATM over the date range.

    Withdrawal model:
        y(t) = base × seasonality(t) × day_effect(t) × holiday_effect(t)
               + location_effect + noise

    Where:
    - seasonality: sinusoidal annual pattern (summer > winter)
    - day_effect: weekday vs weekend multipliers
    - holiday_effect: +40-80% on holidays, +20% before holidays
    - location_effect: scaling by POI count and population
    - noise: heteroscedastic Gaussian noise (σ proportional to base)
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, end_date, freq="D")
    rows = []

    for _, atm in atm_info.iterrows():
        base = atm["base_withdrawal"]
        atm_type = atm["atm_type"]
        poi = atm["poi_count_500m"]
        pop = atm["population"]
        uni = atm["uni_graduates"]

        # Location effect: 1 + slight scaling from POI and population
        loc_effect = 1.0 + 0.003 * poi + 0.00001 * pop + 0.0001 * uni

        for date in dates:
            doy = date.dayofyear
            dow = date.dayofweek
            month = date.month
            week_num = date.isocalendar()[1]
            mm_dd = date.strftime("%m-%d")

            # ── Annual seasonality (peak in summer & holiday seasons) ──
            seasonal = 1.0 + 0.15 * np.sin(2 * np.pi * (doy - 80) / 365)
            seasonal += 0.08 * np.sin(4 * np.pi * doy / 365)  # semi-annual

            # ── Day of week effect ──
            if dow >= 5:  # weekend
                if atm_type == "commercial":
                    day_mult = 0.55  # commercial areas quiet on weekends
                elif atm_type == "touristic":
                    day_mult = 1.35  # tourists on weekends
                elif atm_type == "residential":
                    day_mult = 1.15  # people stay near home
                else:
                    day_mult = 0.90
            else:
                if atm_type == "commercial":
                    day_mult = 1.20  # busy workdays
                else:
                    day_mult = 1.0

            # ── Holiday effects ──
            is_holiday = 1 if mm_dd in TURKISH_HOLIDAYS else 0
            is_before_holiday = 1 if (date + pd.Timedelta(days=1)).strftime("%m-%d") in TURKISH_HOLIDAYS else 0
            is_special_day = 1 if mm_dd in SPECIAL_DAYS else 0
            is_salary_day = 1 if date.day in (1, 15) else 0
            is_weekend = 1 if dow >= 5 else 0

            holiday_mult = 1.0
            if is_holiday:
                holiday_mult = rng.uniform(1.4, 1.8)  # big spike on holidays
            elif is_before_holiday:
                holiday_mult = rng.uniform(1.15, 1.30)
            elif is_special_day:
                holiday_mult = rng.uniform(1.10, 1.20)
            elif is_salary_day:
                holiday_mult = rng.uniform(1.20, 1.35)  # salary withdrawal spike

            # ── Final withdrawal calculation ──
            mean_withdrawal = base * seasonal * day_mult * holiday_mult * loc_effect
            # Heteroscedastic noise: σ proportional to mean, with ATM-specific volatility
            volatility = rng.uniform(0.18, 0.40)
            noise = rng.normal(0, mean_withdrawal * volatility)
            withdrawal = max(0, mean_withdrawal + noise)

            rows.append({
                "atm_id": atm["atm_id"],
                "date": date.strftime("%Y-%m-%d"),
                "withdrawal": round(withdrawal, 2),
                "is_salary_day": is_salary_day,
                "is_holiday": is_holiday,
                "is_weekend": is_weekend,
                "is_before_holiday": is_before_holiday,
                "is_special_day": is_special_day,
                "week_number": week_num,
                "day_of_week": dow,
                "month": month,
            })

    return pd.DataFrame(rows)


def generate_dataset(n_atms: int = 152,
                     start_date: str = "2020-01-01",
                     end_date: str = "2022-06-30",
                     seed: int = 42,
                     save_dir: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate the complete ATM dataset.

    Returns:
        (atm_info, transactions) — two DataFrames

    atm_info columns:
        atm_id, latitude, longitude, district, atm_type,
        poi_count_500m, other_atms_1km, population, uni_graduates, base_withdrawal

    transactions columns:
        atm_id, date, withdrawal, is_salary_day, is_holiday, is_weekend,
        is_before_holiday, is_special_day, week_number, day_of_week, month
    """
    atm_info = generate_atm_locations(n_atms, seed)
    transactions = generate_withdrawals(atm_info, start_date, end_date, seed)

    if save_dir:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        atm_info.to_csv(save_path / "atm_info.csv", index=False)
        transactions.to_csv(save_path / "atm_transactions.csv", index=False)
        print(f"✅ Saved atm_info.csv  ({atm_info.shape})")
        print(f"✅ Saved atm_transactions.csv  ({transactions.shape})")

    return atm_info, transactions


if __name__ == "__main__":
    atm_info, txns = generate_dataset(save_dir="data/raw")
    print(f"\n📊 Dataset Summary:")
    print(f"   ATMs: {atm_info['atm_id'].nunique()}")
    print(f"   Districts: {atm_info['district'].nunique()}")
    print(f"   Date range: {txns['date'].min()} → {txns['date'].max()}")
    print(f"   Total rows: {len(txns):,}")
    print(f"   Avg daily withdrawal: ${txns['withdrawal'].mean():,.0f}")
    print(f"   Std daily withdrawal: ${txns['withdrawal'].std():,.0f}")
