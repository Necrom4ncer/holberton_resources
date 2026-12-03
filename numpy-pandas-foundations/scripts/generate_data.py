"""Generate the synthetic datasets used in this repository.

All data is fake and generated with a fixed seed, so running this script
always produces the same files. Some "dirty" values (typos, missing values,
duplicates, outliers) are added on purpose for the data cleaning lessons.

Usage (from the repository root):
    python scripts/generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FIRST_NAMES = [
    "Aysel", "Leyla", "Nigar", "Gunel", "Sevinj", "Aynur", "Nargiz", "Lala",
    "Farid", "Elvin", "Rashad", "Tural", "Orkhan", "Kamran", "Murad", "Emil",
    "Anar", "Samir", "Javid", "Nijat", "Ulviyya", "Fidan", "Konul", "Arzu",
]
LAST_NAMES = [
    "Aliyev", "Mammadov", "Hasanov", "Huseynov", "Guliyev", "Ismayilov",
    "Abbasov", "Jafarov", "Karimov", "Babayev", "Rzayev", "Valiyev",
]
CITIES = ["Baku", "Ganja", "Sumgait", "Lankaran", "Shaki"]
CITY_WEIGHTS = [0.55, 0.15, 0.15, 0.08, 0.07]

PRODUCTS = {
    "Electronics": [("Headphones", 89), ("Keyboard", 65), ("Mouse", 35),
                    ("Monitor", 420), ("USB Cable", 12)],
    "Books": [("Python Basics", 38), ("Statistics 101", 45),
              ("ML Handbook", 72), ("Notebook", 6)],
    "Home": [("Desk Lamp", 48), ("Office Chair", 260), ("Coffee Mug", 14),
             ("Backpack", 79)],
    "Food": [("Tea Pack", 9), ("Coffee Beans", 27), ("Chocolate Box", 18)],
}


def make_names(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (full_names, is_female) arrays."""
    first = rng.choice(FIRST_NAMES, n)
    last = rng.choice(LAST_NAMES, n)
    female = np.isin(first, FIRST_NAMES[:8] + FIRST_NAMES[20:])
    # Azerbaijani female surnames take an "a" ending: Aliyev -> Aliyeva
    last = np.where(female, np.char.add(last.astype(str), "a"), last)
    full = np.char.add(np.char.add(first.astype(str), " "), last.astype(str))
    return full, female


def make_customers(rng: np.random.Generator, n: int = 400) -> pd.DataFrame:
    names, female = make_names(rng, n)
    df = pd.DataFrame({
        "customer_id": np.arange(1001, 1001 + n),
        "name": names,
        "gender": np.where(female, "F", "M"),
        "age": rng.integers(18, 66, n).astype(float),
        "city": rng.choice(CITIES, n, p=CITY_WEIGHTS),
        "signup_date": pd.to_datetime("2023-01-01")
        + pd.to_timedelta(rng.integers(0, 730, n), unit="D"),
        "segment": rng.choice(["Student", "Professional", "Business"], n,
                              p=[0.4, 0.45, 0.15]),
    })
    df.loc[rng.choice(n, 25, replace=False), "age"] = np.nan  # missing ages
    return df


def make_sales(rng: np.random.Generator, customers: pd.DataFrame,
               n: int = 3000) -> pd.DataFrame:
    rows = []
    # For the merge lessons: the last 15 customers never order, and a few
    # orders use customer IDs that are NOT in customers.csv
    customer_pool = np.concatenate([customers["customer_id"].to_numpy()[:-15],
                                    np.arange(9001, 9011)])
    for i in range(n):
        category = rng.choice(list(PRODUCTS), p=[0.35, 0.25, 0.25, 0.15])
        product, base_price = PRODUCTS[category][rng.integers(len(PRODUCTS[category]))]
        rows.append({
            "order_id": 50001 + i,
            "order_date": (pd.Timestamp("2025-01-01")
                           + pd.Timedelta(days=int(rng.integers(0, 365)))).strftime("%Y-%m-%d"),
            "customer_id": int(rng.choice(customer_pool)),
            "city": rng.choice(CITIES, p=CITY_WEIGHTS),
            "category": category,
            "product": product,
            "quantity": int(rng.integers(1, 6)),
            "unit_price": round(base_price * rng.uniform(0.9, 1.1), 2),
            "discount": float(rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2])),
            "payment_method": rng.choice(["Card", "Cash", "Online"], p=[0.5, 0.2, 0.3]),
        })
    df = pd.DataFrame(rows)

    # --- intentional dirty data ---
    idx = rng.choice(n, 60, replace=False)
    df.loc[idx[:20], "city"] = df.loc[idx[:20], "city"].str.lower()          # "baku"
    df.loc[idx[20:40], "city"] = df.loc[idx[20:40], "city"].str.upper() + " "  # "BAKU "
    df.loc[idx[40:], "city"] = " " + df.loc[idx[40:], "city"]                # " Baku"
    df.loc[rng.choice(n, 30, replace=False), "unit_price"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "payment_method"] = np.nan
    df.loc[rng.choice(n, 4, replace=False), "quantity"] = -1    # data entry errors
    df.loc[rng.choice(n, 3, replace=False), "quantity"] = 250   # outliers
    dupes = df.sample(25, random_state=SEED)                    # exact duplicates
    df = pd.concat([df, dupes]).sort_values("order_id").reset_index(drop=True)
    return df


def make_students(rng: np.random.Generator, n: int = 120) -> pd.DataFrame:
    ability = rng.normal(0, 1, n)  # hidden "skill", makes scores correlated
    def score(shift: float) -> np.ndarray:
        raw = 70 + 12 * ability + shift + rng.normal(0, 8, n)
        return np.clip(raw, 0, 100).round()
    df = pd.DataFrame({
        "student_id": [f"S{i:03d}" for i in range(1, n + 1)],
        "name": make_names(rng, n)[0],
        "group": rng.choice(["ML-01", "ML-02", "ML-03"], n),
        "math": score(0),
        "python": score(5),
        "statistics": score(-4),
        "attendance_pct": np.clip(80 + 8 * ability + rng.normal(0, 6, n), 40, 100).round(1),
    })
    for col in ["math", "python", "statistics"]:
        df.loc[rng.choice(n, 4, replace=False), col] = np.nan
    return df


def make_weather(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    day = dates.dayofyear.to_numpy()
    seasonal = 15 - 11 * np.cos(2 * np.pi * (day - 20) / 365)  # Baku-like climate
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "temp_c": (seasonal + rng.normal(0, 2.5, len(dates))).round(1),
        "humidity_pct": np.clip(70 - 0.6 * (seasonal - 15)
                                + rng.normal(0, 6, len(dates)), 30, 100).round(),
        "wind_kmh": np.clip(rng.gamma(4, 5, len(dates)), 0, 90).round(1),
        "precipitation_mm": np.where(rng.random(len(dates)) < 0.15,
                                     rng.gamma(1.5, 3, len(dates)), 0).round(1),
    })
    # Missing days (sensor offline) and missing readings
    df = df.drop(index=rng.choice(len(df), 12, replace=False)).reset_index(drop=True)
    df.loc[rng.choice(len(df), 10, replace=False), "temp_c"] = np.nan
    return df


def make_apartments(rng: np.random.Generator, n: int = 1500) -> pd.DataFrame:
    districts = {"Sabail": 2600, "Nasimi": 2300, "Yasamal": 1900, "Narimanov": 1800,
                 "Khatai": 1500, "Binagadi": 1100, "Sabunchu": 900}
    district = rng.choice(list(districts), n)
    rooms = rng.choice([1, 2, 3, 4, 5], n, p=[0.15, 0.35, 0.32, 0.14, 0.04])
    area = (rooms * rng.uniform(22, 32, n) + rng.uniform(10, 25, n)).round(1)
    total_floors = rng.choice([5, 9, 12, 16, 20, 25], n)
    floor = np.array([rng.integers(1, tf + 1) for tf in total_floors])
    building_age = rng.integers(0, 60, n)
    renovated = rng.random(n) < 0.55
    metro_km = np.round(rng.gamma(2, 0.8, n), 2)
    price_m2 = (np.array([districts[d] for d in district])
                * (1 + 0.15 * renovated)
                * (1 - 0.004 * building_age)
                * (1 - 0.05 * np.minimum(metro_km, 5))
                * rng.normal(1, 0.08, n))
    df = pd.DataFrame({
        "listing_id": np.arange(1, n + 1),
        "district": district,
        "rooms": rooms,
        "area_m2": area,
        "floor": floor,
        "total_floors": total_floors,
        "building_age": building_age,
        "renovated": np.where(renovated, "yes", "no"),
        "metro_distance_km": metro_km,
        "price_azn": (price_m2 * area).round(-2),
    })
    # --- intentional dirty data ---
    df.loc[rng.choice(n, 40, replace=False), "metro_distance_km"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "building_age"] = np.nan
    df.loc[rng.choice(n, 10, replace=False), "renovated"] = "Yes"
    df.loc[rng.choice(n, 5, replace=False), "area_m2"] = 0         # impossible value
    df.loc[rng.choice(n, 3, replace=False), "price_azn"] *= 10      # typo outliers
    bad_floor = rng.choice(n, 4, replace=False)
    df.loc[bad_floor, "floor"] = df.loc[bad_floor, "total_floors"] + 3  # floor > total
    df = pd.concat([df, df.sample(12, random_state=SEED)]).reset_index(drop=True)
    return df


def main() -> None:
    rng = np.random.default_rng(SEED)
    DATA_DIR.mkdir(exist_ok=True)

    customers = make_customers(rng)
    customers.to_csv(DATA_DIR / "customers.csv", index=False)
    make_sales(rng, customers).to_csv(DATA_DIR / "sales.csv", index=False)
    make_students(rng).to_csv(DATA_DIR / "students.csv", index=False)
    make_weather(rng).to_csv(DATA_DIR / "weather_baku.csv", index=False)
    make_apartments(rng).to_csv(DATA_DIR / "apartments_baku.csv", index=False)

    catalog = [{"product": p, "category": c, "base_price": price,
                "in_stock": bool(rng.random() < 0.85)}
               for c, items in PRODUCTS.items() for p, price in items]
    pd.DataFrame(catalog).to_json(DATA_DIR / "products.json", orient="records", indent=2)

    for path in sorted(DATA_DIR.iterdir()):
        print(f"{path.name:<22} {path.stat().st_size / 1024:>7.1f} KB")


if __name__ == "__main__":
    main()
