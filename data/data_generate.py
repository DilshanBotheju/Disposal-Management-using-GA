"""
Create synthetic garbage data for Kandy city centre.

Makes two files:
  points.csv       one row per collection point (40 rows)
  daily_waste.csv  one row per point per day (40 points x 731 days)

All kilograms, map positions and effects are ASSUMPTIONS, not real data.

"""
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)      # same seed = same data every time

START, END = "2024-01-01", "2025-12-31"
ONE_TRIP_KG = 4 * 6000                 # 4 trucks x 6,000 kg, one trip each

# ---------------------------------------------------------------
# Settings for each type of place
# ---------------------------------------------------------------
# type: (number of points, normal kg per day, centre x km, centre y km, spread km)
# Position (0, 0) is the Dalada Maligawa area.
PLACES = {
    "temple":   (4,  700,  0.0,  0.0, 0.20),
    "market":   (5,  900, -0.8,  0.1, 0.25),
    "hospital": (3,  800, -0.9, -0.9, 0.25),
    "school":   (6,  350,  0.0,  0.3, 0.90),
    "hotel":    (6,  400,  0.4, -0.5, 0.60),
    "shop":     (6,  400, -0.5,  0.2, 0.35),
    "home":     (10, 340,  0.0,  0.0, 1.60),
}

# How each kind of day changes the garbage at each type of place.
# 1.0 = same as a normal weekday, 3.0 = three times as much.
DAY_EFFECT = {
    #            temple market hospital school hotel shop  home
    "weekday":  (1.00,  1.00,  1.00,    1.00,  1.00, 1.00, 1.00),
    "weekend":  (1.30,  1.15,  0.95,    0.10,  1.30, 0.95, 1.25),
    "poya":     (2.20,  1.05,  1.00,    0.05,  1.40, 0.90, 1.20),
    "esala":    (2.20,  1.20,  1.00,    0.05,  1.40, 1.20, 1.20),   # Esala Poya period
    "poson":    (2.20,  1.20,  1.00,    0.05,  1.40, 1.20, 1.20),   # Poson Poya period
    "vesak":    (2.50,  1.40,  1.00,    0.05,  1.50, 1.40, 1.30),   # Vesak week
    "festival": (1.50,  1.50,  1.00,    0.05,  1.40, 1.50, 1.40),   # Avurudu, Christmas
    "perahera": (3.00,  1.40,  1.05,    0.10,  1.90, 1.30, 1.15),
}

# ---------------------------------------------------------------
# Calendar
#    Poya, Vesak, Poson and Esala dates: Sri Lanka public holiday lists 2024-2025.
#    Perahera dates: Sri Dalada Maligawa schedules reported in the news.
#    How long Vesak, Poson and Esala crowds last is an ASSUMPTION.
# ---------------------------------------------------------------
POYA = pd.to_datetime([
    "2024-01-25", "2024-02-23", "2024-03-24", "2024-04-23", "2024-05-23", "2024-06-21",
    "2024-07-20", "2024-08-19", "2024-09-17", "2024-10-17", "2024-11-15", "2024-12-14",
    "2025-01-13", "2025-02-12", "2025-03-13", "2025-04-12", "2025-05-12", "2025-06-10",
    "2025-07-10", "2025-08-08", "2025-09-07", "2025-10-06", "2025-11-05", "2025-12-04"])


def days(start, end):
    return list(pd.date_range(start, end))


def around(day, before, after):
    d = pd.Timestamp(day)
    return days(d - pd.Timedelta(days=before), d + pd.Timedelta(days=after))


# Esala Perahera: 5 Kumbal + 5 Randoli street processions, then the Day Perahera
#   2024: 10-19 Aug processions, 20 Aug Day Perahera
#   2025: 30 Jul - 8 Aug processions, 9 Aug Day Perahera
PERAHERA = set(days("2024-08-10", "2024-08-20") + days("2025-07-30", "2025-08-09"))

# Vesak: about a week of dansals, pandals and lanterns (2 days before to 4 after)
VESAK = set(around("2024-05-23", 2, 4) + around("2025-05-12", 2, 4))

# Poson and Esala Poya: busy for about 3 days (the day before to the day after)
POSON = set(around("2024-06-21", 1, 1) + around("2025-06-10", 1, 1))
ESALA = set(around("2024-07-20", 1, 1) + around("2025-07-10", 1, 1))

FESTIVAL = set()
for y in (2024, 2025):
    FESTIVAL |= set(days(f"{y}-04-12", f"{y}-04-15"))      # Avurudu
    FESTIVAL |= set(days(f"{y}-12-23", f"{y}-12-26"))      # Christmas
    FESTIVAL |= set(days(f"{y}-12-31", f"{y}-12-31"))      # New Year's Eve

SCHOOL_HOLIDAY = set()
for y in (2024, 2025):                                     # simplified term breaks
    SCHOOL_HOLIDAY |= set(days(f"{y}-04-08", f"{y}-04-21"))
    SCHOOL_HOLIDAY |= set(days(f"{y}-08-10", f"{y}-08-24"))
    SCHOOL_HOLIDAY |= set(days(f"{y}-12-10", f"{y}-12-31"))

# Assumed chance of rain in each month, January to December
RAIN_CHANCE = [.20, .18, .25, .45, .45, .45, .42, .40, .42, .58, .58, .40]


def get_day_type(d):
    """The most important event wins, e.g. a Poya inside the Perahera = perahera."""
    if d in PERAHERA:
        return "perahera"
    if d in VESAK:
        return "vesak"
    if d in POSON:
        return "poson"
    if d in ESALA:
        return "esala"
    if d in FESTIVAL:
        return "festival"
    if d in POYA:
        return "poya"
    return "weekend" if d.dayofweek >= 5 else "weekday"


# ---------------------------------------------------------------
# Make the 40 collection points
# ---------------------------------------------------------------
DAILY = {"temple", "market", "hospital"}   # collected every day in the fixed timetable


def make_points():
    rows = []
    for kind, (n, kg, cx, cy, spread) in PLACES.items():
        size = rng.uniform(0.7, 1.3, n)
        size = size / size.mean()                # points differ, average stays the same
        for i in range(n):
            base = kg * size[i]
            rows.append({
                "point_id": len(rows) + 1,
                "name": f"{kind}_{i + 1}",
                "type": kind,
                "x_km": round(rng.normal(cx, spread), 2),
                "y_km": round(rng.normal(cy, spread), 2),
                "base_kg": round(base),
                # Busy places are emptied daily, so their bins hold 1.5 days.
                # Others are emptied every second day, so they hold 2.5 days.
                "bin_capacity_kg": int(round(base * (1.5 if kind in DAILY else 2.5), -1)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Make the weather and calendar for every day
# ---------------------------------------------------------------
def make_calendar():
    cal = pd.DataFrame({"date": pd.date_range(START, END)})
    cal["day_of_week"] = cal.date.dt.dayofweek   # 0 = Monday
    cal["month"] = cal.date.dt.month
    cal["day_type"] = cal.date.map(get_day_type)
    cal["is_poya"] = cal.date.isin(POYA).astype(int)
    cal["is_school_holiday"] = cal.date.isin(SCHOOL_HOLIDAY).astype(int)

    chance = cal.month.map(lambda m: RAIN_CHANCE[m - 1])
    wet = rng.random(len(cal)) < chance
    cal["rain_mm"] = np.where(wet, rng.gamma(1.5, 10, len(cal)), 0).round(1)

    # The planner only knows the FORECAST, and a forecast is sometimes wrong.
    error = rng.normal(1, 0.3, len(cal)).clip(0.2, 2)
    surprise = np.where(rng.random(len(cal)) < 0.08, rng.gamma(1.5, 5, len(cal)), 0)
    cal["rain_forecast_mm"] = (cal.rain_mm * error + surprise).round(1)
    return cal


# ---------------------------------------------------------------
# Calculate the garbage at every point on every day
# ---------------------------------------------------------------
def make_waste(points, cal):
    kinds = list(PLACES)
    city_luck = rng.lognormal(0, 0.04, len(cal))           # whole city a bit up or down
    frames = []
    for p in points.itertuples():
        k = kinds.index(p.type)
        effect = cal.day_type.map(lambda t: DAY_EFFECT[t][k]).to_numpy()
        if p.type == "school":
            effect = np.where(cal.is_school_holiday == 1, np.minimum(effect, 0.10), effect)

        wet_weight = 1 + 0.18 * (1 - np.exp(-cal.rain_mm.to_numpy() / 12))  # wet = heavier
        point_luck = rng.lognormal(0, 0.12, len(cal))      # normal daily ups and downs
        surge = np.where(rng.random(len(cal)) < 0.01, 1.5, 1.0)   # rare surprise event

        kg = p.base_kg * effect * wet_weight * city_luck * point_luck * surge
        f = cal.copy()
        f.insert(1, "point_id", p.point_id)
        f.insert(2, "type", p.type)
        f["waste_kg"] = kg.round(1)                        # this is what ML will predict

        # Past values. shift() makes sure we never look at the future.
        f["waste_yesterday"] = f.waste_kg.shift(1)
        f["waste_last_week"] = f.waste_kg.shift(7)
        f["waste_avg_7days"] = f.waste_kg.shift(1).rolling(7).mean().round(1)
        frames.append(f)
    return pd.concat(frames).sort_values(["date", "point_id"]).reset_index(drop=True)


# ---------------------------------------------------------------
# Data Overview
# ---------------------------------------------------------------
if __name__ == "__main__":
    points = make_points()
    cal = make_calendar()
    waste = make_waste(points, cal)

    points.to_csv("points.csv", index=False)
    waste.to_csv("daily_waste.csv", index=False)

    total = waste.groupby("date").waste_kg.sum().reset_index(name="total_kg").merge(cal, on="date")
    total["over_capacity"] = total.total_kg > ONE_TRIP_KG
    print(f"{len(points)} points, {len(cal)} days, {len(waste)} rows\n")
    print("City total per day, by day type:")
    print(total.groupby("day_type").agg(
        days=("date", "size"),
        average_kg=("total_kg", "mean"),
        lowest_kg=("total_kg", "min"),
        highest_kg=("total_kg", "max"),
        days_needing_2nd_trips=("over_capacity", "sum"),
    ).round(0).astype(int).sort_values("average_kg").to_string())

    term = total[(total.day_type == "weekday") & (total.is_school_holiday == 0)]
    print(f"\nSchool-day weekday, dry:            {term[term.rain_mm == 0].total_kg.mean():,.0f} kg")
    print(f"School-day weekday, rain over 10 mm: {term[term.rain_mm > 10].total_kg.mean():,.0f} kg")
    print(f"Days with more than one trip of all 4 trucks (24,000 kg): "
          f"{total.over_capacity.sum()} of {len(total)}")