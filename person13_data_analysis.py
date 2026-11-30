# STEP 1: Import libraries
import os                      # folders and file paths
import sys                     # to stop the program with a clear message if something fails
import urllib.request          # download a file from the internet
import zipfile                 # unzip the downloaded file
import numpy as np             # numbers; we use np.nan = "missing value"
import pandas as pd            # tables (DataFrame): load, clean, group, resample
import matplotlib.pyplot as plt  # drawing graphs

# STEP 2: Settings (change things here only)

DATA_URL = ("https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip")
ZIP_FILE = "household_power_consumption.zip"
TXT_FILE = "household_power_consumption.txt"
OUTPUT_FOLDER = "output"        # CSV files and graphs are saved here
MIN_VALID_MINUTES = 30          # an hour needs at least 30 valid minute readings
SHOW_GRAPHS = False             # False = only save graphs (VS Code). True = also show them (Colab)
PREFERRED_WEEK_START = "2009-03-02"   # a Monday; the script picks another week if this one is not good
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

os.makedirs(OUTPUT_FOLDER, exist_ok=True)   # create the output folder if it is not there


def save_graph(filename):
    """Save the current graph as a PNG file, show it if SHOW_GRAPHS is True, then close it."""
    plt.savefig(os.path.join(OUTPUT_FOLDER, filename), dpi=150, bbox_inches="tight")
    if SHOW_GRAPHS:
        plt.show()
    plt.close()


def nothing_to_plot(data, graph_name):
    """Return True (and print a message) if there is no data, so we skip the graph instead of crashing."""
    if len(data) == 0:
        print(f"{graph_name} skipped: there is no data for it.")
        return True
    return False


def complete_hour_range(first_time, last_time):
    """
    Find which hours are COMPLETE according to the first and last timestamp of the file.
    Returns (start, end_exclusive): hours from start up to (not including) end_exclusive are kept.
      - First hour is complete only if the file starts exactly at minute 00 (e.g. 17:00).
        If it starts at 17:24 the 17:00 hour is partly recorded, so we start at 18:00.
      - Last hour is complete only if the file ends at minute 59 (e.g. 21:59).
        If it ends at 21:02 the 21:00 hour is partly recorded, so we stop before 21:00.
    NOTE: this is about the START and END of the file. Missing readings inside the file
    are handled later by counting valid minutes per hour.
    """
    if first_time == first_time.floor("h"):
        start = first_time
    else:
        start = first_time.ceil("h")
    last_hour_start = last_time.floor("h")
    if last_time.minute == 59:
        end_exclusive = last_hour_start + pd.Timedelta(hours=1)   # last hour is complete, keep it
    else:
        end_exclusive = last_hour_start                           # last hour is partial, drop it
    return start, end_exclusive


def self_check():
    """
    Small tests with made-up numbers (NOT dataset results). They check our own logic
    before we touch the real data. If a test fails, Python stops with an error.
    """
    T = pd.Timestamp
    # Test 1: which hours are complete?
    assert complete_hour_range(T("2006-12-16 17:24"), T("2010-11-26 21:02")) == (T("2006-12-16 18:00"), T("2010-11-26 21:00"))
    assert complete_hour_range(T("2007-01-01 17:00"), T("2007-01-02 21:59")) == (T("2007-01-01 17:00"), T("2007-01-02 22:00"))
    assert complete_hour_range(T("2007-01-01 17:01"), T("2007-01-02 21:59")) == (T("2007-01-01 18:00"), T("2007-01-02 22:00"))
    assert complete_hour_range(T("2007-01-01 17:00"), T("2007-01-02 21:00")) == (T("2007-01-01 17:00"), T("2007-01-02 21:00"))
    # Test 2: kW -> kWh. Two hours of minute data, 2 kW every minute.
    minutes = pd.date_range("2000-01-01 00:00", periods=120, freq="min")
    power = pd.Series(2.0, index=minutes)
    power.iloc[60:90] = np.nan                 # second hour: 30 minutes are missing
    hourly_mean = power.resample("h").mean()   # average kW per hour = kWh per hour
    hourly_count = power.resample("h").count() # valid minutes per hour
    assert abs(hourly_mean.iloc[0] - 2.0) < 1e-9     # full hour: 2 kW for 1 hour = 2 kWh
    assert abs(power.iloc[:60].sum() - 120.0) < 1e-9 # the WRONG way (sum) would give 120 "kWh"
    assert hourly_count.iloc[1] == 30                # 30 valid minutes
    assert abs(hourly_mean.iloc[1] - 2.0) < 1e-9     # estimate from the 30 available minutes
    # Test 3: Wh per minute -> Wh per hour. 5 Wh every minute = 300 Wh in an hour.
    wh = pd.Series(5.0, index=minutes[:60])
    assert abs(wh.resample("h").mean().iloc[0] * 60 - 300.0) < 1e-9
    print("Self-check passed: hour selection and kW/Wh conversions behave as expected.")

self_check()

# STEP 3: Download and unzip the dataset (skipped if it already exists)
if not os.path.exists(TXT_FILE):
    print("Downloading the dataset (about 20 MB)... please wait.")
    try:
        urllib.request.urlretrieve(DATA_URL, ZIP_FILE)
        with zipfile.ZipFile(ZIP_FILE, "r") as z:
            z.extractall(".")
    except Exception as error:
        print("Download failed:", error)
        print("Download the zip manually from the UCI page, unzip it and put")
        print(TXT_FILE, "in the same folder as this script, then run again.")
        sys.exit(1)
    print("Download and unzip finished.")
else:
    print("Dataset file already exists, skipping download.")

# STEP 3b: Load the data
# The file uses ';' between columns. Missing values are either written as '?'
# or left empty between two ';'. We tell pandas both mean "missing" (NaN).
df = pd.read_csv(TXT_FILE, sep=";", na_values=["?", ""], low_memory=False)

print("\n=== First 5 rows (head) ===")
print(df.head())
print("\n=== Original dataset shape (rows, columns) ===")
print(df.shape)
print("\n=== Column names and data types ===")
print(df.dtypes)          # Date and Time are text (object); the rest should be numbers (float64)

# STEP 4: Missing values BEFORE cleaning (these are MISSING MINUTE readings)
# isnull() gives True where a value is missing; sum() counts the Trues.

print("\n=== Missing values per column (before cleaning) ===")
print(df.isnull().sum())
missing_rows = df["Global_active_power"].isnull().sum()
print(f"Minute rows with missing Global_active_power: {missing_rows} "
      f"({missing_rows / len(df) * 100:.2f}% of all minute rows)")

# STEP 5: Build one datetime column and make it the index
# Date is dd/mm/yyyy and Time is hh:mm:ss. One datetime column lets pandas group by hour/day.
df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
df = df.drop(columns=["Date", "Time"])
df = df.sort_values("datetime").set_index("datetime")

duplicates = df.index.duplicated().sum()
print("\nDuplicate timestamps found:", duplicates)
df = df[~df.index.duplicated(keep="first")]       # keep only the first one if any

# STEP 6: Make sure the measurement columns are numbers
# errors="coerce" turns anything that is not a number into NaN (missing).

number_columns = ["Global_active_power", "Global_reactive_power", "Voltage",
                  "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
for col in number_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# STEP 7: Check INVALID values (not the same as missing)
# Power and energy cannot be negative, and voltage cannot be zero or negative.
# If we find such values we mark them as missing (we do not guess new numbers).
print("\n=== Invalid value check ===")
for col in ["Global_active_power", "Global_reactive_power", "Global_intensity",
            "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
    bad = (df[col] < 0).sum()
    print(f"{col}: {bad} negative values")
    df.loc[df[col] < 0, col] = np.nan
bad_voltage = (df["Voltage"] <= 0).sum()
print(f"Voltage: {bad_voltage} values <= 0")
df.loc[df["Voltage"] <= 0, "Voltage"] = np.nan

# STEP 8: Keep only COMPLETE hours at the START and END of the file
# The first and last hour of the file may be partly recorded (example: the file starts at 17:24).
# complete_hour_range() (defined above) decides which hours to keep, and keeps a last hour that
# really ends at minute 59.
if len(df) == 0:
    sys.exit("The dataset is empty after loading. Check the file.")
range_start, range_end = complete_hour_range(df.index.min(), df.index.max())
if range_end <= range_start:
    sys.exit("The file does not contain even one complete hour.")
df = df.loc[range_start: range_end - pd.Timedelta(minutes=1)]
print(f"\nFirst timestamp in file: {df.index.min()} | last timestamp kept: {df.index.max()}")
print(f"Hours kept: from {range_start} up to (not including) {range_end}")
print("Minute rows used:", len(df))
missing_minutes = df["Global_active_power"].isnull().sum()
print(f"Missing minute readings in this range: {missing_minutes} "
      f"({missing_minutes / len(df) * 100:.2f}%)")

# STEP 9: Minute-level "other" consumption (not measured by sub-meters 1, 2, 3)
# UCI note: other (Wh per minute) = Global_active_power*1000/60 - Sub1 - Sub2 - Sub3
#   Global_active_power is kW, so kW*1000/60 = Wh used in that one minute.
# If any of the 4 numbers is missing, the result is automatically NaN (missing).
# 
df["active_wh"] = df["Global_active_power"] * 1000 / 60
df["other_wh"] = (df["active_wh"] - df["Sub_metering_1"]
                  - df["Sub_metering_2"] - df["Sub_metering_3"])

# Negative "other" can happen because of rounding and measurement differences.
# We do NOT hide them (no clip). We count them, look at them, and report them.
valid_other = df["other_wh"].dropna()
negative_minutes = (valid_other < 0).sum()
print("\n=== Minute-level 'other' (Wh per minute) check ===")
print(f"Minutes with a computed value: {len(valid_other)}")
print(f"Negative values: {negative_minutes} ({negative_minutes / len(valid_other) * 100:.2f}%)")
if negative_minutes > 0:
    print("Most negative value:", round(valid_other.min(), 3), "Wh in one minute")
    print("Negative values smaller than -1 Wh:", (valid_other < -1).sum())
print("Handling: negative minutes are kept in the minute data (they cancel against positive ones")
print("inside an hour). If an HOURLY 'other' total is still negative, it is marked missing below.")

# Use sub-meter values only in minutes where "other" could be calculated,
# so all breakdown columns use exactly the same minutes.
ok = df["other_wh"].notnull()
df["kitchen_min"] = df["Sub_metering_1"].where(ok)
df["laundry_min"] = df["Sub_metering_2"].where(ok)
df["heater_min"] = df["Sub_metering_3"].where(ok)

# STEP 10: Convert minutes -> hours with resample("h")
# resample("h") makes one group per hour. Then:
#   count() = how many VALID minute readings in that hour
#   mean()  = average of the valid minutes
# Hourly energy (kWh) = mean kW. For Wh columns: mean Wh per minute x 60 minutes = Wh per hour.

by_hour = df.resample("h")
hourly = pd.DataFrame()
hourly["valid_minutes"] = by_hour["Global_active_power"].count()
hourly["energy_kwh"] = by_hour["Global_active_power"].mean()      # mean kW over the hour = kWh

valid_minutes_other = by_hour["other_wh"].count()
hourly["kitchen_wh"] = by_hour["kitchen_min"].mean() * 60
hourly["laundry_wh"] = by_hour["laundry_min"].mean() * 60
hourly["heater_ac_wh"] = by_hour["heater_min"].mean() * 60
hourly["other_kwh"] = by_hour["other_wh"].mean() * 60 / 1000      # Wh -> kWh

# --- PARTIAL hours: 30 to 59 valid minutes. Kept, but the value is only an estimate.
hourly["is_partial_hour"] = ((hourly["valid_minutes"] >= MIN_VALID_MINUTES)
                             & (hourly["valid_minutes"] < 60))

# --- Hours with fewer than 30 valid minutes are not reliable -> mark them missing
hourly.loc[hourly["valid_minutes"] < MIN_VALID_MINUTES, "energy_kwh"] = np.nan
bad_breakdown = valid_minutes_other < MIN_VALID_MINUTES
hourly.loc[bad_breakdown, ["kitchen_wh", "laundry_wh", "heater_ac_wh", "other_kwh"]] = np.nan

# --- Hourly negative "other" cannot be a real consumption -> mark missing (and report it)
negative_hours = (hourly["other_kwh"] < 0).sum()
print(f"\nHourly 'other_kwh' values below zero: {negative_hours} -> set to missing")
hourly.loc[hourly["other_kwh"] < 0, "other_kwh"] = np.nan


# STEP 11: Describe the missing hours BEFORE filling

total_hours = len(hourly)
vm = hourly["valid_minutes"]
print("\n=== Hourly data quality (before filling) ===")
print("Total hours:", total_hours)
print("Hours with 60 valid minutes (complete):", (vm == 60).sum())
print(f"Hours with {MIN_VALID_MINUTES}-59 valid minutes (kept, energy is an ESTIMATE):",
      ((vm >= MIN_VALID_MINUTES) & (vm < 60)).sum())
print(f"Hours with 1-{MIN_VALID_MINUTES - 1} valid minutes (too few -> missing):",
      ((vm > 0) & (vm < MIN_VALID_MINUTES)).sum())
print("Hours with 0 valid minutes (fully missing):", (vm == 0).sum())
missing_hours = hourly["energy_kwh"].isnull().sum()
print(f"Missing hourly energy_kwh values before filling: {missing_hours}")


# STEP 12: Fill missing hours
# Assumption: a missing hour gets the average of the SAME hour of day (e.g. a missing
# 18:00 gets the average of all valid 18:00 hours). These are ESTIMATES, not measurements.
# was_filled = True marks them so the team can see/exclude them.
# Safety: if some hour of day has NO valid value at all, we use the overall average instead
# (and we print how many hours needed this). If there is no valid hour at all, we stop.

hourly["hour"] = hourly.index.hour
hourly["was_filled"] = hourly["energy_kwh"].isnull()

if hourly["energy_kwh"].notnull().sum() == 0:
    sys.exit("No hour has enough valid minutes, so nothing can be filled. Check the data.")

average_by_hour = hourly.groupby("hour")["energy_kwh"].mean()       # ignores NaN
overall_average = hourly["energy_kwh"].mean()                        # ignores NaN
hourly["energy_kwh"] = hourly["energy_kwh"].fillna(hourly["hour"].map(average_by_hour))
still_missing = int(hourly["energy_kwh"].isnull().sum())
if still_missing > 0:
    print(f"WARNING: {still_missing} hours had no same-hour average; using the overall average for them.")
    hourly["energy_kwh"] = hourly["energy_kwh"].fillna(overall_average)

if hourly["energy_kwh"].isnull().sum() > 0:
    raise ValueError("energy_kwh still has missing values - check the data.")

filled_count = int(hourly["was_filled"].sum())
partial_count = int(hourly["is_partial_hour"].sum())
print(f"Filled hours (was_filled = True): {filled_count} ({filled_count / total_hours * 100:.2f}% of all hours)")
print(f"Partial hours (30-59 valid minutes, estimated from available minutes): "
      f"{partial_count} ({partial_count / total_hours * 100:.2f}%)")
print("Missing values left in energy_kwh:", hourly["energy_kwh"].isnull().sum())
print("Note: the breakdown columns (kitchen_wh ... other_kwh) are NOT filled; they stay empty")
print("when they could not be reliably calculated.")

# Extra calendar columns (useful for analysis and for the team)
hourly["day_of_week"] = hourly.index.dayofweek      # 0 = Monday ... 6 = Sunday
hourly["month"] = hourly.index.month
hourly["date"] = hourly.index.date

# 'measured' = hours that were NOT filled. Pattern analyses use only these.
# (It is created AFTER the calendar columns so it also has hour, day_of_week, month, date.)
measured = hourly[~hourly["was_filled"]]
print("Measured (not filled) hours used for pattern analysis:", len(measured))

print("\n=== Final hourly dataset shape (rows, columns) ===")
print(hourly.shape)

# Sanity check: kitchen + laundry + heater/AC + other should equal the hourly energy.
parts_check = measured.dropna(subset=["kitchen_wh", "laundry_wh", "heater_ac_wh", "other_kwh"])
if len(parts_check) > 0:
    difference = (parts_check["energy_kwh"] - (parts_check["kitchen_wh"] + parts_check["laundry_wh"]
                  + parts_check["heater_ac_wh"]) / 1000 - parts_check["other_kwh"]).abs()
    print(f"Sanity check (energy_kwh vs sum of parts): largest difference = {difference.max():.6f} kWh")
    if difference.max() > 0.01:
        print("WARNING: difference is larger than expected - check the breakdown columns.")


# STEP 13: Statistics
# Main statistics = cleaned hourly energy_kwh (includes filled hours).
# For comparison we also print the same statistics for MEASURED hours only.

def print_stats(title, series):
    """Print mean, median, std, min, max of a column (kWh per hour)."""
    print(f"\n=== {title} ===")
    if len(series) == 0:
        print("No data.")
        return
    print(f"Mean   : {series.mean():.4f} kWh")
    print(f"Median : {series.median():.4f} kWh")
    print(f"Std    : {series.std():.4f} kWh")
    print(f"Min    : {series.min():.4f} kWh")
    print(f"Max    : {series.max():.4f} kWh")

print_stats(f"Statistics of CLEANED hourly energy (kWh per hour, {len(hourly)} hours, "
            f"{filled_count} filled)", hourly["energy_kwh"])
print_stats(f"Statistics of MEASURED hours only (kWh per hour, {len(measured)} hours)",
            measured["energy_kwh"])

# STEP 14: Daily totals (only days that have all 24 hours)
# Daily total = SUM of the 24 hourly kWh values (energy can be added up).
# We also count how many hours of each day were filled or partial.

daily = pd.DataFrame()
daily["daily_kwh"] = hourly.groupby("date")["energy_kwh"].sum()
daily["hours_count"] = hourly.groupby("date")["energy_kwh"].count()
daily["filled_hours"] = hourly.groupby("date")["was_filled"].sum()
daily["partial_hours"] = hourly.groupby("date")["is_partial_hour"].sum()
daily = daily[daily["hours_count"] == 24]
daily = daily[["daily_kwh", "filled_hours", "partial_hours"]]
print("\n=== Daily total energy statistics (kWh per day, complete days) ===")
if len(daily) > 0:
    print(daily["daily_kwh"].describe())
    print("Days that contain at least one filled hour:", int((daily["filled_hours"] > 0).sum()),
          "of", len(daily))
else:
    print("No complete day (24 hours) found.")


# STEP 15: Consumption patterns (MEASURED hours only, so estimates do not change the patterns)
# reindex(range(24)) makes sure all 24 hours appear, even if one hour has no data.
# The same-hour average used for filling is exactly the "mean" column here.

hourly_profile = measured.groupby("hour")["energy_kwh"].agg(
    ["mean", "median", "std", "min", "max", "count"]).reindex(range(24))
print("\n=== Average consumption by hour of day (kWh, measured hours only; count = hours used) ===")
print(hourly_profile.round(3))
if hourly_profile["mean"].notnull().any():
    peak_hour = hourly_profile["mean"].idxmax()
    low_hour = hourly_profile["mean"].idxmin()
    print(f"Peak average hour   : {peak_hour}:00 ({hourly_profile['mean'].max():.3f} kWh)")
    print(f"Lowest average hour : {low_hour}:00 ({hourly_profile['mean'].min():.3f} kWh)")
else:
    print("No average by hour could be calculated.")

weekday_avg = measured.groupby("day_of_week")["energy_kwh"].mean()
print("\nAverage kWh per hour by day of week (measured hours only):")
for number, value in weekday_avg.items():
    print(f"  {DAY_NAMES[number]}: {value:.3f}")


# STEP 16: Graphs
# Every graph is skipped with a message (not a crash) if it has no data.
# Pattern graphs use MEASURED hours; time graphs use cleaned data with filled values marked in red.

# Graph 1: histogram of hourly consumption (measured hours)
if not nothing_to_plot(measured, "Graph 1"):
    plt.figure(figsize=(9, 5))
    plt.hist(measured["energy_kwh"], bins=50, color="steelblue", edgecolor="black")
    plt.title("Distribution of Hourly Electricity Consumption (measured hours)")
    plt.xlabel("Hourly consumption (kWh per hour)")
    plt.ylabel("Number of hours")
    plt.grid(alpha=0.3)
    save_graph("graph1_histogram.png")

# Graph 2: one weekly profile (168 hourly values, no missing energy_kwh)
def find_good_week():
    """Return (start, week_table). Prefer a week with 168 hours and no filled hours.
    Returns None if the data has no complete week."""
    if len(hourly) < 168:
        return None
    mondays = pd.date_range(hourly.index.min().normalize(), hourly.index.max(), freq="W-MON")
    preferred = pd.Timestamp(PREFERRED_WEEK_START)
    candidates = [preferred] + [m for m in mondays if m != preferred]
    fallback = None
    for start in candidates:
        week = hourly.loc[start: start + pd.Timedelta(hours=167)]
        if len(week) == 168 and week["energy_kwh"].notnull().all():
            if week["was_filled"].sum() == 0:
                return start, week            # perfect week
            if fallback is None:
                fallback = (start, week)      # valid but contains filled hours
    return fallback

selected = find_good_week()
if selected is None:
    print("Graph 2 skipped: no complete week of 168 hours was found.")
else:
    week_start, week = selected
    filled_in_week = int(week["was_filled"].sum())
    print(f"\nGraph 2 week: starts {week_start.date()}, rows = {len(week)}, "
          f"filled hours in this week = {filled_in_week}")
    plt.figure(figsize=(11, 5))
    plt.plot(week.index, week["energy_kwh"], color="darkorange", label="Hourly energy")
    if filled_in_week > 0:
        filled_points = week[week["was_filled"]]
        plt.scatter(filled_points.index, filled_points["energy_kwh"], color="red",
                    zorder=3, label="Filled (estimated) hours")
        note = f"{filled_in_week} filled hours"
    else:
        note = "no filled hours"
    plt.title(f"Hourly Electricity Consumption - Week starting {week_start.date()} ({note})")
    plt.xlabel("Date and time")
    plt.ylabel("Consumption (kWh per hour)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=30)
    save_graph("graph2_weekly_profile.png")

# Graph 3: average consumption by hour of day (measured hours; error bar = standard deviation)
if not nothing_to_plot(hourly_profile["mean"].dropna(), "Graph 3"):
    plt.figure(figsize=(9, 5))
    plt.bar(hourly_profile.index, hourly_profile["mean"], yerr=hourly_profile["std"].fillna(0),
            color="seagreen", edgecolor="black", capsize=3)
    plt.title("Average Electricity Consumption by Hour of Day (measured hours)")
    plt.xlabel("Hour of day (0-23)")
    plt.ylabel("Average consumption (kWh per hour)")
    plt.xticks(range(0, 24))
    plt.grid(axis="y", alpha=0.3)
    save_graph("graph3_avg_by_hour.png")

# Graph 4: daily total consumption (days with filled hours are marked in red)
if not nothing_to_plot(daily, "Graph 4"):
    plt.figure(figsize=(11, 5))
    plt.plot(pd.to_datetime(daily.index), daily["daily_kwh"], color="purple", linewidth=0.8,
             label="Daily total")
    days_with_filled = daily[daily["filled_hours"] > 0]
    if len(days_with_filled) > 0:
        plt.scatter(pd.to_datetime(days_with_filled.index), days_with_filled["daily_kwh"],
                    color="red", s=12, zorder=3, label="Days containing filled hours")
    plt.title("Daily Total Electricity Consumption (complete days)")
    plt.xlabel("Date")
    plt.ylabel("Daily consumption (kWh per day)")
    plt.legend()
    plt.grid(alpha=0.3)
    save_graph("graph4_daily_total.png")

# Graph 5: average hourly consumption per calendar month (measured hours, all years together)
monthly_avg = measured.groupby("month")["energy_kwh"].mean()
if not nothing_to_plot(monthly_avg, "Graph 5"):
    plt.figure(figsize=(9, 5))
    plt.bar(monthly_avg.index, monthly_avg.values, color="tomato", edgecolor="black")
    plt.title("Average Hourly Consumption by Month of Year (measured hours, all years combined)")
    plt.xlabel("Month (1 = January, 12 = December)")
    plt.ylabel("Average consumption (kWh per hour)")
    plt.xticks(range(1, 13))
    plt.grid(axis="y", alpha=0.3)
    save_graph("graph5_monthly_average.png")

# Graph 6: share of energy by sub-metering area
# Only MEASURED hours are used, and only hours where all 4 parts could be calculated.
share_rows = measured.dropna(subset=["kitchen_wh", "laundry_wh", "heater_ac_wh", "other_kwh"])
parts_kwh = [share_rows["kitchen_wh"].sum() / 1000,
             share_rows["laundry_wh"].sum() / 1000,
             share_rows["heater_ac_wh"].sum() / 1000,
             share_rows["other_kwh"].sum()]
part_names = ["Kitchen (sub 1)", "Laundry room (sub 2)",
              "Water heater & AC (sub 3)", "Other (not sub-metered)"]
if len(share_rows) == 0 or sum(parts_kwh) <= 0:
    print("Graph 6 skipped: no hours with all four parts available.")
else:
    print(f"\nGraph 6 uses {len(share_rows)} measured hours.")
    for name, value in zip(part_names, parts_kwh):
        print(f"  {name}: {value:.1f} kWh ({value / sum(parts_kwh) * 100:.1f}%)")
    plt.figure(figsize=(7, 7))
    plt.pie(parts_kwh, labels=part_names, autopct="%1.1f%%", startangle=90)
    plt.title("Share of Measured Energy by Area of the House (kWh)")
    save_graph("graph6_energy_share.png")


# STEP 17: Save the 4 CSV files for the optimization team

# File 1: full cleaned hourly data. MAIN COLUMN FOR OPTIMIZATION = energy_kwh
#   was_filled      = True -> value is the same-hour-of-day average (estimate)
#   is_partial_hour = True -> 30-59 valid minutes, mean of the available minutes (estimate)
hourly_out = hourly[["energy_kwh", "was_filled", "is_partial_hour", "valid_minutes", "hour",
                     "day_of_week", "month", "kitchen_wh", "laundry_wh", "heater_ac_wh",
                     "other_kwh"]].copy()
hourly_out.index.name = "datetime"
hourly_out.to_csv(os.path.join(OUTPUT_FOLDER, "hourly_energy_clean.csv"))

# File 2: typical day = statistics of each hour 0..23 from MEASURED hours (24 rows)
hourly_profile.round(4).to_csv(os.path.join(OUTPUT_FOLDER, "typical_day_profile_kwh.csv"),
                               index_label="hour")

# File 3: daily totals of complete days
daily.to_csv(os.path.join(OUTPUT_FOLDER, "daily_energy_clean.csv"), index_label="date")

# File 4: one REAL day from the data, the one closest to the average daily total.
# We prefer days with no filled and no partial hours; if there is none, we use any complete day.
if len(daily) == 0:
    print("\nexample_day_24h.csv NOT created: there is no complete day.")
else:
    average_daily = daily["daily_kwh"].mean()
    candidates = daily[(daily["filled_hours"] == 0) & (daily["partial_hours"] == 0)]
    if len(candidates) == 0:
        print("No day without estimated hours; using the closest complete day instead.")
        candidates = daily
    example_day = (candidates["daily_kwh"] - average_daily).abs().idxmin()
    one_day = hourly[hourly["date"] == example_day][["date", "hour", "energy_kwh",
                                                      "was_filled", "is_partial_hour"]]
    one_day.to_csv(os.path.join(OUTPUT_FOLDER, "example_day_24h.csv"), index=False)
    print(f"\nExample day: {example_day}, total = {daily.loc[example_day, 'daily_kwh']:.3f} kWh "
          f"(average day = {average_daily:.3f} kWh), rows = {len(one_day)}")

print("\nDONE. Files are in the folder:", OUTPUT_FOLDER)
print("Reminder: the dataset has NO electricity prices. Person 2 must assume them.")
