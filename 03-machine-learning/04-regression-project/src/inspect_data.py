
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1. Locate project root
project_root = Path(__file__).resolve().parents[2]

# 2. Locate CSV
data_path = (
    project_root
    / "04-regression-project"
    / "data"
    / "raw"
    / "cleaned_data"
    / "Turbine_data_R80711_2013-2018_F95.csv"
)

# 3. Load dataset
df = pd.read_csv(data_path)

# 4. Inspect first rows
print("\nFIRST ROWS")
print(df.head())

# 5. Inspect columns and data types
print("\nDATAFRAME INFORMATION")
df.info()

# 6. Check missing values
print("\nMISSING VALUES")
print(df.isna().sum())

# 7. Check dimensions
print("\nDATASET DIMENSIONS")
print(df.shape)

# 8. Convert Date_time to datetime
df["Date_time"] = pd.to_datetime(df["Date_time"], utc=True)

# 9. Statistical description
print("\nSTATISTICAL DESCRIPTION")
print(df[["P_avg", "Ws_avg"]].describe())

# 10. Check duplicated rows
print("\nDUPLICATED ROWS")
print(df.duplicated().sum())

# 11. Sort observations chronologically
df = df.sort_values(by="Date_time")

# 12. Calculate time differences
time_differences = df["Date_time"].diff()

print("\nTIME INTERVALS")
print(time_differences.unique())

# 13. Count each time interval
print("\nINTERVAL FREQUENCY")
print(time_differences.value_counts())

# -----------------------------------------
# 1. Calculate expected time interval
expected_interval = pd.Timedelta(minutes=10)

# 2. Identify intervals longer than expected
large_gaps = time_differences[time_differences > expected_interval]

# 3. Count large gaps
print("Number of large gaps:", len(large_gaps))

# 4. Calculate total missing measurement intervals
missing_intervals = (large_gaps / expected_interval) - 1

print("Total missing intervals:", missing_intervals.sum())

# ------------------------------------------------
# 1. Sort gaps from largest to smallest
largest_gaps = large_gaps.sort_values(ascending=False)

# 2. Display the 10 largest gaps
print(largest_gaps.head(10))

# Count duplicated timestamps
print(df["Date_time"].duplicated().sum())

# -------------------------------------------------------
# se han visto 32 timestamps duplicados, hay que investigarlo
# 1. Identify duplicated timestamps
duplicated_timestamps = df["Date_time"].duplicated(keep=False)    # marca todas las filas que forman parte de un grupo duplicado

# 2. Extract all rows with duplicated timestamps
duplicated_rows = df[duplicated_timestamps]    

# 3. Display the duplicated observations
print("Duplicated rows:\n")
print(duplicated_rows.sort_values(by="Date_time"))

# 4. Count how many times each duplicated timestamp appears
print("Times each duplicated timestamp appears:\n")
print(df.loc[duplicated_timestamps, "Date_time"].value_counts())

# Select one duplicated timestamp
example_timestamp = duplicated_rows["Date_time"].iloc[0]

# Display all observations from that timestamp
print(
    df[df["Date_time"] == example_timestamp]
)

#  Hemos visto que se debe a movidas del cambio de hora, por ahora no las vamos a tener en cuenta
# Create a dataset without duplicated timestamps
df_clean = df[~duplicated_timestamps].copy()
# -------------------------------------------------------

# 14. Physical limits
# print("\nPOWER LIMITS")
# print("Minimum power:", df["P_avg"].min())
# print("Maximum power:", df["P_avg"].max())

# print("\nWIND SPEED LIMITS")
# print("Minimum wind speed:", df["Ws_avg"].min())
# print("Maximum wind speed:", df["Ws_avg"].max())

# Checking the relationship between wind speed and power
# plt.scatter(df_clean["Ws_avg"], df_clean["P_avg"], s=5, alpha=0.5)

# plt.xlabel("Average Wind Speed (m/s)")
# plt.ylabel("Average Power (kW)")
# plt.title("Wind Speed vs Power")
# plt.show()

# Calculate Pearson correlation
correlation = df_clean[["Ws_avg", "P_avg"]].corr()

print(correlation)

