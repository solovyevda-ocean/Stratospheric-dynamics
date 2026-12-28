import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ============================================================
# 1. Пути
# ============================================================

u_file = r"N:\KL_Data\4_u10hPa\U60_10_1958_2023.nc"

sshf_file = r"N:\KL_Data\1_surface_sensible_heat_flux\sshf_1958_2023_Wm2.nc"
slhf_file = r"N:\KL_Data\2_surface_latent_heat_flux\slhf_1958_2023_Wm2.nc"

output_dir = r"N:\KL_Data\Resalts\5_heat_flux_vs_SPV"
os.makedirs(output_dir, exist_ok=True)

excel_out = os.path.join(output_dir, "heat_flux_vs_U60_10_analysis.xlsx")
nc_out = os.path.join(output_dir, "heat_flux_vs_U60_10_timeseries.nc")


# ============================================================
# 2. Настройки
# ============================================================

LAT_MIN = 0
LAT_MAX = 90

WINTER_ONLY = True
WINTER_MONTHS = [11, 12, 1, 2, 3]

ROLLING_MONTHS = 12

MAX_LAG_MONTHS = 24

# В ERA5 потоки часто отрицательны для потока из поверхности в атмосферу.
# Если нужно анализировать положительный поток океан -> атмосфера, ставим True.
MAKE_UPWARD_POSITIVE = True


# ============================================================
# 3. Вспомогательные функции
# ============================================================

def rename_time_if_needed(ds):
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    if "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    return ds


def save_figure(base_name):
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{base_name}.svg"))
    plt.close()


def area_weighted_mean(field):
    weights = np.cos(np.deg2rad(field["latitude"]))
    return field.weighted(weights).mean(("latitude", "longitude"))


def monthly_anomalies(series):
    return series - series.groupby(series.index.month).transform("mean")


def calc_lag_correlation(x, y, max_lag=24):
    """
    Корреляция при лагах.

    lag > 0: heat flux опережает U60_10.
    lag < 0: U60_10 опережает heat flux.
    """
    rows = []

    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            x_lag = x.shift(lag)
            y_lag = y
        elif lag < 0:
            x_lag = x
            y_lag = y.shift(-lag)
        else:
            x_lag = x
            y_lag = y

        df = pd.concat([x_lag, y_lag], axis=1).dropna()
        df.columns = ["heat_flux", "U60_10"]

        if len(df) > 3:
            r = df["heat_flux"].corr(df["U60_10"])
        else:
            r = np.nan

        rows.append({
            "lag_months": lag,
            "correlation": r,
            "n": len(df)
        })

    return pd.DataFrame(rows)


# ============================================================
# 4. Загрузка U60_10
# ============================================================

ds_u = xr.open_dataset(u_file, engine="netcdf4")
ds_u = rename_time_if_needed(ds_u)
ds_u["time"] = pd.to_datetime(ds_u["time"].values)

u = ds_u["U60_10"]

if "pressure_level" in u.dims:
    u = u.squeeze("pressure_level", drop=True)

u_series = u.to_series()
u_series.name = "U60_10"


# ============================================================
# 5. Загрузка потоков тепла
# ============================================================

ds_sshf = xr.open_dataset(
    sshf_file,
    engine="netcdf4",
    chunks={
        "valid_time": 132,
        "latitude": 121,
        "longitude": 240
    }
)

ds_slhf = xr.open_dataset(
    slhf_file,
    engine="netcdf4",
    chunks={
        "valid_time": 132,
        "latitude": 121,
        "longitude": 240
    }
)

ds_sshf = rename_time_if_needed(ds_sshf)
ds_slhf = rename_time_if_needed(ds_slhf)

ds_sshf["time"] = pd.to_datetime(ds_sshf["time"].values)
ds_slhf["time"] = pd.to_datetime(ds_slhf["time"].values)

sshf = ds_sshf["sshf_Wm2"]
slhf = ds_slhf["slhf_Wm2"]

# Северное полушарие
sshf = sshf.sel(latitude=slice(LAT_MAX, LAT_MIN))
slhf = slhf.sel(latitude=slice(LAT_MAX, LAT_MIN))

# Если нужно, меняем знак так, чтобы поток из поверхности в атмосферу был положительным
if MAKE_UPWARD_POSITIVE:
    sshf = -sshf
    slhf = -slhf

total_flux = sshf + slhf
total_flux.name = "total_turbulent_heat_flux"


# ============================================================
# 6. Пространственное осреднение потоков
# ============================================================

sshf_mean = area_weighted_mean(sshf).compute()
slhf_mean = area_weighted_mean(slhf).compute()
total_flux_mean = area_weighted_mean(total_flux).compute()

sshf_series = sshf_mean.to_series()
slhf_series = slhf_mean.to_series()
total_flux_series = total_flux_mean.to_series()

sshf_series.name = "SHF_Wm2"
slhf_series.name = "LHF_Wm2"
total_flux_series.name = "SHF_plus_LHF_Wm2"


# ============================================================
# 7. Объединение временных рядов
# ============================================================

df = pd.concat(
    [u_series, sshf_series, slhf_series, total_flux_series],
    axis=1
).dropna()

df.index.name = "time"

if WINTER_ONLY:
    df = df[df.index.month.isin(WINTER_MONTHS)]

df["U60_10_anom"] = monthly_anomalies(df["U60_10"])
df["SHF_anom"] = monthly_anomalies(df["SHF_Wm2"])
df["LHF_anom"] = monthly_anomalies(df["LHF_Wm2"])
df["SHF_plus_LHF_anom"] = monthly_anomalies(df["SHF_plus_LHF_Wm2"])

df["U60_10_rolling"] = df["U60_10"].rolling(ROLLING_MONTHS, center=True, min_periods=6).mean()
df["SHF_plus_LHF_rolling"] = df["SHF_plus_LHF_Wm2"].rolling(ROLLING_MONTHS, center=True, min_periods=6).mean()


# ============================================================
# 8. Корреляции
# ============================================================

corr_raw = df["U60_10"].corr(df["SHF_plus_LHF_Wm2"])
corr_anom = df["U60_10_anom"].corr(df["SHF_plus_LHF_anom"])

print(f"Корреляция U60_10 и SHF+LHF: {corr_raw:.3f}")
print(f"Корреляция аномалий U60_10 и SHF+LHF: {corr_anom:.3f}")

lag_corr = calc_lag_correlation(
    df["SHF_plus_LHF_anom"],
    df["U60_10_anom"],
    max_lag=MAX_LAG_MONTHS
)

best_lag_row = lag_corr.loc[lag_corr["correlation"].abs().idxmax()]

print("Максимальная по модулю лаговая корреляция:")
print(best_lag_row)


# ============================================================
# 9. Совместные временные ряды
# ============================================================

fig, ax1 = plt.subplots(figsize=(15, 6))

ax1.plot(df.index, df["U60_10"], linewidth=1.0, label="U60_10")
ax1.plot(df.index, df["U60_10_rolling"], linewidth=2.0, label="U60_10, скользящее среднее")
ax1.set_xlabel("Год")
ax1.set_ylabel("U60_10, м/с")
ax1.grid(True, linewidth=0.4, alpha=0.5)

ax2 = ax1.twinx()
ax2.plot(df.index, df["SHF_plus_LHF_Wm2"], linewidth=0.8, alpha=0.6, label="SHF+LHF")
ax2.plot(df.index, df["SHF_plus_LHF_rolling"], linewidth=2.0, label="SHF+LHF, скользящее среднее")
ax2.set_ylabel("SHF + LHF, Вт/м²")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
plt.title("Совместная изменчивость U60_10 и суммарного турбулентного потока тепла")
save_figure("U60_10_and_total_heat_flux_timeseries_RU")


fig, ax1 = plt.subplots(figsize=(15, 6))

ax1.plot(df.index, df["U60_10"], linewidth=1.0, label="U60_10")
ax1.plot(df.index, df["U60_10_rolling"], linewidth=2.0, label="U60_10 running mean")
ax1.set_xlabel("Year")
ax1.set_ylabel("U60_10, m s$^{-1}$")
ax1.grid(True, linewidth=0.4, alpha=0.5)

ax2 = ax1.twinx()
ax2.plot(df.index, df["SHF_plus_LHF_Wm2"], linewidth=0.8, alpha=0.6, label="SHF+LHF")
ax2.plot(df.index, df["SHF_plus_LHF_rolling"], linewidth=2.0, label="SHF+LHF running mean")
ax2.set_ylabel("SHF + LHF, W m$^{-2}$")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
plt.title("Temporal variability of U60_10 and total turbulent heat flux")
save_figure("U60_10_and_total_heat_flux_timeseries_EN")


# ============================================================
# 10. Scatter plot
# ============================================================

plt.figure(figsize=(8, 6))
plt.scatter(df["SHF_plus_LHF_Wm2"], df["U60_10"], alpha=0.7)
plt.title(f"Связь U60_10 и SHF+LHF, r = {corr_raw:.2f}")
plt.xlabel("SHF + LHF, Вт/м²")
plt.ylabel("U60_10, м/с")
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("scatter_U60_10_vs_total_heat_flux_RU")


plt.figure(figsize=(8, 6))
plt.scatter(df["SHF_plus_LHF_Wm2"], df["U60_10"], alpha=0.7)
plt.title(f"U60_10 vs SHF+LHF, r = {corr_raw:.2f}")
plt.xlabel("SHF + LHF, W m$^{-2}$")
plt.ylabel("U60_10, m s$^{-1}$")
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("scatter_U60_10_vs_total_heat_flux_EN")


# ============================================================
# 11. Scatter plot для аномалий
# ============================================================

plt.figure(figsize=(8, 6))
plt.scatter(df["SHF_plus_LHF_anom"], df["U60_10_anom"], alpha=0.7)
plt.axhline(0, linestyle="--", linewidth=1)
plt.axvline(0, linestyle="--", linewidth=1)
plt.title(f"Аномалии U60_10 и SHF+LHF, r = {corr_anom:.2f}")
plt.xlabel("Аномалия SHF + LHF, Вт/м²")
plt.ylabel("Аномалия U60_10, м/с")
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("scatter_U60_10_anom_vs_total_heat_flux_anom_RU")


plt.figure(figsize=(8, 6))
plt.scatter(df["SHF_plus_LHF_anom"], df["U60_10_anom"], alpha=0.7)
plt.axhline(0, linestyle="--", linewidth=1)
plt.axvline(0, linestyle="--", linewidth=1)
plt.title(f"U60_10 and SHF+LHF anomalies, r = {corr_anom:.2f}")
plt.xlabel("SHF + LHF anomaly, W m$^{-2}$")
plt.ylabel("U60_10 anomaly, m s$^{-1}$")
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("scatter_U60_10_anom_vs_total_heat_flux_anom_EN")


# ============================================================
# 12. Лаговая корреляция
# ============================================================

plt.figure(figsize=(10, 6))
plt.plot(lag_corr["lag_months"], lag_corr["correlation"], marker="o")
plt.axhline(0, linestyle="--", linewidth=1)
plt.axvline(0, linestyle="--", linewidth=1)
plt.title("Кросс-корреляция: потоки тепла и U60_10")
plt.xlabel("Лаг, месяцы; положительный лаг: поток тепла опережает U60_10")
plt.ylabel("Коэффициент корреляции")
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("lag_correlation_heat_flux_U60_10_RU")


plt.figure(figsize=(10, 6))
plt.plot(lag_corr["lag_months"], lag_corr["correlation"], marker="o")
plt.axhline(0, linestyle="--", linewidth=1)
plt.axvline(0, linestyle="--", linewidth=1)
plt.title("Cross-correlation: heat fluxes and U60_10")
plt.xlabel("Lag, months; positive lag: heat flux leads U60_10")
plt.ylabel("Correlation coefficient")
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("lag_correlation_heat_flux_U60_10_EN")


# ============================================================
# 13. Отдельные ряды SHF и LHF
# ============================================================

plt.figure(figsize=(15, 6))
plt.plot(df.index, df["SHF_Wm2"], label="SHF")
plt.plot(df.index, df["LHF_Wm2"], label="LHF")
plt.plot(df.index, df["SHF_plus_LHF_Wm2"], linewidth=2.0, label="SHF+LHF")
plt.title("Потоки явного, скрытого и суммарного турбулентного тепла")
plt.xlabel("Год")
plt.ylabel("Поток тепла, Вт/м²")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("SHF_LHF_total_heat_flux_timeseries_RU")


# ============================================================
# 14. Сохранение NetCDF
# ============================================================

out_ds = xr.Dataset(
    data_vars={
        "U60_10": ("time", df["U60_10"].values),
        "SHF_Wm2": ("time", df["SHF_Wm2"].values),
        "LHF_Wm2": ("time", df["LHF_Wm2"].values),
        "SHF_plus_LHF_Wm2": ("time", df["SHF_plus_LHF_Wm2"].values),
        "U60_10_anom": ("time", df["U60_10_anom"].values),
        "SHF_plus_LHF_anom": ("time", df["SHF_plus_LHF_anom"].values),
    },
    coords={
        "time": df.index.values
    }
)

out_ds.attrs = {
    "title": "Relationship between U60_10 and turbulent ocean-atmosphere heat fluxes",
    "source": "ERA5 reanalysis",
    "latitude_band": f"{LAT_MIN}-{LAT_MAX}N",
    "winter_only": str(WINTER_ONLY),
    "months": str(WINTER_MONTHS),
    "make_upward_positive": str(MAKE_UPWARD_POSITIVE),
    "correlation_raw": float(corr_raw),
    "correlation_anomalies": float(corr_anom),
}

out_ds.to_netcdf(nc_out)


# ============================================================
# 15. Сохранение Excel
# ============================================================

summary = pd.DataFrame({
    "parameter": [
        "correlation_raw",
        "correlation_anomalies",
        "best_lag_months",
        "best_lag_correlation",
        "number_of_months",
        "latitude_band",
        "winter_only",
        "make_upward_positive"
    ],
    "value": [
        corr_raw,
        corr_anom,
        best_lag_row["lag_months"],
        best_lag_row["correlation"],
        len(df),
        f"{LAT_MIN}-{LAT_MAX}N",
        WINTER_ONLY,
        MAKE_UPWARD_POSITIVE
    ]
})

with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
    df.reset_index().to_excel(writer, sheet_name="Timeseries", index=False)
    lag_corr.to_excel(writer, sheet_name="Lag_correlation", index=False)
    summary.to_excel(writer, sheet_name="Summary", index=False)

print("Готово.")
print(f"Результаты сохранены в папку: {output_dir}")
print(f"Excel: {excel_out}")
print(f"NetCDF: {nc_out}")