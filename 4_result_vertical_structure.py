import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ============================================================
# 1. Пути к данным
# ============================================================

u_file = r"N:\KL_Data\4_u10hPa\U60_10_1958_2023.nc"
geopotential_file = r"N:\KL_Data\6_geopotential\geopotential_height_1958_2023.nc"
temperature_file = r"N:\KL_Data\7_temperature\temperature_1958_2023_C.nc"

output_dir = r"N:\KL_Data\Resalts\4_vertical_structure"
os.makedirs(output_dir, exist_ok=True)

excel_out = os.path.join(output_dir, "vertical_structure_analysis.xlsx")
nc_out = os.path.join(output_dir, "vertical_structure_anomalies.nc")


# ============================================================
# 2. Настройки
# ============================================================

PRESSURE_LEVELS = [10, 50, 100]
LAT_MIN = 60
LAT_MAX = 90

WINTER_ONLY = True
WINTER_MONTHS = [11, 12, 1, 2, 3]

ROLLING_MONTHS = 3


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
    """
    Осреднение по широте и долготе с весами cos(latitude).
    """
    weights = np.cos(np.deg2rad(field["latitude"]))
    return field.weighted(weights).mean(("latitude", "longitude"))


def monthly_anomalies(field):
    """
    Аномалии относительно месячной климатологии.
    """
    clim = field.groupby("time.month").mean("time")
    return field.groupby("time.month") - clim


def prepare_time(ds):
    ds = rename_time_if_needed(ds)
    ds["time"] = pd.to_datetime(ds["time"].values)
    return ds


# ============================================================
# 4. Загрузка U60_10
# ============================================================

ds_u = xr.open_dataset(u_file, engine="netcdf4")
ds_u = prepare_time(ds_u)

u = ds_u["U60_10"]

if "pressure_level" in u.dims:
    u = u.squeeze("pressure_level", drop=True)

u_series = u.to_series()
u_series.name = "U60_10"

if WINTER_ONLY:
    u_series = u_series[u_series.index.month.isin(WINTER_MONTHS)]

ssw_times = u_series[u_series < 0].index

strong_threshold = u_series.quantile(0.75)
weak_threshold = u_series.quantile(0.25)

strong_times = u_series[u_series >= strong_threshold].index
weak_times = u_series[u_series <= weak_threshold].index

print(f"Число ВСП-месяцев: {len(ssw_times)}")
print(f"Сильный СПВ: {len(strong_times)} месяцев")
print(f"Слабый СПВ: {len(weak_times)} месяцев")
print(f"Порог сильного СПВ: {strong_threshold:.2f} м/с")
print(f"Порог слабого СПВ: {weak_threshold:.2f} м/с")


# ============================================================
# 5. Загрузка температуры и геопотенциальной высоты
# ============================================================

ds_T = xr.open_dataset(
    temperature_file,
    engine="netcdf4",
    chunks={
        "valid_time": 132,
        "pressure_level": 1,
        "latitude": 121,
        "longitude": 240
    }
)

ds_H = xr.open_dataset(
    geopotential_file,
    engine="netcdf4",
    chunks={
        "valid_time": 132,
        "pressure_level": 1,
        "latitude": 121,
        "longitude": 240
    }
)

ds_T = prepare_time(ds_T)
ds_H = prepare_time(ds_H)

T = ds_T["t_C"].sel(pressure_level=PRESSURE_LEVELS)
H = ds_H["H"].sel(pressure_level=PRESSURE_LEVELS)

# Полярная область
T = T.sel(latitude=slice(LAT_MAX, LAT_MIN))
H = H.sel(latitude=slice(LAT_MAX, LAT_MIN))

if WINTER_ONLY:
    T = T.sel(time=T["time"].dt.month.isin(WINTER_MONTHS))
    H = H.sel(time=H["time"].dt.month.isin(WINTER_MONTHS))


# ============================================================
# 6. Осреднение по полярной области
# ============================================================

T_polar = area_weighted_mean(T)
H_polar = area_weighted_mean(H)

T_polar = T_polar.compute()
H_polar = H_polar.compute()


# ============================================================
# 7. Аномалии относительно месячной климатологии
# ============================================================

T_anom = monthly_anomalies(T_polar)
H_anom = monthly_anomalies(H_polar)

T_anom = T_anom.compute()
H_anom = H_anom.compute()


# ============================================================
# 8. Скользящее среднее для временно-высотных диаграмм
# ============================================================

T_anom_smooth = T_anom.rolling(time=ROLLING_MONTHS, center=True, min_periods=1).mean()
H_anom_smooth = H_anom.rolling(time=ROLLING_MONTHS, center=True, min_periods=1).mean()


# ============================================================
# 9. Композитные вертикальные профили
# ============================================================

T_ssw = T_anom.sel(time=ssw_times).mean("time")
T_strong = T_anom.sel(time=strong_times).mean("time")
T_weak = T_anom.sel(time=weak_times).mean("time")

H_ssw = H_anom.sel(time=ssw_times).mean("time")
H_strong = H_anom.sel(time=strong_times).mean("time")
H_weak = H_anom.sel(time=weak_times).mean("time")


# ============================================================
# 10. Временно-высотная диаграмма температуры
# ============================================================

time_values = pd.to_datetime(T_anom_smooth["time"].values)
levels = T_anom_smooth["pressure_level"].values

plt.figure(figsize=(15, 6))

plt.contourf(
    time_values,
    levels,
    T_anom_smooth.transpose("pressure_level", "time").values,
    levels=21,
    cmap="RdBu_r"
)

plt.gca().invert_yaxis()
plt.colorbar(label="°C")
plt.title("Временно-высотная диаграмма аномалий температуры в полярной стратосфере")
plt.xlabel("Год")
plt.ylabel("Давление, гПа")

save_figure("time_height_temperature_anomaly_RU")


plt.figure(figsize=(15, 6))

plt.contourf(
    time_values,
    levels,
    T_anom_smooth.transpose("pressure_level", "time").values,
    levels=21,
    cmap="RdBu_r"
)

plt.gca().invert_yaxis()
plt.colorbar(label="°C")
plt.title("Time-height diagram of polar stratospheric temperature anomalies")
plt.xlabel("Year")
plt.ylabel("Pressure, hPa")

save_figure("time_height_temperature_anomaly_EN")


# ============================================================
# 11. Временно-высотная диаграмма геопотенциальной высоты
# ============================================================

time_values = pd.to_datetime(H_anom_smooth["time"].values)
levels = H_anom_smooth["pressure_level"].values

plt.figure(figsize=(15, 6))

plt.contourf(
    time_values,
    levels,
    H_anom_smooth.transpose("pressure_level", "time").values,
    levels=21,
    cmap="RdBu_r"
)

plt.gca().invert_yaxis()
plt.colorbar(label="м")
plt.title("Временно-высотная диаграмма аномалий геопотенциальной высоты")
plt.xlabel("Год")
plt.ylabel("Давление, гПа")

save_figure("time_height_geopotential_height_anomaly_RU")


plt.figure(figsize=(15, 6))

plt.contourf(
    time_values,
    levels,
    H_anom_smooth.transpose("pressure_level", "time").values,
    levels=21,
    cmap="RdBu_r"
)

plt.gca().invert_yaxis()
plt.colorbar(label="m")
plt.title("Time-height diagram of geopotential height anomalies")
plt.xlabel("Year")
plt.ylabel("Pressure, hPa")

save_figure("time_height_geopotential_height_anomaly_EN")


# ============================================================
# 12. Вертикальные профили температуры
# ============================================================

plt.figure(figsize=(7, 8))

plt.plot(T_strong.values, PRESSURE_LEVELS, marker="o", label="Сильный СПВ")
plt.plot(T_weak.values, PRESSURE_LEVELS, marker="o", label="Слабый СПВ")
plt.plot(T_ssw.values, PRESSURE_LEVELS, marker="o", label="ВСП")

plt.gca().invert_yaxis()
plt.title("Вертикальные профили аномалий температуры")
plt.xlabel("Аномалия температуры, °C")
plt.ylabel("Давление, гПа")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)

save_figure("vertical_profile_temperature_anomaly_RU")


plt.figure(figsize=(7, 8))

plt.plot(T_strong.values, PRESSURE_LEVELS, marker="o", label="Strong SPV")
plt.plot(T_weak.values, PRESSURE_LEVELS, marker="o", label="Weak SPV")
plt.plot(T_ssw.values, PRESSURE_LEVELS, marker="o", label="SSW")

plt.gca().invert_yaxis()
plt.title("Vertical profiles of temperature anomalies")
plt.xlabel("Temperature anomaly, °C")
plt.ylabel("Pressure, hPa")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)

save_figure("vertical_profile_temperature_anomaly_EN")


# ============================================================
# 13. Вертикальные профили геопотенциальной высоты
# ============================================================

plt.figure(figsize=(7, 8))

plt.plot(H_strong.values, PRESSURE_LEVELS, marker="o", label="Сильный СПВ")
plt.plot(H_weak.values, PRESSURE_LEVELS, marker="o", label="Слабый СПВ")
plt.plot(H_ssw.values, PRESSURE_LEVELS, marker="o", label="ВСП")

plt.gca().invert_yaxis()
plt.title("Вертикальные профили аномалий геопотенциальной высоты")
plt.xlabel("Аномалия геопотенциальной высоты, м")
plt.ylabel("Давление, гПа")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)

save_figure("vertical_profile_geopotential_height_anomaly_RU")


plt.figure(figsize=(7, 8))

plt.plot(H_strong.values, PRESSURE_LEVELS, marker="o", label="Strong SPV")
plt.plot(H_weak.values, PRESSURE_LEVELS, marker="o", label="Weak SPV")
plt.plot(H_ssw.values, PRESSURE_LEVELS, marker="o", label="SSW")

plt.gca().invert_yaxis()
plt.title("Vertical profiles of geopotential height anomalies")
plt.xlabel("Geopotential height anomaly, m")
plt.ylabel("Pressure, hPa")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)

save_figure("vertical_profile_geopotential_height_anomaly_EN")


# ============================================================
# 14. Временно-высотные диаграммы + отметки ВСП
# ============================================================

plt.figure(figsize=(15, 6))

plt.contourf(
    pd.to_datetime(T_anom_smooth["time"].values),
    T_anom_smooth["pressure_level"].values,
    T_anom_smooth.transpose("pressure_level", "time").values,
    levels=21,
    cmap="RdBu_r"
)

for t in ssw_times:
    plt.axvline(t, color="black", linewidth=0.7, alpha=0.5)

plt.gca().invert_yaxis()
plt.colorbar(label="°C")
plt.title("Аномалии температуры и моменты ВСП")
plt.xlabel("Год")
plt.ylabel("Давление, гПа")

save_figure("time_height_temperature_anomaly_with_SSW_RU")


plt.figure(figsize=(15, 6))

plt.contourf(
    pd.to_datetime(H_anom_smooth["time"].values),
    H_anom_smooth["pressure_level"].values,
    H_anom_smooth.transpose("pressure_level", "time").values,
    levels=21,
    cmap="RdBu_r"
)

for t in ssw_times:
    plt.axvline(t, color="black", linewidth=0.7, alpha=0.5)

plt.gca().invert_yaxis()
plt.colorbar(label="м")
plt.title("Аномалии геопотенциальной высоты и моменты ВСП")
plt.xlabel("Год")
plt.ylabel("Давление, гПа")

save_figure("time_height_geopotential_height_anomaly_with_SSW_RU")


# ============================================================
# 15. Сохранение NetCDF
# ============================================================

out_ds = xr.Dataset(
    data_vars={
        "T_polar": T_polar,
        "H_polar": H_polar,
        "T_anomaly": T_anom,
        "H_anomaly": H_anom,
        "T_anomaly_smooth": T_anom_smooth,
        "H_anomaly_smooth": H_anom_smooth,
        "T_profile_strong_SPV": T_strong,
        "T_profile_weak_SPV": T_weak,
        "T_profile_SSW": T_ssw,
        "H_profile_strong_SPV": H_strong,
        "H_profile_weak_SPV": H_weak,
        "H_profile_SSW": H_ssw,
    }
)

out_ds.attrs = {
    "title": "Vertical structure of polar stratospheric anomalies",
    "source": "ERA5 reanalysis",
    "latitude_band": f"{LAT_MIN}-{LAT_MAX}N",
    "pressure_levels": str(PRESSURE_LEVELS),
    "winter_only": str(WINTER_ONLY),
    "SSW_criterion": "U60_10 < 0",
    "strong_SPV_criterion": f"U60_10 >= {strong_threshold:.3f}",
    "weak_SPV_criterion": f"U60_10 <= {weak_threshold:.3f}",
}

out_ds.to_netcdf(nc_out)


# ============================================================
# 16. Сохранение Excel
# ============================================================

df_T = T_anom.to_dataframe(name="T_anomaly_C").reset_index()
df_H = H_anom.to_dataframe(name="H_anomaly_m").reset_index()

df_profiles = pd.DataFrame({
    "pressure_level_hPa": PRESSURE_LEVELS,
    "T_strong_SPV_C": T_strong.values,
    "T_weak_SPV_C": T_weak.values,
    "T_SSW_C": T_ssw.values,
    "H_strong_SPV_m": H_strong.values,
    "H_weak_SPV_m": H_weak.values,
    "H_SSW_m": H_ssw.values,
})

df_events = pd.DataFrame({
    "SSW_time": ssw_times
})

with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
    df_profiles.to_excel(writer, sheet_name="Vertical_profiles", index=False)
    df_events.to_excel(writer, sheet_name="SSW_events", index=False)
    df_T.to_excel(writer, sheet_name="T_anomalies", index=False)
    df_H.to_excel(writer, sheet_name="H_anomalies", index=False)

print("Готово.")
print(f"Результаты сохранены в папку: {output_dir}")
print(f"Excel: {excel_out}")
print(f"NetCDF: {nc_out}")