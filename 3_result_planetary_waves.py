import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# ============================================================
# 1. Пути
# ============================================================

geopotential_file = r"E:\KL_Data\6_geopotential\geopotential_height_1958_2023.nc"
events_file = r"E:\KL_Data\Resalts\2_results_SSW_composites\SSW_and_composite_analysis.xlsx"

output_dir = r"E:\KL_Data\Resalts\3_planetary_waves"
os.makedirs(output_dir, exist_ok=True)

excel_out = os.path.join(output_dir, "planetary_waves_k1_k2_analysis.xlsx")
nc_out = os.path.join(output_dir, "planetary_waves_k1_k2_amplitudes.nc")


# ============================================================
# 2. Настройки
# ============================================================

LEVEL_HPA = 10
LAT_MIN = 30
LAT_MAX = 90

WINTER_ONLY = True
WINTER_MONTHS = [11, 12, 1, 2, 3]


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


def area_weighted_lat_mean(field):
    """
    Осреднение по широте с весами cos(latitude).
    """
    weights = np.cos(np.deg2rad(field["latitude"]))
    return field.weighted(weights).mean("latitude")


def get_fft_amplitude_by_longitude(field_lon, k):
    """
    Расчёт амплитуды гармоники k по долготе.

    field_lon dims: time, longitude
    Возвращает DataArray с размерностью time.
    """

    # Для FFT вся долгота должна быть одним чанком
    field_lon = field_lon.chunk({"longitude": -1})

    nlon = field_lon.sizes["longitude"]

    fft_coeff = xr.apply_ufunc(
        np.fft.rfft,
        field_lon,
        input_core_dims=[["longitude"]],
        output_core_dims=[["wavenumber"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.complex128],
        dask_gufunc_kwargs={
            "output_sizes": {"wavenumber": nlon // 2 + 1},
            "allow_rechunk": True
        }
    )

    fft_coeff = fft_coeff.assign_coords(
        wavenumber=np.arange(nlon // 2 + 1)
    )

    # drop=True убирает координату wavenumber, чтобы не было MergeError
    amp = 2.0 * np.abs(fft_coeff.sel(wavenumber=k, drop=True)) / nlon
    amp.name = f"wave{k}_amplitude"

    return amp


def read_event_times_from_excel(path, sheet_name):
    df = pd.read_excel(path, sheet_name=sheet_name)
    df["time"] = pd.to_datetime(df["time"])
    return df["time"]


# ============================================================
# 4. Загрузка месяцев сильного и слабого СПВ
# ============================================================

strong_times = read_event_times_from_excel(events_file, "Strong_SPV_months")
weak_times = read_event_times_from_excel(events_file, "Weak_SPV_months")

if WINTER_ONLY:
    strong_times = strong_times[strong_times.dt.month.isin(WINTER_MONTHS)]
    weak_times = weak_times[weak_times.dt.month.isin(WINTER_MONTHS)]

print(f"Сильный СПВ: {len(strong_times)} месяцев")
print(f"Слабый СПВ: {len(weak_times)} месяцев")


# ============================================================
# 5. Загрузка геопотенциальной высоты
# ============================================================

ds = xr.open_dataset(
    geopotential_file,
    engine="netcdf4",
    chunks={
        "valid_time": 132,
        "pressure_level": 1,
        "latitude": 121,
        "longitude": 240
    }
)

ds = rename_time_if_needed(ds)
ds["time"] = pd.to_datetime(ds["time"].values)

H = ds["H"]

# Выбор уровня
H = H.sel(pressure_level=LEVEL_HPA, method="nearest")

# Широтная зона Северного полушария
H = H.sel(latitude=slice(LAT_MAX, LAT_MIN))

# Только зимние месяцы
if WINTER_ONLY:
    H = H.sel(time=H["time"].dt.month.isin(WINTER_MONTHS))


# ============================================================
# 6. Аномалии относительно месячной климатологии
# ============================================================

H_clim = H.groupby("time.month").mean("time")
H_anom = H.groupby("time.month") - H_clim


# ============================================================
# 7. Осреднение по широте и Фурье-разложение по долготе
# ============================================================

H_zonal_band = area_weighted_lat_mean(H_anom)
H_zonal_band = H_zonal_band.chunk({"longitude": -1})

amp_k1 = get_fft_amplitude_by_longitude(H_zonal_band, 1)
amp_k2 = get_fft_amplitude_by_longitude(H_zonal_band, 2)

amp_k1 = amp_k1.compute()
amp_k2 = amp_k2.compute()


# ============================================================
# 8. Сохранение амплитуд в NetCDF
# ============================================================

amp_ds = xr.Dataset(
    data_vars={
        "wave1_amplitude": amp_k1,
        "wave2_amplitude": amp_k2
    }
)

amp_ds.attrs = {
    "title": "Planetary wave amplitudes from geopotential height anomalies",
    "source": "ERA5 reanalysis",
    "level_hPa": str(LEVEL_HPA),
    "latitude_band": f"{LAT_MIN}-{LAT_MAX}N",
    "method": "Fourier decomposition along longitude after cosine-weighted latitudinal averaging",
    "amplitude_units": "m"
}

amp_ds["wave1_amplitude"].attrs = {
    "long_name": "Amplitude of planetary wave number 1",
    "units": "m"
}

amp_ds["wave2_amplitude"].attrs = {
    "long_name": "Amplitude of planetary wave number 2",
    "units": "m"
}

amp_ds.to_netcdf(nc_out)


# ============================================================
# 9. Перевод в DataFrame
# ============================================================

df_amp = pd.DataFrame({
    "time": pd.to_datetime(amp_ds["time"].values),
    "wave1_amplitude_m": amp_ds["wave1_amplitude"].values,
    "wave2_amplitude_m": amp_ds["wave2_amplitude"].values
})

df_amp["year"] = df_amp["time"].dt.year
df_amp["month"] = df_amp["time"].dt.month
df_amp["decade"] = (df_amp["year"] // 10) * 10
df_amp["year_month"] = df_amp["time"].dt.to_period("M").astype(str)

strong_times_set = set(pd.to_datetime(strong_times).dt.to_period("M").astype(str))
weak_times_set = set(pd.to_datetime(weak_times).dt.to_period("M").astype(str))

df_amp["SPV_group"] = "other"
df_amp.loc[df_amp["year_month"].isin(strong_times_set), "SPV_group"] = "strong_SPV"
df_amp.loc[df_amp["year_month"].isin(weak_times_set), "SPV_group"] = "weak_SPV"


# ============================================================
# 10. Статистика по группам
# ============================================================

df_compare = df_amp[df_amp["SPV_group"].isin(["strong_SPV", "weak_SPV"])].copy()

df_group_stats = (
    df_compare
    .groupby("SPV_group")[["wave1_amplitude_m", "wave2_amplitude_m"]]
    .agg(["mean", "std", "median", "count"])
)

df_group_stats.columns = [
    "_".join(col).strip() for col in df_group_stats.columns.values
]
df_group_stats = df_group_stats.reset_index()

mean_plot = (
    df_compare
    .groupby("SPV_group")[["wave1_amplitude_m", "wave2_amplitude_m"]]
    .mean()
    .loc[["strong_SPV", "weak_SPV"]]
)


# ============================================================
# 11. Временные ряды амплитуд k=1 и k=2
# ============================================================

plt.figure(figsize=(15, 6))
plt.plot(df_amp["time"], df_amp["wave1_amplitude_m"], linewidth=1.0, label="Волновое число k=1")
plt.plot(df_amp["time"], df_amp["wave2_amplitude_m"], linewidth=1.0, label="Волновое число k=2")
plt.title(f"Амплитуды планетарных волн k=1 и k=2, {LEVEL_HPA} гПа")
plt.xlabel("Год")
plt.ylabel("Амплитуда, м")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure(f"planetary_wave_amplitudes_timeseries_{LEVEL_HPA}hPa_RU")

plt.figure(figsize=(15, 6))
plt.plot(df_amp["time"], df_amp["wave1_amplitude_m"], linewidth=1.0, label="Wave number k=1")
plt.plot(df_amp["time"], df_amp["wave2_amplitude_m"], linewidth=1.0, label="Wave number k=2")
plt.title(f"Planetary wave amplitudes k=1 and k=2, {LEVEL_HPA} hPa")
plt.xlabel("Year")
plt.ylabel("Amplitude, m")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure(f"planetary_wave_amplitudes_timeseries_{LEVEL_HPA}hPa_EN")


# ============================================================
# 12. Boxplot: k=1 при сильном и слабом СПВ
# ============================================================

labels_ru = {
    "strong_SPV": "Сильный СПВ",
    "weak_SPV": "Слабый СПВ"
}

labels_en = {
    "strong_SPV": "Strong SPV",
    "weak_SPV": "Weak SPV"
}

data_k1 = [
    df_compare[df_compare["SPV_group"] == "strong_SPV"]["wave1_amplitude_m"],
    df_compare[df_compare["SPV_group"] == "weak_SPV"]["wave1_amplitude_m"]
]

plt.figure(figsize=(9, 6))
plt.boxplot(data_k1, tick_labels=[labels_ru["strong_SPV"], labels_ru["weak_SPV"]])
plt.title(f"Амплитуда планетарной волны k=1 при сильном и слабом СПВ, {LEVEL_HPA} гПа")
plt.ylabel("Амплитуда, м")
plt.grid(True, axis="y", linewidth=0.4, alpha=0.5)
save_figure(f"wave1_amplitude_strong_vs_weak_SPV_{LEVEL_HPA}hPa_RU")

plt.figure(figsize=(9, 6))
plt.boxplot(data_k1, tick_labels=[labels_en["strong_SPV"], labels_en["weak_SPV"]])
plt.title(f"Planetary wave k=1 amplitude for strong and weak SPV, {LEVEL_HPA} hPa")
plt.ylabel("Amplitude, m")
plt.grid(True, axis="y", linewidth=0.4, alpha=0.5)
save_figure(f"wave1_amplitude_strong_vs_weak_SPV_{LEVEL_HPA}hPa_EN")


# ============================================================
# 13. Boxplot: k=2 при сильном и слабом СПВ
# ============================================================

data_k2 = [
    df_compare[df_compare["SPV_group"] == "strong_SPV"]["wave2_amplitude_m"],
    df_compare[df_compare["SPV_group"] == "weak_SPV"]["wave2_amplitude_m"]
]

plt.figure(figsize=(9, 6))
plt.boxplot(data_k2, tick_labels=[labels_ru["strong_SPV"], labels_ru["weak_SPV"]])
plt.title(f"Амплитуда планетарной волны k=2 при сильном и слабом СПВ, {LEVEL_HPA} гПа")
plt.ylabel("Амплитуда, м")
plt.grid(True, axis="y", linewidth=0.4, alpha=0.5)
save_figure(f"wave2_amplitude_strong_vs_weak_SPV_{LEVEL_HPA}hPa_RU")

plt.figure(figsize=(9, 6))
plt.boxplot(data_k2, tick_labels=[labels_en["strong_SPV"], labels_en["weak_SPV"]])
plt.title(f"Planetary wave k=2 amplitude for strong and weak SPV, {LEVEL_HPA} hPa")
plt.ylabel("Amplitude, m")
plt.grid(True, axis="y", linewidth=0.4, alpha=0.5)
save_figure(f"wave2_amplitude_strong_vs_weak_SPV_{LEVEL_HPA}hPa_EN")


# ============================================================
# 14. Средние амплитуды k=1 и k=2 по группам
# ============================================================

x = np.arange(len(mean_plot.index))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar(x - width / 2, mean_plot["wave1_amplitude_m"], width, label="k=1")
plt.bar(x + width / 2, mean_plot["wave2_amplitude_m"], width, label="k=2")
plt.xticks(x, [labels_ru[i] for i in mean_plot.index])
plt.title(f"Средние амплитуды планетарных волн при разных состояниях СПВ, {LEVEL_HPA} гПа")
plt.ylabel("Амплитуда, м")
plt.legend()
plt.grid(True, axis="y", linewidth=0.4, alpha=0.5)
save_figure(f"mean_wave_amplitudes_strong_vs_weak_SPV_{LEVEL_HPA}hPa_RU")

plt.figure(figsize=(10, 6))
plt.bar(x - width / 2, mean_plot["wave1_amplitude_m"], width, label="k=1")
plt.bar(x + width / 2, mean_plot["wave2_amplitude_m"], width, label="k=2")
plt.xticks(x, [labels_en[i] for i in mean_plot.index])
plt.title(f"Mean planetary wave amplitudes for different SPV states, {LEVEL_HPA} hPa")
plt.ylabel("Amplitude, m")
plt.legend()
plt.grid(True, axis="y", linewidth=0.4, alpha=0.5)
save_figure(f"mean_wave_amplitudes_strong_vs_weak_SPV_{LEVEL_HPA}hPa_EN")


# ============================================================
# 15. Сохранение таблиц в Excel
# ============================================================

with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
    df_amp.to_excel(writer, sheet_name="Wave_amplitudes", index=False)
    df_compare.to_excel(writer, sheet_name="Strong_Weak_data", index=False)
    df_group_stats.to_excel(writer, sheet_name="Group_statistics", index=False)
    mean_plot.reset_index().to_excel(writer, sheet_name="Mean_amplitudes", index=False)

print("Готово.")
print(f"Результаты сохранены в папку: {output_dir}")
print(f"Excel: {excel_out}")
print(f"NetCDF: {nc_out}")