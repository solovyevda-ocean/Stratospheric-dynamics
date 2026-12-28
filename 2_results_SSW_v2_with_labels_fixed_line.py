import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.path as mpath

import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ============================================================
# 1. Пути к данным
# ============================================================

u_file = r"N:\KL_Data\4_u10hPa\U60_10_1958_2023.nc"

geopotential_file = r"N:\KL_Data\6_geopotential\geopotential_height_1958_2023.nc"
temperature_file = r"N:\KL_Data\7_temperature\temperature_1958_2023_C.nc"

output_dir = r"N:\KL_Data\Resalts\2_SSW_composites_V3"
os.makedirs(output_dir, exist_ok=True)

excel_file = os.path.join(output_dir, "SSW_and_composite_analysis.xlsx")


# ============================================================
# 2. Настройки анализа
# ============================================================

# Анализировать только зимние месяцы?
# Для СПВ обычно используют холодный сезон: ноябрь–март
WINTER_ONLY = True
WINTER_MONTHS = [11, 12, 1, 2, 3]

# Уровень для карт
MAP_LEVEL = 10  # hPa; можно заменить на 100

# Пороговые квантили для сильного и слабого СПВ
STRONG_Q = 0.75
WEAK_Q = 0.25

# Область отображения карт
LAT_MIN = 0
LAT_MAX = 90

# Южная граница полярной стереографической карты.
# Рекомендуемое значение для анализа СПВ: 20 или 30° с. ш.
POLAR_MAP_LAT_MIN = 20

# Разрешение береговой линии Cartopy: "110m", "50m" или "10m"
COASTLINE_RESOLUTION = "50m"


# ============================================================
# 3. Вспомогательные функции
# ============================================================

def rename_time_if_needed(obj):
    """Переименование valid_time в time."""
    if "valid_time" in obj.dims:
        obj = obj.rename({"valid_time": "time"})
    elif "valid_time" in obj.coords:
        obj = obj.rename({"valid_time": "time"})
    return obj


def save_figure(base_name):
    """Сохранение текущего рисунка в PNG и SVG."""
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"{base_name}.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.savefig(
        os.path.join(output_dir, f"{base_name}.svg"),
        bbox_inches="tight"
    )
    plt.close()


def prepare_u60(u_path):
    """Загрузка и подготовка временного ряда U60_10."""
    ds = xr.open_dataset(u_path, engine="netcdf4")
    ds = rename_time_if_needed(ds)

    u = ds["U60_10"]

    if "pressure_level" in u.dims:
        u = u.squeeze("pressure_level", drop=True)

    u["time"] = pd.to_datetime(u["time"].values)

    u_series = u.to_series()
    u_series.name = "U60_10"

    return u_series


def filter_winter(series):
    """Фильтрация временного ряда по зимним месяцам."""
    if WINTER_ONLY:
        return series[series.index.month.isin(WINTER_MONTHS)]
    return series


def open_field_dataset(path, chunks=True):
    """
    Открытие крупного NetCDF-файла.

    Размеры блоков задаются после чтения структуры файла, поэтому функция
    корректно работает как с координатой valid_time, так и с time.
    """
    ds = xr.open_dataset(path, engine="netcdf4")
    ds = rename_time_if_needed(ds)
    ds["time"] = pd.to_datetime(ds["time"].values)

    if chunks:
        chunk_dict = {}

        if "time" in ds.dims:
            chunk_dict["time"] = 12
        if "pressure_level" in ds.dims:
            chunk_dict["pressure_level"] = 1
        if "latitude" in ds.dims:
            chunk_dict["latitude"] = min(180, ds.sizes["latitude"])
        if "longitude" in ds.dims:
            chunk_dict["longitude"] = min(360, ds.sizes["longitude"])

        if chunk_dict:
            ds = ds.chunk(chunk_dict)

    return ds


def select_field_for_composite(ds, var_name, level):
    """Выбор переменной, изобарического уровня и Северного полушария."""
    field = ds[var_name]

    if "pressure_level" in field.dims:
        field = field.sel(pressure_level=level, method="nearest")

    latitude = field["latitude"]

    # Учитывается как убывающий, так и возрастающий порядок широт.
    if latitude.values[0] > latitude.values[-1]:
        field = field.sel(latitude=slice(LAT_MAX, LAT_MIN))
    else:
        field = field.sel(latitude=slice(LAT_MIN, LAT_MAX))

    return field


def monthly_anomalies(field):
    """Расчёт месячных аномалий относительно климатологии каждого месяца."""
    climatology = field.groupby("time.month").mean("time")
    anomalies = field.groupby("time.month") - climatology
    return anomalies


def select_times(field, event_times):
    """Выбор полей по датам событий."""
    event_times = pd.to_datetime(event_times)

    available_times = pd.DatetimeIndex(field["time"].values)
    common_times = available_times.intersection(event_times)

    if len(common_times) == 0:
        raise ValueError(
            "В поле отсутствуют даты, совпадающие с датами выбранных событий."
        )

    if len(common_times) < len(event_times):
        print(
            f"Предупреждение: найдено {len(common_times)} из "
            f"{len(event_times)} дат событий."
        )

    return field.sel(time=common_times)


def composite_mean(field_anom, event_times):
    """Средняя аномалия для набора событий."""
    selected = select_times(field_anom, event_times)
    return selected.mean("time")


def add_circular_boundary(ax):
    """Задание круглой границы полярной карты."""
    theta = np.linspace(0, 2 * np.pi, 200)
    center = np.array([0.5, 0.5])
    radius = 0.5

    vertices = np.column_stack([np.sin(theta), np.cos(theta)])
    circle = mpath.Path(vertices * radius + center)

    ax.set_boundary(circle, transform=ax.transAxes)



def format_longitude_label(lon):
    """Форматирование подписи долготы."""
    lon = ((lon + 180) % 360) - 180

    if lon == 0:
        return "0°"
    if abs(lon) == 180:
        return "180°"
    if lon > 0:
        return f"{int(lon)}°E"
    return f"{int(abs(lon))}°W"


def add_polar_coordinate_labels(ax):
    """
    Добавление подписей долготы по внешней границе карты
    и подписей широты внутри полярной области.
    """
    plate_carree = ccrs.PlateCarree()

    # Подписи меридианов по окружности.
    longitude_ticks = np.arange(-180, 180, 30)
    longitude_label_lat = POLAR_MAP_LAT_MIN + 1.0

    for lon_tick in longitude_ticks:
        ax.text(
            lon_tick,
            longitude_label_lat,
            format_longitude_label(lon_tick),
            transform=plate_carree,
            ha="center",
            va="center",
            fontsize=8,
            clip_on=False,
            zorder=10,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.65,
                "pad": 0.5
            }
        )

    # Подписи параллелей вдоль меридиана 135° в. д.
    latitude_ticks = np.arange(max(30, POLAR_MAP_LAT_MIN), 90, 10)
    latitude_label_lon = 135

    for lat_tick in latitude_ticks:
        ax.text(
            latitude_label_lon,
            lat_tick,
            f"{int(lat_tick)}°N",
            transform=plate_carree,
            ha="left",
            va="center",
            fontsize=8,
            clip_on=True,
            zorder=10,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.65,
                "pad": 0.4
            }
        )

    # Подпись Северного полюса.
    ax.text(
        0,
        90,
        "90°N",
        transform=plate_carree,
        ha="center",
        va="bottom",
        fontsize=8,
        zorder=10,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.65,
            "pad": 0.4
        }
    )


def calculate_symmetric_limit(values):
    """Расчёт симметричного предела цветовой шкалы."""
    vmax = np.nanpercentile(np.abs(values), 98)

    if not np.isfinite(vmax) or vmax == 0:
        vmax = np.nanmax(np.abs(values))

    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    return float(vmax)


def plot_map(dataarray, title_ru, title_en, filename_base, units):
    """
    Построение карт аномалий в северной полярной
    стереографической проекции.
    """
    lon = dataarray["longitude"].values
    lat = dataarray["latitude"].values
    values = np.asarray(dataarray.values)

    lon2d, lat2d = np.meshgrid(lon, lat)

    vmax = calculate_symmetric_limit(values)
    levels = np.linspace(-vmax, vmax, 21)

    map_versions = [
        {
            "title": title_ru,
            "suffix": "RU",
            "colorbar_label": units
        },
        {
            "title": title_en,
            "suffix": "EN",
            "colorbar_label": units
        }
    ]

    for version in map_versions:
        fig = plt.figure(figsize=(8.5, 8.5))
        ax = plt.axes(projection=ccrs.NorthPolarStereo())

        ax.set_extent(
            [-180, 180, POLAR_MAP_LAT_MIN, 90],
            crs=ccrs.PlateCarree()
        )

        contour = ax.contourf(
            lon2d,
            lat2d,
            values,
            levels=levels,
            cmap="RdBu_r",
            extend="both",
            transform=ccrs.PlateCarree()
        )

        # Изолинии строятся поверх цветовой заливки. Для уменьшения
        # перегруженности карты используется каждый второй уровень.
        line_levels = levels[::2]
        contour_lines = ax.contour(
            lon2d,
            lat2d,
            values,
            levels=line_levels,
            colors="black",
            linewidths=0.45,
            alpha=0.8,
            transform=ccrs.PlateCarree()
        )

        # Формат подписей выбирается в зависимости от шага между изолиниями.
        line_step = abs(line_levels[1] - line_levels[0])
        if line_step >= 10:
            label_format = "%.0f"
        elif line_step >= 1:
            label_format = "%.1f"
        else:
            label_format = "%.2f"

        ax.clabel(
            contour_lines,
            contour_lines.levels,
            inline=True,
            inline_spacing=3,
            fmt=label_format,
            fontsize=7,
            colors="black"
        )

        ax.coastlines(
            resolution=COASTLINE_RESOLUTION,
            linewidth=0.8
        )
        ax.add_feature(
            cfeature.BORDERS.with_scale(COASTLINE_RESOLUTION),
            linewidth=0.35
        )

        # Параллели и меридианы.
        ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,
            xlocs=np.arange(-180, 181, 30),
            ylocs=np.arange(20, 91, 10),
            linewidth=0.45,
            linestyle="--",
            alpha=0.55
        )

        add_circular_boundary(ax)
        add_polar_coordinate_labels(ax)

        colorbar = fig.colorbar(
            contour,
            ax=ax,
            orientation="horizontal",
            pad=0.06,
            shrink=0.82,
            aspect=35
        )
        colorbar.set_label(version["colorbar_label"])

        ax.set_title(version["title"], fontsize=13, pad=15)

        save_figure(f"{filename_base}_{version['suffix']}")


# ============================================================
# 4. Загрузка U60_10 и выделение ВСП
# ============================================================

u_series_all = prepare_u60(u_file)

# Основной ряд для анализа
u_series = filter_winter(u_series_all)

# ВСП: месяцы, где U60_10 < 0
ssw_series = u_series[u_series < 0]
ssw_times = ssw_series.index

# Пороги сильного и слабого СПВ
strong_threshold = u_series.quantile(STRONG_Q)
weak_threshold = u_series.quantile(WEAK_Q)

strong_series = u_series[u_series >= strong_threshold]
weak_series = u_series[u_series <= weak_threshold]

strong_times = strong_series.index
weak_times = weak_series.index

print("Период анализа:", u_series.index.min(), "-", u_series.index.max())
print("Число месяцев в анализе:", len(u_series))
print("Число ВСП-месяцев:", len(ssw_series))
print(f"Порог сильного СПВ ({STRONG_Q:.2f}): {strong_threshold:.2f} м/с")
print(f"Порог слабого СПВ ({WEAK_Q:.2f}): {weak_threshold:.2f} м/с")
print("Число месяцев сильного СПВ:", len(strong_series))
print("Число месяцев слабого СПВ:", len(weak_series))


# ============================================================
# 5. График U60_10 с выделением ВСП
# ============================================================

rolling_12 = u_series_all.rolling(
    window=12,
    center=True,
    min_periods=6
).mean()

u_mean = u_series_all.mean()

plt.figure(figsize=(15, 6))
plt.plot(
    u_series_all.index,
    u_series_all.values,
    linewidth=0.8,
    label="Месячные значения U60_10"
)
plt.plot(
    rolling_12.index,
    rolling_12.values,
    linewidth=2.0,
    label="12-месячное скользящее среднее"
)
plt.scatter(
    ssw_times,
    ssw_series.values,
    marker="o",
    s=35,
    label="ВСП: U60_10 < 0"
)
plt.axhline(0, linestyle="--", linewidth=1.0, label="Нулевая линия")
plt.axhline(
    u_mean,
    linestyle=":",
    linewidth=1.5,
    label=f"Среднее = {u_mean:.2f} м/с"
)
plt.title("Внезапные стратосферные потепления по индексу U60_10")
plt.xlabel("Год")
plt.ylabel("U60_10, м/с")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("SSW_on_U60_10_timeseries_RU")

plt.figure(figsize=(15, 6))
plt.plot(
    u_series_all.index,
    u_series_all.values,
    linewidth=0.8,
    label="Monthly U60_10"
)
plt.plot(
    rolling_12.index,
    rolling_12.values,
    linewidth=2.0,
    label="12-month running mean"
)
plt.scatter(
    ssw_times,
    ssw_series.values,
    marker="o",
    s=35,
    label="SSW: U60_10 < 0"
)
plt.axhline(0, linestyle="--", linewidth=1.0, label="Zero wind line")
plt.axhline(
    u_mean,
    linestyle=":",
    linewidth=1.5,
    label=f"Mean = {u_mean:.2f} m/s"
)
plt.title("Sudden stratospheric warmings based on U60_10")
plt.xlabel("Year")
plt.ylabel("U60_10, m s$^{-1}$")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)
save_figure("SSW_on_U60_10_timeseries_EN")


# ============================================================
# 6. Частота ВСП по десятилетиям
# ============================================================

ssw_df = pd.DataFrame({
    "time": ssw_times,
    "year": ssw_times.year,
    "month": ssw_times.month,
    "U60_10": ssw_series.values
})

ssw_df["decade"] = (ssw_df["year"] // 10) * 10

ssw_decadal = (
    ssw_df
    .groupby("decade")
    .size()
    .reset_index(name="SSW_frequency")
)

plt.figure(figsize=(10, 6))
plt.bar(
    ssw_decadal["decade"].astype(str),
    ssw_decadal["SSW_frequency"]
)
plt.title("Частота ВСП по десятилетиям")
plt.xlabel("Десятилетие")
plt.ylabel("Число месяцев с U60_10 < 0")
plt.grid(axis="y", linewidth=0.4, alpha=0.5)
save_figure("SSW_frequency_by_decade_RU")

plt.figure(figsize=(10, 6))
plt.bar(
    ssw_decadal["decade"].astype(str),
    ssw_decadal["SSW_frequency"]
)
plt.title("SSW frequency by decade")
plt.xlabel("Decade")
plt.ylabel("Number of months with U60_10 < 0")
plt.grid(axis="y", linewidth=0.4, alpha=0.5)
save_figure("SSW_frequency_by_decade_EN")


# ============================================================
# 7. Сохранение таблиц по ВСП и группам СПВ
# ============================================================

events_summary = pd.DataFrame({
    "group": ["Strong SPV", "Weak SPV", "SSW"],
    "criterion": [
        f"U60_10 >= {strong_threshold:.3f}",
        f"U60_10 <= {weak_threshold:.3f}",
        "U60_10 < 0"
    ],
    "number_of_months": [
        len(strong_series),
        len(weak_series),
        len(ssw_series)
    ]
})

strong_df = pd.DataFrame({
    "time": strong_times,
    "year": strong_times.year,
    "month": strong_times.month,
    "U60_10": strong_series.values
})

weak_df = pd.DataFrame({
    "time": weak_times,
    "year": weak_times.year,
    "month": weak_times.month,
    "U60_10": weak_series.values
})


# ============================================================
# 8. Композитный анализ геопотенциальной высоты и температуры
# ============================================================

print("Открытие геопотенциала...")
ds_H = open_field_dataset(geopotential_file, chunks=True)

print("Открытие температуры...")
ds_T = open_field_dataset(temperature_file, chunks=True)

# Геопотенциальная высота: H, м
H = select_field_for_composite(ds_H, "H", MAP_LEVEL)

# Температура: t_C, °C
T = select_field_for_composite(ds_T, "t_C", MAP_LEVEL)

# Месячные аномалии
print("Расчёт месячных аномалий...")
H_anom = monthly_anomalies(H)
T_anom = monthly_anomalies(T)

# Композиты
print("Расчёт композитов...")
H_strong = composite_mean(H_anom, strong_times)
H_weak = composite_mean(H_anom, weak_times)
H_ssw = composite_mean(H_anom, ssw_times)

T_strong = composite_mean(T_anom, strong_times)
T_weak = composite_mean(T_anom, weak_times)
T_ssw = composite_mean(T_anom, ssw_times)

# Принудительный расчёт, если используется Dask
H_strong = H_strong.compute()
H_weak = H_weak.compute()
H_ssw = H_ssw.compute()

T_strong = T_strong.compute()
T_weak = T_weak.compute()
T_ssw = T_ssw.compute()


# ============================================================
# 9. Сохранение композитов в NetCDF
# ============================================================

composite_ds = xr.Dataset(
    data_vars={
        "H_anomaly_strong_SPV": H_strong,
        "H_anomaly_weak_SPV": H_weak,
        "H_anomaly_SSW": H_ssw,
        "T_anomaly_strong_SPV": T_strong,
        "T_anomaly_weak_SPV": T_weak,
        "T_anomaly_SSW": T_ssw,
    }
)

composite_ds.attrs = {
    "title": (
        "Composite anomalies for strong SPV, weak SPV "
        "and SSW conditions"
    ),
    "U60_10_strong_threshold": float(strong_threshold),
    "U60_10_weak_threshold": float(weak_threshold),
    "SSW_criterion": "U60_10 < 0",
    "level_hPa": MAP_LEVEL,
    "period": "1958-2023",
    "winter_only": str(WINTER_ONLY)
}

composite_nc = os.path.join(
    output_dir,
    f"Composite_anomalies_{MAP_LEVEL}hPa.nc"
)
composite_ds.to_netcdf(composite_nc)


# ============================================================
# 10. Карты аномалий геопотенциальной высоты
# ============================================================

plot_map(
    H_strong,
    f"Аномалия геопотенциальной высоты при сильном СПВ, "
    f"{MAP_LEVEL} гПа",
    f"Geopotential height anomaly for strong SPV, "
    f"{MAP_LEVEL} hPa",
    f"H_anomaly_strong_SPV_{MAP_LEVEL}hPa",
    "м"
)

plot_map(
    H_weak,
    f"Аномалия геопотенциальной высоты при слабом СПВ, "
    f"{MAP_LEVEL} гПа",
    f"Geopotential height anomaly for weak SPV, "
    f"{MAP_LEVEL} hPa",
    f"H_anomaly_weak_SPV_{MAP_LEVEL}hPa",
    "м"
)

plot_map(
    H_ssw,
    f"Аномалия геопотенциальной высоты при ВСП, "
    f"{MAP_LEVEL} гПа",
    f"Geopotential height anomaly for SSW, "
    f"{MAP_LEVEL} hPa",
    f"H_anomaly_SSW_{MAP_LEVEL}hPa",
    "м"
)


# ============================================================
# 11. Карты аномалий температуры
# ============================================================

plot_map(
    T_strong,
    f"Аномалия температуры при сильном СПВ, "
    f"{MAP_LEVEL} гПа",
    f"Temperature anomaly for strong SPV, "
    f"{MAP_LEVEL} hPa",
    f"T_anomaly_strong_SPV_{MAP_LEVEL}hPa",
    "°C"
)

plot_map(
    T_weak,
    f"Аномалия температуры при слабом СПВ, "
    f"{MAP_LEVEL} гПа",
    f"Temperature anomaly for weak SPV, "
    f"{MAP_LEVEL} hPa",
    f"T_anomaly_weak_SPV_{MAP_LEVEL}hPa",
    "°C"
)

plot_map(
    T_ssw,
    f"Аномалия температуры при ВСП, "
    f"{MAP_LEVEL} гПа",
    f"Temperature anomaly for SSW, "
    f"{MAP_LEVEL} hPa",
    f"T_anomaly_SSW_{MAP_LEVEL}hPa",
    "°C"
)


# ============================================================
# 12. Сохранение всех таблиц в Excel
# ============================================================

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    events_summary.to_excel(writer, sheet_name="Summary", index=False)
    ssw_df.to_excel(writer, sheet_name="SSW_events", index=False)
    ssw_decadal.to_excel(writer, sheet_name="SSW_by_decade", index=False)
    strong_df.to_excel(writer, sheet_name="Strong_SPV_months", index=False)
    weak_df.to_excel(writer, sheet_name="Weak_SPV_months", index=False)

print("Готово.")
print(f"Результаты сохранены в папку: {output_dir}")
print(f"Excel-файл: {excel_file}")
print(f"NetCDF композитов: {composite_nc}")
