import os
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

# ============================================================
# 1. Пути
# ============================================================

input_file = r"E:\KL_Data\4_u10hPa\U60_10_1958_2023.nc"
output_dir = r"E:\KL_Data\4_u10hPa\results_U60_10"

os.makedirs(output_dir, exist_ok=True)

excel_file = os.path.join(output_dir, "U60_10_all_results.xlsx")

# ============================================================
# 2. Загрузка данных
# ============================================================

ds = xr.open_dataset(input_file, engine="netcdf4")

u = ds["U60_10"]

if "pressure_level" in u.dims:
    u = u.squeeze("pressure_level", drop=True)

if "valid_time" in u.dims:
    u = u.rename({"valid_time": "time"})

u["time"] = pd.to_datetime(u["time"].values)

u_series = u.to_series()
u_series.name = "U60_10"

# ============================================================
# 3. Расчёты
# ============================================================

u_rolling_12 = u_series.rolling(window=12, center=True, min_periods=6).mean()
u_annual = u_series.resample("YE").mean()
u_annual.index = u_annual.index.year

u_mean = u_series.mean()
u_std = u_series.std()

# ============================================================
# 4. Подготовка Excel (все данные)
# ============================================================

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:

    # --- Месячные данные ---
    df_monthly = pd.DataFrame({
        "time": u_series.index,
        "U60_10": u_series.values,
        "U60_10_rolling_12m": u_rolling_12.values
    })
    df_monthly.to_excel(writer, sheet_name="Monthly_data", index=False)

    # --- Годовые ---
    df_annual = pd.DataFrame({
        "year": u_annual.index,
        "U60_10_annual_mean": u_annual.values
    })
    df_annual.to_excel(writer, sheet_name="Annual_mean", index=False)

    # --- Данные для гистограммы ---
    df_hist = pd.DataFrame({
        "U60_10": u_series.dropna().values
    })
    df_hist.to_excel(writer, sheet_name="Histogram_data", index=False)

# ============================================================
# 5. Функция сохранения графиков
# ============================================================

def save_figure(base_name):
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{base_name}.svg"))
    plt.close()

# ============================================================
# 6. Месячный график — EN
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(u_series.index, u_series.values, linewidth=0.8, label="Monthly U60_10")
plt.plot(u_rolling_12.index, u_rolling_12.values, linewidth=2.0, label="12-month running mean")

plt.axhline(0, linestyle="--", linewidth=1.0, label="Zero wind line")
plt.axhline(u_mean, linestyle=":", linewidth=1.5, label=f"Mean = {u_mean:.2f} m/s")

plt.title("Temporal variability of the stratospheric polar vortex intensity")
plt.xlabel("Year")
plt.ylabel("U60_10, m s$^{-1}$")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)

save_figure("U60_10_monthly_EN")

# ============================================================
# 7. Месячный график — RU
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(u_series.index, u_series.values, linewidth=0.8, label="Месячные значения")
plt.plot(u_rolling_12.index, u_rolling_12.values, linewidth=2.0, label="Скользящее среднее (12 мес)")

plt.axhline(0, linestyle="--", linewidth=1.0, label="Нулевая линия")
plt.axhline(u_mean, linestyle=":", linewidth=1.5, label=f"Среднее = {u_mean:.2f} м/с")

plt.title("Временная изменчивость полярного вихря")
plt.xlabel("Год")
plt.ylabel("U60_10, м/с")
plt.legend()
plt.grid(True, linewidth=0.4, alpha=0.5)

save_figure("U60_10_monthly_RU")

# ============================================================
# 8. Годовой график — EN
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(u_annual.index, u_annual.values, marker="o")

plt.axhline(0, linestyle="--")
plt.axhline(u_mean, linestyle=":")

plt.title("Annual mean U60_10")
plt.xlabel("Year")
plt.ylabel("U60_10, m s$^{-1}$")
plt.grid(True)

save_figure("U60_10_annual_EN")

# ============================================================
# 9. Годовой график — RU
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(u_annual.index, u_annual.values, marker="o")

plt.axhline(0, linestyle="--", label="Нулевая линия")
plt.axhline(u_mean, linestyle=":", label=f"Среднее = {u_mean:.2f}")

plt.title("Годовые значения U60_10")
plt.xlabel("Год")
plt.ylabel("U60_10, м/с")
plt.legend()
plt.grid(True)

save_figure("U60_10_annual_RU")

# ============================================================
# 10. Гистограмма — EN
# ============================================================

plt.figure(figsize=(8, 6))

plt.hist(u_series.dropna().values, bins=40)

plt.axvline(u_mean, linestyle="--", label="Mean")
plt.axvline(0, linestyle=":", label="Zero")

plt.title("Distribution of U60_10")
plt.xlabel("U60_10")
plt.ylabel("Frequency")
plt.legend()

save_figure("U60_10_hist_EN")

# ============================================================
# 11. Гистограмма — RU
# ============================================================

plt.figure(figsize=(8, 6))

plt.hist(u_series.dropna().values, bins=40)

plt.axvline(u_mean, linestyle="--", label="Среднее")
plt.axvline(0, linestyle=":", label="Ноль")

plt.title("Распределение U60_10")
plt.xlabel("U60_10")
plt.ylabel("Частота")
plt.legend()

save_figure("U60_10_hist_RU")

print("Готово.")
print(f"Excel файл: {excel_file}")