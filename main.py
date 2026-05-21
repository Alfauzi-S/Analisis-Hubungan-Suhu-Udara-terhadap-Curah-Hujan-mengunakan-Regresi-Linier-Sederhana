import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# ===========================================
# 1. Baca data
# ===========================================
file_path = 'hourly_precip_single_pin_PRECTOTCORR_T2M_QV2M_TQV_PS_U10M_V10M_2001_2025_cleaned.csv'
df = pd.read_csv(file_path, parse_dates=['datetime_local'])

# Ambil kolom yang diperlukan
df = df[['datetime_local', 'T2M', 'precip_mm_hour']].dropna()

X = df['T2M']
Y = df['precip_mm_hour']

# ===========================================
# Hitung nilai sigma (jumlah) untuk data
# ===========================================
n = len(X)
sum_X = X.sum()
sum_Y = Y.sum()
sum_XY = (X * Y).sum()
sum_X2 = (X ** 2).sum()
sum_Y2 = (Y ** 2).sum()

print("\n" + "="*50)
print("PERHITUNGAN JUMLAH (Σ) UNTUK SELURUH DATA")
print("="*50)
print(f"Jumlah data (n)                 : {n}")
print(f"Σ X  (jumlah suhu)              : {sum_X:.2f}")
print(f"Σ Y  (jumlah curah hujan)       : {sum_Y:.2f}")
print(f"Σ XY (jumlah X*Y)               : {sum_XY:.2f}")
print(f"Σ X² (jumlah kuadrat suhu)      : {sum_X2:.2f}")
print(f"Σ Y² (jumlah kuadrat hujan)     : {sum_Y2:.2f}")

# ===========================================
# 2. Regresi Linier
# ===========================================
X_const = sm.add_constant(X)
model = sm.OLS(Y, X_const).fit()

# ===========================================
# 3. Cetak output rapi seperti Excel
# ===========================================

def print_section(title, width=70):
    print("\n" + "="*width)
    print(title.center(width))
    print("="*width)

print_section("SUMMARY OUTPUT")

# Regression Statistics
print("\nRegression Statistics")
print("-" * 50)
print(f"{'Multiple R':<20} : {np.sqrt(model.rsquared):>15.10f}")
print(f"{'R Square':<20} : {model.rsquared:>15.10f}")
print(f"{'Adjusted R Square':<20} : {model.rsquared_adj:>15.10f}")
print(f"{'Standard Error':<20} : {np.sqrt(model.mse_resid):>15.10f}")
print(f"{'Observations':<20} : {int(model.nobs):>15}")

# ANOVA
print("\nANOVA")
print("-" * 75)
ss_reg = model.ess
ss_res = model.ssr
ss_total = ss_reg + ss_res
df_reg = 1
df_res = int(model.nobs - 2)
df_total = df_reg + df_res
ms_reg = ss_reg / df_reg
ms_res = ss_res / df_res
f_val = ms_reg / ms_res
p_val = model.f_pvalue

print(f"{'':<12} {'df':>10} {'SS':>18} {'MS':>18} {'F':>15} {'Significance F':>20}")
print("-" * 95)
print(f"{'Regression':<12} {df_reg:>10} {ss_reg:>18.10f} {ms_reg:>18.10f} {f_val:>15.10f} {p_val:>20.10f}")
print(f"{'Residual':<12} {df_res:>10} {ss_res:>18.10f} {ms_res:>18.10f}")
print(f"{'Total':<12} {df_total:>10} {ss_total:>18.10f}")

# Coefficients
print("\nCoefficients")
print("-" * 95)
print(f"{'':<12} {'Coefficients':>16} {'Standard Error':>18} {'t Stat':>14} {'P-value':>15} {'Lower 95%':>15} {'Upper 95%':>15}")
print("-" * 110)
for var in ['const', 'T2M']:
    coef = model.params[var]
    se = model.bse[var]
    t = model.tvalues[var]
    p = model.pvalues[var]
    ci_low, ci_up = model.conf_int().loc[var]
    name = 'Intercept' if var == 'const' else 'T2M (Suhu)'
    print(f"{name:<12} {coef:>16.10f} {se:>18.10f} {t:>14.10f} {p:>15.10f} {ci_low:>15.10f} {ci_up:>15.10f}")

# ===========================================
# 4. Visualisasi (dengan sampling)
# ===========================================
sns.set_style("whitegrid")
fig = plt.figure(figsize=(16, 12))

# Scatter plot
ax1 = fig.add_subplot(2, 2, 1)
sample_size = min(10000, len(X))
idx_sample = np.random.choice(len(X), size=sample_size, replace=False)
X_sample = X.iloc[idx_sample]
Y_sample = Y.iloc[idx_sample]
ax1.scatter(X_sample, Y_sample, alpha=0.2, s=5, color='blue', label='Data (sampel)')
x_range = np.linspace(X.min(), X.max(), 100)
y_pred = model.params['const'] + model.params['T2M'] * x_range
ax1.plot(x_range, y_pred, color='red', linewidth=2, label='Garis Regresi')
pred = model.get_prediction(sm.add_constant(pd.DataFrame({'T2M': x_range})))
pred_summary = pred.conf_int(alpha=0.05)
ax1.fill_between(x_range, pred_summary[:,0], pred_summary[:,1], color='red', alpha=0.2, label='CI 95%')
ax1.set_xlabel('Suhu (°C)')
ax1.set_ylabel('Curah Hujan (mm/jam)')
ax1.set_title('Scatter Plot dengan Garis Regresi')
ax1.legend(loc='upper left')

# Histogram curah hujan (log scale)
ax2 = fig.add_subplot(2, 2, 2)
precip_pos = Y[Y > 0]
ax2.hist(precip_pos, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
ax2.set_yscale('log')
ax2.set_xlabel('Curah Hujan (mm/jam)')
ax2.set_ylabel('Frekuensi (log scale)')
ax2.set_title('Distribusi Curah Hujan (hujan >0)')

# Boxplot per kelas suhu
ax3 = fig.add_subplot(2, 2, 3)
bins = np.arange(20, 34, 2)
labels = [f'{b}-{b+2}' for b in bins[:-1]]
df['temp_cat'] = pd.cut(X, bins=bins, labels=labels)
df_pos = df[df['precip_mm_hour'] > 0].copy()
if len(df_pos) > 0:
    df_pos.boxplot(column='precip_mm_hour', by='temp_cat', ax=ax3)
    ax3.set_xlabel('Kelas Suhu (°C)')
    ax3.set_ylabel('Curah Hujan (mm/jam)')
    ax3.set_title('Boxplot Curah Hujan per Kelas Suhu')
    ax3.set_yscale('log')
    plt.suptitle('')
else:
    ax3.text(0.5, 0.5, 'Tidak ada data hujan >0', ha='center', va='center')
    ax3.set_title('Boxplot')

# Time series tahun 2024
ax4 = fig.add_subplot(2, 2, 4)
df_2024 = df[df['datetime_local'].dt.year == 2024]
if len(df_2024) > 0:
    ax4.plot(df_2024['datetime_local'], df_2024['precip_mm_hour'], alpha=0.5, linewidth=0.5, color='blue', label='Curah Hujan')
    ax4_twin = ax4.twinx()
    ax4_twin.plot(df_2024['datetime_local'], df_2024['T2M'], alpha=0.5, linewidth=0.5, color='red', label='Suhu')
    ax4.set_xlabel('Waktu (2024)')
    ax4.set_ylabel('Curah Hujan (mm/jam)', color='blue')
    ax4_twin.set_ylabel('Suhu (°C)', color='red')
    ax4.set_title('Time Series Curah Hujan dan Suhu (2024)')
    ax4.legend(loc='upper left')
    ax4_twin.legend(loc='upper right')
else:
    ax4.text(0.5, 0.5, 'Data tahun 2024 tidak tersedia', ha='center', va='center')
    ax4.set_title('Time Series')

plt.tight_layout()
plt.savefig('visualisasi_regresi.png', dpi=150)
plt.show()

# Residual plot
plt.figure(figsize=(10, 5))
residuals = model.resid
fitted = model.fittedvalues
plt.scatter(fitted, residuals, alpha=0.3, s=5)
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel('Nilai Prediksi Curah Hujan (mm/jam)')
plt.ylabel('Residual')
plt.title('Residual Plot')
plt.grid(True, alpha=0.3)
plt.savefig('residual_plot.png', dpi=150)
plt.show()

print("\nVisualisasi disimpan sebagai 'visualisasi_regresi.png' dan 'residual_plot.png'")