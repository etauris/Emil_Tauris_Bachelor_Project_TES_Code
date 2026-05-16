import numpy as np
import math
import pandas as pd
import time as timer
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Slider
from matplotlib.patches import FancyBboxPatch
import matplotlib.dates as mdates
from scipy.interpolate import interp1d

Energinet_data = r"C:\Users\etaur\OneDrive - Danmarks Tekniske Universitet\Dokumenter\P&K\Bachelor\Code\Elspotprices.csv"
df = pd.read_csv(Energinet_data, sep=';', decimal=',')

E_prices = df["SpotPriceDKK"].astype(float).tolist()
n_steps = len(E_prices)

sph = 60 * 60  # hours to seconds conversion factor
dt = 1.0       # [hours] --> 60 min
dts = dt * sph


# -----------------------------
# Design Input conditions
# -----------------------------
EP_max =  5.714e6        # [W] electric heater
f = 1.5                   # Reactor scaling factor
B_max = 300.00e3        # MeOH buffer mass capacity [kg]
V_tank_h = 493.88      # [m^3] Volume of the hot tank
life_yr = 25


# -----------------------------
# SENSITIVITY SETTINGS
# -----------------------------
# If True, reactor scaling and MeOH buffer are assumed to be part of both
# the base case and TES case. They are therefore not treated as TES-only CAPEX.
flexible_basecase_reactor = True

# If True, annual OPEX is escalated each year by inflation_rate.
inflation_adjusted_opex = True
inflation_rate = 0.02  # 2% yearly OPEX escalation


def calculate_lifetime_opex(annual_opex, life_yr, inflation_adjusted=False, inflation_rate=0.0):
    """
    Calculates lifetime OPEX.

    Main case:
        lifetime OPEX = annual OPEX * lifetime

    Inflation-adjusted case:
        annual OPEX increases every year by inflation_rate
    """
    if not inflation_adjusted or inflation_rate == 0.0:
        return annual_opex * life_yr

    return annual_opex * (((1 + inflation_rate) ** life_yr - 1) / inflation_rate)


# -----------------------------
# Physics
# -----------------------------

# Mass flows:
Pure_Me_mf = 6142.23 / 3600       # Chemical Grade Methanol distilled [kg/s]
Di_Me_mf = 9688.8 / 3600          # Raw Methanol processed by distillation [kg/s]
Re_Me_mf = Di_Me_mf * f           # Maximum raw Methanol mass flow from Reactor [kg/s]

# Steam mass flows [kg/s]
FG_steam = (532.3 * f + 143.1226) / sph
FG_steam0 = (532.3 + 143.1226) / sph

Re_steam = (4350.3 / sph) * f + FG_steam
Re_steam0 = (4350.3 / sph) + FG_steam0

Di_steam = 7424.2 / sph

# Energy
step = 0.4  # rate the reactor can change every hour

# T = 180 C
hfg_180 = 2014e3  # latent enthalpy from EES library [J/kg]
Q_Di = Di_steam * hfg_180  # Distillation steam duty [W]

# T = 247 C
hfg_247 = 1731e3  # latent enthalpy from EES library [J/kg]
Q_Re = Re_steam * hfg_247
Q_Re0 = Re_steam0 * hfg_247

# HTF: Therminol 66
htf_rho_h = 775        # kg/m3 at 340 C
htf_cp_h = 2.73e3      # J/(kg K) at 340 C
htf_rho_c = 892        # kg/m3 at 190 C
htf_cp_c = 2.16e3      # J/(kg K) at 190 C

htf_cp_avg = (htf_cp_c + htf_cp_h) / 2
vol_heat_cap = htf_cp_avg * htf_rho_h  # Volumetric heat capacity [J/(m^3 K)]

dT = 340 - 190
E_TES_max = V_tank_h * vol_heat_cap * dT  # [J]


# -----------------------------
# Electrolyzer
# -----------------------------
load = [
    0.09779966, 0.119017634, 0.1405943, 0.16250595, 0.184734857, 0.207267264,
    0.230092176, 0.253200611, 0.276585088, 0.30023928, 0.324157767, 0.348335854,
    0.372769433, 0.39745488, 0.422388976, 0.44756884, 0.472991879, 0.498655749,
    0.524558319, 0.550697641, 0.577071933, 0.603679553, 0.630518987, 0.657588833,
    0.684887788, 0.712414639, 0.740168257, 0.768147582, 0.796351622, 0.824779445,
    0.853430175, 0.882302983, 0.91139709, 0.940711755, 0.97024628, 1.0
]

eta = [
    0.447328054, 0.480596789, 0.506721544, 0.527523448, 0.544268074, 0.55785959,
    0.568959552, 0.578062138, 0.585543253, 0.591693441, 0.596740482, 0.600865228,
    0.604212908, 0.606901356, 0.609027063, 0.610669721, 0.611895654, 0.612760453,
    0.61331102, 0.61358716, 0.613622845, 0.61344722, 0.613085403, 0.612559142,
    0.611887344, 0.611086509, 0.610171088, 0.609153784, 0.608045791, 0.606857012,
    0.605596224, 0.604271232, 0.602888991, 0.601455714, 0.599976961, 0.598457723
]

load_points = np.array(load)
eta_points = np.array(eta)

eta_func = interp1d(load_points, eta_points, kind='linear', fill_value="extrapolate")

LHV_h2 = 33.33  # [kWh/kg]
H2_mf_nom = 1168.7 * f  # [kg/h]
B_h2_max = H2_mf_nom * 9.0  # Hours of H2 buffer

eta_nom = eta[-1]
P_nom = 1.5 * H2_mf_nom * LHV_h2 / eta_nom  # [kW]


# -----------------------------
# Price logic
# -----------------------------
f_charge = (Q_Di - Q_Re0) / EP_max
h_charge = f_charge * 24
TES_cap = E_TES_max / (Q_Di * sph)


# -----------------------------
# CAPEX Calculations
# -----------------------------
EUR_to_DKK = 7.47
USD_to_DKK = 6.3806

CEPCI_now = 800.0
CEPCI_2004 = 444.2
CEPCI_2009 = 521.9

# --- Base Case ---
# Electric heater
C0_eh = 200e3  # EURO / MW installed
C0_EH_EUR = C0_eh * 2
C0_EH = C0_EH_EUR * EUR_to_DKK

# Reactor
C0_RE = 7.47*2502000*(9.7*0.63/4.8)**0.8
C0 = C0_EH + C0_RE

# --- Base Case OPEX ---
Q_EH = (Q_Di - Q_Re0) / 1e6  # [MW]
OPEX_y = 0.0

for n in range(n_steps):
    current_price = E_prices[n]
    cost_h = current_price * Q_EH
    OPEX_y += cost_h

avg_cost = (OPEX_y / Q_EH) / n_steps

# --- TES Case ---
# Tanks
C_0 = 7932160 * EUR_to_DKK * (CEPCI_now / CEPCI_2004)
V_tank_0 = 30844
e_t = 0.85

C_t = (
    C_0 * (V_tank_h / V_tank_0) ** e_t
    + C_0 * (((htf_rho_h / htf_rho_c) * V_tank_h) / V_tank_0) ** e_t
)

# Therminol 66 (HTF)
usd_to_eur = 0.86
EUR_p_kg = 6.72 * usd_to_eur

m_htf = htf_rho_h * V_tank_h
C_htf = m_htf * EUR_p_kg * EUR_to_DKK

# Electric heater
C_eh = (EP_max / 1e6) * C0_eh * EUR_to_DKK

# Heat exchanger CAPEX
# SAM reference: Power Plant - Solar Steam Generator Equipment
C_HX_ref = 5.946e6          # [USD_2009]
P_gross_ref = 110.0e6       # [MW_e]
eta_rankine = 0.38
e_HX = 0.8

Q_HX_ref = P_gross_ref / eta_rankine
C_HX_2009_USD = C_HX_ref * (Q_Di / Q_HX_ref) ** e_HX
C_HX_main = C_HX_2009_USD * (CEPCI_now / CEPCI_2009) * USD_to_DKK
C_HX = C_HX_main

# Scaled Reactor
e_Re = 0.7
C_Re = C0_RE * f ** e_Re

# Methanol buffer
rho = 880  # density for 63%Me crude Me [kg/m^3]
V = B_max / rho
C_MEB_EUR = 800 * V ** 0.98
C_MEB = C_MEB_EUR * EUR_to_DKK

# Final CAPEX
CAPEX = C_t + C_htf + C_eh + C_HX + C_Re + C_MEB


# -----------------------------
# Initializing of system conditions and KPIs
# -----------------------------
B = 0.3       # MeOH buffer
B_h2 = 0.3    # H2 buffer

load_f = 0.0  # Electrolyzer load
Pel = 0.0     # Electric heater load

Me_Re = 0.5
MeRe = Di_Me_mf * 0.5

SOC = 0.3
Pacc = False

cost = 0.0
Pel_use = 0.0

TES_SOC = np.empty(n_steps)
Me_B = np.empty(n_steps)
H2_B = np.empty(n_steps)
Re = np.empty(n_steps)
Ell = np.empty(n_steps)
Pel_l = np.empty(n_steps)
Price_acc = np.empty(n_steps, dtype=bool)
tot_cost = np.empty(n_steps)
tot_Pel_use = np.empty(n_steps)
time = np.empty(n_steps + 1)
time[0] = 0.0

# --------- Energy split KPI accumulators (thermal) ----------
E_Di_total_MWh = 0.0
E_Di_from_Re_MWh = 0.0
E_Di_from_El_MWh = 0.0
E_Di_from_TES_MWh = 0.0

E_surplus_to_TES_MWh = 0.0

start = timer.perf_counter()

for n in range(n_steps):

    current_price = E_prices[n]

    # Daily price threshold decider
    if n % 24 == 0:
        next_day_prices = E_prices[n:min(n + 24, n_steps)]
        next_day_prices_sorted = sorted(next_day_prices)

        h_corrected = math.ceil(h_charge - SOC * E_TES_max / (EP_max * sph) - 1)
        h_corrected = max(0, h_corrected)
        h_corrected = min(len(next_day_prices_sorted) - 1, h_corrected)

        P_low = next_day_prices_sorted[h_corrected]

        margin = 0.25 * (max(next_day_prices_sorted) - min(next_day_prices_sorted))
        P_high = P_low + margin

        if P_low > 700 and (SOC - 0.1) * TES_cap > 24:
            P_low, P_high = 0.0, 1.0

    if current_price >= P_high:
        Pacc = False
    elif current_price <= P_low:
        Pacc = True

    # Electrolyzer logic
    if B_h2 >= 0.95:
        load_f = 0.0
    elif B_h2 <= 0.9:
        if current_price <= P_low or B_h2 <= 0.15:
            load_f = 1.0
        elif B_h2 >= 0.3:
            if current_price >= P_high:
                load_f = 0.0
            else:
                denom = max(P_high - P_low, 1e-9)
                load_f = 1.0 - (current_price - P_low) / denom
        else:
            load_f = load_f
    else:
        load_f = load_f

    load_f = max(0.0, min(1.0, load_f))

    if load_f > 0.0:
        eta_load = float(eta_func(load_f))
    else:
        eta_load = 0.0

    P_elect = load_f * P_nom
    h2_mf = P_elect * eta_load / LHV_h2

    # Reactor logic
    if B >= 0.9:
        MeRe = Di_Me_mf * 0.5
    elif (B_h2 >= 0.9 and B < 0.8) or B <= 0.2:
        MeRe = Re_Me_mf
    elif SOC <= 0.15 and B < 0.8 and B_h2 >= 0.3:
        MeRe = Re_Me_mf
    else:
        if (B_h2 - B) > 0.45:
            MeRe = Re_Me_mf
        elif (B - B_h2) > 0.45:
            MeRe = Di_Me_mf * 0.5
        elif abs(B - B_h2) <= 0.2 and B >= 0.35:
            if Pacc:
                MeRe = Di_Me_mf
            else:
                MeRe = Di_Me_mf * 0.5

    Me_Re_De = MeRe / Re_Me_mf

    # Making sure the reactor does not produce too much steam when TES is full.
    if SOC > 0.95 and Q_Re > 0 and Me_Re_De > (Q_Di / Q_Re):
        Me_Re_De = Q_Di / Q_Re

    # Reactor simple thermal inertia
    if abs(Me_Re - Me_Re_De) > step:
        if Me_Re > Me_Re_De:
            Me_Re = Me_Re - step
        else:
            Me_Re = Me_Re + step
    else:
        Me_Re = Me_Re_De

    Q_Re_d = Q_Re * Me_Re
    B_mf_Re = Re_Me_mf * Me_Re

    # Electric heater
    if Pacc and SOC <= 0.95:
        Pel = 1.0
    elif (not Pacc) and SOC > 0.1:
        Pel = 0.0
    elif (not Pacc) and SOC <= 0.1 and Me_Re < (Q_Di / Q_Re):
        Pel = (Q_Di / EP_max) - (Q_Re_d / EP_max)
    elif Pacc and SOC > 0.95 and Me_Re < (Q_Di / Q_Re):
        Pel = (Q_Di / EP_max) - (Q_Re_d / EP_max)

    Pel = max(0.0, min(1.0, Pel))
    Q_Pel = EP_max * Pel

    # --------- Energy split per timestep (thermal) ----------
    Q_to_Di_from_Re = min(Q_Re_d, Q_Di)
    Q_remaining = max(0.0, Q_Di - Q_to_Di_from_Re)

    Q_to_Di_from_El = min(Q_Pel, Q_remaining)
    Q_remaining -= Q_to_Di_from_El

    Q_to_Di_from_TES = max(0.0, Q_remaining)

    # In the alternative model, excess reactor heat is not counted as TES charging.
    Q_surplus_to_TES = max(0.0, Q_Pel - max(0.0, Q_Di - Q_Re_d))

    E_Di_total_MWh += (Q_Di / 1e6) * dt
    E_Di_from_Re_MWh += (Q_to_Di_from_Re / 1e6) * dt
    E_Di_from_El_MWh += (Q_to_Di_from_El / 1e6) * dt
    E_Di_from_TES_MWh += (Q_to_Di_from_TES / 1e6) * dt
    E_surplus_to_TES_MWh += (Q_surplus_to_TES / 1e6) * dt

    # Infeasible operation warning when TES is empty
    if SOC <= 0.1 and (Q_Re_d + Q_Pel) < Q_Di-1: # 1 W of tolerance
        print("Warning: Distillation duty not met at day", round(n/24,2),round(Q_Re_d + Q_Pel,0),round(Q_Di,0))

    # Update states
    SOC += ((Q_Pel - max(0.0, (Q_Di - Q_Re_d))) * dts) / E_TES_max
    B += ((B_mf_Re - Di_Me_mf) * dts) / B_max
    B_h2 += ((h2_mf - Me_Re * H2_mf_nom) * dt) / B_h2_max

    SOC = max(0.0, min(1.0, SOC))
    B = max(0.0, min(1.0, B))
    B_h2 = max(0.0, min(1.0, B_h2))

    cost += (Q_Pel / 1e6) * dt * current_price
    Pel_use += (Q_Pel / 1e6) * dt

    # Update lists
    TES_SOC[n] = SOC
    Me_B[n] = B
    H2_B[n] = B_h2
    Re[n] = Me_Re
    Ell[n] = load_f
    Pel_l[n] = Pel
    Price_acc[n] = Pacc
    tot_cost[n] = cost
    tot_Pel_use[n] = Pel_use
    time[n + 1] = (n + 1) * dt

end = timer.perf_counter()
print(f"Section runtime: {end - start:.6f} s")


# --------- Energy split summary ----------
eps = 1e-12

frac_Re = E_Di_from_Re_MWh / max(E_Di_total_MWh, eps)
frac_El = E_Di_from_El_MWh / max(E_Di_total_MWh, eps)
frac_TES = E_Di_from_TES_MWh / max(E_Di_total_MWh, eps)


# --------- KPI calculations ----------
total_cost_dkk = tot_cost[-1]
total_el_MWh = tot_Pel_use[-1]

# --------- Economic KPIs: Base case vs TES ----------
sim_hours = time[-1]
annual_factor = 8760 / sim_hours

base_opex_annual = OPEX_y * annual_factor
tes_opex_annual = total_cost_dkk * annual_factor

# Lifetime OPEX.
# In the main case, this is simply annual OPEX multiplied by lifetime.
# In the inflation sensitivity case, annual OPEX increases every year.
base_opex_life = calculate_lifetime_opex(
    base_opex_annual,
    life_yr,
    inflation_adjusted=inflation_adjusted_opex,
    inflation_rate=inflation_rate
)

tes_opex_life = calculate_lifetime_opex(
    tes_opex_annual,
    life_yr,
    inflation_adjusted=inflation_adjusted_opex,
    inflation_rate=inflation_rate
)

# CAPEX allocation.
# Main case:
#   Base case includes nominal reactor and nominal base heater.
#   TES case includes tank, HTF, heater, HX, reactor scaling and MeOH buffer.
#
# Flexible base case sensitivity:
#   Reactor scaling and MeOH buffer are assumed equal in both the base case and TES case.
#   They are therefore included in both CAPEX values and are not treated as TES-only CAPEX.
tes_specific_capex = C_t + C_htf + C_eh + C_HX
common_flex_capex = C_Re + C_MEB

if flexible_basecase_reactor:
    base_capex = C0_EH + common_flex_capex
    tes_capex = tes_specific_capex + common_flex_capex
else:
    base_capex = C0
    tes_capex = CAPEX

base_totex_life = base_capex + base_opex_life
tes_totex_life = tes_capex + tes_opex_life

totex_saving_life = base_totex_life - tes_totex_life


# --------- Methanol production ----------
sim_time_s = n_steps * dts
Me_total_tonnes = (Pure_Me_mf * sim_time_s) / 1000
Me_annual_tonnes = Me_total_tonnes * annual_factor
cost_per_tonne = total_cost_dkk / max(Me_total_tonnes, 1e-12)


# --------- Annualized CAPEX / LCOMeOH ----------
# Electrolyser CAPEX/OPEX explicitly excluded from this economic scope.
discount_rate = 0.08
crf = discount_rate * (1 + discount_rate) ** life_yr / ((1 + discount_rate) ** life_yr - 1)

base_capex_annualized = base_capex * crf
tes_capex_annualized = tes_capex * crf

# If inflation-adjusted OPEX is used, an equivalent average annual OPEX
# is used in the LCOMeOH calculation.
if inflation_adjusted_opex:
    base_opex_equiv_annual = base_opex_life / life_yr
    tes_opex_equiv_annual = tes_opex_life / life_yr
else:
    base_opex_equiv_annual = base_opex_annual
    tes_opex_equiv_annual = tes_opex_annual

base_total_annualized = base_capex_annualized + base_opex_equiv_annual
tes_total_annualized = tes_capex_annualized + tes_opex_equiv_annual

base_lcomeoh = base_total_annualized / max(Me_annual_tonnes, 1e-12)
tes_lcomeoh = tes_total_annualized / max(Me_annual_tonnes, 1e-12)

lcomeoh_saving = base_lcomeoh - tes_lcomeoh


# --------- Datetime axis ----------
axis_year = 2023 if abs(sim_hours - 8784) < 1 else 2024

t_plot = pd.date_range(
    start=f"{axis_year}-01-01 00:00",
    periods=n_steps,
    freq=pd.Timedelta(hours=dt)
)


# --------- Global style ----------
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 18,
    "axes.labelsize": 13,
    "legend.fontsize": 11
})


# --------- Figure layout ----------
fig = plt.figure(figsize=(16, 9), facecolor="#f4f5f7")

gs = GridSpec(
    2, 14, figure=fig,
    height_ratios=[3.5, 2.4],
    hspace=0.34, wspace=0.42
)

ax_main = fig.add_subplot(gs[0, :])
ax_design = fig.add_subplot(gs[1, 0:6])
ax_cost = fig.add_subplot(gs[1, 6:10])
ax_econ = fig.add_subplot(gs[1, 10:14])

fig.subplots_adjust(left=0.045, right=0.985, top=0.93, bottom=0.16)


# --------- Main plot background shading ----------
for i in range(n_steps - 1):
    shade_color = "#2e7d32" if Price_acc[i] else "#c62828"
    ax_main.axvspan(t_plot[i], t_plot[i + 1], color=shade_color, alpha=0.13, lw=0)


# --------- Main plot ----------
ax_main.plot(t_plot, TES_SOC, label="TES SOC", lw=1.3)
ax_main.plot(t_plot, Me_B, label="Me buffer", lw=1.0)
ax_main.plot(t_plot, H2_B, label="H2 buffer", lw=1.0)
ax_main.plot(t_plot, Re, label="Reactor", lw=1.0)
ax_main.plot(t_plot, Pel_l, label="El. heater", lw=1.3)

ax_main.set_ylim(-0.02, 1.02)
ax_main.set_ylabel("Fraction [-]")
ax_main.set_xlabel("Time")
ax_main.set_title("System state (background = Price acceptable)")
ax_main.set_facecolor("white")
ax_main.grid(True, axis="y", alpha=0.22)
ax_main.grid(False, axis="x")
ax_main.spines["top"].set_visible(False)
ax_main.spines["right"].set_visible(False)

locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
formatter = mdates.ConciseDateFormatter(locator)

ax_main.xaxis.set_major_locator(locator)
ax_main.xaxis.set_major_formatter(formatter)

ax_main.legend(
    loc="upper right",
    ncol=1,
    frameon=True,
    facecolor="white",
    edgecolor="#d9d9d9",
    framealpha=0.95
)


# --------- Card helpers ----------
def make_card(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.00, 0.00), 1.00, 1.00,
        transform=ax.transAxes,
        boxstyle="round,pad=0.018,rounding_size=0.03",
        facecolor="white",
        edgecolor="#d7dce1",
        linewidth=1.2
    )
    ax.add_patch(card)

    ax.text(
        0.05, 0.93, title,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=15, fontweight="bold", color="#111111"
    )

    ax.plot(
        [0.05, 0.95], [0.84, 0.84],
        transform=ax.transAxes,
        color="#e5e7eb", lw=1
    )


def add_lines(ax, lines, x=0.06, y0=0.79, dy=0.11, fontsize=11.5, weight="normal", color="#222222"):
    for i, line in enumerate(lines):
        ax.text(
            x, y0 - i * dy, line,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=fontsize, fontweight=weight, color=color
        )


def money_mdkk(x):
    return f"{x / 1e6:,.1f}"


# --------- Design card ----------
make_card(ax_design, "Design inputs                 CAPEX")

design_lines_left = [
    f"HTF: Therminol 66",
    f"Tank volume (hot): {V_tank_h:.0f} m³",
    f"Methanol buffer: {B_max / 1000:.0f} t",
    f"Heater max: {EP_max / 1e6:.1f} MW",
    f"Reactor factor: {f:.2f}",
    f"TES ΔT: {dT:.0f} K",
]

design_lines_right = [
    f"HTF: {money_mdkk(C_htf)} MDKK",
    f"Tanks: {money_mdkk(C_t)} MDKK",
    f"MeOH buffer: {money_mdkk(C_MEB)} MDKK",
    f"Heater: {money_mdkk(C_eh)} MDKK",
    f"Reactor: {money_mdkk(C_Re)} MDKK",
    f"HXs: {money_mdkk(C_HX)} MDKK",
]

add_lines(ax_design, design_lines_left, x=0.06, y0=0.79, dy=0.115, fontsize=11.0)
add_lines(ax_design, design_lines_right, x=0.57, y0=0.79, dy=0.115, fontsize=10.8)


# --------- Electricity KPI card ----------
make_card(ax_cost, "Electricity KPIs (2024)")

cost_lines = [
    f"Total cost: {total_cost_dkk / 1e6:.2f} MDKK",
    f"Elec. used: {total_el_MWh:,.0f} MWh",
    f"Avg. price paid: {total_cost_dkk / max(total_el_MWh, 1e-9):,.0f} DKK/MWh",
    f"Cost / tonne Me: {cost_per_tonne:,.0f} DKK/t",
]

add_lines(ax_cost, cost_lines, fontsize=11.4, dy=0.14)


# --------- Economics card ----------
make_card(ax_econ, "Economics: Base vs TES")

x_label = 0.08
x_base = 0.62
x_tes = 0.84

ax_econ.text(
    x_base, 0.76, "Base",
    transform=ax_econ.transAxes,
    ha="center", va="center",
    fontsize=12, fontweight="bold"
)

ax_econ.text(
    x_tes, 0.76, "TES",
    transform=ax_econ.transAxes,
    ha="center", va="center",
    fontsize=12, fontweight="bold"
)

for y in [0.80, 0.70, 0.60, 0.50, 0.40, 0.30]:
    ax_econ.plot(
        [0.06, 0.92], [y, y],
        transform=ax_econ.transAxes,
        color="#e5e7eb", lw=1
    )

for x in [0.50, 0.72]:
    ax_econ.plot(
        [x, x], [0.30, 0.80],
        transform=ax_econ.transAxes,
        color="#eef0f3", lw=1
    )

econ_rows = [
    ("CAPEX",        money_mdkk(base_capex),            money_mdkk(tes_capex)),
    ("CAPEX ann.",   money_mdkk(base_capex_annualized), money_mdkk(tes_capex_annualized)),
    ("OPEX ann.",    money_mdkk(base_opex_equiv_annual), money_mdkk(tes_opex_equiv_annual)),
    ("TOTEX",        money_mdkk(base_totex_life),       money_mdkk(tes_totex_life)),
    ("LCOMeOH",      f"{base_lcomeoh:,.0f}",            f"{tes_lcomeoh:,.0f}"),
]

econ_y = [0.66, 0.56, 0.46, 0.36, 0.26]

for (label, base_v, tes_v), y in zip(econ_rows, econ_y):
    ax_econ.text(
        x_label, y, label,
        transform=ax_econ.transAxes,
        ha="left", va="center",
        fontsize=11.2, color="#222222"
    )

    ax_econ.text(
        x_base, y, base_v,
        transform=ax_econ.transAxes,
        ha="center", va="center",
        fontsize=11.2, color="#222222"
    )

    ax_econ.text(
        x_tes, y, tes_v,
        transform=ax_econ.transAxes,
        ha="center", va="center",
        fontsize=11.2, color="#222222"
    )

delta_color_totex = "#1a7f37" if totex_saving_life > 0 else "#b42318"
delta_color_lco = "#1a7f37" if lcomeoh_saving > 0 else "#b42318"

ax_econ.text(
    0.08, 0.14,
    f"ΔTOTEX ({life_yr}y): {totex_saving_life / 1e6:+.1f} MDKK",
    transform=ax_econ.transAxes,
    ha="left", va="center",
    fontsize=11.8, fontweight="bold",
    color=delta_color_totex
)

ax_econ.text(
    0.08, 0.05,
    f"ΔLCOMeOH: {lcomeoh_saving:+,.0f} DKK/t",
    transform=ax_econ.transAxes,
    ha="left", va="center",
    fontsize=11.8, fontweight="bold",
    color=delta_color_lco
)


# --------- Optional sensitivity annotation ----------
sensitivity_lines = []

if flexible_basecase_reactor:
    sensitivity_lines.append("Flexible base reactor")

if inflation_adjusted_opex:
    sensitivity_lines.append(f"OPEX escalation: {inflation_rate * 100:.1f}%/y")

if sensitivity_lines:
    fig.text(
        0.045, 0.965,
        "Sensitivity: " + " | ".join(sensitivity_lines),
        ha="left", va="center",
        fontsize=11.5,
        color="#333333"
    )


# --------- Slider setup ----------
window_hours = 24 * 7
window_td = pd.Timedelta(hours=window_hours)

xmax_hours = (t_plot[-1] - t_plot[0]) / pd.Timedelta(hours=1)
ax_main.set_xlim(t_plot[0], min(t_plot[0] + window_td, t_plot[-1]))

slider_ax = fig.add_axes([0.12, 0.055, 0.76, 0.03], facecolor="#f4f5f7")

x_slider = Slider(
    ax=slider_ax,
    label="Start [h]",
    valmin=0,
    valmax=max(0, xmax_hours - window_hours),
    valinit=0,
    valstep=dt
)


def update(val):
    x0 = t_plot[0] + pd.Timedelta(hours=x_slider.val)
    x1 = min(x0 + window_td, t_plot[-1])
    ax_main.set_xlim(x0, x1)
    fig.canvas.draw_idle()


x_slider.on_changed(update)

plt.show()