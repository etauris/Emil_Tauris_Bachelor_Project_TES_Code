import numpy as np
import math
import pandas as pd
import time as timer
import os
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from matplotlib.colors import TwoSlopeNorm
from concurrent.futures import ProcessPoolExecutor

# ============================================================
# INPUT DATA
# ============================================================

Energinet_data = r"C:\Users\etaur\OneDrive - Danmarks Tekniske Universitet\Dokumenter\P&K\Bachelor\Code\Elspotprices.csv"
df = pd.read_csv(Energinet_data, sep=';', decimal=',')

E_prices = df["SpotPriceDKK"].astype(float).tolist()
n_steps = len(E_prices)

sph = 60 * 60
dt = 1.0
dts = dt * sph

N_WORKERS = 8



# ============================================================
# USER SETTINGS
# ============================================================

# Options:
# "opex"    -> annual TES OPEX [DKK/y]
# "totex"   -> TES lifetime TOTEX [DKK]
# "lcomeoh" -> TES levelized cost of methanol [DKK/t]
OBJECTIVE_MODE = "lcomeoh"

life_yr = 25

# Flexible base case is always used in this grid-search script.
flexible_basecase_reactor = True

# Optional OPEX inflation sensitivity
inflation_adjusted_opex = True
inflation_rate = 0.02

# Fixed reactor and MeOH buffer values
FIXED_f = 1.25
FIXED_B_max = FIXED_f * 200e3  # [kg]

# Grid-search bounds
V_tank_min = 200.0
V_tank_max = 1800.0

EP_min = 2.5e6
EP_max = 8.5e6

# Grid resolution
# Total model evaluations = GRID_N_V * GRID_N_EP
GRID_N_V = 100
GRID_N_EP = 100


# Side-by-side comparison settings
PLOT_SIDE_BY_SIDE = True
SHOW_PENALTY_OVERLAY = False

CASE_DEFINITIONS = [
    {
        "name": "Standard non-heat-integrated",
        "tag": "standard",
        "flexible_basecase_reactor": False,
        "inflation_adjusted_opex": False,
        "inflation_rate": 0.00,
    },
    {
        "name": "Flexible base + inflation",
        "tag": "flexbase_infl2pct",
        "flexible_basecase_reactor": True,
        "inflation_adjusted_opex": True,
        "inflation_rate": 0.02,
    },
]


# Plot/save settings
SAVE_RESULTS = True
SAVE_FIGURE = True




# ============================================================
# PENALTY SETTINGS
# ============================================================

VIOLATION_TOL = 1e-3
HEAT_BALANCE_TOL_W = 1.0

PENALTY_UNSERVED = 1e7
PENALTY_STATE = 1e7
PENALTY_H2 = 1e3


def calculate_lifetime_opex(annual_opex, life_yr, inflation_adjusted=False, inflation_rate=0.0):
    if not inflation_adjusted or inflation_rate == 0.0:
        return annual_opex * life_yr

    return annual_opex * (((1 + inflation_rate) ** life_yr - 1) / inflation_rate)


def violation_amount(x, tol=VIOLATION_TOL):
    """
    Returns the magnitude by which a normalized state variable is outside [0, 1].
    Small overshoots within the tolerance are ignored.
    """
    return max(0.0, -x - tol) + max(0.0, x - 1.0 - tol)


# ============================================================
# VARIABLE-INDEPENDENT PHYSICS
# ============================================================

Pure_Me_mf = 6142.23 / 3600
Di_Me_mf = 9688.8 / 3600

FG_steam0 = (532.3 + 143.1226) / sph
Re_steam0 = (4350.3 / sph) + FG_steam0
Di_steam = 7424.2 / sph

step = 0.4

hfg_180 = 2014e3
Q_Di = Di_steam * hfg_180

hfg_247 = 1731e3
Q_Re0 = Re_steam0 * hfg_247

# HTF: Therminol 66
htf_rho_h = 775
htf_cp_h = 2.73e3
htf_rho_c = 892
htf_cp_c = 2.16e3

htf_cp_avg = (htf_cp_c + htf_cp_h) / 2
vol_heat_cap = htf_cp_avg * htf_rho_h

dT = 340 - 190


# ============================================================
# ELECTROLYZER
# ============================================================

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

LHV_h2 = 33.33
eta_nom = eta[-1]


# ============================================================
# CAPEX CONSTANTS
# ============================================================

EUR_to_DKK = 7.47
CEPCI_now = 800.0
CEPCI_2004 = 444.2

# Base case electric heater
C0_eh = 200e3
C0_EH_EUR = C0_eh * 2
C0_EH = C0_EH_EUR * EUR_to_DKK

# Base case reactor
C0_RE = 7.47*2502000*(9.7*0.63/4.8)**0.8
C0 = C0_EH + C0_RE

# Base case OPEX
Q_EH = (Q_Di - Q_Re0) / 1e6
OPEX_y = 0.0

for current_price in E_prices:
    OPEX_y += current_price * Q_EH

# Tank cost
C_0 = 7932160 * EUR_to_DKK * (CEPCI_now / CEPCI_2004)
V_tank_0 = 30844
e_t = 0.85

# HTF cost
usd_to_eur = 0.86
EUR_p_kg = 6.72 * usd_to_eur

# HX cost
C_HX = 1.950e6

# Reactor and buffer
e_Re = 0.7
rho = 880


# ============================================================
# OBJECTIVE FUNCTIONS
# ============================================================

def normalize_objective_mode(objective_mode):
    mode = str(objective_mode).strip().lower()
    aliases = {
        "opex": "opex",
        "annual_opex": "opex",
        "tes_opex": "opex",
        "totex": "totex",
        "delta_totex": "totex",
        "lcomeoh": "lcomeoh",
        "lco_meoh": "lcomeoh",
        "levelizedcost": "lcomeoh",
        "levelized_cost": "lcomeoh",
        "levelized_cost_of_meoh": "lcomeoh",
        "levelizedcostofmeoh": "lcomeoh",
    }
    if mode not in aliases:
        raise ValueError(
            f"Unknown objective_mode: {objective_mode}. "
            "Use 'opex', 'totex', or 'lcomeoh'."
        )
    return aliases[mode]

def evaluate_grid_point(args):
    (
        iy,
        ix,
        V_tank,
        EP,
        life_yr,
        objective_mode,
        case_name,
        flexible_basecase_reactor_case,
        inflation_adjusted_opex_case,
        inflation_rate_case,
    ) = args

    result = evaluate_design(
        x=[V_tank, EP],
        life_yr=life_yr,
        objective_mode=objective_mode,
        save_history=False,
        flexible_basecase_reactor=flexible_basecase_reactor_case,
        inflation_adjusted_opex=inflation_adjusted_opex_case,
        inflation_rate=inflation_rate_case,
    )

    raw_metric = get_raw_metric(result, objective_mode)
    objective_value = result["objective"]

    mode = normalize_objective_mode(objective_mode)

    if mode == "lcomeoh":
        # objective = -saving + penalty_scaled
        penalty_scaled = objective_value + raw_metric
    else:
        # objective = raw_metric + penalty_scaled
        penalty_scaled = objective_value - raw_metric

    row = {
        "case_name": case_name,
        "grid_i_EP": iy,
        "grid_j_V": ix,
        **result,
        "raw_metric": raw_metric,
        "penalty_scaled_to_objective_unit": penalty_scaled,
    }

    return iy, ix, raw_metric, objective_value, result["penalty"], penalty_scaled, result["feasible"], row

def objective_unit(objective_mode):
    mode = normalize_objective_mode(objective_mode)
    if mode == "opex":
        return "DKK/y"
    if mode == "totex":
        return "DKK"
    if mode == "lcomeoh":
        return "DKK/t"
    return ""


def select_objective_value(
    objective_mode,
    tes_opex_annual,
    tes_totex,
    tes_lcomeoh,
    lcomeoh_saving,
    penalty,
    life_yr,
    crf,
    Me_annual_tonnes
):
    mode = normalize_objective_mode(objective_mode)

    if mode == "opex":
        return tes_opex_annual + penalty / life_yr

    elif mode == "totex":
        return tes_totex + penalty

    elif mode == "lcomeoh":
        penalty_lcomeoh = (penalty * crf) / max(Me_annual_tonnes, 1e-12)

        # Minimize negative saving.
        # Positive lcomeoh_saving means TES is better than the base case.
        return -lcomeoh_saving + penalty_lcomeoh

    else:
        raise ValueError(f"Unknown objective mode: {objective_mode}")


def get_raw_metric(result, objective_mode):
    mode = normalize_objective_mode(objective_mode)

    if mode == "opex":
        return result["tes_opex_annual"]

    if mode == "totex":
        return result["tes_totex"]

    if mode == "lcomeoh":
        # Plot/report the saving, not the absolute TES LCOMeOH.
        return result["lcomeoh_saving"]

    raise ValueError(f"Unknown objective mode: {objective_mode}")


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_design(
    x,
    life_yr,
    objective_mode="totex",
    save_history=False,
    flexible_basecase_reactor=False,
    inflation_adjusted_opex=False,
    inflation_rate=0.0
):
    V_tank_h, EP_max_design = map(float, x)

    f = FIXED_f
    B_max = FIXED_B_max

    objective_mode = normalize_objective_mode(objective_mode)

    # -----------------------------
    # Variable-dependent physics
    # -----------------------------
    Re_Me_mf = Di_Me_mf * f

    FG_steam = (532.3 * f + 143.1226) / sph
    Re_steam = (4350.3 / sph) * f + FG_steam

    Q_Re = Re_steam * hfg_247
    E_TES_max = V_tank_h * vol_heat_cap * dT

    H2_mf_nom = 1168.7 * f
    B_h2_max = H2_mf_nom * 9.0

    P_nom = 1.5 * H2_mf_nom * LHV_h2 / eta_nom

    TES_cap = E_TES_max / (Q_Di * sph)
    f_charge = (Q_Di - Q_Re0) / EP_max_design
    h_charge = f_charge * 24.0

    # -----------------------------
    # CAPEX
    # -----------------------------
    C_t = (
        C_0 * (V_tank_h / V_tank_0) ** e_t
        + C_0 * (((htf_rho_h / htf_rho_c) * V_tank_h) / V_tank_0) ** e_t
    )

    m_htf = htf_rho_h * V_tank_h
    C_htf = m_htf * EUR_p_kg * EUR_to_DKK

    C_eh = (EP_max_design / 1e6) * C0_eh * EUR_to_DKK

    C_Re = C0_RE * f ** e_Re

    V = B_max / rho
    C_MEB_EUR = 800 * V ** 0.98
    C_MEB = C_MEB_EUR * EUR_to_DKK

    CAPEX = C_t + C_htf + C_eh + C_HX + C_Re + C_MEB

    # -----------------------------
    # Initial conditions
    # -----------------------------
    B = 0.3
    B_h2 = 0.3

    load_f = 0.0
    Pel = 0.0

    Me_Re = 0.5
    MeRe = Di_Me_mf * 0.5

    SOC = 0.3
    Pacc = False

    cost = 0.0
    Pel_use = 0.0

    unserved_MWh = 0.0
    state_violation = 0.0
    h2_violation = 0.0

    if save_history:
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

    # -----------------------------
    # Time simulation
    # -----------------------------
    for n in range(n_steps):

        current_price = E_prices[n]

        if n % 24 == 0:
            next_day_prices = E_prices[n:min(n + 24, n_steps)]
            next_day_prices_sorted = sorted(next_day_prices)

            h_corrected = math.ceil(h_charge - SOC * E_TES_max / (EP_max_design * sph) - 1)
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

        load_f = max(0.0, min(1.0, load_f))
        eta_load = float(eta_func(load_f)) if load_f > 0.0 else 0.0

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

        Me_Re_De = MeRe / max(Re_Me_mf, 1e-12)

        if SOC > 0.95 and Q_Re > 0 and Me_Re_De > (Q_Di / Q_Re):
            Me_Re_De = Q_Di / Q_Re

        if abs(Me_Re - Me_Re_De) > step:
            if Me_Re > Me_Re_De:
                Me_Re -= step
            else:
                Me_Re += step
        else:
            Me_Re = Me_Re_De

        Q_Re_d = Q_Re * Me_Re
        B_mf_Re = Re_Me_mf * Me_Re

        # Electric heater logic
        if Pacc and SOC <= 0.95:
            Pel = 1.0
        elif (not Pacc) and SOC > 0.1:
            Pel = 0.0
        elif (not Pacc) and SOC <= 0.1 and Me_Re < (Q_Di / Q_Re):
            Pel = (Q_Di / EP_max_design) - (Q_Re_d / EP_max_design)
        elif Pacc and SOC > 0.95 and Me_Re < (Q_Di / Q_Re):
            Pel = (Q_Di / EP_max_design) - (Q_Re_d / EP_max_design)

        Pel = max(0.0, min(1.0, Pel))
        Q_Pel = EP_max_design * Pel

        deficit_W = max(0.0, Q_Di - (Q_Re_d + Q_Pel))

        if SOC <= 0.1 and deficit_W > HEAT_BALANCE_TOL_W:
            unserved_MWh += (deficit_W / 1e6) * dt

        # Alternative model TES energy balance:
        # Reactor heat can reduce the distillation deficit, but surplus reactor heat
        # is not allowed to charge the TES.
        SOC_new = SOC + ((Q_Pel - max(0.0, (Q_Di - Q_Re_d))) * dts) / E_TES_max

        B_new = B + ((B_mf_Re - Di_Me_mf) * dts) / B_max
        B_h2_new = B_h2 + ((h2_mf - Me_Re * H2_mf_nom) * dt) / B_h2_max

        state_violation += violation_amount(SOC_new)
        state_violation += violation_amount(B_new)
        h2_violation += violation_amount(B_h2_new)

        SOC = max(0.0, min(1.0, SOC_new))
        B = max(0.0, min(1.0, B_new))
        B_h2 = max(0.0, min(1.0, B_h2_new))

        cost += (Q_Pel / 1e6) * dt * current_price
        Pel_use += (Q_Pel / 1e6) * dt

        if save_history:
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

    # -----------------------------
    # KPI calculations
    # -----------------------------
    sim_hours = n_steps * dt
    annual_factor = 8760.0 / sim_hours

    total_cost_dkk = cost
    total_el_MWh = Pel_use

    base_opex_annual = OPEX_y * annual_factor
    tes_opex_annual = total_cost_dkk * annual_factor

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

    # Flexible base case CAPEX allocation
    tes_specific_capex = C_t + C_htf + C_eh + C_HX
    common_flex_capex = C_Re + C_MEB

    base_capex = C0_EH + common_flex_capex
    tes_capex = tes_specific_capex + common_flex_capex

    base_totex_life = base_capex + base_opex_life
    tes_totex_life = tes_capex + tes_opex_life
    totex_saving_life = base_totex_life - tes_totex_life

    sim_time_s = n_steps * dts
    Me_total_tonnes = (Pure_Me_mf * sim_time_s) / 1000
    Me_annual_tonnes = Me_total_tonnes * annual_factor
    cost_per_tonne = total_cost_dkk / max(Me_total_tonnes, 1e-12)

    discount_rate = 0.08
    crf = discount_rate * (1 + discount_rate) ** life_yr / ((1 + discount_rate) ** life_yr - 1)

    base_capex_annualized = base_capex * crf
    tes_capex_annualized = tes_capex * crf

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

    penalty = (
        PENALTY_UNSERVED * unserved_MWh
        + PENALTY_STATE * state_violation
        + PENALTY_H2 * h2_violation
    )

    objective = select_objective_value(
        objective_mode=objective_mode,
        tes_opex_annual=tes_opex_annual,
        tes_totex=tes_totex_life,
        tes_lcomeoh=tes_lcomeoh,
        lcomeoh_saving=lcomeoh_saving,
        penalty=penalty,
        life_yr=life_yr,
        crf=crf,
        Me_annual_tonnes=Me_annual_tonnes
    )

    result = {
        "objective_mode": objective_mode,
        "flexible_basecase_reactor": flexible_basecase_reactor,
        "inflation_adjusted_opex": inflation_adjusted_opex,
        "inflation_rate": inflation_rate,

        "V_tank_h": V_tank_h,
        "EP_max": EP_max_design,
        "f": f,
        "B_max": B_max,
        "life_yr": int(life_yr),

        "CAPEX": CAPEX,
        "base_capex": base_capex,
        "tes_capex": tes_capex,
        "tes_specific_capex": tes_specific_capex,
        "common_flex_capex": common_flex_capex,

        "C_tank": C_t,
        "C_htf": C_htf,
        "C_eh": C_eh,
        "C_HX": C_HX,
        "C_Re": C_Re,
        "C_MEB": C_MEB,

        "base_opex_annual": base_opex_annual,
        "tes_opex_annual": tes_opex_annual,
        "base_opex_life": base_opex_life,
        "tes_opex_life": tes_opex_life,

        "base_totex": base_totex_life,
        "tes_totex": tes_totex_life,
        "totex_saving": totex_saving_life,

        "base_lcomeoh": base_lcomeoh,
        "tes_lcomeoh": tes_lcomeoh,
        "lcomeoh_saving": lcomeoh_saving,

        "cost_per_tonne": cost_per_tonne,
        "total_el_MWh": total_el_MWh,
        "Me_annual_tonnes": Me_annual_tonnes,

        "unserved_MWh": unserved_MWh,
        "state_violation": state_violation,
        "h2_violation": h2_violation,
        "penalty": penalty,
        "objective": objective,
        "feasible": (
            unserved_MWh < 1e-3
            and state_violation < 1e-6
            and h2_violation < 1e-6
        ),
    }

    if save_history:
        result["history"] = {
            "TES_SOC": TES_SOC,
            "Me_B": Me_B,
            "H2_B": H2_B,
            "Re": Re,
            "Ell": Ell,
            "Pel_l": Pel_l,
            "Price_acc": Price_acc,
            "tot_cost": tot_cost,
            "crf": crf,
            "tot_Pel_use": tot_Pel_use,
            "time": time,
        }

    return result

if __name__ == "__main__":

    objective_mode = normalize_objective_mode(OBJECTIVE_MODE)
    unit = objective_unit(objective_mode)

    V_values = np.linspace(V_tank_min, V_tank_max, GRID_N_V)
    EP_values = np.linspace(EP_min, EP_max, GRID_N_EP)
    V_mesh, EP_mesh = np.meshgrid(V_values, EP_values / 1e6)

    all_case_outputs = []

    for case in CASE_DEFINITIONS:

        print("\n===== GRID SEARCH STARTED =====")
        print(f"Case: {case['name']}")
        print(f"Objective mode: {objective_mode}")
        print(f"Grid size: {GRID_N_V} x {GRID_N_EP} = {GRID_N_V * GRID_N_EP} simulations")
        print(f"Fixed f: {FIXED_f}")
        print(f"Fixed MeOH buffer: {FIXED_B_max / 1000:.1f} t")
        print(f"Flexible base case: {case['flexible_basecase_reactor']}")
        print(f"Inflation-adjusted OPEX: {case['inflation_adjusted_opex']}")
        print(f"Inflation rate: {case['inflation_rate'] * 100:.2f} %/y")
        print(f"Parallel workers: {N_WORKERS}\n")

        Z_objective = np.empty((GRID_N_EP, GRID_N_V))
        Z_raw = np.empty((GRID_N_EP, GRID_N_V))
        Z_penalty_raw = np.empty((GRID_N_EP, GRID_N_V))
        Z_penalty_scaled = np.empty((GRID_N_EP, GRID_N_V))
        Z_feasible = np.empty((GRID_N_EP, GRID_N_V), dtype=bool)

        rows = []

        t0 = timer.time()
        total_runs = GRID_N_V * GRID_N_EP

        grid_tasks = [
            (
                iy,
                ix,
                V_tank,
                EP,
                life_yr,
                objective_mode,
                case["name"],
                case["flexible_basecase_reactor"],
                case["inflation_adjusted_opex"],
                case["inflation_rate"],
            )
            for iy, EP in enumerate(EP_values)
            for ix, V_tank in enumerate(V_values)
        ]

        completed = 0

        with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
            for iy, ix, raw_metric, objective_value, penalty_raw, penalty_scaled, feasible, row in executor.map(
                evaluate_grid_point,
                grid_tasks
            ):
                Z_raw[iy, ix] = raw_metric
                Z_objective[iy, ix] = objective_value
                Z_penalty_raw[iy, ix] = penalty_raw
                Z_penalty_scaled[iy, ix] = penalty_scaled
                Z_feasible[iy, ix] = feasible

                rows.append(row)

                completed += 1
                if completed % GRID_N_V == 0:
                    print(f"Completed {completed}/{total_runs} simulations")

        grid_df = pd.DataFrame(rows)

        best_idx = grid_df["objective"].idxmin()
        best = grid_df.loc[best_idx]

        if objective_mode == "lcomeoh":
            best_raw_idx = grid_df["raw_metric"].idxmax()
        else:
            best_raw_idx = grid_df["raw_metric"].idxmin()

        best_raw = grid_df.loc[best_raw_idx]

        elapsed = timer.time() - t0

        print("\n===== GRID SEARCH COMPLETE =====")
        print(f"Case: {case['name']}")
        print(f"Runtime: {elapsed:.1f} s")

        print("\n===== BEST PENALIZED GRID DESIGN =====")
        print(f"Objective mode              = {objective_mode}")

        if objective_mode == "lcomeoh":
            print(f"Objective                   = {best['objective']:.4f} [-DKK/t saving + penalty]")
            print(f"Raw LCOMeOH saving          = {best['raw_metric']:+.4f} DKK/t")
        else:
            print(f"Objective                   = {best['objective']:.4f} {unit}")
            print(f"Raw metric                  = {best['raw_metric']:.4f} {unit}")

        print(f"Penalty raw                 = {best['penalty']:.2f} DKK")
        print(f"Penalty scaled              = {best['penalty_scaled_to_objective_unit']:.4f} {unit}")
        print(f"Feasible                    = {best['feasible']}")

        print(f"\nV_tank_h                    = {best['V_tank_h']:.2f} m^3")
        print(f"EP_max                      = {best['EP_max'] / 1e6:.3f} MW")
        print(f"f                           = {best['f']:.3f}")
        print(f"B_max                       = {best['B_max'] / 1000:.2f} t")

        print(f"\nBase TOTEX                  = {best['base_totex']:.2f} DKK")
        print(f"TES TOTEX                   = {best['tes_totex']:.2f} DKK")
        print(f"TOTEX saving                = {best['totex_saving']:.2f} DKK")
        print(f"Base LCOMeOH                = {best['base_lcomeoh']:.2f} DKK/t")
        print(f"TES LCOMeOH                 = {best['tes_lcomeoh']:.2f} DKK/t")
        print(f"LCOMeOH saving              = {best['lcomeoh_saving']:+.2f} DKK/t")

        print(f"\nUnserved heat               = {best['unserved_MWh']:.6f} MWh")
        print(f"State violation             = {best['state_violation']:.6e}")
        print(f"H2 violation                = {best['h2_violation']:.6e}")

        case_tag = f"grid_alt_{case['tag']}"
        case_tag += f"_f{str(FIXED_f).replace('.', 'p')}"
        case_tag += f"_{objective_mode}"

        csv_file = f"{case_tag}.csv"

        if SAVE_RESULTS:
            grid_df.to_csv(csv_file, index=False)
            print("\nCSV saved:")
            print(os.path.abspath(csv_file))

        all_case_outputs.append({
            "case": case,
            "grid_df": grid_df,
            "Z_raw": Z_raw,
            "Z_objective": Z_objective,
            "Z_penalty_scaled": Z_penalty_scaled,
            "Z_feasible": Z_feasible,
            "best": best,
            "best_raw": best_raw,
        })

    # ============================================================
    # SIDE-BY-SIDE CONTOUR PLOT
    # ============================================================

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
    })

    if objective_mode == "lcomeoh":
        # Common symmetric color scale around zero.
        all_values = np.concatenate([out["Z_raw"].ravel() for out in all_case_outputs])
        max_abs = np.nanmax(np.abs(all_values))
        max_abs = max(5.0, np.ceil(max_abs / 5.0) * 5.0)

        filled_levels = np.linspace(-max_abs, max_abs, 25)
        line_levels = np.arange(-max_abs, max_abs + 5, 5)
        norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
        cmap = "RdYlGn"

        cbar_label = "LCOMeOH saving [DKK/t]\n(+ = TES lower LCOMeOH)"
        plot_title_metric = "LCOMeOH saving"

    else:
        all_values = np.concatenate([out["Z_raw"].ravel() for out in all_case_outputs])
        vmin = np.nanmin(all_values)
        vmax = np.nanmax(all_values)

        filled_levels = np.linspace(vmin, vmax, 25)
        line_levels = np.linspace(vmin, vmax, 10)
        norm = None
        cmap = "YlOrRd"

        cbar_label = f"TES {objective_mode.upper()} [{unit}]"
        plot_title_metric = objective_mode.upper()

    fig, axes = plt.subplots(
    1,
    len(all_case_outputs),
    figsize=(8.0 * len(all_case_outputs), 6.4),
    sharex=True,
    sharey=True
    )

    # Manual spacing gives better control than tight_layout here
    fig.subplots_adjust(
        left=0.07,
        right=0.86,
        bottom=0.12,
        top=0.82,
        wspace=0.10
    )

    if len(all_case_outputs) == 1:
        axes = [axes]

    contour_filled_ref = None

    for ax, out in zip(axes, all_case_outputs):

        Z_plot = out["Z_raw"]
        case = out["case"]
        best = out["best"]
        best_raw = out["best_raw"]

        contour_filled = ax.contourf(
            V_mesh,
            EP_mesh,
            Z_plot,
            levels=filled_levels,
            cmap=cmap,
            norm=norm,
            extend="both"
        )

        contour_filled_ref = contour_filled

        contour_lines = ax.contour(
            V_mesh,
            EP_mesh,
            Z_plot,
            levels=line_levels,
            colors="black",
            linewidths=0.8,
            alpha=0.85
        )

        if objective_mode == "lcomeoh":
            ax.clabel(
                contour_lines,
                inline=True,
                fontsize=8,
                fmt=lambda x: f"{x:+.0f}"
            )
        else:
            ax.clabel(
                contour_lines,
                inline=True,
                fontsize=8,
                fmt="%.0f"
            )

        if SHOW_PENALTY_OVERLAY:
            penalty_overlay = np.where(out["Z_penalty_scaled"] > 0.0, out["Z_penalty_scaled"], np.nan)

            if np.any(~np.isnan(penalty_overlay)):
                penalty_plot = np.log10(penalty_overlay + 1.0)
                pmin = np.nanmin(penalty_plot)
                pmax = np.nanmax(penalty_plot)

                if pmax > pmin:
                    penalty_levels = np.linspace(pmin, pmax, 7)

                    ax.contourf(
                        V_mesh,
                        EP_mesh,
                        penalty_plot,
                        levels=penalty_levels,
                        cmap="Greys",
                        alpha=0.35
                    )

        ax.scatter(
            best["V_tank_h"],
            best["EP_max"] / 1e6,
            marker="*",
            s=300,
            color="white",
            edgecolor="black",
            linewidth=1.5,
            label="Best penalized design",
            zorder=5
        )

        ax.scatter(
            best_raw["V_tank_h"],
            best_raw["EP_max"] / 1e6,
            marker="X",
            s=170,
            color="cyan",
            edgecolor="black",
            linewidth=1.2,
            label="Best absolute saving",
            zorder=5
        )

        best_saving = best["lcomeoh_saving"]
        best_raw_saving = best_raw["lcomeoh_saving"]

        subtitle = (
            f"{case['name']}\n"
            f"Best penalized: {best_saving:+.1f} DKK/t | "
            f"Best absolute: {best_raw_saving:+.1f} DKK/t"
        )

        if case["inflation_adjusted_opex"]:
            subtitle += f"\nOPEX escalation = {case['inflation_rate'] * 100:.1f}%/y"

        ax.set_title(subtitle, pad=8)
        ax.set_xlabel("Hot tank volume [m³]")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", frameon=True)

    axes[0].set_ylabel("Electric heater capacity [MW]")

    # Colorbar placed manually to the right of the right subplot
    cbar_ax = fig.add_axes([0.885, 0.16, 0.025, 0.62])
    cbar = fig.colorbar(contour_filled_ref, cax=cbar_ax)
    cbar.set_label(cbar_label)

    fig.suptitle(
        f"Fixed $f$ = {FIXED_f:.2f}, MeOH buffer = {FIXED_B_max / 1000:.0f} t",
        fontsize=16,
        y=0.99
    )

    fig_file = (
        f"grid_side_by_side_f{str(FIXED_f).replace('.', 'p')}"
        f"_{objective_mode}_saving_comparison.png"
    )

    if SAVE_FIGURE:
        fig.savefig(fig_file, dpi=300, bbox_inches="tight")
        print("\nFigure saved:")
        print(os.path.abspath(fig_file))

    plt.show()