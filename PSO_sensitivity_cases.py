import numpy as np
import math
import pandas as pd
import time as timer
import os
from scipy.interpolate import interp1d

Energinet_data = r"C:\Users\etaur\OneDrive - Danmarks Tekniske Universitet\Dokumenter\P&K\Bachelor\Code\Elspotprices.csv"
df = pd.read_csv(Energinet_data, sep=';', decimal=',')

E_prices = df["SpotPriceDKK"].astype(float).tolist()
n_steps = len(E_prices)

sph = 60 * 60
dt = 1.0
dts = dt * sph


# -----------------------------
# USER SETTINGS
# -----------------------------
# Options:
# "opex"    -> minimize annual TES OPEX [DKK/y]
# "totex"   -> minimize TES TOTEX over chosen lifetime [DKK]
# "lcomeoh" -> minimize TES levelized cost of methanol [DKK/t]
OBJECTIVE_MODE = "lcomeoh"

life_vec = np.array([20,25,30], dtype=int)


# -----------------------------
# SENSITIVITY SETTINGS
# -----------------------------
# If True, reactor scaling and MeOH buffer are assumed to be part of both
# the base case and TES case. They are therefore treated as common flexibility CAPEX.
flexible_basecase_reactor = True

# Controls which variables are optimized in the flexible base case sensitivity.
# Options:
# "tes_only" -> optimize only V_tank_h and EP_max, while f and B_max are fixed.
# "all4"     -> optimize V_tank_h, EP_max, f and B_max.
flexbase_variable_mode = "all4"

# If True, annual OPEX is escalated each year by inflation_rate.
inflation_adjusted_opex = True
inflation_rate = 0.02


# -----------------------------
# Fixed design values used when flexible_basecase_reactor = True
# -----------------------------
# These values are only used in the flexible base case sensitivity.
FIXED_f = 1.72
FIXED_B_max = FIXED_f * 150e3  # [kg]


# -----------------------------
# PSO bounds
# -----------------------------
if flexible_basecase_reactor and flexbase_variable_mode == "tes_only":
    bounds = {
        "V_tank_h": (200.0, 5000.0),    # [m^3]
        "EP_max":   (2.5e6, 20e6),      # [W]
    }

elif flexible_basecase_reactor and flexbase_variable_mode == "all4":
    bounds = {
        "V_tank_h": (200.0, 5000.0),    # [m^3]
        "EP_max":   (2.5e6, 20e6),      # [W]
        "f":        (1.0, 3.0),         # [-]
        "B_max":    (10e3, 1000e3),     # [kg]
    }

else:
    bounds = {
        "V_tank_h": (200.0, 5000.0),    # [m^3]
        "EP_max":   (2.5e6, 20e6),      # [W]
        "f":        (1.0, 3.0),         # [-]
        "B_max":    (10e3, 1000e3),     # [kg]
    }


# -----------------------------
# Penalty settings
# Same as old ALT PSO main case
# -----------------------------
VIOLATION_TOL = 1e-3

PENALTY_UNSERVED = 1e7
PENALTY_STATE = 1e8
PENALTY_H2 = 1e5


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


# -----------------------------
# Variable-independent physics
# -----------------------------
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

LHV_h2 = 33.33
eta_nom = eta[-1]


# -----------------------------
# CAPEX constants
# -----------------------------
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
# Kept as the old ALT PSO value.
C_HX = 1.950e6

# Reactor and buffer
e_Re = 0.7
rho = 880


# -----------------------------
# Objective functions
# -----------------------------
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

        if flexible_basecase_reactor:
            # In the flexible base case sensitivity, optimize the improvement
            # relative to the corresponding flexible base case.
            return -lcomeoh_saving + penalty_lcomeoh
        else:
            # In the normal case, optimize absolute TES LCOMeOH.
            return tes_lcomeoh + penalty_lcomeoh

    else:
        raise ValueError(f"Unknown objective mode: {objective_mode}")


# -----------------------------
# Helper for flexible and main variable sets
# -----------------------------
def unpack_design_variables(x):
    """
    Main case:
        x contains V_tank_h, EP_max, f, B_max.

    Flexible base case sensitivity:
        "tes_only": x contains V_tank_h and EP_max, while f and B_max are fixed.
        "all4":     x contains V_tank_h, EP_max, f and B_max.

    In the flexible base case sensitivity, f and B_max are treated as common
    flexibility parameters for both the base case and the TES case.
    """
    if flexible_basecase_reactor and flexbase_variable_mode == "tes_only":
        V_tank_h, EP_max = map(float, x)
        f = FIXED_f
        B_max = FIXED_B_max

    else:
        V_tank_h, EP_max, f, B_max = map(float, x)

    return V_tank_h, EP_max, f, B_max


def evaluate_design(x, life_yr, objective_mode="totex", save_history=False):
    V_tank_h, EP_max, f, B_max = unpack_design_variables(x)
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

    # Same as old ALT PSO
    B_h2_max = H2_mf_nom * 9.0

    P_nom = 1.5 * H2_mf_nom * LHV_h2 / eta_nom

    TES_cap = E_TES_max / (Q_Di * sph)
    f_charge = (Q_Di - Q_Re0) / EP_max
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

    C_eh = (EP_max / 1e6) * C0_eh * EUR_to_DKK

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
            Pel = (Q_Di / EP_max) - (Q_Re_d / EP_max)
        elif Pacc and SOC > 0.95 and Me_Re < (Q_Di / Q_Re):
            Pel = (Q_Di / EP_max) - (Q_Re_d / EP_max)

        Pel = max(0.0, min(1.0, Pel))
        Q_Pel = EP_max * Pel

        deficit_W = max(0.0, Q_Di - (Q_Re_d + Q_Pel))
        if SOC <= 0.1 and deficit_W > 1.0: #1 [W] tolerance
            unserved_MWh += (deficit_W / 1e6) * dt

        # Alternative model TES energy balance:
        # Reactor heat can reduce the distillation deficit, but surplus reactor heat
        # is not allowed to charge the TES.
        SOC_new = SOC + ((Q_Pel - max(0.0, (Q_Di - Q_Re_d))) * dts) / E_TES_max

        B_new = B + ((B_mf_Re - Di_Me_mf) * dts) / B_max
        B_h2_new = B_h2 + ((h2_mf - Me_Re * H2_mf_nom) * dt) / B_h2_max

        # Same combined state violation structure as old ALT PSO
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

    # CAPEX allocation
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
        "flexbase_variable_mode": flexbase_variable_mode,
        "inflation_adjusted_opex": inflation_adjusted_opex,
        "inflation_rate": inflation_rate,
        "V_tank_h": V_tank_h,
        "EP_max": EP_max,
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
            "tot_Pel_use": tot_Pel_use,
            "time": time,
        }

    return result


def run_pso_for_lifetime(
    life_yr,
    bounds,
    objective_mode="totex",
    n_particles=30,
    n_iter=30,
    w_max=0.9,
    w_min=0.4,
    c1=2.0,
    c2=2.0,
    seed=42,
    verbose=True,
):
    rng = np.random.default_rng(seed)
    objective_mode = normalize_objective_mode(objective_mode)

    var_names = list(bounds.keys())
    lb = np.array([bounds[name][0] for name in var_names], dtype=float)
    ub = np.array([bounds[name][1] for name in var_names], dtype=float)
    span = ub - lb
    dim = len(var_names)

    positions = rng.uniform(lb, ub, size=(n_particles, dim))
    velocities = rng.uniform(-0.2 * span, 0.2 * span, size=(n_particles, dim))

    pbest_positions = positions.copy()
    pbest_scores = np.full(n_particles, np.inf)
    pbest_results = [None] * n_particles

    gbest_position = None
    gbest_score = np.inf
    gbest_result = None

    history = []
    archive_rows = []
    unit = objective_unit(objective_mode)

    for it in range(n_iter):
        w = w_max - (w_max - w_min) * it / (n_iter - 1) if n_iter > 1 else w_min

        for i in range(n_particles):
            result = evaluate_design(
                positions[i],
                life_yr,
                objective_mode=objective_mode,
                save_history=False
            )

            score = result["objective"]

            archive_rows.append({
                "iter": it + 1,
                "particle": i + 1,
                **result
            })

            if score < pbest_scores[i]:
                pbest_scores[i] = score
                pbest_positions[i] = positions[i].copy()
                pbest_results[i] = result.copy()

            if score < gbest_score:
                gbest_score = score
                gbest_position = positions[i].copy()
                gbest_result = result.copy()

        history.append(gbest_score)

        if verbose:
            print(
                f"objective={objective_mode:7s} | life={life_yr:2d} y | "
                f"iter {it + 1:2d}/{n_iter} | "
                f"best objective = {gbest_score:,.2f} {unit}"
            )

        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))

        velocities = (
            w * velocities
            + c1 * r1 * (pbest_positions - positions)
            + c2 * r2 * (gbest_position - positions)
        )

        vmax = 0.25 * span
        velocities = np.clip(velocities, -vmax, vmax)

        positions = positions + velocities
        positions = np.clip(positions, lb, ub)

    archive_df = pd.DataFrame(archive_rows)

    return {
        "best_x": gbest_position,
        "best_result": gbest_result,
        "history": history,
        "archive": archive_df,
        "var_names": var_names,
    }


# -----------------------------
# Run PSO
# -----------------------------
objective_mode = normalize_objective_mode(OBJECTIVE_MODE)

all_summary_rows = []
all_archives = []

t0 = timer.time()

for life_yr in life_vec:
    pso_out = run_pso_for_lifetime(
        life_yr=life_yr,
        bounds=bounds,
        objective_mode=objective_mode,
        n_particles=30,
        n_iter=50,
        seed=5012 + int(life_yr),
        verbose=True,
    )

    best_result = pso_out["best_result"]
    archive_df = pso_out["archive"]

    all_archives.append(archive_df)

    all_summary_rows.append({
        "objective_mode": best_result["objective_mode"],
        "flexible_basecase_reactor": best_result["flexible_basecase_reactor"],
        "flexbase_variable_mode": best_result["flexbase_variable_mode"],
        "inflation_adjusted_opex": best_result["inflation_adjusted_opex"],
        "inflation_rate": best_result["inflation_rate"],

        "life_yr": best_result["life_yr"],

        "best_V_tank_h": best_result["V_tank_h"],
        "best_EP_max": best_result["EP_max"],
        "best_f": best_result["f"],
        "best_B_max": best_result["B_max"],

        "best_CAPEX": best_result["CAPEX"],
        "best_base_capex": best_result["base_capex"],
        "best_tes_capex": best_result["tes_capex"],
        "best_tes_specific_capex": best_result["tes_specific_capex"],
        "best_common_flex_capex": best_result["common_flex_capex"],

        "best_C_tank": best_result["C_tank"],
        "best_C_htf": best_result["C_htf"],
        "best_C_eh": best_result["C_eh"],
        "best_C_HX": best_result["C_HX"],
        "best_C_Re": best_result["C_Re"],
        "best_C_MEB": best_result["C_MEB"],

        "best_base_opex_annual": best_result["base_opex_annual"],
        "best_tes_opex_annual": best_result["tes_opex_annual"],
        "best_base_opex_life": best_result["base_opex_life"],
        "best_tes_opex_life": best_result["tes_opex_life"],

        "best_base_totex": best_result["base_totex"],
        "best_tes_totex": best_result["tes_totex"],
        "best_totex_saving": best_result["totex_saving"],

        "best_base_lcomeoh": best_result["base_lcomeoh"],
        "best_tes_lcomeoh": best_result["tes_lcomeoh"],
        "best_lcomeoh_saving": best_result["lcomeoh_saving"],

        "best_cost_per_tonne": best_result["cost_per_tonne"],
        "best_total_el_MWh": best_result["total_el_MWh"],
        "best_Me_annual_tonnes": best_result["Me_annual_tonnes"],

        "best_unserved_MWh": best_result["unserved_MWh"],
        "best_state_violation": best_result["state_violation"],
        "best_h2_violation": best_result["h2_violation"],
        "best_penalty": best_result["penalty"],
        "best_objective": best_result["objective"],
        "best_feasible": best_result["feasible"],
    })

summary_df = pd.DataFrame(all_summary_rows)
archive_df = pd.concat(all_archives, ignore_index=True)

elapsed = timer.time() - t0

print("\n===== PSO SUMMARY =====")
print(summary_df)
print(f"\nTotal runtime: {elapsed:.1f} s")


# -----------------------------
# File names
# -----------------------------
case_tag = "alt"

if flexible_basecase_reactor:
    case_tag += f"_flexbase_{flexbase_variable_mode}"

if inflation_adjusted_opex:
    case_tag += f"_infl{int(inflation_rate * 100)}pct"

summary_file = f"pso_summary_{case_tag}_{objective_mode}.csv"
archive_file = f"pso_archive_{case_tag}_{objective_mode}.csv"

summary_df.to_csv(summary_file, index=False)
archive_df.to_csv(archive_file, index=False)

print("\nWorking directory:")
print(os.getcwd())

print("\nSummary path:")
print(os.path.abspath(summary_file))
print("Exists?", os.path.exists(summary_file))

print("\nArchive path:")
print(os.path.abspath(archive_file))
print("Exists?", os.path.exists(archive_file))


# -----------------------------
# Re-run best design with history saved
# -----------------------------
best_idx = summary_df["best_objective"].idxmin()
best_life = int(summary_df.loc[best_idx, "life_yr"])

best_row = summary_df.loc[best_idx]

if flexible_basecase_reactor and flexbase_variable_mode == "tes_only":
    best_x = np.array([
        best_row["best_V_tank_h"],
        best_row["best_EP_max"],
    ], dtype=float)

else:
    best_x = np.array([
        best_row["best_V_tank_h"],
        best_row["best_EP_max"],
        best_row["best_f"],
        best_row["best_B_max"],
    ], dtype=float)

best_detailed = evaluate_design(
    best_x,
    best_life,
    objective_mode=objective_mode,
    save_history=True
)

print("\n===== BEST OVERALL DESIGN =====")
print(f"Objective mode              = {objective_mode}")
print(f"Flexible basecase reactor   = {flexible_basecase_reactor}")
print(f"Inflation-adjusted OPEX     = {inflation_adjusted_opex}")
print(f"Inflation rate              = {inflation_rate * 100:.2f} %/y")
print(f"life_yr                     = {best_life}")

print(f"\nV_tank_h                    = {best_detailed['V_tank_h']:.5f} m^3")
print(f"EP_max                      = {best_detailed['EP_max'] / 1e6:.5f} MW")
print(f"f                           = {best_detailed['f']:.5f}")
print(f"B_max                       = {best_detailed['B_max'] / 1000:.5f} t")

print(f"\nBase CAPEX                  = {best_detailed['base_capex']:.2f} DKK")
print(f"TES CAPEX                   = {best_detailed['tes_capex']:.2f} DKK")
print(f"TES-specific CAPEX          = {best_detailed['tes_specific_capex']:.2f} DKK")
print(f"Common flexibility CAPEX    = {best_detailed['common_flex_capex']:.2f} DKK")

print(f"\nTES OPEX annual             = {best_detailed['tes_opex_annual']:.2f} DKK/y")
print(f"Base OPEX lifetime          = {best_detailed['base_opex_life']:.2f} DKK")
print(f"TES OPEX lifetime           = {best_detailed['tes_opex_life']:.2f} DKK")

print(f"\nBase TOTEX                  = {best_detailed['base_totex']:.2f} DKK")
print(f"TES TOTEX                   = {best_detailed['tes_totex']:.2f} DKK")
print(f"TOTEX saving                = {best_detailed['totex_saving']:.2f} DKK")

print(f"\nBase LCOMeOH                = {best_detailed['base_lcomeoh']:.2f} DKK/t")
print(f"TES LCOMeOH                 = {best_detailed['tes_lcomeoh']:.2f} DKK/t")
print(f"LCOMeOH saving              = {best_detailed['lcomeoh_saving']:.2f} DKK/t")

print(f"\nUnserved heat               = {best_detailed['unserved_MWh']:.6f} MWh")
print(f"State violation             = {best_detailed['state_violation']:.6e}")
print(f"H2 violation                = {best_detailed['h2_violation']:.6e}")
print(f"Penalty                     = {best_detailed['penalty']:.2f} DKK")
if objective_mode == "lcomeoh" and flexible_basecase_reactor:
    print(f"Objective                   = {best_detailed['objective']:.2f} [-DKK/t saving + penalty]")
else:
    print(f"Objective                   = {best_detailed['objective']:.2f} {objective_unit(objective_mode)}")
print(f"Feasible                    = {best_detailed['feasible']}")