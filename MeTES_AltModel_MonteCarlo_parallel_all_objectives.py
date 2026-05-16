import numpy as np
import math
import pandas as pd
import time as timer
import os
import json
import multiprocessing as mp
import traceback
from datetime import datetime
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
# The Monte Carlo now tracks all three penalized objectives at the same time.
# No extra simulation time is needed, because each random design already returns OPEX, TOTEX and LCOMeOH.
OBJECTIVE_MODES = ("opex", "totex", "lcomeoh")

# Number of Monte Carlo samples
N_SAMPLES = 100000

# Random seed
SEED = 777

# Number of CPU workers.
# On your computer this should use all 8 processors.
# If you want to leave the computer more usable while running, change this to e.g. 6.
N_WORKERS = min(8, os.cpu_count() or 1)

# How often the script prints the current best result.
# Example: REPORT_EVERY = 100 prints after every 100 completed guesses.
REPORT_EVERY = 10000

# How often the current archive and best result are written to disk.
# This protects the run if the computer crashes or the script is stopped.
CHECKPOINT_EVERY = 10000

# Multiprocessing chunk size. Larger values reduce overhead, smaller values update progress more smoothly.
CHUNKSIZE = 8

# Folder where all Monte Carlo outputs are stored.
OUTPUT_DIR = "montecarlo_outputs"

# Same bounds as PSO
bounds = {
        "V_tank_h": (400.0, 700.0),    # [m^3]
        "EP_max":   (4.0e6, 6.0e6),      # [W]
        "f":        (1.0, 1.2),         # [-]
        "B_max":    (10e3, 1000e3),     # [kg]
}

life_vec = np.array([25], dtype=int)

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
htf_cp_h  = 2.73e3
htf_rho_c = 892
htf_cp_c  = 2.16e3
htf_cp_avg = (htf_cp_c + htf_cp_h) / 2
vol_heat_cap = htf_cp_avg * htf_rho_h
dT = 340 - 190

# ---- Electrolyzer ----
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
# CAPEX calculations
# -----------------------------
EUR_to_DKK = 7.47
CEPCI_now = 800.0
CEPCI_2004 = 444.2

C0_eh = 200e3
C0_EH_EUR = C0_eh * 2
C0_EH = C0_EH_EUR * EUR_to_DKK

C0_RE = 7.47*2502000*(9.7*0.63/4.8)**0.8
C0 = C0_EH + C0_RE

Q_EH = (Q_Di - Q_Re0) / 1e6

OPEX_y = 0.0
for n in range(n_steps):
    current_price = E_prices[n]
    cost_h = current_price * Q_EH
    OPEX_y += cost_h

C_0 = 7932160 * EUR_to_DKK * (CEPCI_now / CEPCI_2004)
V_tank_0 = 30844
e_t = 0.85

usd_to_eur = 0.86
EUR_p_kg = 6.72 * usd_to_eur

C_HX = 1.950e6
e_Re = 0.7
rho = 880


def normalize_objective_mode(objective_mode):
    mode = str(objective_mode).strip().lower()
    aliases = {
        "opex": "opex",
        "annual_opex": "opex",
        "tes_opex": "opex",
        "totex": "totex",
        "delta_totex": "totex",
        "lcomeoh": "lcomeoh",
        "levelizedcost": "lcomeoh",
        "levelized_cost": "lcomeoh",
        "levelized_cost_of_meoh": "lcomeoh",
        "levelizedcostofmeoh": "lcomeoh",
    }
    if mode not in aliases:
        raise ValueError(f"Unknown objective_mode: {objective_mode}")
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
        penalty_annualized = penalty * crf
        return tes_lcomeoh + penalty_annualized / max(Me_annual_tonnes, 1e-12)

    else:
        raise ValueError(f"Unknown objective mode: {objective_mode}")

def violation_amount(x, tol=1e-3):
    """
    Returns the magnitude by which a normalized state variable is outside [0, 1].
    Small overshoots within the tolerance are ignored.
    """
    return max(0.0, -x - tol) + max(0.0, x - 1.0 - tol)


def evaluate_design(x, life_yr, objective_mode=None, save_history=False):
    V_tank_h, EP_max, f, B_max = map(float, x)

    # objective_mode is kept only for backwards compatibility.
    # The Monte Carlo runner below uses all three objective values from every sample.
    if objective_mode is None or str(objective_mode).strip().lower() in ("all", "none"):
        objective_mode_used = "all"
    else:
        objective_mode_used = normalize_objective_mode(objective_mode)

    # -----------------------------
    # Variable-dependent calculations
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
    f_charge = (Q_Di - Q_Re0) / EP_max
    h_charge = f_charge * 24.0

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
    # Initialize states
    # -----------------------------
    B = 0.3
    B_h2 = 0.3
    load_f = 0.0
    Pel = 0.0
    Me_Re = 0.5
    MeRe = 0.5 * Di_Me_mf
    SOC = 0.3
    Pacc = False
    cost = 0.0
    Pel_use = 0.0

    # Feasibility diagnostics
    unserved_MWh = 0.0
    state_violation = 0.0     # TES SOC + methanol buffer violations
    h2_violation = 0.0        # H2 buffer violation, tracked separately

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

        SOC_new = SOC + ((Q_Pel - max(0.0, (Q_Di - Q_Re_d))) * dts) / E_TES_max
        B_new = B + ((B_mf_Re - Di_Me_mf) * dts) / B_max
        B_h2_new = B_h2 + ((h2_mf - Me_Re * H2_mf_nom) * dt) / B_h2_max

        # Magnitude-based violation tracking.
        # TES SOC and methanol buffer are grouped as state_violation.
        # H2 buffer is tracked separately because it is not part of the main CAPEX.
        state_violation += violation_amount(SOC_new)
        state_violation += violation_amount(B_new)
        h2_violation += violation_amount(B_h2_new)

        # The states are clipped back to the physical interval after recording violations.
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

    base_totex = C0 + base_opex_annual * life_yr
    tes_totex = CAPEX + tes_opex_annual * life_yr
    totex_saving = base_totex - tes_totex

    sim_time_s = n_steps * dts
    Me_total_tonnes = (Pure_Me_mf * sim_time_s) / 1000
    Me_annual_tonnes = Me_total_tonnes * annual_factor
    cost_per_tonne = total_cost_dkk / max(Me_total_tonnes, 1e-12)

    discount_rate = 0.08
    crf = discount_rate * (1 + discount_rate) ** life_yr / ((1 + discount_rate) ** life_yr - 1)

    base_capex_annualized = C0 * crf
    tes_capex_annualized = CAPEX * crf

    base_total_annualized = base_capex_annualized + base_opex_annual
    tes_total_annualized = tes_capex_annualized + tes_opex_annual

    base_lcomeoh = base_total_annualized / max(Me_annual_tonnes, 1e-12)
    tes_lcomeoh = tes_total_annualized / max(Me_annual_tonnes, 1e-12)
    lcomeoh_saving = base_lcomeoh - tes_lcomeoh

    # Numerical feasibility penalty.
    # This is not a real economic cost. It is only used to discourage infeasible designs.
    penalty = (
        1e7 * unserved_MWh
        + 1e8 * state_violation
        + 1e5 * h2_violation
    )

    objective_opex = select_objective_value(
        objective_mode="opex",
        tes_opex_annual=tes_opex_annual,
        tes_totex=tes_totex,
        tes_lcomeoh=tes_lcomeoh,
        penalty=penalty,
        life_yr=life_yr,
        crf=crf,
        Me_annual_tonnes=Me_annual_tonnes
    )
    objective_totex = select_objective_value(
        objective_mode="totex",
        tes_opex_annual=tes_opex_annual,
        tes_totex=tes_totex,
        tes_lcomeoh=tes_lcomeoh,
        penalty=penalty,
        life_yr=life_yr,
        crf=crf,
        Me_annual_tonnes=Me_annual_tonnes
    )
    objective_lcomeoh = select_objective_value(
        objective_mode="lcomeoh",
        tes_opex_annual=tes_opex_annual,
        tes_totex=tes_totex,
        tes_lcomeoh=tes_lcomeoh,
        penalty=penalty,
        life_yr=life_yr,
        crf=crf,
        Me_annual_tonnes=Me_annual_tonnes
    )

    if objective_mode_used == "all":
        objective = np.nan
    elif objective_mode_used == "opex":
        objective = objective_opex
    elif objective_mode_used == "totex":
        objective = objective_totex
    elif objective_mode_used == "lcomeoh":
        objective = objective_lcomeoh
    else:
        objective = np.nan

    result = {
        "objective_mode": objective_mode_used,
        "V_tank_h": V_tank_h,
        "EP_max": EP_max,
        "f": f,
        "B_max": B_max,
        "life_yr": int(life_yr),

        # CAPEX total and component breakdown
        "CAPEX": CAPEX,
        "C_tank": C_t,
        "C_htf": C_htf,
        "C_eh": C_eh,
        "C_HX": C_HX,
        "C_Re": C_Re,
        "C_MEB": C_MEB,

        # Economic KPIs
        "base_opex_annual": base_opex_annual,
        "tes_opex_annual": tes_opex_annual,
        "base_totex": base_totex,
        "tes_totex": tes_totex,
        "totex_saving": totex_saving,
        "base_lcomeoh": base_lcomeoh,
        "tes_lcomeoh": tes_lcomeoh,
        "lcomeoh_saving": lcomeoh_saving,
        "cost_per_tonne": cost_per_tonne,
        "total_el_MWh": total_el_MWh,
        "Me_annual_tonnes": Me_annual_tonnes,

        # Feasibility diagnostics
        "unserved_MWh": unserved_MWh,
        "state_violation": state_violation,
        "h2_violation": h2_violation,
        "penalty": penalty,
        "objective_opex": objective_opex,
        "objective_totex": objective_totex,
        "objective_lcomeoh": objective_lcomeoh,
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


def initialize_best_tracker():
    return {
        "value": np.inf,
        "sample_id": None,
        "result": None,
    }


def update_best_tracker(best_tracker, result, metric_key, sample_id, require_feasible=False):
    """
    Updates a best-design tracker.

    For this Monte Carlo script, the important trackers use the penalized objective values:
        objective_opex
        objective_totex
        objective_lcomeoh

    Therefore require_feasible is False by default. Infeasible designs are still allowed,
    but they are punished through the numerical penalty already included in the objective.
    """
    if require_feasible and (not result["feasible"]):
        return

    value = float(result[metric_key])
    if value < best_tracker["value"]:
        best_tracker["value"] = value
        best_tracker["sample_id"] = int(sample_id)
        best_tracker["result"] = result.copy()


def flatten_best(prefix, best_tracker):
    out = {
        f"{prefix}_sample_id": np.nan,
        f"{prefix}_value": np.nan,
        f"{prefix}_V_tank_h": np.nan,
        f"{prefix}_EP_max": np.nan,
        f"{prefix}_f": np.nan,
        f"{prefix}_B_max": np.nan,

        f"{prefix}_CAPEX": np.nan,
        f"{prefix}_C_tank": np.nan,
        f"{prefix}_C_htf": np.nan,
        f"{prefix}_C_eh": np.nan,
        f"{prefix}_C_HX": np.nan,
        f"{prefix}_C_Re": np.nan,
        f"{prefix}_C_MEB": np.nan,

        f"{prefix}_base_opex_annual": np.nan,
        f"{prefix}_tes_opex_annual": np.nan,
        f"{prefix}_base_totex": np.nan,
        f"{prefix}_tes_totex": np.nan,
        f"{prefix}_totex_saving": np.nan,
        f"{prefix}_base_lcomeoh": np.nan,
        f"{prefix}_tes_lcomeoh": np.nan,
        f"{prefix}_lcomeoh_saving": np.nan,

        f"{prefix}_objective_opex": np.nan,
        f"{prefix}_objective_totex": np.nan,
        f"{prefix}_objective_lcomeoh": np.nan,

        f"{prefix}_unserved_MWh": np.nan,
        f"{prefix}_state_violation": np.nan,
        f"{prefix}_h2_violation": np.nan,
        f"{prefix}_penalty": np.nan,
        f"{prefix}_feasible": np.nan,
    }

    if best_tracker["result"] is None:
        return out

    r = best_tracker["result"]
    out.update({
        f"{prefix}_sample_id": best_tracker["sample_id"],
        f"{prefix}_value": best_tracker["value"],
        f"{prefix}_V_tank_h": r["V_tank_h"],
        f"{prefix}_EP_max": r["EP_max"],
        f"{prefix}_f": r["f"],
        f"{prefix}_B_max": r["B_max"],

        f"{prefix}_CAPEX": r["CAPEX"],
        f"{prefix}_C_tank": r["C_tank"],
        f"{prefix}_C_htf": r["C_htf"],
        f"{prefix}_C_eh": r["C_eh"],
        f"{prefix}_C_HX": r["C_HX"],
        f"{prefix}_C_Re": r["C_Re"],
        f"{prefix}_C_MEB": r["C_MEB"],

        f"{prefix}_base_opex_annual": r["base_opex_annual"],
        f"{prefix}_tes_opex_annual": r["tes_opex_annual"],
        f"{prefix}_base_totex": r["base_totex"],
        f"{prefix}_tes_totex": r["tes_totex"],
        f"{prefix}_totex_saving": r["totex_saving"],
        f"{prefix}_base_lcomeoh": r["base_lcomeoh"],
        f"{prefix}_tes_lcomeoh": r["tes_lcomeoh"],
        f"{prefix}_lcomeoh_saving": r["lcomeoh_saving"],

        f"{prefix}_objective_opex": r["objective_opex"],
        f"{prefix}_objective_totex": r["objective_totex"],
        f"{prefix}_objective_lcomeoh": r["objective_lcomeoh"],

        f"{prefix}_unserved_MWh": r["unserved_MWh"],
        f"{prefix}_state_violation": r["state_violation"],
        f"{prefix}_h2_violation": r["h2_violation"],
        f"{prefix}_penalty": r["penalty"],
        f"{prefix}_feasible": r["feasible"],
    })
    return out


def make_json_safe(obj):
    """
    Converts numpy and boolean types to normal Python types so they can be written to JSON.
    Arrays/history are intentionally excluded from checkpoint JSON files.
    """
    if isinstance(obj, dict):
        safe = {}
        for k, v in obj.items():
            if k == "history":
                continue
            safe[k] = make_json_safe(v)
        return safe
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    return obj


def strip_history(result):
    """
    The yearly time histories are useful for final plotting but too large for the Monte Carlo archive.
    This function removes them before saving/storing results.
    """
    clean = result.copy()
    clean.pop("history", None)
    return clean


def sample_designs(bounds, n_samples, seed):
    """
    Pre-generates all Monte Carlo guesses in the main process.
    This makes the run reproducible even when multiprocessing returns results out of order.
    """
    rng = np.random.default_rng(seed)
    var_names = list(bounds.keys())
    lb = np.array([bounds[name][0] for name in var_names], dtype=float)
    ub = np.array([bounds[name][1] for name in var_names], dtype=float)
    samples = rng.uniform(lb, ub, size=(n_samples, len(var_names)))
    return var_names, samples


def evaluate_design_task(task):
    """
    Worker wrapper used by multiprocessing.Pool.
    A task contains one sampled design and returns one evaluated result.
    """
    sample_id, x, life_yr = task
    result = evaluate_design(
        x,
        life_yr,
        objective_mode=None,
        save_history=False
    )
    result = strip_history(result)
    result["sample_id"] = int(sample_id)
    return result


def raw_metric_text(result, objective_mode):
    mode = normalize_objective_mode(objective_mode)
    if mode == "opex":
        return f"raw OPEX={result['tes_opex_annual']:,.2f} DKK/y"
    if mode == "totex":
        return f"raw TOTEX={result['tes_totex']:,.2f} DKK"
    if mode == "lcomeoh":
        return f"raw LCOMeOH={result['tes_lcomeoh']:,.2f} DKK/t"
    return ""


def format_best_result(best_tracker, objective_mode):
    """
    Short one-line text for progress printouts and checkpoint text files.
    The value shown first is the penalized objective value used for ranking.
    """
    if best_tracker["result"] is None:
        return "No result yet"

    mode = normalize_objective_mode(objective_mode)
    r = best_tracker["result"]
    return (
        f"sample={best_tracker['sample_id']} | "
        f"penalized objective={best_tracker['value']:,.2f} {objective_unit(mode)} | "
        f"{raw_metric_text(r, mode)} | "
        f"V={r['V_tank_h']:.2f} m3 | "
        f"EP={r['EP_max'] / 1e6:.3f} MW | "
        f"f={r['f']:.4f} | "
        f"B={r['B_max'] / 1000:.2f} t | "
        f"LCOMeOH={r['tes_lcomeoh']:.2f} DKK/t | "
        f"TOTEX={r['tes_totex']:,.0f} DKK | "
        f"OPEX={r['tes_opex_annual']:,.0f} DKK/y | "
        f"penalty={r['penalty']:,.2f} | "
        f"feasible={r['feasible']}"
    )


def print_progress(completed, n_samples, feasible_count, best_opex, best_totex, best_lcomeoh, life_yr, elapsed_s):
    """
    Prints progress and the current best result for all three penalized objectives.
    flush=True is important: it makes sure the text is actually written immediately.
    """
    print("\n----- MONTE CARLO PROGRESS -----", flush=True)
    print(f"Time              : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("Tracked objectives: OPEX, TOTEX, LCOMeOH", flush=True)
    print(f"Lifetime          : {life_yr} y", flush=True)
    print(f"Completed guesses : {completed:,}/{n_samples:,}", flush=True)
    print(f"Feasible guesses  : {feasible_count:,}", flush=True)
    print(f"Runtime so far    : {elapsed_s:.1f} s", flush=True)
    print(f"Best OPEX         : {format_best_result(best_opex, 'opex')}", flush=True)
    print(f"Best TOTEX        : {format_best_result(best_totex, 'totex')}", flush=True)
    print(f"Best LCOMeOH      : {format_best_result(best_lcomeoh, 'lcomeoh')}", flush=True)
    print("--------------------------------\n", flush=True)


def build_summary_row(
    life_yr,
    n_samples,
    completed,
    feasible_count,
    best_opex,
    best_totex,
    best_lcomeoh,
):
    summary_row = {
        "objective_tracking": "all_penalized_objectives",
        "life_yr": int(life_yr),
        "n_samples": int(n_samples),
        "completed_samples": int(completed),
        "feasible_count": int(feasible_count),
        "feasible_fraction": feasible_count / max(completed, 1),
    }
    summary_row.update(flatten_best("best_penalized_opex", best_opex))
    summary_row.update(flatten_best("best_penalized_totex", best_totex))
    summary_row.update(flatten_best("best_penalized_lcomeoh", best_lcomeoh))
    return summary_row


def write_checkpoint(
    output_dir,
    life_yr,
    archive_rows,
    summary_row,
    best_opex,
    best_totex,
    best_lcomeoh,
    completed,
    final=False,
):
    """
    Writes the current Monte Carlo state to disk.
    If the computer crashes, these files contain all completed guesses and the best penalized design so far for all three objectives.
    """
    os.makedirs(output_dir, exist_ok=True)
    suffix = f"all_objectives_life{int(life_yr)}"

    archive_file = os.path.join(output_dir, f"mc_checkpoint_archive_{suffix}.csv")
    summary_file = os.path.join(output_dir, f"mc_checkpoint_summary_{suffix}.csv")
    best_json_file = os.path.join(output_dir, f"mc_checkpoint_best_{suffix}.json")
    best_txt_file = os.path.join(output_dir, f"mc_checkpoint_best_{suffix}.txt")

    if archive_rows:
        archive_df = pd.DataFrame(archive_rows)
        archive_df.to_csv(archive_file, index=False)

    pd.DataFrame([summary_row]).to_csv(summary_file, index=False)

    best_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "final": bool(final),
        "completed_samples": int(completed),
        "objective_tracking": "all_penalized_objectives",
        "life_yr": int(life_yr),
        "best_penalized_opex": make_json_safe(best_opex),
        "best_penalized_totex": make_json_safe(best_totex),
        "best_penalized_lcomeoh": make_json_safe(best_lcomeoh),
    }

    with open(best_json_file, "w", encoding="utf-8") as f_json:
        json.dump(best_payload, f_json, indent=4)

    with open(best_txt_file, "w", encoding="utf-8") as f_txt:
        f_txt.write("===== MONTE CARLO CHECKPOINT =====\n")
        f_txt.write(f"Timestamp         : {best_payload['timestamp']}\n")
        f_txt.write(f"Final             : {final}\n")
        f_txt.write("Tracked objectives: OPEX, TOTEX, LCOMeOH\n")
        f_txt.write(f"Lifetime          : {life_yr} y\n")
        f_txt.write(f"Completed guesses : {completed}\n\n")
        f_txt.write("Best penalized OPEX objective:\n")
        f_txt.write(format_best_result(best_opex, "opex") + "\n\n")
        f_txt.write("Best penalized TOTEX objective:\n")
        f_txt.write(format_best_result(best_totex, "totex") + "\n\n")
        f_txt.write("Best penalized LCOMeOH objective:\n")
        f_txt.write(format_best_result(best_lcomeoh, "lcomeoh") + "\n")

    return archive_file, summary_file, best_json_file, best_txt_file


def run_monte_carlo_for_lifetime_parallel(
    life_yr,
    bounds,
    n_samples,
    seed=42,
    n_workers=8,
    report_every=100,
    checkpoint_every=100,
    chunksize=8,
    output_dir="montecarlo_outputs",
    verbose=True,
):
    """
    Parallel Monte Carlo runner.

    Main features:
    1) Uses multiprocessing.Pool to evaluate guesses on several CPU cores.
    2) Tracks OPEX, TOTEX and LCOMeOH penalized objectives at the same time.
    3) Prints the current best result for all three objectives after every report_every completed guesses.
    4) Writes checkpoint CSV/JSON/TXT files after every checkpoint_every completed guesses.
    """
    n_workers = max(1, min(int(n_workers), os.cpu_count() or 1))
    report_every = max(1, int(report_every))
    checkpoint_every = max(1, int(checkpoint_every))
    chunksize = max(1, int(chunksize))

    _, samples = sample_designs(bounds, n_samples, seed)

    tasks = (
        (i + 1, samples[i], int(life_yr))
        for i in range(n_samples)
    )

    best_opex = initialize_best_tracker()
    best_totex = initialize_best_tracker()
    best_lcomeoh = initialize_best_tracker()

    archive_rows = []
    feasible_count = 0
    completed = 0
    t0 = timer.time()

    if verbose:
        print("\n===== STARTING PARALLEL MONTE CARLO =====", flush=True)
        print("Tracked objectives: OPEX, TOTEX, LCOMeOH", flush=True)
        print(f"Lifetime       : {life_yr} y", flush=True)
        print(f"Samples        : {n_samples:,}", flush=True)
        print(f"CPU workers    : {n_workers}", flush=True)
        print(f"Report every   : {report_every:,} guesses", flush=True)
        print(f"Checkpoint every: {checkpoint_every:,} guesses", flush=True)
        print(f"Output folder  : {os.path.abspath(output_dir)}\n", flush=True)

    try:
        with mp.Pool(processes=n_workers) as pool:
            for result in pool.imap_unordered(evaluate_design_task, tasks, chunksize=chunksize):
                completed += 1
                archive_rows.append(result)

                if result["feasible"]:
                    feasible_count += 1

                # The trackers below are no longer "best feasible" designs.
                # They are the best penalized objective values, matching the PSO-style objective comparison.
                update_best_tracker(best_opex, result, "objective_opex", result["sample_id"], require_feasible=False)
                update_best_tracker(best_totex, result, "objective_totex", result["sample_id"], require_feasible=False)
                update_best_tracker(best_lcomeoh, result, "objective_lcomeoh", result["sample_id"], require_feasible=False)

                should_report = (completed % report_every == 0) or (completed == n_samples)
                should_checkpoint = (completed % checkpoint_every == 0) or (completed == n_samples)

                if should_report and verbose:
                    elapsed_s = timer.time() - t0
                    print_progress(
                        completed=completed,
                        n_samples=n_samples,
                        feasible_count=feasible_count,
                        best_opex=best_opex,
                        best_totex=best_totex,
                        best_lcomeoh=best_lcomeoh,
                        life_yr=life_yr,
                        elapsed_s=elapsed_s,
                    )

                if should_checkpoint:
                    summary_row = build_summary_row(
                        life_yr=life_yr,
                        n_samples=n_samples,
                        completed=completed,
                        feasible_count=feasible_count,
                        best_opex=best_opex,
                        best_totex=best_totex,
                        best_lcomeoh=best_lcomeoh,
                    )
                    write_checkpoint(
                        output_dir=output_dir,
                        life_yr=life_yr,
                        archive_rows=archive_rows,
                        summary_row=summary_row,
                        best_opex=best_opex,
                        best_totex=best_totex,
                        best_lcomeoh=best_lcomeoh,
                        completed=completed,
                        final=False,
                    )

    except KeyboardInterrupt:
        print("\nRun interrupted by user. Writing emergency checkpoint...", flush=True)
        summary_row = build_summary_row(
            life_yr=life_yr,
            n_samples=n_samples,
            completed=completed,
            feasible_count=feasible_count,
            best_opex=best_opex,
            best_totex=best_totex,
            best_lcomeoh=best_lcomeoh,
        )
        write_checkpoint(
            output_dir=output_dir,
            life_yr=life_yr,
            archive_rows=archive_rows,
            summary_row=summary_row,
            best_opex=best_opex,
            best_totex=best_totex,
            best_lcomeoh=best_lcomeoh,
            completed=completed,
            final=False,
        )
        raise

    except Exception:
        print("\nRun crashed. Writing emergency checkpoint...", flush=True)
        print(traceback.format_exc(), flush=True)
        summary_row = build_summary_row(
            life_yr=life_yr,
            n_samples=n_samples,
            completed=completed,
            feasible_count=feasible_count,
            best_opex=best_opex,
            best_totex=best_totex,
            best_lcomeoh=best_lcomeoh,
        )
        write_checkpoint(
            output_dir=output_dir,
            life_yr=life_yr,
            archive_rows=archive_rows,
            summary_row=summary_row,
            best_opex=best_opex,
            best_totex=best_totex,
            best_lcomeoh=best_lcomeoh,
            completed=completed,
            final=False,
        )
        raise

    archive_df = pd.DataFrame(archive_rows)
    archive_df = archive_df.sort_values("sample_id").reset_index(drop=True)

    summary_row = build_summary_row(
        life_yr=life_yr,
        n_samples=n_samples,
        completed=completed,
        feasible_count=feasible_count,
        best_opex=best_opex,
        best_totex=best_totex,
        best_lcomeoh=best_lcomeoh,
    )

    write_checkpoint(
        output_dir=output_dir,
        life_yr=life_yr,
        archive_rows=archive_rows,
        summary_row=summary_row,
        best_opex=best_opex,
        best_totex=best_totex,
        best_lcomeoh=best_lcomeoh,
        completed=completed,
        final=True,
    )

    return {
        "summary_row": summary_row,
        "archive": archive_df,
        "best_penalized_opex": best_opex,
        "best_penalized_totex": best_totex,
        "best_penalized_lcomeoh": best_lcomeoh,
    }


def print_one_best_penalized_design(summary_df, mode, prefix):
    """
    Prints a detailed final block for the best penalized design of one objective.
    If several lifetimes are used, the best lifetime is selected separately for each objective.
    """
    value_col = f"{prefix}_value"
    valid = summary_df.dropna(subset=[value_col])
    if valid.empty:
        print(f"\n===== BEST PENALIZED {mode.upper()} DESIGN =====")
        print(f"No Monte Carlo sample found for {mode}.")
        return

    best_idx = valid[value_col].idxmin()
    best_row = summary_df.loc[best_idx]
    best_life = int(best_row["life_yr"])

    best_x = np.array([
        best_row[f"{prefix}_V_tank_h"],
        best_row[f"{prefix}_EP_max"],
        best_row[f"{prefix}_f"],
        best_row[f"{prefix}_B_max"],
    ], dtype=float)

    best_detailed = evaluate_design(
        best_x,
        best_life,
        objective_mode=mode,
        save_history=True
    )

    objective_key = f"objective_{normalize_objective_mode(mode)}"

    print(f"\n===== BEST PENALIZED {mode.upper()} DESIGN =====")
    print(f"life_yr              = {best_life}")
    print(f"sample_id            = {int(best_row[f'{prefix}_sample_id'])}")
    print(f"V_tank_h             = {best_detailed['V_tank_h']:.5f} m^3")
    print(f"EP_max               = {best_detailed['EP_max'] / 1e6:.5f} MW")
    print(f"f                    = {best_detailed['f']:.5f}")
    print(f"B_max                = {best_detailed['B_max'] / 1000:.5f} t")
    print(f"CAPEX                = {best_detailed['CAPEX']:.2f} DKK")
    print(f"TES OPEX             = {best_detailed['tes_opex_annual']:.2f} DKK/y")
    print(f"TES TOTEX            = {best_detailed['tes_totex']:.2f} DKK")
    print(f"TES LCOMeOH          = {best_detailed['tes_lcomeoh']:.2f} DKK/t")
    print(f"TOTEX saving         = {best_detailed['totex_saving']:.2f} DKK")
    print(f"LCOMeOH saving       = {best_detailed['lcomeoh_saving']:.2f} DKK/t")
    print(f"Unserved heat        = {best_detailed['unserved_MWh']:.6f} MWh")
    print(f"State violation      = {best_detailed['state_violation']:.6e}")
    print(f"H2 violation         = {best_detailed['h2_violation']:.6e}")
    print(f"Penalty              = {best_detailed['penalty']:.2f} DKK")
    print(f"Penalized objective  = {best_detailed[objective_key]:.2f} {objective_unit(mode)}")
    print(f"Feasible             = {best_detailed['feasible']}")


def print_final_best_designs(summary_df):
    """
    Prints final summaries for all three objectives.
    These are penalized-objective winners, not best-feasible-only winners.
    """
    print_one_best_penalized_design(summary_df, "opex", "best_penalized_opex")
    print_one_best_penalized_design(summary_df, "totex", "best_penalized_totex")
    print_one_best_penalized_design(summary_df, "lcomeoh", "best_penalized_lcomeoh")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_summary_rows = []
    all_archives = []

    t0 = timer.time()

    for life_yr in life_vec:
        mc_out = run_monte_carlo_for_lifetime_parallel(
            life_yr=life_yr,
            bounds=bounds,
            n_samples=N_SAMPLES,
            seed=SEED + int(life_yr),
            n_workers=N_WORKERS,
            report_every=REPORT_EVERY,
            checkpoint_every=CHECKPOINT_EVERY,
            chunksize=CHUNKSIZE,
            output_dir=OUTPUT_DIR,
            verbose=True,
        )

        all_summary_rows.append(mc_out["summary_row"])
        all_archives.append(mc_out["archive"])

    summary_df = pd.DataFrame(all_summary_rows)
    archive_df = pd.concat(all_archives, ignore_index=True)

    elapsed = timer.time() - t0

    summary_file = os.path.join(OUTPUT_DIR, "mc_summary_all_objectives.csv")
    archive_file = os.path.join(OUTPUT_DIR, "mc_archive_all_objectives.csv")

    summary_df.to_csv(summary_file, index=False)
    archive_df.to_csv(archive_file, index=False)

    print("\n===== MONTE CARLO SUMMARY =====")
    print(summary_df)
    print(f"\nTotal runtime: {elapsed:.1f} s")

    print("\nWorking directory:")
    print(os.getcwd())

    print("\nFinal summary path:")
    print(os.path.abspath(summary_file))
    print("Exists?", os.path.exists(summary_file))

    print("\nFinal archive path:")
    print(os.path.abspath(archive_file))
    print("Exists?", os.path.exists(archive_file))

    print_final_best_designs(summary_df)


if __name__ == "__main__":
    # Required for Windows multiprocessing.
    mp.freeze_support()
    main()
