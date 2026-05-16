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

# Hourly day-ahead electricity prices from 2024 [DKK/MWh] used as the external economic input
# to the operational strategy. These prices determine when it is attractive to charge
# the TES with the electric heater and when direct electric operation should be avoided.

E_prices = df["SpotPriceDKK"].astype(float).tolist()# Number of simulation time steps equals the number of available electricity price points.
# This therefore sets the full simulated time horizon.

n_steps = len(E_prices)

sph=60*60 #hours to seconds conversion factor
dt=1.0 # simulation time step [h]; here 1 hour to match the electricity price data resolution
dts=dt*sph  # simulation time step in seconds, used in mass and energy balance updates


# Physics
# Design Input conditions:
EP_max = 3.26461e6 #[W] electric heater
f = 1.0 # Reactor scaling factor in multiples of the base case reactor. (mass flow and steam output will scale linearly with this factor)
B_max = 79.04545e3 # MeOH buffer mass capacity [kg]
V_tank_h = 1120.31750 # [m^3] Volume of the hot tank
life_yr = 20 # Economic lifetime used for cumulative cost comparison [years].
#mass flows:
#MeOH mf
# These values were reported as kg per hour and are converted to kg/s
Pure_Me_mf = 6142.23 /sph #Chemical Grade Methanol distilled [kg/s] (constant)
Di_Me_mf = 9688.8/sph # Raw Methanol processing from the Distillation in [kg/s] (constant)
Re_Me_mf = Di_Me_mf * f # Raw maximum Methanol mass outflow from the Reactor in [kg/s]

#Steam mf [kg/s]
FG_steam = (532.3 * f + 143.1226) / sph #Flue Gas(FG) mf (FG when reactor is OFF is not being used)
FG_steam0 = (532.3 + 143.1226) / sph # unscaled Flue Gas mf (FG when reactor is OFF is not being used)
Re_steam = (4350.3 / sph) * f + FG_steam #Steam mf from Reactor.
Re_steam0 = (4350.3 / sph) + FG_steam0 # unscaled Steam mf from Reactor.
Di_steam = 7424.2/sph # Required distillation 180C steam mf.
# Energi
step = 0.4 # rate the reactor can change every hour
#T=180C
hfg_180 = 2014e3 #latent enthalpy from EES library
Q_Di = Di_steam * hfg_180 #Distillation steam duty [W]
#T=247C
hfg_247 = 1731e3 #latent enthalpy from EES library
Q_Re = Re_steam*hfg_247 #Nominal Latent Energy flow from reactor [W] 
# Q_Re includes the recovered energy from the distillation flue gasses, which should remain constant but will be scaled together -
# with the other energyflows from the reactor. This won't change the owerall picture because the energy from the distillation FGs - 
# make out a small fraction only
Q_Re0 = Re_steam0*hfg_247 #Unscaled Latent Energy flow from reactor [W] (used for base case calculations)
#HTF:Therminol 55
htf_rho_h = 719 #density hot [kg/m^3] (240C)
htf_rho_c = 755 #density cold [kg/m^3] (190C)
htf_cp_c = 2.51e3 #specific heat capacity, cold [J/(kg K)] (190C)
htf_cp_h = 2.68e3 #specific heat capacity, hot [J/(kg K)] (240C)
htf_cp_avg = (htf_cp_c + htf_cp_h) / 2 #average Cp
vol_heat_cap = htf_cp_avg*htf_rho_h #Volumetric heat capacity [J/(m^3 K)] (HOT)
dT= 240 - 190 # Temperature difference between the hot and cold tanks.

E_TES_max = V_tank_h * vol_heat_cap * dT # Maximum energy the TES can hold [J]

# ----Electrolyser ----
#Data from Deshanya Naidoo master thesis on PEM electrolizer loads and efficiencies
load = [
0.09779966,0.119017634,0.1405943,0.16250595,0.184734857,0.207267264,0.230092176,0.253200611,0.276585088,0.30023928,0.324157767,0.348335854,0.372769433,0.39745488,0.422388976,0.44756884,0.472991879,0.498655749,0.524558319,0.550697641,0.577071933,0.603679553,0.630518987,0.657588833,0.684887788,0.712414639,0.740168257,0.768147582,0.796351622,0.824779445,0.853430175,0.882302983,0.91139709,0.940711755,0.97024628,1.0
]

eta = [
0.447328054,0.480596789,0.506721544,0.527523448,0.544268074,0.55785959,0.568959552,0.578062138,0.585543253,0.591693441,0.596740482,0.600865228,0.604212908,0.606901356,0.609027063,0.610669721,0.611895654,0.612760453,0.61331102,0.61358716,0.613622845,0.61344722,0.613085403,0.612559142,0.611887344,0.611086509,0.610171088,0.609153784,0.608045791,0.606857012,0.605596224,0.604271232,0.602888991,0.601455714,0.599976961,0.598457723
]

load_points = np.array(load)
eta_points = np.array(eta)

eta_func = interp1d(load_points, eta_points, kind='linear', fill_value="extrapolate") # continous function from data points is made

LHV_h2=33.33 #Lower Heating Value for hydrogen [kWh/kg]
H2_mf_nom=1168.7 * f# H2 consuption by reactor at 100% and the maximum possible output of electrolyser[kg/h] (Electrolyser sized to cover full-load reactor H₂ demand)
B_h2_max = H2_mf_nom * 9 #Hours of H2 buffer

eta_nom = eta[-1] # efficiency at 100% load
P_nom = 1.5*H2_mf_nom * LHV_h2 /eta_nom #[kW] (equation from Deshanya Naidoo master thesis) multiplied with a factor to allow for fast electrolysis during cheap hours.

#Price logic:
# f_charge compares the average duty, that the TES should provide (Q_Di-Q_Re0) to the rate that the TES can be charged with (EP_max)
# It is a fraction of time that the Electric heater/charger should be on and running at 100%
f_charge = (Q_Di-Q_Re0) / EP_max
# h_charge converts this to an hourly amount per day the electric heater should run
h_charge = f_charge * 24 
# TES_cap expresses TES capacity expressed as hours it can cover the full distillation duty
# The stored energy is divided by the constant distillation duty(converted to J/h).
TES_cap = E_TES_max / (Q_Di *sph)


# ---- CAPEX calculations ----
EUR_to_DKK = 7.47           # [DKK/EUR]
USD_to_DKK = 6.3806         # [DKK/USD]
CEPCI_now = 800.0           # [-] change if another CEPCI year is used
CEPCI_2004 = 444.2
CEPCI_2009 = 521.9          # [-]
CEPCI_2017 = 567.5

# --- Base case ---
# Electric heater:
# Specific installed cost assumption for an electric heater [EUR/MW].
C0_eh = 200e3

# Total electric heater CAPEX in the base case [EUR].
# A factor of 2 is used here because the installed heater capacity is assumed to be 2 MW,
# which is slightly above the ~1.76 MW required to fully cover the distillation duty.
C0_EH_EUR = C0_eh * 2

# Electric heater CAPEX converted to DKK.
C0_EH = C0_EH_EUR * EUR_to_DKK

# Reactor:
# Fixed CAPEX assumption for the methanol reactor section [DKK],
# based on the referenced AAU source.
C0_RE = 7.47*2502000*(9.7*0.63/4.8)**0.8 # 0.63 represents the %63 methanol content after reactor

# Total base-case CAPEX [DKK].
C0 = C0_EH + C0_RE


# --- Base-case OPEX ---
# Net electric heater duty required in the base case [MW].
# This is the distillation heat demand minus the reactor heat contribution.
Q_EH = (Q_Di - Q_Re0) / 1e6

# Annual electricity operating cost [DKK] for the base case.
# The heater is assumed to run continuously at the required duty,
# and hourly electricity prices are applied over the full simulation period.
OPEX_y = 0
for n in range(n_steps):
    current_price = E_prices[n]
    cost_h = current_price * Q_EH
    OPEX_y += cost_h

# Average electricity price weighted by the constant heater demand [DKK/MWh].
# Since Q_EH is constant, this becomes equivalent to the average electricity price over the period.
avg_cost = (OPEX_y / Q_EH) / n_steps


# Lifetime electricity operating cost [DKK], assuming the simulated year is representative.
life_opex = life_yr * OPEX_y

# Total lifetime cost for the base case [DKK].
life_cost = life_opex + C0

# --- TES Case ---:
# Tanks:
# Reference cost for one storage tank system taken from "Techno-economic analysis of two-tank and packed-bed rock thermal
# energy storages for foil-based concentrating solar collector driven cogeneration plants" (Desai, Haglind)
C_0 = 7932160 *EUR_to_DKK* (CEPCI_now / CEPCI_2004)
V_tank_0= 30844      # Reference tank volume [m^3]
e_t=0.85             # Tank cost scaling exponent
# Total tank cost [DKK].
#cold tank volume is: hot tank volume multiplied by a factor to take the higher density into account
C_t = C_0 * (V_tank_h / V_tank_0)**e_t + C_0 * (((htf_rho_h/htf_rho_c) *V_tank_h) / V_tank_0)**e_t

#Therminol 55 (HTF)
EUR_p_kg = 2.7 *(CEPCI_now / CEPCI_2017)# Assumed HTF price [EUR/kg]
# HTF mass is estimated from the hot-tank volume and HTF density at hot conditions.
# This assumes the required HTF inventory scales directly with tank volume.
m_htf= htf_rho_h * V_tank_h
C_htf = m_htf * EUR_p_kg *EUR_to_DKK # Total HTF cost [DKK].

# Electric heater
# Heater cost is scaled linearly with installed electric power, using the same specific cost
# assumption as in the base case.
C_eh = (EP_max / 1e6) * C0_eh * EUR_to_DKK

# Heat exchanger CAPEX
# SAM reference: Power Plant - Solar Steam Generator Equipment
C_HX_ref = 5.946e6          # [USD_2009]
P_gross_ref = 110.0e6       # [MW_e]
eta_rankine = 0.38          # [-] assumed Rankine cycle efficiency
e_HX = 0.8                  # [-] SAM scaling exponent

# Reference steam generator thermal duty
Q_HX_ref = P_gross_ref / eta_rankine      # [MW_th]
# Main TES discharge heat exchanger cost
C_HX_2009_USD = C_HX_ref * (Q_Di / Q_HX_ref) ** e_HX
C_HX_main = (C_HX_2009_USD* (CEPCI_now / CEPCI_2009)* USD_to_DKK)

# An additional smaller HX is needed for reactor heat recovery.
# Instead of modelling this HX separately, the total HX CAPEX is rounded up.
C_HX_int = 3.0e6                          # [DKK]
C_HX = C_HX_int

# Scaled Reactor
e_Re=0.7 # Economic scaling exponent for reactor cost
# Reactor cost is scaled from the base-case reactor cost using the throughput factor f.
C_Re = C0_RE * f**e_Re

# Methanol buffer tank:
rho = 880                 # Assumed density of 63% crude methanol [kg/m^3]
V = B_max / rho           # Required buffer volume [m^3]

# Empirical cost correlation for a 304 stainless steel storage tank [EUR].
C_MEB_EUR = 800 * V**0.98

# Methanol buffer cost converted to DKK.
C_MEB = C_MEB_EUR * EUR_to_DKK

# Final CAPEX for the TES-integrated case [DKK].
CAPEX = C_t + C_htf + C_eh + C_HX + C_Re + C_MEB

# ---- Initial system conditions and KPI storage ----

# Initial buffer fill levels, expressed as fraction of maximum buffer capacity.
# Starting above zero avoids beginning from a completely empty and artificially restrictive state.
B = 0.3       # Initial methanol buffer level [-]
B_h2 = 0.3    # Initial hydrogen buffer level [-]

# Initial operating states.
# These are starting guesses/initial conditions for the dynamic simulation before the rule-based logic updates them.
load_f = 0.0  # Initial electrolyser load [-]
Pel = 0.0     # Initial electric heater load [W]
Me_Re = 0.5   # Initial actual reactor load [-]
MeRe = Di_Me_mf *0.5    # Initial desired reactor load [-]

# Initial thermal energy storage state of charge.
SOC = 0.3     # Initial TES state of charge [-]

# Initial electricity price acceptance flag.
# This will later be updated by the control logic depending on whether the current electricity price is favourable.
Pacc = False

# Running cost and electricity-use counters.
cost = 0
Pel_use = 0

# Empty time-series arrays for storing the simulated system trajectory.
TES_SOC   = np.empty(n_steps)                # TES state of charge over time
Me_B      = np.empty(n_steps)                # Methanol buffer level over time
H2_B      = np.empty(n_steps)                # Hydrogen buffer level over time
Re        = np.empty(n_steps)                # Reactor load over time
Ell       = np.empty(n_steps)                # Electrolyser load over time
Pel_l     = np.empty(n_steps)                # Electric heater load over time
Price_acc = np.empty(n_steps, dtype=bool)    # Electricity price acceptance signal over time
tot_cost  = np.empty(n_steps)                # Accumulated operating cost over time
tot_Pel_use = np.empty(n_steps)              # Accumulated electricity use over time

# Time vector for the simulation.
# One extra element is included so that both the initial time and all subsequent time steps are stored.
time = np.empty(n_steps + 1)
time[0] = 0.0



for n in range(n_steps):
    
    current_price=E_prices[n]
    # Update the daily electricity-price thresholds once every 24 hours.
    # These thresholds are then used for the following day to decide when
    # the TES may be charged and when electricity is considered too expensive.
    if n % 24 == 0:
        # Extract the next 24 hours of electricity prices starting from the current timestep.
        next_day_prices = E_prices[n:n+24]
        # Sort the coming day's prices from cheapest to most expensive.
        # This is used to estimate which hours are likely suitable for charging.
        next_day_prices_sorted = sorted(next_day_prices)
        # Estimate how many low-price charging hours are still needed, corrected for the current TES charge level(SOC).
        # If the TES is already partially charged, fewer cheap charging hours are required.
        # (SOC * E_TES_max / (EP_max * sph)) are the charging hours already stored in the TES
        h_corrected = math.ceil(h_charge - SOC * E_TES_max / (EP_max * sph) - 1)
        h_corrected = max(0, h_corrected)
        # The low-price threshold is chosen as the price corresponding to the required number
        # of charging hours in the sorted daily price profile.
        P_low = next_day_prices_sorted[h_corrected]
        # A price band is introduced to avoid frequent switching around a single threshold.
        # The upper threshold is set above P_low by a margin defined by 25% of the daily price span.
        margin = 0.25 * (max(next_day_prices_sorted) - min(next_day_prices_sorted))
        P_high = P_low + margin
        # If the entire day is expensive and the TES contains enough usable energy to cover
        # more than one day of operation, charging is skipped deliberately.
        if P_low > 700 and (SOC-0.1)*TES_cap > 24: # condition that skips expensive days if TES is sized for it and charged
            P_low,P_high = 0,1

    # Hysteresis-based price acceptance logic:
    # - electricity is accepted when current price is below the low threshold
    # - electricity is rejected when current price is above the high threshold
    # - between the two limits, the previous decision is kept
    if current_price >= P_high:
        Pacc = False
    elif current_price <= P_low:
        Pacc = True

    # --- Electrolyser control logic ---
    # The hydrogen buffer is used to decouple hydrogen production from reactor demand.
    # The electrolyser is therefore mainly controlled by a combination of:
    # 1) hydrogen buffer level, and
    # 2) current electricity price relative to the daily thresholds.
        
    if B_h2>=0.95 :     # If the H2 buffer is almost full, stop hydrogen production to avoid overfilling.
        load_f = 0.0
    # If the buffer is below the upper control band, the electrolyser is allowed to respond
    # to electricity price and low-buffer conditions.
    elif B_h2<=0.9:
        if current_price <= P_low or B_h2<=0.15:  # Run at full load if electricity is cheap, or if the H2 buffer is critically low.
                load_f = 1.0
        # If the buffer is already at a moderate level, turn off electrolyser when price is unfavorable.
        # Between P_low and P_high, the load is ramped linearly from 1 to 0 in order to avoid
        # purely binary ON/OFF operation and instead represent partial-load flexibility.
        elif B_h2>=0.3: 
            if current_price >= P_high:
                load_f = 0.0
            else:
                load_f = 1 - (current_price - P_low) / (P_high - P_low)
        else:
            load_f = load_f
    # In the intermediate buffer region, keep the previous electrolyser load.
    else:
        load_f = load_f

    load_f = max(0.0, min(1.0, load_f))  # Limit electrolyser load to the physically meaningful interval [0,1].
    
    # Electrolyser efficiency is evaluated as a function of part-load.
    # This allows hydrogen production to reflect the lower/higher efficiency associated
    # with off-design operation instead of assuming constant nominal efficiency.
    eta_load = float(eta_func(load_f))
    
    P_stack = load_f * P_nom    # Electrical input power to the electrolyser [W]
    h2_mf = P_stack * eta_load / LHV_h2     # Hydrogen mass flow produced by the electrolyser [kg/s].

    e_comp = 4 * (1000 * 3600) # compressor work, 4kWh per kg h2, from Deshanya Naidoo Thesis.
    P_comp = h2_mf * e_comp
    P_total = P_stack + P_comp # total power consumption of the electrolysis in [W]
    # --- Desired reactor  logic ---
    # The reactor setpoint is chosen to balance 3 competing objectives:
    # 1) avoid overfilling/depleting the methanol buffer,
    # 2) avoid overfilling/depleting the H2 buffer
    # 3) support the distillation duty when TES charge is low.
    if B>=0.9:       # If the methanol buffer is nearly full, reduce reactor production to a low level
        MeRe=Di_Me_mf *0.5
    # Run the reactor at full production when:
        # - the hydrogen buffer is very full and methanol storage still has room, or
        # - the methanol buffer is critically low and needs replenishment.
    elif (B_h2>=0.9 and B<0.8) or B<=0.2 :
        MeRe=Re_Me_mf
    # If the TES is close to empty, prioritise reactor operation (provided enough H2 is available),
    # since reactor operation will relieve thermal reliance on TES discharge.
    elif SOC <= 0.15 and  B<0.8 and B_h2>=0.3:
        MeRe=Re_Me_mf
    else:
        # In normal operation, if the H2 buffer is much fuller than the methanol buffer,
        # increase reactor troughput to convert stored H2 into methanol.
        if (B_h2-B) > 0.45:
            MeRe=Re_Me_mf
        # If the methanol buffer is much fuller than the H2 buffer,
        # reduce reactor troughput to avoid further methanol accumulation and to facilitate H2 buffer recovery.
        elif (B-B_h2) > 0.45:
            MeRe=Di_Me_mf *0.5
        # If the two buffers are reasonably balanced and the methanol buffer is at a safe level,
        # let the electricity-price signal influence reactor operation.
        elif abs(B-B_h2)<= 0.2 and B>=0.35:
            # When electricity is considered acceptable/cheap, allow higher reactor throughput.
            if Pacc == True:
                MeRe=Di_Me_mf
            # When electricity is not acceptable/cheap, reduce reactor throughput to conserve H2, which only gets replenished when price is acceptable.
            if Pacc == False:
                MeRe=Di_Me_mf *0.5

    
    Me_Re_De = MeRe/Re_Me_mf # Convert desired methanol production rate to a normalized reactor load (0 to 1).

    # Prevent unnecessary overproduction of reactor steam when the TES is already almost full.
    # If storage is nearly saturated, the desired reactor load is capped so that reactor heat
    # does not exceed the distillation heat demand. This avoids producing surplus reactor heat
    # that cannot be usefully stored.
    # (This can be removed if excess reactor steam is allowed to be discarded or ignored.)
    if SOC > 0.95 and Me_Re_De > (Q_Di / Q_Re):
        Me_Re_De = (Q_Di / Q_Re) # Desired state should be distillation duty fraction

    # --- Simple reactor thermal inertia / ramp-rate limit ---
    # The actual reactor load is not allowed to jump instantly to the desired setpoint.
    # Instead, it moves gradually with a maximum change of 'step' per timestep,
    # representing simplified thermal inertia and load-change limitations of the reactor system.
    # Me_Re = actual reactor state [0,1] and Me_Re_De = desired reactor state [0,1]
    
    if abs(Me_Re -Me_Re_De) > step:
        if Me_Re>Me_Re_De:
            Me_Re = Me_Re - step
        else:
            Me_Re = Me_Re + step
    else: # If the reactor is already close enough to the desired load, set it directly.
        Me_Re = Me_Re_De

    # Actual reactor heat output [W], after applying the dynamic reactor response.
    Q_Re_d = Q_Re * Me_Re 
    # Actual methanol production rate from the reactor [kg/s], after applying the dynamic reactor response.
    B_mf_Re = Re_Me_mf*(Me_Re) 


        # --- Electric heater control ---
    # The electric heater has two operating roles:
    # 1) charge the TES when electricity is accepted/cheap, and
    # 2) directly cover missing distillation duty when storage is nearly empty
    #    and reactor heat alone is insufficient.
    if Pacc == True and SOC <= 0.95:
        # When electricity is acceptable and TES is not yet full,
        # run the electric heater at full load to charge the TES.
        Pel = 1.0
    elif Pacc == False and SOC > 0.1:
        # When electricity is not acceptable and the TES still contains usable energy,
        # do not use the electric heater.
        Pel = 0.0
    elif Pacc == False and SOC <= 0.1 and Me_Re < (Q_Di / Q_Re):
        # If electricity is expensive but TES is nearly empty and the reactor cant cover the distillation duty, 
        # the heater is allowed to operate only enough to cover the remaining distillation heat deficit
        Pel = (Q_Di / EP_max) - (Q_Re_d / EP_max)
    elif Pacc == True and SOC > 0.95 and Me_Re < (Q_Di / Q_Re):
        # If electricity is cheap but TES is full and the reactor cant cover the distillation duty, 
        # the heater is allowed to operate only enough to cover the remaining distillation heat deficit
        Pel = (Q_Di / EP_max) - (Q_Re_d / EP_max)

    # Restrict heater load to the physical range [0,1].
    Pel = max(0.0, min(1.0, Pel)) 
    # Actual electric-heater heat output [W].
    Q_Pel = EP_max * Pel 


    # --- Feasibility check ---
    # If the TES is nearly empty and the combined reactor + heater heat supply
    # still cannot meet the distillation duty, the operating point is infeasible.
    if SOC <= 0.1 and (Q_Re_d + Q_Pel) < Q_Di-1: # 1 W of tolerance
        print("Warning: Distillation duty not met at day", round(n/24,2),round(Q_Re_d + Q_Pel,0),round(Q_Di,0)) 


        # --- State update ---
    # Update the normalized storage/buffer states using discrete energy and mass balances
    # over the current timestep.
        
    # TES is charged by the electric heater and discharged by the remaining distillation duty not covered by reactor heat.
    SOC += ((Q_Pel - (Q_Di-Q_Re_d)) * dts) / E_TES_max 
    # MeOH Buffer increases with reactor methanol production and decreases with the fixed downstream methanol withdrawal to distillation.
    B += ( (B_mf_Re-Di_Me_mf) * dts) / B_max 
    # H2-Buffer increases with electrolyser H2 production and decreases with reactor H2 consumption.
    B_h2+= ((h2_mf - Me_Re * H2_mf_nom)*dt) / B_h2_max 

    # Restrict all normalized state variables to the physical range [0,1].
    SOC = max(0.0, min(1.0, SOC)) 
    B   = max(0.0, min(1.0, B)) 
    B_h2  = max(0.0, min(1.0, B_h2)) 

    # Accumulate operating cost and electric heater electricity consumption.
    cost += (Q_Pel / 1e6) * dt * current_price
    Pel_use += (Q_Pel / 1e6) * dt

    
        # --- Update Store timestep results ---
    TES_SOC[n] = SOC
    Me_B[n] = B
    H2_B[n] = B_h2
    Re[n] = Me_Re
    Ell[n] = load_f
    Pel_l[n] = Pel
    Price_acc[n] = Pacc
    tot_cost[n] = cost
    tot_Pel_use[n] = Pel_use
    time[n+1] = (n+1)*dt
    




# # --------- %  PLOTTING  % ---------- #

# --------- KPI calculations ----------
total_cost_dkk = tot_cost[-1]
total_el_MWh   = tot_Pel_use[-1]
# print("cost per MWh:", life_opex /(total_el_MWh*life_yr))
# --------- Economic KPIs: Base case vs TES ----------
sim_hours = time[-1]
annual_factor = 8760 / sim_hours

base_opex_annual = OPEX_y * annual_factor
tes_opex_annual  = total_cost_dkk * annual_factor

base_opex_20y = base_opex_annual * life_yr
tes_opex_20y  = tes_opex_annual * life_yr

base_capex = C0
tes_capex  = CAPEX

base_totex_20y = base_capex + base_opex_20y
tes_totex_20y  = tes_capex + tes_opex_20y

totex_saving_20y = base_totex_20y - tes_totex_20y

# --------- Methanol production ----------
# Pure methanol production is assumed constant in the present model,
# so annual production is obtained by scaling the simulated output.
sim_time_s = n_steps * dts
Me_total_tonnes = (Pure_Me_mf * sim_time_s) / 1000.0
Me_annual_tonnes = Me_total_tonnes * annual_factor

# Electricity-only operating cost per tonne for the simulated TES case
cost_per_tonne = total_cost_dkk / max(Me_total_tonnes, 1e-12)

# --------- Annualized CAPEX / LCOMeOH ----------
# Electrolyser CAPEX/OPEX explicitly excluded from this economic scope.
discount_rate = 0.08
crf = discount_rate * (1 + discount_rate)**life_yr / ((1 + discount_rate)**life_yr - 1)

base_capex_annualized = base_capex * crf
tes_capex_annualized  = tes_capex  * crf

base_total_annualized = base_capex_annualized + base_opex_annual
tes_total_annualized  = tes_capex_annualized  + tes_opex_annual

base_lcomeoh = base_total_annualized / max(Me_annual_tonnes, 1e-12)   # [DKK/t MeOH]
tes_lcomeoh  = tes_total_annualized  / max(Me_annual_tonnes, 1e-12)   # [DKK/t MeOH]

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

ax_main   = fig.add_subplot(gs[0, :])
ax_design = fig.add_subplot(gs[1, 0:6])
ax_cost   = fig.add_subplot(gs[1, 6:10])
ax_econ   = fig.add_subplot(gs[1, 10:14])

fig.subplots_adjust(left=0.045, right=0.985, top=0.93, bottom=0.16)

# --------- Main plot background shading ----------
for i in range(n_steps - 1):
    shade_color = "#2e7d32" if Price_acc[i] else "#c62828"
    ax_main.axvspan(t_plot[i], t_plot[i + 1], color=shade_color, alpha=0.13, lw=0)

# --------- Main plot ----------
ax_main.plot(t_plot, TES_SOC, label="TES SOC",    lw=1.3)
ax_main.plot(t_plot, Me_B,    label="Me buffer",  lw=1.0)
ax_main.plot(t_plot, H2_B,    label="H2 buffer",  lw=1.0)
ax_main.plot(t_plot, Re,      label="Reactor",    lw=1.0)
ax_main.plot(t_plot, Pel_l,   label="El. heater", lw=1.3)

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
    f"HTF: Therminol 55",
    f"Tank volume (hot): {V_tank_h:.0f} m³",
    f"Methanol buffer: {B_max/1000:.0f} t",
    f"Heater max: {EP_max/1e6:.1f} MW",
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

# Left column
add_lines(ax_design, design_lines_left, x=0.06, y0=0.79, dy=0.115, fontsize=11.0)



# Right column lines
add_lines(ax_design, design_lines_right, x=0.57, y0=0.79, dy=0.115, fontsize=10.8)

# --------- Electricity KPI card ----------
make_card(ax_cost, "Electricity KPIs (2024)")
cost_lines = [
    f"Total cost: {total_cost_dkk/1e6:.2f} MDKK",
    f"Elec. used: {total_el_MWh:,.0f} MWh",
    f"Avg. price paid: {total_cost_dkk / max(total_el_MWh, 1e-9):,.0f} DKK/MWh",
    f"Cost / tonne Me: {cost_per_tonne:,.0f} DKK/t",
]
add_lines(ax_cost, cost_lines, fontsize=11.4, dy=0.14)


# --------- Economics card ----------
make_card(ax_econ, "Economics: Base vs TES")

x_label = 0.08
x_base  = 0.62
x_tes   = 0.84

# Column headers moved down
ax_econ.text(x_base, 0.76, "Base", transform=ax_econ.transAxes,
             ha="center", va="center", fontsize=12, fontweight="bold")
ax_econ.text(x_tes, 0.76, "TES", transform=ax_econ.transAxes,
             ha="center", va="center", fontsize=12, fontweight="bold")

# Table lines moved down
for y in [0.80, 0.70, 0.60, 0.50, 0.40, 0.30]:
    ax_econ.plot([0.06, 0.92], [y, y], transform=ax_econ.transAxes, color="#e5e7eb", lw=1)

for x in [0.50, 0.72]:
    ax_econ.plot([x, x], [0.30, 0.80], transform=ax_econ.transAxes, color="#eef0f3", lw=1)

econ_rows = [
    ("CAPEX",        money_mdkk(base_capex),            money_mdkk(tes_capex)),
    ("CAPEX ann.",   money_mdkk(base_capex_annualized), money_mdkk(tes_capex_annualized)),
    ("OPEX ann.",    money_mdkk(base_opex_annual),      money_mdkk(tes_opex_annual)),
    ("TOTEX",  money_mdkk(base_totex_20y),        money_mdkk(tes_totex_20y)),
    ("LCOMeOH",      f"{base_lcomeoh:,.0f}",            f"{tes_lcomeoh:,.0f}"),
]

econ_y = [0.66, 0.56, 0.46, 0.36, 0.26]

for (label, base_v, tes_v), y in zip(econ_rows, econ_y):
    ax_econ.text(x_label, y, label, transform=ax_econ.transAxes,
                 ha="left", va="center", fontsize=11.2, color="#222222")
    ax_econ.text(x_base, y, base_v, transform=ax_econ.transAxes,
                 ha="center", va="center", fontsize=11.2, color="#222222")
    ax_econ.text(x_tes, y, tes_v, transform=ax_econ.transAxes,
                 ha="center", va="center", fontsize=11.2, color="#222222")

delta_color_totex = "#1a7f37" if totex_saving_20y > 0 else "#b42318"
delta_color_lco   = "#1a7f37" if lcomeoh_saving > 0 else "#b42318"

ax_econ.text(0.08, 0.14, f"ΔTOTEX (20y): {totex_saving_20y/1e6:+.1f} MDKK",
             transform=ax_econ.transAxes, ha="left", va="center",
             fontsize=11.8, fontweight="bold", color=delta_color_totex)

ax_econ.text(0.08, 0.05, f"ΔLCOMeOH: {lcomeoh_saving:+,.0f} DKK/t",
             transform=ax_econ.transAxes, ha="left", va="center",
             fontsize=11.8, fontweight="bold", color=delta_color_lco)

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




