import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

np.random.seed(42)

beta = 0.3          # Infection rate
gamma = 0.1         # Recovery rate
kappa = 0.05        # Disease-induced death rate
mu_s = 0.01         # Natural death rate of susceptibles
mu_i = 0.02         # Natural death rate of infected
mu_r = 0.005        # Natural death rate of recovered
birth_rate = 0.03   # Birth rate 

n_reps = 20      # Number of ABM replications
t_end = 100.0    # Simulation time
K_default = 100  # Carrying capacity (for density-dependent runs)

show_diagnostics = True 

# ODE model

def SIRD_model(y, t, beta, gamma, kappa, mu_s, mu_i, mu_r, birth_rate, K, density_dependent):
    S, I, R, D = y
    N = S + I + R
    if density_dependent:
        births = birth_rate * N * max(0.0, (1 - N / K))
    else:
        births = birth_rate * N
    dSdt = births - beta * S * I / max(N, 1e-9) - mu_s * S
    dIdt = beta * S * I / max(N, 1e-9) - gamma * I - kappa * I - mu_i * I
    dRdt = gamma * I - mu_r * R
    dDdt = kappa * I + mu_s * S + mu_i * I + mu_r * R
    return [dSdt, dIdt, dRdt, dDdt]

# Single ABM replication

def run_ABM_once(S0, I0, R0, delta, K, density_dependent):
    # Initializes agents as dictionaries with thei state
    agents = [{'state': 'S'} for _ in range(S0)] + \
             [{'state': 'I'} for _ in range(I0)] + \
             [{'state': 'R'} for _ in range(R0)]

    num_steps = int(np.floor(t_end / delta))
    # Histories
    S_hist = np.zeros(num_steps)
    I_hist = np.zeros(num_steps)
    R_hist = np.zeros(num_steps)
    D_hist = np.zeros(num_steps)  # cumulative deaths

    births_hist = np.zeros(num_steps)
    nat_deaths_hist = np.zeros(num_steps)
    disease_deaths_hist = np.zeros(num_steps)

    cumulative_deaths = 0

    for step in range(num_steps):
        new_agents = []
        births_this_step = 0
        nat_deaths_this_step = 0
        disease_deaths_this_step = 0

        S_count = sum(a['state'] == 'S' for a in agents)
        I_count = sum(a['state'] == 'I' for a in agents)
        R_count = sum(a['state'] == 'R' for a in agents)
        N = S_count + I_count + R_count

        # Per-step event probabilities (from rates)
        p_inf = 1 - np.exp(-beta * I_count / max(N, 1e-9) * delta)
        p_rec = 1 - np.exp(-gamma * delta)
        p_dis = 1 - np.exp(-kappa * delta)
        p_S_nat = 1 - np.exp(-mu_s * delta)
        p_I_nat = 1 - np.exp(-mu_i * delta)
        p_R_nat = 1 - np.exp(-mu_r * delta)

        for agent in agents:
            st = agent['state']

            # Infection (S -> I)
            if st == 'S':
                if np.random.rand() < p_inf:
                    # becomes infected
                    agent = {'state': 'I'}
                else:
                    # might die naturally
                    if np.random.rand() < p_S_nat:
                        nat_deaths_this_step += 1
                        continue

            # For infected agents, check recovery / disease death / natural death
            if agent['state'] == 'I':
                # disease-induced death
                if np.random.rand() < p_dis:
                    disease_deaths_this_step += 1
                    continue
                # recovery
                if np.random.rand() < p_rec:
                    agent = {'state': 'R'}
                else:
                    # natural death while infected
                    if np.random.rand() < p_I_nat:
                        nat_deaths_this_step += 1
                        continue

            # For recovered, check natural death
            if agent['state'] == 'R':
                if np.random.rand() < p_R_nat:
                    nat_deaths_this_step += 1
                    continue

            # survive to next step
            new_agents.append(agent)

        # Births (density-dependent or not)
        if density_dependent:
            expected_births = birth_rate * N * max(0.0, (1 - N / K)) * delta
        else:
            expected_births = birth_rate * N * delta
        births = np.random.poisson(max(expected_births, 0.0))
        births_this_step = births
        for _ in range(births):
            new_agents.append({'state': 'S'})

        # update
        agents = new_agents
        cumulative_deaths += (nat_deaths_this_step + disease_deaths_this_step)

        # record
        S_hist[step] = sum(a['state'] == 'S' for a in agents)
        I_hist[step] = sum(a['state'] == 'I' for a in agents)
        R_hist[step] = sum(a['state'] == 'R' for a in agents)
        D_hist[step] = cumulative_deaths

        births_hist[step] = births_this_step
        nat_deaths_hist[step] = nat_deaths_this_step
        disease_deaths_hist[step] = disease_deaths_this_step

    return {
        'S': S_hist, 'I': I_hist, 'R': R_hist, 'D': D_hist,
        'births': births_hist, 'nat_deaths': nat_deaths_hist, 'dis_deaths': disease_deaths_hist
    }

# Average ABM replications

def average_ABM(S0, I0, R0, delta, K, density_dependent, n_reps):
    num_steps = int(np.floor(t_end / delta))
    keys = ['S', 'I', 'R', 'D', 'births', 'nat_deaths', 'dis_deaths']

    # arrays to collect
    arr = {k: np.zeros((n_reps, num_steps)) for k in keys}

    for rep in range(n_reps):
        out = run_ABM_once(S0, I0, R0, delta, K, density_dependent)
        for k in keys:
            arr[k][rep, :] = out[k]

    mean = {k: np.mean(arr[k], axis=0) for k in keys}
    sd = {k: np.std(arr[k], axis=0, ddof=1) if n_reps > 1 else np.zeros(num_steps) for k in keys}

    return mean, sd

# Plotting utilities

def plot_with_shading(t, ode_sol, abm_mean, abm_sd, title, show_D=True):
    S_ode, I_ode, R_ode, D_ode = ode_sol

    plt.figure(figsize=(11, 6))

    # compartments: S
    plt.plot(t, S_ode, 'g--', label='S (ODE)')
    plt.plot(t, abm_mean['S'], 'g', label='S (ABM mean)')
    plt.fill_between(t, abm_mean['S'] - abm_sd['S'], abm_mean['S'] + abm_sd['S'], color='g', alpha=0.15)

    # I
    plt.plot(t, I_ode, 'r--', label='I (ODE)')
    plt.plot(t, abm_mean['I'], 'r', label='I (ABM mean)')
    plt.fill_between(t, abm_mean['I'] - abm_sd['I'], abm_mean['I'] + abm_sd['I'], color='r', alpha=0.15)

    # R
    plt.plot(t, R_ode, 'b--', label='R (ODE)')
    plt.plot(t, abm_mean['R'], 'b', label='R (ABM mean)')
    plt.fill_between(t, abm_mean['R'] - abm_sd['R'], abm_mean['R'] + abm_sd['R'], color='b', alpha=0.15)

    # D (cumulative)
    if show_D:
        plt.plot(t, D_ode, 'k--', label='D (ODE)')
        plt.plot(t, abm_mean['D'], 'k', label='D (ABM mean)')
        plt.fill_between(t, abm_mean['D'] - abm_sd['D'], abm_mean['D'] + abm_sd['D'], color='k', alpha=0.12)

    plt.title(title, fontsize=14)
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Population count', fontsize=12)
    plt.xlim(0,100)

    plt.grid(alpha=0.25, linestyle="--")
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

# Run experiments and plotting

if __name__ == "__main__":
    # BASE comparison
    S0, I0, R0 = 90, 10, 0
    delta = 0.1
    t = np.linspace(0, t_end, int(np.floor(t_end / delta)))

    ode_sol = odeint(SIRD_model, [S0, I0, R0, 0.0], t, args=(beta, gamma, kappa, mu_s, mu_i, mu_r, birth_rate, K_default, True)).T
    mean_abm, sd_abm = average_ABM(S0, I0, R0, delta, K_default, True, n_reps)

    plot_with_shading(t, ode_sol, mean_abm, sd_abm, title="Base comparison: (N = 100)")

    # Experiment 1: Varying total population N
   
    for N in [50, 100, 200, 1000]:
        S0, I0, R0 = int(0.9 * N), int(0.1 * N), 0
        delta = 0.1
        t = np.linspace(0, t_end, int(np.floor(t_end / delta)))

        ode_sol = odeint(SIRD_model, [S0, I0, R0, 0.0], t, args=(beta, gamma, kappa, mu_s, mu_i, mu_r, birth_rate, K_default, True)).T
        mean_abm, sd_abm = average_ABM(S0, I0, R0, delta, K_default, True, n_reps)

        plot_with_shading(t, ode_sol, mean_abm, sd_abm, title=f"Population size N = {N}")

    # Experiment 2: Varying time step Δt
   
    for delta in [0.01, 0.05, 0.5, 1.0]:
        S0, I0, R0 = 90, 10, 0
        t = np.linspace(0, t_end, int(np.floor(t_end / delta)))

        ode_sol = odeint(SIRD_model, [S0, I0, R0, 0.0], t, args=(beta, gamma, kappa, mu_s, mu_i, mu_r, birth_rate, K_default, True)).T
        mean_abm, sd_abm = average_ABM(S0, I0, R0, delta, K_default, True, n_reps)
        
        plot_with_shading(t, ode_sol, mean_abm, sd_abm, title=f"Time step Δt = {delta}")
       
    # Experiment 3: Varying carrying capacity K
  
    delta = 0.1
    S0, I0, R0 = 90, 10, 0
    t = np.linspace(0, t_end, int(np.floor(t_end / delta)))

    for K in [80, 100, 150]:
        ode_sol = odeint(SIRD_model, [S0, I0, R0, 0.0], t, args=(beta, gamma, kappa, mu_s, mu_i, mu_r, birth_rate, K, True)).T
        mean_abm, sd_abm = average_ABM(S0, I0, R0, delta, K, True, n_reps)
        
        plot_with_shading(t, ode_sol, mean_abm, sd_abm, title=f"Carrying capacity K = {K}")

    # Experiment 4: No density dependence
  
    delta = 0.1
    S0, I0, R0 = 90, 10, 0
    t = np.linspace(0, t_end, int(np.floor(t_end / delta)))

    ode_sol = odeint(SIRD_model, [S0, I0, R0, 0.0], t, args=(beta, gamma, kappa, mu_s, mu_i, mu_r, birth_rate, K_default, False)).T
    mean_abm, sd_abm = average_ABM(S0, I0, R0, delta, K_default, False, n_reps)
    
    plot_with_shading(t, ode_sol, mean_abm, sd_abm, title="No density dependence")

