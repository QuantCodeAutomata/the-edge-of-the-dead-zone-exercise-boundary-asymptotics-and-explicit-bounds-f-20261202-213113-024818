"""Model parameters for every experiment, taken from the paper's sections and tables.

No market data is used anywhere in this repository: the paper studies the American
put in the Bachelier model and reports results for chosen contract parameters
(strike, volatility, rate, dividends), not for traded instruments. Every number
below is a parameter of the model or of the numerical method, with its source.
"""

# ---------------------------------------------------------------------------
# Experiment 1: perpetual American put (Section 4)
# ---------------------------------------------------------------------------
EXP1_K = 100.0          # strike, dollars (Section 4 numerical example)
EXP1_NU = 20.0          # normal volatility, dollars / sqrt(year) (Section 4)
EXP1_R = 0.05           # risk-free rate (Section 4)
EXP1_S0 = 100.0         # spot at which the perpetual value is evaluated (Section 4)
EXP1_PDE_T = 60.0       # finite maturity used as a perpetual proxy for the PDE check (Section 4)
EXP1_PDE_N_TIME = 8000  # PDE time steps, not specified in the paper
EXP1_PDE_N_SPACE = 8000 # PDE spot nodes, not specified in the paper
EXP1_PDE_S_MAX = 600.0  # PDE upper spot bound, not specified in the paper (chosen >> b_inf, K)
EXP1_PDE_S_MIN = -400.0 # PDE lower spot bound; Bachelier dynamics allow negative spot (A3)

# ---------------------------------------------------------------------------
# Experiment 2: reference price via the Volterra integral equation (Section 5, 11)
# ---------------------------------------------------------------------------
EXP2_K = 100.0
EXP2_NU = 20.0
EXP2_R = 0.05
EXP2_T = 1.0
# Base case: one dividend D=2 at d=0.5 (Section 11)
EXP2_BASE_DIVIDENDS = [(0.5, 2.0)]
EXP2_BASE_S0 = 100.0
# Additional single-dividend cases used for Table 3 / Table 4 (Section 11)
EXP2_CASES = [
    # (S0, D, r, label)
    (80.0, 2.0, 0.05, "S0=80"),
    (90.0, 2.0, 0.05, "S0=90"),
    (100.0, 0.0, 0.05, "D=0"),
    (100.0, 2.0, 0.05, "base"),
    (100.0, 0.1, 0.05, "D=0.1"),
    (110.0, 2.0, 0.05, "S0=110"),
    (100.0, 6.0, 0.05, "D=6"),
    (100.0, 2.0, 0.01, "r=1%"),
]
EXP2_N_CHEBYSHEV_PAPER = 160   # Chebyshev nodes per window at the paper's finest resolution (Section 11)
EXP2_N_CHEBYSHEV_RUN = 40      # nodes per window used for the executed run (Section 11 states 40-node convergence)
EXP2_FIXED_POINT_TOL = 1e-10   # fixed-point convergence tolerance, not specified in the paper
EXP2_FIXED_POINT_MAXITER = 200 # not specified in the paper
EXP2_PDE_N_TIME = 2000         # Crank-Nicolson benchmark time steps in variance time, not specified in the paper
EXP2_PDE_N_SPACE = 4000        # Crank-Nicolson benchmark spatial nodes, not specified in the paper
EXP2_LATTICE_N = 8192          # binomial lattice steps in variance time (Section 11)

# ---------------------------------------------------------------------------
# Experiment 3: boundary asymptotics at the edge of a dead zone (Section 9)
# ---------------------------------------------------------------------------
EXP3_K = 100.0
EXP3_NU = 20.0
EXP3_CASES = [
    # (r, D, d, label)
    (0.05, 2.0, 0.5, "D=2"),
    (0.05, 0.5, 0.5, "D=0.5"),
    (0.02, 1.0, 0.5, "r=2%,D=1"),
]
EXP3_TAUS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]  # time left in the window (Section 9, Table 2)
EXP3_T = 1.0
EXP3_BACKWARD_DT_STEPS_PAPER = 4000   # Section 9.1 implementation notes
EXP3_BACKWARD_DT_STEPS_RUN = 800      # reduced step count for the executed run (time budget)
EXP3_BACKWARD_Y_LEVELS_PAPER = 6001   # Section 9.1 implementation notes
EXP3_BACKWARD_Y_LEVELS_RUN = 1501     # reduced level count for the executed run (time budget)
EXP3_WINDOW_LENGTH = 0.02             # length of [t1-0.02, t1] used for backward induction (Section 9.1)

# ---------------------------------------------------------------------------
# Experiment 4: explicit bracket, single dividend (Section 7, Theorems 9/11/12)
# ---------------------------------------------------------------------------
EXP4_K = 100.0
EXP4_NU = 20.0
EXP4_T = 1.0
EXP4_D_DATE = 0.5
EXP4_CASES = [
    # (S0, D, r, label) -- Table 4
    (80.0, 2.0, 0.05, "S0=80"),
    (90.0, 2.0, 0.05, "S0=90"),
    (100.0, 0.0, 0.05, "D=0"),
    (100.0, 2.0, 0.05, "base"),
    (100.0, 0.1, 0.05, "D=0.1"),
    (110.0, 2.0, 0.05, "S0=110"),
    (100.0, 6.0, 0.05, "D=6"),
    (100.0, 2.0, 0.01, "r=1%"),
]
EXP4_CERT_THRESHOLD = 2e-5     # certification threshold (Section 8 numerical safeguards)
EXP4_LINE_MAX_STD = 3.0        # lines rise by at most 3 std devs of the remaining window (Section 8)
EXP4_QUAD_NODES_PAPER = 400    # quadrature nodes at the paper's finest resolution (Section 8)
EXP4_QUAD_NODES_RUN = 64       # quadrature nodes for the executed run (time budget)
EXP4_CERT_GRID_PAPER = 400     # certification grid points along a window, not specified exactly (Section 8)
EXP4_CERT_GRID_RUN = 60        # certification grid points for the executed run (time budget)
EXP4_BISECTION_TOL = 1e-4      # bisection tolerance for certified continuation, not specified in the paper

# ---------------------------------------------------------------------------
# Experiment 5: recursive line rules, quarterly dividends (Section 8, Theorem 13)
# ---------------------------------------------------------------------------
EXP5_K = 100.0
EXP5_NU = 20.0
EXP5_R = 0.05
EXP5_T = 1.0
EXP5_DIVIDEND_DATES = [0.125, 0.375, 0.625, 0.875]  # quarterly ex-dates (Section 11)
EXP5_DIVIDEND_AMOUNTS = [0.5, 1.0]                  # D in {0.5, 1.0} (Section 11)
EXP5_S0_CASES = [90.0, 100.0, 110.0]                # Table 5
EXP5_QUAD_NODES_PAPER = 400
EXP5_QUAD_NODES_RUN = 64
EXP5_CERT_GRID_PAPER = 400
EXP5_CERT_GRID_RUN = 60
EXP5_CERT_THRESHOLD = 2e-5
EXP5_LINE_MAX_STD = 3.0
EXP5_BISECTION_TOL = 1e-4

# ---------------------------------------------------------------------------
# Experiment 6: local volatility test of the edge singularity (Section 10)
# ---------------------------------------------------------------------------
EXP6_K = 100.0
EXP6_R = 0.05
EXP6_D_DATE = 0.5
EXP6_D_AMOUNT = 2.0
EXP6_T = 1.0
EXP6_SIGMA_MINUS = [10.0, 30.0]   # deep-in-the-money local volatility levels (Section 10)
EXP6_SIGMA_FAR = 20.0             # local volatility near/above the strike (Section 10)
EXP6_LV_CENTER = 60.0             # tanh join location in spot units (Section 10)
EXP6_LV_WIDTH = 8.0               # tanh join width in spot units (Section 10)
EXP6_REFERENCE_NUS = [10.0, 20.0, 30.0]  # constant-volatility Bachelier boundaries for comparison (Section 10)
EXP6_TAUS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]  # Section 10, Table 2 (stop at 1e-7: solver precision limit)
EXP6_SPOT_LEVELS_PAPER = 13001    # Section 10 implementation notes (grid refinement check)
EXP6_SPOT_LEVELS_RUN = 1601       # reduced spot grid for the executed run (time budget)
EXP6_SPOT_MIN = -300.0
EXP6_SPOT_MAX = 400.0
EXP6_TIME_STEPS_PAPER = 4000
EXP6_TIME_STEPS_RUN = 600         # reduced time-step count for the executed run (time budget)
