"""Edit defaults here, then rerun main.py. Distances are in metres."""

# Geometry and numerical resolution
RADII = (10., 7.)
ALTITUDE = 3.
RISE = 1.
LIMITS = (2., 1.5)  # lateral and vertical corridor half-sizes
ENDS = ((.4, .2), (-.4, -.1))  # start and finish (d, z)
M = 20  # midpoint controls, divisible by the number of sectors
DISPLAY = 401
VALIDATION = 10001
GUIDANCE = 401
# phase, lateral and vertical center, half-sizes along N, Z and T
OBSTACLES = (
    (.10, -1.05, 0, .92, 1.70, .32),
    (.25, 1.10, 0, .95, 1.70, .32),
    (.40, 0, -1.05, 2.10, 1.00, .32),
    (.55, 0, 1.05, 2.10, 1.00, .32),
    (.685, -1.30, 0, .85, 1.70, .32),
    (.715, 1.30, 0, .85, 1.70, .32),
)
GATES = ((0., 1.35, 1.15), (.85, .76, .72))  # phase, opening half-sizes
BAR = .09  # half-thickness
DEPTH = .12  # bar half-depth

# Demonstrations, ordered by expert letter
SECTORS = ("ABC", "DE", "FGH", "IJ")
PREFERENCES = ((1,.2),(-1,.1),(-.65,-.45),(.25,.85),(.7,1),
               (-.25,-.9),(1,-.4),(-.9,.55),(.05,.1),(.55,-.25))
TRAJECTORIES = 100
KNOTS = 7
SHARED_SD = .10
KNOT_SD = .10
WAVE = .22
TRAIN_SEED = 42
PLOT_SEED = 73
PLOT_COUNT = 12
DEMO_DISPLAY = 101

# GP scales for standardized d,z, sin, cos, FM time
ARD = (4., 4., .26, .26, .45)
STATIONARY = False
STRENGTH = .08
SIGNAL = 1.  # variance
NOISE = .003  # observation variance
JITTER = 1e-8
FLOOR = 1e-8  # variance floor used only for fusion
SEEDS = (0, 1, 2)
STEPS = 100  # RK4 steps from t=0 to 1

# Guidance
BUFFER = .15  # expand solid semiaxes, shrink openings and corridor
DECAY = 2.
GAMMA = 8.
TOL = 1e-6  # maximum permitted inequality violation
FALLBACK_LIMIT = 25.  # max absolute correction per component in fallback, m/FM time
SLACK_COST = 100.  # penalty on squared residuals in bounded fallback
APERTURE_COST = 100.  # relative slack penalty on crossing the gate in fallback
