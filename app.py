#imports
import streamlit as st
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)
from sympy import Symbol, oo, factorial, lambdify, sympify
import plotly.graph_objs as go
import scipy.special as sc
import math

x = Symbol('x')

# safe factorial function
def np_factorial_safe(x):
    x = np.asarray(x, dtype=int) #make x into array
    result = np.ones_like(x, dtype=float)
    for i, val in np.ndenumerate(x):
        if val < 0:
            result[i] = np.nan
        elif val > 170:  # Prevent overflow
            result[i] = np.inf
        else:            #compute normal factorial
            result[i] = math.factorial(int(val))
    return result


#page title and layout 
st.set_page_config(layout="wide", page_title="Asymptotic Function Analyzer")

 
n = Symbol("n", positive=True, integer=True)
TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)

#complexity Basis 
BASIS = [
    ("1", sp.Integer(1)),
    ("log(log(n))", sp.log(sp.log(n))),
    ("log(n)", sp.log(n)),
    ("sqrt(n)", sp.sqrt(n)),
    ("n", n),
    ("n*log(n)", n * sp.log(n)),
    ("n**2", n ** 2),
    ("n**3", n ** 3),
    ("2**n", 2 ** n),
    ("factorial(n)", sp.factorial(n)),
]

# example of algorithms
ALGO_EXAMPLES = {
    "1": ["Accessing array element by index O(1)", "simple arithmetic operations"],
    "log(log n)": ["Some nested log-log operations (rare),inverse acronym"],
    "log(n)": ["Binary Search", "Balanced BST operations (average case)", "Binary heap(deletion,extraction)"],
    "sqrt(n)": ["sqaure decomposition(dividing data into blocks to easily handle range queries )"],
    "n": ["Linear Search", "transversing a linked list"],
    "n log(n)": ["Merge Sort", "Heap Sort", "Quick Sort (average case)"],
    "n**2": ["Bubble Sort", "Insertion Sort", "Selection Sort"],
    "n**3": ["Cubic DP algorithms", "Naive matrix multiplication,Floyd-Warshall Algorithm"],
    "2**n": ["Brute-force subset generation", "Travelling Salesman (brute-force)"],
    "n!": ["Permutations generation", "Travelling Salesman (factorial brute-force)"]
}


# parse safely with allowed names
ALLOWED_NAMES = {
    "n": n,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "factorial": sp.factorial,
    "exp": sp.exp,
    "E": sp.E,
    "pi": sp.pi,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
}
# Parse the expression safely
# Ensure user_input exists and is valid before parsing
# --- Get the function input from the user ---

def safe_parse(expr_str: str):
    try:
        expr = parse_expr(expr_str, transformations=TRANSFORMATIONS, local_dict=ALLOWED_NAMES)
        # replace ambiguous powers like caret if user uses ^ accidentally:
        return sp.simplify(expr)
    except Exception as e:
        raise ValueError(f"Could not parse expression: {e}")

def numeric_func_from_sympy(expr_sympy):
    # return a numpy-safe function f(x) for x as array
    # we'll lambdify with 'numpy' and safe dict
    try:
        f = sp.lambdify(n, expr_sympy, modules=[{"factorial": np_factorial_safe}, "numpy"])
        return f
    except Exception:
        # fallback: use sympy's lambdify with default
        return sp.lambdify(n, expr_sympy, "numpy")
# Define symbol
n = Symbol('n')

# User input for function 
f_input = st.text_input("Enter a function of n for visualization")



# --- Validate and parse expression safely ---
if not f_input or not f_input.strip():
   st.info("Please enter a valid function (e.g. n, n**2, log(n), sqrt(n), etc.)")
   st.stop()

try:
    transformations = standard_transformations + (implicit_multiplication_application,)
    f_expr = parse_expr(f_input, transformations=transformations)
except Exception as e:
    st.error(f"Invalid syntax in function expression: {e}")
    st.stop()

# create safe numeric function for plotting
safe_lf = lambdify(
    x, f_expr,
    modules=[{"factorial": np_factorial_safe, "sqrt": np.sqrt, "log": np.log, "exp": np.exp}, "numpy"]
)

#comparing f(n) with g(n) by using limit to see how fast(n) grows compared to g(n)
def compute_limit_symbolic(f_expr, g_expr):
    try:
        lim = sp.limit(sp.simplify(f_expr / g_expr), n, oo)
        return lim
    except Exception:
        return None

def numeric_ratio_trend(f_func, g_func, xvals):
    # compute ratio f/g for a range of x; handle infinities/nans
    with np.errstate(all="ignore", divide="ignore", invalid="ignore", over="ignore"):
        fv = f_func(xvals)
        gv = g_func(xvals)
        ratio = fv / gv
        return fv, gv, ratio
# this function interprets thelimit result and tells which asymptotic category it belongs to
def classify_with_limit_value(lim):
    if lim is None:
        return None
    try:
        if lim == oo:
            return {"O?": False, "o?": False, "Omega?": True, "omega?": True, "Theta?": False}
        # numeric or 0 or finite nonzero
        if lim == 0:
            return {"O?": True, "o?": True, "Omega?": False, "omega?": False, "Theta?": False}
        # finite nonzero
        if lim.is_real:
            return {"O?": True, "o?": False, "Omega?": True, "omega?": False, "Theta?": True}
    except Exception:
        pass
    return None

# Streamlit UI
st.title("Asymptotic Function Visualizer")
st.markdown( "The tool will find a suitable g(n) from common complexity classes, compute limits, and plot both.")

col1, col2 = st.columns([1, 1])

st.markdown("**Notes:** Use `log` for natural log, `sqrt`or square root, `factorial(n)` for factorial.")

with col2:
    st.subheader("Controls & Range")
    max_n = st.slider("Value of n ", min_value=10, max_value=100, value=60, step=1)
    sample_points = st.slider("Number of sample points", min_value=50, max_value=500, value=200, step=10)
    st.write("Numeric sampling will use n = 1..max_n (sampled).")
    st.markdown("Tip: use larger `max_n` if you want to see asymptotic trends more clearly.")

# ensures the input the user entered is valid math
parse_error = None
f_expr = None
try:
    f_expr = safe_parse(f_input)
except Exception as e:
    parse_error = str(e)

if parse_error:
    st.error(parse_error)
    st.stop()

# show parsed expression
st.markdown(f"**Parsed f(n):** `{sp.simplify(f_expr)}`")

# compute numeric function
f_func = numeric_func_from_sympy(f_expr)

# Evaluate against basis: find "tightest" g where f = O(g)
candidates = []
for label, g_sympy in BASIS:
    # create numeric function for g
    g_func = numeric_func_from_sympy(g_sympy)
    # symbolic limit check
    sym_lim = compute_limit_symbolic(f_expr, g_sympy)
    # numeric check on sampled values
    xs = np.linspace(1, max_n, sample_points)
    try:
        fv, gv, ratio = numeric_ratio_trend(f_func, g_func, xs)
        # decide numerically: if ratio stays bounded (not blowing to inf) -> O
        # If ratio tends to 0 -> o
        # If ratio skyrockets -> not O
        finite_mask = np.isfinite(ratio)
        if np.any(finite_mask):
            ratio_finite = ratio[finite_mask]
            # consider growth: if max ratio is very large (like >1e8) treat as unbounded
            numeric_max = np.nanmax(np.abs(ratio_finite)) if ratio_finite.size > 0 else np.inf
        else:
            numeric_max = np.inf
    except Exception:
        numeric_max = np.inf

    candidates.append({
        "label": label,
        "g_sympy": g_sympy,
        "sym_lim": sym_lim,
        "numeric_max_ratio": numeric_max,
    })

# Choose g: the smallest-growing g where f = O(g) according to symbolic or numeric heuristics.
# We'll sort BASIS by their growth order (already in increasing order).
chosen = None
for c in candidates:
    lim = c["sym_lim"]
    numeric_max = c["numeric_max_ratio"]
    accepts_O = False
    # Symbolic decision if available
    if lim is not None:
        # if limit is finite (including 0) then f = O(g)
        try:
            if lim == oo:
                accepts_O = False
            else:
                accepts_O = True
        except Exception:
            accepts_O = True  # fallback
    else:
        # numeric heuristic: if numeric_max is not inf and less than a threshold -> treat as O
        if numeric_max < 1e8:
            accepts_O = True

    if accepts_O:
        chosen = c
        break

if chosen is None:
    st.warning("Could not find a standard g(n) from the basis that clearly upper-bounds f(n). "
               "Try expanding the basis or increasing max n for sampling.")
    # still let user plot f only
    chosen_label = None
else:
    chosen_label = f_expr

# Display classification results
st.markdown("## Classification & Limit Checks")

col3, col4 = st.columns([1, 1])
with col3:
    st.write("**Selected g(n)** (tightest standard upper-bound found):")
    if chosen_label:
        st.markdown(f"- **g(n)** = `{chosen_label}`")
    else:
        st.markdown("- None found among standard basis.")

    if chosen:
        st.write("Symbolic limit `lim_{n->∞} f(n)/g(n)`:")
        st.write(chosen["sym_lim"])

        # attempt to classify from symbolic limit
        classification = classify_with_limit_value(chosen["sym_lim"])
        if classification is None:
            st.write("Could not fully decide using symbolic limit. Showing numeric trend below.")
        else:
            # show results
            def yes_no(x): return "Yes" if x else "No"
            st.markdown(f"- f(n) = O(g(n))? {yes_no(classification['O?'])}")
            st.markdown(f"- f(n) = o(g(n))? {yes_no(classification['o?'])}")
            st.markdown(f"- f(n) = Ω(g(n))? {yes_no(classification['Omega?'])}")
            st.markdown(f"- f(n) = ω(g(n))? {yes_no(classification['omega?'])}")
            st.markdown(f"- f(n) = Θ(g(n))? {yes_no(classification['Theta?'])}")

with col4:
    st.write("**Numeric sampling check** (n from 1 to max_n):")
    xs = np.linspace(1, max_n, sample_points)
    # get numeric functions
    try:
        fvals = f_func(xs)
    except Exception:
        # attempt safe conversion via lambdify to python
        safe_lf = sp.lambdify(n, f_expr, "numpy")
        fvals = safe_lf(xs)

    if chosen:
        gvals = numeric_func_from_sympy(chosen["g_sympy"])(xs)
        ratio = np.divide(fvals, gvals, out=np.full_like(fvals, np.nan), where=(gvals != 0))
        # show small table of last few ratio values to see trend
        last_vals = ratio[-6:]
        st.write("Ratio f(n)/g(n) at large n samples (last 6):")
        st.write(np.round(last_vals, 6).tolist())
        st.write(f"Numeric max |f/g| over sampled range: {np.nanmax(np.abs(ratio)):.3g}")
    else:
        st.write("No g(n) to compare numerically for this basis selection.")

# Show example algorithms if we matched a basis
st.markdown("##  Where this Complexity Appears?")

if chosen_label:
    normalized_label = str(chosen_label).replace(" ", "").lower()
    matched_key = None

    for key in ALGO_EXAMPLES.keys():
        if key.replace(" ", "").lower() == normalized_label:
            matched_key = key
            break

    

    if matched_key:
        st.write(f"**Algorithms with complexity ~ {matched_key}:**")
        for ex in ALGO_EXAMPLES[matched_key]:
            st.write(f"- {ex}")
    else:
        st.write("No example found. sorry! Try some other function.")
else:
    st.write("No complexity label detected for this function.")


# Plotting both functions
st.markdown("## Plot: f(n) vs chosen g(n)")
plot_x = np.linspace(1, max_n, sample_points)
# clip extremely large values for plotting
def clip_for_plot(arr, clip_max=1e12):
    arr = np.array(arr, dtype=float)
    arr[np.isnan(arr)] = np.nan
    arr[np.isinf(arr)] = np.nan
    arr[arr > clip_max] = np.nan
    return arr

try:
    f_plot = clip_for_plot(f_func(plot_x))
except Exception:
    f_plot = clip_for_plot(sp.lambdify(n, f_expr, "numpy")(plot_x))

fig = go.Figure()
fig.add_trace(go.Scatter(x=plot_x, y=f_plot, mode="lines", name="f(n)"))

if chosen:
    try:
        g_plot = clip_for_plot(numeric_func_from_sympy(chosen["g_sympy"])(plot_x))
    except Exception:
        g_plot = clip_for_plot(sp.lambdify(n, chosen["g_sympy"], "numpy")(plot_x))
    fig.add_trace(go.Scatter(x=plot_x, y=g_plot, mode="lines", name=f"g(n) = {chosen_label}"))

fig.update_layout(
    xaxis_title="n",
    yaxis_title="Value (clipped for display)",
    height=450,
    legend=dict(orientation="h"),
    xaxis=dict(showgrid=True, gridcolor="lightgray", gridwidth=1),
    yaxis=dict(showgrid=True, gridcolor="lightgray", gridwidth=1)
)

st.plotly_chart(fig, use_container_width=True)

# Theory explanation boxes
st.markdown("Asymptotic Notations")
with st.expander("Big-O (O) — upper bound(Worst-Case)"):
    st.write("f(n) ≤ c·g(n).")
with st.expander("Little-o (o) — strict upper bound"):
    st.write("f(n) ≤ c·g(n).       Equivalently lim_{n→∞} f(n)/g(n) = 0.")
with st.expander("Big-Omega (Ω) — lower bound(Best-Case)"):
    st.write("f(n)≥c⋅g(n),for all n≥n'")
with st.expander("Little-omega (ω) — strict lower bound"):
    st.write("f(n) = ω(g(n)) means lim_{n→∞} f(n)/g(n) = ∞.")
with st.expander("Theta (Θ) — tight bound(Average-Case)"):
    st.write("Equivalently lim_{n→∞} f(n)/g(n) is finite and non-zero.")
    st.write("c1​⋅g(n)≤f(n)≤c2​⋅g(n),for all n≥n")

st.markdown("Worked Example")
st.write("If you input `f(n) = 3*n + 2` and the app finds g(n) = n, then:")
st.write("- lim f/g = 3 (finite non-zero) → f = Θ(n).")
st.write("- You can show ∀n≥1, 3*n + 2 ≤ 5*n, so choose c=5, n0=1 to show O(n).")
st.write("The app uses symbolic limit where possible and numeric sampling for robustness.")

