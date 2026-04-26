"""
============================================================
Differential Protection Design & Simulation Tool
============================================================
Based on OEM relay logic for ABB RET615/RET670, Siemens 7UT6,
GE Multilin T60, and Schneider/Alstom MiCOM P63x.
Source: Differential Protection Report (attached reference)
============================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Differential Protection Simulator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0e1a 0%, #111827 50%, #0f1729 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b27 100%);
    border-right: 1px solid #1e3a5f;
}
/* Title styling */
.main-title {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #00d4ff, #0099cc, #007acc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 10px 0 4px;
    letter-spacing: 1px;
}
.sub-title {
    text-align: center;
    color: #8899aa;
    font-size: 0.95rem;
    margin-bottom: 20px;
}
/* Card/metric styling */
.metric-card {
    background: linear-gradient(135deg, #1a2742 0%, #1e2f4a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 18px 22px;
    margin: 6px 0;
}
/* Trip/No-trip badges */
.trip-badge {
    background: linear-gradient(135deg, #ff2d55, #cc0022);
    color: white; font-weight: 800;
    padding: 10px 24px; border-radius: 30px;
    font-size: 1.3rem; text-align: center;
    box-shadow: 0 0 24px rgba(255,45,85,0.5);
    letter-spacing: 2px;
}
.no-trip-badge {
    background: linear-gradient(135deg, #00cc66, #007a3d);
    color: white; font-weight: 800;
    padding: 10px 24px; border-radius: 30px;
    font-size: 1.3rem; text-align: center;
    box-shadow: 0 0 24px rgba(0,204,102,0.5);
    letter-spacing: 2px;
}
.blocked-badge {
    background: linear-gradient(135deg, #ff9500, #cc7000);
    color: white; font-weight: 800;
    padding: 10px 24px; border-radius: 30px;
    font-size: 1.3rem; text-align: center;
    box-shadow: 0 0 24px rgba(255,149,0,0.5);
    letter-spacing: 2px;
}
/* Section headers */
.section-header {
    color: #00d4ff;
    font-size: 1.1rem;
    font-weight: 700;
    border-bottom: 2px solid #1e3a5f;
    padding-bottom: 6px;
    margin: 16px 0 12px;
}
/* OEM color pills */
.oem-abb    { background:#cc2200; color:#fff; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:700; }
.oem-siemens{ background:#009999; color:#fff; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:700; }
.oem-ge     { background:#0066cc; color:#fff; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:700; }
.oem-micom  { background:#009944; color:#fff; padding:3px 10px; border-radius:12px; font-size:0.8rem; font-weight:700; }
/* Info row */
.info-row {
    display: flex; gap:12px; flex-wrap: wrap; margin: 8px 0;
}
.info-chip {
    background: #1a2742; border: 1px solid #2a4070;
    color: #99bbdd; padding: 4px 12px;
    border-radius: 20px; font-size: 0.82rem;
}
/* Equation box */
.eq-box {
    background: #0d1520; border-left: 3px solid #00d4ff;
    border-radius: 4px; padding: 10px 16px;
    font-family: monospace; color: #aaddff;
    font-size: 0.92rem; margin: 6px 0;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# CORE ENGINE — OEM RELAY MODELS
# ═══════════════════════════════════════════════════════════════

class BaseRelay:
    """Abstract base relay. All OEM relays inherit from this."""

    name = "Generic"
    color = "#888888"

    def __init__(self, params: dict):
        self.params = params

    # ---------- override in each OEM ----------
    def compute_idiff(self, I1_comp: float, I2_comp: float) -> float:
        raise NotImplementedError

    def compute_ibias(self, I1_comp: float, I2_comp: float) -> float:
        raise NotImplementedError

    def trip_threshold(self, ibias: float) -> float:
        """Return the Idiff threshold at a given Ibias (pu)."""
        raise NotImplementedError

    def harmonic_block(self, idiff: float, i2nd: float) -> bool:
        """Return True if trip should be blocked by harmonic restraint."""
        raise NotImplementedError

    def evaluate(self, I1_comp: float, I2_comp: float,
                 i2nd: float = 0.0, i5th: float = 0.0) -> dict:
        """Full evaluation: compute Idiff, Ibias, threshold, trip decision."""
        idiff = self.compute_idiff(I1_comp, I2_comp)
        ibias = self.compute_ibias(I1_comp, I2_comp)
        threshold = self.trip_threshold(ibias)
        h_block = self.harmonic_block(idiff, i2nd)
        tripped = (idiff > threshold) and (not h_block)
        return {
            "idiff": idiff,
            "ibias": ibias,
            "threshold": threshold,
            "harmonic_blocked": h_block,
            "tripped": tripped,
            "margin": idiff - threshold,
        }

    def characteristic_curve(self, ibias_range: np.ndarray) -> np.ndarray:
        """Return Idiff trip boundary for an array of Ibias values."""
        return np.array([self.trip_threshold(ib) for ib in ibias_range])


# ───────────────────────────────────────────────────────────────
# ABB RET615 / RET670
# Reference: Section 4.1 of Differential Protection Report
# ───────────────────────────────────────────────────────────────
class ABBRelay(BaseRelay):
    """
    ABB RET615 / RET670 Differential Protection Relay
    
    Characteristic: Two-slope (RET615) or Three-slope (RET670)
    
    Equations from report (Section 4.1.3 & 4.1.4):
      Idiff = IW1_ref + IW2_ref  (vector sum on HV base)
      Ibias = (|IW1_ref| + |IW2_ref|) / 2  (average magnitude)
    
    Trip logic (Section 3.2 three-slope):
      Section 1 (0 ≤ Ibias ≤ IBP1): Idiff > IdMin  (flat region)
      Section 2 (IBP1 < Ibias ≤ IBP2): Idiff > IdMin + Slope2*(Ibias - IBP1)
      Section 3 (Ibias > IBP2):  Idiff > (threshold at IBP2) + Slope3*(Ibias - IBP2)
    
    Harmonic restraint: 2nd harmonic ratio ≥ threshold → block
    """
    name = "ABB RET615/RET670"
    color = "#FF4444"
    oem_tag = "ABB"

    def compute_idiff(self, I1_comp, I2_comp):
        # Vector sum on common (HV) reference base — magnitudes already compensated
        return abs(I1_comp + I2_comp)

    def compute_ibias(self, I1_comp, I2_comp):
        # Average-magnitude bias (ABB training data & RET670 calculation examples)
        return (abs(I1_comp) + abs(I2_comp)) / 2.0

    def trip_threshold(self, ibias):
        p = self.params
        IdMin   = p["IdMin"]          # pu  — minimum pickup (Low Operate Value)
        S2      = p["Slope2"] / 100   # fraction
        S3      = p["Slope3"] / 100   # fraction (RET670 third slope)
        IBP1    = p["EndSection1"]    # pu  — breakpoint 1 (End Section 1)
        IBP2    = p["EndSection2"]    # pu  — breakpoint 2 (End Section 2)

        if ibias <= IBP1:
            # Section 1: flat horizontal line at IdMin
            return IdMin
        elif ibias <= IBP2:
            # Section 2: rise with Slope2 from IBP1
            return IdMin + S2 * (ibias - IBP1)
        else:
            # Section 3: steeper rise with Slope3 from IBP2
            thresh_at_IBP2 = IdMin + S2 * (IBP2 - IBP1)
            return thresh_at_IBP2 + S3 * (ibias - IBP2)

    def harmonic_block(self, idiff, i2nd):
        p = self.params
        # Block if 2nd harmonic ratio exceeds threshold (report Section 4.1.5)
        if idiff > 0:
            ratio = i2nd / idiff
            return ratio >= (p.get("H2_threshold", 0.15))
        return False


# ───────────────────────────────────────────────────────────────
# Siemens SIPROTEC 4 7UT6
# Reference: Section 4.2 of Differential Protection Report
# ───────────────────────────────────────────────────────────────
class SiemensRelay(BaseRelay):
    """
    Siemens SIPROTEC 4 7UT6 Differential Protection Relay
    
    Equations from report (Section 4.2.2):
      Idiff = Σ Ik_comp  (vector sum of compensated winding currents)
      Irest ≈ Σ|Ik_comp| / 2  (stabilising current, average magnitude)
    
    Slope logic (Section 4.2.3):
      IDIFF> (biased): dual-slope percentage characteristic
      Additional dynamic restraint when CT saturation detected
    
    CT saturation detection: increases effective slope or blocks temporarily
    Harmonic restraint: 2nd harmonic inrush + 3rd/5th overexcitation
    """
    name = "Siemens 7UT6"
    color = "#00BBBB"
    oem_tag = "Siemens"

    def compute_idiff(self, I1_comp, I2_comp):
        return abs(I1_comp + I2_comp)

    def compute_ibias(self, I1_comp, I2_comp):
        # Stabilizing current — average magnitude (report 4.2.2)
        return (abs(I1_comp) + abs(I2_comp)) / 2.0

    def trip_threshold(self, ibias):
        p = self.params
        IS1  = p["IS1"]              # pu — IDIFF> pickup current
        S1   = p["Slope1"] / 100
        S2   = p["Slope2"] / 100
        IBP  = p["Breakpoint"]       # pu — breakpoint current

        # CT saturation increases effective slope (report 4.2.3)
        sat_factor = p.get("CT_sat_factor", 1.0)

        if ibias <= IBP:
            base_thresh = IS1 + S1 * ibias
        else:
            thresh_at_bp = IS1 + S1 * IBP
            base_thresh = thresh_at_bp + S2 * (ibias - IBP)

        return base_thresh * sat_factor

    def harmonic_block(self, idiff, i2nd):
        p = self.params
        if idiff > 0:
            ratio = i2nd / idiff
            # Siemens: block if ratio ≥ threshold (report 4.2.4)
            return ratio >= p.get("H2_threshold", 0.15)
        return False


# ───────────────────────────────────────────────────────────────
# GE Multilin T60
# Reference: Section 4.3 of Differential Protection Report
# ───────────────────────────────────────────────────────────────
class GERelay(BaseRelay):
    """
    GE Multilin T60 Transformer Differential Relay
    
    Equations from report (Section 4.3.2):
      Idiff = I1COMP + I2COMP  (vector sum per phase after compensation)
      Irest = max(|I1COMP|, |I2COMP|)  — max-of principle
    
    Slope definition (Section 4.3.3):
      Slope = (Idiff / Irest) × 100%  ← GE specific ratio definition
    
    Characteristic logic (T60):
      If Idiff ≤ PKP:            no operation
      If Irest < B1:             require Idiff/Irest > S1
      If B1 < Irest < B2:       blended transition region
      If Irest > B2:             require Idiff/Irest > S2  (high security)
    
    Adaptive 2nd harmonic: per-phase, 2-out-of-3, or average modes
    """
    name = "GE Multilin T60"
    color = "#4499FF"
    oem_tag = "GE"

    def compute_idiff(self, I1_comp, I2_comp):
        return abs(I1_comp + I2_comp)

    def compute_ibias(self, I1_comp, I2_comp):
        # Max-of principle — GE specific for high stability (report 4.3.2)
        return max(abs(I1_comp), abs(I2_comp))

    def trip_threshold(self, ibias):
        """
        Threshold using GE T60's Slope = Idiff/Irest × 100% definition.
        Piecewise with Break1 (B1) and Break2 (B2).
        Blended region: linear interpolation between S1 and S2.
        """
        p = self.params
        PKP = p["PKP"]               # pu — minimum pickup
        S1  = p["Slope1"] / 100
        S2  = p["Slope2"] / 100
        B1  = p["Break1"]            # pu
        B2  = p["Break2"]            # pu

        if ibias < B1:
            # Slope 1 region: threshold = S1 * Irest (+ minimum PKP floor)
            return max(PKP, S1 * ibias)
        elif ibias <= B2:
            # Blended transition region — linear interpolation
            blend = (ibias - B1) / max(B2 - B1, 1e-9)
            slope_eff = S1 + blend * (S2 - S1)
            return max(PKP, slope_eff * ibias)
        else:
            # Slope 2 region — high security (report recommends up to 98%)
            return max(PKP, S2 * ibias)

    def harmonic_block(self, idiff, i2nd):
        p = self.params
        if idiff > 0:
            # GE adaptive 2nd harmonic (report 4.3.4 — magnitude ratio check)
            ratio = i2nd / idiff
            return ratio >= p.get("H2_threshold", 0.15)
        return False


# ───────────────────────────────────────────────────────────────
# Schneider / Alstom MiCOM P63x (P632 / P643)
# Reference: Section 4.4 of Differential Protection Report
# ───────────────────────────────────────────────────────────────
class SchneiderRelay(BaseRelay):
    """
    Schneider/Alstom MiCOM P63x Differential Protection Relay
    
    Equations from report (Section 4.4.1 & 4.4.2):
      Idiff = |I1 - I2|  (after ratio/vector-group compensation)
      Ibias = (|I1| + |I2|) / 2  (average bias)
    
    MiCOM characteristic (Section 3.3 & 4.4.2):
      Initial pickup at zero bias: |Idiff| > IS1 / (1 - 0.5*k1)
      Slope 1 region: |Idiff| > k1 * |Ibias| + IS1
      Slope 2 region: |Idiff| > k2 * |Ibias| - (k2 - k1)*IS2 + IS1
    
    Harmonic restraint: 2nd harmonic blocking (per-phase configurable)
    """
    name = "Schneider MiCOM P63x"
    color = "#00CC66"
    oem_tag = "MiCOM"

    def compute_idiff(self, I1_comp, I2_comp):
        # MiCOM report says Idiff = I1 - I2, but with "sign convention opposite to sum
        # but equivalent". In our zone-entry convention (I2 negative = exiting),
        # |I1 + I2| gives the same physical result as |I1 - I2_meas|.
        return abs(I1_comp + I2_comp)

    def compute_ibias(self, I1_comp, I2_comp):
        return (abs(I1_comp) + abs(I2_comp)) / 2.0

    def trip_threshold(self, ibias):
        """
        MiCOM P63x piecewise characteristic from report Section 3.3 / 4.4.2.
        
        Exact equations (from P54x calculation sheet, also applied in P63x):
          Slope 1 region:  |Idiff| > k1*|Ibias| + IS1
          Slope 2 region:  |Idiff| > k2*|Ibias| - (k2-k1)*IS2 + IS1
          Breakpoint at IS2 (bias current where slope transitions)
        """
        p = self.params
        k1  = p["K1"] / 100          # fractional slope 1
        k2  = p["K2"] / 100          # fractional slope 2
        IS1 = p["IS1"]               # pu — initial pickup
        IS2 = p["IS2"]               # pu — breakpoint bias current

        if ibias <= IS2:
            # Slope 1 region
            return k1 * ibias + IS1
        else:
            # Slope 2 region (report 4.4.2 exact equation)
            return k2 * ibias - (k2 - k1) * IS2 + IS1

    def harmonic_block(self, idiff, i2nd):
        p = self.params
        if idiff > 0:
            ratio = i2nd / idiff
            return ratio >= p.get("H2_threshold", 0.15)
        return False


# ═══════════════════════════════════════════════════════════════
# SCENARIO ENGINE
# ═══════════════════════════════════════════════════════════════

class ScenarioEngine:
    """Generates test current conditions for various power system scenarios."""

    @staticmethod
    def internal_fault(magnitude: float = 2.5, angle_deg: float = 0.0):
        """
        Internal fault: large differential current, lower bias.
        Fault current flows into protected zone on one terminal.
        """
        I1 = magnitude
        I2 = 0.05 * magnitude  # very small load current through fault
        i2nd = 0.02 * magnitude  # negligible harmonics
        return I1, -I2, i2nd

    @staticmethod
    def external_fault(magnitude: float = 3.0, ct_error: float = 0.05):
        """
        External (through) fault: high bias, near-zero ideal differential.
        CT measurement error creates small spill current.
        
        Convention: currents as "entering the protected zone".
        I1 enters (+); I2 exits zone (−). Ideal Idiff ≈ ct_error × magnitude.
        """
        I1 = magnitude
        # Negative: current exits zone on terminal 2 (through fault)
        I2 = -magnitude * (1.0 - ct_error)  # CT error creates spill
        i2nd = 0.01 * magnitude
        return I1, I2, i2nd

    @staticmethod
    def inrush(magnitude: float = 5.0, h2_ratio: float = 0.35):
        """
        Transformer energization inrush: high current + high 2nd harmonic.
        2nd harmonic ratio typically 20–60% during inrush.
        """
        I1 = magnitude
        I2 = 0.0        # no secondary current during energization
        i2nd = h2_ratio * magnitude
        return I1, -I2, i2nd

    @staticmethod
    def ct_saturation(magnitude: float = 4.0, sat_factor: float = 0.4):
        """
        CT saturation: one CT saturates during external fault,
        creating apparent differential current (spill).
        
        I2 exits zone (negative). Saturated CT under-reports secondary,
        creating a net differential (spill = sat_factor × magnitude).
        """
        I1 = magnitude
        # Saturated CT: secondary output is reduced — spill = sat_factor * magnitude
        I2 = -magnitude * (1.0 - sat_factor)
        i2nd = sat_factor * 0.3 * magnitude
        return I1, I2, i2nd

    @staticmethod
    def load_normal(magnitude: float = 1.0):
        """Normal load: balanced currents, no trip expected.
        I1 enters zone (+), I2 exits zone (−). Idiff ≈ 1% mismatch only."""
        I1 = magnitude
        I2 = -magnitude * 0.99   # exits zone — near-perfect balance
        i2nd = 0.005 * magnitude
        return I1, I2, i2nd


# ═══════════════════════════════════════════════════════════════
# DEFAULT PARAMETERS PER OEM
# ═══════════════════════════════════════════════════════════════

DEFAULT_PARAMS = {
    "ABB": {
        "IdMin": 0.20,        # pu — Low Operate Value (5–50% typical)
        "Slope2": 30.0,       # % — Section 2 slope
        "Slope3": 60.0,       # % — Section 3 slope (RET670)
        "EndSection1": 1.25,  # pu — End of Section 1 (breakpoint 1)
        "EndSection2": 3.00,  # pu — End of Section 2 (breakpoint 2)
        "H2_threshold": 0.15, # — 2nd harmonic blocking threshold (15%)
        "HighSet": 8.0,       # pu — Instantaneous stage
    },
    "Siemens": {
        "IS1": 0.20,          # pu — IDIFF> pickup
        "Slope1": 25.0,       # %
        "Slope2": 60.0,       # %
        "Breakpoint": 1.5,    # pu
        "H2_threshold": 0.15,
        "CT_sat_factor": 1.0, # multiplier on threshold when CT sat detected
        "HighSet": 7.5,
    },
    "GE": {
        "PKP": 0.20,          # pu — Minimum pickup (Min. PKP)
        "Slope1": 25.0,       # % — Slope 1 (= Idiff/Irest × 100%)
        "Slope2": 90.0,       # % — Slope 2 (high-security, typical 90–98%)
        "Break1": 1.0,        # pu — Break 1 (B1)
        "Break2": 3.0,        # pu — Break 2 (B2)
        "H2_threshold": 0.15,
        "HighSet": 8.0,
    },
    "Schneider": {
        "K1": 30.0,           # % — Slope 1 (low-current percentage bias)
        "K2": 60.0,           # % — Slope 2 (high-current percentage bias)
        "IS1": 0.20,          # pu — Initial pickup
        "IS2": 2.0,           # pu — Breakpoint bias current
        "H2_threshold": 0.15,
        "HighSet": 7.0,
    },
}

OEM_CLASSES = {
    "ABB": ABBRelay,
    "Siemens": SiemensRelay,
    "GE": GERelay,
    "Schneider": SchneiderRelay,
}

OEM_COLORS = {
    "ABB": "#FF4444",
    "Siemens": "#00BBCC",
    "GE": "#4499FF",
    "Schneider": "#00DD77",
}

OEM_DESCRIPTIONS = {
    "ABB": "ABB RET615 / RET670 — Three-slope characteristic, 2nd+5th harmonic + waveform blocking, Zro A elimination",
    "Siemens": "Siemens SIPROTEC 7UT6 — Dual-slope + CT saturation detector, patented extra restraint logic",
    "GE": "GE Multilin T60 — Max-of-principle bias, adaptive 2nd harmonic, Slope = Idiff/Irest × 100%",
    "Schneider": "Schneider MiCOM P63x — K1/K2/IS1/IS2 MiCOM characteristic, zero-sequence filter option",
}

SCENARIO_FUNCS = {
    "🔴 Internal Fault": ScenarioEngine.internal_fault,
    "🟡 External Fault (Through)": ScenarioEngine.external_fault,
    "🟠 Transformer Inrush": ScenarioEngine.inrush,
    "🔵 CT Saturation": ScenarioEngine.ct_saturation,
    "🟢 Normal Load": ScenarioEngine.load_normal,
}


# ═══════════════════════════════════════════════════════════════
# PLOTTING HELPERS
# ═══════════════════════════════════════════════════════════════

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(10,14,26,0.95)",
    plot_bgcolor="rgba(13,18,32,0.98)",
    font=dict(color="#aabbcc", family="Inter, sans-serif", size=12),
    xaxis=dict(
        gridcolor="#1a2742", gridwidth=1, zerolinecolor="#2a3a5a",
        showgrid=True, tickfont=dict(color="#8899aa"),
    ),
    yaxis=dict(
        gridcolor="#1a2742", gridwidth=1, zerolinecolor="#2a3a5a",
        showgrid=True, tickfont=dict(color="#8899aa"),
    ),
    legend=dict(
        bgcolor="rgba(15,22,42,0.9)", bordercolor="#1e3a5f",
        borderwidth=1, font=dict(color="#aabbcc", size=11),
    ),
    margin=dict(l=60, r=30, t=55, b=50),
)


def make_characteristic_plot(relay: BaseRelay, result: dict, oem: str) -> go.Figure:
    """Plot the relay's Idiff vs Ibias characteristic with operating point."""
    ibias_arr = np.linspace(0, 6, 500)
    thresh_arr = relay.characteristic_curve(ibias_arr)
    color = OEM_COLORS[oem]

    fig = go.Figure()

    # ── OPERATE region fill
    fig.add_trace(go.Scatter(
        x=np.concatenate([ibias_arr, ibias_arr[::-1]]),
        y=np.concatenate([thresh_arr * 3, thresh_arr[::-1]]),
        fill="toself", fillcolor="rgba(255,60,60,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name="OPERATE region", showlegend=True,
        hoverinfo="skip",
    ))

    # ── RESTRAIN region fill
    fig.add_trace(go.Scatter(
        x=np.concatenate([ibias_arr, ibias_arr[::-1]]),
        y=np.concatenate([thresh_arr, np.zeros(len(ibias_arr))]),
        fill="toself", fillcolor="rgba(0,220,100,0.06)",
        line=dict(color="rgba(0,0,0,0)"),
        name="RESTRAIN region", showlegend=True,
        hoverinfo="skip",
    ))

    # ── Slope characteristic curve
    fig.add_trace(go.Scatter(
        x=ibias_arr, y=thresh_arr,
        mode="lines",
        line=dict(color=color, width=3),
        name=f"{relay.name} Characteristic",
        hovertemplate="Ibias=%{x:.3f} pu<br>Threshold=%{y:.3f} pu<extra></extra>",
    ))

    # ── Breakpoints
    if oem == "ABB":
        p = relay.params
        for bp_x, bp_label in [(p["EndSection1"], "BP1"), (p["EndSection2"], "BP2")]:
            bp_y = relay.trip_threshold(bp_x)
            fig.add_trace(go.Scatter(
                x=[bp_x], y=[bp_y], mode="markers+text",
                marker=dict(size=10, color=color, symbol="diamond"),
                text=[bp_label], textposition="top right",
                textfont=dict(color=color, size=10),
                showlegend=False, name=bp_label,
                hovertemplate=f"{bp_label}: Ibias=%{{x:.2f}}, Thresh=%{{y:.2f}}<extra></extra>",
            ))
    elif oem == "Siemens":
        p = relay.params
        bp_y = relay.trip_threshold(p["Breakpoint"])
        fig.add_trace(go.Scatter(
            x=[p["Breakpoint"]], y=[bp_y], mode="markers+text",
            marker=dict(size=10, color=color, symbol="diamond"),
            text=["BP"], textposition="top right",
            textfont=dict(color=color, size=10),
            showlegend=False, hovertemplate="BP: Ibias=%{x:.2f}, Thresh=%{y:.2f}<extra></extra>",
        ))
    elif oem == "GE":
        p = relay.params
        for bp_x, bp_label in [(p["Break1"], "B1"), (p["Break2"], "B2")]:
            bp_y = relay.trip_threshold(bp_x)
            fig.add_trace(go.Scatter(
                x=[bp_x], y=[bp_y], mode="markers+text",
                marker=dict(size=10, color=color, symbol="diamond"),
                text=[bp_label], textposition="top right",
                textfont=dict(color=color, size=10),
                showlegend=False, name=bp_label,
                hovertemplate=f"{bp_label}: Ibias=%{{x:.2f}}, Thresh=%{{y:.2f}}<extra></extra>",
            ))
    elif oem == "Schneider":
        p = relay.params
        bp_y = relay.trip_threshold(p["IS2"])
        fig.add_trace(go.Scatter(
            x=[p["IS2"]], y=[bp_y], mode="markers+text",
            marker=dict(size=10, color=color, symbol="diamond"),
            text=["IS2"], textposition="top right",
            textfont=dict(color=color, size=10),
            showlegend=False,
            hovertemplate="IS2 breakpoint: Ibias=%{x:.2f}, Thresh=%{y:.2f}<extra></extra>",
        ))

    # ── Operating point
    op_idiff = result["idiff"]
    op_ibias = result["ibias"]
    is_tripped = result["tripped"]
    is_blocked = result["harmonic_blocked"]

    if is_blocked:
        op_color, op_sym, op_label = "#FF9900", "star", "OP (BLOCKED)"
    elif is_tripped:
        op_color, op_sym, op_label = "#FF2D55", "x", "OP (TRIP)"
    else:
        op_color, op_sym, op_label = "#00DD77", "circle", "OP (RESTRAIN)"

    fig.add_trace(go.Scatter(
        x=[op_ibias], y=[op_idiff],
        mode="markers",
        marker=dict(size=18, color=op_color, symbol=op_sym,
                    line=dict(color="white", width=2)),
        name=op_label,
        hovertemplate=f"<b>Operating Point</b><br>"
                      f"Ibias = %{{x:.3f}} pu<br>"
                      f"Idiff = %{{y:.3f}} pu<br>"
                      f"Threshold = {result['threshold']:.3f} pu<br>"
                      f"<b>{'⚠ TRIP' if is_tripped else ('🔶 BLOCKED' if is_blocked else '✅ RESTRAIN')}</b>"
                      f"<extra></extra>",
    ))

    # ── Margin line from threshold to operating point
    fig.add_shape(
        type="line",
        x0=op_ibias, x1=op_ibias,
        y0=result["threshold"], y1=op_idiff,
        line=dict(color=op_color, width=1.5, dash="dot"),
    )

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(
            text=f"<b>{relay.name}</b> — Idiff vs Ibias Characteristic",
            font=dict(size=15, color="#00d4ff"),
            x=0.5,
        ),
        xaxis_title="Ibias / Restraint Current (pu)",
        yaxis_title="Idiff / Differential Current (pu)",
        height=480,
        hovermode="x unified",
    )
    return fig


def make_comparison_plot(relays_results: list) -> go.Figure:
    """Overlay all OEM characteristics + operating points on one plot."""
    fig = go.Figure()
    ibias_arr = np.linspace(0, 6, 500)

    for oem, relay, result in relays_results:
        color = OEM_COLORS[oem]
        thresh_arr = relay.characteristic_curve(ibias_arr)

        fig.add_trace(go.Scatter(
            x=ibias_arr, y=thresh_arr,
            mode="lines",
            line=dict(color=color, width=2.5),
            name=f"{oem} Curve",
            hovertemplate=f"{oem}: Ibias=%{{x:.3f}}, Thresh=%{{y:.3f}}<extra></extra>",
        ))

        is_tripped = result["tripped"]
        is_blocked = result["harmonic_blocked"]
        sym = "x" if is_tripped else ("star" if is_blocked else "circle")
        op_label = f"{oem} OP({'TRIP' if is_tripped else ('BLKD' if is_blocked else 'REST')})"

        fig.add_trace(go.Scatter(
            x=[result["ibias"]], y=[result["idiff"]],
            mode="markers",
            marker=dict(size=14, color=color, symbol=sym,
                        line=dict(color="white", width=1.5)),
            name=op_label,
            hovertemplate=f"<b>{oem} Operating Point</b><br>"
                          f"Ibias={result['ibias']:.3f}, Idiff={result['idiff']:.3f}<br>"
                          f"{'⚠ TRIP' if is_tripped else ('🔶 BLOCKED' if is_blocked else '✅ RESTRAIN')}"
                          f"<extra></extra>",
        ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(
            text="<b>All OEM Characteristics — Comparison</b>",
            font=dict(size=15, color="#00d4ff"), x=0.5,
        ),
        xaxis_title="Ibias (pu)",
        yaxis_title="Idiff (pu)",
        height=500,
    )
    return fig


def make_scenario_bar(relays_results: list) -> go.Figure:
    """Bar chart of Idiff, Ibias, Threshold per OEM for current scenario."""
    oems = [r[0] for r in relays_results]
    colors = [OEM_COLORS[o] for o in oems]
    idiffs = [r[2]["idiff"] for r in relays_results]
    ibias_ = [r[2]["ibias"] for r in relays_results]
    thresh = [r[2]["threshold"] for r in relays_results]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Idiff (operate)", x=oems, y=idiffs,
                         marker_color=[OEM_COLORS[o] for o in oems],
                         marker_line=dict(color="white", width=1)))
    fig.add_trace(go.Bar(name="Ibias (restraint)", x=oems, y=ibias_,
                         marker_color="rgba(100,150,255,0.6)",
                         marker_line=dict(color="white", width=1)))
    fig.add_trace(go.Bar(name="Trip Threshold", x=oems, y=thresh,
                         marker_color="rgba(255,100,100,0.7)",
                         marker_line=dict(color="white", width=1)))
    fig.update_layout(
        **PLOT_LAYOUT,
        barmode="group",
        title=dict(text="<b>OEM Comparison — Key Quantities</b>",
                   font=dict(size=15, color="#00d4ff"), x=0.5),
        xaxis_title="OEM Relay",
        yaxis_title="Current (pu)",
        height=380,
    )
    return fig


def make_sweep_plot(relay: BaseRelay, oem: str, fixed_ibias_list,
                    sweep_param, sweep_range) -> go.Figure:
    """Sensitivity sweep: vary one parameter, plot how threshold changes."""
    color = OEM_COLORS[oem]
    fig = go.Figure()

    for ibias_val in fixed_ibias_list:
        thresholds = []
        params_orig = relay.params.copy()
        for v in sweep_range:
            relay.params[sweep_param] = v
            thresholds.append(relay.trip_threshold(ibias_val))
        relay.params = params_orig
        fig.add_trace(go.Scatter(
            x=sweep_range, y=thresholds,
            mode="lines",
            name=f"Ibias={ibias_val:.1f} pu",
            hovertemplate=f"Ibias={ibias_val:.1f}, {sweep_param}=%{{x:.2f}} → Thresh=%{{y:.3f}}<extra></extra>",
        ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=f"<b>Sensitivity: {sweep_param} vs Trip Threshold ({oem})</b>",
                   font=dict(size=14, color="#00d4ff"), x=0.5),
        xaxis_title=sweep_param,
        yaxis_title="Trip Threshold (pu)",
        height=380,
    )
    return fig


def make_harmonic_plot(idiff: float, h2_ratios: np.ndarray,
                       h2_threshold: float, oem: str) -> go.Figure:
    """Show 2nd harmonic ratio vs block decision."""
    color = OEM_COLORS[oem]
    blocked = h2_ratios >= h2_threshold

    fig = go.Figure()
    # Area below threshold — TRIP allowed
    fig.add_shape(type="rect",
                  x0=0, x1=h2_ratios[-1],
                  y0=0, y1=h2_threshold,
                  fillcolor="rgba(0,220,100,0.08)",
                  line=dict(color="rgba(0,0,0,0)"))
    # Area above threshold — BLOCKED
    fig.add_shape(type="rect",
                  x0=0, x1=h2_ratios[-1],
                  y0=h2_threshold, y1=1.0,
                  fillcolor="rgba(255,149,0,0.08)",
                  line=dict(color="rgba(0,0,0,0)"))

    fig.add_hline(y=h2_threshold, line=dict(color="#FF9500", width=2, dash="dash"),
                  annotation_text=f"H2 Block Threshold = {h2_threshold*100:.0f}%",
                  annotation_font_color="#FF9500")

    fig.add_trace(go.Scatter(
        x=h2_ratios * 100, y=h2_ratios,
        mode="lines", line=dict(color=color, width=2.5),
        name="H2/H1 Ratio",
        hovertemplate="H2 ratio=%{y:.3f} → %{text}<extra></extra>",
        text=["BLOCKED" if b else "ALLOWED" for b in blocked],
    ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="<b>2nd Harmonic Restraint Analysis</b>",
                   font=dict(size=14, color="#00d4ff"), x=0.5),
        xaxis_title="2nd Harmonic Content (%)",
        yaxis_title="H2/H1 Ratio",
        height=340,
        xaxis=dict(**PLOT_LAYOUT["xaxis"], range=[0, 60]),
        yaxis=dict(**PLOT_LAYOUT["yaxis"], range=[0, 0.7]),
    )
    return fig


# ═══════════════════════════════════════════════════════════════
# MAIN APP LAYOUT
# ═══════════════════════════════════════════════════════════════

def main():
    # ── Header
    st.markdown('<p class="main-title">⚡ DIFFERENTIAL PROTECTION SIMULATOR</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">OEM-Accurate Relay Models: ABB RET615/670 · Siemens 7UT6 · GE T60 · Schneider MiCOM P63x</p>',
        unsafe_allow_html=True,
    )

    # ═══════════════════════════════════════════════════════════
    # SIDEBAR
    # ═══════════════════════════════════════════════════════════
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        st.markdown("---")

        # OEM Selection
        st.markdown("### 🏭 OEM Relay Selection")
        oem = st.selectbox("Select Relay Manufacturer",
                           options=list(OEM_CLASSES.keys()),
                           format_func=lambda x: f"{'🔴' if x=='ABB' else '🔵' if x=='Siemens' else '🟡' if x=='GE' else '🟢'} {x}")
        st.caption(OEM_DESCRIPTIONS[oem])

        st.markdown("---")

        # Scenario Selection
        st.markdown("### 🎬 Scenario")
        scenario_name = st.selectbox("Select Power System Scenario",
                                     options=list(SCENARIO_FUNCS.keys()))

        scenario_fn = SCENARIO_FUNCS[scenario_name]

        # Scenario-specific magnitude
        st.markdown("#### Scenario Parameters")
        sc_magnitude = st.slider("Current Magnitude (pu)", 0.1, 8.0, 2.5, 0.05,
                                 help="Peak current magnitude for the scenario")

        # Extra scenario knobs
        extra_kwargs = {}
        if "Inrush" in scenario_name:
            extra_kwargs["h2_ratio"] = st.slider("2nd Harmonic Ratio (H2/H1)", 0.05, 0.60, 0.35, 0.01)
        elif "External" in scenario_name:
            extra_kwargs["ct_error"] = st.slider("CT Measurement Error", 0.01, 0.15, 0.05, 0.005)
        elif "CT Saturation" in scenario_name:
            extra_kwargs["sat_factor"] = st.slider("CT Saturation Factor", 0.1, 0.8, 0.4, 0.05)

        st.markdown("---")

        # Relay Parameter Configuration
        st.markdown("### 🎛️ Relay Settings")
        params = {}

        if oem == "ABB":
            params["IdMin"]       = st.slider("IdMin — Low Operate Value (pu)", 0.05, 0.60, DEFAULT_PARAMS["ABB"]["IdMin"], 0.01)
            params["Slope2"]      = st.slider("Slope Section 2 (%)",            10.0, 80.0, DEFAULT_PARAMS["ABB"]["Slope2"], 1.0)
            params["Slope3"]      = st.slider("Slope Section 3 (%)",            20.0, 100.0, DEFAULT_PARAMS["ABB"]["Slope3"], 1.0)
            params["EndSection1"] = st.slider("End Section 1 (pu)",             0.5, 3.0, DEFAULT_PARAMS["ABB"]["EndSection1"], 0.05)
            params["EndSection2"] = st.slider("End Section 2 (pu)",             1.0, 6.0, DEFAULT_PARAMS["ABB"]["EndSection2"], 0.1)
            params["H2_threshold"]= st.slider("2nd Harmonic Threshold (%)",     5,  40, int(DEFAULT_PARAMS["ABB"]["H2_threshold"]*100), 1) / 100
            params["HighSet"]     = DEFAULT_PARAMS["ABB"]["HighSet"]

        elif oem == "Siemens":
            params["IS1"]         = st.slider("IS1 — IDIFF> Pickup (pu)",       0.05, 0.50, DEFAULT_PARAMS["Siemens"]["IS1"], 0.01)
            params["Slope1"]      = st.slider("Slope 1 (%)",                    10.0, 60.0, DEFAULT_PARAMS["Siemens"]["Slope1"], 1.0)
            params["Slope2"]      = st.slider("Slope 2 (%)",                    30.0, 100.0, DEFAULT_PARAMS["Siemens"]["Slope2"], 1.0)
            params["Breakpoint"]  = st.slider("Breakpoint (pu)",                0.5,  4.0, DEFAULT_PARAMS["Siemens"]["Breakpoint"], 0.05)
            params["H2_threshold"]= st.slider("2nd Harmonic Threshold (%)",     5,  40, int(DEFAULT_PARAMS["Siemens"]["H2_threshold"]*100), 1) / 100
            ct_sat = st.checkbox("Enable CT Saturation Restraint",              value=False)
            params["CT_sat_factor"] = st.slider("CT Sat Slope Multiplier", 1.0, 2.5, 1.3, 0.05) if ct_sat else 1.0
            params["HighSet"]     = DEFAULT_PARAMS["Siemens"]["HighSet"]

        elif oem == "GE":
            params["PKP"]         = st.slider("Min PKP — Minimum Pickup (pu)",  0.05, 0.50, DEFAULT_PARAMS["GE"]["PKP"], 0.01)
            params["Slope1"]      = st.slider("Slope 1 (%)",                    10.0, 60.0, DEFAULT_PARAMS["GE"]["Slope1"], 1.0)
            params["Slope2"]      = st.slider("Slope 2 (%) [T60: up to 98%]",   50.0, 100.0, DEFAULT_PARAMS["GE"]["Slope2"], 1.0)
            params["Break1"]      = st.slider("Break 1 — B1 (pu)",              0.3,  3.0, DEFAULT_PARAMS["GE"]["Break1"], 0.05)
            params["Break2"]      = st.slider("Break 2 — B2 (pu)",              1.0,  6.0, DEFAULT_PARAMS["GE"]["Break2"], 0.1)
            params["H2_threshold"]= st.slider("2nd Harmonic Threshold (%)",     5,  40, int(DEFAULT_PARAMS["GE"]["H2_threshold"]*100), 1) / 100
            params["HighSet"]     = DEFAULT_PARAMS["GE"]["HighSet"]

        elif oem == "Schneider":
            params["K1"]          = st.slider("K1 — Slope 1 (%)",               10.0, 60.0, DEFAULT_PARAMS["Schneider"]["K1"], 1.0)
            params["K2"]          = st.slider("K2 — Slope 2 (%)",               30.0, 100.0, DEFAULT_PARAMS["Schneider"]["K2"], 1.0)
            params["IS1"]         = st.slider("IS1 — Initial Pickup (pu)",       0.05, 0.50, DEFAULT_PARAMS["Schneider"]["IS1"], 0.01)
            params["IS2"]         = st.slider("IS2 — Breakpoint Bias (pu)",      0.5,  5.0, DEFAULT_PARAMS["Schneider"]["IS2"], 0.05)
            params["H2_threshold"]= st.slider("2nd Harmonic Threshold (%)",     5,  40, int(DEFAULT_PARAMS["Schneider"]["H2_threshold"]*100), 1) / 100
            params["HighSet"]     = DEFAULT_PARAMS["Schneider"]["HighSet"]

        st.markdown("---")
        st.markdown("### 🔢 Manual Current Override")
        use_manual = st.checkbox("Override scenario currents manually")
        if use_manual:
            I1_man = st.number_input("I1_comp (pu)", 0.0, 15.0, 2.0, 0.05)
            I2_man = st.number_input("I2_comp (pu)", 0.0, 15.0, 1.0, 0.05)
            i2nd_man = st.number_input("2nd Harmonic Current (pu)", 0.0, 5.0, 0.1, 0.01)

    # ═══════════════════════════════════════════════════════════
    # COMPUTE
    # ═══════════════════════════════════════════════════════════

    # Build relay
    relay = OEM_CLASSES[oem](params)

    # Get scenario currents
    if use_manual:
        I1, I2, i2nd = I1_man, I2_man, i2nd_man
    else:
        sc_result = scenario_fn(magnitude=sc_magnitude, **extra_kwargs)
        I1, I2, i2nd = sc_result

    # Evaluate
    result = relay.evaluate(I1, I2, i2nd)

    # All-OEM evaluation (for comparison tab)
    all_results = []
    for o_name, o_class in OEM_CLASSES.items():
        o_params = DEFAULT_PARAMS[o_name].copy()
        o_relay = o_class(o_params)
        o_result = o_relay.evaluate(I1, I2, i2nd)
        all_results.append((o_name, o_relay, o_result))

    # ═══════════════════════════════════════════════════════════
    # TABS
    # ═══════════════════════════════════════════════════════════
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Results & Characteristic",
        "🔬 Scenario Analysis",
        "🌐 OEM Comparison",
        "📐 Sensitivity Analysis",
        "📖 Equations & Reference",
    ])

    # ──────────────────────────────────────────────────────────
    # TAB 1 — Main Results
    # ──────────────────────────────────────────────────────────
    with tab1:
        # Trip Decision Banner
        col_l, col_m, col_r = st.columns([1, 2, 1])
        with col_m:
            if result["harmonic_blocked"]:
                st.markdown('<div class="blocked-badge">🟠 BLOCKED — Harmonic Restraint</div>',
                            unsafe_allow_html=True)
            elif result["tripped"]:
                st.markdown('<div class="trip-badge">⚠️ TRIP — Differential Operate</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="no-trip-badge">✅ RESTRAIN — No Operation</div>',
                            unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Key metrics
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Idiff (pu)", f"{result['idiff']:.4f}",
                  delta=f"{'↑ above' if result['idiff'] > result['threshold'] else '↓ below'} threshold",
                  delta_color="inverse")
        c2.metric("Ibias (pu)", f"{result['ibias']:.4f}")
        c3.metric("Trip Threshold (pu)", f"{result['threshold']:.4f}")
        c4.metric("Security Margin (pu)", f"{abs(result['margin']):.4f}",
                  delta="Over threshold" if result['margin'] > 0 else "Under threshold",
                  delta_color="inverse")
        h2_pct = (i2nd / result['idiff'] * 100) if result['idiff'] > 0 else 0
        c5.metric("H2/H1 Ratio (%)", f"{h2_pct:.1f}%",
                  delta="BLOCKING" if result['harmonic_blocked'] else "OK",
                  delta_color="inverse")

        st.markdown("---")

        # Input summary
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.markdown('<p class="section-header">⚡ Current Inputs</p>', unsafe_allow_html=True)
            df_inputs = pd.DataFrame({
                "Parameter": ["I1_comp (pu)", "I2_comp (pu)", "2nd Harmonic (pu)",
                               "Scenario", "OEM Relay"],
                "Value": [f"{I1:.4f}", f"{I2:.4f}", f"{i2nd:.4f}",
                          scenario_name, relay.name],
            })
            st.dataframe(df_inputs, hide_index=True, use_container_width=True)

            st.markdown('<p class="section-header">⚙️ Active Settings</p>', unsafe_allow_html=True)
            df_params = pd.DataFrame({
                "Parameter": list(params.keys()),
                "Value": [f"{v:.4f}" if isinstance(v, float) else str(v) for v in params.values()],
            })
            st.dataframe(df_params, hide_index=True, use_container_width=True)

        with col_b:
            # Main characteristic plot
            fig_char = make_characteristic_plot(relay, result, oem)
            st.plotly_chart(fig_char, use_container_width=True)

        # Trip reason explanation
        st.markdown('<p class="section-header">💡 Decision Analysis</p>', unsafe_allow_html=True)
        ec1, ec2 = st.columns(2)
        with ec1:
            if result["harmonic_blocked"]:
                reason = (f"**Harmonic restraint active.** 2nd harmonic ratio = {h2_pct:.1f}% "
                          f"≥ threshold {params.get('H2_threshold',0.15)*100:.0f}%. "
                          f"Trip blocked — likely transformer energization (inrush) condition.")
            elif result["tripped"]:
                reason = (f"**Differential protection operated.** "
                          f"Idiff = {result['idiff']:.4f} pu exceeds threshold "
                          f"{result['threshold']:.4f} pu by {result['margin']:.4f} pu. "
                          f"This is consistent with an **internal fault** in the protection zone.")
            else:
                reason = (f"**Relay restrained — no operation.** "
                          f"Idiff = {result['idiff']:.4f} pu is {abs(result['margin']):.4f} pu "
                          f"**below** the trip threshold of {result['threshold']:.4f} pu. "
                          f"Condition is within the bias characteristic — consistent with "
                          f"through fault, load, or normal operation.")
            st.info(reason)

        with ec2:
            # OEM-specific equation display
            st.markdown("**Equations applied (this OEM):**")
            if oem == "ABB":
                st.markdown('<div class="eq-box">'
                            'Idiff = |IW1_ref + IW2_ref|<br>'
                            'Ibias = (|IW1_ref| + |IW2_ref|) / 2<br>'
                            'Sec1: Idiff > IdMin<br>'
                            'Sec2: Idiff > IdMin + S2·(Ibias - IBP1)<br>'
                            'Sec3: Idiff > thresh(IBP2) + S3·(Ibias - IBP2)'
                            '</div>', unsafe_allow_html=True)
            elif oem == "Siemens":
                st.markdown('<div class="eq-box">'
                            'Idiff = |Σ Ik_comp|<br>'
                            'Irest ≈ Σ|Ik_comp| / 2<br>'
                            'Region 1: Idiff > IS1 + S1·Ibias<br>'
                            'Region 2: Idiff > thresh(BP) + S2·(Ibias - BP)<br>'
                            'CT-Sat: threshold × CT_sat_factor'
                            '</div>', unsafe_allow_html=True)
            elif oem == "GE":
                st.markdown('<div class="eq-box">'
                            'Idiff = |I1COMP + I2COMP|<br>'
                            'Irest = max(|I1COMP|, |I2COMP|)  ← max-of<br>'
                            'Slope = Idiff / Irest × 100%<br>'
                            'Irest < B1:  Idiff > S1·Irest<br>'
                            'B1≤Irest≤B2: blended slope<br>'
                            'Irest > B2:  Idiff > S2·Irest'
                            '</div>', unsafe_allow_html=True)
            elif oem == "Schneider":
                st.markdown('<div class="eq-box">'
                            'Idiff = |I1 - I2|  (sign convention)<br>'
                            'Ibias = (|I1| + |I2|) / 2<br>'
                            'Slope 1: Idiff > k1·Ibias + IS1<br>'
                            'Slope 2: Idiff > k2·Ibias - (k2-k1)·IS2 + IS1'
                            '</div>', unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────
    # TAB 2 — Scenario Analysis
    # ──────────────────────────────────────────────────────────
    with tab2:
        st.markdown(f"### 🎬 Scenario: {scenario_name}")
        st.markdown("Evaluating all five built-in scenarios with the **current relay settings** to "
                    "show expected protection response across operating conditions.")

        scenario_rows = []
        scenario_figs = {}

        for sc_label, sc_fn in SCENARIO_FUNCS.items():
            sc_mag = 2.5 if "Normal" in sc_label else (5.0 if "Inrush" in sc_label else 3.0)
            sc_kwargs = {}
            if "Inrush" in sc_label:
                sc_kwargs["h2_ratio"] = 0.35
            elif "CT Saturation" in sc_label:
                sc_kwargs["sat_factor"] = 0.4

            try:
                _I1, _I2, _i2nd = sc_fn(magnitude=sc_mag, **sc_kwargs)
            except TypeError:
                _I1, _I2, _i2nd = sc_fn(sc_mag)

            _res = relay.evaluate(_I1, _I2, _i2nd)
            _h2pct = (_i2nd / _res["idiff"] * 100) if _res["idiff"] > 0 else 0

            decision = ("⚠️ TRIP" if _res["tripped"]
                        else ("🔶 BLOCKED" if _res["harmonic_blocked"] else "✅ RESTRAIN"))
            scenario_rows.append({
                "Scenario": sc_label,
                "I1 (pu)": f"{_I1:.3f}",
                "I2 (pu)": f"{_I2:.3f}",
                "Idiff (pu)": f"{_res['idiff']:.4f}",
                "Ibias (pu)": f"{_res['ibias']:.4f}",
                "Threshold (pu)": f"{_res['threshold']:.4f}",
                "H2 (%)": f"{_h2pct:.1f}%",
                "Decision": decision,
                "Margin (pu)": f"{_res['margin']:+.4f}",
            })

        df_sc = pd.DataFrame(scenario_rows)
        st.dataframe(df_sc, hide_index=True, use_container_width=True,
                     column_config={
                         "Decision": st.column_config.TextColumn("Decision", width="medium"),
                     })

        st.markdown("---")
        st.markdown("#### 📈 Scenario Characteristics — All on One Plot")

        fig_all_sc = go.Figure()
        ibias_arr = np.linspace(0, 6, 400)
        thresh_arr = relay.characteristic_curve(ibias_arr)
        fig_all_sc.add_trace(go.Scatter(
            x=ibias_arr, y=thresh_arr,
            mode="lines", line=dict(color=OEM_COLORS[oem], width=3),
            name=f"{oem} Characteristic",
        ))

        sc_colors = {"Internal Fault": "#FF2D55", "External Fault": "#FFD60A",
                     "Inrush": "#FF9500", "CT Saturation": "#BF5AF2", "Normal Load": "#30D158"}
        sc_symbols = {"Internal Fault": "x", "External Fault": "circle",
                      "Inrush": "star", "CT Saturation": "diamond", "Normal Load": "circle-open"}

        for row in scenario_rows:
            sc_short = row["Scenario"].split(" ")[-2] if len(row["Scenario"].split()) > 1 else row["Scenario"]
            idiff_v = float(row["Idiff (pu)"])
            ibias_v = float(row["Ibias (pu)"])
            col_key = [k for k in sc_colors if k.lower() in row["Scenario"].lower()]
            pt_col = sc_colors[col_key[0]] if col_key else "#AAAAAA"
            sym_key = [k for k in sc_symbols if k.lower() in row["Scenario"].lower()]
            pt_sym = sc_symbols[sym_key[0]] if sym_key else "circle"

            fig_all_sc.add_trace(go.Scatter(
                x=[ibias_v], y=[idiff_v],
                mode="markers",
                marker=dict(size=14, color=pt_col, symbol=pt_sym,
                            line=dict(color="white", width=1.5)),
                name=row["Scenario"],
                hovertemplate=f"<b>{row['Scenario']}</b><br>"
                              f"Idiff={idiff_v:.3f}, Ibias={ibias_v:.3f}<br>"
                              f"{row['Decision']}<extra></extra>",
            ))

        fig_all_sc.update_layout(
            **PLOT_LAYOUT,
            title=dict(text=f"<b>{relay.name} — All Scenario Operating Points</b>",
                       font=dict(size=15, color="#00d4ff"), x=0.5),
            xaxis_title="Ibias (pu)", yaxis_title="Idiff (pu)", height=500,
        )
        st.plotly_chart(fig_all_sc, use_container_width=True)

        # Harmonic analysis plot
        st.markdown("#### 🎵 2nd Harmonic Restraint Analysis")
        h2_sweep = np.linspace(0.01, 0.60, 300)
        fig_harm = make_harmonic_plot(
            result["idiff"], h2_sweep,
            params.get("H2_threshold", 0.15), oem
        )
        st.plotly_chart(fig_harm, use_container_width=True)

    # ──────────────────────────────────────────────────────────
    # TAB 3 — OEM Comparison
    # ──────────────────────────────────────────────────────────
    with tab3:
        st.markdown("### 🌐 All OEM Relay Comparison")
        st.markdown(f"Same input currents applied to all four OEM relay models with **default settings**. "
                    f"Currents: I1={I1:.3f} pu, I2={I2:.3f} pu, H2={i2nd:.3f} pu — Scenario: {scenario_name}")

        # Summary table
        comp_rows = []
        for o, r, res in all_results:
            h2pct = (i2nd / res["idiff"] * 100) if res["idiff"] > 0 else 0
            dec = ("⚠️ TRIP" if res["tripped"]
                   else ("🔶 BLOCKED" if res["harmonic_blocked"] else "✅ RESTRAIN"))
            bias_method = ("Max-of" if o == "GE" else
                           "Average" if o in ["ABB", "Siemens", "Schneider"] else "Average")
            comp_rows.append({
                "OEM Relay": r.name,
                "Bias Method": bias_method,
                "Idiff (pu)": f"{res['idiff']:.4f}",
                "Ibias (pu)": f"{res['ibias']:.4f}",
                "Threshold (pu)": f"{res['threshold']:.4f}",
                "Margin (pu)": f"{res['margin']:+.4f}",
                "H2 (%)": f"{h2pct:.1f}",
                "Decision": dec,
            })
        df_comp = pd.DataFrame(comp_rows)
        st.dataframe(df_comp, hide_index=True, use_container_width=True)

        st.markdown("---")
        c_plot1, c_plot2 = st.columns([3, 2])
        with c_plot1:
            fig_cmp = make_comparison_plot(all_results)
            st.plotly_chart(fig_cmp, use_container_width=True)
        with c_plot2:
            fig_bar = make_scenario_bar(all_results)
            st.plotly_chart(fig_bar, use_container_width=True)

        # Key OEM differences explainer
        st.markdown("---")
        st.markdown("### 🔑 Key OEM Differences (from Report)")
        feat_data = {
            "Feature": [
                "Idiff formula",
                "Ibias/Irest method",
                "Slope regions",
                "Breakpoint params",
                "Harmonic restraint",
                "CT saturation handling",
            ],
            "ABB RET615/670": [
                "Vector sum on HV base",
                "Average magnitude",
                "2–3 slope sections",
                "EndSection1/2",
                "2nd+5th+waveform modes",
                "High-slope sections + waveform",
            ],
            "Siemens 7UT6": [
                "Vector sum compensated",
                "Average (stabilizing)",
                "Dual + dynamic restraint",
                "Implicit per-brochure",
                "2nd harmonic (+ 3rd/5th OExc)",
                "Patented CT-sat detector",
            ],
            "GE T60": [
                "I1COMP + I2COMP",
                "max(|I1|, |I2|) — max-of",
                "2 slopes + blend region",
                "Break1 (B1), Break2 (B2)",
                "Adaptive 2nd harm (magnitude+phase)",
                "Max-of bias + high Slope2 (98%)",
            ],
            "MiCOM P63x": [
                "|I1 – I2| after compensation",
                "Average magnitude",
                "2 slopes (K1, K2)",
                "IS2 breakpoint bias",
                "2nd harmonic per-phase",
                "High K2 + IS2 settings",
            ],
        }
        df_feat = pd.DataFrame(feat_data)
        st.dataframe(df_feat, hide_index=True, use_container_width=True)

    # ──────────────────────────────────────────────────────────
    # TAB 4 — Sensitivity Analysis
    # ──────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### 📐 Sensitivity Analysis")
        st.markdown("Vary a single relay parameter across a range and observe how the trip threshold changes.")

        col_sa1, col_sa2 = st.columns(2)
        with col_sa1:
            ibias_test_vals = st.multiselect(
                "Ibias test values (pu)",
                options=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
                default=[0.5, 1.0, 2.0, 4.0],
            )

        # Choose sweep parameter per OEM
        sweep_options = {
            "ABB": {"IdMin": (0.05, 0.60), "Slope2": (10, 80), "Slope3": (20, 100), "EndSection1": (0.5, 3.0)},
            "Siemens": {"IS1": (0.05, 0.50), "Slope1": (10, 60), "Slope2": (30, 100), "Breakpoint": (0.5, 4.0)},
            "GE": {"PKP": (0.05, 0.50), "Slope1": (10, 60), "Slope2": (50, 100), "Break1": (0.3, 3.0)},
            "Schneider": {"K1": (10, 60), "K2": (30, 100), "IS1": (0.05, 0.50), "IS2": (0.5, 5.0)},
        }

        with col_sa2:
            sweep_param = st.selectbox("Parameter to sweep",
                                       options=list(sweep_options[oem].keys()))

        sweep_min, sweep_max = sweep_options[oem][sweep_param]
        sweep_range = np.linspace(sweep_min, sweep_max, 120)

        if ibias_test_vals:
            fig_sweep = make_sweep_plot(relay, oem, ibias_test_vals,
                                        sweep_param, sweep_range)
            st.plotly_chart(fig_sweep, use_container_width=True)
        else:
            st.info("Select at least one Ibias test value above.")

        st.markdown("---")
        st.markdown("#### 📊 Idiff/Ibias Ratio vs Ibias (Security Margin Curve)")
        ibias_arr2 = np.linspace(0.01, 6, 300)
        thresh_arr2 = relay.characteristic_curve(ibias_arr2)
        ratio_arr = result["idiff"] / np.maximum(ibias_arr2, 0.001)
        thresh_ratio = thresh_arr2 / np.maximum(ibias_arr2, 0.001)

        fig_ratio = go.Figure()
        fig_ratio.add_trace(go.Scatter(
            x=ibias_arr2, y=thresh_ratio * 100,
            mode="lines", line=dict(color=OEM_COLORS[oem], width=2.5),
            name="Effective Slope (Threshold/Ibias × 100%)",
            hovertemplate="Ibias=%{x:.2f}, Eff. Slope=%{y:.1f}%<extra></extra>",
        ))
        fig_ratio.add_hline(y=result["idiff"] / max(result["ibias"], 0.001) * 100,
                            line=dict(color="#FF2D55", width=1.5, dash="dash"),
                            annotation_text=f"Operating Id/Ir = {result['idiff']/max(result['ibias'],0.001)*100:.1f}%")

        fig_ratio.update_layout(
            **PLOT_LAYOUT,
            title=dict(text="<b>Effective Slope vs Ibias</b>",
                       font=dict(size=14, color="#00d4ff"), x=0.5),
            xaxis_title="Ibias (pu)", yaxis_title="Effective Slope (%)",
            height=380,
        )
        st.plotly_chart(fig_ratio, use_container_width=True)

    # ──────────────────────────────────────────────────────────
    # TAB 5 — Equations & Reference
    # ──────────────────────────────────────────────────────────
    with tab5:
        st.markdown("### 📖 Equations & Engineering Reference")
        st.markdown("All equations derived from the Differential Protection Report — "
                    "ABB RET615/670, Siemens 7UT6, GE T60, Schneider MiCOM P63x.")

        eq_tab1, eq_tab2, eq_tab3, eq_tab4, eq_tab5 = st.tabs(
            ["Universal", "ABB", "Siemens", "GE T60", "MiCOM"]
        )

        with eq_tab1:
            st.markdown("#### Universal Differential Protection Equations (Report § 2.1, 2.2)")
            st.markdown("""
**Differential (Operate) Current:**
$$I_{diff} = I_1 + I_2$$
where sign of I₂ reflects internal reference (load balance → Idiff ≈ 0)

**Bias (Restraint) Current — Average method:**
$$I_{bias} = \\frac{|I_1| + |I_2|}{2}$$

**Bias — Max-of principle (GE T60):**
$$I_{rest} = \\max(|I_1|, |I_2|)$$

**Generic Trip Condition:**
$$I_{diff} > S(I_{bias}) \\cdot I_{bias} + I_{offset}$$

**Dual-Slope Characteristic (generic, § 3.1):**
- $I_{bias} \\leq I_{BP}$: $\\quad I_{diff} > I_{pickup} + S_1 \\cdot I_{bias}$
- $I_{bias} > I_{BP}$: $\\quad I_{diff} > I_{pickup} + S_1 \\cdot I_{BP} + S_2 \\cdot (I_{bias} - I_{BP})$

**2nd Harmonic Blocking:**
$$\\frac{H_2}{H_1} \\geq \\text{threshold} \\Rightarrow \\text{Block trip}$$
            """)

        with eq_tab2:
            st.markdown("#### ABB RET615 / RET670 (Report § 4.1)")
            st.markdown("""
**Idiff (vector sum on HV base):**
$$I_{diff} = |I_{W1,ref} + I_{W2,ref}|$$

**Ibias (average magnitude):**
$$I_{bias} = \\frac{|I_{W1,ref}| + |I_{W2,ref}|}{2}$$

**Three-slope characteristic (RET670):**
- **Section 1** ($0 \\leq I_{bias} \\leq IBP_1$): $\\quad I_{diff} > I_{dMin}$
- **Section 2** ($IBP_1 < I_{bias} \\leq IBP_2$): $\\quad I_{diff} > I_{dMin} + S_2 \\cdot (I_{bias} - IBP_1)$
- **Section 3** ($I_{bias} > IBP_2$): $\\quad I_{diff} > T_{IBP2} + S_3 \\cdot (I_{bias} - IBP_2)$

where $T_{IBP2} = I_{dMin} + S_2 \\cdot (IBP_2 - IBP_1)$

**Settings:** IdMin (5–50%Ir), Slope2 (25–80%), Slope3, EndSection1/2  
**Harmonic restraint:** 2nd + 5th harmonic + waveform-based blocking modes
            """)

        with eq_tab3:
            st.markdown("#### Siemens SIPROTEC 4 7UT6 (Report § 4.2)")
            st.markdown("""
**Idiff:**
$$I_{diff} = \\left|\\sum_k I_{k,comp}\\right|$$

**Irest (stabilising current):**
$$I_{rest} \\approx \\frac{\\sum_k |I_{k,comp}|}{2}$$

**Dual-slope biased characteristic:**
- Region 1 ($I_{bias} \\leq BP$): $\\quad I_{diff} > IS_1 + S_1 \\cdot I_{bias}$
- Region 2 ($I_{bias} > BP$): $\\quad I_{diff} > T_{BP} + S_2 \\cdot (I_{bias} - BP)$

**CT Saturation enhancement:**
$$T_{eff} = T_{base} \\times k_{sat}$$

where $k_{sat}$ is the CT saturation multiplier (dynamic, applied when saturation detected)

**Special:** Patented CT-saturation detector increases restraint for external faults  
**Harmonic:** 2nd harmonic inrush + 3rd/5th harmonic overexcitation restraint
            """)

        with eq_tab4:
            st.markdown("#### GE Multilin T60 (Report § 4.3)")
            st.markdown("""
**Magnitude compensation coefficients:**
$$M(w) = \\frac{CT_{prim}(w) \\cdot V_{nom}(w)}{CT_{prim}(w_{ref}) \\cdot V_{nom}(w_{ref})}$$

**Compensated currents:**
$$I_{1,COMP} = C_1 M_1 \\frac{I_{1,SEC}}{CT_1}, \\quad I_{2,COMP} = C_2 M_2 \\frac{I_{2,SEC}}{CT_2}$$

**Idiff:**
$$I_{diff} = |I_{1,COMP} + I_{2,COMP}|$$

**Ibias (max-of principle — high stability):**
$$I_{rest} = \\max(|I_{1,COMP}|, |I_{2,COMP}|)$$

**Slope definition:**
$$\\text{Slope} = \\frac{I_{diff}}{I_{rest}} \\times 100\\%$$

**T60 Piecewise Characteristic:**
- $I_{rest} < B_1$: $\\quad I_{diff} > S_1 \\cdot I_{rest}$ (+ PKP floor)
- $B_1 \\leq I_{rest} \\leq B_2$: blended transition (linear interpolation)
- $I_{rest} > B_2$: $\\quad I_{diff} > S_2 \\cdot I_{rest}$ ($S_2 \\approx 90$–$98\\%$)
            """)

        with eq_tab5:
            st.markdown("#### Schneider/Alstom MiCOM P63x (Report § 4.4)")
            st.markdown("""
**Idiff (difference form after compensation):**
$$I_{diff} = |I_1 - I_2|$$

**Ibias (average bias):**
$$I_{bias} = \\frac{|I_1| + |I_2|}{2}$$

**MiCOM Characteristic (from P54x calculation sheet, Report § 3.3):**

Initial pickup at zero bias:
$$|I_{diff}| > \\frac{IS_1}{1 - 0.5 k_1}$$

Slope 1 region ($I_{bias} \\leq IS_2$):
$$|I_{diff}| > k_1 |I_{bias}| + IS_1$$

Slope 2 region ($I_{bias} > IS_2$):
$$|I_{diff}| > k_2 |I_{bias}| - (k_2 - k_1) IS_2 + IS_1$$

**Settings:** K1 (slope 1, %), K2 (slope 2, %), IS1 (pickup, pu), IS2 (breakpoint bias, pu)  
**Typical:** K1=30%, K2=50%, IS2 at 3 pu, verified in P63x test reports
            """)

        st.markdown("---")
        st.markdown("#### 📊 OEM Feature Comparison Table (Report § 5)")
        feat2 = {
            "OEM Relay": ["ABB RET615/670", "Siemens 7UT6", "GE T60", "MiCOM P63x"],
            "Ibias Method": ["Average magnitude", "Average (stabilizing)", "Max-of principle", "Average magnitude"],
            "No. Slopes": ["2–3 (Sections 1/2/3)", "2 + dynamic CT-sat", "2 + blend region", "2 (K1, K2)"],
            "Breakpoints": ["EndSection1, EndSection2", "Breakpoint (BP)", "Break1 (B1), Break2 (B2)", "IS2"],
            "Harmonic Modes": ["2nd+5th+waveform", "2nd + 3rd/5th OExc", "Adaptive 2nd (mag+phase)", "2nd (per-phase)"],
            "CT Sat Logic": ["High-slope + waveform", "Patented detector", "Max-of + S2≈98%", "High K2 + IS2 settings"],
            "Instantaneous Stage": ["High Operate Value", "IDIFF>>", "87/50 highset", "High-set stage"],
        }
        df_feat2 = pd.DataFrame(feat2)
        st.dataframe(df_feat2, hide_index=True, use_container_width=True)

    # ── Footer
    st.markdown("---")
    st.markdown(
        '<p style="text-align:center; color:#445566; font-size:0.8rem;">'
        '⚡ Differential Protection Simulator — Based on ABB RET615/670, Siemens 7UT6, GE T60, Schneider MiCOM P63x relay logic. '
        'All equations from the Differential Protection Report. For engineering validation purposes.</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
