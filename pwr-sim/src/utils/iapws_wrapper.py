"""
IAPWSWrapper — IAPWS-IF97 water/steam property interface.

Wraps the iapws library for water/steam thermodynamic property queries.
Used by thermal_hydraulic and SG PINNs.

See: docs/api-spec.md
"""
try:
    from iapws import IAPWS97
    _IAPWS_AVAILABLE = True
except ImportError:
    _IAPWS_AVAILABLE = False


class IAPWSWrapper:
    """IAPWS-IF97 water/steam property interface."""

    def __init__(self):
        if not _IAPWS_AVAILABLE:
            raise ImportError(
                "iapws library is required. Install with: pip install iapws")

    # ---- Enthalpy ----
    def h_pt(self, p: float, T: float) -> float:
        """Specific enthalpy [kJ/kg] at given pressure and temperature.
        Args: p [MPa], T [K]
        """
        steam = IAPWS97(P=p, T=T)
        return steam.h

    # ---- Density ----
    def rho_pt(self, p: float, T: float) -> float:
        """Density [kg/m³] at given pressure and temperature."""
        steam = IAPWS97(P=p, T=T)
        return steam.rho

    # ---- Isobaric heat capacity ----
    def cp_pt(self, p: float, T: float) -> float:
        """Specific heat capacity at constant pressure [kJ/(kg·K)]."""
        steam = IAPWS97(P=p, T=T)
        return steam.cp

    # ---- Thermal conductivity ----
    def k_pt(self, p: float, T: float) -> float:
        """Thermal conductivity [W/(m·K)]."""
        steam = IAPWS97(P=p, T=T)
        return steam.k

    # ---- Dynamic viscosity ----
    def mu_pt(self, p: float, T: float) -> float:
        """Dynamic viscosity [Pa·s]."""
        steam = IAPWS97(P=p, T=T)
        return steam.mu

    # ---- Saturation temperature ----
    def T_sat(self, p: float) -> float:
        """Saturation temperature [K] at given pressure [MPa]."""
        steam = IAPWS97(P=p, x=0)
        return steam.T

    # ---- Bulk property query ----
    def get_properties(self, p: float, T: float) -> dict:
        """Return all properties at once as a dict."""
        steam = IAPWS97(P=p, T=T)
        return {
            'h': steam.h,
            'rho': steam.rho,
            'cp': steam.cp,
            'k': steam.k,
            'mu': steam.mu,
            's': steam.s,
            'v': steam.v,
        }
