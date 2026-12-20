# picasso

Research and prototyping project for a nuclear power plant (NPP) cybersecurity
product based on **Physical Process State Consistency Verification**.

## What it does

Traditional industrial safety systems check whether each individual variable
exceeds a hard limit (e.g. `T > 300 °C`). picasso instead checks whether the
*relationships between* variables obey known physical laws.

A set of physical variables (temperatures, pressures, flow rates, power levels)
is read from the plant's DCS/SCADA system, substituted into simplified physical
model equations (mass/energy/momentum conservation, heat transfer, neutron
kinetics), and used to compute expected values for other variables. Those
expectations are compared against actual sensor readings. If the residuals
exceed a dynamic tolerance `ε` — rather than a fixed threshold — the system
flags a potential coordinated sensor-data attack, even when every individual
sensor reading lies within its normal operating range.

## Repository layout

| Directory | Purpose |
|-----------|---------|
| `pwr-sim/` | PINN-based transient simulation engine (neutronics, heat conduction, thermal-hydraulics, steam generator, turbine). |
| `pwr-verify/` | Physical Process State Consistency Verification engine (residual computation, anomaly detection, Modbus TCP integration, dashboard). |
| `ppt/` | Beamer slides. Not version-controlled (see `.gitignore`). |

## External repositories

The following third-party repositories are used as references or data and are
intentionally excluded from this repository (see `.gitignore`). Clone them into
the indicated locations only if you need them:

| Repository | Purpose | Clone command |
|------------|---------|---------------|
| [PyRK](https://github.com/pyrk/pyrk) | Python point-kinetics + thermal-hydraulics simulator. | `git clone https://github.com/pyrk/pyrk.git pwr-verify/src/simulator/pyrk` |
| [BEAVRS](https://github.com/mit-crpg/BEAVRS) | MIT PWR benchmark specifications and data. | `git clone https://github.com/mit-crpg/BEAVRS.git pwr-verify/data/BEAVRS` |
| [AGN-201 Digital Twin](https://github.com/IdahoLabUnsupported/agn201_Digital_Twin) | Reference architecture for a reactor digital twin. | `git clone https://github.com/IdahoLabUnsupported/agn201_Digital_Twin.git pwr-sim/reference/agn201_Digital_Twin` |

## Setup

Dependencies are listed in `pwr-sim/requirements.txt` and
`pwr-verify/requirements.txt` (or `pwr-verify/environment.yml`).
