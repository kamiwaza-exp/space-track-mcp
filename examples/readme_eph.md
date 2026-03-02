# Ephemeris (.eph) File Format

## Overview

`.eph` files contain **Special Perturbations (SP) ephemeris data** for Earth-orbiting satellites. Each file describes the trajectory of a single satellite as a time series of state vectors paired with polynomial correction coefficients, allowing high-fidelity interpolation of position and velocity between epochs.

The format is associated with astrodynamics tools such as STK (Systems Tool Kit) and similar orbit analysis software.

---

## File Structure

A file consists of one header line followed by any number of 4-line records.

### Header Line

```
25537 7.48326768599549E-02 6.3766333000000E+03 2026051327025.501    18.948                                  SP
```

| Field | Example | Description |
|---|---|---|
| NORAD ID | `25537` | Satellite catalog number (e.g., 25537 = NOAA-19) |
| B\* drag term | `7.483E-02` | Ballistic coefficient used in drag modeling |
| Reference radius | `6.377E+03` | Reference Earth radius in km |
| Epoch | `2026051327025.501` | Reference epoch in milliseconds |
| Inclination | `18.948` | Orbital inclination in degrees |
| Type | `SP` | Propagation type: Special Perturbations |

### Record (4 lines per entry)

**Line 1 — State Vector**

```
2016057932065.991    -3804.372921    -1702.317965     6943.690492     5.846020692    -7.691216926     1.200464004
```

| Field | Units | Description |
|---|---|---|
| Time | ms | Record epoch in milliseconds |
| X, Y, Z | km | Position in ECI or ECEF frame |
| Vx, Vy, Vz | km/s | Velocity components |

**Lines 2–4 — Polynomial Coefficients**

```
   0.65393742E-04 -0.16496612E-04  0.45787625E-03  ...
  -0.46188325E-06  0.76632276E-08  0.44216924E-09  ...
   0.31167828E-10  0.56944713E-08 -0.36268835E-07  ...
```

21 coefficients total (7 per line), formatted in Fortran-style scientific notation. Coefficients decrease in magnitude with each line (~1e-4, ~1e-6, ~1e-8), and are used to interpolate state between record epochs.

### Line Count

```
total lines = 1 + (num_records × 4)
```

A file with 24,406 records = **97,625 lines**.

---

## Sample Data

```
25537 7.483267685995490E-02 6.3766333000000E+03 2026051327025.501    18.948                                  SP
2016057932065.991    -3804.372921    -1702.317965     6943.690492     5.846020692    -7.691216926     1.200464004
   0.65393742E-04 -0.16496612E-04  0.45787625E-03  0.62553659E-05 -0.11464729E-05  0.34859718E-04  0.36689126E-07
  -0.46188325E-06  0.76632276E-08  0.44216924E-09 -0.27368952E-07  0.72276509E-08 -0.75548846E-08 -0.25225379E-10
   0.31167828E-10  0.56944713E-08 -0.36268835E-07  0.20582438E-07  0.91274338E-10 -0.62678784E-11  0.56852352E-10
```

---

## Generator Script

`generate_eph.py` produces synthetic `.eph` files with a simplified circular LEO orbit and randomized polynomial coefficients matching the expected magnitude ranges.

### Requirements

Python 3 standard library only — no additional dependencies.

### Usage

```
python3 generate_eph.py [output] [-n COUNT]
```

| Argument | Default | Description |
|---|---|---|
| `output` | `sample.eph` | Output file path |
| `-n`, `--count` | `24406` | Number of records to generate |

### Examples

```bash
# Generate default 24,406 records to sample.eph
python3 generate_eph.py

# Generate 100 records to sample.eph
python3 generate_eph.py -n 100

# Generate 500 records to a named file
python3 generate_eph.py -n 500 output.eph
```

### Notes

- The orbit model is a **simplified circular orbit** — not physically propagated. Positions and velocities are analytically computed from a fixed radius and inclination.
- Polynomial coefficients are **randomly generated** within magnitude ranges observed in real SP ephemeris data. They do not represent actual perturbation corrections.
- The script defaults to NORAD ID 25537 (NOAA-19) with parameters drawn from the original sample file.

---

## MCP Integration

The Space-Track MCP includes tools to read and use `.eph` files:

### Tools

| Tool | Purpose |
|------|---------|
| `eph_read` | Parse a .eph file and return header + state vectors. Use `max_records` and `stride` to limit output size. |
| `eph_to_orbit_state` | Extract one record as a state dict for `orbit_propagate`. |

### Workflow: Propagate from .eph

1. **Read ephemeris data:**
   ```
   eph_read(file_path="examples/sample.eph", max_records=50)
   ```

2. **Get a state for propagation:**
   ```
   eph_to_orbit_state(file_path="examples/sample.eph", record_index=0)
   ```

3. **Propagate from that state:**
   ```
   orbit_propagate(
     satellites=[<satellite from step 2>],
     duration_seconds=3600,
     step_seconds=60,
     propagator="numerical"
   )
   ```

The `orbit_propagate` tool accepts `state: {epoch, position_km, velocity_km_s, frame}` in addition to TLE. The `eph_to_orbit_state` tool produces exactly that format.

### Time interpretation

`.eph` times are in milliseconds. By default, `assume_unix_time=True` interprets them as milliseconds since Unix epoch for `time_iso` conversion. If your .eph uses a different time base (e.g. mission elapsed time), set `assume_unix_time=False` and use `time_ms` directly.
