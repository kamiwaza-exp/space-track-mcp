"""Generate synthetic .eph ephemeris files per readme_eph.md format."""
import argparse
import math
import random


def random_coeff(scale):
    return random.uniform(-scale, scale)


def fmt_coeff(val):
    # Format like Fortran scientific notation with E±XX (e.g. 0.65393742E-04)
    if val == 0.0:
        return " 0.00000000E+00"
    exp = math.floor(math.log10(abs(val)))
    mantissa = val / (10**exp)
    # Shift to 0.xxx format
    mantissa /= 10
    exp += 1
    sign = "+" if exp >= 0 else "-"
    return f" {mantissa:+.8f}E{sign}{abs(exp):02d}".replace("+", " ").replace("- ", "-")


def write_record(f, time_ms, x, y, z, vx, vy, vz):
    # State vector line
    f.write(
        f"{time_ms:.3f}    {x:.6f}    {y:.6f}     {z:.6f}     "
        f"{vx:.9f}    {vy:.9f}     {vz:.9f}\n"
    )

    # 21 polynomial coefficients across 3 lines, 7 per line
    # Coefficients shrink in magnitude each line
    scales = [1e-4, 1e-6, 1e-8]
    coeffs = []
    for scale in scales:
        coeffs.extend([random_coeff(scale) for _ in range(7)])

    for row in range(3):
        line = "".join(fmt_coeff(coeffs[row * 7 + i]) for i in range(7))
        f.write(line + "\n")


def generate_eph(filename, norad_id=25537, num_records=24406):
    bstar = 0.748326768599549e-01
    ref_radius = 0.637663330000000e+04
    epoch_ms = 2026051327025.501
    inclination = 18.948

    # Approximate orbital period for LEO (~100 min), in ms
    period_ms = 100 * 60 * 1000
    record_interval_ms = period_ms / num_records

    with open(filename, "w") as f:
        # Header line
        f.write(
            f"{norad_id} {bstar:.15E} {ref_radius:.13E} {epoch_ms:.3f}    "
            f"{inclination:.3f}                                  SP\n"
        )

        # Sample circular LEO orbit (simplified, not physically propagated)
        r = 7000.0  # km, orbit radius
        v = 7.546  # km/s, approximate circular velocity at 7000 km
        inc = math.radians(inclination)

        for i in range(num_records):
            t = i * record_interval_ms
            theta = 2 * math.pi * i / num_records  # true anomaly

            # Position in orbital plane, rotated by inclination
            x = r * math.cos(theta)
            y = r * math.sin(theta) * math.cos(inc)
            z = r * math.sin(theta) * math.sin(inc)

            # Velocity (perpendicular to position in orbital plane)
            vx = -v * math.sin(theta)
            vy = v * math.cos(theta) * math.cos(inc)
            vz = v * math.cos(theta) * math.sin(inc)

            time_ms = epoch_ms - 10_000_000 + t  # offset from epoch
            write_record(f, time_ms, x, y, z, vx, vy, vz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a sample .eph ephemeris file.")
    parser.add_argument("output", nargs="?", default="sample.eph", help="Output filename")
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=24406,
        help="Number of records to generate (default: 24406)",
    )
    args = parser.parse_args()

    generate_eph(args.output, num_records=args.count)
    print(f"Wrote {args.count} records to {args.output}")
