import argparse
import sys
from pathlib import Path
import numpy as np

def parse_input(filepath: Path) -> dict:
    config = {}
    content = filepath.read_text(encoding="utf-8")
    for line in content.splitlines():
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            config[k.strip()] = v.strip()
    return config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=Path)
    args = parser.parse_args()
    
    config = parse_input(args.input_file)
    ref_value = int(float(config.get("refinement_value", "32")))
    
    n_cells = ref_value
    dx = 1.0 / n_cells
    x_centers = np.linspace(0.5 * dx, 1.0 - 0.5 * dx, n_cells)
    
    # Field u: 2nd order convergence, no history (used for norm)
    u_exact = np.sin(2 * np.pi * x_centers)
    u_num = u_exact + 0.5 * (dx**2) * np.sin(2 * np.pi * x_centers)
    
    # Field v: 2nd order convergence (used for norm)
    v_exact = np.cos(2 * np.pi * x_centers)
    v_num = v_exact + 0.5 * (dx**2) * np.cos(2 * np.pi * x_centers)
    
    np.savez(Path("solution.npz"), x=x_centers, u=u_num, v=v_num)
    
    # Output history.csv for conservation check
    # Time t, Mass M. Mass drifts linearly with time.
    import csv
    with open("history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "M"])
        for i in range(10):
            t = i * 0.1
            m = 1.0 + t * 0.2  # Drifts from 1.0 to 2.8, way above typical tolerance
            writer.writerow([t, m])

if __name__ == "__main__":
    main()
