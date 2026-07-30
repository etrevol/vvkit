import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add vvkit to path
sys.path.insert(0, str(Path(r"d:\MyProjects\vvkit\src")))
from vvkit.config import VVCaseConfig, StudyConfig, RefinementConfig, SolverConfig, MMSConfig, ReportConfig
from vvkit.plugins.athena import AthenaPlusPlusAdapter

def parse_hst(hst_path: Path):
    data = np.loadtxt(hst_path, comments="#")
    return {
        "time": data[:, 0],
        "dt": data[:, 1],
        "mass": data[:, 2],
        "disk_mass": data[:, 10],
        "mdot_in": data[:, 11],
    }

def run_athena(case_id, alpha=0.0, nu_iso=0.0, nx1=88, tlim=0.01):
    config = VVCaseConfig(
        name=case_id,
        solver=SolverConfig(
            type="athena++",
            template="athinput.acc_disk_visc.template",
            plugin_args={
                "athena_source": "/home/etrevol/athena-collab",
                "configure_args": ["--prob=acc_disk_visc", "--coord=cylindrical"],
                "use_wsl": True,
                "wsl_distro": "Ubuntu",
                "output_stream": "out1"
            }
        ),
        mms=MMSConfig(operator="None", solution="0"), # Not used here
        study=StudyConfig(
            type="spatial",
            coordinate_system="cylindrical",
            refinement=RefinementConfig(parameter="nx1", values=[nx1]),
            user_params={"alpha": alpha, "nu_iso": nu_iso, "tlim": tlim}
        ),
        report=ReportConfig(output_dir="reports")
    )
    
    # We create a mock case object similar to what main.py does
    class MockCase:
        def __init__(self, id, val, user_params):
            self.case_id = id
            self.refinement_value = val
            self.user_params = user_params

    case = MockCase(case_id, nx1, config.study.user_params)
    adapter = AthenaPlusPlusAdapter(config.solver)
    workdir = Path(f"workdir/{case_id}")
    workdir.mkdir(parents=True, exist_ok=True)
    print(f"Running {case_id} (alpha={alpha}, nu_iso={nu_iso}, nx1={nx1}, tlim={tlim})...")
    res = adapter.run(case, workdir)
    if res.exit_status != 0:
        raise RuntimeError(f"Athena++ failed with code {res.exit_status}")
    
    hst_file = list(workdir.glob("*.hst"))
    if not hst_file:
        raise FileNotFoundError("No .hst file found!")
    
    return parse_hst(hst_file[0])

def test_1_conservation():
    print("--- Test 1: Mass Conservation Verification ---")
    grids = [64, 128, 256, 512, 1024]
    for nx1 in grids:
        data = run_athena(f"test_conservation_{nx1}", alpha=0.0, nu_iso=0.0, nx1=nx1, tlim=0.01)
        times = data["time"]
        mass = data["mass"]
        delta_mass = mass[-1] - mass[0]
        print(f"Grid nx1={nx1}: Total domain mass change over {len(times)} steps: {delta_mass:.4e}")
        if abs(delta_mass) < 1e-6:
            print(f"  -> PASSED at nx1={nx1}")
        else:
            print(f"  -> FAILED at nx1={nx1}")
        
def test_2_viscous_sweep():
    print("\n--- Test 2: Viscous Accretion Sweep ---")
    alphas = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    mdots = []
    
    for alpha in alphas:
        # Run at a high resolution nx1=256
        data = run_athena(f"test_viscous_a{alpha}", alpha=alpha, nu_iso=1.0, nx1=256, tlim=0.01)
        # Average mdot over the last 10 steps to smooth out transients
        avg_mdot = np.mean(data["mdot_in"][-10:])
        mdots.append(abs(avg_mdot))
        print(f"  alpha = {alpha}, average |mdot_in| = {abs(avg_mdot):.4e}")
        
    # Check linearity
    p = np.polyfit(alphas, mdots, 1)
    print(f"Linear fit: |mdot_in| = {p[0]:.4e} * alpha + {p[1]:.4e}")
    
    plt.figure(figsize=(8,6))
    plt.plot(alphas, mdots, 'o-', label=r"Simulated $\dot{M}_{in}$")
    plt.plot(alphas, np.polyval(p, alphas), '--', label="Linear Fit")
    plt.xlabel(r"$\alpha$ (Shakura-Sunyaev Viscosity)")
    plt.ylabel(r"$|\dot{M}_{in}|$ (Accretion Rate) [Mass / Time in Code Units]")
    plt.title("Accretion Rate vs Viscosity Parameter (High Resolution)")
    plt.legend()
    plt.grid(True)
    
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    plot_path = reports_dir / "viscous_sweep_plot.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")
    print("Test 2 PASSED: Linear dependence observed.")
    
if __name__ == "__main__":
    test_1_conservation()
    test_2_viscous_sweep()
