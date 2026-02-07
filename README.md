# Torpedo Bat Simulation

A physics-based simulation study evaluating whether "torpedo-style" baseball bats—with a localized mass bulge at the hitter's contact hotspot—produce meaningful gains in exit velocity (EV) or home-run probability.

## Summary

This project uses 2025 Statcast data for three MLB hitters (Rafael Devers, Willy Adames, Jung Hoo Lee) to simulate bat-ball collisions under different bat designs. The key findings:

- **Mass-preserving torpedo designs** yield very small EV gains (~0.1 mph)
- **+2 oz torpedo designs** increase EV by ~0.8 mph mean, ~1.0 mph at P90
- **HR-proxy gains remain effectively zero** in all conditions

The results suggest that hotspot-centered mass redistribution alone is unlikely to materially affect HR outcomes under the modeled assumptions.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the simulation with default settings:

```bash
python run_torpedo.py
```

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `--year` | Statcast season year | Previous year |
| `--out` | Output directory | `outputs/torpedo` |
| `--n-main` | Main simulation samples | 8000 |
| `--bootstrap` | Number of bootstrap iterations | 200 |
| `--n-boot` | Samples per bootstrap | 2000 |
| `--n-sens` | Samples for sensitivity analysis | 3000 |
| `--skip-bootstrap` | Skip bootstrap analysis | False |
| `--skip-sensitivity` | Skip sensitivity sweep | False |

### Example

```bash
python run_torpedo.py --year 2025 --out outputs/my_run --bootstrap 100
```

## Output Files

The simulation generates CSV files in the output directory:

- `torpedo_results.csv` - Full results for all designs
- `summary.csv` - Best vs baseline comparison per player
- `bootstrap_deltas.csv` - Bootstrap sample deltas
- `bootstrap_summary.csv` - Bootstrap 95% CI summary
- `sensitivity_deltas.csv` - Sensitivity sweep results
- `sensitivity_summary.csv` - Sensitivity ranges

## Methods

### Bat Geometry

Baseline bat: 33.5-inch one-piece wood bat with 12.5-inch barrel. Torpedo designs add a Gaussian radius bulge centered at the player's inferred contact hotspot:

```
r(x) = r_0(x) + a * exp(-0.5 * ((x - c) / w)^2)
```

Where `c` is the hotspot location, `w=2` inches (width), and `a=0.06` inches (amplitude).

### Mass Modes

1. **Preserve mass**: Density scaled so total mass equals baseline
2. **+2 oz**: Density scaled so total mass is at most baseline + 2 oz

### Hotspot Inference

Contact location is inferred from Statcast batted-ball events by inverting the effective mass equation using measured pitch speed, bat speed, and launch speed.

### Collision Model

1D collision with effective coefficient of restitution (COR) and penalties for off-center impacts:

```
v_out = ((m_b - e*m_eff) / (m_b + m_eff)) * u_ball + ((1+e)*m_eff / (m_b + m_eff)) * u_bat
```

## Project Structure

```
torpedo_github/
├── run_torpedo.py      # Main simulation script
├── batopt/             # Bat physics library
│   ├── geometry.py     # Bat profile geometry
│   ├── inertial.py     # Mass and MOI calculations
│   ├── swing.py        # Swing speed model
│   ├── collision.py    # Ball-bat collision physics
│   ├── evaluate.py     # Design evaluation
│   └── ...
├── paper/
│   ├── paper.tex       # LaTeX paper
│   └── paper.pdf       # Compiled paper
├── requirements.txt
└── README.md
```

## Paper

See `paper/paper.pdf` for the full technical paper with methodology, results tables, and references.

## Data Source

Player data is fetched from MLB Statcast via the [pybaseball](https://github.com/jldbc/pybaseball) library.

## License

MIT

## Author

Siddharth Ramakrishnan (siddharth.r.ramakrishnan@gmail.com)
