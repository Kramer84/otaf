<a id="readme-top"></a>

[![PyPI][pypi-shield]][pypi-url]
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]

<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://github.com/Kramer84/otaf">
    <img src="https://raw.githubusercontent.com/Kramer84/otaf/main/logo/logo.png" alt="Logo" width="333" height="333" onerror="this.style.display='none'">
  </a>

<h3 align="center">OTAF</h3>

  <p align="center">
    <strong>Open Tolerance Analysis Framework</strong>
    <br />
    A scientific Python framework for statistical tolerance analysis of over-constrained mechanical assemblies using linear system-of-constraints optimization.
    <br />
    <br />
    Install from <a href="https://pypi.org/project/otaf/">PyPI</a>: <code>pip install otaf</code>
    <br />
    <br />
    <a href="https://kramer84.github.io/otaf/">Explore the docs</a>
    &middot;
    <a href="https://github.com/Kramer84/otaf/issues">Report Bug</a>
    &middot;
    <a href="https://github.com/Kramer84/otaf/issues">Request Feature</a>
  </p>
</div>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#key-methodology">Key Methodology</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#framework-assumptions--capabilities">Framework Assumptions & Capabilities</a></li>
    <li><a href="#related-tools">Related Tools</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#citing-and-changes">Citing and Changes</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
<li><a href="#mathematical-literature-references">Mathematical & Literature References</a></li>
  </ol>
</details>

## About The Project

**OTAF (Open Tolerance Analysis Framework)** is an open-source, research-driven Python library designed to perform statistical tolerance analysis on over-constrained rigid mechanical assemblies. Developed as part of a PhD thesis funded by the French National Research Agency (ANR), the framework maps manufacturing deviations and mechanical joints into standard optimization matrices to evaluate assembly conditions under uncertainty.

In industrial systems with clearances and multi-point contacts (over-constrained mechanisms), the relative kinematics of parts cannot be defined by standard algebraic equations. OTAF solves this by constructing a math-based **System of Constraints (SOC)**, converting 3D variational geometry challenges into bounded linear programming optimizations.

### Key Methodology

The framework transitions high-level assembly descriptions into rigorous mathematical structures through a two-layer model:
1. **Compatibility Loops (Equalities):** Closed kinematic chains (3D tolerance stack-ups) that govern global structural behavior. These are represented as linear matrix operations:
   $$A_{eq,Def} \cdot X + A_{eq,Gap} \cdot Y + K_{eq} = 0$$
2. **Interface Constraints (Inequalities):** Local contact interactions mapped at boundary contour points across matching feature surfaces. These ensure no material interpenetration occurs:
   $$A_{ub,Def} \cdot X + A_{ub,Gap} \cdot Y + K_{ub} \ge 0$$

Where $X$ represents the elementar manufacturing defect vectors ($D$), $Y$ captures internal clearance and gap freedoms ($g$), and $K$ represents nominal constants. 

By injecting an auxiliary slack variable $s$ into the interface constraints via `embedOptimizationVariable()`, the framework determines structural assemblability based on the sign of $s$. If optimization yields $s < 0$, the manufacturing defects exceed the system's geometric compensation capacity, signaling an assembly failure.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

* **Core Mathematics & Symbols:** [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [SymPy](https://www.sympy.org/)
* **Uncertainty Quantification:** [OpenTURNS](https://openturns.github.io/www/)
* **Execution & Parallelization:** [Joblib](https://joblib.readthedocs.io/)
* **Type Integrity Checking:** [Beartype](https://github.com/beartype/beartype)
* **3D Mesh Rendering & Visualization:** [Trimesh](https://github.com/mikedh/trimesh), [Pytransform3d](https://github.com/dfki-ric/pytransform3d)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting Started

### Prerequisites

OTAF requires Python $\ge$ 3.10. It is highly recommended to isolate installation dependencies inside a virtual environment or Conda environment.

```bash
python3 -m venv otaf_env
source otaf_env/bin/activate

```

### Installation

Install OTAF directly from the [Python Package Index (PyPI)](https://pypi.org/project/otaf/), with the optional dependencies you need:

```bash
pip install otaf              # base structural engine
pip install "otaf[viz]"       # 3D visualization and geometry tools
pip install "otaf[surrogate]" # neural network surrogate modeling (PyTorch)
pip install "otaf[all]"       # everything, including the documentation tools
```

Or install the development version from source:

```bash
# Clone the repository
git clone https://github.com/Kramer84/otaf.git
cd otaf

pip install .
```

## Usage

### 1. High-Level Assembly Input Formats

Design configurations are passed to the `AssemblyDataProcessor` as nested dictionaries. Features are configured via explicit alphanumeric keys (e.g., Part `1`, surface `a`, point `A0` is labeled `P1aA0`). Coordinate points can be defined natively within global reference frames or mapped relative to local surfaces.

This is the 2D reference model: a 99.8 mm wide block in a 100 mm wide pocket.

```python
import numpy as np
import otaf

X1, X2, X3 = 99.8, 100.0, 10.0
x, y, z = np.eye(3)


def part(width, partner, frames):
    """Plane features a (left wall), b (right wall) and c (bottom) of a part."""
    points = {
        "a": {"A0": (0, X3 / 2, 0), "A1": (0, X3, 0), "A2": (0, 0, 0)},
        "b": {"B0": (width, X3 / 2, 0), "B1": (width, X3, 0), "B2": (width, 0, 0)},
        "c": {"C0": (width / 2, 0, 0), "C1": (0, 0, 0), "C2": (width, 0, 0)},
    }
    return {
        face: {
            "FRAME": frames[face],
            "POINTS": {k: np.array(v, dtype=float) for k, v in points[face].items()},
            "TYPE": "plane",
            "INTERACTIONS": [f"P{partner}{face}"],
            "CONSTRAINTS_D": ["NONE"] if face == "b" else ["PERFECT"],
            "CONSTRAINTS_G": ["SLIDING"] if face == "c" else ["FLOATING"],
        }
        for face in "abc"
    }


frames_1 = {"a": np.array([-x, -y, z]), "b": np.eye(3), "c": np.array([-y, x, z])}
frames_2 = {"a": np.eye(3), "b": np.array([-x, -y, z]), "c": np.array([y, -x, z])}

system_data = {
    "PARTS": {
        "1": part(X1, "2", frames_1),
        "2": part(X2, "1", frames_2),
    },
    "LOOPS": {
        "COMPATIBILITY": {
            "L0": "P1cC0 -> P2cC0 -> P2aA0 -> P1aA0",
            "L1": "P1cC0 -> P2cC0 -> P2bB0 -> P1bB0",
        }
    },
    "GLOBAL_CONSTRAINTS": "2D_NZ",
}
```

### 2. Matrix Compilation and Feasibility Execution

Once parsed, structural boundaries pass into the constraint compiler to generate standard optimization targets:

```python
from scipy.optimize import linprog

adp = otaf.AssemblyDataProcessor(system_data)
adp.generate_expanded_loops()
clh = otaf.CompatibilityLoopHandling(adp)
ilh = otaf.InterfaceLoopHandling(adp, clh, circle_resolution=8)
soc = otaf.SystemOfConstraintsAssemblyModel(
    clh.get_compatibility_expressions(), ilh.get_interface_expressions()
)
soc.embedOptimizationVariable()  # adds the slack variable s

c, a_ub, b_ub, a_eq, b_eq, bounds = soc(np.zeros(soc.nD))  # no deviation
result = linprog(c, A_ub=a_ub, b_ub=b_ub[:, 0], A_eq=a_eq, b_eq=b_eq[:, 0], bounds=bounds)
slack = -result.fun
print(round(slack, 6))
```

This prints `0.1`: half of the 0.2 mm clearance, so the assembly without defects fits. The [input format guide](https://kramer84.github.io/otaf/guide/input_format.html) explains every key.

### Local Documentation Compilation

To build full API reference catalogs locally, verify `pandoc` is present on your local system:

```bash
sudo apt install pandoc
sphinx-apidoc -o docs/source src/otaf
cd docs/
make clean
make html

```

## Framework Assumptions & Capabilities

* **Dual Probabilistic Scope:** Natively handles classical statistical tolerance analyses using fixed vectors of random standard distributions. For advanced reliability workflows, it supports epistemic uncertainty methods (imprecise probabilities) to trace upper and lower response envelopes (probability-boxes) by altering standard deviation allocations ($\lambda$-spaces) and internal variable correlations.
* **Rigid Variational Modeling:** Analysis is strictly bounded to rigid transformations (translations and rotations). Non-rigid parameters, micro-deformations, thermal growth, and volumetric stress changes are excluded.
* **Manual Feature Injections:** Custom operational requirements or functional conditions can be injected manually into the optimization queue as additional independent vector loops.
* **Computational Scaling & Surrogates:** Standard Monte Carlo studies ($10^6$ trials) scale efficiently through the linear programming backend and typically complete in under an hour via `joblib` parallel processing. The neural network-based surrogate modeling package (`otaf.surrogate`) is explicitly optimized to mitigate calculation bottlenecks encountered during extensive multi-dimensional optimization loops within imprecise probability space exploration.
* **Cylinder–cylinder joints:** Pin/hole joints are generated automatically, with optional diameter deviations (`"DIAMETER_DEVIATION": True` on a cylinder) and a choice of polygon for the circular clearance zone (`InterfaceLoopHandling(..., linearization=otaf.geometry.LinearizationStrategy.INSCRIBED)`). The automatic two-plates/four-pins model (`otaf.example_models.model4_auto`) gives the same results as the hand-coded 50-DOF reference model, sample by sample. The 30-DOF model (`model3`), a re-implementation of Dumas (2014) with its own parametrization, is hand-coded. Plane–cylinder contacts are not supported yet.

## Related Tools

These open-source projects cover neighbouring problems and may suit your case better. The descriptions come from the projects' own pages and publications (December 2026); OTAF has not been benchmarked against them.

**3D assemblies**

* **[politopix / PolitoCAT](https://www.i2m.u-bordeaux.fr/politopix)** (C++, GPL; I2M, University of Bordeaux): models tolerancing constraints as polytopes in 6 dimensions. Minkowski sums accumulate the deviations, and intersections handle multiple contacts between parts. It has been used for the [statistical tolerance analysis of over-constrained mechanisms with form deviations](https://academic.oup.com/jcde/article/7/3/308/5818059), which makes it the closest in scope to OTAF. OTAF solves a linear program for each sample instead of computing polytopes.
* **[toljax](https://github.com/Lulzx/toljax)** (Python/JAX, MIT): differentiable 3D GD&T variation analysis (worst case, RSS, second order, Monte Carlo) and cost-driven tolerance synthesis. It rejects redundant rigid mates, so over-constrained assemblies are outside its scope.

**Dimension chains (stack-ups)**

* **[dimstack](https://pypi.org/project/dimstack/)** (Python, MIT): 1D stacks with worst case, RSS, modified RSS and six-sigma analyses.
* **[Statistical Tolerance Analysis and Synthesis with Python](https://github.com/EinmalmitProfis/Statistical-Tolerance-Analysis-and-Synthesis-with-Python)** (Python, MIT): the code of [Grohmann & Walter (2021)](https://doi.org/10.3390/app11094207), for fast Monte Carlo analysis on CPU or GPU and cost-driven synthesis of vector chains.
* **[TolForge](https://github.com/JACHmecha/TolForge)** (Apache 2.0): stack-ups based on ASME Y14.5, with worst case, RSS and Monte Carlo.
* **[OpenVariation](https://github.com/DoniVe174/openvariation)** (Python, Apache 2.0): 1D stack-ups today, with 3D analysis planned.
* **[tolstack](https://github.com/aevyrie/tolstack)** (MIT): 1D tolerance analysis for mechanical engineers.

Do you know of another open-source tool that belongs here? Please [open an issue](https://github.com/Kramer84/otaf/issues).

## Roadmap

OTAF is fully functional for standard planar operations and customized Torsor-based matrix allocations. The active development roadmap targets upgrading automated generation paths to bridge research theory with production-grade CAD ecosystems:

* [ ] **Graph-Theoretic Topology Engines:** Implement automated closed-loop kinematic path detection using topological graph theory to eliminate manual loop configurations.
* [ ] **Generalized Surface Joint Parsers:** Abstract boundary interface mechanics to support direct geometric contact extraction across arbitrary matching surface normals.
* [ ] **Intrinsic Dimension Variability:** Support intrinsic component variance tracking (e.g., individual part radius changes) as stochastically independent parameters alongside rigid-body displacement profiles.
* [ ] **Part-Internal Joint Tracking:** Enable the generation of isolated clearance loops for interdependent matching surfaces residing entirely inside a single complex physical part.
* [ ] **CAD Ecosystem Integration:** Develop open APIs to directly extract geometric coordinates and surface topology bounds from modern open CAD formats.

## Contributing

Contributions to refine algorithmic stability or expand analytical capabilities are welcome.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

Distributed under the **MIT License**. See [`LICENSE`](https://github.com/Kramer84/otaf/blob/main/LICENSE) for more information.

## Citing and Changes

Cite OTAF with the metadata of `CITATION.cff` (GitHub: "Cite this repository"). Every release is archived on Zenodo; the concept DOI [10.5281/zenodo.14639554](https://doi.org/10.5281/zenodo.14639554) always resolves to the latest version, and each release has its own version DOI. The installed version is `otaf.__version__`.

Changes between versions, including the behaviour changes to check before upgrading, are listed in `CHANGELOG.md`. The comparison of OTAF with published results (Dumas, 2014) and with the thesis results is in the documentation, *Verification report*.

## Contact

**Kristof Attila S.** ([@Kramer84](https://github.com/Kramer84))
For bug reports, feature requests, or scientific inquiries, please open an issue on the repository tracking system.

**Project Link:** [https://github.com/Kramer84/otaf](https://github.com/Kramer84/otaf)

## Acknowledgments

This structural research framework was funded and supported by the **French National Research Agency (ANR)** under project **TRIP: ToleRance analysis with Imprecise Probabilities** (Grant Number: [ANR-21-CE46-0009](https://anr.fr/Projet-ANR-21-CE46-0009)). The framework aims to implement innovative formalisms for statistical tolerancing, helping bridge the gap between abstract epistemic uncertainty theory and industrial mechanical applications.

<a id="mathematical-literature-references"></a>
## Mathematical & Literature References

The theoretical, mathematical, and optimization concepts executed inside OTAF are founded on advanced tolerance research and epistemic uncertainty frameworks. To study the underlying principles of statistical tolerance analysis, statistical process control, and imprecise probabilities, explore the following foundation references:

* **Over-Constrained System Foundations**
  * *Citation:* Dumas, A. (2014). *Développement de méthodes probabilistes pour l'analyse des tolérances des systèmes mécaniques sur-contraints* (Doctoral dissertation, École nationale supérieure d'arts et métiers - ENSAM).
  * *Links:* [[HAL Open Access Archive]](https://tel.archives-ouvertes.fr/tel-01177079) | Copy ID: `tel-01177079`

* **Quantified Constraint Satisfaction & Convex Hulls**
  * *Citation:* Dantan, J.-Y., & Qureshi, A.-J. (2009). Worst-case and statistical tolerance analysis based on quantified constraint satisfaction problems and Monte Carlo simulation. *Computer-Aided Design*, 41(1), 1–12.
  * *Links:* [[Resolve via DOI]](https://doi.org/10.1016/j.cad.2008.11.003) | Copy DOI: `10.1016/j.cad.2008.11.003`

* **Advanced Probability-Based Tolerance Analysis (APTA Framework)**
  * *Citation:* Gayton, N., Beaucaire, P., Bourinet, J.-M., Duc, E., Lemaire, M., & Gauvrit, L. (2011). APTA: advanced probability-based tolerance analysis of products. *Mécanique & Industries*, 12(2), 71–85.
  * *Links:* [[Resolve via DOI]](https://doi.org/10.1051/meca/2011014) | Copy DOI: `10.1051/meca/2011014`

* **Imprecise Probabilities in Structural Mechanics**
  * *Citation:* Beer, M., Ferson, S., & Kreinovich, V. (2013). Imprecise probabilities in engineering analyses. *Mechanical Systems and Signal Processing*, 37(1-2), 4–29.
  * *Links:* [[Resolve via DOI]](https://doi.org/10.1016/j.ymssp.2013.01.024) | Copy DOI: `10.1016/j.ymssp.2013.01.024`

* **Epistemic Tolerance Representation Under Indeterminacy**
  * *Citation:* Simády, K. A., Beaurepaire, P., & Gayton, N. (2023). Imprecise Probabilities as an Answer to the Indeterminacy Inherent to Mechanical Tolerances. *Proceedings of EURODYN 2023*, 377–390.
  * *Links:* [[Resolve via DOI]](https://doi.org/10.7712/120223.10344.19792) | Copy DOI: `10.7712/120223.10344.19792`

---

[pypi-shield]: https://img.shields.io/pypi/v/otaf.svg?style=for-the-badge
[pypi-url]: https://pypi.org/project/otaf/
[contributors-shield]: https://img.shields.io/github/contributors/Kramer84/otaf.svg?style=for-the-badge
[contributors-url]: https://github.com/Kramer84/otaf/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/Kramer84/otaf.svg?style=for-the-badge
[forks-url]: https://github.com/Kramer84/otaf/network/members
[stars-shield]: https://img.shields.io/github/stars/Kramer84/otaf.svg?style=for-the-badge
[stars-url]: https://github.com/Kramer84/otaf/stargazers
[issues-shield]: https://img.shields.io/github/issues/Kramer84/otaf.svg?style=for-the-badge
[issues-url]: https://github.com/Kramer84/otaf/issues
[license-shield]: https://img.shields.io/github/license/Kramer84/otaf.svg?style=for-the-badge
[license-url]: https://github.com/Kramer84/otaf/blob/main/LICENSE