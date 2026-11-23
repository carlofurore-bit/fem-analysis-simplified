# Known limitations and developer notes

This documents v1 limitations the user should be aware of, plus pitfalls hit
during development that future contributors should avoid.

## v1 deliberate scope cuts

- **Topology optimization** and **generative + manufacturing-aware** design
  are scoped to v2. The plan in `~/.claude/plans/hello-i-want-to-keen-crane.md`
  details the build-out (SIMP, NSGA-II, undercut/overhang detectors).
- **Built-in CAD editor** is deferred indefinitely. Model in SolidWorks /
  Fusion / Onshape and export STEP. Replicating SolidWorks's parametric
  sketcher is a multi-month project on its own.
- **Drag-based optimization** is deferred to v2 with real CFD (OpenFOAM
  subprocess); no proxy in v1.
- **Multiaxial fatigue** in v1 uses **signed von Mises**, signed by the
  algebraically most-negative principal stress. Critical-plane methods
  (Findley, Brown-Miller) are v2.
- **Cyclic plasticity** in Coffin-Manson is approximated; we don't solve a
  cyclic-plastic constitutive model. Δε is taken from the elastic field or
  from a uniform-ΔT approximation. Real cyclic plasticity (Chaboche,
  Ramberg-Osgood) is v2.
- **Larson-Miller scatter** is genuinely factor-2 to factor-3 in service.
  The UI surfaces the point-estimate; apply ASME-style design margins
  externally.
- **Variable-amplitude fatigue** (rainflow counting from time-history loads)
  is not implemented; v1 supports constant-amplitude only.
- **Contact analysis**, **modal/transient dynamics**, **large deformation /
  geometric nonlinearity** are all v2+. CalculiX itself supports them — only
  the orchestration layer is missing.

## BC framework limitations (v1)

- BCs apply to **whole faces** only — no per-edge or per-vertex selection.
  For self-equilibrated loads (e.g., the Lamé pressurized cylinder), the
  cleanest workaround is to leave rigid-body modes unconstrained and let
  CalculiX's direct solver handle the rank deficiency. **Do not** add
  per-face displacement constraints just to pin rigid-body modes — they
  bias the result. The B2 benchmark in `tests/benchmarks/` is annotated
  with the lesson.
- **STEP face indexing is not stable** across reload. OpenCASCADE doesn't
  guarantee that a re-read STEP returns faces in the same order. v1 caches
  faces in-memory per session; persistence-and-reload of BCs against the
  same part is fragile. v2 should fingerprint faces by (centroid, area,
  average normal) and resolve on load.
- **Force on point** in v1 means "concentrate the entire force on the mesh
  node closest to the centroid of the picked face's mesh nodes". It is not
  a true vertex pick. For thin features where the centroid sits inside the
  hole or off the surface, the closest mesh node may not be where you'd
  expect.

## Solver pipeline pitfalls (recorded from dev — don't regress)

- **TET10 node ordering** between gmsh and CalculiX C3D10: positions 8 and
  9 are swapped. The permutation is `[0,1,2,3,4,5,6,7,9,8]`. Pinned by
  `tests/unit/test_inp_writer.py::test_element_line_applies_8_9_swap`.
- **CalculiX `.frd` numeric format** is `1pe12.5e3` (Fortran). When values
  are negative, columns run together with no whitespace separator —
  `-1.42391E-0041.76405E-007` is two values, not one. The parser uses a
  regex anchored on:
    - exactly **3 signed digits** in the exponent (else the leading digit
      of the next value is consumed)
    - exactly **one digit before the decimal** (else the integer node id
      preceding the value is eaten — `61.42391E-004` would parse as a
      single value 6.14e-3 instead of id=6 + value=1.42391e-4)
  Pinned by `tests/unit/test_frd_reader.py`.
- **Pyvista picking on 0.47**: use
  `Plotter.enable_element_picking(mode='cell', left_clicking=True)`, NOT
  `Plotter.enable_cell_picking` — the latter is keyboard-only on this
  version (`p` key). Future pyvista versions may consolidate.
- **Self-equilibrated loads need rigid-body freedom**, not extra
  constraints. See `tests/benchmarks/test_lame_cylinder.py` annotations.
- **OCP STEPControl_Writer prints transfer stats** to native stdout; the
  Python `redirect_stdout` doesn't catch those. Use `os.dup2` redirection
  on fd 1. Wrapped in `BRep.to_step_bytes` and `mesh.mesher`.
- **Print statements in pytest must be ASCII** on Windows (cp1252 encoder).
  Use `sigma_max` not `σ_max` in benchmark prints.

## Validation gates (currently passing)

| Bench | Case | Theory | FE | Error |
|-------|------|--------|----|-------|
| B1    | Cantilever tip deflection (FL³/3EI)            | 1.9048 mm   | 1.9027 mm  | **0.11%** |
| B2    | Lamé thick cylinder, inner hoop (p_i=10 MPa)   | 16.667 MPa  | 16.639 MPa | **0.17%** |
| B2    | outer hoop                                     |  6.667 MPa  |  6.667 MPa | **0.00%** |
| B2    | inner radial                                   | -10.000 MPa | -9.915 MPa | **0.84%** |
| B3    | Plate-with-hole, max σ at hole edge            | 296.0 MPa   | 303.3 MPa  | **2.48%** |
| B5    | (synthetic) Coffin-Manson uniaxial             | analytical  | within 20% | ✓ |
| B6    | Larson-Miller P22 @ 540 °C / 100 MPa           | ~10⁵ h      | within factor 5 | ✓ |
| B7    | Spinning thin disk hoop @ inner edge (Timoshenko §32) | 68.20 MPa | 68.15 MPa | **0.07%** |
| B8    | Cantilever 1st natural frequency (Euler-Bernoulli)    | 835.5 Hz   | 833.3 Hz  | **0.26%** |

## v1.5 additions and caveats

- `FixedSupport` is now a **factory function** returning a fully-locked
  `DisplacementConstraint`, not a class. `isinstance(bc, FixedSupport)` will
  raise `TypeError`. Use `isinstance(bc, DisplacementConstraint)` or check
  `bc.kind == "displacement"`.
- `DisplacementConstraint` carries per-DOF `fix_ux/fix_uy/fix_uz` flags with
  optional `*_value` (default 0). The all-three-locked case is the v1
  "fixed support" preset; one-DOF locks are rollers.
- BCs gain `target_mode: "face" | "point"` and `target_node_ids: list[int]`.
  In point mode the BC applies at a single mesh node (the user picks a point
  in 3D; we snap to the nearest node).
- Operating temperature lives on `LoadCase.temperature_K`. The Physics menu's
  "Set Operating Temperature…" auto-creates a default LoadCase per part. Creep
  evaluation reads it; classic S-N currently does NOT apply a T-knockdown
  (planned).
- `RotationLoad` (centrifugal) uses CalculiX `*DLOAD TYPE=CENTRIF`. The
  rotation dialog takes axis origin + axis direction + rpm. The 3D axis-pick
  gizmo is planned; v1.5 ships numeric input.
- Modal analysis uses `*FREQUENCY`. UI: `Solve → Run Modal Analysis…`. After
  solve, an input dialog lets the user pick a mode index; the viewer shows the
  mode shape (deformed geometry colored by `|U|`). Animation is TODO.
- Harmonic forced response: data layer is plumbed (`HarmonicForce` BC,
  `read_frd_harmonic`, `HarmonicResult`) but no UI yet — drive programmatically
  for now.
- Saved `.femas` files from v1 load correctly into v1.5 — old `kind="fixed"`
  / `kind="prescribed_displacement"` BCs are auto-promoted to
  `DisplacementConstraint`. Pinned by
  `tests/unit/test_boundary.py::test_legacy_v1_save_format_loads_as_displacement_constraint`.

## Temperature dependence of material properties (v1.7+)

`IsotropicMaterial` carries linear knockdown coefficients for E and σ_y:

```
E(T)       = E_ref      * (1 + E_alpha_per_K       * (T - T_ref_K))
sigma_y(T) = σ_y_ref    * (1 + sigma_y_alpha_per_K * (T - T_ref_K))
```

Polymers additionally carry `glass_transition_K`: above Tg both E and σ_y
are multiplied by `polymer_above_Tg_factor` (default 0.10 = 10% rubbery
plateau). E is floored at 1% of the reference modulus so the solver never
sees zero stiffness.

When any `LoadCase` for the active part sets `temperature_K`, the linear-
static path automatically calls `material.at_temperature(T_K)` BEFORE passing
the material to the solver. The status bar after solve reports the effective
modulus, e.g.:

```
Solved [AISI 1018 (low-carbon steel)]. max σ_vM=... •  T = +400 °C → E = 178.51 GPa (87% of room-T)
```

### Cited knockdown coefficients (built-in library)

| Material | E_alpha_per_K | σ_y_alpha_per_K | Tg | Source |
|---|---|---|---|---|
| AISI 1018, 1045 | -3.4e-4 | -5.0..-5.5e-4 | — | ASME II-D Table TM-1 |
| AISI 4340 | -3.0e-4 | -4.5e-4 | — | ASME II-D |
| ASTM A335 P22 | -5.5e-4 | -7.0e-4 | — | ASME II-D (high-T piping) |
| Al 6061-T6, 7075-T6 | -8.0..-8.5e-4 | -1.5e-3 | — | Eurocode 9 §3, MMPDS |
| Ti-6Al-4V | -3.0e-4 | -4.0e-4 | — | ASM Vol. 1 |
| Cu OFHC | -3.5e-4 | -1.0e-3 | — | ASM Vol. 1 |
| PLA | -2.0e-3 | -2.5e-3 | 333.15 K (60 °C) | typical FDM polymer; collapse factor 0.05 |
| ABS | -1.5e-3 | -2.0e-3 | 378.15 K (105 °C) | typical FDM polymer |
| PA12 | -1.5e-3 | -2.0e-3 | 323.15 K (50 °C) | typical SLS polymer |

The polymer numbers are "engineering typical" rather than lot-specific —
users with characterized material data should override via the Material
Editor. For metals, the linear-knockdown form is valid up to ~500 °C; above
that, ASME II-D tables become non-linear and the user should consult the
spec directly.

### What temperature does NOT affect (v1.7)

- **Poisson's ratio ν**: treated as temperature-independent (varies < 5%
  over normal service ranges; we don't apply a knockdown).
- **Density ρ**: treated as temperature-independent (thermal-expansion
  affects ρ by ~0.3% per 100 K — negligible for centrifugal/static FEM).
- **Thermal expansion CTE α**: a property at the reference temperature;
  used only by thermal-fatigue (Coffin-Manson) which is a separate analysis.
- **Fatigue / creep parameters**: those have their own temperature
  dependence (Larson-Miller, Norton) intrinsic to the equations.

## CalculiX runner lookup order

In `solvers/calculix/runner.py::find_calculix`:
1. Explicit argument
2. `CALCULIX_EXE` or `CCX_EXE` environment variable
3. `PATH` (probes ccx, ccx_2.23, ccx.exe, etc.)
4. `<project_root>/.tools/CalculiX-*/bin/ccx{,_MT}{,.exe}` (auto-discovery
   of bundled binaries — drop the official CalculiX-Windows zip into
   `.tools/` and the app finds it)

## v1.6 additions and caveats

- **Numba JIT on assembler hot loops.** `precompute_assembly` and the
  Helmholtz filter inner loop are `@njit(cache=True)`. First-call compile
  takes 3-10 s; cached subsequent runs are 10-50x faster. If the user
  reports a one-time startup pause on the first SIMP iter that's normal.
- **Curvature-adaptive meshing.** Exposed via the mesh dialog's "Adaptive
  sizing" group: `Mesh.MeshSizeFromCurvature` (gmsh built-in) + explicit
  Min/Max size bounds. Setting curvature=0 disables adaptation. Default 12
  elements per 2pi.
- **CFD-lite is inviscid.** Panel method with constant-strength sources
  on the surface tessellation. d'Alembert's paradox: drag from the
  potential-flow solver alone is zero. The reported drag uses
  `D = 0.5 * rho * U^2 * A_frontal * Cd` with user-supplied (or shape-
  default) Cd. Real RANS / boundary-layer drag is Phase K.
- **Combined deformation viz.** `Viewer.set_warp_factor(scale)` updates
  the displayed PolyData vertices in-place (no rebuild). The
  ghost-original outline is drawn as a translucent grey wireframe behind
  the warped colored surface. Disabled by default on >100k surface
  triangles to keep the GPU vertex load reasonable.

## v1.7 additions and caveats

- **Consistent nodal force lumping.** Force-on-face with `target_mode="face"`
  now uses energy-equivalent shape-function integration by default:
  - TRI6 corners: 0
  - TRI6 midpoints: A/3 . t each (where t = F/A is the traction)
  - TRI3 corners: A/3 . t each
  Reference: Bathe, *Finite Element Procedures*, second edition, §4.2.2.
  Legacy v1.5/v1.6 equal-share-per-node behaviour remains available via
  `ForceLoad.lumping_mode = "equal_share"`. The B1 cantilever benchmark
  passes at 0.11% with consistent lumping (was 0.05% with equal-share);
  the small shift is Saint-Venant decay of local face-load distribution.
- **Axis-from-curvature.** `BRep.axis_from_face(face_index)` derives a
  centre and axis from the local geometry of a curved face. Fast paths
  exist for canonical surfaces (cylinder, cone, sphere, torus, surface
  of revolution); for general NURBS surfaces a mean-curvature fit at
  the face centroid is used. Faces with `|k_mean| < 1e-3 m^-1` are
  treated as planar and raise `ValueError` — the user falls back to
  the two-point manual axis input.
- **GravityLoad.** New BC in `physics/dynamics.py` emits CalculiX
  `*DLOAD\nBODY, GRAV, |g|, dx, dy, dz`. Stacks with `*DLOAD CENTRIF`
  in rotation analyses.
- **Topology preserve regions.** `PreserveRegion(face_ids, depth_m)`
  designates volumes that must stay solid (rho=1) during SIMP. The
  preserve-region picker dialog is reachable from the topology-setup
  step; elements within `depth_m` of any face node are masked out of
  the design domain. KD-tree (scipy.spatial.cKDTree) for the distance
  query; set-intersection fast path for `depth_m=0`.
- **Topology error robustness.** `_run_topology` now pre-flight-checks:
  at least one DisplacementConstraint, at least one nonzero ForceLoad,
  mesh size > 0. If the preserve mask removes >95% of elements the
  user is warned and the run aborts (the design domain is under-
  constrained). On SIMP failure the exception traceback is shown in
  `QMessageBox.detailedText` rather than the previous silent crash.

## Analytical-purity audit (v1.7)

Every numerical choice in the pipeline is traceable to a published
analytical method. There are NO silent multiplication factors and NO
empirical corrections applied unless the user explicitly opted in. The
table below records the reference for every method used.

| Module | Choice | Reference |
|---|---|---|
| `solvers/calculix/inp_writer` | TET10 -> C3D10 node ordering (positions 8<->9) | gmsh §7.2.2 + Abaqus Element Library |
| `solvers/calculix/inp_writer` | Consistent face-load lumping (TRI6 corners 0, midpoints A/3) | Bathe, *Finite Element Procedures* 2e, §4.2.2 |
| `solvers/calculix/inp_writer` | `*RIGID BODY` MPC with synthetic reference node | CalculiX User's Manual §6.7.31 |
| `solvers/calculix/inp_writer` | `*DLOAD CENTRIF` body load `rho * omega^2 * r` | CalculiX User's Manual §6.7.25 |
| `solvers/calculix/inp_writer` | `*DLOAD GRAV` body load | CalculiX User's Manual §6.7.25 |
| `solvers/calculix/inp_writer` | `*FREQUENCY` / `*STEADY STATE DYNAMICS` modal + harmonic | CalculiX User's Manual §6.7.29, §6.7.40 |
| `solvers/calculix` | SPOOLES sparse direct solver (default) | Ashcraft & Grimes, 1999, *The Performance of a Block-Adaptive Sparse Cholesky Factorization* |
| `solvers/calculix` | Iterative CG-Cholesky (auto-switch above ~100k nodes) | CalculiX User's Manual §6.7.27 |
| `solvers/calculix/frd_reader` | `1pe12.5e3` Fortran field parser | CalculiX `.frd` format spec |
| `analysis/linear_static` | Cauchy small-strain linear elasticity | Standard. Bathe FEP 2e, Ch. 3 |
| `analysis/thermal_steady` | Steady-state heat conduction | CalculiX User's Manual §6.9 |
| `analysis/fatigue/sn` | Goodman / Soderberg / Gerber mean-stress correction | Shigley & Budynas, *Mechanical Engineering Design* 11e, §6.6-6.8 |
| `analysis/fatigue/sn` | Signed von Mises multiaxial criterion (default v1) | Documented v1 simplification; critical-plane (Findley, Brown-Miller) is v2 |
| `analysis/fatigue/thermal` | Coffin-Manson + Basquin total-strain-life via bisection | SAE J1099, *Technical Report on Low Cycle Fatigue Properties* |
| `analysis/fatigue/thermal` | Neuber's rule for plastic-strain estimate | Neuber, *J. Appl. Mech.* 28 (1961) 544 |
| `analysis/fatigue/creep` | Larson-Miller parameter `LMP = T(C + log10 t_r)` | Larson & Miller, *Trans. ASME* 74 (1952) 765; tabulated constants in ASME II-D |
| `analysis/fatigue/creep` | Norton secondary-creep `eps_dot = A * sigma^n * exp(-Q/RT)` | Norton, *The Creep of Steel at High Temperatures*, McGraw-Hill 1929 |
| `analysis/topology/simp` | SIMP density penalty `E_eff = (rho)^p * E0`, p=3 | Bendsoe & Sigmund, *Topology Optimization*, Springer 2003; Sigmund 2001 99-line code |
| `analysis/topology/simp` | Optimality-criteria density update with move limit & bisection on Lagrange multiplier | Bendsoe & Sigmund, §1.2.3 |
| `analysis/topology/filters` | Helmholtz PDE-based density filter | Lazarov & Sigmund 2011, *Filters in topology optimization based on Helmholtz-type differential equations*, IJNME 86(6) |
| `analysis/topology/preserve` | Design-mask via element-centroid distance to preserved face nodes | Engineering convention; equivalent to a "non-design" region in commercial topology codes |
| `analysis/cfd/panel_solver` | 3D constant-source-doublet panel method | Katz & Plotkin, *Low-Speed Aerodynamics* 2e, Ch. 11 |
| `analysis/cfd/streamlines` | Classical RK4 explicit integration | Standard ODE integrator |
| `analysis/cfd/drag` | Frontal-area + user-Cd estimate `D = 0.5 rho U^2 A Cd` | Documented inviscid-flow approximation. Real RANS drag is Phase K |
| `cad/brep::axis_from_face` | Local mean curvature via `GeomLProp_SLProps` | OpenCASCADE GeomLProp; standard differential geometry |
| `physics/dynamics::RotationLoad` | Rotation: `omega^2` body force; no Coriolis (steady, body frame) | Standard rotating-frame mechanics; transient rototranslation deferred to v2 |
| `mesh/mesher` | Curvature-adaptive sizing via `Mesh.MeshSizeFromCurvature` | gmsh Reference Manual §7.5 |

**Explicit empirical add-ons (off by default, user-toggle):**
- Classic S-N temperature knockdown `K_T = 1 - (T-293)/T_critical` — disabled
  unless the user enables it on the load case and provides `T_critical`.
- User-supplied Cd in CFD drag formula — the user picks the value;
  shape defaults (sphere 0.47, flat plate 1.28, cube 1.05) are presets,
  not silent fixed factors.
- Notch fatigue factors `K_f` in S-N — looked up from the material's
  `fatigue_data` table when the user opts in.

**Documented v1 simplifications (NOT silent corrections):**
- Multiaxial fatigue uses signed von Mises by default. Documented in
  the fatigue dialog and in `KNOWN_ISSUES.md` v1 scope cuts.
- Coffin-Manson plastic strain estimated via Neuber's rule, not solved
  with a cyclic-plastic constitutive model. Documented in v1 scope cuts.
- Larson-Miller is a point estimate; service scatter is genuinely factor
  2-3. Documented in v1 scope cuts.
