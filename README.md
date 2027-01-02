# UCSH 6.0 · Split unification, Higgs stability and ghost-free anisotropic gravity

**The minimal SU(2) continuation passes the tree Ward test but fails a necessary forward positivity test under the assumptions in Section 18.** The failure persists on either lip of the continuum cut. Passing regression tests reproduce this obstruction.

[Paper · PDF](UCSH_Theory_Manuscript.pdf) · [LaTeX](UCSH_Theory_Manuscript.tex) · [Расчёт на русском](docs/SCATTERING_RU.md) · [Аудит](docs/AUDIT_RU.md) · [Citation](CITATION.cff)

UCSH is a mathematical physics research project. The main example uses a normalized semifinite trace and the smooth filter $f(u)=(1-u/2)e^{-u}$. The paper separates the operator construction from conjectures about gravity and particle physics.

[UCSH простыми словами · Что удалось установить и какие вопросы открыты](docs/UCSH_RESULTS_RU.md)

## Vacuum waves and inertia at fixed volume

The charge-one kick data fail a common-speed relativistic dispersion test. On the 40³ grid the weak-kick ratio (E² − E₀²)/P² is 3.1415 while the squared long-wave speed is 1. These are finite-time kick trajectories. A proposed temporal curvature contribution has only been estimated on static fields.

[Проверка и вывод формул](docs/dispersion_RU.md) · [Analysis](dispersion_fit.py)

## Momentum and energy of the moving profile

On the native 32³ lattice the strongest kick leaves 94.35% of the added energy in translation on average. Using this component brings the energy and sixth-order momentum estimates of inertia within 0.06% across six kicks. Spatial stencil dependence exceeds that discrepancy. Continuum convergence and radiated energy remain open.

[Разбор на русском](docs/momentum_RU.md) · [Trajectories](docs/momentum.csv) · [Analysis](momentum_fit.py)

## Charge-one transport at fixed lattice spacing

A directed initial velocity moves the lower branch while measured charge stays +1. Two small kicks give 2K/v² near 178 in the original box. With matched tapered initial data, measured speed depends on the box size. A volume-independent mass remains open.

[Analysis (RU)](docs/branch_transport_RU.md) · [Plot](docs/branch_transport.svg) · [Matched volumes](docs/branch_transport.csv) · [Original profile](docs/branch_native.csv) · [Fits](docs/transport_fit.csv)

## Lower-energy branch and finite-time localization

After further relaxation all six profiles show positive estimated internal curvature with approximate translations removed. The soft translation on 40³ remains unresolved. At p = 0.9 and 1, a 5% kinetic kick retains measured charge +1 and localized energy through t = 96 on 32³.

[Analysis (RU)](docs/branch_stability_RU.md) · [Dynamics](docs/branch_motion.svg) · [Curvatures](docs/branch_stability.csv) · [Internal modes](docs/branch_internal.csv) · [Long runs](docs/branch_long.csv)

## Second variation of symmetric charge-one profiles

All ten tested periodic configurations at p = 0.9 and 1 have a negative curvature direction. Both signs lower the energy while retaining measured charge +1. The effect weakens as the box grows. Stability in infinite volume and on the lower-energy branches remains open.

[Analysis (RU)](docs/shape_modes_RU.md) · [Plot](docs/shape_modes.svg) · [Curvatures](docs/shape_modes.csv) · [Branches](docs/shape_branches.csv)

## Free shapes and the concentration threshold

For smooth fields constant outside a bounded set in three dimensions, a nonzero Hopf charge prevents bounded-energy concentration of a fixed fraction of the curvature measure into vanishing volume for p > 3/4. Existence of a stable minimizer remains open. Free lattice relaxation gives consistent radii at p = 0.9 on three grids, with unresolved behavior near the threshold.

[Bound and tests (RU)](docs/shape_law_RU.md) · [Plot](docs/shape_law.svg) · [Main runs](docs/shape_law.csv) · [Controls](docs/shape_controls.csv) · [Small box](docs/shape_zoom.csv)

## Information, energy selection and size

For a family of continuum costs with the same weak-gradient expansion through fourth order, a finite fixed-shape minimum exists exactly for p > 3/4 under the stated assumptions. At p = 1, eight lattice checks of square-root scaling give radius deviations below 2.24%. The coefficient remains an input.

[Derivation (RU)](docs/energy_law_RU.md) · [Plot](docs/energy_law.svg) · [Dilation scan](docs/energy_law.csv) · [Relaxations](docs/energy_scaling.csv)

## Spatial refinement of unresolved Hopf frames

Of 306 selected frames, 264 remain unresolved on 48³ with a one-cell collar. Restoring the original physical collar leaves 279 unresolved. Four frames retain three separate zero-degree groups. No opposite-charge pair was confirmed.

[Analysis (RU)](docs/spacing_RU.md) · [Matched frames](docs/spacing.svg) · [Finest grid](docs/spacing_48.csv) · [Time controls](docs/spacing_time.csv)

## Adaptive Hopf pair detection and asymmetric waves

A geometric test excludes the south pole in 716 of 1022 previously blocked frames under normalized spin interpolation. The remaining 306 are unresolved. In 42 asymmetric packet configurations, reversing the velocity changes the central response at fixed energy. No separated pair was detected at either time step.

[Analysis (RU)](docs/adaptive_pair_RU.md) · [Rechecked frames](docs/pulse_recheck.csv) · [Wave impacts](docs/wave_impact.csv)

## Independent annular pulses

No separated Hopf pair was resolved across 96 initial conditions. Boundary checks blocked 1022 of 2400 sampled frames. A reflection argument excludes a nonzero half-charge for 24 symmetric inputs under smooth-lift assumptions.

[Analysis (RU)](docs/pulse_RU.md) · [Time map](docs/pulse_map.svg) · [All runs](docs/pulse_results.csv)

## Opposite Hopf charges and information in the velocity field

A prepared (+1, −1) pair disappears and returns under time reversal. Rotating only the initial reverse velocity leaves the field and every site's kinetic energy unchanged. At t = 16 the pair is detected at 22.5° and absent at 45° on both tested time steps. Independent nucleation remains open.

[Experiment (RU)](docs/pair_cycle_RU.md) · [Plot](docs/pair_cycle.svg) · [Trajectories](docs/pair_cycle.csv) · [Velocity rotations](docs/pair_phase.csv) · [Energy controls](docs/pair_creation.csv)

## Pairwise distinguishability and charge sectors 1–8

Six pairwise fidelities on each square reconstruct the chosen static energy. Its quartic penalty still requires an independent assumption. Axial relaxation gives charge-dependent energies and translation tensors. Random-velocity runs retain zero net degree.

[Derivation (RU)](docs/charge_RU.md) · [Energy and inertia](docs/charges.svg) · [Checks](docs/charge_checks.csv) · [Noise](docs/charge_quench.csv)

## Faddeev–Skyrme extension

Relaxed candidates in charge sectors 1 and 2 have finite sizes on three grids. Smooth-lift degree persists in finite wave tests. The quartic term and constrained dynamics are added assumptions. Direct pair relaxation remains inconclusive.

[Analysis (RU)](docs/skyrme_RU.md) · [Scale and charge](docs/skyrme.svg) · [Energy](docs/skyrme_static.csv) · [Perturbations](docs/skyrme_refine.csv)

## Two-component textures and Hopf charge

Prepared textures have integer degree. The degree changes through an interpolation zero as the core becomes under-resolved. Larger textures persist longer in these runs, with no established stable Hopfion or quantized energy spectrum.

[Analysis (RU)](docs/hopf_RU.md) · [Charge diagnostics](docs/hopf.svg) · [Dynamics](docs/hopf_dynamic.csv) · [Spatial refinement](docs/hopf_scale.csv)

## Vortex rings and knot diagnostics

Prepared rings propagate without applied forces. Opposite orientations reverse the motion. Head-on collisions remove resolved loops, and a prepared trefoil splits in finite time.

[Analysis (RU)](docs/rings_RU.md) · [Trajectories](docs/rings.svg) · [Collisions](docs/ring_collision.csv) · [Knot diagnostics](docs/ring_knot.csv)

## Moving acoustic cones and periodic vortex lines

On the staggered branch a uniform supercritical flow advects both long-wave branches, while shorter waves can travel upstream. Four prepared vortex lines persist in finite 3D perturbation runs. No horizon is demonstrated.

[Derivation (RU)](docs/flow_RU.md) · [Flow modes](docs/moving_sound.csv) · [Vortex dynamics](docs/vortex_3d.csv)

## Acoustic geometry and its domain of validity

An effective metric governs long waves on the staggered background. A static positive current-free envelope must be uniform. Supported lenses refract rays, while a self-consistent sign-changing wall transmits the tested waves despite a formal zero in sound speed.

[Derivation (RU)](docs/acoustic_RU.md) · [Rays](docs/acoustic_rays.csv) · [Clocks](docs/acoustic_clocks.csv) · [Wall transmission](docs/wall_scattering.csv)

## Collective waves and long-range response

The staggered DNLS background supports acoustic waves but its linear static density response is screened. A separate local scalar-field extension gives an inverse-square tail with profile-dependent acceleration.

[Derivation and scope (RU)](docs/collective_RU.md) · [Pulse](docs/collective_pulse.csv) · [Range](docs/collective_range.csv) · [Test bodies](docs/collective_bodies.csv)

## Phase-dependent interaction of two 3D modes

In-phase packets attract and opposite phases repel in the tested range. The force decays much faster than an inverse square. The computed two-peak stationary profiles admit a direction of decreasing energy at fixed norm.

[Methods and limits (RU)](docs/pair_force_RU.md) · [Potential](docs/pair_force.csv) · [Dynamics](docs/pair_trace.csv) · [Stationary candidates](docs/pair_stationary.csv)

## Force response, constrained stability and noise

The initial force response agrees with the energy curvature up to a boundary correction. Finite-time mass estimates drift. The stationary profile has positive numerical constrained Hessian minima on two grids. Noise concentrates only in the unstable background tested here.

[Derivation (RU)](docs/inertia_RU.md) · [Force](docs/inertia.csv) · [Spectrum](docs/stability.csv) · [Noise](docs/saturation_noise.csv)

## Saturable 3D packet transport

A prepared localized mode travels 43.15 sites over 288 time units in a saturable DNLS extension. Outgoing density profiles depend on collision phase. Finite-time transport does not establish spectral stability or a relativistic mass law.

[Methods and limits (RU)](docs/saturable_RU.md) · [Solver](saturable.py) · [Transport](docs/saturable.csv) · [Controls](docs/saturation_controls.csv) · [Collisions](docs/collision_fit.csv)

## Phase response and transport in 3D

The frozen-profile energy gives a curvature mass. With phase gradient as momentum, the axial dispersion disagrees with a matched relativistic law at sixth order. A prepared packet moves but spreads in the longer run.

[Derivation (RU)](docs/mobility_RU.md) · [Parameter scan](docs/mobility.csv) · [Longer runs](docs/mobility_horizon.csv)

## Peak residence and packet collisions

Long residence above a density threshold occurs in 3D. A phase gradient gives no reproducible evidence of transfer. Separately, prepared 1D packets recover their outgoing profiles with a one-site advance over isolated controls.

[Methods and limits (RU)](docs/tracks_RU.md) · [Residence](docs/residence.csv) · [Phase gradients](docs/kicks.csv) · [Scattering](docs/scattering.csv)

## Self-trapping without external wells

A focusing DNLS extension separates pinning of an initial pulse from instability of a uniform background. The nonlinear feedback is an additional assumption. Transient peaks do not establish particle formation.

[Derivation (RU)](docs/trapping_RU.md) · [66 runs](docs/trapping.csv) · [Tests](verify_trapping.py)

## Bound modes and dimension

[Derivations and limits (RU)](docs/MODES_RU.md) · [Model](lattice_modes.py) · [Tests](verify_modes.py) · [Single well](docs/modes.csv) · [Multiple wells](docs/mode_memory.csv)

The infinite lattice develops a positive binding threshold in three spatial
dimensions and a normalizable threshold state in five. The transport ranking
changes with energy normalization. These criteria do not uniquely select 3+1.

## Does a scale-stability penalty select dimension?

[Derivation and controls (RU)](docs/SELECTION_RU.md) · [Simulation](spectral_selection.py) · [Tests](verify_selection.py) · [Main](docs/selection.csv) · [Extended](docs/selection_long.csv)

A relative slope penalty derived from both UCSH filters flattens individual
curves. Cartesian powers preserve this penalty at matched scales while
multiplying the dimension. Neither scan produced a common two-octave plateau.

## Joint locality and connectivity scan

[Finite-size results (RU)](docs/JOINT_RU.md) · [Model](joint_geometry.py) · [720 snapshots](docs/joint.csv) · [Replication](docs/joint_check.csv) · [Tests](verify_joint.py)

A global component penalty reconnected all 15 fragmented starts at β=9,
γ=27 after 300 sweeps. A candidate free-center plateau across three sizes
failed when 256 vertices were included. No 4D plateau was observed.

## Information locality and fragmentation

[Derivations and limits (RU)](docs/LOCALITY_RU.md) · [Model](information_locality.py) · [Tests](verify_locality.py) · [Short](docs/locality.csv) · [Long](docs/locality_long.csv)

Penalizing distinguishable neighborhoods reduced volume and mean quantum
walk radius in all 18 paired high-penalty runs after 30 sweeps. By sweep
300 only four remained connected. On regular graphs the cost lower bound
is attained precisely by unions of equal cliques when divisibility permits.

## Variable degree without a component penalty

[Derivation and controls (RU)](docs/LOCAL_LINKS_RU.md) · [Model](local_links.py) · [Checks](verify_links.py)

Incident-edge repulsion favors balanced degrees. At the selected 128-vertex
setting, 64/64 final samples were connected versus 6/64 uniform controls
matched on edge count. This is a finite conditional-sampling experiment.
No four-dimensional plateau was observed. Locality refers to shared endpoints.

## Quantum cycle exchange

[Analysis and bounds (RU)](docs/EXCHANGE_RU.md) · [Simulation](cycle_exchange.py) · [Tests](verify_exchange.py) · [Static](docs/exchange.csv) · [Ramps](docs/ramp.csv)

In the degree-two sector a global fragmentation penalty protects connectivity
but the full excitation gap vanishes with size under the chosen normalization.
At 36 vertices a quadratic ramp reaches 86.4% connectivity from the uniform
state. The degree constraint and component penalty are model inputs.

## Permutation symmetry and individual graph outcomes

[Analysis (RU)](docs/SYMMETRY_RU.md) · [Simulation](quantum_symmetry.py) · [Checks](verify_symmetry.py)

Symmetric unitary evolution keeps edge expectations equal. In a separate
degree-two projection, 100 of 100 sampled 512-vertex graphs had a 1D
spectral plateau but only seven were connected. Normalized spectral
dimension cannot detect duplication of disconnected identical components.

## Quantum correlations and adjacency recovery

[Derivation and limitations (RU)](docs/QUANTUM_RU.md) · [Simulation](quantum_geometry.py) · [175 channel records](docs/quantum.csv) · [Tests](verify_quantum.py)

At phase π all unconditional pair states on the tested tori are maximally
mixed. Conditioning on Z outcomes of the other qubits recovers the encoded
edges for all 35 ideal preparations. This tests reconstruction of an input
graph and leaves the origin of geometry open.

## Multilevel spectral geometry

[Block identities and limitations (RU)](docs/SCALE_RU.md) · [Simulation](scale_geometry.py) · [330 level records](docs/scale.csv) · [Tests](verify_scale.py)

Aligned blocks preserve the normalized lattice operator family in every
dimension. Coordinate-blind matching finds no common two-octave plateau
on 24 random graphs, but also narrows the known 2D plateau on a square torus.

## Ollivier curvature and scale dependence

[Analysis (RU)](docs/RICCI_RU.md) · [Simulation](ricci_geometry.py) · [280 snapshots](docs/ricci.csv) · [Tests](verify_ricci.py)

On degree-six graphs the mean spectral peak after 24 steps rises from
3.119 to 4.984 as size increases from 48 to 384. The controls show similar
growth. No snapshot meets the two-octave criterion near dimension four.

## Variable edge count and an exactly solvable ensemble

[Derivation (RU)](docs/PHASE_RU.md) · [Simulation](phase_geometry.py) · [612 observations](docs/phase.csv) · [Tests](verify_phase.py)

At unit spanning-tree exponent the edge surplus has an exact binomial law.
The limiting log partition function per vertex is analytic for positive
activity. No sampled graph sustained a two-octave plateau near dimension four.

## Dynamic graph topology

[Derivation and results (RU)](docs/TOPOLOGY_RU.md) · [Simulation](topology.py) · [540 snapshots](docs/topology.csv) · [Tests](verify_topology.py)

Local edge replacements preserve connectivity while allowing bridges to move.
Across 54 starting graphs, random and current-biased updates increased median
transitivity. Neither produced a two-octave plateau near spectral dimension four.

## Adaptive geometry experiment

[Protocol and bound (RU)](docs/ADAPTIVE_RU.md) · [Simulation](adaptive_geometry.py) · [288 snapshots](docs/adaptive.csv) · [Tests](verify_adaptive.py)

Cycle feedback concentrates edge weights. None of the 32 initial graphs
at either positive gain developed a two-octave plateau near dimension four
at the sampled steps. The update preserves support and bounds the spectral
gap below by one ninth of its initial value.

## Stationary currents and spectral dimension

[Derivation and numerical table (RU)](docs/IRREVERSIBLE_RU.md) · [Model](irreversible.py) · [Tests](verify_irreversible.py)

Run `python irreversible.py` and `python verify_irreversible.py`.
A divergence-free cycle current can vary entropy production while preserving
the full spectrum of the additive reversibilization. Equal production and
equal state counts also allow different spectral dimensions. This model
does not select four dimensions or derive time from a timeless system.

## Conditional reconstruction of a time direction

[Proofs and assumptions (RU)](docs/CAUSALITY_RU.md) · [Example](causal_geometry.py) · [Tests](verify_causal.py)

Run `python causal_geometry.py` and `python verify_causal.py`.
Log rate ratios admit a scalar potential exactly when triangle circulation
vanishes. With an affine clock and a negative equal-time slice the signature
is (1, d−1). The input rank determines d. Detailed balance allows this
construction even with zero stationary current, so a physical arrow of time
remains open.

## Information geometry supplement

[Derivations and limits (RU)](docs/INFORMATION_RU.md) · [Finite models](information_geometry.py) · [Tests](verify_information.py) · [Lean scalar identities](UCSHInformation.lean)

The normalized filters measure spectral dimension and its scale derivative.
A Hellinger graph constructs a positive operator from probability rows.
All 16 Clifford sign assignments share one positive square, so these data
alone cannot select 3+1 signature. Run `python verify_information.py`
and `python information_geometry.py`. The historical counts below exclude this supplement.

## New in 5.9–6.2 (v6.0.0)

[Russian summary](docs/SM_UNIFICATION_RU.md) · [SM thresholds](sm_thresholds.py) · [Higgs stability](higgs_stability.py) · [Bianchi I & graviton](anisotropic_gravity.py) · [GitHub Actions CI](.github/workflows/verify.yml)

- **Threshold unification (5.9):** anomaly-free $(1,3,0)$ + $(1,2,\pm1/2)$ at $1\,\mathrm{TeV}$ and $(8,1,0)$ at $M_8=1.067\times10^4\,\mathrm{GeV}$ close the 2-loop SM gap to `+0.0032%` at $M_{\mathrm{GUT}}=7.572\times10^{15}\,\mathrm{GeV}$ ($\alpha_{\mathrm{GUT}}^{-1}=35.990$, $\alpha_s$ band `[-0.182%, +0.161%]`).
- **Higgs vacuum stability (6.1):** minimal SM $\lambda(\mu)$ crosses zero at $\mu_{\mathrm{inst}}=1.498\times10^{11}\,\mathrm{GeV}$; a positive scalar portal stabilizes the vacuum to $M_{\mathrm{Pl}}$ for $\kappa_{\mathrm{portal}}\ge0.1926$.
- **Anisotropic Bianchi I gravity (6.2):** verifies exact Kasner constraints, the shear-dependent Dirac-square discrepancy $-(3H^2+2\sigma^2)/(16\pi^2)$, and a closed-form Herglotz tensor propagator with canonical massless graviton pole and zero physical-sheet ghosts.

## New in 5.5–5.8

[UV completion](uv_completion.py) · [Four tests](verify_uv_completion.py) · [SU(3) color extension](su3_gauge_mixing.py) · [Three tests](verify_su3_gauge_mixing.py) · [SM gauge product](sm_gauge_product.py) · [Four tests](verify_sm_gauge_product.py) · [2-loop SM RGEs](sm_rg_running.py) · [Four tests](verify_sm_rg_running.py) · [Windows runner](verify.ps1)

- **Ghost-free Herglotz UV completion (5.5):** replacing the local density $\frac{\rho}{4}s^2$ with $\rho_g(s)=\frac{\rho}{4}s^2/(1+s/L)^2$ yields a closed-form analytic self-energy $\Sigma_g(z)$ that stays strictly Herglotz ($\operatorname{Im}D_{\mathrm{uv}}(z)<-\operatorname{Im}(z)I_2<0$ on $\operatorname{Im}z>0$, $D_{\mathrm{uv}}(z)>0$ for $z\le0$), eliminating both Lee–Wick pole pairs while preserving Schwarz reflection and exact $4\times4$ $S$-matrix unitarity.
- **SU(3) QCD color extension (5.6):** constructs all 8 Gell-Mann generators, verifies Casimirs ($3$ and $5/3$) and the Jacobi identity. The new symmetric octet $\mathbf{8}_S$ ($d^{abc}$, absent in SU(2)) satisfies Ward (`1.35e-15`), all 24 permutations, and a positive rank-2 cut (`0, 0, 0.159898, 0.690584` at $u=1.44$). The antisymmetric octet $\mathbf{8}_A$ ($f^{abc}$) preserves the opposite electric/magnetic Krein signs (`±1.592057`).
- **Standard Model gauge product (5.7):** couples $R_{\mathrm{uv}}(z)$ simultaneously to $(G,W,B)$ singlets with exact electroweak rotation $(W^3,B)\to(Z,\gamma)$, positive semidefinite rank-2 $6\times6$ cross-group cut, Ward-invariant cross-channel $gg\to\gamma\gamma$ amplitude, exact perturbative + Witten SU(2) anomaly cancellation, and a native PowerShell runner [verify.ps1](verify.ps1).
- **Two-loop SM RG running (5.8, audit item 017):** integrates exact Machacek–Vaughn 1- and 2-loop RGEs from PDG $M_Z$ inputs to $M_{\mathrm{Pl}}$ with top-Yukawa feedback. Minimal SM $(g_1,g_2)$ crossing shifts from $1.031\times10^{13}\,\mathrm{GeV}$ (gap `-13.15%`) at 1-loop to $1.089\times10^{13}\,\mathrm{GeV}$ (gap `-11.60%`) at 2-loop.

## New in 5.1–5.4

[Section 21 in Russian](docs/GAUGE_MIXING_RU.md) · [SU(2) gauge extension](gauge_mixing.py) · [Eight tests](verify_gauge_mixing.py) · [Unitarity bounds](unitarity_bounds.py) · [Five tests](verify_unitarity_bounds.py) · [4×4 S-matrix](multichannel_smatrix.py) · [Five tests](verify_multichannel_smatrix.py) · [Causality & Källén–Lehmann](spectral_causality.py) · [Five tests](verify_spectral_causality.py)

- **Color-singlet ($I=0$) and quintet ($I=2$) channels** built from $F\cdot F$ and $F\cdot\tilde F$ satisfy all 24 permutations, crossing, Ward identities (max residual `5.46e-15` over 48 random SU(2) events), and a positive rank-2 forward cut $(T-T^\dagger)/i=V^\dagger V\succeq0$.
- **Color-adjoint ($I=1$) 2-form channel** ($B,\tilde B$) satisfies Ward (`0.000e+00`) and all 24 permutations, and reproduces opposite Minkowski/Krein signs (`±1.592057`) between electric ($d$) and magnetic ($w$) polarizations.
- **Exact threshold bound for §18 + §20:** $\lim_{u\to1^+}(u-1)\alpha_{\mathrm{crit}}(u)=8(CC^T)_{22}=4.0000$ (numerically `4.0062` at `u=1.0001`). No finite coupling cancels the threshold singularity of §18.
- **Exact continuum $S$-matrix unitarity:** $S_{\mathrm{cont}}(u)=I_2+\frac{2i}{\sqrt{u-1}}C^TR(u+i0)C$ obeys $S_{\mathrm{cont}}^\dagger S_{\mathrm{cont}}=I_2$ and the matrix Argand circle $\operatorname{Im}a=a^\dagger a$ across $u\in[1.0001,10^4]$; external tree EFT amplitude hits $\|T\|=1$ at $u_*\approx1.5206$, and $K$-matrix dressing restores elastic unitarity uniformly.
- **Coupled 4×4 gluon + continuum $S$-matrix (5.3):** combining both sectors into $R_{\mathrm{full}}(z)=[M-zI-CC^T/\sqrt{1-z}-i\frac{z^2}{4}\rho I]^{-1}$ gives a symmetric, strictly unitary $2\times2$ elastic block for $0<u<1$ and $4\times4$ unitary $S$-matrix for $u>1$ ($I_2-S_{gg}^\dagger S_{gg}=S_{cg}^\dagger S_{cg}\succeq0$, peak $P_{g\to c}\approx0.1273$ at $u=2$). The two subthreshold poles move to physical Breit–Wigner resonances at $0.860392-0.000619i$ and $0.961759-0.000236i$.
- **Källén–Lehmann causality & Lee–Wick audit (5.4):** the analytic Section 20 propagator $R(z)$ obeys the exact unsubtracted Källén–Lehmann representation and canonical sum rule $W_1+W_2+\int_1^\infty\rho_R(s)\,ds=I_2$ (error `9.24e-33` at 30 digits), with strictly negative Herglotz margin ($\operatorname{Im}D(z)<0$ for $\operatorname{Im}z>0$, zero physical-sheet ghosts). Replacing the off-shell non-analytic width of 5.3 with $\Sigma_g(z)=-\frac{\rho}{4\pi}z^2\ln(-z)$ restores Schwarz reflection and exact on-shell unitarity without negative-real tachyons, but produces two complex-conjugate Lee–Wick poles at $98.9441\pm56.6122i$ and $99.9662\pm56.4867i$ ($|z_{\mathrm{LW}}|\approx114$).

## New in 5.0

[Section 20 in Russian](docs/MIXING_RU.md) · [Response model](mixing.py) · [Seven tests](verify_mixing.py)

A quadratic model couples two discrete modes to two continuum species. Its forward optical identity holds across the open cut. Two simple poles below threshold have positive semidefinite spectral weights. This model replaces the reduced response. Matching it to the SU(2) action remains open.

## Independent channels in 4.9

[Proof inventory in Russian](docs/PROOF_STATUS_RU.md) · [Forward block tests](verify_continuum.py) · [Version 4.8](https://github.com/Homiakus/UCSH_Theory/tree/bf46cd27d54d80379c29cf58dcbdb4a49138c3b8)

Section 19 derives the four eigenvalues for fixed colors. A rank-one spectral contribution can remove the negative eigenvalue on the chosen lip. If its independent transitions satisfy their own optical identity, the same contribution cancels from the optical defect. This rules out that additive repair under the stated assumptions. The extension specifies forward data only.

## Scattering in 4.8

[Sections 17–18 in Russian](docs/SCATTERING_RU.md) · [Scattering kernel](scattering.py) · [Seven checks](verify_scattering.py) · [Version 4.7](https://github.com/Homiakus/UCSH_Theory/tree/cc0d1f2b8b604c155c9f2b693289fdfa7fc01469)

| Test | Result |
|---|---|
| Contact vertex | Four terms from the field strengths and the first two operator variations agree with an independent projected action calculation |
| Contact plus three exchange channels | Maximum Ward residual 1.60e−14 over 96 seeded longitudinal replacements |
| Forward elastic polarizations | Opposite absorptive signs above threshold except at the isolated zero u = 4 |
| Scope | Massless colored asymptotic states, common continuation and no other contributions at the same order |

At u = 1.44 the two reduced imaginary parts on one lip are +0.27169790 and −1.50755672. A common sign flip cannot restore positivity. The result concerns the minimal gauge interaction. It does not exclude all continuum models. The next test needs explicit continuum interactions and an independent sum over intermediate states.

## Boundary construction in 4.7

[Sections 15–16 in Russian](docs/EXTENSION_RU.md) · [Eight tests](verify_extension.py) · [Version 4.6](https://github.com/Homiakus/UCSH_Theory/tree/2a558dbba39fc33961deccfd2e8f595ea4f62371)

| Result | Scope |
|---|---|
| Half-line Green function with positive continuum density | Auxiliary coordinate for each free channel, no physical extra dimension inferred |
| Correlated Robin parameter and weight | Preserves both infrared coefficients. At or above the reference boundary parameter the propagator has no zero in the open spectral gap |
| Non-Abelian cubic gauge vertex | Includes the operator variation. All three off-shell contractions tested on 100 configurations |
| Independent SU(2) action test | Six Fourier modes, three colors, cubic coefficient checked by step extrapolation |

This family does not establish radiative protection. The tree-level identity and the free discontinuity do not prove interacting unitarity.

## Covariant baseline in 4.6

[Sections 13–14 in Russian](docs/COVARIANT_RU.md) · [Nine tests](verify_covariant.py) · [Version 4.5](https://github.com/Homiakus/UCSH_Theory/tree/ff997b4eb53155301f65dbb702be0ff72dc8f33f)

This is an independent covariant Euclidean action outside the pure trace class. Its flat quadratic kernels use the square-root profiles of Section 12. Only free exchange is continued with the positive spectral prescription.

| Result | Test or limitation |
|---|---|
| Separate Weyl and Abelian form factors | Symbolic Hessian checks include longitudinal and trace perturbations |
| Massive continuum and null residues | Positive on conserved sources. Using the wrong trace coefficient gives −3/2 for the spatial identity source |
| First cubic variation | Matrix divided differences checked at repeated eigenvalues. Full momentum-space amplitudes remain open |
| Exact addition of a local slope | Every nonzero slope creates extra principal-sheet poles in this ansatz. This is a sensitivity test, not a loop calculation |

## Tensor obstruction in 4.5

For signed heat mixtures with rates in a compact positive interval and finite sums of polynomial-exponential profiles, the normalized tensor response satisfies

$$
\int_0^\infty K_h(x)\frac{dx}{\sqrt{x}}=0.
$$

Here $x=sp_E^2$. This result uses the geometric Dirac branch at quadratic field order with the entire flat volume density subtracted. It does not constrain all possible gravitational actions.

| Approach | Result | Remaining issue |
|---|---|---|
| Change the profile within the class | Positive infrared tensor normalization forces a positive zero | Signed weights do not suffice |
| Cancel the linear slopes by local additions | Both modified factors are at least one on the real axis | Infinitely many nonreal zeros; two conjugate pairs localized by rational bounds |
| Shift the original profile by a constant mass | Both kinetic coefficients are positive for $0\le sm^2<1$ | Tensor obstruction persists throughout this window |
| Use an independent square-root continuum | Same low-momentum slopes, positive scalar density and no extra isolated poles on the principal sheet | A branch cut, slower ultraviolet decay and no derivation from the common trace |

[Section 12 in Russian](docs/OBSTRUCTION_RU.md) · [Disk certificates and mass tests](verify_obstruction.py) · [Version 4.4](https://github.com/Homiakus/UCSH_Theory/tree/6e89fe4ea8d6eaad530782d12d541d77c558c2c3)

## Baseline in 4.4

Section 11 retains all momentum powers at second order in the fields. The variable is $x=sp_E^2$. The table lists zeros of normalized response factors, before inversion, without the overall kinetic momentum factor.

| Sector | Profile | Positive zero | Negative zero | Value at zero |
|---|---|---:|---:|---:|
| Tensor | f | 2.6056307024 | none | 1 |
| Tensor | g | 5.0845280306 | −2.3792924630 | 1 |
| Abelian gauge | f | 14.1393355343 | none | 1 |
| Abelian gauge | g | 19.0426223531 | none | 0 |

The old estimate 5/3 comes from linearizing the tensor factor for f. Proposition 5 counts real zeros analytically. [Rational interval tests](verify_form_factors.py) bound the five nonzero roots to width 1e−11 and check the signs independently by quadrature. Section 12 extends this analysis to complex zeros. Interacting stability remains open. No particle interpretation is assumed.

## Local approximation in 4.3

Sections 9–10 use an explicit continuation prescription for local coefficients through fourth order, with massless geometric copies. The full Lorentzian spectral trace is not constructed.

| Test | Result | Limitation |
|---|---|---|
| Lapse, scale factor and scalar variation | Friedmann equations and an off-shell identity without division by H | Homogeneous time reparametrizations only |
| Euclidean cap to closed de Sitter | Constraint and acceleration hold even at the turning point | Cosmological constant supplied |
| Tensor perturbation of Minkowski space | Opposite-residue pole at $sz=-5/3$ | Outside the controlled derivative expansion |
| Alternative filter $g(u)=u(3-u)e^{-u}/2$ | Keeps the Einstein term and removes the entire fourth coefficient | Also removes gauge terms sourced only by that coefficient |

The original filter remains the baseline. See [derivation and sphere experiment in Russian](docs/LORENTZIAN_RU.md) and [symbolic tests](verify_lorentzian.py).

## Geometric baseline from 4.2

For a Riemannian metric $g=dt^2+a(t)^2h$ on a circle times a closed spin three-manifold, put $H=a'/a$. The symmetrized square $L_s$ loses a derivative term retained by the geometric square $L_g$. With rank-four spinors and the trace normalization of the paper,

$$
A_2(L_s)-A_2(L_g)=-\frac{3}{16\pi^2}\int H^2\,dV_g.
$$

The geometric branch must therefore be chosen explicitly to obtain the usual scalar curvature coefficient on moving slices. Sections 7–8 give the calculation, a mode test and the leading metric variation.

| Question | Result | Scope |
|---|---|---|
| Does the filter remove the leading volume term? | Yes, for the smooth heat expansion | A sharp window can restore it |
| Does curvature survive? | The geometric branch gives $-\int R\,dV/(96\pi^2s)$ for one copy | Closed Riemannian spin four-manifolds |
| What happens at fourth heat order? | The geometric coefficient is $11/90$ on the unit four-sphere and zero on the warped round cylinder with periodic time | Integrated coefficient; neither value is universal |
| What happens to masses? | A prescribed volume subtraction removes the flat contribution exactly | Constant finite Hermitian matrix; no dynamical protection |
| Which field equations follow? | Leading Euclidean Einstein equation with an explicitly chosen matter convention | Higher orders and Lorentzian dynamics remain open |

### Numerical benchmark

For $a(t)=1/(1+0.35\cos t)$, period $2\pi$ and a round unit three-sphere, the observable is $s\,\tau(f(sL))$. Fourier projection includes the derivative term only for the geometric operator.

| s | Symmetrized | Geometric |
|---:|---:|---:|
| 0.08 | −1.026886 | −0.916693 |
| 0.04 | −1.030538 | −0.916743 |
| 0.02 | −1.032388 | −0.916755 |
| 0.01 | −1.033320 | −0.916759 |
| Analytic limit, evaluated by quadrature | −1.034256 | −0.916760 |

## Reproduce

Use Python 3.10+, Z3 on PATH or a discoverable shared library, and Lean 4.10.0. The project pins the compiler in [lean-toolchain](lean-toolchain). Run from the repository root.

~~~sh
python3 -m pip install -r requirements.txt
sh verify.sh
~~~

For the additional noncommutative algebra proofs, prepare Mathlib v4.10.0 with Lake and run the full suite.

~~~sh
lake update
lake exe cache get Mathlib/Algebra/Ring/Basic.lean Mathlib/Tactic/Abel.lean
sh verify.sh --mathlib
~~~

If Mathlib is already built, set UCSH_MATHLIB_PATH to the colon-separated Lean library directories for Mathlib and its dependencies. The recorded run used this route. The script compiles both modules in a temporary directory, imports them again and reports axiom dependencies. The first command sequence alone omits the seventeen Mathlib lemmas.

Rebuild the paper separately with **latexmk -pdf -halt-on-error UCSH_Theory_Manuscript.tex**.

## Verification record

| Module | Recorded checks | What the check covers |
|---|---:|---|
| [Lean core](UCSHTheoryProofs.lean) | 27 lemmas | Split maps, charge sums and integer coefficient arithmetic |
| [Lean + Mathlib](UCSHOperators.lean) | 17 lemmas | Noncommuting products, square comparison, chirality, mass and additive cancellation |
| [Z3](verify_ucsh_z3_proofs.py) | 11 queries | 8 UNSAT and 3 expected SAT witnesses |
| [Flat model](verify_ucsh_theory.py) | 7 tests | 625 matrix blocks, moments and conditional estimates |
| [Static product](verify_curvature.py) | 3 tests | Two spin structures, filters and mass sensitivity |
| [Moving product](verify_dynamic.py) | 3 tests | Time-dependent spectrum, four-sphere and internal matrix |
| [Lorentzian sector](verify_lorentzian.py) | 6 tests | Lapse, de Sitter, tensor contraction, pole, filter moments and sphere sum |
| [Form factors](verify_form_factors.py) | 4 tests | Normalization, rational brackets, integral cross-check and Taylor coefficients |
| [Tensor obstruction](verify_obstruction.py) | 7 tests | Complex disks, mass shifts, signed profiles, sum rule and continuum |
| [Covariant model](verify_covariant.py) | 9 tests | Projectors, conserved sources, cut density, vertices and deformation poles |
| [Boundary and gauge](verify_extension.py) | 8 tests | Half-line discretization, density, slope, gap, Ward contractions and SU(2) action |
| [Four-point scattering](verify_scattering.py) | 7 tests | Contact extraction, Ward identity, permutation and forward limits |
| [Continuum](verify_continuum.py) | 4 tests | Full fixed-color block, spectral integral, positivity threshold and optical defect |
| [Mixed response](verify_mixing.py) | 7 tests | Direct discretization, rank, poles, transversality and optical identity |
| [SU(2) gauge extension](verify_gauge_mixing.py) | 8 tests | $I=0,1,2$ Ward/crossing/permutations, Krein sign, threshold divergence |
| [Continuum S-matrix](verify_unitarity_bounds.py) | 5 tests | Exact $S^\dagger S=I$, matrix Argand circle, UV EFT scale and K-matrix |
| [4×4 multichannel S](verify_multichannel_smatrix.py) | 5 tests | Elastic/inelastic unitarity, probability conservation and resonance poles |
| [Causality & Källén–Lehmann](verify_spectral_causality.py) | 5 tests | Sum rule (`9.24e-33`), Herglotz zero-ghost check, Schwarz & Lee–Wick poles |
| [UV Herglotz completion](verify_uv_completion.py) | 4 tests | Closed-form dispersion integral, zero Lee–Wick poles, $4\times4$ unitarity |
| [SU(3) color channels](verify_su3_gauge_mixing.py) | 3 tests | Gell-Mann Casimirs/Jacobi, $\mathbf{8}_S$ ($d^{abc}$) positivity, $\mathbf{8}_A$ sign |
| [SM gauge product](verify_sm_gauge_product.py) | 4 tests | Electroweak rotation, $gg\to\gamma\gamma$ Ward, $6\times6$ cut and SM anomalies |
| [2-loop SM RGEs](verify_sm_rg_running.py) | 4 tests | Analytic 1-loop check, asymptotic freedom, 1- vs 2-loop unification gap |
| [SM thresholds](verify_sm_thresholds.py) | 4 tests | Split unification at $7.57\times10^{15}\,\mathrm{GeV}$ and $\alpha_s$ sensitivity |
| [Higgs stability](verify_higgs_stability.py) | 3 tests | Minimal-SM instability ($1.50\times10^{11}\,\mathrm{GeV}$) and portal threshold |
| [Bianchi I & graviton](verify_anisotropic_gravity.py) | 3 tests | Kasner shear, Herglotz dispersion match, massless pole and zero ghosts |

The 6.0 Python (113 tests) and Z3 (11 queries) checks passed on Windows Python 3.11 via `verify.ps1`. Both Lean files match the 4.9 run without sorryAx. The 5.0 environment lacked Lean, so the modules were not recompiled. Section 20 has no Lean formalization. The Lean modules do not formalize the unbounded operator domains, heat asymptotics, or gravitational field equations. The paper contains analytic arguments requiring independent review. Numerical tolerances measure regression agreement.

## Reading order and open questions

1. Sections 1–2 construct the flat witness and compute its heat trace.
2. Sections 3–5 distinguish algebraic consequences from possible physical interpretations. The inflation parameter, unification scales and electromagnetic shift are inputs.
3. [Section 6 in Russian](docs/CURVATURE_RU.md) explains the static control experiment.
4. [Sections 7–8 in Russian](docs/DYNAMICS_RU.md) explain the dynamic discrepancy and the subtraction prescription.
5. [Sections 9–10 in Russian](docs/LORENTZIAN_RU.md) describe the local continuation, tensor test and profile tradeoff.
6. [Section 11 in Russian](docs/FORM_FACTORS_RU.md) explains the real-zero count and the restriction on mixtures.
7. [Section 12 in Russian](docs/OBSTRUCTION_RU.md) covers the sum rule, real-axis repair, complex obstruction and positive continuum.
8. [Sections 13–14 in Russian](docs/COVARIANT_RU.md) cover the independent action, physical polarizations and sensitivity to local terms.
9. [Sections 15–16 in Russian](docs/EXTENSION_RU.md) explain the Robin family and off-shell cubic vertex.
10. [Sections 17–18 in Russian](docs/SCATTERING_RU.md) explain the four-point amplitude and conditional failure of forward positivity.
11. [Section 19 and proof inventory](docs/PROOF_STATUS_RU.md) explain the independent-channel obstruction.
12. [Section 20](docs/MIXING_RU.md) derives the coupled response and its spectral weights.

Open problems include general anisotropic slices, spacetime-dependent masses and continuation beyond the local expansion. GFT emergence, a physical foliation Ward identity, dark matter abundance and unique generation counting remain conjectural.

[Version 3 archive](https://github.com/Homiakus/UCSH_Theory/tree/c8bb6b9e76c2ec40820b4ac21545b743dd9de4a8) · [Version 4.3 baseline](https://github.com/Homiakus/UCSH_Theory/tree/21342447e4b05807c6312ecdad7e1a64e98417e4) · [Version 4.2 baseline](https://github.com/Homiakus/UCSH_Theory/tree/112e80893314e8dfc21a6b7ab7012b880b5468c5) · [Version 4.1 baseline](https://github.com/Homiakus/UCSH_Theory/tree/1a44f6e027778de8bfe82754ae8f0fb5906ec620) · [License](LICENSE)

The two monographs under docs/monographs preserve historical proposals. See the audit before citing them.
