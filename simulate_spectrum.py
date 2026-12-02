"""
simulate_spectrum.py — Per-channel HeRM signal simulation across energy spectra.

Simulates singlet, triplet, IR, and quasiparticle/evaporation signals
independently for each event, recording per-channel detected energy,
quanta counts, and arrival times. Supports mono-energetic, flat,
WIMP, and arbitrary user-defined energy spectra.

Usage examples:
    python simulate_spectrum.py --spectrum mono --recoil_type ER --n_events 100 --energies 100,1000,5000
    python simulate_spectrum.py --spectrum flat --recoil_type NR --n_events 500 --flat_min 50 --flat_max 5000
    python simulate_spectrum.py --spectrum wimp --recoil_type NR --n_events 200 --wimp_mass 1000
    python simulate_spectrum.py --spectrum custom --recoil_type NR --spectrum_file my_spectrum.txt --n_events 300

key flags

--per_sensor --> save per sensor hits and timing
--max_qp 100000 --> set max QPs to propagate before reweighting (default is 100K)
--save_raw --> save full per-quanta arrival times and energies to HDF5 (.h5) file
--geometry HeRALD_LBNL --> override detector geometry (auto-sets fill_height, cell_radius)
--vertex_dist {cylinder,point,disk,annulus} --> control event vertex distribution (default: cylinder)
    point:   --vertex_x 0 --vertex_y 0 --vertex_z 1.5
    disk:    --vertex_r 1.0 --vertex_z 2.0
    annulus: --vertex_r_inner 0.5 --vertex_r_outer 1.5 --vertex_z 1.0

All detector configuration parameters (reflection probs, Fano factors, step size, etc.)
can be overridden from the command line. Run with --help for the full list.

structure of npz file (always saved):
    recoil_energies      — (n_events,) float64, recoil energy in eV
    recoil_types         — (n_events,) int, 0 = ER, 1 = NR
    n_quanta_generated   — (n_events, 4) int, quanta produced per channel [singlet, triplet, IR, QP]
    detected_energy      — (n_events, 4) float64, total detected energy per channel (eV)
    detected_count       — (n_events, 4) float64, detected quanta per channel (weighted if downsampled)
    mean_arrival_time    — (n_events, 4) float64, mean arrival time per channel (µs), NaN if no hits
    spectrum_mode        — string, one of mono/flat/wimp/custom
    detector_config      — dict, snapshot of all configuration constants

    vertex_positions      — (n_events, 3) float64, primary vertex (x, y, z) in cm

    with --per_sensor:
        sensor_det_energy — (n_events, 4, n_sensors) float64, detected energy per channel per sensor
        sensor_det_count  — (n_events, 4, n_sensors) float64, detected count per channel per sensor
        sensor_det_time   — (n_events, 4, n_sensors) float64, mean arrival time per channel per sensor

    with --spectrum wimp:
        wimp_mass        — float64, WIMP mass in MeV
        wimp_mass_labels — (n_events,) float64, WIMP mass label per event

structure of h5 file (with --save_raw):
events/{event_index}/
    attrs: recoil_energy, recoil_type
    {channel}/                          # singlet, triplet, ir, qp
        attrs: weight                   # 1.0 normally, >1.0 if QP downsampled
        {sensor_index}/                 # only sensors with hits
            arrival_times   — float64 array (µs)
            energies        — float64 array (eV)

"""

import argparse
import time
import numpy as np
from tqdm import tqdm

import HeRM as H

# ============================================================
# DETECTOR CONFIGURATION — edit this section before running
# ============================================================
DETECTOR_GEOMETRY = "HeRALD_LBNL_TopOnly"   # Options: HeRALD_v1, HeRALD_v1_monolithic,
                                            #          HeRALD_LBNL, HeRALD_LBNL_TopOnly,
                                            #          HeRALD_UMass_splitCPD, HeRALD_UMass_monolithic

# Geometry-matched defaults for fill height, cell radius, and the height of
# the top sensors above the fill.
# Set to None to use the built-in default for the chosen geometry,
# or override with a specific value.
_GEOMETRY_DEFAULTS = {
    "HeRALD_v1":              {"fill_height": 4.8,  "cell_radius": 3.5,   "sensor_height_above_fill": 0.4},
    "HeRALD_v1_monolithic":   {"fill_height": 4.8,  "cell_radius": 3.5,   "sensor_height_above_fill": 0.4},
    "HeRALD_LBNL":            {"fill_height": 3.0,  "cell_radius": 2.381, "sensor_height_above_fill": 0.68},
    "HeRALD_LBNL_TopOnly":    {"fill_height": 3.0,  "cell_radius": 2.381, "sensor_height_above_fill": 0.68},
    "HeRALD_UMass_splitCPD":  {"fill_height": 2.7,  "cell_radius": 3.5,   "sensor_height_above_fill": 0.3},
    "HeRALD_UMass_monolithic":{"fill_height": 2.77, "cell_radius": 3.5,   "sensor_height_above_fill": 0.23},
}
_defaults = _GEOMETRY_DEFAULTS.get(DETECTOR_GEOMETRY,
                                   {"fill_height": 4.8, "cell_radius": 3.5,
                                    "sensor_height_above_fill": 0.4})
FILL_HEIGHT = _defaults["fill_height"]   # Helium fill height in cm (auto from geometry)
CELL_RADIUS = _defaults["cell_radius"]   # Cell radius in cm (auto from geometry)
SENSOR_HEIGHT_ABOVE_FILL = _defaults["sensor_height_above_fill"]   # Top-sensor bottom face
                                         # above the liquid surface in cm (auto from geometry)

# QP channel parameters
QP_WALL_REFLECTION_PROB = 0.3       # Probability of QP reflecting off walls
QP_WALL_DIFFUSE_PROB = 0.0          # Fraction of QP reflections that are diffuse
QP_WALL_ANDREEV_PROB = 0.0          # Probability of Andreev reflection off walls
QP_SENSOR_REFLECTION_PROB = 0.0     # Probability of QP reflecting off sensors
QP_SENSOR_DIFFUSE_PROB = 0.0        # Fraction of QP sensor reflections that are diffuse
QP_SENSOR_ANDREEV_PROB = 0.0        # Probability of Andreev reflection off sensors

# VUV photon channel parameters (~80 nm singlet / triplet fluorescence)
VUV_PHOTON_ENERGY = 16.0            # eV; He₂* excimer emission energy
UV_WALL_REFLECTION_PROB = 0.29      # Cu at 80 nm (Palik, Handbook of Optical Constants, 1991)
UV_WALL_DIFFUSE_PROB = 1.0          # Machined Cu roughness >> 80 nm wavelength
UV_SENSOR_REFLECTION_PROB = 0.35    # Si at 80 nm (Palik 1985)
UV_SENSOR_DIFFUSE_PROB = 0.3        # Polished Si wafer, mostly specular
UV_RAYLEIGH_MFP = 30.0              # Rayleigh scattering MFP in LHe (cm)
                                    # Seidel et al., NIM A 489, 189 (2002)

# IR photon channel parameters — ionization (4 eV / 310 nm)
IR_ION_WALL_REFLECTION_PROB = 0.33  # Cu at 310 nm (Palik 1991)
IR_ION_WALL_DIFFUSE_PROB = 0.8      # Roughness comparable to wavelength
IR_ION_SENSOR_REFLECTION_PROB = 0.55  # Si at 310 nm (Palik 1985)
IR_ION_SENSOR_DIFFUSE_PROB = 0.1    # Polished Si wafer

# IR photon channel parameters — excitation (0.5 eV / 2.5 µm)
IR_EXC_WALL_REFLECTION_PROB = 0.97  # Cu highly reflective in mid-IR (Palik 1991)
IR_EXC_WALL_DIFFUSE_PROB = 0.1      # Roughness << wavelength, mostly specular
IR_EXC_SENSOR_REFLECTION_PROB = 0.30  # Si at 2.5 µm (Palik 1985)
IR_EXC_SENSOR_DIFFUSE_PROB = 0.05   # Polished Si wafer

TRIPLET_FLUORESCENCE_YIELD = 1.0    # Fraction of wall-incident triplets that fluoresce
                                    # (vs. non-radiative quench). 1.0 for Cu walls
                                    # (HeRALD demo, 2307.11877)

# Singlet:triplet branching ratio
SINGLET_FRACTION = None             # Fraction of total UV energy in singlet channel.
                                    # None = use digitized Hertel yield curves (energy-dependent).
                                    # 0.5 = equal energy split. Effective r~0.6 at high ER.

# Simulation parameters
STEP_SIZE = 0.05                    # Ray-marching step size in cm
MAX_DIST = 10.0                     # Maximum propagation distance in cm
QP_TEMPERATURE = 2.0                # Effective temperature for QP momentum sampling (K)
MAX_QP_SIMULATED = 100000           # Max QPs to propagate per event; extras are downsampled
                                    # and results scaled by weight = n_qp / MAX_QP_SIMULATED

# Fano factors — per-channel variance control (1.0 = Poisson, <1 = sub-Poisson)
FANO_SINGLET = 1.0
FANO_TRIPLET = 1.0
FANO_IR = 1.0
# ============================================================


def get_detector_config(detector=None):
    """Return a dict snapshot of all detector configuration constants.

    If a built VDetector is passed, the effective (post-resolution) geometry
    values are recorded; otherwise the raw configuration values are used."""
    return dict(
        detector_geometry=DETECTOR_GEOMETRY,
        fill_height=FILL_HEIGHT,
        cell_radius=CELL_RADIUS,
        sensor_height_above_fill=(detector.sensor_height_above_fill if detector is not None
                                  else SENSOR_HEIGHT_ABOVE_FILL),
        qp_wall_reflection_prob=QP_WALL_REFLECTION_PROB,
        qp_wall_diffuse_prob=QP_WALL_DIFFUSE_PROB,
        qp_wall_andreev_prob=QP_WALL_ANDREEV_PROB,
        qp_sensor_reflection_prob=QP_SENSOR_REFLECTION_PROB,
        qp_sensor_diffuse_prob=QP_SENSOR_DIFFUSE_PROB,
        qp_sensor_andreev_prob=QP_SENSOR_ANDREEV_PROB,
        maxon_momentum=H.MAXON_MOMENTUM,
        roton_min_momentum=H.ROTON_MIN_MOMENTUM,
        phonon_evap_onset=H.PHONON_EVAP_ONSET,
        max_stable_momentum=H.MAX_STABLE_MOMENTUM,
        uv_wall_reflection_prob=UV_WALL_REFLECTION_PROB,
        uv_wall_diffuse_prob=UV_WALL_DIFFUSE_PROB,
        vuv_photon_energy=VUV_PHOTON_ENERGY,
        uv_sensor_reflection_prob=UV_SENSOR_REFLECTION_PROB,
        uv_sensor_diffuse_prob=UV_SENSOR_DIFFUSE_PROB,
        uv_rayleigh_mfp=UV_RAYLEIGH_MFP,
        ir_ion_wall_reflection_prob=IR_ION_WALL_REFLECTION_PROB,
        ir_ion_wall_diffuse_prob=IR_ION_WALL_DIFFUSE_PROB,
        ir_ion_sensor_reflection_prob=IR_ION_SENSOR_REFLECTION_PROB,
        ir_ion_sensor_diffuse_prob=IR_ION_SENSOR_DIFFUSE_PROB,
        ir_exc_wall_reflection_prob=IR_EXC_WALL_REFLECTION_PROB,
        ir_exc_wall_diffuse_prob=IR_EXC_WALL_DIFFUSE_PROB,
        ir_exc_sensor_reflection_prob=IR_EXC_SENSOR_REFLECTION_PROB,
        ir_exc_sensor_diffuse_prob=IR_EXC_SENSOR_DIFFUSE_PROB,
        triplet_fluorescence_yield=TRIPLET_FLUORESCENCE_YIELD,
        step_size=STEP_SIZE,
        max_dist=MAX_DIST,
        qp_temperature=QP_TEMPERATURE,
        max_qp_simulated=MAX_QP_SIMULATED,
        fano_singlet=FANO_SINGLET,
        fano_triplet=FANO_TRIPLET,
        fano_ir=FANO_IR,
        singlet_fraction=SINGLET_FRACTION,
    )


def build_detector():
    """Construct and configure the VDetector from the configuration block."""
    geometry_map = {
        "HeRALD_v1": H.HeRALD_v1,
        "HeRALD_v1_monolithic": H.HeRALD_v1_monolithic,
        "HeRALD_LBNL": H.HeRALD_LBNL,
        "HeRALD_LBNL_TopOnly": H.HeRALD_LBNL_TopOnly,
        "HeRALD_UMass_splitCPD": H.HeRALD_UMass_splitCPD,
        "HeRALD_UMass_monolithic": H.HeRALD_UMass_monolithic,
    }
    if DETECTOR_GEOMETRY not in geometry_map:
        raise ValueError(f"Unknown geometry '{DETECTOR_GEOMETRY}'. "
                         f"Options: {list(geometry_map.keys())}")

    detector = geometry_map[DETECTOR_GEOMETRY](fill_height=FILL_HEIGHT,
                                               sensor_height_above_fill=SENSOR_HEIGHT_ABOVE_FILL)

    detector.set_QP_wall_reflection_prob(QP_WALL_REFLECTION_PROB)
    detector.set_QP_wall_diffuse_prob(QP_WALL_DIFFUSE_PROB)
    detector.set_QP_wall_Andreev_prob(QP_WALL_ANDREEV_PROB)
    detector.set_QP_sensor_reflection_prob(QP_SENSOR_REFLECTION_PROB)
    detector.set_QP_sensor_diffuse_prob(QP_SENSOR_DIFFUSE_PROB)
    detector.set_QP_sensor_Andreev_prob(QP_SENSOR_ANDREEV_PROB)
    detector.set_vuv_photon_energy(VUV_PHOTON_ENERGY)
    detector.set_UV_wall_reflection_prob(UV_WALL_REFLECTION_PROB)
    detector.set_UV_wall_diffuse_prob(UV_WALL_DIFFUSE_PROB)
    detector.set_UV_sensor_reflection_prob(UV_SENSOR_REFLECTION_PROB)
    detector.set_UV_sensor_diffuse_prob(UV_SENSOR_DIFFUSE_PROB)
    detector.set_UV_rayleigh_mfp(UV_RAYLEIGH_MFP)
    detector.set_IR_ion_wall_reflection_prob(IR_ION_WALL_REFLECTION_PROB)
    detector.set_IR_ion_wall_diffuse_prob(IR_ION_WALL_DIFFUSE_PROB)
    detector.set_IR_ion_sensor_reflection_prob(IR_ION_SENSOR_REFLECTION_PROB)
    detector.set_IR_ion_sensor_diffuse_prob(IR_ION_SENSOR_DIFFUSE_PROB)
    detector.set_IR_exc_wall_reflection_prob(IR_EXC_WALL_REFLECTION_PROB)
    detector.set_IR_exc_wall_diffuse_prob(IR_EXC_WALL_DIFFUSE_PROB)
    detector.set_IR_exc_sensor_reflection_prob(IR_EXC_SENSOR_REFLECTION_PROB)
    detector.set_IR_exc_sensor_diffuse_prob(IR_EXC_SENSOR_DIFFUSE_PROB)
    detector.set_triplet_fluorescence_yield(TRIPLET_FLUORESCENCE_YIELD)

    return detector


def random_position_in_cylinder(cell_radius, fill_height):
    """Sample a uniform random position inside the cylindrical liquid volume."""
    r = cell_radius * np.sqrt(np.random.random())
    phi = 2 * np.pi * np.random.random()
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    z = np.random.uniform(0, fill_height)
    return x, y, z


def random_position_on_disk(radius, z0):
    """Sample a uniform random position on a filled disk at height z0."""
    r = radius * np.sqrt(np.random.random())
    phi = 2 * np.pi * np.random.random()
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    return x, y, z0


def random_position_on_annulus(r_inner, r_outer, z0):
    """Sample a uniform random position on an annulus at height z0."""
    r = np.sqrt(np.random.uniform(r_inner**2, r_outer**2))
    phi = 2 * np.pi * np.random.random()
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    return x, y, z0


def make_vertex_sampler(args):
    """Build a zero-argument callable that returns (x, y, z) for each event."""
    dist = args.vertex_dist

    if dist == "cylinder":
        return lambda: random_position_in_cylinder(CELL_RADIUS, FILL_HEIGHT)

    elif dist == "point":
        vx = args.vertex_x if args.vertex_x is not None else 0.0
        vy = args.vertex_y if args.vertex_y is not None else 0.0
        vz = args.vertex_z if args.vertex_z is not None else FILL_HEIGHT / 2
        return lambda: (vx, vy, vz)

    elif dist == "disk":
        radius = args.vertex_r if args.vertex_r is not None else CELL_RADIUS
        z0 = args.vertex_z if args.vertex_z is not None else FILL_HEIGHT / 2
        return lambda: random_position_on_disk(radius, z0)

    elif dist == "annulus":
        if args.vertex_r_inner is None:
            raise ValueError("--vertex_r_inner is required for annulus distribution")
        r_inner = args.vertex_r_inner
        r_outer = args.vertex_r_outer if args.vertex_r_outer is not None else CELL_RADIUS
        z0 = args.vertex_z if args.vertex_z is not None else FILL_HEIGHT / 2
        if r_inner >= r_outer:
            raise ValueError(f"--vertex_r_inner ({r_inner}) must be less than "
                             f"--vertex_r_outer ({r_outer})")
        return lambda: random_position_on_annulus(r_inner, r_outer, z0)

    else:
        raise ValueError(f"Unknown vertex distribution: {dist}")


def simulate_event(detector, energy, recoil_type, vertex_sampler=None,
                   save_per_sensor=False,
                   save_raw=False, fano_singlet=1.0, fano_triplet=1.0, fano_ir=1.0):
    """
    Simulate a single recoil event and return per-channel results.

    Returns
    -------
    n_generated : (4,) array — [singlet, triplet, IR, QP] quanta counts
    det_energy  : (4,) array — total detected energy per channel (eV)
    det_count   : (4,) array — number of detected quanta per channel
    mean_time   : (4,) array — mean arrival time per channel (us), NaN if no hits
    sensor_energy : (4, nsensors) array or None — per-sensor detected energy
    sensor_count  : (4, nsensors) array or None — per-sensor detected count
    sensor_time   : (4, nsensors) array or None — per-sensor mean arrival time
    raw_signals : list of (HermSignal, weight) or None — raw signal objects per channel
    """
    quanta = H.GetQuanta(energy, recoil_type, T=QP_TEMPERATURE,
                         fano_singlet=fano_singlet, fano_triplet=fano_triplet, fano_IR=fano_ir,
                         singlet_fraction=SINGLET_FRACTION)
    n_singlet = quanta.get_nSingletPhotons()
    n_triplet = quanta.get_nTripletMolecules()
    n_ir = quanta.get_nIRPhotons()
    n_ir_ion = quanta.get_nIRPhotons_ion()
    n_ir_exc = quanta.get_nIRPhotons_exc()
    n_qp = quanta.get_nQuasiparticles()

    n_generated = np.array([n_singlet, n_triplet, n_ir, n_qp])
    det_energy = np.zeros(4)
    det_count = np.zeros(4)
    mean_time = np.full(4, np.nan)

    if vertex_sampler is not None:
        x, y, z = vertex_sampler()
    else:
        x, y, z = random_position_in_cylinder(CELL_RADIUS, FILL_HEIGHT)
    nsensors = detector.get_nsensors()

    if save_per_sensor:
        sensor_energy = np.zeros((4, nsensors))
        sensor_count = np.zeros((4, nsensors))
        sensor_time = np.full((4, nsensors), np.nan)
    else:
        sensor_energy = None
        sensor_count = None
        sensor_time = None

    if save_raw:
        raw_signals = [None, None, None, None]
    else:
        raw_signals = None

    sim_kwargs = dict(max_dist=MAX_DIST, step_size=STEP_SIZE)

    def collect_signal(sig, ch_index, weight=1.0):
        """Extract detected energy, count, and mean time from a HermSignal."""
        for s in range(nsensors):
            if len(sig.energies[s]) > 0:
                e_s = np.sum(sig.energies[s]) * weight
                c_s = len(sig.energies[s]) * weight
                det_energy[ch_index] += e_s
                det_count[ch_index] += c_s
                if save_per_sensor:
                    sensor_energy[ch_index, s] = e_s
                    sensor_count[ch_index, s] = c_s
            if save_per_sensor and len(sig.arrivalTimes[s]) > 0:
                sensor_time[ch_index, s] = np.mean(sig.arrivalTimes[s])
        time_arrays = [sig.arrivalTimes[s] for s in range(nsensors)
                       if len(sig.arrivalTimes[s]) > 0]
        if time_arrays:
            all_times = np.concatenate(time_arrays)
            if len(all_times) > 0:
                mean_time[ch_index] = np.mean(all_times)

    if n_singlet > 0:
        sig = H.GetSingletSignal(detector, n_singlet, x, y, z, **sim_kwargs)
        collect_signal(sig, 0)
        if save_raw:
            raw_signals[0] = (sig, 1.0)

    if n_triplet > 0:
        sig = H.GetTripletSignal(detector, n_triplet, x, y, z, **sim_kwargs)
        collect_signal(sig, 1)
        if save_raw:
            raw_signals[1] = (sig, 1.0)

    if n_ir > 0:
        sig = H.HermSignal([[] for _ in range(nsensors)], [[] for _ in range(nsensors)])
        if n_ir_ion > 0:
            sig = sig + H.GetIRSignal(detector, n_ir_ion, x, y, z,
                                      photon_energy=H.IR_ENERGY_PER_IONIZATION,
                                      wall_reflection_prob=IR_ION_WALL_REFLECTION_PROB,
                                      wall_diffuse_prob=IR_ION_WALL_DIFFUSE_PROB,
                                      sensor_reflection_prob=IR_ION_SENSOR_REFLECTION_PROB,
                                      sensor_diffuse_prob=IR_ION_SENSOR_DIFFUSE_PROB,
                                      **sim_kwargs)
        if n_ir_exc > 0:
            sig = sig + H.GetIRSignal(detector, n_ir_exc, x, y, z,
                                      photon_energy=H.IR_ENERGY_PER_EXCITATION,
                                      wall_reflection_prob=IR_EXC_WALL_REFLECTION_PROB,
                                      wall_diffuse_prob=IR_EXC_WALL_DIFFUSE_PROB,
                                      sensor_reflection_prob=IR_EXC_SENSOR_REFLECTION_PROB,
                                      sensor_diffuse_prob=IR_EXC_SENSOR_DIFFUSE_PROB,
                                      **sim_kwargs)
        collect_signal(sig, 2)
        if save_raw:
            raw_signals[2] = (sig, 1.0)

    if n_qp > 0:
        if n_qp > MAX_QP_SIMULATED:
            n_qp_sim = MAX_QP_SIMULATED
            qp_weight = n_qp / MAX_QP_SIMULATED
        else:
            n_qp_sim = n_qp
            qp_weight = 1.0
        sig = H.GetEvaporationSignal(detector, n_qp_sim, x, y, z,
                                     T=QP_TEMPERATURE, **sim_kwargs)
        collect_signal(sig, 3, weight=qp_weight)
        if save_raw:
            raw_signals[3] = (sig, qp_weight)

    return n_generated, det_energy, det_count, mean_time, sensor_energy, sensor_count, sensor_time, raw_signals, (x, y, z)


def generate_energies(args):
    """
    Generate (energy, recoil_type, wimp_mass_label) tuples for all events.

    Returns
    -------
    events : list of (energy_eV, recoil_type_str, wimp_mass_or_nan)
    """
    events = []

    rtype = args.recoil_type

    if args.spectrum == "mono":
        if args.energies is not None:
            energy_grid = np.array([float(e) for e in args.energies.split(",")])
        else:
            energy_grid = np.geomspace(20, 10000, 20)
        for e in energy_grid:
            for _ in range(args.n_events):
                events.append((e, rtype, np.nan))

    elif args.spectrum == "flat":
        energies = np.random.uniform(args.flat_min, args.flat_max,
                                     size=args.n_events)
        for e in energies:
            events.append((e, rtype, np.nan))

    elif args.spectrum == "wimp":
        mass = args.wimp_mass
        minE, maxE, maxY = H.WIMP_spectrum_prep(mass)
        for _ in range(args.n_events):
            e = H.WIMP_spectrum(mass, minE, maxE, maxY)
            events.append((e, rtype, mass))

    elif args.spectrum == "custom":
        if args.spectrum_file is None:
            raise ValueError("--spectrum_file required for custom mode")
        data = np.loadtxt(args.spectrum_file)
        energies_table = data[:, 0]
        rates_table = data[:, 1]
        cdf = np.cumsum(rates_table)
        cdf = cdf / cdf[-1]
        uniform_samples = np.random.random(args.n_events)
        sampled_energies = np.interp(uniform_samples, cdf, energies_table)
        for e in sampled_energies:
            events.append((e, rtype, np.nan))

    else:
        raise ValueError(f"Unknown spectrum mode: {args.spectrum}")

    return events


def generate_output_name(args):
    """Build a descriptive output filename from the run parameters."""
    geom_short = DETECTOR_GEOMETRY.replace("HeRALD_", "Herald")
    parts = [f"Spectrum_{args.spectrum.capitalize()}_{args.recoil_type}"]

    if args.spectrum == "mono":
        if args.energies is not None:
            e_list = [float(e) for e in args.energies.split(",")]
        else:
            e_list = list(np.geomspace(20, 10000, 20))
        parts.append(f"energyMin_{int(min(e_list))}_energyMax_{int(max(e_list))}")
    elif args.spectrum == "flat":
        parts.append(f"energyMin_{int(args.flat_min)}_energyMax_{int(args.flat_max)}")
    elif args.spectrum == "wimp":
        parts.append(f"wimpMass_{int(args.wimp_mass)}MeV")
    elif args.spectrum == "custom":
        import os
        base = os.path.splitext(os.path.basename(args.spectrum_file))[0]
        parts.append(f"file_{base}")

    parts.append(f"nEvents_{args.n_events}")
    if args.seed is not None:
        parts.append(f"seed_{args.seed}")
    parts.append(geom_short)

    if args.vertex_dist != "cylinder":
        if args.vertex_dist == "point":
            vx = args.vertex_x if args.vertex_x is not None else 0.0
            vy = args.vertex_y if args.vertex_y is not None else 0.0
            vz = args.vertex_z  # resolved later, but may be None here
            parts.append(f"vtxPoint_{vx}_{vy}_{vz}")
        elif args.vertex_dist == "disk":
            vr = args.vertex_r
            vz = args.vertex_z
            parts.append(f"vtxDisk_r{vr}_z{vz}")
        elif args.vertex_dist == "annulus":
            ri = args.vertex_r_inner
            ro = args.vertex_r_outer
            vz = args.vertex_z
            parts.append(f"vtxAnnulus_ri{ri}_ro{ro}_z{vz}")

    return "_".join(parts) + ".npz"


def main():
    parser = argparse.ArgumentParser(
        description="Per-channel HeRM signal simulation across energy spectra.")
    parser.add_argument("--n_events", type=int, default=100,
                        help="MC events per energy point (mono) or total (other modes)")
    parser.add_argument("--recoil_type", required=True,
                        choices=["ER", "NR"],
                        help="Recoil type: ER (electronic) or NR (nuclear)")
    parser.add_argument("--spectrum", default="mono",
                        choices=["mono", "flat", "wimp", "custom"],
                        help="Energy spectrum mode")
    parser.add_argument("--energies", default=None,
                        help="Comma-separated energies in eV (mono mode)")
    parser.add_argument("--flat_min", type=float, default=20,
                        help="Min energy in eV (flat mode)")
    parser.add_argument("--flat_max", type=float, default=10000,
                        help="Max energy in eV (flat mode)")
    parser.add_argument("--wimp_mass", type=float, default=1000,
                        help="WIMP mass in MeV (wimp mode)")
    parser.add_argument("--spectrum_file", default=None,
                        help="Two-column text file: energy_eV rate (custom mode)")
    parser.add_argument("--per_sensor", action="store_true",
                        help="Save per-sensor energy and count arrays (shape: n_events x 4 x n_sensors)")
    parser.add_argument("--save_raw", action="store_true",
                        help="Save full per-quanta arrival times and energies to HDF5 (.h5) file")
    parser.add_argument("--output", default=None,
                        help="Output file path (auto-generated from parameters if omitted)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")

    # --- Detector configuration overrides (default=None means use in-file default) ---
    det = parser.add_argument_group("detector configuration",
                                    "Override any detector parameter (defaults from config block)")
    det.add_argument("--geometry", default=None,
                     choices=list(_GEOMETRY_DEFAULTS.keys()),
                     help="Detector geometry (also sets fill_height/cell_radius/"
                          "sensor_height_above_fill defaults)")
    det.add_argument("--fill_height", type=float, default=None,
                     help="Helium fill height in cm")
    det.add_argument("--cell_radius", type=float, default=None,
                     help="Cell radius in cm")
    det.add_argument("--sensor_height_above_fill", type=float, default=None,
                     help="Height of the top-sensor bottom face above the liquid "
                          "surface in cm (default: geometry's built-in height)")

    det.add_argument("--qp_wall_refl", type=float, default=None,
                     help="QP wall reflection probability")
    det.add_argument("--qp_wall_diffuse", type=float, default=None,
                     help="QP wall diffuse reflection fraction")
    det.add_argument("--qp_wall_andreev", type=float, default=None,
                     help="QP wall Andreev reflection probability")
    det.add_argument("--qp_sensor_refl", type=float, default=None,
                     help="QP sensor reflection probability")
    det.add_argument("--qp_sensor_diffuse", type=float, default=None,
                     help="QP sensor diffuse reflection fraction")
    det.add_argument("--qp_sensor_andreev", type=float, default=None,
                     help="QP sensor Andreev reflection probability")
    det.add_argument("--qp_temperature", type=float, default=None,
                     help="QP momentum sampling temperature (K)")
    det.add_argument("--max_qp", type=int, default=None,
                     help="Max QPs to simulate per event (downsample & weight if exceeded)")

    det.add_argument("--vuv_photon_energy", type=float, default=None,
                     help="VUV photon energy in eV")
    det.add_argument("--uv_wall_refl", type=float, default=None,
                     help="UV wall reflection probability")
    det.add_argument("--uv_wall_diffuse", type=float, default=None,
                     help="UV wall diffuse reflection fraction")
    det.add_argument("--uv_sensor_refl", type=float, default=None,
                     help="UV sensor reflection probability")
    det.add_argument("--uv_sensor_diffuse", type=float, default=None,
                     help="UV sensor diffuse reflection fraction")
    det.add_argument("--uv_rayleigh_mfp", type=float, default=None,
                     help="UV Rayleigh scattering mean free path in cm")

    det.add_argument("--ir_ion_wall_refl", type=float, default=None,
                     help="IR ionization wall reflection probability")
    det.add_argument("--ir_ion_wall_diffuse", type=float, default=None,
                     help="IR ionization wall diffuse fraction")
    det.add_argument("--ir_ion_sensor_refl", type=float, default=None,
                     help="IR ionization sensor reflection probability")
    det.add_argument("--ir_ion_sensor_diffuse", type=float, default=None,
                     help="IR ionization sensor diffuse fraction")
    det.add_argument("--ir_exc_wall_refl", type=float, default=None,
                     help="IR excitation wall reflection probability")
    det.add_argument("--ir_exc_wall_diffuse", type=float, default=None,
                     help="IR excitation wall diffuse fraction")
    det.add_argument("--ir_exc_sensor_refl", type=float, default=None,
                     help="IR excitation sensor reflection probability")
    det.add_argument("--ir_exc_sensor_diffuse", type=float, default=None,
                     help="IR excitation sensor diffuse fraction")

    det.add_argument("--triplet_fluorescence_yield", type=float, default=None,
                     help="Triplet fluorescence yield (0-1)")
    det.add_argument("--singlet_fraction", type=float, default=None,
                     help="Singlet fraction of UV energy (None=use yield curves)")

    det.add_argument("--fano_singlet", type=float, default=None,
                     help="Fano factor for singlet channel")
    det.add_argument("--fano_triplet", type=float, default=None,
                     help="Fano factor for triplet channel")
    det.add_argument("--fano_ir", type=float, default=None,
                     help="Fano factor for IR channel")

    det.add_argument("--step_size", type=float, default=None,
                     help="Ray-marching step size in cm")
    det.add_argument("--max_dist", type=float, default=None,
                     help="Maximum propagation distance in cm")

    # --- Vertex distribution ---
    vtx = parser.add_argument_group("vertex distribution",
                                     "Control where events are generated within the cell")
    vtx.add_argument("--vertex_dist", default="cylinder",
                     choices=["cylinder", "point", "disk", "annulus"],
                     help="Vertex distribution: cylinder (uniform in cell, default), "
                          "point (fixed position), disk (uniform on disk at fixed z), "
                          "annulus (uniform on annular ring at fixed z)")
    vtx.add_argument("--vertex_x", type=float, default=None,
                     help="x-coordinate in cm (point mode, default: 0)")
    vtx.add_argument("--vertex_y", type=float, default=None,
                     help="y-coordinate in cm (point mode, default: 0)")
    vtx.add_argument("--vertex_z", type=float, default=None,
                     help="z-coordinate in cm (point/disk/annulus, default: fill_height/2)")
    vtx.add_argument("--vertex_r", type=float, default=None,
                     help="Disk radius in cm (disk mode, default: cell_radius)")
    vtx.add_argument("--vertex_r_inner", type=float, default=None,
                     help="Inner radius in cm (annulus mode, required)")
    vtx.add_argument("--vertex_r_outer", type=float, default=None,
                     help="Outer radius in cm (annulus mode, default: cell_radius)")

    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    # --- Apply CLI overrides to module-level config globals ---
    global DETECTOR_GEOMETRY, FILL_HEIGHT, CELL_RADIUS, SENSOR_HEIGHT_ABOVE_FILL
    global QP_WALL_REFLECTION_PROB, QP_WALL_DIFFUSE_PROB, QP_WALL_ANDREEV_PROB
    global QP_SENSOR_REFLECTION_PROB, QP_SENSOR_DIFFUSE_PROB, QP_SENSOR_ANDREEV_PROB
    global QP_TEMPERATURE, MAX_QP_SIMULATED
    global VUV_PHOTON_ENERGY
    global UV_WALL_REFLECTION_PROB, UV_WALL_DIFFUSE_PROB
    global UV_SENSOR_REFLECTION_PROB, UV_SENSOR_DIFFUSE_PROB, UV_RAYLEIGH_MFP
    global IR_ION_WALL_REFLECTION_PROB, IR_ION_WALL_DIFFUSE_PROB
    global IR_ION_SENSOR_REFLECTION_PROB, IR_ION_SENSOR_DIFFUSE_PROB
    global IR_EXC_WALL_REFLECTION_PROB, IR_EXC_WALL_DIFFUSE_PROB
    global IR_EXC_SENSOR_REFLECTION_PROB, IR_EXC_SENSOR_DIFFUSE_PROB
    global TRIPLET_FLUORESCENCE_YIELD, SINGLET_FRACTION
    global FANO_SINGLET, FANO_TRIPLET, FANO_IR
    global STEP_SIZE, MAX_DIST

    # Geometry first: sets DETECTOR_GEOMETRY and recalculates the geometry-matched
    # fill_height/cell_radius/sensor_height defaults
    if args.geometry is not None:
        DETECTOR_GEOMETRY = args.geometry
        gd = _GEOMETRY_DEFAULTS[args.geometry]
        FILL_HEIGHT = gd["fill_height"]
        CELL_RADIUS = gd["cell_radius"]
        SENSOR_HEIGHT_ABOVE_FILL = gd["sensor_height_above_fill"]

    # Explicit fill_height/cell_radius override geometry defaults
    if args.fill_height is not None:
        FILL_HEIGHT = args.fill_height
    if args.cell_radius is not None:
        CELL_RADIUS = args.cell_radius
    if args.sensor_height_above_fill is not None:
        SENSOR_HEIGHT_ABOVE_FILL = args.sensor_height_above_fill

    # QP channel
    if args.qp_wall_refl is not None:
        QP_WALL_REFLECTION_PROB = args.qp_wall_refl
    if args.qp_wall_diffuse is not None:
        QP_WALL_DIFFUSE_PROB = args.qp_wall_diffuse
    if args.qp_wall_andreev is not None:
        QP_WALL_ANDREEV_PROB = args.qp_wall_andreev
    if args.qp_sensor_refl is not None:
        QP_SENSOR_REFLECTION_PROB = args.qp_sensor_refl
    if args.qp_sensor_diffuse is not None:
        QP_SENSOR_DIFFUSE_PROB = args.qp_sensor_diffuse
    if args.qp_sensor_andreev is not None:
        QP_SENSOR_ANDREEV_PROB = args.qp_sensor_andreev
    if args.qp_temperature is not None:
        QP_TEMPERATURE = args.qp_temperature
    if args.max_qp is not None:
        MAX_QP_SIMULATED = args.max_qp

    # VUV / UV channel
    if args.vuv_photon_energy is not None:
        VUV_PHOTON_ENERGY = args.vuv_photon_energy
    if args.uv_wall_refl is not None:
        UV_WALL_REFLECTION_PROB = args.uv_wall_refl
    if args.uv_wall_diffuse is not None:
        UV_WALL_DIFFUSE_PROB = args.uv_wall_diffuse
    if args.uv_sensor_refl is not None:
        UV_SENSOR_REFLECTION_PROB = args.uv_sensor_refl
    if args.uv_sensor_diffuse is not None:
        UV_SENSOR_DIFFUSE_PROB = args.uv_sensor_diffuse
    if args.uv_rayleigh_mfp is not None:
        UV_RAYLEIGH_MFP = args.uv_rayleigh_mfp

    # IR channel — ionization
    if args.ir_ion_wall_refl is not None:
        IR_ION_WALL_REFLECTION_PROB = args.ir_ion_wall_refl
    if args.ir_ion_wall_diffuse is not None:
        IR_ION_WALL_DIFFUSE_PROB = args.ir_ion_wall_diffuse
    if args.ir_ion_sensor_refl is not None:
        IR_ION_SENSOR_REFLECTION_PROB = args.ir_ion_sensor_refl
    if args.ir_ion_sensor_diffuse is not None:
        IR_ION_SENSOR_DIFFUSE_PROB = args.ir_ion_sensor_diffuse

    # IR channel — excitation
    if args.ir_exc_wall_refl is not None:
        IR_EXC_WALL_REFLECTION_PROB = args.ir_exc_wall_refl
    if args.ir_exc_wall_diffuse is not None:
        IR_EXC_WALL_DIFFUSE_PROB = args.ir_exc_wall_diffuse
    if args.ir_exc_sensor_refl is not None:
        IR_EXC_SENSOR_REFLECTION_PROB = args.ir_exc_sensor_refl
    if args.ir_exc_sensor_diffuse is not None:
        IR_EXC_SENSOR_DIFFUSE_PROB = args.ir_exc_sensor_diffuse

    # Triplet / singlet
    if args.triplet_fluorescence_yield is not None:
        TRIPLET_FLUORESCENCE_YIELD = args.triplet_fluorescence_yield
    if args.singlet_fraction is not None:
        SINGLET_FRACTION = args.singlet_fraction

    # Fano factors
    if args.fano_singlet is not None:
        FANO_SINGLET = args.fano_singlet
    if args.fano_triplet is not None:
        FANO_TRIPLET = args.fano_triplet
    if args.fano_ir is not None:
        FANO_IR = args.fano_ir

    # Simulation parameters
    if args.step_size is not None:
        STEP_SIZE = args.step_size
    if args.max_dist is not None:
        MAX_DIST = args.max_dist

    # Build vertex sampler (after all geometry overrides are applied)
    vertex_sampler = make_vertex_sampler(args)
    vtx_desc = args.vertex_dist
    if args.vertex_dist == "point":
        vx = args.vertex_x if args.vertex_x is not None else 0.0
        vy = args.vertex_y if args.vertex_y is not None else 0.0
        vz = args.vertex_z if args.vertex_z is not None else FILL_HEIGHT / 2
        vtx_desc = f"point ({vx}, {vy}, {vz}) cm"
    elif args.vertex_dist == "disk":
        vr = args.vertex_r if args.vertex_r is not None else CELL_RADIUS
        vz = args.vertex_z if args.vertex_z is not None else FILL_HEIGHT / 2
        vtx_desc = f"disk r={vr} cm, z={vz} cm"
    elif args.vertex_dist == "annulus":
        ri = args.vertex_r_inner
        ro = args.vertex_r_outer if args.vertex_r_outer is not None else CELL_RADIUS
        vz = args.vertex_z if args.vertex_z is not None else FILL_HEIGHT / 2
        vtx_desc = f"annulus r_inner={ri}, r_outer={ro} cm, z={vz} cm"

    if args.spectrum == "wimp" and args.recoil_type != "NR":
        print("Warning: WIMP spectrum forces recoil_type=NR, ignoring --recoil_type")
        args.recoil_type = "NR"

    if args.output is None:
        args.output = generate_output_name(args)
    print(f"Output file: {args.output}")

    print(f"Building detector: {DETECTOR_GEOMETRY} (fill_height={FILL_HEIGHT} cm)")
    detector = build_detector()
    nsensors = detector.get_nsensors()
    print(f"  {nsensors} sensors configured")
    print(f"  Top-sensor gap above fill: {detector.sensor_height_above_fill:g} cm")
    print(f"  Max QPs per event: {MAX_QP_SIMULATED} (downsample & weight if exceeded)")
    print(f"  Vertex distribution: {vtx_desc}")

    print(f"Generating event list (spectrum={args.spectrum})...")
    events = generate_energies(args)
    n_total = len(events)
    print(f"  {n_total} total events to simulate")

    # Warmup run for time estimate
    print("Running warmup event for time estimate...")
    t0 = time.time()
    simulate_event(detector, 1000.0, "ER", vertex_sampler=vertex_sampler)
    warmup_time = time.time() - t0
    est_minutes = warmup_time * n_total / 60
    print(f"  ~{warmup_time:.1f}s per event, estimated total: {est_minutes:.0f} minutes")

    # Allocate output arrays
    recoil_energies = np.zeros(n_total)
    recoil_types = np.zeros(n_total, dtype=int)
    n_quanta_generated = np.zeros((n_total, 4), dtype=int)
    detected_energy = np.zeros((n_total, 4))
    detected_count = np.zeros((n_total, 4))
    mean_arrival_time = np.full((n_total, 4), np.nan)
    wimp_mass_labels = np.full(n_total, np.nan)
    vertex_positions = np.zeros((n_total, 3))

    if args.per_sensor:
        sensor_det_energy = np.zeros((n_total, 4, nsensors))
        sensor_det_count = np.zeros((n_total, 4, nsensors))
        sensor_det_time = np.full((n_total, 4, nsensors), np.nan)

    # Set up HDF5 file if --save_raw
    h5_file = None
    h5_path = None
    channel_keys = ['singlet', 'triplet', 'ir', 'qp']
    if args.save_raw:
        import h5py
        h5_path = args.output.replace('.npz', '.h5')
        h5_file = h5py.File(h5_path, 'w')
        h5_file.attrs['n_events'] = n_total
        h5_file.attrs['spectrum_mode'] = args.spectrum
        h5_file.attrs['detector_geometry'] = DETECTOR_GEOMETRY
        h5_file.attrs['n_sensors'] = nsensors
        h5_events = h5_file.create_group('events')

    print("Running simulation...")
    for i, (energy, rtype, wmass) in enumerate(tqdm(events)):
        recoil_energies[i] = energy
        recoil_types[i] = 0 if rtype == "ER" else 1
        wimp_mass_labels[i] = wmass

        n_gen, det_e, det_c, m_time, s_e, s_c, s_t, raw, vtx = simulate_event(
            detector, energy, rtype, vertex_sampler=vertex_sampler,
            save_per_sensor=args.per_sensor,
            save_raw=args.save_raw)
        n_quanta_generated[i] = n_gen
        vertex_positions[i] = vtx
        detected_energy[i] = det_e
        detected_count[i] = det_c
        mean_arrival_time[i] = m_time
        if args.per_sensor:
            sensor_det_energy[i] = s_e
            sensor_det_count[i] = s_c
            sensor_det_time[i] = s_t

        if args.save_raw and raw is not None:
            evt_grp = h5_events.create_group(str(i))
            evt_grp.attrs['recoil_energy'] = energy
            evt_grp.attrs['recoil_type'] = rtype
            evt_grp.attrs['vertex_x'] = vtx[0]
            evt_grp.attrs['vertex_y'] = vtx[1]
            evt_grp.attrs['vertex_z'] = vtx[2]
            for ch, ch_key in enumerate(channel_keys):
                if raw[ch] is None:
                    continue
                sig, weight = raw[ch]
                ch_grp = evt_grp.create_group(ch_key)
                ch_grp.attrs['weight'] = weight
                for s in range(nsensors):
                    if len(sig.arrivalTimes[s]) > 0:
                        s_grp = ch_grp.create_group(str(s))
                        s_grp.create_dataset('arrival_times', data=sig.arrivalTimes[s])
                        s_grp.create_dataset('energies', data=sig.energies[s])

    if h5_file is not None:
        h5_file.close()
        print(f"Raw per-quanta data saved to {h5_path}")

    # Build save dict
    save_dict = dict(
        recoil_energies=recoil_energies,
        recoil_types=recoil_types,
        n_quanta_generated=n_quanta_generated,
        detected_energy=detected_energy,
        detected_count=detected_count,
        mean_arrival_time=mean_arrival_time,
        spectrum_mode=np.array(args.spectrum),
        detector_config=np.array(get_detector_config(detector)),
        random_seed=np.array(args.seed if args.seed is not None else -1),
        vertex_positions=vertex_positions,
        vertex_dist=np.array(args.vertex_dist),
    )

    if args.per_sensor:
        save_dict["sensor_det_energy"] = sensor_det_energy
        save_dict["sensor_det_count"] = sensor_det_count
        save_dict["sensor_det_time"] = sensor_det_time

    if args.spectrum == "wimp":
        save_dict["wimp_mass"] = np.array(args.wimp_mass)
        save_dict["wimp_mass_labels"] = wimp_mass_labels

    np.savez(args.output, **save_dict)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
