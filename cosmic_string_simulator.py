from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from zdm import loading


@dataclass
class FRBCosmicStringWakeSimulation:
    """Wake geometry and physics; angles in degrees and v_s in units of c.

    simulate() returns all sources, including those rejected by the additional
    toy selection. Scattering times are evaluated at 350 MHz. Each call starts
    a fresh random generator from its seed.

    The wake is a face-on, thin rectangular sheet. Its two in-plane dimensions
    are set at formation and subsequently expand with the Hubble flow:
        L_proper = c1*c*t_form*(1+z_form)/(1+z_wake)
        W_proper = v_s*gamma_s*c*t_form*(1+z_form)/(1+z_wake).
    The formation age includes radiation, important near z_form=3400.
    The original constant DeltaDM and scattering prescriptions are retained.
    No compensation model or inclination/path-length correction is introduced.
    Constant DeltaDM approximates all crossings as perpendicular; best for
    small angular footprints. Gmu controls the adopted column amplitude, not
    these two in-plane lengths. phi_deg rotates the sheet within the sky plane.
    """

    ra_c_deg: float = 180.0        # Right ascension of the wake centre, in degrees.
    dec_c_deg: float = -30.0       # Declination of the wake centre, in degrees.
    phi_deg: float = 25.0          # Orientation of the wake's long axis, measured from east toward north.
    c1: float = 1.0              # String length at formation in units of c*t_form.
    H0: float = 70.0             # Hubble constant, km/s/Mpc.
    omega_m: float = 0.3         # Present matter density parameter.
    omega_r: float = 9e-5        # Present radiation density parameter.
    z_wake: float = 0.5            # Wake redshift; only sources behind it receive a wake contribution.
    Gmu: float = 3e-7              # Dimensionless cosmic-string tension, Gμ/c² (written Gμ when c = 1).
    z_form: float = 3400.0         # Redshift at which the wake formed.
    v_s: float = 1 / np.sqrt(2)    # Cosmic-string speed as a fraction of the speed of light.
    f_ion: float = 1.0             # Ionized fraction of the wake gas.
    omega_b: float = 0.05          # Present-day baryon density parameter, Ω_b.
    alpha: float = 2.0             # Enhancement factor for C_N²; excess scattering scales with alpha - 1.
    L0_pc: float = 1.0             # Outer scale of electron-density turbulence, in parsecs.
    f_rms: float = 1.0             # RMS electron-density fluctuation amplitude relative to the mean.

    def wake_geometry(self):
        """Return full proper/comoving sizes and central angular half-sizes.

        Flat matter+radiation+Lambda expansion. c*t_form is evaluated in Mpc
        directly; there are no seconds/Gyr conversions in the size calculation.
        The cosmology here controls geometry only; match it to your zDM state.
        """
        values = [self.H0, self.omega_m, self.omega_r, self.c1, self.v_s, self.z_form, self.z_wake]
        if not np.all(np.isfinite(values)) or not (self.H0 > 0 and 0 < self.omega_m < 1 and 0 <= self.omega_r < 1-self.omega_m and self.c1 > 0 and 0 < self.v_s < 1 and 0 < self.z_wake < self.z_form):
            raise ValueError("Require valid flat cosmology, c1>0, 0<v_s<1 and 0<z_wake<z_form.")
        c_km_s = 299792.458
        omega_lambda = 1-self.omega_m-self.omega_r
        a_form = 1/(1+self.z_form)
        # t(a) = H0^-1 integral a da / sqrt(Omega_r+Omega_m*a+Omega_L*a^4).
        ct_form_mpc = c_km_s/self.H0 * quad(lambda a: a/np.sqrt(self.omega_r+self.omega_m*a+omega_lambda*a**4), 0, a_form, epsabs=1e-14, epsrel=1e-10)[0]
        chi_mpc = c_km_s/self.H0 * quad(lambda z: 1/np.sqrt(self.omega_r*(1+z)**4+self.omega_m*(1+z)**3+omega_lambda), 0, self.z_wake, epsabs=1e-10)[0]
        d_a_mpc = chi_mpc/(1+self.z_wake)
        gamma_s = 1/np.sqrt(1-self.v_s**2)
        length_comoving = self.c1*ct_form_mpc*(1+self.z_form)
        width_comoving = self.v_s*gamma_s*ct_form_mpc*(1+self.z_form)
        length_proper = length_comoving/(1+self.z_wake)
        width_proper = width_comoving/(1+self.z_wake)
        return dict(length_comoving_mpc=length_comoving, width_comoving_mpc=width_comoving, length_proper_mpc=length_proper, width_proper_mpc=width_proper, angular_diameter_distance_mpc=d_a_mpc, half_length_deg=np.rad2deg(np.arctan(length_proper/(2*d_a_mpc))), half_width_deg=np.rad2deg(np.arctan(width_proper/(2*d_a_mpc))))

    @property
    def half_length_deg(self):
        """Derived angular half-length; no longer an independent input."""
        return self.wake_geometry()["half_length_deg"]

    @property
    def half_width_deg(self):
        """Derived angular half-width; no longer an independent input."""
        return self.wake_geometry()["half_width_deg"]

    def _wake_basis(self):
        ra, dec, phi = np.deg2rad([self.ra_c_deg, self.dec_c_deg, self.phi_deg])
        centre = np.array([
            np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)
        ])
        east = np.array([-np.sin(ra), np.cos(ra), 0.0])
        north = np.array([
            -np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)
        ])
        along = np.cos(phi) * east + np.sin(phi) * north
        across = -np.sin(phi) * east + np.cos(phi) * north
        return centre, along, across

    def _wake_selector(self, ra_deg, dec_deg, z):
        # Project rays onto the finite plane normal to the central sightline.
        # This is a physical rectangle, rather than an arbitrary spherical patch.
        ra, dec, z = np.broadcast_arrays(np.deg2rad(ra_deg), np.deg2rad(dec_deg), np.asarray(z))
        vectors = np.stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)), axis=-1)
        centre, along, across = self._wake_basis()
        forward = vectors @ centre
        parallel = np.rad2deg(np.arctan2(vectors @ along, forward))
        perpendicular = np.rad2deg(np.arctan2(vectors @ across, forward))
        geometry = self.wake_geometry()
        inside = (
            (forward > 0)
            & (np.abs(parallel) <= geometry["half_length_deg"])
            & (np.abs(perpendicular) <= geometry["half_width_deg"])
        )
        # Distance to the off-axis intersection is chi_wake / cos(angle).
        # Include sources only if their ray actually reaches the sheet.
        # Tabulate source distances only when at least one ray hits the footprint.
        if inside.any():
            from scipy.integrate import cumulative_trapezoid
            z_max = max(self.z_wake, float(np.max(z[inside])))
            z_grid = np.linspace(0, z_max, 8193)
            e_grid = np.sqrt(self.omega_r*(1+z_grid)**4+self.omega_m*(1+z_grid)**3+1-self.omega_m-self.omega_r)
            chi_grid = 299792.458/self.H0*cumulative_trapezoid(1/e_grid, z_grid, initial=0)
            chi_source = np.interp(z, z_grid, chi_grid)
            chi_wake = geometry["angular_diameter_distance_mpc"]*(1+self.z_wake)
            inside = inside & (chi_source*forward > chi_wake)
        return inside, parallel, perpendicular

    def delta_dm_wake(self):
        """Return the wake DM excess in pc cm^-3."""
        gamma_s = 1 / np.sqrt(1 - self.v_s**2)
        return (
            0.31 * self.f_ion * self.v_s * gamma_s
            * (self.omega_b / 0.05) * (self.Gmu / 3e-7)
            * np.sqrt((1 + self.z_form) / 1e3)
        )

    def delta_sm_wake(self):
        """Eq. 74: excess effective SM in m^(-17/3); alpha enhances C_N^2."""
        gamma_s = 1 / np.sqrt(1 - self.v_s**2)
        return (
            5.4e9 * (self.f_ion * self.f_rms)**2 * self.v_s * gamma_s
            * (self.alpha - 1) * (self.omega_b / 0.05)**2
            * self.L0_pc**(-2 / 3) * (self.Gmu / 3e-7)
            * np.sqrt((1 + self.z_form) / 1e3) * (1 + self.z_wake)**2
        )

    @staticmethod
    def _sample_sky(rng, n, dec_min_deg, dec_max_deg):
        ra = rng.uniform(0.0, 360.0, n)
        sin_dec = rng.uniform(
            np.sin(np.deg2rad(dec_min_deg)), np.sin(np.deg2rad(dec_max_deg)), n
        )
        return ra, np.rad2deg(np.arcsin(sin_dec))

    @staticmethod
    def _sample_grid_axis(rng, centres, indices):
        # Jitter within cell edges, including for a nonuniform grid.
        centres = np.asarray(centres)
        if len(centres) == 1:
            return centres[indices].copy()
        edges = np.concatenate((
            [max(0, centres[0] - (centres[1] - centres[0]) / 2)],
            (centres[:-1] + centres[1:]) / 2,
            [centres[-1] + (centres[-1] - centres[-2]) / 2],
        ))
        return rng.uniform(edges[indices], edges[indices + 1])

    def simulate(self, n_sources=100_000, survey_name="SKA_mid", *, seed=42, dec_min_deg=-90.0, dec_max_deg=50.0, verbose=True):
        """Sample a survey and inject this wake; return a pandas DataFrame.

        n_sources is the baseline count before additional wake selection.
        Use seed=None for a fresh realization, or an integer for reproducibility.
        The returned detected column identifies the retained sources.
        """
        if not isinstance(n_sources, (int, np.integer)) or n_sources < 1:
            raise ValueError("n_sources must be an integer of at least 1.")
        
        rng = np.random.default_rng(seed)
        state = loading.set_state(alpha_method=1)
        _, grids = loading.surveys_and_grids(
            survey_names=[survey_name], init_state=state, repeaters=False, sdir=Path(loading.__file__).resolve().parent / "data" / "Surveys"
        )
        grid = grids[0]
        rates = np.nan_to_num(
            np.array(grid.rates, dtype=float), nan=0, posinf=0, neginf=0
        )
        rates = np.clip(rates, 0, None)
        if rates.sum() <= 0:
            raise RuntimeError("Rate surface is empty; cannot sample.")
        if rates.shape != (len(grid.zvals), len(grid.dmvals)):
            raise ValueError("Expected grid.rates axes ordered as (redshift, DM).")
        index = rng.choice(rates.size, n_sources, p=(rates / rates.sum()).ravel())
        iz, idm = np.unravel_index(index, rates.shape)
        z = self._sample_grid_axis(rng, grid.zvals, iz)
        dm_bg = self._sample_grid_axis(rng, grid.dmvals, idm)
        ra, dec = self._sample_sky(rng, n_sources, dec_min_deg, dec_max_deg)

        frequency_mhz = 350.0
        tau_min_ms = 64.0 / 1000.0  # 64 microseconds = 0.064 milliseconds.
        tau_max_ms = 100.0
        tau_bg = 10.0**rng.uniform(
            np.log10(tau_min_ms), np.log10(tau_max_ms), n_sources
        )
        # Assumed normalization: 1 ms at 600 MHz for SM_REF, scaled to 350 MHz.
        # This assumes common effective propagation geometry and is not
        # determined by Eqs. 74 and 80 alone.
        sm_ref = 1e15  # m^(-17/3).
        tau_ref_600_ms = 1.0
        tau_ref_ms = tau_ref_600_ms * (frequency_mhz / 600.0)**(-22.0 / 5.0)
        in_wake, parallel, perpendicular = self._wake_selector(ra, dec, z)
        dm_wake = self.delta_dm_wake()
        dm_total = dm_bg + dm_wake * in_wake
        sm_bg = sm_ref * (tau_bg / tau_ref_ms)**(5.0 / 6.0)
        # Add the wake excess linearly in effective scattering measure.
        sm_added = np.zeros(n_sources)
        sm_added[in_wake] = self.delta_sm_wake()
        sm_total = sm_bg + sm_added
        tau_total = tau_bg.copy()
        tau_total[in_wake] = tau_ref_ms * (sm_total[in_wake] / sm_ref)**(6.0 / 5.0)
        delta_tau = tau_total - tau_bg

        # zdm supplies the baseline survey-selected population. This additional
        # loss from wake broadening at 350 MHz is a toy S/N retention rule,
        # not an SKA completeness model or new frequency/fluence selection.
        intrinsic_width_ms = 1.0
        width_before = np.sqrt(intrinsic_width_ms**2 + tau_bg**2)
        width_after = np.sqrt(intrinsic_width_ms**2 + tau_total**2)
        p_detect = np.clip(np.sqrt(width_before / width_after), 0, 1)
        detected = rng.random(n_sources) < p_detect

        geometry = self.wake_geometry()
        if verbose:
            print(f"Wake full physical size: {geometry['length_proper_mpc']:.3f} x {geometry['width_proper_mpc']:.3f} Mpc at z={self.z_wake:g}")
            print(f"Wake full angular size: {2*geometry['half_length_deg']:.4f} x {2*geometry['half_width_deg']:.4f} deg")
            print(f"Baseline survey-selected FRBs: {n_sources:,}")
            print(f"Retained after additional wake selection: {detected.sum():,}")
            print(
                "Wake intersections before/after selection: "
                f"{in_wake.sum():,} / {(detected & in_wake).sum():,}"
            )
            print(f"Expected additional losses from wake: {np.sum(1-p_detect):.6g}")
            print(
                f"Background tau: log-uniform [{tau_min_ms:g}, {tau_max_ms:g}] "
                f"ms at {frequency_mhz:g} MHz"
            )
            print(f"Injected DeltaDM: {dm_wake:.6g} pc cm^-3")
            if in_wake.any():
                low, med, high = np.percentile(delta_tau[in_wake], [0, 50, 100])
                print(
                    f"DeltaTau at {frequency_mhz:g} MHz, min/median/max: "
                    f"{low:.3e} / {med:.3e} / {high:.3e} ms"
                )

        # Preserve all original CSV columns, including rejected FRBs and metadata.
        catalog = dict(
            ra_deg=ra, dec_deg=dec, z=z, dm_bg=dm_bg, dm_total=dm_total,
            tau_bg_350_ms=tau_bg, delta_tau_wake_350_ms=delta_tau,
            tau_total_350_ms=tau_total, sm_bg=sm_bg, sm_wake=sm_added,
            sm_total=sm_total, frequency_mhz=frequency_mhz,
            in_wake=in_wake.astype(int), detected=detected.astype(int),
            p_detect=p_detect, r_parallel_deg=parallel, r_perp_deg=perpendicular,
            survey_name=survey_name, seed=seed, n_samples=n_sources,
            dec_min_deg=dec_min_deg, dec_max_deg=dec_max_deg,
            delta_dm_wake=dm_wake, SM_REF=sm_ref, TAU_REF_600_MS=tau_ref_600_ms,
            tau_ref_ms=tau_ref_ms, tau_min_ms=tau_min_ms, tau_max_ms=tau_max_ms,
            intrinsic_width_ms=intrinsic_width_ms,
        )
        geometry_keys = (
            "ra_c_deg", "dec_c_deg", "phi_deg", "half_width_deg",
            "half_length_deg", "z_wake",
        )
        catalog.update({f"wake_{key}": getattr(self, key) for key in geometry_keys})
        catalog.update({f"wake_{key}": value for key, value in geometry.items()})
        catalog.update({key: getattr(self, key) for key in ("c1", "H0", "omega_m", "omega_r")})
        catalog.update({key: getattr(self, key) for key in (
            "Gmu", "z_form", "v_s", "f_ion", "omega_b", "alpha", "L0_pc", "f_rms"
        )})
        return pd.DataFrame(catalog)


if __name__ == "__main__":
    wake = FRBCosmicStringWakeSimulation(Gmu=3e-5, z_wake=0.5)
    catalog = wake.simulate(n_sources=100_000, survey_name="SKA_mid", seed=42)
    csv_path = Path("simulations/cosmic_string_results.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(csv_path, index=False)
    print(f"Saved {len(catalog):,} FRBs to {csv_path.resolve()}")
