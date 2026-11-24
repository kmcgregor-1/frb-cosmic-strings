"""Simulate, bin, search, summarize, and plot a cosmic-string wake population.

The search uses only observed positions, redshifts, DM and scattering. Wake
truth enters the summary/plots after testing. Permutation control assumes
exchangeability within redshift strata; joint and DM-only searches are separate.
Settings are in the main block. No UUIDs, argparse, or input-validation checks.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from cosmic_string_simulator import FRBCosmicStringWakeSimulation

from types import SimpleNamespace


def make_run_name(wake, n_sources, survey_name, simulation_seed):
    """Build a deterministic name from the physical parameters and sampling settings."""
    name_parameters = dict(z=wake.z_wake, Gmu=wake.Gmu, ra=wake.ra_c_deg, dec=wake.dec_c_deg, phi=wake.phi_deg, hw=wake.half_width_deg, hl=wake.half_length_deg, zf=wake.z_form, vs=wake.v_s, fi=wake.f_ion, ob=wake.omega_b, a=wake.alpha, L=wake.L0_pc, fr=wake.f_rms)
    run_name = "wake_" + "_".join(f"{key}{value}" for key, value in name_parameters.items()) + f"_n{n_sources}_seed{simulation_seed}_{survey_name}"
    return run_name


def simulate_population(wake, n_sources, survey_name, simulation_seed, csv_path, detected_only):
    """Save every simulated source, then return the population used for the search."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    catalog = wake.simulate(n_sources, survey_name, seed=simulation_seed)
    catalog.to_csv(csv_path, index=False)  # Full sample; identical run settings overwrite the same file.
    print(f"Saved fresh simulation to {csv_path}")
    # BLIND SEARCH: no wake geometry, in_wake labels, dm_bg, or injected excesses below.
    if detected_only:
        catalog = catalog.loc[catalog["detected"] == 1].copy()
    catalog = catalog.reset_index(drop=True)
    return catalog


def bin_population(catalog, n_ra, n_sindec, n_z):
    """Assign equal-area sky cells and equal-count coarse redshift bins."""
    ra = catalog["ra_deg"].to_numpy() % 360
    sindec = np.sin(np.deg2rad(catalog["dec_deg"].to_numpy()))
    z = catalog["z"].to_numpy()
    ra_edges = np.linspace(0, 360, n_ra + 1)
    sindec_edges = np.linspace(-1, 1, n_sindec + 1)
    z_edges = np.unique(np.quantile(z, np.linspace(0, 1, n_z + 1)))
    n_z = len(z_edges) - 1
    ira = np.clip(np.searchsorted(ra_edges, ra, side="right") - 1, 0, n_ra - 1)
    idec = np.clip(np.searchsorted(sindec_edges, sindec, side="right") - 1, 0, n_sindec - 1)
    iz = np.clip(np.searchsorted(z_edges, z, side="right") - 1, 0, n_z - 1)
    cell = (iz * n_sindec + idec) * n_ra + ira
    n_cells = n_z * n_sindec * n_ra
    counts = np.bincount(cell, minlength=n_cells)
    return SimpleNamespace(z=z, n_ra=n_ra, n_sindec=n_sindec, n_z=n_z, ra_edges=ra_edges, sindec_edges=sindec_edges, z_edges=z_edges, iz=iz, cell=cell, n_cells=n_cells, counts=counts)


def prepare_rank_statistics(catalog, grid, strata_per_z, min_count):
    """Centre DM/scattering ranks within narrow redshift strata and calculate null scales."""
    z, iz, cell, n_cells, n_z, counts = grid.z, grid.iz, grid.cell, grid.n_cells, grid.n_z, grid.counts
    values = np.column_stack((catalog["dm_total"], np.log10(catalog["tau_total_350_ms"])))
    residuals = np.zeros_like(values)
    variance = np.zeros((n_cells, 2))
    strata = []

    # Define strata using redshift alone, before looking at DM or scattering.
    for k in range(n_z):
        indices = np.flatnonzero(iz == k)
        edges = np.unique(np.quantile(z[indices], np.linspace(0, 1, strata_per_z + 1)))
        labels = np.searchsorted(edges[1:-1], z[indices], side="right")
        for label in np.unique(labels):
            idx = indices[labels == label]
            strata.append(idx)
            ranks = pd.DataFrame(values[idx]).rank(method="average", pct=True).to_numpy()
            residuals[idx] = ranks - ranks.mean(axis=0)
            nh = np.bincount(cell[idx], minlength=n_cells)
            # Exact variance of a sum sampled without replacement in this stratum.
            variance += (nh * (len(idx) - nh) / (len(idx) - 1))[:, None] * residuals[idx].var(axis=0)
    # Minimum counts and nonzero variance define the statistical test, not input validation.
    eligible = (counts >= min_count) & (variance > 0).all(axis=1)
    scale = np.sqrt(np.where(variance > 0, variance, 1))
    return residuals, scale, strata, eligible


def cell_scores(residuals, cell, n_cells, scale):
    """Standardize each cell sum using its stratified permutation-null standard deviation."""
    return np.column_stack([np.bincount(cell, weights=residuals[:, j], minlength=n_cells) for j in range(2)]) / scale


def permutation_search(grid, residuals, scale, strata, eligible, n_permutations, alpha, seed):
    """Shuffle paired ranks and correct for searching all cells; also test DM alone."""
    rng = np.random.default_rng(seed)
    cell, n_cells = grid.cell, grid.n_cells
    observed = cell_scores(residuals, cell, n_cells, scale)
    null_max = np.empty(n_permutations)
    null_max_dm = np.empty(n_permutations)

    for b in range(n_permutations):
        shuffled = residuals.copy()
        for idx in strata:
            shuffled[idx] = residuals[rng.permutation(idx)]  # Keep each DM/scattering pair together.
        scores = cell_scores(shuffled, cell, n_cells, scale)
        null_max[b] = scores[eligible].max()  # Maximum across all cells AND both observables.
        null_max_dm[b] = scores[eligible, 0].max()  # Separate DM-only correction across sky/redshift cells.
        if (b + 1) % 500 == 0:
            print(f"Permutations: {b + 1}/{n_permutations}")

    p_adjusted = np.full((n_cells, 2), np.nan)
    p_dm_only = np.full(n_cells, np.nan)
    for c in np.flatnonzero(eligible):
        p_adjusted[c] = (1 + (null_max[:, None] >= observed[c]).sum(axis=0)) / (n_permutations + 1)
        p_dm_only[c] = (1 + (null_max_dm >= observed[c, 0]).sum()) / (n_permutations + 1)
    candidate = eligible & (p_adjusted <= alpha).all(axis=1) & (observed > 0).all(axis=1)
    dm_candidate = eligible & (p_dm_only <= alpha) & (observed[:, 0] > 0)
    return SimpleNamespace(observed=observed, eligible=eligible, p_adjusted=p_adjusted, p_dm_only=p_dm_only, candidate=candidate, dm_candidate=dm_candidate, null_max=null_max, null_max_dm=null_max_dm)


def summarize_cells(catalog, grid, result):
    """Tabulate cell statistics and add ground-truth occupancy only after the search."""
    n_ra, n_sindec, n_z, n_cells = grid.n_ra, grid.n_sindec, grid.n_z, grid.n_cells
    ra_edges, sindec_edges, z_edges = grid.ra_edges, grid.sindec_edges, grid.z_edges
    cell, counts = grid.cell, grid.counts
    observed, eligible, p_adjusted, p_dm_only = result.observed, result.eligible, result.p_adjusted, result.p_dm_only
    candidate, dm_candidate = result.candidate, result.dm_candidate
    ids = np.arange(n_cells)
    kz, kd, kr = ids // (n_sindec * n_ra), (ids // n_ra) % n_sindec, ids % n_ra
    dec_edges = np.rad2deg(np.arcsin(sindec_edges))
    summary = pd.DataFrame(dict(cell=ids, ra_min_deg=ra_edges[kr], ra_max_deg=ra_edges[kr + 1], dec_min_deg=dec_edges[kd], dec_max_deg=dec_edges[kd + 1], z_min=z_edges[kz], z_max=z_edges[kz + 1], n=counts, tested=eligible, score_dm=observed[:, 0], score_logtau=observed[:, 1], p_dm_fwer=p_adjusted[:, 0], p_logtau_fwer=p_adjusted[:, 1], candidate=candidate))
    summary["p_dm_only_fwer"] = p_dm_only
    summary["dm_only_candidate"] = dm_candidate
    for column in ["z", "dm_total", "tau_total_350_ms"]:
        stats = catalog.groupby(cell)[column].agg(["mean", "median", "std"])
        for stat in stats:
            summary[f"{column}_{stat}"] = stats[stat].reindex(ids).to_numpy()
    # Search is complete. Ground truth is used only for evaluation and visualization.
    truth = catalog["in_wake"].to_numpy(dtype=bool)
    summary["true_wake_sources"] = np.bincount(cell, weights=truth.astype(int), minlength=n_cells).astype(int)
    summary["true_wake_fraction"] = np.divide(summary["true_wake_sources"], counts, out=np.full(n_cells, np.nan), where=counts > 0)
    return summary


def save_results(summary, grid, result, wake, csv_path, output_dir, settings):
    """Save statistics, candidate lists, permutation maxima, and reproducible settings."""
    candidate, dm_candidate = result.candidate, result.dm_candidate
    null_max, null_max_dm = result.null_max, result.null_max_dm
    summary.to_csv(output_dir / "all_cells.csv", index=False)
    summary.loc[candidate].to_csv(output_dir / "candidate_cells.csv", index=False)
    summary.loc[dm_candidate].to_csv(output_dir / "dm_only_candidate_cells.csv", index=False)
    pd.DataFrame({"null_max_score": null_max, "null_max_dm_score": null_max_dm}).to_csv(output_dir / "permutation_maxima.csv", index=False)
    config = dict(settings, source=str(csv_path), wake_parameters=vars(wake), ra_edges=grid.ra_edges.tolist(), sindec_edges=grid.sindec_edges.tolist(), z_edges=grid.z_edges.tolist())
    config["correction"] = "max statistic across all eligible cells and both observables"
    config["dm_only_correction"] = "max DM statistic across all eligible sky/redshift cells; no scattering statistic"
    (output_dir / "scan_settings.json").write_text(json.dumps(config, indent=2) + "\n")


def wake_boundary(wake):
    """Return the exact spherical wake outline, breaking lines at the RA wrap."""
    # Exact spherical boundary: rotated longitude = +/- half-length, latitude = +/- half-width.
    rc, dc, phi = np.deg2rad([wake.ra_c_deg, wake.dec_c_deg, wake.phi_deg])
    centre = np.array([np.cos(dc) * np.cos(rc), np.cos(dc) * np.sin(rc), np.sin(dc)])
    east = np.array([-np.sin(rc), np.cos(rc), 0.0])
    north = np.array([-np.sin(dc) * np.cos(rc), -np.sin(dc) * np.sin(rc), np.cos(dc)])
    along, across = np.cos(phi) * east + np.sin(phi) * north, -np.sin(phi) * east + np.cos(phi) * north
    length, width = np.deg2rad([wake.half_length_deg, wake.half_width_deg])
    u = np.concatenate([np.linspace(-length, length, 200), np.full(200, length), np.linspace(length, -length, 200), np.full(200, -length)])
    v = np.concatenate([np.full(200, -width), np.linspace(-width, width, 200), np.full(200, width), np.linspace(width, -width, 200)])
    boundary = (np.cos(v) * np.cos(u))[:, None] * centre + (np.cos(v) * np.sin(u))[:, None] * along + np.sin(v)[:, None] * across
    truth_ra = np.rad2deg(np.arctan2(boundary[:, 1], boundary[:, 0])) % 360
    truth_sindec = boundary[:, 2]
    seams = np.flatnonzero(np.abs(np.diff(truth_ra)) > 180) + 1
    truth_ra, truth_sindec = np.insert(truth_ra, seams, np.nan), np.insert(truth_sindec, seams, np.nan)
    return truth_ra, truth_sindec


def plot_results(summary, grid, result, wake, n_sources, alpha, output_dir):
    """Plot counts, DM, scattering, joint significance, and DM-only p-values with truth."""
    n_ra, n_sindec, n_z, n_cells = grid.n_ra, grid.n_sindec, grid.n_z, grid.n_cells
    ra_edges, sindec_edges, z_edges = grid.ra_edges, grid.sindec_edges, grid.z_edges
    cell, counts = grid.cell, grid.counts
    observed, eligible, p_adjusted, p_dm_only = result.observed, result.eligible, result.p_adjusted, result.p_dm_only
    candidate, dm_candidate = result.candidate, result.dm_candidate
    ids = np.arange(n_cells)
    kz, kd, kr = ids // (n_sindec * n_ra), (ids // n_ra) % n_sindec, ids % n_ra
    truth_ra, truth_sindec = wake_boundary(wake)
    fields = ["n", "dm_total_mean", "tau_total_350_ms_mean"]
    maps = [summary[field].to_numpy(dtype=float) for field in fields]
    maps.append(np.max(p_adjusted, axis=1)) # Both observables must pass.
    maps.append(p_dm_only)  # Direct DM-only p-value: smaller means stronger evidence.
    titles = ["Source count", "Mean DM [pc cm^-3]", "Mean scattering at 350 MHz [ms]", "DM + scattering: max corrected p", "DM-only scan-corrected p"]
    fig, axes = plt.subplots(n_z, 5, figsize=(22, 3.3 * n_z), squeeze=False, constrained_layout=True)
    for k in range(n_z):
        status = "foreground: no wake effect" if z_edges[k + 1] <= wake.z_wake else "partly behind wake" if z_edges[k] < wake.z_wake else "behind wake"
        truth_color = "0.6" if z_edges[k + 1] <= wake.z_wake else "cyan"
        truth_style = ":" if z_edges[k] < wake.z_wake < z_edges[k + 1] else "--"
        for j, data in enumerate(maps):
            plotted = np.where(eligible, data, np.nan) if j else np.where(counts > 0, data, np.nan)
            sky = plotted.reshape(n_z, n_sindec, n_ra)[k]
            vmax = 1 if j in (3, 4) else None
            mesh = axes[k, j].pcolormesh(ra_edges, sindec_edges, sky, shading="flat", cmap="viridis_r" if j in (3, 4) else "viridis", vmin=0 if j in (3, 4) else None,vmax=vmax)
            fig.colorbar(mesh, ax=axes[k, j], shrink=0.8)
            axes[k, j].set(title=f"{titles[j]}\nz = {z_edges[k]:.3g}–{z_edges[k + 1]:.3g}; {status}", xlabel="RA [deg]", ylabel="sin(dec)")
            axes[k, j].plot(truth_ra, truth_sindec, color=truth_color, linestyle=truth_style, linewidth=2)
            outlined = dm_candidate if j == 4 else candidate
            for c in np.flatnonzero(outlined & (kz == k)):
                axes[k, j].add_patch(Rectangle((ra_edges[kr[c]], sindec_edges[kd[c]]), ra_edges[kr[c] + 1] - ra_edges[kr[c]], sindec_edges[kd[c] + 1] - sindec_edges[kd[c]], fill=False, edgecolor="darkorange" if j == 4 else "red", linewidth=2))
    fig.suptitle(f"Blind search: Gmu={wake.Gmu:g}, z_wake={wake.z_wake:g}, N={n_sources:,}\nCyan: true wake footprint (dotted if slice straddles wake); grey: foreground projection; red: joint candidates; orange in DM-only column: DM corrected p ≤ {alpha}", fontsize=12)
    fig.savefig(output_dir / "blind_scan.png", dpi=180)
    fig.savefig(output_dir / "blind_scan.pdf")
    return fig


if __name__ == "__main__":
    simulation_dir = Path("/Users/kmcgregor/Desktop/Projects/cosmic strings/numerical/simulations")
    n_sources, survey_name, simulation_seed = 1_000_000, "SKA_mid", 42
    wake = FRBCosmicStringWakeSimulation(Gmu=3e-5, z_wake=0.5, ra_c_deg=180.0, dec_c_deg=-30.0, phi_deg=25.0, half_width_deg=8.0, half_length_deg=45.0)
    n_ra, n_sindec, n_z = 20, 20, 5
    strata_per_z, min_count = 10, 20
    n_permutations, alpha, seed = 1999, 0.05, 12345
    detected_only = True
    run_name = make_run_name(wake, n_sources, survey_name, simulation_seed)
    csv_path = simulation_dir / f"{run_name}.csv"
    output_dir = simulation_dir / "plots" / f"blind_scan_{run_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(n_sources=n_sources, survey_name=survey_name, simulation_seed=simulation_seed, n_ra=n_ra, n_sindec=n_sindec, n_z=n_z, strata_per_z=strata_per_z, min_count=min_count, n_permutations=n_permutations, alpha=alpha, seed=seed, detected_only=detected_only)

    catalog = simulate_population(wake, n_sources, survey_name, simulation_seed, csv_path, detected_only)
    grid = bin_population(catalog, n_ra, n_sindec, n_z)
    residuals, scale, strata, eligible = prepare_rank_statistics(catalog, grid, strata_per_z, min_count)
    result = permutation_search(grid, residuals, scale, strata, eligible, n_permutations, alpha, seed)
    summary = summarize_cells(catalog, grid, result)
    save_results(summary, grid, result, wake, csv_path, output_dir, settings)
    plot_results(summary, grid, result, wake, n_sources, alpha, output_dir)
    print(f"Tested {eligible.sum()} cells; joint candidates: {result.candidate.sum()}; DM-only candidates: {result.dm_candidate.sum()} at alpha={alpha}.")
    print(f"Saved maps, cell statistics, permutation maxima and settings to {output_dir}")
    plt.show()
