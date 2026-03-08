import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D
from datetime import date, timedelta
import time
import os
import pickle
import openmc
from multiprocessing import Pool

import moc_classes

# Global variables
EPS = 1e-10
GLOBAL_GEOMETRY = None
GLOBAL_XS = None

################################################################################################################################
def _trace_ray_wrapper(args):
    ray0, dead_zone, s_max, N_seg = args
    return trace_ray(GLOBAL_GEOMETRY, GLOBAL_XS, ray0, dead_zone, s_max, N_seg, 0, 0)

################################################################################################################################
def init_worker(geom, XS):
    global GLOBAL_GEOMETRY, GLOBAL_XS
    GLOBAL_GEOMETRY = geom
    GLOBAL_XS = XS

################################################################################################################################
def get_XS(N_groups=1, directory="."):
    """
    Load MGXS from OpenMC and fill a compact CrossSections object.
    """
    
    # Load the MGXS library from file
    mgxs_lib = openmc.mgxs.Library.load_from_file(filename=f"mgxs_{N_groups}g", directory=directory)
    groups = mgxs_lib.energy_groups.group_edges

    # Extract domains (fuel, mod, guide)
    fuel = mgxs_lib.domains[0]
    moderator = mgxs_lib.domains[1]
    # guide = mgxs_lib.domains[2]
    assert fuel.name == 'fuel'
    assert moderator.name == 'moderator'
    # assert guide.name == 'guide'
    materials = [fuel.name, moderator.name] #, guide.name]

    XS = moc_classes.CrossSections(materials=materials, ngroups=N_groups)

    for m in materials:
        dom = next(d for d in mgxs_lib.domains if d.name == m)
        im = XS.mat_to_idx[m]

        XS.sigt[im] = mgxs_lib.get_mgxs(dom, 'total').get_xs(nuclides='sum', xs_type='macro')
        XS.siga[im] = mgxs_lib.get_mgxs(dom, 'absorption').get_xs(nuclides='sum', xs_type='macro')
        XS.sigf[im] = mgxs_lib.get_mgxs(dom, 'nu-fission').get_xs(nuclides='sum', xs_type='macro')
        XS.chi[im]  = mgxs_lib.get_mgxs(dom, 'chi').get_xs(nuclides='sum', xs_type='macro')
        XS.sigs[im] = mgxs_lib.get_mgxs(dom, 'scatter matrix').get_xs(nuclides='sum', xs_type='macro')

    return XS, groups

################################################################################################################################
def create_moc_settings(N_rays=1000, s_max=300, dead_zone=50, N_seg=int(1e10), N_iter=10, N_proc=1, mode='serial', k_estimator='fission'):
    
    settings = {
        "N_rays": N_rays,           # number of rays to sample
        "s_max": s_max,             # maximum total length of a ray
        "dead_zone": dead_zone,     # ignore contributions within this distance
        "N_seg": N_seg,             # maximum number of segments per ray
        "N_iter": N_iter,           # number of outer iterations
        "N_proc": N_proc,           # number of cpu/threads
        "mode": mode,                # serial vs parallel
        "k_estimator": k_estimator  # fission-ratio vs n-balance
    }
    
    return settings

################################################################################################################################
def elapsed_time(tstart, tstop):

    elapsed = timedelta(seconds=int(tstop - tstart))
    days = elapsed.days
    hours, minutes, seconds = elapsed.seconds // 3600, (elapsed.seconds // 60) % 60, elapsed.seconds % 60

    if days > 0:
        return f"{days}d{hours}h{minutes}m{seconds}s"
    elif hours > 0:
        return f"{hours}h{minutes}m{seconds}s"
    elif minutes > 0:
        return f"{minutes}m{seconds}s"
    else:
        return f"{seconds}s"

################################################################################################################################
def reflect_direction(mu_x, mu_y, mu_z, surf, x_hit, y_hit, z_hit):

    if isinstance(surf, moc_classes.XPlane):
        return -mu_x, mu_y, mu_z

    if isinstance(surf, moc_classes.YPlane):
        return mu_x, -mu_y, mu_z
    
    if isinstance(surf, moc_classes.ZPlane):
        return mu_x, mu_y, -mu_z

    if isinstance(surf, moc_classes.ZCylinder):
        nx = (x_hit - surf.xc)/surf.R
        ny = (y_hit - surf.yc)/surf.R
        dot = mu_x*nx + mu_y*ny
        mu_x_new = mu_x - 2*dot*nx
        mu_y_new = mu_y - 2*dot*ny
        return mu_x_new, mu_y_new, mu_z

    return mu_x, mu_y, mu_z

################################################################################################################################
def trace_ray(geom, XS, ray, dead_zone, s_max, N_seg=1_000_000, verbose=0, rj_verb=0):
    """
    Trace a single ray through the geometry with reflective boundaries and tallying.

    Parameters
    * s_geom : geometric distance to next surface
    * s_next : adjusted distance to next collision (considering s_max)
    * s_tally : adjusted distance for tallying (considering dead_zone)
    """

    # print(f"Worker PID {os.getpid()} running on ray")

    # Initial ray state
    x, y, z = ray.x0, ray.y0, ray.z0
    mu_x, mu_y, mu_z = ray.direction
    
    # Initial angular flux
    N_groups = XS.ngroups
    flux_angular = np.ones(N_groups)

    TC = np.zeros((geom.nregions))
    TL = np.zeros((geom.nregions))
    DP = np.zeros((geom.nregions, N_groups))

    # Total length traced
    s_tot = 0.0

    # For optional plotting/debug
    ray_x = [x]
    ray_y = [y]
    ray_z = [z]

    # Locate starting region
    region = geom.locate_region(x, y, z)
    if region is None:
        print("Ray started outside geometry!")
        return ray_x, ray_y, ray_z, s_tot, TC, TL, DP

    # --------------- MAIN LOOP ----------------
    for rj in range(1, N_seg + 1):

        # =========================================================
        # 1. Step to next surface
        # =========================================================
        next_region, x_new, y_new, z_new, surf, s_geom = geom.step(region, x, y, z, mu_x, mu_y, mu_z)

        # rgn = geom.locate_region(x+mu_x*EPS, y+mu_y*EPS, z*+mu_z*EPS)
        # if rgn is not None:
        #     # print(f"CURRENT REGION IS {rgn.id}")
        #     if region.id != rgn.id:
        #         print(f"DIFFERENT REGION ID: {region.id} vs {rgn.id}")
        #         break
        if verbose > 0 and rj >= rj_verb:
            print(f"{rj}/{N_seg}: region {region.id} from ({x:.2f},{y:.2f},{z:.2f}) "
            # print(f"{rj}/{N_seg}: region {region.id} from ({x},{y},{z}) mu=({mu_x, mu_y, mu_z}) "
                  f"to ({x_new:.2f},{y_new:.2f},{z_new:.2f}) hit {surf} '{surf.boundary}' s_geom={s_geom:.4f}")
            if next_region is not None:
                print(f"    Next region: {next_region.material} (ID = {next_region.id})")

        # If no intersection, break
        if s_geom == math.inf or s_geom <= 0.0:
            break

        # =========================================================
        # 2. Adjust for max length and dead zone
        # =========================================================
        if s_tot + s_geom > s_max:
            s_next = s_max - s_tot
            ray_end_reached = True
        else:
            s_next = s_geom
            ray_end_reached = False

        if s_tot + s_next <= dead_zone:
            # completely in dead zone -> no tally
            s_tally = 0.0
        elif s_tot >= dead_zone:
            # completely beyond dead zone -> full tally
            s_tally = s_next
        else:
            # crosses dead zone boundary -> partial tally
            s_tally = s_next - (dead_zone - s_tot)
        
        # =========================================================
        # 3. Advance to next position and test
        # =========================================================
        x += mu_x * (s_next)
        y += mu_y * (s_next)
        z += mu_z * (s_next)

        if not (geom.xmin - EPS <= x <= geom.xmax + EPS and
                geom.ymin - EPS <= y <= geom.ymax + EPS and
                geom.zmin - EPS <= z <= geom.zmax + EPS):
            # Ray escaped
            # print(f"Ray escaped at rj={rj} (x={x}, y={y}, z={z})")
            break

        s_tot += s_next
        
        # Save segment for optional plotting
        ray_x.append(x)
        ray_y.append(y)
        ray_z.append(z)

        # =========================================================
        # 4. Physics (transport sweep)
        # =========================================================
        for g in range(N_groups):

            Q_g = region.source[g]
            mat = region.material
            XS_t = XS[mat].sigt[g]
            # print("region.material = ",region.material)
            
            # Angular flux attenuation
            dpsi_full = (flux_angular[g] - Q_g/XS_t) * (1 - np.exp(-XS_t*s_next))
            dpsi_partial = (flux_angular[g] - Q_g/XS_t) * (1 - np.exp(-XS_t*s_tally))
            flux_angular[g] -= dpsi_full
            
            # =========================================================
            # 5. Tally flux and tracklength
            # =========================================================
            if s_tally > 0.0:
                TC[region.id-1] += 1/N_groups
                TL[region.id-1] += s_tally
                DP[region.id-1, g] += dpsi_partial
                # print(f"Region ID = {region.id} (s = {s_tally:.4f} cm)")
                # region.track_count += 1/N_groups
                # region.track_length += s_tally
                # region.delta_psi[g] += dpsi_partial
                # region.total_flux += 1/N_groups

        if ray_end_reached:
            break
        
        # =========================================================
        # 6. Handle surface crossing
        # =========================================================
        if next_region is not None:
            region = next_region
            continue
        
        if surf.boundary == 'reflective':
            mu_x, mu_y, mu_z = reflect_direction(mu_x, mu_y, mu_z, surf, x, y, z)
            continue
        elif surf.boundary == 'vacuum':
            break
        else:
            print(f"WARNING: unknown boundary '{surf.boundary}' treated as vacuum.")
            print(f"Next region = ", next_region)
            break

    # End of ray
    return ray_x, ray_y, ray_z, s_tot, TC, TL, DP

################################################################################################################################
def volume_calculation_montecarlo(geom, XS, N_rays, s_max, mode, N_proc, directory_save="./"):
    """
    Estimate region volumes via long track-length Monte Carlo
    and write a report comparing MC volumes to analytic ones.
    """

    # Settings
    dead_zone = 0.0
    N_seg = 1_000_000

    # Pre-computed volumes
    V_tot = (geom.xmax - geom.xmin) * (geom.ymax - geom.ymin) * (geom.zmax - geom.zmin)
    analytic_vol = np.array([r.volume for r in geom.regions], dtype=float)
    N_regions = geom.nregions

    # Sample rays uniformely
    np.random.seed(2)
    ray_x0 = np.random.uniform(geom.xmin + EPS, geom.xmax - EPS, size=N_rays)
    ray_y0 = np.random.uniform(geom.ymin + EPS, geom.ymax - EPS, size=N_rays)
    ray_z0 = np.random.uniform(geom.zmin + EPS, geom.zmax - EPS, size=N_rays)
    azimuthal_0 = np.random.uniform(EPS, 2*np.pi - EPS, size=N_rays)
    mu_z_0 = np.random.uniform(-1 + EPS, 1 - EPS, size=N_rays)
    
    # Ray tracing
    TL_regions = np.zeros(geom.nregions, dtype=float)
    n_none = 0
    if mode == "serial":
        for ir in range(N_rays):
            ray0 = moc_classes.Ray(x0=ray_x0[ir], y0=ray_y0[ir], z0=ray_z0[ir], azimuthal=azimuthal_0[ir], mu_z=mu_z_0[ir])
            _, _, _, _, _, TL, _ = trace_ray(geom, XS, ray0, dead_zone, s_max, N_seg, 0, 0)
            TL_regions += TL
            if TL.sum() == 0.0: n_none += 1
    elif mode == "parallel":
        input_args = []
        for ir in range(N_rays):
            ray0 = moc_classes.Ray(x0=ray_x0[ir], y0=ray_y0[ir], z0=ray_z0[ir], azimuthal=azimuthal_0[ir], mu_z=mu_z_0[ir])
            input_args.append((ray0, dead_zone, s_max, N_seg))
        with Pool(processes=N_proc, initializer=init_worker, initargs=(geom, XS)) as pool:
            results = pool.map(_trace_ray_wrapper, input_args)
        for (_, _, _, _, _, TL, _) in results:
            TL_regions += TL
            if TL.sum() == 0.0: n_none += 1
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'serial' or 'parallel'.")
    
    # Compute volumes via MC
    V_MC = TL_regions / TL_regions.sum() * V_tot
    for r in geom.regions:
        r.volume = V_MC[r.id-1]

    # =========================================================
    # Produce Volume Report
    # =========================================================
    nan_count = np.sum(np.isnan(V_MC))
    inf_count = np.sum(~np.isfinite(V_MC))
    zero_count = np.sum(V_MC == 0.0)

    # Avoid nan/inf in ratio
    safe_analytic = np.where(analytic_vol == 0.0, np.nan, analytic_vol)
    ratio = V_MC / safe_analytic

    # Remove nan ratios for stats
    finite_ratio = ratio[np.isfinite(ratio)]

    avg_ratio = np.nanmean(ratio)
    min_ratio = np.nanmin(ratio)
    max_ratio = np.nanmax(ratio)

    # ---------------------------------------------------------
    # Write report
    # ---------------------------------------------------------
    report_path = f"{directory_save}/volume_report.txt"
    with open(report_path, "w") as f:
        f.write("====== MONTE CARLO VOLUME REPORT ======\n\n")
        f.write(f"Total regions: {N_regions}\n")
        f.write(f"Analytic total volume  : {analytic_vol.sum():.6f}\n")
        f.write(f"MC-estimated total vol : {V_MC.sum():.6f}\n\n")

        f.write("---- Numerical Issues ----\n")
        f.write(f"NaN volumes  : {nan_count}\n")
        f.write(f"Inf volumes  : {inf_count}\n")
        f.write(f"Zero volumes : {zero_count}\n")
        f.write(f"Rays outside any region: {n_none}\n\n")

        f.write("---- Ratio = V_MC / V_analytic ----\n")
        f.write(f"Min ratio     :   {min_ratio:.3e}   ({min_ratio:.4f})\n")
        f.write(f"Max ratio     :   {max_ratio:.3e}   ({max_ratio:.4f})\n")
        f.write(f"Avg ratio     :   {avg_ratio:.3e}   ({avg_ratio:.4f})\n\n")

        f.write("---- Per-Region Summary ----\n")
        f.write("(id, analytic, MC, ratio)\n")
        for i, r in enumerate(geom.regions):
            f.write(f"{r.id:5d}:  {analytic_vol[i]:12.6e}   {V_MC[i]:12.6e}   {ratio[i]:12.6e}\n")

    print(f"[INFO] Volume MC report written to: {report_path}")

################################################################################################################################
def power_iteration(geom, XS, settings, directory_save, save_flag=False):
    """
    Power iteration for region-based MOC using random rays.
    """

    N_rays = settings["N_rays"]
    s_max = settings["s_max"]
    dead_zone = settings["dead_zone"]
    N_seg = settings["N_seg"]
    N_iter = settings["N_iter"]
    mode = settings["mode"]
    N_proc = settings["N_proc"]

    # =========================================================
    # 1. Initial values
    # =========================================================
    N_groups = XS.ngroups
    regions = geom.regions

    # Initialization (flux and source already initialized in geometry)
    k = 1.0
    k_history = [k]
    flux_0 = np.ones((geom.nregions, N_groups))
    for r in geom.regions:
        r.flux[:] = 1.0
        r.source[:] = 0.0
        r.total_flux = 0.0

    # Converge criteria initialization
    flag = 0
    tstart = time.perf_counter()
    V_tot = (geom.xmax - geom.xmin) * (geom.ymax - geom.ymin) * (geom.zmax - geom.zmin)
    TL_rays = np.zeros((N_rays), float)

    # Ray sampling
    np.random.seed(2)
    ray_x0 = np.random.uniform(geom.xmin + EPS, geom.xmax - EPS, size=N_rays)
    ray_y0 = np.random.uniform(geom.ymin + EPS, geom.ymax - EPS, size=N_rays)
    ray_z0 = np.random.uniform(geom.zmin + EPS, geom.zmax - EPS, size=N_rays)
    azimuthal_0 = np.random.uniform(EPS, 2*np.pi - EPS, size=N_rays)
    mu_z_0 = np.random.uniform(-1 + EPS, 1 - EPS, size=N_rays)

    # Create a logging .TXT file
    if save_flag:
        with open(f"{directory_save}/log.txt", mode='w') as f:
            f.write(f"Author: Alessandro Persico\n")
            f.write(f"Contact: apersico@mit.edu\n")
            f.write(f"Date: {date.today()}\n\n")

            f.write(f"MOC settings:\n")
            f.write(f"* Number of rays = {N_rays}\n")
            f.write(f"* Number of iterations = {N_iter}\n")
            f.write(f"* Ray active length = {s_max-dead_zone} cm\n")
            f.write(f"* Ray dead zone = {dead_zone} cm\n")
            f.write(f"* Max segments = {N_seg}\n")
            f.write(f"* Execution = {mode}\n")
            f.write(f"* Number of processes = {N_proc}\n")
            f.write(f"* k estimator = {settings['k_estimator']}\n\n")

            f.write(f"iter |   k-eff  |     err-k    |    err-phi   | \n")
            f.write(f"{0:3d}  | {k:8f} |       -      |       -      | \n")
    
    print(f"iter |   k-eff  |     err-k    |    err-phi   |")
    print(f"{0:3d}  | {k:8f} |       -      |       -      |")

    # Power iteration loop
    for itr in range(1, N_iter+1):

        # =========================================================
        # 2. Compute source: Q = (S + F/k) φ
        # =========================================================
        for r in regions:
            mat = r.material
            n_prod_per_fiss = 0
            for g_from in range(N_groups):
                n_prod_per_fiss += XS[mat].sigf[g_from] * r.flux[g_from]
            for g in range(N_groups):
                Q_scat = 0
                for g_from in range(N_groups):
                    Q_scat += XS[mat].sigs[g_from,g] * r.flux[g_from]
                Q_fiss = XS[mat].chi[g] * n_prod_per_fiss
                r.source[g] = Q_scat + Q_fiss / k
        
        # Compute fission rate F_old
        F_old = 0.0
        for r in regions:
            mat = r.material
            vol = r.volume
            for g_from in range(N_groups):
                F_old += XS[mat].sigf[g_from] * r.flux[g_from] * vol

        # =========================================================
        # 3. Initialize global tallies
        # =========================================================
        TC_global = np.zeros((geom.nregions))
        TL_global = np.zeros((geom.nregions))
        DP_global = np.zeros((geom.nregions, N_groups))

        # =========================================================
        # 4. Ray Tracing Sweep
        # =========================================================
        if mode == "serial":
            for ir in range(N_rays):
                ray0 = moc_classes.Ray(x0=ray_x0[ir], y0=ray_y0[ir], z0=ray_z0[ir], azimuthal=azimuthal_0[ir], mu_z=mu_z_0[ir])
                _, _, _, _, TC, TL, DP = trace_ray(geom, XS, ray0, dead_zone, s_max, N_seg, 0, 0)
                TC_global += TC
                TL_global += TL
                DP_global += DP
                TL_rays[ir] = TL.sum()
        elif mode == "parallel":
            input_args = []
            for ir in range(N_rays):
                ray0 = moc_classes.Ray(x0=ray_x0[ir], y0=ray_y0[ir], z0=ray_z0[ir], azimuthal=azimuthal_0[ir], mu_z=mu_z_0[ir])
                input_args.append((ray0, dead_zone, s_max, N_seg))
            with Pool(processes=N_proc, initializer=init_worker, initargs=(geom, XS)) as pool:
                results = pool.map(_trace_ray_wrapper, input_args)
            for ir, (_, _, _, _, TC, TL, DP) in enumerate(results):
                TC_global += TC
                TL_global += TL
                DP_global += DP
                TL_rays[ir] = TL.sum()
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'serial' or 'parallel'.")

        # =========================================================
        # 4.5. Save tracklength distribution
        # =========================================================
        if itr==1:
            N = len(TL_global)
            indices = np.arange(N)

            TL_ratio = np.zeros_like(TL_global)
            for r in geom.regions:
                Lr = TL_global[r.id - 1]
                Lr_vol = (s_max-dead_zone) * N_rays * (r.volume / V_tot)
                Lr_vol = TL_rays.sum() * (r.volume / V_tot)
                TL_ratio[r.id - 1] = 100*Lr/Lr_vol

            plt.figure(figsize=(10,4))
            plt.bar(indices, TC_global, width=2)
            plt.xlabel("Region index (-)")
            plt.ylabel("Track count (-)")
            plt.title("Track count distribution (per region)")
            plt.tight_layout()
            plt.grid(which="major", color='gray', linestyle='-', linewidth=0.2)
            if save_flag:
                plt.savefig(f"{directory_save}/Trackcount_distribution.png", dpi=300)

            plt.figure(figsize=(10,4))
            plt.bar(indices, TL_ratio, width=2)
            plt.xlabel("Region index (-)")
            plt.ylabel("Track length over volume (%)")
            plt.title("Track length distribution, normalized to volume (per region)")
            plt.tight_layout()
            plt.grid(which="major", color='gray', linestyle='-', linewidth=0.2)
            if save_flag:
                plt.savefig(f"{directory_save}/Tracklength_distribution.png", dpi=300)
            
            plt.figure(figsize=(10,4))
            plt.bar(range(N_rays), 100*TL_rays/(s_max-dead_zone), width=2)
            plt.xlabel("Ray index (-)")
            plt.ylabel("Total travelled length (%)")
            plt.title(f"Travelled length distribution (per ray) ({100*TL_rays.sum()/(s_max-dead_zone)/N_rays:.2f}%)")
            plt.tight_layout()
            plt.grid(which="major", color='gray', linestyle='-', linewidth=0.2)
            if save_flag:
                plt.savefig(f"{directory_save}/Rays_length_distribution.png", dpi=300)

        # =========================================================
        # 5. Reconstruct scalar flux in each region
        #    φ_{r,g} = Δψ_{r,g} / (Σ_t,r,g * L_r) + Q_{r,g} / Σ_t,r,g
        #    Ben says to use the average and not delta_psi (φ_r,g = psi_avg)
        # =========================================================
        for r in regions:
            mat = r.material
            rid = r.id - 1
            Lr = TL_global[rid]
            for g in range(N_groups):
                XS_t = XS[mat].sigt[g]
                dpsi = DP_global[rid,g]
                Qg = r.source[g]
                Lr_vol = (s_max-dead_zone) * N_rays * (r.volume / V_tot)
                Lr_vol = TL_rays.sum() * (r.volume / V_tot)
                if Lr > 0.0:
                    r.flux[g] = dpsi/(XS_t * Lr) + Qg/XS_t
                else:
                    r.flux[g] = Qg / XS_t     # Pure source solution

        # =========================================================
        # 6. Update eigenvalue
        #    Fission-source ratio estimator
        #    Absorption (or balance) estimator with no leakage
        # =========================================================
        F_new = 0.0
        T_new = 0.0
        S_new = 0.0
        for r in regions:
            mat = r.material
            vol = r.volume
            for g_from in range(N_groups):
                F_new += XS[mat].sigf[g_from] * r.flux[g_from] * vol
            for g in range(N_groups):
                T_new += XS[mat].sigt[g] * r.flux[g] * vol
                for g_to in range(N_groups):
                    S_new += XS[mat].sigs[g, g_to] * r.flux[g] * vol
                    
        k_fission = k * F_new / F_old
        k_balance = F_new / (T_new - S_new)

        if settings["k_estimator"] == "fission":
            k_new = k_fission
        else:
            k_new = k_balance
        
        k_history.append(k_new)

        # =========================================================
        # 7. Normalize flux to avoid overflow
        # =========================================================
        flux_avg = 0.0
        for r in regions:
            mat = r.material
            vol = r.volume
            for g in range(N_groups):
                flux_avg += r.flux[g] * vol
            # flux_avg += r.flux.mean() * vol / V_tot
        flux_avg /= (V_tot * N_groups)
        
        for r in regions:
            r.flux[:] /= flux_avg

        # =========================================================
        # 8. Check convergence
        # =========================================================
        
        err_k = abs(k_new - k) / k

        num = 0
        den = 0
        for r in regions:
            for g in range(N_groups):
                diff = r.flux[g] - flux_0[r.id-1,g]
                num += diff*diff * r.volume
                den += flux_0[r.id-1,g]*flux_0[r.id-1,g] * r.volume
        err_phi = np.sqrt(num/den)
        
        print(f"{itr:3d}  | {k_new:8f} | {err_k:6e} | {err_phi:6e} |")
        if save_flag:
            with open(f"{directory_save}/log.txt", mode='a') as f:
                f.write(f"{itr:3d}  | {k_new:8f} | {err_k:6e} | {err_phi:6e} | \n")

        if err_k < 1e-8:
            if flag==0:
                flag = 1
                t_keff = time.perf_counter()
                print(f"Convergence on k reached at iteration {itr} ({elapsed_time(tstart,t_keff)})")
                if save_flag:
                    with open(f"{directory_save}/log.txt", mode='a') as f:
                        f.write(f"Convergence on k reached at iteration {itr} ({elapsed_time(tstart,t_keff)})\n")
                    with open(f"{directory_save}/Results_geom_0.pkl", "wb") as f:
                        pickle.dump(geom, f)
            
            with open(f"{directory_save}/Results_geom_0.pkl", "wb") as f:
                pickle.dump(geom, f)
            
            if err_phi < 1e-6 and itr>10:
                tstop = time.perf_counter()
                print(f"Convergence on flux reached at iteration {itr} ({elapsed_time(tstart,tstop)})")
                if save_flag:
                    with open(f"{directory_save}/log.txt", mode='a') as f:
                        f.write(f"Convergence on flux reached at iteration {itr} ({elapsed_time(tstart,tstop)})\n")
                return k_new, k_history

        k = k_new
        for r in regions:
            for g in range(N_groups):
                flux_0[r.id-1, g] = r.flux[g]

    # Reached max iterations
    tstop = time.perf_counter()
    print(f"WARNING: End of iterations without reaching the convergence criteria ({elapsed_time(tstart,tstop)})!")
    if save_flag:
        with open(f"{directory_save}/log.txt", mode='a') as f:
            f.write(f"WARNING: End of iterations without reaching the convergence criteria ({elapsed_time(tstart,tstop)})!\n")

    return k_new, k_history

################################################################################################################################