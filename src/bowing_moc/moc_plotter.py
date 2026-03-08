import numpy as np
import time
import matplotlib.pyplot as plt
import pickle

EPS = 1e-10

################################################################################################################################
def plot_simulation(geom, H=1.0, k_history=[1.0], N_groups=1, res=96, save_flag=True, directory_save="."):
    
    if save_flag:
        with open(f"{directory_save}/Results_geom.pkl", "wb") as f:
            pickle.dump(geom, f)

        # ---- Flux XY and XZ ----
        for g in range(0,N_groups):
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            geom.plot_field_2D_xy(field="flux", group=g, z_slice=H/2, resolution=res, cbar_flag=True, cbar_set=np.nan, dgt=2, fontsize=12, ax=ax, title=f"Scalar Flux group-{g+1} (k = {k_history[-1]:.5f})")
            plt.tight_layout()
            if 1==1:
                plt.savefig(f"{directory_save}/Flux_xy_g{g}.png", dpi=300)
            
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            geom.plot_field_2D_xz(field="flux",   group=g, y_slice=1.8, resolution=res, cbar_flag=True, cbar_set=np.nan, dgt=2, fontsize=12, ax=ax, title=f"Scalar Flux group-{g+1} (k = {k_history[-1]:.5f})")
            plt.tight_layout()
            if 1==1:
                plt.savefig(f"{directory_save}/Flux_xz_g{g}.png", dpi=300)

        # ---- Flux XY ----
        fig, axes = plt.subplots(5, 2, figsize=(12, 20))
        geom.plot_field_2D_xy(ax=axes[0,0], field='flux', group=0, z_slice=0.05, resolution=res)
        geom.plot_field_2D_xy(ax=axes[0,1], field='flux', group=0, z_slice=0.15, resolution=res)
        geom.plot_field_2D_xy(ax=axes[1,0], field='flux', group=0, z_slice=0.25, resolution=res)
        geom.plot_field_2D_xy(ax=axes[1,1], field='flux', group=0, z_slice=0.35, resolution=res)
        geom.plot_field_2D_xy(ax=axes[2,0], field='flux', group=0, z_slice=0.45, resolution=res)
        geom.plot_field_2D_xy(ax=axes[2,1], field='flux', group=0, z_slice=0.55, resolution=res)
        geom.plot_field_2D_xy(ax=axes[3,0], field='flux', group=0, z_slice=0.65, resolution=res)
        geom.plot_field_2D_xy(ax=axes[3,1], field='flux', group=0, z_slice=0.75, resolution=res)
        geom.plot_field_2D_xy(ax=axes[4,0], field='flux', group=0, z_slice=0.85, resolution=res)
        geom.plot_field_2D_xy(ax=axes[4,1], field='flux', group=0, z_slice=0.95, resolution=res)
        plt.tight_layout()
        if 1==1:
            plt.savefig(f"{directory_save}/Flux_xy.png", dpi=300)
        
        # ---- Flux XZ ----
        fig, axes = plt.subplots(4, 2, figsize=(12, 20))
        geom.plot_field_2D_xz(ax=axes[0,0], field='flux', group=0, y_slice=0.00001, resolution=res)
        geom.plot_field_2D_xz(ax=axes[0,1], field='flux', group=0, y_slice=3.55559, resolution=res)
        geom.plot_field_2D_xz(ax=axes[1,0], field='flux', group=0, y_slice=0.59, resolution=res)
        geom.plot_field_2D_xz(ax=axes[1,1], field='flux', group=0, y_slice=0.61, resolution=res)
        geom.plot_field_2D_xz(ax=axes[2,0], field='flux', group=0, y_slice=1.79, resolution=res)
        geom.plot_field_2D_xz(ax=axes[2,1], field='flux', group=0, y_slice=1.81, resolution=res)
        geom.plot_field_2D_xz(ax=axes[3,0], field='flux', group=0, y_slice=2.99, resolution=res)
        geom.plot_field_2D_xz(ax=axes[3,1], field='flux', group=0, y_slice=3.01, resolution=res)
        plt.tight_layout()
        if 1==1:
            plt.savefig(f"{directory_save}/Flux_xz.png", dpi=300)


        # ---- Eigenvalue vs iter ----
        fig, axes = plt.subplots(1, 1, figsize=(6,5))
        axes.plot(range(len(k_history)), k_history, marker='o')
        axes.set_xlabel("Iteration (-)")
        axes.set_ylabel("keff (-)")
        axes.set_title(f"Convergence of eigenvalue (k = {k_history[-1]:.5f})")
        axes.grid()
        plt.tight_layout()
        if 1==1:
            plt.savefig(f"{directory_save}/Eigenvalue_vs_iter.png", dpi=300)


        # # ---- Total flux ----
        # # Total flux
        # fig, axes = plt.subplots(1, 2, figsize=(12,5))
        # geom.plot_field_2D_xy(field="total_flux", z_slice=H/2, cbar_flag=True, cbar_set=np.nan, ax=axes[0], title=f"Total neutron flux (k = {k:.5f})")
        # geom.plot_field_2D_xz(field="total_flux", y_slice=1.8, cbar_flag=True, cbar_set=np.nan, ax=axes[1], title=f"Total neutron flux (k = {k:.5f})")
        # plt.tight_layout()
        # if 1==1:
        #     plt.savefig(f"{directory_save}/Total_flux.png", dpi=300)
        
        # # ---- Energy spectrum ----
        # flux_spectrum = np.zeros(N_groups)
        # for r in geom.regions:
        #     r.total_flux = np.sum(r.flux)
        #     flux_spectrum += r.flux

        # energy_edges = groups[::-1]
        # bin_widths = energy_edges[:-1] - energy_edges[1:]
        # bin_centers = (energy_edges[1:] + energy_edges[:-1]) / 2
        # # bin_centers = np.sqrt(energy_edges[:-1] * energy_edges[1:]) # geometric bin center for log-scale
        
        # plt.bar(bin_centers, flux_spectrum, width=bin_widths, align='center', edgecolor='black', log=False)
        # plt.xlabel("Energy (eV)")
        # plt.ylabel("Flux (-)")
        # plt.title(f"Flux energy spectrum (k = {k:.5f})")
        # plt.xscale("log")
        # plt.grid()
        # plt.grid(True, ls="--", lw=0.5)
        # plt.tight_layout()
        # if 1==1:
        #     plt.savefig(f"{directory_save}/Energy_spectrum.png", dpi=300)

    print("Plotting... completed!")

################################################################################################################################
def compute_region_centroids(geom, N=500):
    """
    Compute geometric centroids for all regions in the geometry.
    Uses a rejection Monte Carlo method inside each region's
    bounding box.

    The centroid is stored as region.centroid = (x,y,z).
    """

    for r in geom.regions:

        # ---------------------------------------------------
        # 1) Find region bounding box
        # ---------------------------------------------------
        # Conservative: use the geometry global bbox
        # (You can tighten it later for speed)
        xmin, xmax = geom.xmin, geom.xmax
        ymin, ymax = geom.ymin, geom.ymax
        zmin, zmax = geom.zmin, geom.zmax

        xs = []
        ys = []
        zs = []

        # ---------------------------------------------------
        # 2) Rejection sampling inside the bounding box
        # ---------------------------------------------------
        count = 0
        for _ in range(10 * N):  # oversample attempts
            x = np.random.uniform(xmin, xmax)
            y = np.random.uniform(ymin, ymax)
            z = np.random.uniform(zmin, zmax)

            if r.contains(x, y, z):
                xs.append(x)
                ys.append(y)
                zs.append(z)
                count += 1

                if count >= N:
                    break

        # ---------------------------------------------------
        # 3) Assign centroid
        # ---------------------------------------------------
        if count > 0:
            xc = float(np.mean(xs))
            yc = float(np.mean(ys))
            zc = float(np.mean(zs))
            r.centroid = (xc, yc, zc)
        else:
            # fallback: use region's median plane intersections
            r.centroid = ((xmin+xmax)/2, (ymin+ymax)/2, (zmin+zmax)/2)

    print("Centroid calculation completed.")

################################################################################################################################
def plot_flux_3D(geom, group=0, cmap="viridis"):
    """
    Plot a 3D scatter map of scalar flux for each region using PyVista.

    Parameters
    ----------
    geom : Geometry
        Must have geom.regions, each region having:
            - region.flux[group]
            - region.centroid = (x,y,z)
    group : int
        Energy group to plot (default: 0)
    cmap : str
        Colormap name
    """

    # -------------------------------------------------------
    # 1. Extract region centroids + flux
    # -------------------------------------------------------
    xs = []
    ys = []
    zs = []
    flux_vals = []

    for r in geom.regions:
        # compute_region_centroids(geom)
        # x, y, z = r.centroid

        # If no centroid stored, compute it:
        if hasattr(r, "centroid"):
            x, y, z = r.centroid
        else:
            # fallback: estimate centroid as average of plane bounds
            compute_region_centroids(geom)
            x = 0.0
            y = 0.0
            z = 0.0

        xs.append(x)
        ys.append(y)
        zs.append(z)

        # pick flux for the chosen group
        flux_vals.append(r.flux[group])

    xs = np.array(xs)
    ys = np.array(ys)
    zs = np.array(zs)
    flux_vals = np.array(flux_vals)

    # -------------------------------------------------------
    # 2. Build PyVista point cloud
    # -------------------------------------------------------
    points = np.vstack([xs, ys, zs]).T
    cloud = pv.PolyData(points)
    cloud["flux"] = flux_vals

    # -------------------------------------------------------
    # 3. Plot
    # -------------------------------------------------------
    pl = pv.Plotter()
    pl.add_mesh(
        cloud,
        scalars="flux",
        # render_points_as_spheres=True,
        point_size=8,
        cmap=cmap,
        opacity=1.0,
    )

    pl.add_scalar_bar(title=f"Flux (group {group})")
    pl.show()


# Example call:
# plot_flux_3D(geom, group=0)