import numpy as np
import matplotlib.pyplot as plt
import argparse
import random
import sys, os
import time

sys.path.append("/home/apersico/classes/22.212/Final_project/5-3d_lattice_bowing")
import moc_solver as solve
import moc_geom
import moc_plotter as plotter

def main():
    #################################### PARSER ####################################

    tstart = time.perf_counter()
    
    save_flag = True

    # Parser
    parser = argparse.ArgumentParser(description="Run MOC simulation with custom parameters.")
    parser.add_argument("--N_groups", type=int, default=1, help="Number of energy groups")
    parser.add_argument("--N_rays", type=int, default=1000, help="Number of rays")
    parser.add_argument("--N_iter", type=int, default=10, help="Number of iterations")
    parser.add_argument("--l_active", type=float, default=250, help="Ray active length")
    parser.add_argument("--dead_zone", type=float, default=50, help="Ray dead zone (inactive length)")
    parser.add_argument("--N_proc", type=int, default=1, help="Number of processes")
    parser.add_argument("--mode", type=str, default='serial', help="Serial vs parallel")
    parser.add_argument("--k_estimator", type=str, default='balance', help="Fission vs balance")

    # Parse arguments
    args = parser.parse_args()

    N_groups = args.N_groups
    N_rays = args.N_rays
    N_iter = args.N_iter
    N_proc = args.N_proc
    mode = args.mode
    k_estimator = args.k_estimator

    if 1==1:
        N_groups = 1
        N_rays = 10_000
        N_iter = 500
        N_proc = 8
        mode = 'parallel'
        k_estimator = 'balance'
        l_active = 500
        dead_zone = 500
        res = 96

    L = 3.6
    H = 1.0
    R = 0.2
    directory_save = "."

    directory_save = "new-" + str(random.randint(0, 9)) + str(random.randint(0, 9)) + str(random.randint(0, 9))
    if save_flag:
        if not(os.path.exists(directory_save)):
            os.mkdir(directory_save)
        else:
            os.mkdir(directory_save+"-bis")
    
    t_settings = time.perf_counter()

    #################################### CROSS-SECTIONS ####################################
    
    directory_XS = f"/home/apersico/classes/22.212/Final_project/mgxs/"
    directory_XS = f"/Users/alessandropersico/212_mgxs"
    XS, groups = solve.get_XS(N_groups, directory=directory_XS)

    t_xs = time.perf_counter()

    #################################### GEOMETRY ####################################

    Ax, Ay, Bx, By = 0.07, 0.07, 1.0, 1.0
    
    bowing = \
        [[(Ax, Ay, Bx, By), (0.0, Ay, 0.0, By), (-Ax, Ay, Bx, By)],
        [(Ax, 0.0, Bx, 0.0), (0.0, 0.0, 0.0, 0.0), (-Ax, 0.0, Bx, 0.0)],
        [(Ax, -Ay, Bx, By), (0.0, -Ay, 0.0, By), (-Ax, -Ay, Bx, By)]]
    
    bowing = [[(0.0, 0.0, 1.0, 1.0) for _ in range(3)] for _ in range(3)]
    # bowing = [[(0.0, 0.0, 0.0, 0.0) for _ in range(3)] for _ in range(3)]
    
    geom = moc_geom.build_geometry_lattice(L=L, H=H, R=R, Nm=2, Nf=2, N_axial=1, bowing=bowing, ngroups=N_groups)

    if save_flag:
        fig, ax = plt.subplots(1, 1, figsize=(6,6))
        geom.plot_2D_xy(show_surfaces=True, z_slice=H/2, ax=ax, resolution=res)
        if 1==1: plt.savefig(f"{directory_save}/Geometry_xy.png", dpi=300)

        fig, ax = plt.subplots(1, 1, figsize=(6,6))
        geom.plot_2D_xz(show_surfaces=True, y_slice=1.8, ax=ax, resolution=res)
        plt.tight_layout()
        if 1==1: plt.savefig(f"{directory_save}/Geometry_xz.png", dpi=300)

        # fig, ax = plt.subplots(1, 1, figsize=(6,6))
        # geom.plot_field_2D_xy(field="id", z_slice=H/2, ax=ax, show_surfaces=True, cbar_flag=False, dgt=0, fontsize=6, title="Regions ID")
        # plt.tight_layout()
        # if 1==1: plt.savefig(f"{directory_save}/IDs_xy.png", dpi=300)
        
        # fig, ax = plt.subplots(1, 1, figsize=(6,6))
        # geom.plot_field_2D_xz(field="id", y_slice=1.8, ax=ax, show_surfaces=True, cbar_flag=False, dgt=0, fontsize=6, title="Regions ID")
        # plt.tight_layout()
        # if 1==1: plt.savefig(f"{directory_save}/IDs_xz.png", dpi=300)

        if 1==1: moc_geom.plot_geometry_pyvista(geom, opacity=0.30, rays=None, plot_png=True, filename=f"{directory_save}/Geometry_3D.png")

    t_geom = time.perf_counter()

    #################################### RUN MOC ####################################

    # Ray tracing settings
    # l_active = args.l_active
    # dead_zone = args.dead_zone
    s_max = l_active + dead_zone
    N_seg = 1_000_000

    # MOC settings
    settings = solve.create_moc_settings(N_rays, s_max, dead_zone, N_seg, N_iter, N_proc, mode, k_estimator)

    # Power iteration (solver)
    k, k_history = solve.power_iteration(geom, XS, settings, directory_save, save_flag=save_flag)

    t_run = time.perf_counter()

    #################################### PLOTS and SAVE ####################################

    t_plot = plotter.plot_simulation(geom, H, k_history, N_groups, res, save_flag, directory_save)

    print("Plotting... completed!")
    t_plot = time.perf_counter()

    if save_flag:
        with open(f"{directory_save}/log.txt", mode='a') as f:
            f.write(f"\n\n")
            f.write(f"Time statistics:\n")
            f.write(f"- To get settings:                {solve.elapsed_time(tstart,t_settings)} ({(t_settings-tstart)/(t_plot-tstart)*100:.2f}%)\n")
            f.write(f"- To load XS:                     {solve.elapsed_time(t_settings,t_xs)} ({(t_xs-t_settings)/(t_plot-tstart)*100:.2f}%)\n")
            f.write(f"- To build and plot geometry:     {solve.elapsed_time(t_xs,t_geom)} ({(t_geom-t_xs)/(t_plot-tstart)*100:.2f}%)\n")
            f.write(f"- To run simulation:              {solve.elapsed_time(t_geom,t_run)} ({(t_run-t_geom)/(t_plot-tstart)*100:.2f}%)\n")
            f.write(f"- To plot results:                {solve.elapsed_time(t_run,t_plot)} ({(t_plot-t_run)/(t_plot-tstart)*100:.2f}%)\n")
            f.write(f"- Total:                          {solve.elapsed_time(tstart,t_plot)} (100.00%)\n")

if __name__ == "__main__":
    main()