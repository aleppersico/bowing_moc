import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D
import pyvista as pv
import moc_classes as mc

# Global variables
EPS = 1e-10

################################################################################################################################
def build_geometry_homo(L=3.6, H=1, R=1, ngroups=1):

    geom = mc.Geometry()

    left = geom.add_surface(mc.XPlane(x0=0.0, name="left", boundary="reflective"))
    right = geom.add_surface(mc.XPlane(x0=L, name="right", boundary="reflective"))
    bottom = geom.add_surface(mc.YPlane(y0=0.0, name="bottom", boundary="reflective"))
    top = geom.add_surface(mc.YPlane(y0=L, name="top", boundary="reflective"))

    vol_domain = L * L * H

    fuel_region = geom.add_region(mc.Region(region_id=1, name='homo', material="fuel", volume=vol_domain, surfaces=[left, right, bottom, top], halfspaces=[+1, -1, +1, -1], N_groups=ngroups))

    geom.nregions = len(geom.regions)

    return geom

################################################################################################################################
def build_geometry_0(L=3.6, H=1, R=1, ngroups=1):

    geom = mc.Geometry()

    # Boundaries
    left = geom.add_surface(mc.XPlane(x0=0.0, name="left", boundary="reflective"))
    right = geom.add_surface(mc.XPlane(x0=L, name="right", boundary="reflective"))
    bottom = geom.add_surface(mc.YPlane(y0=0.0, name="bottom", boundary="reflective"))
    top = geom.add_surface(mc.YPlane(y0=L, name="top", boundary="reflective"))
    
    xplane = geom.add_surface(mc.XPlane(x0=L/2, name="x-plane"))
    yplane = geom.add_surface(mc.YPlane(y0=L/2, name="y-plane"))
    
    # d1plane = geom.add_surface(mc.XPlane(x0=L/2, name="x-plane"))
    # d2plane = geom.add_surface(mc.YPlane(y0=L/2, name="y-plane"))

    # Pins
    pin0 = geom.add_surface(mc.ZCylinder(xc=L/2, yc=L/2, R=R, name="pin 0"))
    pin1 = geom.add_surface(mc.ZCylinder(xc=L/2, yc=L/2, R=R/2, name="pin 1"))

    # Volumes
    vol_pin0 = math.pi * R**2 * H
    vol_pin1 = math.pi * (R/2)**2 * H
    vol_box = L**2 * H

    # Regions
    fuel_region0_tl = geom.add_region(mc.Region(region_id=1, name="fuel 0 (top-left)", material="fuel", volume=(vol_pin0-vol_pin1)/4, surfaces=[pin0, pin1, xplane, yplane], halfspaces=[-1, +1, -1, +1], N_groups=ngroups))
    fuel_region0_tr = geom.add_region(mc.Region(region_id=2, name="fuel 0 (top-right)", material="fuel", volume=(vol_pin0-vol_pin1)/4, surfaces=[pin0, pin1, xplane, yplane], halfspaces=[-1, +1, +1, +1], N_groups=ngroups))
    fuel_region0_bl = geom.add_region(mc.Region(region_id=3, name="fuel 0 (bottom-left)", material="fuel", volume=(vol_pin0-vol_pin1)/4, surfaces=[pin0, pin1, xplane, yplane], halfspaces=[-1, +1, -1, -1], N_groups=ngroups))
    fuel_region0_br = geom.add_region(mc.Region(region_id=4, name="fuel 0 (bottom-right)", material="fuel", volume=(vol_pin0-vol_pin1)/4, surfaces=[pin0, pin1, xplane, yplane], halfspaces=[-1, +1, +1, -1], N_groups=ngroups))
    
    fuel_region1_tl = geom.add_region(mc.Region(region_id=5, name="fuel 1 (top-left)", material="fuel", volume=vol_pin1/4, surfaces=[pin1, xplane, yplane], halfspaces=[-1, -1, +1], N_groups=ngroups))
    fuel_region1_tr = geom.add_region(mc.Region(region_id=6, name="fuel 1 (top-right)", material="fuel", volume=vol_pin1/4, surfaces=[pin1, xplane, yplane], halfspaces=[-1, +1, +1], N_groups=ngroups))
    fuel_region1_bl = geom.add_region(mc.Region(region_id=7, name="fuel 1 (bottom-left)", material="fuel", volume=vol_pin1/4, surfaces=[pin1, xplane, yplane], halfspaces=[-1, -1, -1], N_groups=ngroups))
    fuel_region1_br = geom.add_region(mc.Region(region_id=8, name="fuel 1 (bottom-right)", material="fuel", volume=vol_pin1/4, surfaces=[pin1, xplane, yplane], halfspaces=[-1, +1, -1], N_groups=ngroups))
    
    moderator_region_tl = geom.add_region(mc.Region(region_id=10, name="moderator (top-left)", material="moderator", volume=(vol_box-vol_pin0)/4, surfaces=[left, top, xplane, yplane, pin0], halfspaces=[+1, -1, -1, +1, +1], N_groups=ngroups))
    moderator_region_tr = geom.add_region(mc.Region(region_id=11, name="moderator (top-right)", material="moderator", volume=(vol_box-vol_pin0)/4, surfaces=[right, top, xplane, yplane, pin0], halfspaces=[-1, -1, +1, +1, +1], N_groups=ngroups))
    moderator_region_bl = geom.add_region(mc.Region(region_id=12, name="moderator (bottom-left)", material="moderator", volume=(vol_box-vol_pin0)/4, surfaces=[left, bottom, xplane, yplane, pin0], halfspaces=[+1, +1, -1, -1, +1], N_groups=ngroups))
    moderator_region_br = geom.add_region(mc.Region(region_id=13, name="moderator (bottom-right)", material="moderator", volume=(vol_box-vol_pin0)/4, surfaces=[right, bottom, xplane, yplane, pin0], halfspaces=[-1, +1, +1, -1, +1], N_groups=ngroups))
    
    # moderator_region_tl = geom.add_region(mc.Region(region_id=10, name="moderator (top-left)", material="fuel", volume=(vol_box-vol_pin0)/4, surfaces=[left, top, xplane, yplane, pin0], halfspaces=[+1, -1, -1, +1, +1], N_groups=ngroups))
    # moderator_region_tr = geom.add_region(mc.Region(region_id=11, name="moderator (top-right)", material="fuel", volume=(vol_box-vol_pin0)/4, surfaces=[right, top, xplane, yplane, pin0], halfspaces=[-1, -1, +1, +1, +1], N_groups=ngroups))
    # moderator_region_bl = geom.add_region(mc.Region(region_id=12, name="moderator (bottom-left)", material="fuel", volume=(vol_box-vol_pin0)/4, surfaces=[left, bottom, xplane, yplane, pin0], halfspaces=[+1, +1, -1, -1, +1], N_groups=ngroups))
    # moderator_region_br = geom.add_region(mc.Region(region_id=13, name="moderator (bottom-right)", material="fuel", volume=(vol_box-vol_pin0)/4, surfaces=[right, bottom, xplane, yplane, pin0], halfspaces=[-1, +1, +1, -1, +1], N_groups=ngroups))

    # Neighbors
    fuel_region0_tl.neighbors[pin0] = moderator_region_tl
    fuel_region0_tl.neighbors[pin1] = fuel_region1_tl
    fuel_region0_tl.neighbors[xplane] = fuel_region0_tr
    fuel_region0_tl.neighbors[yplane] = fuel_region0_bl
    
    fuel_region0_tr.neighbors[pin0] = moderator_region_tr
    fuel_region0_tr.neighbors[pin1] = fuel_region1_tr
    fuel_region0_tr.neighbors[xplane] = fuel_region0_tl
    fuel_region0_tr.neighbors[yplane] = fuel_region0_br
    
    fuel_region0_bl.neighbors[pin0] = moderator_region_bl
    fuel_region0_bl.neighbors[pin1] = fuel_region1_bl
    fuel_region0_bl.neighbors[xplane] = fuel_region0_br
    fuel_region0_bl.neighbors[yplane] = fuel_region0_tl
    
    fuel_region0_br.neighbors[pin0] = moderator_region_br
    fuel_region0_br.neighbors[pin1] = fuel_region1_br
    fuel_region0_br.neighbors[xplane] = fuel_region0_bl
    fuel_region0_br.neighbors[yplane] = fuel_region0_tr
    
    fuel_region1_tl.neighbors[pin1] = fuel_region0_tl
    fuel_region1_tl.neighbors[xplane] = fuel_region1_tr
    fuel_region1_tl.neighbors[yplane] = fuel_region1_bl
    
    fuel_region1_tr.neighbors[pin1] = fuel_region0_tr
    fuel_region1_tr.neighbors[xplane] = fuel_region1_tl
    fuel_region1_tr.neighbors[yplane] = fuel_region1_br
    
    fuel_region1_bl.neighbors[pin1] = fuel_region0_bl
    fuel_region1_bl.neighbors[xplane] = fuel_region1_br
    fuel_region1_bl.neighbors[yplane] = fuel_region1_tl
    
    fuel_region1_br.neighbors[pin1] = fuel_region0_br
    fuel_region1_br.neighbors[xplane] = fuel_region1_bl
    fuel_region1_br.neighbors[yplane] = fuel_region1_tr
    
    moderator_region_tl.neighbors[pin0] = fuel_region0_tl
    moderator_region_tl.neighbors[xplane] = moderator_region_tr
    moderator_region_tl.neighbors[yplane] = moderator_region_bl
    
    moderator_region_tr.neighbors[pin0] = fuel_region0_tr
    moderator_region_tr.neighbors[xplane] = moderator_region_tl
    moderator_region_tr.neighbors[yplane] = moderator_region_br
    
    moderator_region_bl.neighbors[pin0] = fuel_region0_bl
    moderator_region_bl.neighbors[xplane] = moderator_region_br
    moderator_region_bl.neighbors[yplane] = moderator_region_tl
    
    moderator_region_br.neighbors[pin0] = fuel_region0_br
    moderator_region_br.neighbors[xplane] = moderator_region_bl
    moderator_region_br.neighbors[yplane] = moderator_region_tr

    return geom

################################################################################################################################
def build_geometry_pincell_2D(L=3.6, H=1, R=1.0, Nm=0, Nf=2, ngroups=1):

    radii = [round(1.0+(Nm-x)*0.1, 2) for x in range(Nm)] + [round(1.0-1.0/Nf*x, 2) for x in range(Nf)]
    mat_radii = ['moderator' for _ in range(Nm)] + ['fuel' for _ in range(Nf)]

    geom = mc.Geometry()

    # Boundaries of the square box
    left   = geom.add_surface(mc.XPlane(x0=0.0,   name="left",   boundary="reflective"))
    right  = geom.add_surface(mc.XPlane(x0=L,     name="right",  boundary="reflective"))
    bottom = geom.add_surface(mc.YPlane(y0=0.0,   name="bottom", boundary="reflective"))
    top    = geom.add_surface(mc.YPlane(y0=L,     name="top",    boundary="reflective"))

    # Quadrant-splitting planes
    xplane = geom.add_surface(mc.XPlane(x0=L/2, name="x-plane"))
    yplane = geom.add_surface(mc.YPlane(y0=L/2, name="y-plane"))

    # --- Create cylinders ---
    cylinders = []
    for i, R in enumerate(radii):
        s = mc.ZCylinder(xc=L/2, yc=L/2, R=R, name=f"ring_{i}")
        cylinders.append(geom.add_surface(s))

    # Outer moderator volume
    vol_box = L * L * H

    # Compute ring volumes
    ring_volumes = []
    for i in range(len(radii)-1):
        R_outer = radii[i]
        R_inner = radii[i+1]
        ring_volumes.append(math.pi * (R_outer**2 - R_inner**2) * H)
    # Last (innermost) region
    last_inner_vol = math.pi * radii[-1]**2 * H
    ring_volumes.append(last_inner_vol)

    # --- Create REGIONS ---
    count_id = 0
    quadrant_signs = {
        "tl": (-1, +1),
        "tr": (+1, +1),
        "bl": (-1, -1),
        "br": (+1, -1),
    }

    # --- Fuel regions (rings) ---
    regions = []                             # regions[ring_index][quadrant_key] = region instance
    for i in range(len(radii)):
        ring_regions = {}
        # Surfaces bounding ring i:
        # - Inner cylinder: cylinders[i+1] if exists
        # - Outer cylinder: cylinders[i]
        for quad_name, (sx, sy) in quadrant_signs.items():

            surfaces = [xplane, yplane]
            halfspaces = [sx, sy]

            # outer cylinder always exists (radii[0] is outermost)
            surfaces.insert(0, cylinders[i])
            halfspaces.insert(0, -1)

            # inner cylinder only for non-innermost ring
            if i < len(radii)-1:
                surfaces.insert(1, cylinders[i+1])
                halfspaces.insert(1, +1)

            count_id += 1
            region = geom.add_region(
                mc.Region(
                    region_id=count_id,
                    name=f"ring {i} ({quad_name})",
                    material=mat_radii[i],
                    volume=ring_volumes[i]/4,
                    surfaces=surfaces,
                    halfspaces=halfspaces,
                    N_groups=ngroups
                )
            )

            ring_regions[quad_name] = region

        regions.append(ring_regions)

    # --- Moderator region (outermost, between square box and R0) ---
    R0 = radii[0]
    vol_mod = (vol_box - math.pi * R0**2 * H) / 4.0

    moderator_regions = {}
    for quad_name, (sx, sy) in quadrant_signs.items():

        if quad_name == "tl":
            box_surfs = [left, top]
            halfs = [+1, -1]
        elif quad_name == "tr":
            box_surfs = [right, top]
            halfs = [-1, -1]
        elif quad_name == "bl":
            box_surfs = [left, bottom]
            halfs = [+1, +1]
        else:  # br
            box_surfs = [right, bottom]
            halfs = [-1, +1]

        surfaces = box_surfs + [xplane, yplane, cylinders[0]]
        halfspaces = halfs + [sx, sy, +1]

        count_id += 1
        reg = geom.add_region(
            mc.Region(
                region_id=count_id,
                name=f"moderator ({quad_name})",
                material="moderator",
                volume=vol_mod,
                surfaces=surfaces,
                halfspaces=halfspaces,
                N_groups=ngroups
            )
        )
        moderator_regions[quad_name] = reg

    # -------------------------------------------------------------------
    # NEIGHBORS: automatic
    # -------------------------------------------------------------------

    # 1. Quadrant neighbors inside same ring
    for i in range(len(radii)):
        rr = regions[i]
        rr["tl"].neighbors[xplane] = rr["tr"]
        rr["tl"].neighbors[yplane] = rr["bl"]

        rr["tr"].neighbors[xplane] = rr["tl"]
        rr["tr"].neighbors[yplane] = rr["br"]

        rr["bl"].neighbors[xplane] = rr["br"]
        rr["bl"].neighbors[yplane] = rr["tl"]

        rr["br"].neighbors[xplane] = rr["bl"]
        rr["br"].neighbors[yplane] = rr["tr"]

    # 2. Radial neighbors (between adjacent rings)
    for i in range(len(radii)-1):
        outer = regions[i]
        inner = regions[i+1]
        cyl_cross = cylinders[i+1]

        for quad in quadrant_signs.keys():
            # outer -> inner
            outer[quad].neighbors[cyl_cross] = inner[quad]
            # inner -> outer
            inner[quad].neighbors[cyl_cross] = outer[quad]

    # 3. Moderator neighbors (outermost)
    for quad in quadrant_signs.keys():
        moderator_regions[quad].neighbors[cylinders[0]] = regions[0][quad]
        regions[0][quad].neighbors[cylinders[0]]        = moderator_regions[quad]

        # neighbor across quadrant boundaries with other moderator quads
        rr = moderator_regions
        if quad == "tl":
            rr["tl"].neighbors[xplane] = rr["tr"]
            rr["tl"].neighbors[yplane] = rr["bl"]
        elif quad == "tr":
            rr["tr"].neighbors[xplane] = rr["tl"]
            rr["tr"].neighbors[yplane] = rr["br"]
        elif quad == "bl":
            rr["bl"].neighbors[xplane] = rr["br"]
            rr["bl"].neighbors[yplane] = rr["tl"]
        else:
            rr["br"].neighbors[xplane] = rr["bl"]
            rr["br"].neighbors[yplane] = rr["tr"]

    geom.nregions = len(geom.regions)

    return geom

################################################################################################################################
def build_geometry_lattice(L=3.6, H=1.0, R=0.2, Nm=0, Nf=2, Nx=3, Ny=3, N_axial=4, bowing=None, ngroups=1):
    """
    Build a full 3D geometry:
    - Nx x Ny pins
    - each pin has Nr = Nm + Nf rings
    - each ring has 4 quadrants
    - extruded into N_axial axial layers
    - moderator subdivided into (Nx+1) x (Ny+1) x N_axial tiles
    """

    geom = mc.Geometry()

    # ===============================================================
    # 1. OUTER BOUNDARY SURFACES
    # ===============================================================
    left   = geom.add_surface(mc.XPlane(x0=0.0,   name="left",   boundary="reflective"))
    right  = geom.add_surface(mc.XPlane(x0=L,     name="right",  boundary="reflective"))
    bottom = geom.add_surface(mc.YPlane(y0=0.0,   name="bottom", boundary="reflective"))
    top    = geom.add_surface(mc.YPlane(y0=L,     name="top",    boundary="reflective"))

    # ===============================================================
    # 2. AXIAL Z-PLANES
    # ===============================================================
    z_planes = []
    dz = H / N_axial

    for k in range(N_axial + 1):
        z0 = k * dz
        z_planes.append(geom.add_surface(mc.ZPlane(z0=z0, name=f"z_plane_{k}", boundary="reflective" if (k==0 or k==N_axial) else "transmissive")))

    # ===============================================================
    # 3. PIN RADIAL STRUCTURE (RADII + MATERIALS)
    # ===============================================================
    assert Nf > 0 and Nm >= 0

    if Nm > 0:
        radii = [R + 1.5*R*(Nm-n)/Nm for n in range(Nm)] + [R - 0.8*R/Nf*n for n in range(Nf)]
        mat_radii = ['moderator' for _ in range(Nm)] + ['fuel' for _ in range(Nf)]
    else:
        # no moderator rings, only fuel
        radii = [R - 0.8*R/Nf*n for n in range(Nf)]
        mat_radii = ['fuel' for _ in range(Nf)]
    
    vol_pincell_dz = np.pi * radii[0]**2 * dz

    # ===============================================================
    # 4. GLOBAL X/Y PLANES THROUGH PIN CENTERS
    # ===============================================================
    x_planes = []
    y_planes = []
    pin_centers_x = []
    pin_centers_y = []

    for i in range(Nx):
        x = L * (3 + 6*i) / 18.0
        pin_centers_x.append(x)
        x_planes.append(geom.add_surface(mc.XPlane(x0=x, name=f"x_plane_{i}")))

    for j in range(Ny):
        y = L * (3 + 6*j) / 18.0
        pin_centers_y.append(y)
        y_planes.append(geom.add_surface(mc.YPlane(y0=y, name=f"y_plane_{j}")))

    # Line coordinates for tile volumes
    x_coords = [0.0] + pin_centers_x + [L]
    y_coords = [0.0] + pin_centers_y + [L]

    # ===============================================================
    # 5. BUILD 3D PINCELLS
    # ===============================================================
    pins = [[None for _ in range(Nx)] for _ in range(Ny)]

    for j in range(Ny):         # y index (0=bottom,...)
        for i in range(Nx):     # x index (0=left,...)
            xc = pin_centers_x[i]
            yc = pin_centers_y[j]

            if bowing is not None:
                Ax, Ay, Bx, By = bowing[j][i]
                pin = mc.PinCell(xc=xc, yc=yc, radii=radii, materials=mat_radii,
                                Ax=Ax, Ay=Ay, Bx=Bx, By=By, name=f"pin")
            else:
                pin = mc.PinCell(xc=xc, yc=yc, radii=radii, materials=mat_radii, name=f"pin")
            pin.attach_planes(x_plane=x_planes[i], y_plane=y_planes[j], z_planes=z_planes)
            pin.build(geom=geom, N_groups=ngroups)
            
            pins[j][i] = pin

    # ===============================================================
    # 6. BUILD 3D MODERATOR TILES
    # ===============================================================
    moderator_tiles = [[[None for _ in range(Nx+1)] for _ in range(Ny+1)] for _ in range(N_axial)]

    for k in range(N_axial):
        z_bot = z_planes[k]
        z_top = z_planes[k + 1]
        for j_mod in range(Ny+1):
            for i_mod in range(Nx+1):

                surfaces   = []
                halfspaces = []

                # Lateral boundaries
                sW = left if i_mod == 0 else x_planes[i_mod-1]
                sE = right if i_mod == Nx else x_planes[i_mod]
                sS = bottom if j_mod == 0 else y_planes[j_mod-1]
                sN = top if j_mod == Ny else y_planes[j_mod]

                surfaces += [sW, sE, sS, sN, z_bot, z_top]
                halfspaces += [+1, -1, +1, -1, +1, -1]

                dx = x_coords[i_mod+1] - x_coords[i_mod]
                dy = y_coords[j_mod+1] - y_coords[j_mod]
                vol_tile = dx * dy * dz

                mod_region = geom.add_region(
                    mc.Region(
                        region_id=None,
                        name=f"moderator_{i_mod}_{j_mod}_{k}",
                        material="moderator",
                        volume=vol_tile,
                        surfaces=surfaces,
                        halfspaces=halfspaces,
                        N_groups=ngroups
                    )
                )
                
                moderator_tiles[k][j_mod][i_mod] = mod_region

    # ===============================================================
    # 7. NEIGHBORS BETWEEN MODERATOR TILES (X/Y/Z PLANES)
    # ===============================================================
    
    # Lateral (x plane)
    for k in range(N_axial):
        for j in range(Ny+1):
            for i in range(Nx):
                s = x_planes[i]
                A = moderator_tiles[k][j][i]
                B = moderator_tiles[k][j][i+1]
                A.neighbors[s] = B
                B.neighbors[s] = A

    # Lateral (y plane)
    for k in range(N_axial):
        for i in range(Nx+1):
            for j in range(Ny):
                s = y_planes[j]
                A = moderator_tiles[k][j][i]
                B = moderator_tiles[k][j+1][i]
                A.neighbors[s] = B
                B.neighbors[s] = A
    
    # Vertical (z plane)
    for k in range(N_axial-1):
        for i in range(Nx+1):
            for j in range(Ny+1):
                s = z_planes[k+1]
                bot = moderator_tiles[k][j][i]
                top = moderator_tiles[k+1][j][i]
                bot.neighbors[s] = top
                top.neighbors[s] = bot

    # ===============================================================
    # 8. NEIGHBORS BETWEEN MODERATOR TILES AND PIN OUTER RINGS (OUTER CYL)
    # ===============================================================
    quadrant_to_tile_offset = {
        "bl": (0, 0),   # bottom-left tile index offset
        "br": (1, 0),
        "tl": (0, 1),
        "tr": (1, 1),
    }

    for j in range(Ny):       # pin grid y index
        for i in range(Nx):   # pin grid x index
            pin = pins[j][i]

            outer_ring = pin.ring_axial_quadrants[0]   # outer ring (radii[0])
            outer_cyl  = pin.cylinders[0]

            for k in range(N_axial):
                for quad, (dx_tile, dy_tile) in quadrant_to_tile_offset.items():
                    i_mod = i + dx_tile
                    j_mod = j + dy_tile

                    mod_region = moderator_tiles[k][j_mod][i_mod]
                    pin_region = outer_ring[k][quad]

                    mod_region.surfaces.append(outer_cyl)
                    mod_region.halfspaces.append(+1)  # outside cylinder

                    mod_region.neighbors[outer_cyl] = pin_region
                    pin_region.neighbors[outer_cyl] = mod_region

                    # NEW: actual bowed pin volume
                    V_disc_quad = pin.outer_disc_quadrant_volume[k][quad]
                    mod_region.volume -= V_disc_quad
                    # mod_region.volume -= vol_pincell_dz/4

    # ===============================================================
    # 9. FINALIZE (ASSIGN REGIONS ID AND nregions)
    # ===============================================================
    geom.finalize()
    
    return geom

################################################################################################################################
def plane_to_mesh(surf, xlim, ylim, zlim):
    """Create a rectangular mesh for a plane."""
    if isinstance(surf, mc.XPlane):
        x = surf.x0
        xx = np.array([[x, x],[x, x]])
        yy = np.array([[ylim[0], ylim[1]],[ylim[0], ylim[1]]])
        zz = np.array([[zlim[0], zlim[0]],[zlim[1], zlim[1]]])
    elif isinstance(surf, mc.YPlane):
        y = surf.y0
        yy = np.array([[y, y],[y, y]])
        xx = np.array([[xlim[0], xlim[1]],[xlim[0], xlim[1]]])
        zz = np.array([[zlim[0], zlim[0]],[zlim[1], zlim[1]]])
    elif isinstance(surf, mc.ZPlane):
        z = surf.z0
        zz = np.array([[z, z],[z, z]])
        xx = np.array([[xlim[0], xlim[1]],[xlim[0], xlim[1]]])
        yy = np.array([[ylim[0], ylim[1]],[ylim[0], ylim[1]]])
    else:
        return None
    return pv.StructuredGrid(xx, yy, zz)

###########
def cylinder_to_mesh(surf, zlim, resolution=100):
    """Create a finite vertical cylinder mesh."""
    h = zlim[1] - zlim[0]
    cyl = pv.Cylinder(center=(surf.xc, surf.yc, zlim[0] + 0.5*h),
                      direction=(0,0,1),
                      radius=surf.R,
                      height=h,
                      resolution=resolution)
    return cyl

###########
def ray_to_mesh(plotter, ray_x, ray_y, ray_z, color):
    """When saving screenshot, line_width=8 and point_size=32"""

    pts = np.column_stack([ray_x, ray_y, ray_z])

    # Add ray polyline
    poly_line = pv.PolyData(pts)
    poly_line.lines = np.hstack([[pts.shape[0], *range(pts.shape[0])]])
    plotter.add_mesh(poly_line, color=color, line_width=4)
    
    # Add point markers
    points = pv.PolyData(pts)
    plotter.add_mesh(points, color=color, point_size=16, render_points_as_spheres=True)

###########
def bowed_cylinder_to_mesh_tube(surf, zlim, n_segments=150, n_radial=50):
    """Create a mesh for a bowed cylinder."""

    """ OLD!!! """
    z0, z1 = zlim
    zs = np.linspace(z0, z1, n_segments)

    # Centerline
    pts = []
    for z in zs:
        xc, yc = surf.center(z)
        pts.append([xc, yc, z])

    pts = np.array(pts)

    # Create a polyline for the centerline
    poly = pv.Spline(pts, n_segments)

    # Create a tube around the centerline
    tube = poly.tube(radius=surf.R, n_sides=n_radial)

    return tube

###########
def bowed_cylinder_to_mesh(surf, n_z=80, n_theta=120):
    zs = np.linspace(0, surf.H, n_z)
    thetas = np.linspace(0, 2*np.pi, n_theta)

    X = np.zeros((n_z, n_theta))
    Y = np.zeros((n_z, n_theta))
    Z = np.zeros((n_z, n_theta))

    for i, z in enumerate(zs):
        xc, yc = surf.center(z)
        for j, th in enumerate(thetas):
            X[i,j] = xc + surf.R*np.cos(th)
            Y[i,j] = yc + surf.R*np.sin(th)
            Z[i,j] = z

    return pv.StructuredGrid(X, Y, Z)

###########
def plot_geometry_pyvista(geom, rays=None, zlim=None, plot_png=False, add_id=False, opacity=0.10, filename="Geometry_pyvista.png"):
    
    # Determine bounds
    xs, ys = [], []
    for s in geom.surfaces:
        if isinstance(s, mc.XPlane):
            xs.append(s.x0)
        if isinstance(s, mc.YPlane):
            ys.append(s.y0)
        if isinstance(s, mc.ZCylinder):
            xs.extend([s.xc - s.R, s.xc + s.R])
            ys.extend([s.yc - s.R, s.yc + s.R])
        if isinstance(s, mc.ZCylinderBowed):
            xs.append(s.xc0 - (s.R + abs(s.Ax)))
            xs.append(s.xc0 + (s.R + abs(s.Ax)))
            ys.append(s.yc0 - (s.R + abs(s.Ay)))
            ys.append(s.yc0 + (s.R + abs(s.Ay)))

    xlim = (min(xs), max(xs))
    ylim = (min(ys), max(ys))
    if zlim is None:
        z_planes = [s.z0 for s in geom.surfaces if isinstance(s, mc.ZPlane)]
        zlim = (min(z_planes), max(z_planes))
    
    xmin, xmax = xlim
    ymin, ymax = ylim
    zmin, zmax = zlim

    # Create plotter
    plotter = pv.Plotter(off_screen=plot_png)
    
    # Draw surfaces
    for s in geom.surfaces:
        if isinstance(s, (mc.XPlane, mc.YPlane, mc.ZPlane)):
            mesh = plane_to_mesh(s, xlim, ylim, zlim)
            plotter.add_mesh(mesh, color="lightgray", opacity=0.05)
        
        if isinstance(s, mc.ZCylinder):
            mesh = cylinder_to_mesh(s, zlim)
            plotter.add_mesh(mesh, color="yellow", opacity=opacity)
        
        if isinstance(s, mc.ZCylinderBowed):
            # mesh = bowed_cylinder_to_mesh(s, zlim)
            mesh = bowed_cylinder_to_mesh(s)
            plotter.add_mesh(mesh, color="orange", opacity=opacity)

    # Draw rays (optional)
    if rays is not None:
        for (ray_x, ray_y, ray_z) in rays:
            color = np.random.rand(3)
            ray_to_mesh(plotter, ray_x, ray_y, ray_z, color)

    # Add region ID (optional)
    if add_id:
        for r in geom.regions:
            pts = []
            for _ in range(200):
                xx = np.random.uniform(xmin, xmax)
                yy = np.random.uniform(ymin, ymax)
                zz = np.random.uniform(zmin, zmax)
                if r.contains(xx, yy, zz):
                    pts.append((xx, yy, zz))

            if not pts:
                continue

            pts = np.array(pts)
            xc, yc, zc = pts.mean(axis=0)

            # --- small cube marker ---
            cube = pv.Cube(center=(xc, yc, zc),
                           x_length=0.07,
                           y_length=0.07,
                           z_length=0.07)
            plotter.add_mesh(cube, color="red", opacity=0.40)

            # --- ID label ---
            plotter.add_point_labels(
                points=np.array([[xc, yc, zc]]),
                labels=[str(r.id)],
                font_size=10,
                text_color="white",
                shape_opacity=0.3
            )

    # plotter.view_xy()
    # plotter.view_xz()
    plotter.show_bounds(grid='back')
    plotter.add_axes()
    
    if plot_png:
        plotter.render()
        plotter.screenshot(filename, window_size=(2000, 2000), scale=1.0)
        print(f"[pyvista] Saved PNG -> {filename}")
    else:
        plotter.show()

################################################################################################################################
def show_regions_pyvista(geom, resolution=40, opacity=0.2, show_ids=True):
    plotter = pv.Plotter()

    # ---------------------------------------------------------
    # Compute bounding box of geometry
    # ---------------------------------------------------------
    xs, ys, zs = [], [], []
    for s in geom.surfaces:
        if hasattr(s, "x0"):
            xs.append(s.x0)
        if hasattr(s, "y0"):
            ys.append(s.y0)
        if hasattr(s, "z0"):
            zs.append(s.z0)
        if isinstance(s, mc.ZCylinder):
            xs.extend([s.xc - s.R, s.xc + s.R])
            ys.extend([s.yc - s.R, s.yc + s.R])
        if isinstance(s, mc.ZCylinderBowed):
            xs.append(s.xc0 - (s.R + abs(s.Ax)))
            xs.append(s.xc0 + (s.R + abs(s.Ax)))
            ys.append(s.yc0 - (s.R + abs(s.Ay)))
            ys.append(s.yc0 + (s.R + abs(s.Ay)))

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    z_planes = [s.z0 for s in geom.surfaces if isinstance(s, mc.ZPlane)]
    zmin, zmax = min(z_planes), max(z_planes)

    # ---------------------------------------------------------
    # Sample region map in 3D for visualization
    # ---------------------------------------------------------
    Xs = np.linspace(xmin, xmax, resolution)
    Ys = np.linspace(ymin, ymax, resolution)
    Zs = np.linspace(zmin, zmax, resolution)

    for r in geom.regions:
        # find a centroid by sampling
        pts = []
        for _ in range(500):
            x = np.random.uniform(xmin, xmax)
            y = np.random.uniform(ymin, ymax)
            z = np.random.uniform(zmin, zmax)
            if r.contains(x, y, z):
                pts.append((x, y, z))

        if len(pts) == 0:
            continue

        pts = np.array(pts)
        xc, yc, zc = pts.mean(axis=0)

        # ---------------------------------------------------------
        # Make a visible marker (small rectangular box)
        # ---------------------------------------------------------
        box = pv.Cube(center=(xc, yc, zc), x_length=0.05, y_length=0.05, z_length=0.05)
        plotter.add_mesh(box, color=np.random.rand(3), opacity=opacity)

        # ---------------------------------------------------------
        # Add region ID as label
        # ---------------------------------------------------------
        if show_ids:
            plotter.add_point_labels(
                points=np.array([[xc, yc, zc]]),
                labels=[str(r.id)],
                point_size=0,
                text_color="white",
                font_size=11,
                shape_opacity=0.25
            )

    plotter.show_bounds()
    plotter.add_axes()
    plotter.show()

################################################################################################################################
def test_geometry_build(L, H, R, Nm, Nf, Nx, Ny, N_axial, ngroups):
    geom = build_geometry_lattice(L, H, R, Nm, Nf, Nx, Ny, N_axial, ngroups)
    assert geom.nregions > 0
    assert len(geom.surfaces) > 0

###########
def test_region_contains_no_overlap(L, H, R, Nm, Nf, Nx, Ny, N_axial):
    """Ensure no point belongs to more than one region."""
    geom = build_geometry_lattice(L, H, R, Nm, Nf, Nx, Ny, N_axial)

    for _ in range(3000):
        x = np.random.uniform(0, L)
        y = np.random.uniform(0, L)
        z = np.random.uniform(0, 1.0)

        hits = []
        for r in geom.regions:
            if r.contains(x, y, z):
                hits.append(r.id)

        # Either one region or none (if point lands on a boundary)
        assert len(hits) <= 1

###########
def test_region_neighbor_completeness(L, H, R, Nm, Nf, Nx, Ny, N_axial):
    """For every region, every surface must map to a neighbor OR boundary is reflective/vacuum."""
    geom = build_geometry_lattice(L, H, R, Nm, Nf, Nx, Ny, N_axial)

    for r in geom.regions:
        for surf in r.surfaces:
            # If not provided, it must be a boundary type
            if surf not in r.neighbors:
                assert surf.boundary in ("reflective", "vacuum")

###########
def test_graph_connectivity(L, H, R, Nm, Nf, Nx, Ny, N_axial):
    """The region adjacency graph should be fully connected."""
    geom = build_geometry_lattice(L, H, R, Nm, Nf, Nx, Ny, N_axial)

    visited = set()
    stack = [geom.regions[0]]

    while stack:
        r = stack.pop()
        if r in visited:
            continue
        visited.add(r)
        for neigh in r.neighbors.values():
            if neigh not in visited:
                stack.append(neigh)

    assert len(visited) == geom.nregions, "Geometry graph is not fully connected"

###########
def test_pin_to_moderator_connectivity(L, H, R, Nm, Nf, Nx, Ny, N_axial):
    """Check that each pin outer quadrant maps to a moderator neighbor."""
    geom = build_geometry_lattice(L, H, R, Nm, Nf, Nx, Ny, N_axial)

    pins = [r for r in geom.regions if "pin" in r.name]
    for r in pins:
        # Find outer cylinder in its surfaces
        outer_cyls = [s for s, h in zip(r.surfaces, r.halfspaces)
                      if isinstance(s, mc.ZCylinder) and h == -1]
        assert len(outer_cyls) >= 1
        outer = outer_cyls[0]

        # Must have neighbor
        assert outer in r.neighbors

################################################################################################################################