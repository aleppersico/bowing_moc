import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
from matplotlib.colors import BoundaryNorm
from dataclasses import dataclass

EPS = 1e-10

################################################################################################################################
class Surface:
    """Base class for all geometric surfaces."""
    def __init__(self, name="surface", boundary="transmissive"):
        self.name = name
        self.boundary = boundary    # 'transmissive' or 'reflective' or 'vacuum'

    def distance(self, x, y, z, mu_x, mu_y, mu_z):
        raise NotImplementedError
        
    def sense(self, x, y, z):
        """Returns +1 if (x,y,z) is on the positive side of the surface, else -1."""
        raise NotImplementedError

################################################################################################################################
class XPlane(Surface):
    """Plane: x = const."""
    def __init__(self, x0, name="x-plane", boundary="transmissive"):
        self.x0 = x0
        super().__init__(name, boundary)

    def distance(self, x, y, z, mu_x, mu_y, mu_z):
        if abs(mu_x) < EPS: 
            return math.inf
        s = (self.x0 - x) / mu_x
        return s if s > EPS else math.inf

    def sense(self, x, y, z):
        return 1 if x > self.x0 else -1

################################################################################################################################
class YPlane(Surface):
    """Plane: y = const."""
    def __init__(self, y0, name="y-plane", boundary="transmissive"):
        self.y0 = y0
        super().__init__(name, boundary)

    def distance(self, x, y, z, mu_x, mu_y, mu_z):
        if abs(mu_y) < EPS: 
            return math.inf
        s = (self.y0 - y) / mu_y
        return s if s > EPS else math.inf

    def sense(self, x, y, z):
        return 1 if y > self.y0 else -1

################################################################################################################################
class ZPlane(Surface):
    """Plane: z = const."""
    def __init__(self, z0, name="z-plane", boundary="transmissive"):
        self.z0 = z0
        super().__init__(name, boundary)

    def distance(self, x, y, z, mu_x, mu_y, mu_z):
        if abs(mu_z) < EPS: 
            return math.inf
        s = (self.z0 - z) / mu_z
        return s if s > EPS else math.inf

    def sense(self, x, y, z):
        return 1 if z > self.z0 else -1

################################################################################################################################
class ZCylinder(Surface):
    """Vertical cylinder (// to z-axis): (x - xc)^2 + (y - yc)^2 = R^2"""
    def __init__(self, xc, yc, R, name="z-cylinder", boundary="transmissive"):
        self.xc = xc
        self.yc = yc
        self.R = R
        super().__init__(name, boundary)

    def distance(self, x, y, z, mu_x, mu_y, mu_z):
        
        a = mu_x**2 + mu_y**2
        b = 2*mu_x*(x-self.xc) + 2*mu_y*(y-self.yc)
        c = (x-self.xc)**2 + (y-self.yc)**2 - self.R**2
        D = b**2 - 4*a*c

        if a < EPS:     # if mu_x = mu_y = 0 (pure axial direction)
            return math.inf
        if D < 0:       # no real solutions
            return math.inf
        
        sqrtD = math.sqrt(D)
        s1 = (-b - sqrtD) / (2*a)
        s2 = (-b + sqrtD) / (2*a)

        candidates = [s for s in (s1, s2) if s > EPS]
        return min(candidates) if candidates else math.inf

    def sense(self, x, y, z):
        """Return +1 if outside circle, -1 if inside."""
        f = (x - self.xc)**2 + (y - self.yc)**2 - self.R**2
        return 1 if f > 0 else -1

################################################################################################################################
class ZCylinderBowed(Surface):
    """Vertical cylinder bowed by a buckling Bx, By"""
    def __init__(self, xc0, yc0, R, H, Bx, By, Ax, Ay, name="z-cylinder-bowed", boundary="transmissive"):
        self.xc0 = xc0
        self.yc0 = yc0
        self.R = R
        self.H = H
        self.Bx = Bx
        self.By = By
        self.Ax = Ax
        self.Ay = Ay
        super().__init__(name, boundary)
    
    def center(self, z):
        xc = self.xc0 + self.Ax * math.sin(self.Bx * math.pi * z / self.H)
        yc = self.yc0 + self.Ay * math.sin(self.By * math.pi * z / self.H)
        return xc, yc

    def F(self, s, x, y, z, mu_x, mu_y, mu_z):
        x_s = x + s*mu_x
        y_s = y + s*mu_y
        z_s = z + s*mu_z
        xc, yc = self.center(z_s)
        return (x_s - xc)**2 + (y_s - yc)**2 - self.R*self.R

    def dF(self, s, x, y, z, mu_x, mu_y, mu_z):
        x_s = x + s*mu_x
        y_s = y + s*mu_y
        z_s = z + s*mu_z
        xc, yc = self.center(z_s)

        dx = x_s - xc
        dy = y_s - yc

        dxc_dz = self.Ax * self.Bx * math.pi / self.H * math.cos(self.Bx * math.pi * z_s / self.H)
        dyc_dz = self.Ay * self.By * math.pi / self.H * math.cos(self.By * math.pi * z_s / self.H)

        return 2*(dx*mu_x + dy*mu_y) - 2*(dx*dxc_dz + dy*dyc_dz)*mu_z
    
    # ---------------------------------------------------------
    # def distance(self, x, y, z, mu_x, mu_y, mu_z):
    #     """
    #     Hybrid distance:
    #     1) Try fast bracketed Newton (distance_A).
    #     2) If it fails (returns inf), try global-scan method (distance_B).
    #     3) If both fail, return math.inf (true miss).
    #     """

        # First: fast, local method
        # sA = self._distance_A(x, y, z, mu_x, mu_y, mu_z)

        # return sA
        # if math.isfinite(sA) and sA > EPS:
        #     return sA

        # # Fallback: robust global scan
        # sB = self._distance_B(x, y, z, mu_x, mu_y, mu_z)
        # return sB

    
    # ---------------------------------------------------------
    def distance(self, x, y, z, mu_x, mu_y, mu_z):

        # =========================================================
        # 0. Handle vertical rays: if ~vertical, use small initial guess
        # =========================================================
        if abs(mu_x) < EPS and abs(mu_y) < EPS:
            # Try small steps until sign change shows up
            s_lo, s_hi = 0.0, 1e-6
            F_lo = self.F(s_lo, x, y, z, mu_x, mu_y, mu_z)
            F_hi = self.F(s_hi, x, y, z, mu_x, mu_y, mu_z)

            # Expand interval until sign change OR until limit
            while F_lo * F_hi > 0 and s_hi < 5*self.R:
                s_lo = s_hi
                s_hi *= 2.0
                F_hi = self.F(s_hi, x, y, z, mu_x, mu_y, mu_z)

            if F_lo * F_hi > 0:
                return math.inf  # no hit vertically

            # go to bisection
            return self._bisection(x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi)

        # =========================================================
        # 1. Initial guess (unbowed cylinder at this z)
        # =========================================================
        xc_z, yc_z = self.center(z)
        a = mu_x**2 + mu_y**2

        if a < EPS:
            return math.inf

        b = 2*mu_x*(x-xc_z) + 2*mu_y*(y-yc_z)
        c = (x-xc_z)**2 + (y-yc_z)**2 - self.R**2
        D = b*b - 4*a*c

        s_guess = math.inf
        if D > 0:
            sqrtD = math.sqrt(D)
            s1 = (-b - sqrtD)/(2*a)
            s2 = (-b + sqrtD)/(2*a)
            candidates = [s for s in (s1,s2) if s > EPS]
            if candidates:
                s_guess = min(candidates)

        # If still infinity, try small positive start
        if not math.isfinite(s_guess):
            s_guess = 1e-6
        
        # print("s_guess = ",s_guess)

        # =========================================================
        # 2. Identify local bracket around guess
        # =========================================================
        s_lo = max(0.0, 0.5*s_guess)
        s_hi = max(1e-6, 1.1*s_guess)

        F_lo = self.F(s_lo, x, y, z, mu_x, mu_y, mu_z)
        F_hi = self.F(s_hi, x, y, z, mu_x, mu_y, mu_z)

        # print(f"s_lo = {s_lo} -> F_lo = {F_lo}")
        # print(f"s_hi = {s_hi} -> F_hi = {F_hi}")

        # Expand outward until sign change or too far
        limit = 5*self.R
        while F_lo * F_hi > 0 and s_hi < limit:
            s_lo = s_hi
            F_lo = F_hi
            s_hi *= 2.0
            F_hi = self.F(s_hi, x, y, z, mu_x, mu_y, mu_z)
            # print(f"s_lo = {s_lo} -> F_lo = {F_lo}")
            # print(f"s_hi = {s_hi} -> F_hi = {F_hi}")
        
        # If outward search didn't work, try inward expansion search
        if F_lo * F_hi > 0:
            s_lo = 1e-12
            s_hi = s_guess
            F_lo = self.F(s_lo, x, y, z, mu_x, mu_y, mu_z)
            F_hi = self.F(s_hi, x, y, z, mu_x, mu_y, mu_z)
            while F_lo * F_hi > 0 and s_hi > EPS:
                s_hi = 0.5*s_hi
                F_hi = self.F(s_hi, x, y, z, mu_x, mu_y, mu_z)
            if F_lo * F_hi > 0:
                return math.inf

        # If still no sign change → assume miss
        if F_lo * F_hi > 0:
            return math.inf

        # =========================================================
        # 3. Newton iterations WITHIN the bracket
        # =========================================================
        s = s_guess
        for _ in range(6):
            F_s = self.F(s, x, y, z, mu_x, mu_y, mu_z)
            dF_s = self.dF(s, x, y, z, mu_x, mu_y, mu_z)

            # If derivative small → fallback
            if abs(dF_s) < EPS:
                return self._bisection(x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi)

            s_new = s - F_s/dF_s

            # Enforce bracket
            if not (s_lo <= s_new <= s_hi):
                return self._bisection(x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi)

            # Early stop
            if abs(s_new - s) < EPS:
                return s_new if s_new > EPS else math.inf

            s = s_new

        # Newton did not converge → bisection
        return self._bisection(x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi)
    
    def _distance_B(self, x, y, z, mu_x, mu_y, mu_z):
        """
        Robust distance to a bowed cylinder along ray (x,y,z) + s*(mu_x,mu_y,mu_z).
        Uses:
        1) global exponential scan in s to find a bracket [s_lo, s_hi]
            with sign change in F(s)
        2) hybrid Newton + bisection to converge the root inside that bracket.

        Returns:
        s > 0 if intersection exists, otherwise math.inf
        """

        # Max distance to search along the ray (tunable)
        # With R ~ 0.4-0.6 cm, 20*R ~ 8-12 cm → more than enough within a pin cell
        limit = 25.0 * self.R

        # Evaluate F at s = 0
        F0 = self.F(0.0, x, y, z, mu_x, mu_y, mu_z)

        # If we're exactly on the surface, step slightly forward
        if abs(F0) < EPS:
            s0 = 1e-6
            F0 = self.F(s0, x, y, z, mu_x, mu_y, mu_z)
            if abs(F0) < EPS:
                # Pathologically starting on the surface & tangent: treat as no hit
                return math.inf
        else:
            s0 = 0.0

        s_prev = s0
        F_prev = F0

        # Start with a very small step; grow exponentially
        step = max(1e-4 * self.R, 1e-6)
        growth = 1.3
        max_steps = 200

        # ---------------------------------------------------------
        # 1) Global bracket search with exponential stepping
        # ---------------------------------------------------------
        for _ in range(max_steps):
            s_curr = s_prev + step
            if s_curr > limit:
                break

            F_curr = self.F(s_curr, x, y, z, mu_x, mu_y, mu_z)

            # If we land very close to the surface, accept it
            if abs(F_curr) < EPS and s_curr > EPS:
                return s_curr

            # Sign change → we have a bracket [s_prev, s_curr]
            if F_prev * F_curr < 0.0:
                s_lo = max(s_prev, EPS)
                s_hi = s_curr
                return self._find_root_in_bracket(
                    x, y, z, mu_x, mu_y, mu_z,
                    s_lo, s_hi
                )

            # Move on
            s_prev = s_curr
            F_prev = F_curr
            step *= growth

        # No sign change found up to 'limit' → treat as miss
        return math.inf

    # ---------------------------------------------------------
    # Helper: hybrid Newton + bisection within a known bracket
    # ---------------------------------------------------------
    def _find_root_in_bracket(self, x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi):
        """
        Given a bracket [s_lo, s_hi] with F(s_lo)*F(s_hi) < 0,
        refine the root using Newton inside the bracket, with
        fallback to pure bisection if needed.
        """

        F_lo = self.F(s_lo, x, y, z, mu_x, mu_y, mu_z)
        F_hi = self.F(s_hi, x, y, z, mu_x, mu_y, mu_z)

        # Safety: if bracket invalid for any reason, just do bisection-like fallback
        if F_lo * F_hi > 0.0:
            return self._bisection(x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi)

        # Start Newton from midpoint
        s = 0.5 * (s_lo + s_hi)

        for _ in range(8):  # a few Newton iterations
            F_s  = self.F(s, x, y, z, mu_x, mu_y, mu_z)
            dF_s = self.dF(s, x, y, z, mu_x, mu_y, mu_z)

            # If derivative is too small → break to bisection
            if abs(dF_s) < EPS:
                break

            s_new = s - F_s / dF_s

            # If outside bracket, stop Newton, use bisection
            if not (s_lo <= s_new <= s_hi):
                break

            # Check convergence
            if abs(s_new - s) < 1e-10:
                return s_new if s_new > EPS else math.inf

            # Update bracket using the new point
            F_new = self.F(s_new, x, y, z, mu_x, mu_y, mu_z)
            if F_lo * F_new < 0.0:
                s_hi = s_new
                F_hi = F_new
            else:
                s_lo = s_new
                F_lo = F_new

            s = s_new

        # If we exit the Newton loop, do a final bisection polish
        return self._bisection(x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi)

    # ---------------------------------------------------------
    # Standard bisection on [s_lo, s_hi], assuming sign change
    # ---------------------------------------------------------
    def _bisection(self, x, y, z, mu_x, mu_y, mu_z, s_lo, s_hi):
        F_lo = self.F(s_lo, x, y, z, mu_x, mu_y, mu_z)

        for _ in range(30):  # enough for ~1e-9 accuracy
            s_mid = 0.5 * (s_lo + s_hi)
            F_mid = self.F(s_mid, x, y, z, mu_x, mu_y, mu_z)

            if abs(F_mid) < EPS:
                return s_mid if s_mid > EPS else math.inf

            if F_lo * F_mid < 0.0:
                s_hi = s_mid
            else:
                s_lo = s_mid
                F_lo = F_mid

        s_final = 0.5 * (s_lo + s_hi)
        return s_final if s_final > EPS else math.inf

    def sense(self, x, y, z):
        """Return +1 if outside circle, -1 if inside."""
        xc, yc = self.center(z)
        f = (x - xc)**2 + (y - yc)**2 - self.R**2
        return 1 if f > 0 else -1
    
################################################################################################################################
class Region:
    """
    A 3D region defined by intersections of halfspaces:
        region = ⋂ (sense(surface_i) == halfspaces[i])

    * surfaces: list of Surface objects
    * halfspaces: list of +1/-1 (outside or inside)
    * neighbors: dictionary mapping Surface->Region
    """
    def __init__(self, region_id, name, material, volume, surfaces, halfspaces, N_groups=1):
        self.id = region_id
        self.name = name
        self.material = material
        self.volume = volume
        self.color = None
        
        # Geometry
        self.surfaces = surfaces
        self.halfspaces = halfspaces
        self.neighbors = {}   # surface -> neighbor region

        # Physics
        self.flux = np.ones(N_groups)
        self.source = np.zeros(N_groups)
        self.total_flux = 0.0

    def contains(self, x, y, z):
        """True if point is in this region."""
        for surface, hs in zip(self.surfaces, self.halfspaces):
            if surface.sense(x, y, z) != hs:
                return False
        return True

################################################################################################################################
class PinCell:
    """
    3D pin with concentric rings, each split into 4 quadrants and
    extruded over multiple axial layers defined by a list of ZPlane's.

    Geometry decomposition:
        - radial: rings given by `radii` (outermost first)
        - angular: 4 quadrants per ring: tl, tr, bl, br
        - axial: slabs between successive z-planes

    Data layout:
        self.ring_axial_quadrants[ring_i][kz][quad_name] -> Region
    """

    def __init__(self, xc, yc, radii, materials, name=None,
                 Ax=0.0, Ay=0.0, Bx=0.0, By=0.0, H=None):

        assert len(radii) == len(materials), \
            "radii and materials must have same length"

        self.xc = xc
        self.yc = yc
        self.radii = list(radii)
        self.materials = list(materials)
        self.name = name or f"pin({xc:.3f},{yc:.3f})"

        # Bowing parameters
        self.Ax = Ax
        self.Ay = Ay
        self.Bx = Bx
        self.By = By
        self.H = H

        # Planes attached later
        self.x_plane = None
        self.y_plane = None
        self.z_planes = None   # list of ZPlane objects, bottom -> top

        # Filled when build() is called
        self.cylinders = []              # list[ZCylinder], outer -> inner
        self.ring_axial_quadrants = []   # [ring][axial][quad] -> Region
        self.regions = []                # flat list of all Regions belonging to this pin

    def attach_planes(self, x_plane, y_plane, z_planes):
        self.x_plane = x_plane
        self.y_plane = y_plane
        self.z_planes = list(z_planes)
    
    def _center_at_z(self, z):
        """
        Return (xc(z), yc(z)) of the bowed pin centerline at height z.
        If no bowing, this is simply (self.xc, self.yc).
        """
        if (self.Ax, self.Ay, self.Bx, self.By) == (0.0, 0.0, 0.0, 0.0):
            return self.xc, self.yc

        # match ZCylinderBowed.center()
        xc = self.xc + self.Ax * math.sin(self.Bx * math.pi * z / self.H)
        yc = self.yc + self.Ay * math.sin(self.By * math.pi * z / self.H)
        return xc, yc

    def _quad_fraction_ring_z(self, ring_i, z, quad_name,
                              n_theta=64, n_r=16):
        """
        For ring index ring_i at height z, estimate the fraction of the
        annulus area that lies in quadrant quad_name (tl,tr,bl,br).
        Uses deterministic integration in polar coordinates.
        """

        # Outer / inner radius of this ring
        R_out = self.radii[ring_i]
        if ring_i < len(self.radii) - 1:
            R_in = self.radii[ring_i + 1]
        else:
            R_in = 0.0

        if R_out <= R_in:
            return 0.0

        # Annulus total area
        A_ring = math.pi * (R_out**2 - R_in**2)

        # local centerline at height z
        xc_z, yc_z = self._center_at_z(z)

        # global splitting planes
        x_split = self.x_plane.x0
        y_split = self.y_plane.y0

        # small quadrature in (r,theta)
        thetas = np.linspace(0.0, 2.0*math.pi, n_theta, endpoint=False)
        rs_edges = np.linspace(R_in, R_out, n_r+1)
        dr = rs_edges[1] - rs_edges[0]
        dtheta = 2.0*math.pi / n_theta

        A_quad = 0.0

        for ir in range(n_r):
            r_mid = 0.5 * (rs_edges[ir] + rs_edges[ir+1])
            for theta in thetas:
                # point in global coordinates
                x = xc_z + r_mid * math.cos(theta)
                y = yc_z + r_mid * math.sin(theta)

                # check quadrant
                if quad_name == "tl":
                    cond = (x < x_split) and (y > y_split)
                elif quad_name == "tr":
                    cond = (x > x_split) and (y > y_split)
                elif quad_name == "bl":
                    cond = (x < x_split) and (y < y_split)
                elif quad_name == "br":
                    cond = (x > x_split) and (y < y_split)
                else:
                    cond = False

                if cond:
                    # area element in polar: r dr dθ
                    A_quad += r_mid * dr * dtheta

        # fraction of annulus area
        return A_quad / A_ring if A_ring > 0.0 else 0.0

    def _quad_volume_ring_layer(self, ring_i, z_bot_val, z_top_val,
                                quad_name, n_z=16,
                                n_theta=64, n_r=16):
        """
        Compute volume in a single ring_i, axial slab [z_bot_val, z_top_val]
        and quadrant quad_name, by integrating over z.
        """

        # Outer / inner radius
        R_out = self.radii[ring_i]
        if ring_i < len(self.radii) - 1:
            R_in = self.radii[ring_i + 1]
        else:
            R_in = 0.0

        A_ring = math.pi * (R_out**2 - R_in**2)

        # z sampling
        zs = np.linspace(z_bot_val, z_top_val, n_z)
        fracs = np.zeros_like(zs)

        for i, z in enumerate(zs):
            fracs[i] = self._quad_fraction_ring_z(
                ring_i, z, quad_name,
                n_theta=n_theta, n_r=n_r
            )

        # V_quad = ∫ A_quad(z) dz ≈ ∫ A_ring * frac(z) dz = A_ring * ∫ frac(z) dz
        V_quad = A_ring * np.trapezoid(fracs, zs)
        return V_quad
    
    def build(self, geom, N_groups):
        
        # ---- sanity checks ----
        if self.x_plane is None or self.y_plane is None or self.z_planes is None:
            raise RuntimeError("PinCell.build(): x_plane, y_plane, and z_planes "
                               "must be attached via attach_planes() before calling build().")

        if len(self.z_planes) < 2:
            raise ValueError("Need at least two z-planes to define one axial layer.")
        
        bowed = (self.Ax, self.Ay, self.Bx, self.By) != (0.0, 0.0, 0.0, 0.0)

        n_rings = len(self.radii)
        n_axial = len(self.z_planes) - 1

        # Infer height H if not specified (for bowing)
        if self.H is None:
            z_bot = self.z_planes[0].z0
            z_top = self.z_planes[-1].z0
            self.H = z_top - z_bot

        # ---- 1) Create cylinders (outer -> inner) ----
        if not self.cylinders:
            for i, R in enumerate(self.radii):
                if bowed:
                    s = ZCylinderBowed(
                        xc0=self.xc,
                        yc0=self.yc,
                        R=R,
                        H=self.H,
                        Bx=self.Bx,
                        By=self.By,
                        Ax=self.Ax,
                        Ay=self.Ay,
                        name=f"{self.name}_cyl_{i}"
                    )
                else:
                    s = ZCylinder(
                        xc=self.xc,
                        yc=self.yc,
                        R=R,
                        name=f"{self.name}_cyl_{i}"
                    )
                
                # s = ZCylinderBowed(
                #     xc0=self.xc,
                #     yc0=self.yc,
                #     R=R,
                #     H=self.H,
                #     Bx=self.Bx,
                #     By=self.By,
                #     Ax=self.Ax,
                #     Ay=self.Ay,
                #     name=f"{self.name}_cyl_{i}"
                # )
                
                self.cylinders.append(geom.add_surface(s))

        # ---- 2) Precompute ring cross-sectional areas ----
        ring_areas = []
        for i in range(n_rings):
            R_out = self.radii[i]
            if i < n_rings - 1:
                R_in = self.radii[i + 1]
            else:
                R_in = 0.0
            ring_areas.append(math.pi * (R_out**2 - R_in**2))

        # ---- 3) Quadrant definitions in x-y ----
        quadrant_signs = {
            "tl": (-1, +1),  # x < xc, y > yc
            "tr": (+1, +1),  # x > xc, y > yc
            "bl": (-1, -1),  # x < xc, y < yc
            "br": (+1, -1),  # x > xc, y < yc
        }

        self.ring_axial_quadrants = []  # list of dicts: self.ring_axial_quadrants[ring_i][kz][quad_name] = Region
        self.regions = []               # flat list

        self.outer_disc_quadrant_volume = [ # Needed to correct volume of moderator tile (for each quadrant, each kz axial level)
            {quad: 0.0 for quad in quadrant_signs}
            for _ in range(n_axial)]

        # ---- 4) Build regions for each ring x axial-layer x quadrant ----
        
        for ring_i in range(n_rings):
            ring_layers = []    # list of dicts: ring_layers[kz][quad] = Region

            for kz in range(n_axial):
                z_bot = self.z_planes[kz]
                z_top = self.z_planes[kz + 1]
                dz = z_top.z0 - z_bot.z0

                # base ring volume (unbowed)
                R_out = self.radii[ring_i]
                if ring_i < n_rings - 1:
                    R_in = self.radii[ring_i + 1]
                else:
                    R_in = 0.0
                vol_ring_layer = math.pi * (R_out**2 - R_in**2) * dz

                layer_quads = {}

                # Calculate volume of bowed pin via quadrature
                for quad_name, (sx, sy) in quadrant_signs.items():
                    surfaces   = [z_bot, z_top, self.x_plane, self.y_plane]
                    halfspaces = [+1,    -1,    sx,           sy]

                    # Outer cylinder
                    outer_cyl = self.cylinders[ring_i]
                    surfaces.insert(0, outer_cyl)
                    halfspaces.insert(0, -1)   # inside outer cylinder

                    # Inner cylinder
                    if ring_i < n_rings - 1:
                        inner_cyl = self.cylinders[ring_i + 1]
                        surfaces.insert(1, inner_cyl)
                        halfspaces.insert(1, +1)   # outside inner cylinder

                    # Compute region volume (bowed or not)
                    if bowed:
                        vol_quad = self._quad_volume_ring_layer(
                            ring_i,
                            z_bot.z0, z_top.z0,
                            quad_name,
                            n_z=32, n_theta=512, n_r=32
                        )
                    else:
                        vol_quad = vol_ring_layer / 4.0

                    region = geom.add_region(
                        Region(
                            region_id=None,
                            name=f"{self.name}_ring{ring_i}_k{kz}_{quad_name}",
                            material=self.materials[ring_i],
                            volume=vol_quad,
                            surfaces=surfaces,
                            halfspaces=halfspaces,
                            N_groups=N_groups
                        )
                    )
                    
                    layer_quads[quad_name] = region
                    self.regions.append(region)

                    # Accumulate volume for moderator correction
                    self.outer_disc_quadrant_volume[kz][quad_name] += vol_quad
                
                ring_layers.append(layer_quads)
            self.ring_axial_quadrants.append(ring_layers)
                
            #     vol_ring_layer = ring_areas[ring_i] * dz

            #     layer_quads = {}

            #     for quad_name, (sx, sy) in quadrant_signs.items():
            #         surfaces   = [z_bot, z_top, self.x_plane, self.y_plane]
            #         halfspaces = [+1,    -1,    sx,           sy]

            #         # Outer cylinder
            #         outer_cyl = self.cylinders[ring_i]
            #         surfaces.insert(0, outer_cyl)
            #         halfspaces.insert(0, -1)   # inside outer cylinder

            #         # Inner cylinder
            #         if ring_i < n_rings - 1:
            #             inner_cyl = self.cylinders[ring_i + 1]
            #             surfaces.insert(1, inner_cyl)
            #             halfspaces.insert(1, +1)   # outside inner cylinder
                    
            #         region = geom.add_region(
            #             Region(
            #                 region_id=None,
            #                 name=f"{self.name}_ring{ring_i}_k{kz}_{quad_name}",
            #                 material=self.materials[ring_i],
            #                 volume=vol_ring_layer / 4.0,
            #                 surfaces=surfaces,
            #                 halfspaces=halfspaces,
            #                 N_groups=N_groups
            #             )
            #         )
                    
            #         layer_quads[quad_name] = region
            #         self.regions.append(region)
                
            #     ring_layers.append(layer_quads)
            # self.ring_axial_quadrants.append(ring_layers)
        
        # ---- 5) Set neighbors inside the pin ----

        # (i) Quadrant neighbors within the same ring & same axial layer
        for ring_i in range(n_rings):
            for kz in range(n_axial):
                rr = self.ring_axial_quadrants[ring_i][kz]

                # Across x-plane
                rr["tl"].neighbors[self.x_plane] = rr["tr"]
                rr["tr"].neighbors[self.x_plane] = rr["tl"]
                rr["bl"].neighbors[self.x_plane] = rr["br"]
                rr["br"].neighbors[self.x_plane] = rr["bl"]

                # across y-plane
                rr["tl"].neighbors[self.y_plane] = rr["bl"]
                rr["bl"].neighbors[self.y_plane] = rr["tl"]
                rr["tr"].neighbors[self.y_plane] = rr["br"]
                rr["br"].neighbors[self.y_plane] = rr["tr"]

        # (ii) Radial neighbors between rings via shared cylinders
        for ring_i in range(n_rings - 1):
            cyl = self.cylinders[ring_i + 1]
            for kz in range(n_axial):
                outer_layer = self.ring_axial_quadrants[ring_i][kz]
                inner_layer = self.ring_axial_quadrants[ring_i + 1][kz]
                for quad in quadrant_signs.keys():
                    outer_layer[quad].neighbors[cyl] = inner_layer[quad]
                    inner_layer[quad].neighbors[cyl] = outer_layer[quad]
        
        # (iii) Axial neighbors between layers via shared z-planes
        for ring_i in range(n_rings):
            for kz in range(n_axial - 1):
                z_int = self.z_planes[kz + 1]
                lower = self.ring_axial_quadrants[ring_i][kz]
                upper = self.ring_axial_quadrants[ring_i][kz + 1]
                for quad in quadrant_signs.keys():
                    lower[quad].neighbors[z_int] = upper[quad]
                    upper[quad].neighbors[z_int] = lower[quad]
        
        return self
        
    @property
    def n_rings(self):
        return len(self.radii)
    
    @property
    def n_axial(self):
        return len(self.z_planes) - 1 if self.z_planes is not None else 0

################################################################################################################################
class Geometry:
    """Holds surfaces and regions, provides region lookup and ray stepping in 3D."""
    def __init__(self):
        self.surfaces = []
        self.regions = []
        self.nregions: int = 0

    # ------------------------------------------------------------
    # Object registration
    # ------------------------------------------------------------
    def add_surface(self, s):
        self.surfaces.append(s)
        return s

    def add_region(self, r):
        self.regions.append(r)
        return r

    def assign_region_colors(self, seed=1234):
        np.random.seed(seed)
        for r in self.regions:
            r.color = np.random.rand(3)   # (R,G,B) in [0,1]

    def finalize(self):
        for i, r in enumerate(self.regions):
            r.id = i + 1
        self.nregions = len(self.regions)
        self.compute_bounds()
        self.assign_region_colors()

    # ------------------------------------------------------------
    # Again geometry
    # ------------------------------------------------------------
    def compute_bounds(self):

        xs = []
        ys = []
        zs = []

        for s in self.surfaces:
            if isinstance(s, XPlane):
                xs.append(s.x0)
            elif isinstance(s, YPlane):
                ys.append(s.y0)
            elif isinstance(s, ZPlane):
                zs.append(s.z0)
            elif isinstance(s, ZCylinder):
                xs.append(s.xc - s.R)
                xs.append(s.xc + s.R)
                ys.append(s.yc - s.R)
                ys.append(s.yc + s.R)
            elif isinstance(s, ZCylinderBowed):
                dx = s.R + abs(s.Ax)
                dy = s.R + abs(s.Ay)
                xs.append(s.xc0 - dx)
                xs.append(s.xc0 + dx)
                ys.append(s.yc0 - dy)
                ys.append(s.yc0 + dy)
            # optional: more surface types later

        if len(xs) == 0 or len(ys) == 0:
            raise RuntimeError("Geometry has no X/Y surfaces—cannot compute bounds.")

        self.xmin = min(xs)
        self.xmax = max(xs)

        self.ymin = min(ys)
        self.ymax = max(ys)

        if len(zs) > 0:
            self.zmin = min(zs)
            self.zmax = max(zs)
        else:
            # If no ZPlanes, assume 2D geometry z=[0,1]
            self.zmin = 0.0
            self.zmax = 1.0

    # ------------------------------------------------------------
    # Region lookup (point-in-region)
    # ------------------------------------------------------------
    def locate_region(self, x, y, z):
        """Return the region containing point (x,y,z), or None."""
        for r in self.regions:
            if r.contains(x, y, z):
                return r
        return None   # outside geometry

    # ------------------------------------------------------------
    # Ray stepping
    # ------------------------------------------------------------
    def step(self, region, x, y, z, mu_x, mu_y, mu_z, verbose=0):
        """
        Step a ray inside a region.

        Returns:
            next_region, x_new, y_new, z_new, hit_surface, distance
        """
        min_dist = math.inf
        hit_surface = None

        if verbose: print(f"\n --- STEP ---")
        for surf in region.surfaces:
            s = surf.distance(x, y, z, mu_x, mu_y, mu_z)
            if verbose:
                print(f"Distance to {surf} = {s} cm")
                if isinstance(surf, YPlane): print(f"YPlane.x0 = {surf.y0}")
            if EPS < s < min_dist:
                min_dist = s
                hit_surface = surf

        if hit_surface is None:
            return None, x, y, z, None, math.inf

        x_new = x + mu_x * min_dist
        y_new = y + mu_y * min_dist
        z_new = z + mu_z * min_dist

        next_region = region.neighbors.get(hit_surface, None)

        return next_region, x_new, y_new, z_new, hit_surface, min_dist

    # ------------------------------------------------------------
    # Geometry plot (2D slice at a given z)
    # ------------------------------------------------------------
    def plot_2D_xy(self, z_slice=0.0, ax=None, resolution=200, 
             show_regions=True, show_surfaces=True, 
             title="Geometry Slice", rays=None):
        """
        Plot a slice of the geometry (regions + surfaces + optional rays) at z = z_slice.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))

        # ---- Get bounding box ----
        xs, ys = [], []
        for surf in self.surfaces:
            if isinstance(surf, XPlane):
                xs.append(surf.x0)
            elif isinstance(surf, YPlane):
                ys.append(surf.y0)
            elif isinstance(surf, ZCylinder):
                xs.extend([surf.xc - surf.R, surf.xc + surf.R])
                ys.extend([surf.yc - surf.R, surf.yc + surf.R])
            elif isinstance(surf, ZCylinderBowed):
                xs.append(surf.xc0 - (surf.R + abs(surf.Ax)))
                xs.append(surf.xc0 + (surf.R + abs(surf.Ax)))
                ys.append(surf.yc0 - (surf.R + abs(surf.Ay)))
                ys.append(surf.yc0 + (surf.R + abs(surf.Ay)))

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        # ---- Plot region map (sampling) ----
        if show_regions:
            Nx = resolution
            Ny = resolution
            X = np.linspace(xmin, xmax, Nx)
            Y = np.linspace(ymin, ymax, Ny)

            # region id array
            region_map = np.full((Ny, Nx), -1, dtype=int)

            for iy, y in enumerate(Y):
                for ix, x in enumerate(X):
                    r = self.locate_region(x, y, z_slice)
                    if r is not None:
                        region_map[iy, ix] = r.id

            # for row in region_map:
            #     print(" ".join(f"{val:2d}" for val in row))

            cmap_array = np.vstack([r.color for r in self.regions])
            cmap = ListedColormap(cmap_array)
            cmap.set_bad(color="white")
            N = self.nregions
            bounds = np.arange(1, N+2) - 0.5
            norm = BoundaryNorm(bounds, ncolors=N)
            region_masked = np.ma.masked_outside(region_map, 1, N)

            ax.imshow(region_masked,
                      extent=[xmin, xmax, ymin, ymax],
                      origin='lower',
                      interpolation='nearest',
                      cmap=cmap,
                      norm=norm,)

        # ---- Plot surfaces ----
        if show_surfaces:
            for surf in self.surfaces:
                if isinstance(surf, XPlane):
                    ax.plot([surf.x0, surf.x0], [ymin, ymax], 'k-', lw=1.5)
                elif isinstance(surf, YPlane):
                    ax.plot([xmin, xmax], [surf.y0, surf.y0], 'k-', lw=1.5)
                elif isinstance(surf, ZCylinder):
                    circ = patches.Circle((surf.xc, surf.yc), surf.R, fill=False, color='black', lw=1.5)
                    ax.add_patch(circ)
                elif isinstance(surf, ZCylinderBowed):
                    xc_z, yc_z = surf.center(z_slice)
                    circ = patches.Circle((xc_z, yc_z), surf.R, fill=False, color='black', lw=1.5)
                    ax.add_patch(circ)

        # ---- Plot rays ----
        if rays is not None:
            for ray in rays:
                ray_x = ray[0]
                ray_y = ray[1]
                ax.plot(ray_x, ray_y, marker='o')

        # ---- Final formatting ----
        ax.set_aspect('equal')
        ax.set_title(f"{title} (z = {z_slice} cm)")
        ax.set_xlim(xmin - 0.1, xmax + 0.1)
        ax.set_ylim(ymin - 0.1, ymax + 0.1)
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Y (cm)")

    # ------------------------------------------------------------
    # Region field plot (2D slice at a given z)
    # ------------------------------------------------------------
    def plot_field_2D_xy(self, field, group=None, z_slice=EPS, resolution=300, title=None, ax=None, 
                      cmap='viridis', cbar_flag=True, cbar_set=np.nan, dgt=3, fontsize=8, show_surfaces=False):
        """
        Plot region-based scalar field on a z-slice: flux, source, etc.
        If cbar_flag=False, print the value at the region centroid.
        """

        # --------------------------------------------------------------
        # 1. Bounding box
        # --------------------------------------------------------------
        xs, ys = [], []
        for surf in self.surfaces:
            if isinstance(surf, XPlane):
                xs.append(surf.x0)
            elif isinstance(surf, YPlane):
                ys.append(surf.y0)
            elif isinstance(surf, ZCylinder):
                xs.extend([surf.xc - surf.R, surf.xc + surf.R])
                ys.extend([surf.yc - surf.R, surf.yc + surf.R])
            elif isinstance(surf, ZCylinderBowed):
                xs.append(surf.xc0 - (surf.R + abs(surf.Ax)))
                xs.append(surf.xc0 + (surf.R + abs(surf.Ax)))
                ys.append(surf.yc0 - (surf.R + abs(surf.Ay)))
                ys.append(surf.yc0 + (surf.R + abs(surf.Ay)))

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        # --------------------------------------------------------------
        # 2. Sample grid to get a region map
        # --------------------------------------------------------------
        Nx = resolution
        Ny = resolution
        X = np.linspace(xmin, xmax, Nx)
        Y = np.linspace(ymin, ymax, Ny)
        region_map = np.full((Ny, Nx), -1, dtype=int)

        for iy, y in enumerate(Y):
            for ix, x in enumerate(X):
                r = self.locate_region(x, y, z_slice)
                if r is not None:
                    region_map[iy, ix] = r.id
        
        # for row in region_map:
        #     print(" ".join(f"{val:2d}" for val in row))

        # --------------------------------------------------------------
        # 3. Build color map based on region values
        # --------------------------------------------------------------
        values = []
        region_value = {}
        for r in self.regions:
            if not isinstance(field, str):
                val = field[r.id-1]
            elif field in ["total_flux", "id", "track_length", "track_count"]:
                val = getattr(r, field)
            else:
                arr = getattr(r, field)
                if group is None:
                    raise ValueError(f"Field '{field}' requires group index.")
                val = arr[group]
            region_value[r.id] = val
            values.append(val)

        values = np.array(values)

        # Field map
        field_map = np.full_like(region_map, np.nan, dtype=float)
        for iy in range(Ny):
            for ix in range(Nx):
                rid = region_map[iy, ix]
                if rid >= 0:
                    field_map[iy, ix] = region_value[rid]
        
        # Color scale
        if np.isfinite(cbar_set):
            field_max = np.nanmax(np.abs(field_map-cbar_set))
            vmin = cbar_set - field_max
            vmax = cbar_set + field_max
        else:
            vmin = np.nanmin(field_map[np.isfinite(field_map)])
            vmax = np.nanmax(field_map[np.isfinite(field_map)])

        # --------------------------------------------------------------
        # 4. Plot
        # --------------------------------------------------------------
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))

        im = ax.imshow(field_map, origin='lower',
                        extent=[xmin, xmax, ymin, ymax],
                        cmap=cmap, vmin=vmin, vmax=vmax)

        if cbar_flag:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_aspect('equal')
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Y (cm)")
        ax.set_title(title if title else f"{field} (group={group}, z={z_slice}cm)")

        # --------------------------------------------------------------
        # 5. If no colorbar -> write value at region centroid
        # --------------------------------------------------------------
        
        if not cbar_flag:
            for r in self.regions:

                # --- Compute region centroid (simple sampling) ---
                # Sample fine grid inside bounding box and average coords
                # More robust than geometry-based intersection algebra
                mask = (region_map == r.id)
                if not np.any(mask):
                    continue

                iy_idx, ix_idx = np.where(mask)
                # convert pixel coords to actual x,y
                xs_pix = xmin + (ix_idx / (Nx - 1)) * (xmax - xmin)
                ys_pix = ymin + (iy_idx / (Ny - 1)) * (ymax - ymin)

                xc = xs_pix.mean()
                yc = ys_pix.mean()

                val = region_value[r.id]

                # Choose good text color
                norm = (val - vmin) / (vmax - vmin + 1e-20)
                color = "white" if norm < 0.14 else "black"

                ax.text(xc, yc, f"{val:.{dgt}f}",
                        ha="center", va="center",
                        color=color, fontsize=fontsize)
                
                # ax.text(xc, yc, f"{r.material[0]}-{r.id}",
                #         ha="center", va="center",
                #         color=color, fontsize=fontsize)
        
        # --------------------------------------------------------------
        # 6. Plot region boundaries (surfaces)
        # --------------------------------------------------------------
        if show_surfaces:
            for surf in self.surfaces:
                if isinstance(surf, XPlane):
                    ax.plot([surf.x0, surf.x0], [ymin, ymax], 'k-', lw=1.2)
                elif isinstance(surf, YPlane):
                    ax.plot([xmin, xmax], [surf.y0, surf.y0], 'k-', lw=1.2)
                elif isinstance(surf, ZCylinder):
                    circ = patches.Circle((surf.xc, surf.yc), surf.R, fill=False, color='black', lw=1.2)
                    ax.add_patch(circ)
                elif isinstance(surf, ZCylinderBowed):
                    xc_z, yc_z = surf.center(z_slice)
                    circ = patches.Circle((xc_z, yc_z), surf.R, fill=False, color='black', lw=1.2)
                    ax.add_patch(circ)
    
    # ------------------------------------------------------------
    # Geometry plot (2D slice at a given y)
    # ------------------------------------------------------------
    def plot_2D_xz(self, y_slice=None, ax=None, resolution=200,
               show_regions=True, show_surfaces=True,
               title="Geometry Slice", rays=None):

        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 6))

        # ---- Get bounding box ----
        xs, zs = [], []
        for surf in self.surfaces:
            if isinstance(surf, XPlane):
                xs.append(surf.x0)
            elif isinstance(surf, ZPlane):
                zs.append(surf.z0)
            elif isinstance(surf, ZCylinder):
                xs.extend([surf.xc - surf.R, surf.xc + surf.R])
                zs.extend([self.zmin, self.zmax])  # safe bounding
            elif isinstance(surf, ZCylinderBowed):
                xs.append(surf.xc0 - (surf.R + abs(surf.Ax)))
                xs.append(surf.xc0 + (surf.R + abs(surf.Ax)))
                zs.extend([self.zmin, self.zmax])

        xmin, xmax = min(xs), max(xs)
        zmin, zmax = min(zs), max(zs)

        if y_slice==None:
            y_slice = 0.5 * (self.ymin + self.ymax)

        # ---- Plot region map (sampling) ----
        if show_regions:
            Nx = resolution
            Nz = resolution

            X = np.linspace(xmin, xmax, Nx)
            Z = np.linspace(zmin, zmax, Nz)

            region_map = np.full((Nz, Nx), -1, dtype=int)

            for iz, z in enumerate(Z):
                for ix, x in enumerate(X):
                    r = self.locate_region(x, y_slice, z)
                    if r is not None:
                        region_map[iz, ix] = r.id
            
            # for row in region_map:
            #     print(" ".join(f"{val:2d}" for val in row))

            cmap_array = np.vstack([r.color for r in self.regions])
            cmap = ListedColormap(cmap_array)
            cmap.set_bad(color="white")
            N = self.nregions
            bounds = np.arange(1, N+2) - 0.5
            norm = BoundaryNorm(bounds, ncolors=N)
            region_masked = np.ma.masked_outside(region_map, 1, N)

            ax.imshow(region_masked,
                      extent=[xmin, xmax, zmin, zmax],
                      origin='lower',
                      interpolation='nearest',
                      cmap=cmap,
                      norm=norm,)

        # ---- Plot surfaces ----
        if show_surfaces:
            for surf in self.surfaces:
                if isinstance(surf, XPlane):
                    ax.plot([surf.x0, surf.x0], [zmin, zmax], 'k-', lw=1.3)
                elif isinstance(surf, ZPlane):
                    ax.plot([xmin, xmax], [surf.z0, surf.z0], 'k-', lw=1.3)
                elif isinstance(surf, ZCylinder):
                    dy = abs(y_slice - surf.yc)
                    if dy <= surf.R:
                        Rz = math.sqrt(surf.R**2 - dy*dy)
                        # ax.plot([surf.xc - Rz, surf.xc + Rz],
                        #         [0.5*(zmin+zmax), 0.5*(zmin+zmax)],
                        #         'o', color='black')
                elif isinstance(surf, ZCylinderBowed):

                    zs_plot = np.linspace(zmin, zmax, 200)
                    xs_plot = []

                    for z0 in zs_plot:
                        xc_z, yc_z = surf.center(z0)
                        dy = abs(y_slice - yc_z)
                        if dy <= surf.R:
                            Rz = math.sqrt(surf.R**2 - dy*dy)
                            xs_plot.append(xc_z - Rz)
                        else:
                            xs_plot.append(np.nan)

                    ax.plot(xs_plot, zs_plot, '-', color='black', lw=1.1)

                    # optional right-half
                    xs_plot = []
                    for z0 in zs_plot:
                        xc_z, yc_z = surf.center(z0)
                        dy = abs(y_slice - yc_z)
                        if dy <= surf.R:
                            Rz = math.sqrt(surf.R**2 - dy*dy)
                            xs_plot.append(xc_z + Rz)
                        else:
                            xs_plot.append(np.nan)

                    ax.plot(xs_plot, zs_plot, '-', color='black', lw=1.1)

        # ---- Plot rays ----
        if rays is not None:
            for ray in rays:
                ray_x, ray_y, ray_z = ray
                # keep only points with |y - y_slice| < tolerance
                mask = np.abs(ray_y - y_slice) < 1e-4
                ax.plot(ray_x[mask], ray_z[mask], 'o')

        # ---- Final formatting ----
        ax.set_aspect('equal')
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Z (cm)")
        ax.set_title(f"{title} (y = {y_slice} cm)")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(zmin, zmax)
    

    # ------------------------------------------------------------
    # Region field plot (2D slice at a given y)
    # ------------------------------------------------------------
    def plot_field_2D_xz(self, field, group=None, y_slice=0.0,
                     resolution=300, title=None, ax=None,
                     cmap='viridis', cbar_flag=True, cbar_set=np.nan,
                     dgt=3, fontsize=8, show_surfaces=False):

        # --------------------------------------------------------------
        # 1. BOUNDS
        # --------------------------------------------------------------
        xs, zs = [], []
        for surf in self.surfaces:
            if isinstance(surf, XPlane):
                xs.append(surf.x0)
            elif isinstance(surf, ZPlane):
                zs.append(surf.z0)
            elif isinstance(surf, ZCylinder):
                xs.extend([surf.xc - surf.R, surf.xc + surf.R])
                zs.extend([self.zmin, self.zmax])
            elif isinstance(surf, ZCylinderBowed):
                xs.append(surf.xc0 - (surf.R + abs(surf.Ax)))
                xs.append(surf.xc0 + (surf.R + abs(surf.Ax)))
                zs.extend([self.zmin, self.zmax])

        xmin, xmax = min(xs), max(xs)
        zmin, zmax = min(zs), max(zs)

        # --------------------------------------------------------------
        # 2. SAMPLE REGION MAP IN XZ
        # --------------------------------------------------------------
        Nx = resolution
        Nz = resolution
        X = np.linspace(xmin, xmax, Nx)
        Z = np.linspace(zmin, zmax, Nz)

        region_map = np.full((Nz, Nx), -1, dtype=int)

        for iz, z in enumerate(Z):
            for ix, x in enumerate(X):
                r = self.locate_region(x, y_slice, z)
                if r is not None:
                    region_map[iz, ix] = r.id

        # --------------------------------------------------------------
        # 3. BUILD FIELD VALUES
        # --------------------------------------------------------------
        values = []
        region_value = {}
        for r in self.regions:
            if not isinstance(field, str):
                val = field[r.id-1]
            elif field in ["total_flux", "id", "track_length", "track_count"]:
                val = getattr(r, field)
            else:
                arr = getattr(r, field)
                if group is None:
                    raise ValueError(f"Field '{field}' requires group index.")
                val = arr[group]

            region_value[r.id] = val
            values.append(val)

        values = np.array(values)

        field_map = np.full_like(region_map, np.nan, dtype=float)
        for iz in range(Nz):
            for ix in range(Nx):
                rid = region_map[iz, ix]
                if rid >= 0:
                    field_map[iz, ix] = region_value[rid]

        if np.isfinite(cbar_set):
            field_max = np.nanmax(np.abs(field_map - cbar_set))
            vmin = cbar_set - field_max
            vmax = cbar_set + field_max
        else:
            vmin = np.nanmin(field_map[np.isfinite(field_map)])
            vmax = np.nanmax(field_map[np.isfinite(field_map)])

        # --------------------------------------------------------------
        # 4. PLOT
        # --------------------------------------------------------------
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 6))

        im = ax.imshow(field_map, origin='lower',
                    extent=[xmin, xmax, zmin, zmax],
                    cmap=cmap, vmin=vmin, vmax=vmax)

        if cbar_flag:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_aspect('equal')
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Z (cm)")
        ax.set_title(title or f"{field} (group={group}, y={y_slice} cm)")

        # --------------------------------------------------------------
        # 5. OPTIONAL CENTROID LABELS
        # --------------------------------------------------------------
        if not cbar_flag:
            for r in self.regions:
                mask = (region_map == r.id)
                if np.any(mask):
                    iz_idx, ix_idx = np.where(mask)
                    xs_pix = xmin + (ix_idx / (Nx - 1)) * (xmax - xmin)
                    zs_pix = zmin + (iz_idx / (Nz - 1)) * (zmax - zmin)
                    xc = xs_pix.mean()
                    zc = zs_pix.mean()

                    val = region_value[r.id]
                    norm = (val - vmin) / (vmax - vmin + 1e-20)
                    txt_color = "white" if norm < 0.14 else "black"

                    ax.text(xc, zc, f"{val:.{dgt}f}",
                            ha="center", va="center",
                            color=txt_color, fontsize=fontsize)

        # --------------------------------------------------------------
        # 6. SURFACE OVERLAY
        # --------------------------------------------------------------
        if show_surfaces:
            for surf in self.surfaces:
                if isinstance(surf, XPlane):
                    ax.plot([surf.x0, surf.x0], [zmin, zmax], 'k-', lw=1.2)
                elif isinstance(surf, ZPlane):
                    ax.plot([xmin, xmax], [surf.z0, surf.z0], 'k-', lw=1.2)
                elif isinstance(surf, ZCylinderBowed):
                    zs_plot = np.linspace(zmin, zmax, 200)
                    xs_plot = []
                    for z0 in zs_plot:
                        xc_z, yc_z = surf.center(z0)
                        dy = abs(y_slice - yc_z)
                        if dy <= surf.R:
                            Rz = math.sqrt(surf.R*surf.R - dy*dy)
                            xs_plot.append(xc_z - Rz)
                        else:
                            xs_plot.append(np.nan)
                    ax.plot(xs_plot, zs_plot, 'k-', lw=1.1)

################################################################################################################################
@dataclass
class Ray:
    x0: float
    y0: float
    z0: float
    azimuthal: float
    mu_z: float
    # mu_x: float
    # mu_y: float

    @property
    def direction(self):
        mu_perp = math.sqrt(1 - self.mu_z**2)
        mu_x = mu_perp * math.cos(self.azimuthal)
        mu_y = mu_perp * math.sin(self.azimuthal)
        
        return mu_x, mu_y, self.mu_z

################################################################################################################################
class CrossSections:
    """
    Multi-group XS stored internally as:
        sigt[imat, g]
        siga[imat, g]
        sigf[imat, g]
        sigs[imat, gp, g]
        chi[imat, g]
        D[imat, g]
    
    Externally:
        XS["fuel"].sigt[g]   # works
    """

    def __init__(self, materials, ngroups):
        self.materials = list(materials)           # e.g. ["fuel", "moderator", "guide"]
        self.mat_to_idx = {m:i for i,m in enumerate(self.materials)}
        self.ngroups = ngroups
        self.nmat = len(self.materials)

        # Compact arrays
        self.sigt = np.zeros((self.nmat, ngroups))
        self.siga = np.zeros((self.nmat, ngroups))
        self.sigf = np.zeros((self.nmat, ngroups))
        self.sigs = np.zeros((self.nmat, ngroups, ngroups))
        self.chi  = np.zeros((self.nmat, ngroups))
        self.D    = np.zeros((self.nmat, ngroups))
    
    # For external acces: XS["fuel"].sigt[g]
    class _MatView:
        def __init__(self, xs, imat):
            self._xs = xs
            self._imat = imat

        @property
        def sigt(self): return self._xs.sigt[self._imat]
        @property
        def siga(self): return self._xs.siga[self._imat]
        @property
        def sigf(self): return self._xs.sigf[self._imat]
        @property
        def sigs(self): return self._xs.sigs[self._imat]
        @property
        def chi(self):  return self._xs.chi[self._imat]
        @property
        def D(self):    return self._xs.D[self._imat]

    def __getitem__(self, mat_name):
        return CrossSections._MatView(self, self.mat_to_idx[mat_name])
