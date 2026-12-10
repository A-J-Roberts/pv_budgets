import xarray as xr
import numpy as np
import gsw
import numpy.ma as ma
import sys
from xgcm import Grid
#from xgcm.autogenerate import generate_grid_ds
import matplotlib.pyplot as plt
#import narayanan_corrected.plot_topView_contourf as topView
import matplotlib.gridspec as gridspec
import cftime
import gc

def time_derivative(xarr, delta_t, timeax=None): # , delta_t = 86400.*5 not included to force an error if it is missing somewhere!
    xarr = xarr.transpose("time", ...)
    if timeax is None:
        timeax = xarr.time
    xarr_time_diff = np.full_like(xarr.values, np.nan)
    xarr_time_diff[1:-1] = (xarr.sel(time = timeax[2:]).values - xarr.sel(time = timeax[:-2]).values) / (2*delta_t)
    xarr_time_diff[0] = (xarr.isel(time=1) - xarr.isel(time=-2)) / (2*delta_t)
    xarr_time_diff[-1] = (xarr.isel(time=1) - xarr.isel(time=-2)) / (2*delta_t)
    print("NOTE: Assuming periodic time axis for time derivative calculation!!")
    return xr.DataArray(xarr_time_diff, coords= xarr.coords)

def date2num(date):
    return cftime.date2num(date, "s since 0001-01-01 00:00:00", calendar="360_day")
def num2date(num):
    return cftime.num2date(num, "s since 0001-01-01 00:00:00", calendar="360_day")



def compute_PV_terms_noWVEL(ds, grid, rho0=1035., g=9.81, return_full=False):
    omega = 2*np.pi / (86400)
    f = 2.* omega * np.sin(np.deg2rad(ds["Y"]))
    uvel = ds['UVEL']
    vvel = ds['VVEL']
    wvel = 0 * ds['WVEL']

    zeta = ((-grid.diff(ds['UVEL'] * ds.dxC, 'Y') + grid.diff(ds['VVEL'] * ds.dyC, 'X'))/ds.rAz).compute()

    salt = ds['SALT'].where(ds.Z > -ds.Depth).load()
    theta = ds['THETA'].where(ds.Z > -ds.Depth).load()

    pres_dbar = -ds.Z

    SA = gsw.SA_from_SP(salt, pres_dbar,  salt.XC, salt.YC).compute() 
    CT = gsw.CT_from_pt(SA, theta)
    sigma = gsw.sigma0(SA, CT) 

    omega_a_i = ( -grid.interp( grid.interp(grid.diff(vvel, "Z"), "Z") / (-ds.drS), ["Y"])).compute()
    omega_a_j = (grid.interp( grid.interp(grid.diff(uvel, "Z"), "Z")/ (-ds.drW), ["X"]) ).compute()
    omega_a_k = (f + grid.interp(zeta, ["X", "Y"])).compute()

    #################################################################################
    sigma_D_i = grid.interp(uvel, "X") * \
                 grid.interp(grid.diff(sigma, "X") / ds.dxC, "X") 

    sigma_D_j = grid.interp(vvel, "Y") * \
                   grid.interp(grid.diff(sigma, "Y")/ ds.dyC, "Y") 

    sigma_D_k = grid.interp(wvel, "Z") * \
                   grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drC)

    qz = ((-omega_a_k) * \
               grid.interp(grid.diff(sigma, "Z"), "Z") /(-ds.drC) ).compute() / rho0
    qz = qz.where(np.isfinite(qz) ) # make invalid values as NaN

    qh_i = -(grid.interp(grid.diff(sigma, axis="X") / ds.dxC, ["X"]) * omega_a_i).compute() / rho0
    qh_i = qh_i.where(np.isfinite(qh_i))

    qh_j = -(grid.interp(grid.diff(sigma, axis="Y") / ds.dyC, ["Y"]) * omega_a_j).compute() / rho0
    qh_j = qh_j.where(np.isfinite(qh_j))

    qh = qh_i + qh_j

    q_total = qh + qz
    #q_diff_t = time_derivative(q_total)
    #q_diff_t_intZ = grid.integrate(q_diff_t, "Z")

    sigma_diff_t = time_derivative(sigma)
    sigma_D_Dt = sigma_diff_t + sigma_D_i + sigma_D_j + sigma_D_k
    JB_i = sigma_D_Dt * omega_a_i
    JB_j = sigma_D_Dt * omega_a_j
    JB_k = sigma_D_Dt * omega_a_k

    JB_divergence_i = grid.interp((grid.diff(JB_i, "X") / ds.dxC), "X")
    JB_divergence_j = grid.interp((grid.diff(JB_j, "Y") / ds.dyC), "Y")
    JB_divergence_k = grid.interp((grid.diff(JB_k, "Z") ), "Z") / (-ds.drC)
    JB_divergence_k.load()
    JB_divergence_k[:,0,:,:] = JB_divergence_k[:,1,:,:]
    JB_divergence = JB_divergence_i + JB_divergence_j + JB_divergence_k

    JB_divergence_intZ = grid.integrate(JB_divergence, "Z")


    u_D_i = (grid.interp(uvel, "X") * grid.diff(uvel, "X") / grid.interp(ds.dxC, "X"))

    u_D_j = (grid.interp(vvel, "Y") * grid.interp(grid.diff(uvel, "Y"), ["X","Y"]) / grid.interp(ds.dyC, "Y"))

    u_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(uvel, "Z"), ["X","Z"]) / (-ds.drC))

    v_D_i = (grid.interp(uvel, "X") * grid.interp(grid.diff(vvel, "X") / grid.interp(ds.dxC, "Y"), ["X","Y"]))

    v_D_j = (grid.interp(vvel, "Y") * grid.diff(vvel, "Y") / grid.interp(ds.dyC, "Y"))

    v_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(vvel, "Z"), ["Y","Z"]) / (-ds.drC))


    w_D_i = 0#(grid.interp(uvel, "X") * grid.interp(grid.diff(wvel, "X"), ["Z", "X"]) / grid.interp(ds.dxC, "X"))

    w_D_j = 0#(grid.interp(vvel, "Y") * grid.interp(grid.diff(wvel, "Y"), ["Z", "Y"]) / grid.interp(ds.dyC, "Y"))

    w_D_k = 0#(grid.interp(wvel, "Z") * grid.diff(wvel, "Z") / (-ds.drC))

    u_d_t = time_derivative(uvel)
    v_d_t = time_derivative(vvel)
    w_d_t = 0#time_derivative(wvel)

    pres = ds["PHIHYD"].where(ds.Z > -ds.Depth)
    #pres = pres + pres_dbar*g

    p_div_i = grid.interp(grid.diff(pres, "X") / ds.dxC, "X")
    p_div_j = grid.interp(grid.diff(pres, "Y") / ds.dyC, "Y")
    #p_div_k = grid.interp(grid.diff(pres, "Z"), "Z") / (-ds.drC)

    #rho = ds.rho #gsw.rho(SA, CT, pres_dbar)
    #rho_prime = rho - rho0
    #phi = g * ds.Z
    #rho_x = grid.interp(grid.diff(rho, "X") / ds.dxC, "X")
    #rho_y = grid.interp(grid.diff(rho, "Y") / ds.dyC, "Y")
    #rho_z = grid.interp(grid.diff(rho, "Z"), "Z") / (-ds.drC)
    
    
    F_i = grid.interp(u_d_t, "X") + u_D_i + u_D_j + u_D_k - (f * grid.interp(vvel, "Y")) + p_div_i 
    F_j = grid.interp(v_d_t, "Y") + v_D_i + v_D_j + v_D_k + (f * grid.interp(uvel, "X")) + p_div_j 
    F_k = 0#grid.interp(w_d_t, "Z") + w_D_i + w_D_j + w_D_k + p_div_k + rho_prime/rho0*g # NOTE: g and nabla p are negative on RHS of NS equation, and are therefore positive here on the LHS

    sigma_x = grid.interp(grid.diff(sigma, "X") / ds.dxC, "X")
    sigma_y = grid.interp(grid.diff(sigma, "Y") / ds.dyC, "Y")
    sigma_z = grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drC)

    JF_i = F_j * sigma_z - F_k * sigma_y
    JF_j = -F_i * sigma_z + F_k * sigma_x
    JF_k = F_i * sigma_y - F_j * sigma_x
    JF_div_i = grid.interp(grid.diff(JF_i, "X") / ds.dxC, "X")
    JF_div_j = grid.interp(grid.diff(JF_j, "Y") / ds.dyC, "Y")
    JF_div_k = grid.interp(grid.diff(JF_k, "Z"), "Z") / (-ds.drC) 
    JF_div_k.load()
    JF_div_k[:,0,:,:] = JF_div_k[:,1,:,:] # backfill values from 1'th Z to 0'th Z level
    JF_divergence = JF_div_i + JF_div_j + JF_div_k
    JF_divergence_intZ = grid.integrate(JF_divergence, "Z")


    

    # Jtherm_i = rho_y * sigma_z - rho_z * sigma_y
    # Jtherm_j = -rho_x * sigma_z + rho_z * sigma_x
    # Jtherm_k = rho_x*sigma_y - rho_y * sigma_x

    # Jtherm_div_i = grid.interp(grid.diff(Jtherm_i, "X") / ds.dxC, "X")
    # Jtherm_div_j = grid.interp(grid.diff(Jtherm_j, "Y") / ds.dyC, "Y")
    # Jtherm_div_k = grid.interp(grid.diff(Jtherm_k, "Z"), "Z") / (-ds.drC)

    # Jtherm_divergence = (Jtherm_div_i + Jtherm_div_j + Jtherm_div_k) * phi / rho0
    # Jtherm_div_intZ = grid.integrate(Jtherm_divergence, "Z")

    Jadv_i = rho0 * q_total * grid.interp(uvel, "X")
    Jadv_j = rho0 * q_total * grid.interp(vvel, "Y")
    Jadv_k = rho0 * q_total * grid.interp(wvel, "Z")

    Jadv_div_i = grid.interp((grid.diff(Jadv_i, "X") / ds.dxC), "X")
    Jadv_div_j = grid.interp((grid.diff(Jadv_j, "Y") / ds.dyC), "Y")
    Jadv_div_k = grid.interp(grid.diff(Jadv_k, "Z"), "Z") / (-ds.drC)
    Jadv_div = Jadv_div_i + Jadv_div_j + Jadv_div_k
    Jadv_div_intZ = grid.integrate(Jadv_div, "Z")

    #Jdiv_total = JB_divergence + Jadv_div + JF_divergence + Jtherm_divergence

    # Providing attributes below
    if return_full:
        ds_PV = xr.Dataset(data_vars = {'qh':(qh.dims, qh, {"long_name":"Horizontal component of PV (m^{-1} s^{-1} )"}), 
                                    'qz':(qz.dims, qz, {"long_name":"Z component of PV (m^{-1} s^{-1} )"}), 

                                    "JB_divergence":(JB_divergence.dims, JB_divergence,  {"long_name":"Divergence of JB, units: kgm^{-4}s^{-2}"}), 
                                    "JB_div_intZ":(JB_divergence_intZ.dims, JB_divergence_intZ.where(np.isfinite(JB_divergence_intZ)), {"long_name":"Vertically integrated divergence of JB, units: kgm^{-3}s^{-2}"}), 

                                    "JF_divergence":(JF_divergence.dims, JF_divergence, {"long_name":"Divergence of JF, units: kgm^{-4}s^{-2}"}),
                                    "JF_div_intZ":(JF_divergence_intZ.dims, JF_divergence_intZ, {"long_name":"Vertically integrated divergence of JF, units: kgm^{-3}s^{-2}"}),

                                    #"Jadv_divergence":(Jadv_divergence.dims, Jadv_divergence, {"long_name":"Divergence of Jadv"}),
                                    "Jadv_div_intZ":(Jadv_div_intZ.dims, Jadv_div_intZ, {"long_name":"Vertically integrated divergence of Jadv, units: kgm^{-3}s^{-2}"}) },
                       coords = qh_i.coords, attrs={"rho0":rho0, "g":g} )

        return ds_PV

    else:
        ds_PV = xr.Dataset(data_vars = {'qh':(qh.dims, qh, {"long_name":"Horizontal component of PV (m^{-1} s^{-1} )"}), 
                                    'qz':(qz.dims, qz, {"long_name":"Vertical component of PV (m^{-1} s^{-1} )"}), 

                                    "JB_div_intZ":(JB_divergence_intZ.dims, JB_divergence_intZ.where(np.isfinite(JB_divergence_intZ)), {"long_name":"Vertically integrated divergence of JB, units: kgm^{-3}s^{-2}"}), 

                                    "JF_div_intZ":(JF_divergence_intZ.dims, JF_divergence_intZ, {"long_name":"Vertically integrated divergence of JF, units: kgm^{-3}s^{-2}"}),

                                    "Jadv_div_intZ":(Jadv_div_intZ.dims, Jadv_div_intZ, {"long_name":"Vertically integrated divergence of Jadv, units: kgm^{-3}s^{-2}"}) },
                       coords = qh_i.coords, attrs={"rho0":rho0, "g":g} )

        return ds_PV





def compute_PV_terms(ds, grid, rho0=1035., g=9.81, return_full=False, delta_t=86400*1.):
    print(0)
    omega = 2*np.pi / (86400)
    f = 2.* omega * np.sin(np.deg2rad(ds["YC"]))
    uvel = ds['UVEL']
    vvel = ds['VVEL']
    wvel = ds['WVEL']

    zeta = ((-grid.diff(ds['UVEL'] * ds.dxC, 'Y') + grid.diff(ds['VVEL'] * ds.dyC, 'X'))/ds.rAz).compute()

    salt = ds['SALT'].where(ds.Z > -ds.Depth)
    theta = ds['THETA'].where(ds.Z > -ds.Depth)

    pres_dbar = gsw.p_from_z(ds.Z, ds.YC)

    SA = gsw.SA_from_SP(salt, pres_dbar, salt.X, salt.Y).compute()
    CT = gsw.CT_from_pt(SA, theta)
    sigma = gsw.sigma0(SA, CT)
    print(1)

    omega_a_i = (grid.interp(grid.diff(wvel, "Y") / ds.dyC, ["Z", "Y"]) - grid.interp( grid.interp(grid.diff(vvel, "Z"), "Z") / (-ds.drS), ["Y"]))
    omega_a_j = (grid.interp( grid.interp(grid.diff(uvel, "Z"), "Z")/ (-ds.drW), ["X"]) - grid.interp(grid.diff(wvel, "X") / ds.dxC, ["Z", "X"]))
    omega_a_k = (f + grid.interp(zeta, ["X", "Y"]))
    #################################################################################
    sigma_D_i = grid.interp(uvel, "X") * \
                 grid.interp(grid.diff(sigma, "X") / ds.dxC, "X")
    
    sigma_D_j = grid.interp(vvel, "Y") * \
                   grid.interp(grid.diff(sigma, "Y")/ ds.dyC, "Y")

    sigma_D_k = grid.interp(wvel, "Z") * \
                   grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drF)
    print(2)
    qz = ((-omega_a_k) * \
               grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drF) ).compute() / rho0
    qz = qz.where(np.isfinite(qz) ) # make invalid values as NaN

    qh_i = -(grid.interp(grid.diff(sigma, "X") / ds.dxC, ["X"]) * omega_a_i).compute() / rho0
    qh_i = qh_i.where(np.isfinite(qh_i))

    qh_j = -(grid.interp(grid.diff(sigma, "Y") / ds.dyC, ["Y"]) * omega_a_j).compute() / rho0
    qh_j = qh_j.where(np.isfinite(qh_j))

    qh = qh_i + qh_j

    q_total = qh + qz
    print(3)
    #q_diff_t = time_derivative(q_total, ds.T)
    #q_diff_t_intZ = grid.integrate(q_diff_t, "Z")

    sigma_diff_t = time_derivative(sigma, delta_t=delta_t, timeax=ds.T)
    sigma_D_Dt = sigma_diff_t + sigma_D_i + sigma_D_j + sigma_D_k
    del sigma_D_i, sigma_D_j, sigma_D_k
    gc.collect()
    JB_i = sigma_D_Dt * omega_a_i
    JB_j = sigma_D_Dt * omega_a_j
    JB_k = sigma_D_Dt * omega_a_k
    
    JB_divergence_i = grid.interp((grid.diff(JB_i, "X") / ds.dxC), "X")
    JB_divergence_j = grid.interp((grid.diff(JB_j, "Y") / ds.dyC), "Y")
    JB_divergence_k = grid.interp((grid.diff(JB_k, "Z") ), "Z") / (-ds.drF)
    #JB_divergence_k.load()
    #JB_divergence_k[:,0,:,:] = JB_divergence_k[:,1,:,:] #This caused some of the residual issues. Why was it there in the first place?
    
    JB_divergence = JB_divergence_i + JB_divergence_j + JB_divergence_k

    JB_divergence_intZ = grid.integrate(JB_divergence, "Z")
    del JB_i, JB_j, JB_k, JB_divergence_i, JB_divergence_j, JB_divergence_k
    gc.collect()
    print(4)
    u_D_i = (grid.interp(uvel, "X") * grid.diff(uvel, "X") / grid.interp(ds.dxC, "X"))

    u_D_j = (grid.interp(vvel, "Y") * grid.interp(grid.diff(uvel, "Y"), ["X","Y"]) / grid.interp(ds.dyC, "Y"))

    u_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(uvel, "Z"), ["X","Z"]) / (-ds.drF))

    v_D_i = (grid.interp(uvel, "X") * grid.interp(grid.diff(vvel, "X") / grid.interp(ds.dxC, "Y"), ["X","Y"]))

    v_D_j = (grid.interp(vvel, "Y") * grid.diff(vvel, "Y") / grid.interp(ds.dyC, "Y"))

    v_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(vvel, "Z"), ["Y","Z"]) / (-ds.drF))

    w_D_i = 0#(grid.interp(uvel, "X") * grid.interp(grid.diff(wvel, "X"), ["Z", "X"]) / grid.interp(ds.dxC, "X"))

    w_D_j = 0#(grid.interp(vvel, "Y") * grid.interp(grid.diff(wvel, "Y"), ["Z", "Y"]) / grid.interp(ds.dyC, "Y"))

    w_D_k = 0#(grid.interp(wvel, "Z") * grid.diff(wvel, "Z") / (-ds.drF))
    
    u_d_t = time_derivative(uvel, delta_t=delta_t, timeax=ds.T)
    v_d_t = time_derivative(vvel, delta_t=delta_t, timeax=ds.T)
    w_d_t = 0#time_derivative(wvel, ds.T, delta_t=86400*1)
    print(5)
    pres = ds["PHIHYD"].where(ds.Z > -ds.Depth)
    pres_surf = ds["PHI_SURF"]

    # Compute PHIHYD gradients (3D)
    p_div_i = grid.interp(grid.diff(pres, "X") / ds.dxC, "X")
    p_div_j = grid.interp(grid.diff(pres, "Y") / ds.dyC, "Y")

    # Compute PHI_SURF gradients (2D)
    ps_div_i = grid.interp(grid.diff(pres_surf, "X") / ds.dxC, "X")
    ps_div_j = grid.interp(grid.diff(pres_surf, "Y") / ds.dyC, "Y")

    # Add the surface pressure gradient contribution (broadcasts to all depths)
    p_div_i = p_div_i + ps_div_i
    p_div_j = p_div_j + ps_div_j

    #p_div_k = grid.interp(grid.diff(pres, "Z"), "Z") / (-ds.drF)
    
    #rho = ds.rho #gsw.rho(SA, CT, pres_dbar)
    #rho_prime = rho - rho0
    #phi = g * ds.Z
    #rho_x = grid.interp(grid.diff(rho, "X") / ds.dxC, "X")
    #rho_y = grid.interp(grid.diff(rho, "Y") / ds.dyC, "Y")
    #rho_z = grid.interp(grid.diff(rho, "Z"), "Z") / (-ds.drF)
    
    
    F_i = grid.interp(u_d_t, "X") + u_D_i + u_D_j + u_D_k - (f * grid.interp(vvel, "Y")) + p_div_i 
    F_j = grid.interp(v_d_t, "Y") + v_D_i + v_D_j + v_D_k + (f * grid.interp(uvel, "X")) + p_div_j 
    F_k = 0#grid.interp(w_d_t, "Z") + w_D_i + w_D_j + w_D_k + p_div_k + rho_prime/rho0*g # NOTE: g and nabla p are negative on RHS of NS equation, and are therefore positive here on the LHS
    
    sigma_x = grid.interp(grid.diff(sigma, "X") / ds.dxC, "X")
    sigma_y = grid.interp(grid.diff(sigma, "Y") / ds.dyC, "Y")
    sigma_z = grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drF)
    
    JF_i = F_j * sigma_z - F_k * sigma_y
    JF_j = -F_i * sigma_z + F_k * sigma_x
    JF_k = F_i * sigma_y - F_j * sigma_x
    JF_div_i = grid.interp(grid.diff(JF_i, "X") / ds.dxC, "X")
    JF_div_j = grid.interp(grid.diff(JF_j, "Y") / ds.dyC, "Y")
    JF_div_k = grid.interp(grid.diff(JF_k, "Z"), "Z") / (-ds.drF) 
    JF_div_k.load()
    #JF_div_k[:,0,:,:] = JF_div_k[:,1,:,:] # backfill values from 1'th Z to 0'th Z level #Dropped for the same reason as above! Why was it there in the first place??!!
    JF_divergence = JF_div_i + JF_div_j + JF_div_k
    JF_divergence_intZ = grid.integrate(JF_divergence, "Z")
    print(6)

    # Jtherm_i = rho_y * sigma_z - rho_z * sigma_y
    # Jtherm_j = -rho_x * sigma_z + rho_z * sigma_x
    # Jtherm_k = rho_x*sigma_y - rho_y * sigma_x

    # Jtherm_div_i = grid.interp(grid.diff(Jtherm_i, "X") / ds.dxC, "X")
    # Jtherm_div_j = grid.interp(grid.diff(Jtherm_j, "Y") / ds.dyC, "Y")
    # Jtherm_div_k = grid.interp(grid.diff(Jtherm_k, "Z"), "Z") / (-ds.drF)

    # Jtherm_divergence = (Jtherm_div_i + Jtherm_div_j + Jtherm_div_k) * phi / rho0
    # Jtherm_div_intZ = grid.integrate(Jtherm_divergence, "Z")
    
    Jadv_i = rho0 * q_total * grid.interp(uvel, "X")
    Jadv_j = rho0 * q_total * grid.interp(vvel, "Y")
    Jadv_k = rho0 * q_total * grid.interp(wvel, "Z")
    
    Jadv_div_i = grid.interp((grid.diff(Jadv_i, "X") / ds.dxC), "X")
    Jadv_div_j = grid.interp((grid.diff(Jadv_j, "Y") / ds.dyC), "Y")
    Jadv_div_k = grid.interp(grid.diff(Jadv_k, "Z"), "Z") / (-ds.drF)
    Jadv_divergence = Jadv_div_i + Jadv_div_j + Jadv_div_k
    Jadv_div_intZ = grid.integrate(Jadv_divergence, "Z")
    print(7)
    #Jdiv_total = JB_divergence + Jadv_div + JF_divergence + Jtherm_divergence
    
    # Providing attributes below
    if return_full:
        ds_PV = xr.Dataset(data_vars = {'qh':(qh.dims, qh.data, {"long_name":"Horizontal component of PV (m^{-1} s^{-1} )"}), 
                                    'qz':(qz.dims, qz.data, {"long_name":"Z component of PV (m^{-1} s^{-1} )"}), 

                                    "JB_divergence":(JB_divergence.dims, JB_divergence.data,  {"long_name":"Divergence of JB, units: kgm^{-4}s^{-2}"}), 
                                    "JB_div_intZ":(JB_divergence_intZ.dims, JB_divergence_intZ.where(np.isfinite(JB_divergence_intZ)).data, {"long_name":"Vertically integrated divergence of JB, units: kgm^{-3}s^{-2}"}), 

                                    "JF_divergence":(JF_divergence.dims, JF_divergence.data, {"long_name":"Divergence of JF, units: kgm^{-4}s^{-2}"}),
                                    "JF_div_intZ":(JF_divergence_intZ.dims, JF_divergence_intZ.data, {"long_name":"Vertically integrated divergence of JF, units: kgm^{-3}s^{-2}"}),

                                    "Jadv_divergence":(Jadv_divergence.dims, Jadv_divergence.data, {"long_name":"Divergence of Jadv"}),
                                    "Jadv_div_intZ":(Jadv_div_intZ.dims, Jadv_div_intZ.data, {"long_name":"Vertically integrated divergence of Jadv, units: kgm^{-3}s^{-2}"}) },
                       coords = qh_i.coords, attrs={"rho0":rho0, "g":g} )

        return ds_PV

    else:
        ds_PV = xr.Dataset(data_vars = {'qh':(qh.dims, qh.data, {"long_name":"Horizontal component of PV (m^{-1} s^{-1} )"}), 
                                    'qz':(qz.dims, qz.data, {"long_name":"Vertical component of PV (m^{-1} s^{-1} )"}), 

                                    "JB_div_intZ":(JB_divergence_intZ.dims, JB_divergence_intZ.where(np.isfinite(JB_divergence_intZ)).data, {"long_name":"Vertically integrated divergence of JB, units: kgm^{-3}s^{-2}"}), 

                                    "JF_div_intZ":(JF_divergence_intZ.dims, JF_divergence_intZ.data, {"long_name":"Vertically integrated divergence of JF, units: kgm^{-3}s^{-2}"}),

                                    "Jadv_div_intZ":(Jadv_div_intZ.dims, Jadv_div_intZ.data, {"long_name":"Vertically integrated divergence of Jadv, units: kgm^{-3}s^{-2}"}) },
                       coords = qh_i.coords, attrs={"rho0":rho0, "g":g} )

        return ds_PV

def compute_PV_terms_components_OLD(ds, grid, rho0=1035., g=9.81, delta_t=86400*1., return_q_full=True, return_B_full=True, return_F_full=True, return_adv_full=True):
    print(0)
    omega = 2*np.pi / (86400)
    f = 2.* omega * np.sin(np.deg2rad(ds["YC"]))
    uvel = ds['UVEL']
    vvel = ds['VVEL']
    wvel = ds['WVEL']

    zeta = ((-grid.diff(ds['UVEL'] * ds.dxC, 'Y') + grid.diff(ds['VVEL'] * ds.dyC, 'X'))/ds.rAz).compute()

    salt = ds['SALT'].where(ds.Z > -ds.Depth)
    theta = ds['THETA'].where(ds.Z > -ds.Depth)

    pres_dbar = gsw.p_from_z(ds.Z, ds.YC)

    SA = gsw.SA_from_SP(salt, pres_dbar, salt.X, salt.Y).compute()
    CT = gsw.CT_from_pt(SA, theta)
    sigma = gsw.sigma0(SA, CT)
    print(1)

    omega_a_i = (grid.interp(grid.diff(wvel, "Y") / ds.dyC, ["Z", "Y"]) - grid.interp( grid.interp(grid.diff(vvel, "Z"), "Z") / (-ds.drS), ["Y"]))
    omega_a_j = (grid.interp( grid.interp(grid.diff(uvel, "Z"), "Z")/ (-ds.drW), ["X"]) - grid.interp(grid.diff(wvel, "X") / ds.dxC, ["Z", "X"]))
    omega_a_k = (f + grid.interp(zeta, ["X", "Y"]))
    #################################################################################
    sigma_D_i = grid.interp(uvel, "X") * \
                 grid.interp(grid.diff(sigma, "X") / ds.dxC, "X")
    
    sigma_D_j = grid.interp(vvel, "Y") * \
                   grid.interp(grid.diff(sigma, "Y")/ ds.dyC, "Y")

    sigma_D_k = grid.interp(wvel, "Z") * \
                   grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drF)
    print(2)
    ## Calculate PV components (qz, qh_i, qh_j)
    qz = ((-omega_a_k) * \
               grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drF) ).compute() / rho0
    qz = qz.where(np.isfinite(qz) ) # make invalid values as NaN

    qh_i = -(grid.interp(grid.diff(sigma, "X") / ds.dxC, ["X"]) * omega_a_i).compute() / rho0
    qh_i = qh_i.where(np.isfinite(qh_i))

    qh_j = -(grid.interp(grid.diff(sigma, "Y") / ds.dyC, ["Y"]) * omega_a_j).compute() / rho0
    qh_j = qh_j.where(np.isfinite(qh_j))

    qh = qh_i + qh_j
    q_total = qh + qz
    print(3)

    # Prepare vertical metric aligned with Zu
    drC_at_Zu = (ds.drC.isel(Zp1=slice(1, None))
                 .rename({'Zp1': 'Zu'})
                 .assign_coords(Zu=ds.Zu))

    ## Calculate JB components and divergence (d/dx(Dsigma/Dt) * omega_a, Dsigma/Dt * d/dx(omega_a), etc.) (6 terms total + final divergence)
    sigma_diff_t = time_derivative(sigma, delta_t=delta_t, timeax=ds.T)
    sigma_D_Dt = sigma_diff_t + sigma_D_i + sigma_D_j + sigma_D_k
    del sigma_D_i, sigma_D_j, sigma_D_k
    gc.collect()
    #JB_i = sigma_D_Dt * omega_a_i
    #JB_j = sigma_D_Dt * omega_a_j
    #JB_k = sigma_D_Dt * omega_a_k
    
    ## Calculate JB components using face-based product rule decomposition
    ## This ensures exact closure: sum of sub-terms = JB_divergence
    
    # --- JB_div_i = ∂_x(σ̇ ω_i) ---
    dsDDt_dx_Xface = grid.diff(sigma_D_Dt, "X") / ds.dxC
    omega_i_Xface = grid.interp(omega_a_i, "X")
    sDDt_Xface = grid.interp(sigma_D_Dt, "X")
    domega_i_dx_Xface = grid.diff(omega_a_i, "X") / ds.dxC

    JB_divergence_i_term1 = grid.interp(dsDDt_dx_Xface * omega_i_Xface, "X")   # (∂_x σ̇) ω_i
    JB_divergence_i_term2 = grid.interp(sDDt_Xface * domega_i_dx_Xface, "X")   # σ̇ (∂_x ω_i)
    JB_divergence_i = JB_divergence_i_term1 + JB_divergence_i_term2

    # --- JB_div_j = ∂_y(σ̇ ω_j) ---
    dsDDt_dy_Yface = grid.diff(sigma_D_Dt, "Y") / ds.dyC
    omega_j_Yface = grid.interp(omega_a_j, "Y")
    sDDt_Yface = grid.interp(sigma_D_Dt, "Y")
    domega_j_dy_Yface = grid.diff(omega_a_j, "Y") / ds.dyC

    JB_divergence_j_term1 = grid.interp(dsDDt_dy_Yface * omega_j_Yface, "Y")   # (∂_y σ̇) ω_j
    JB_divergence_j_term2 = grid.interp(sDDt_Yface * domega_j_dy_Yface, "Y")   # σ̇ (∂_y ω_j)
    JB_divergence_j = JB_divergence_j_term1 + JB_divergence_j_term2

    # --- JB_div_k = ∂_z(σ̇ ω_k) ---
    dsDDt_dz_Zface = grid.diff(sigma_D_Dt, "Z") / (-drC_at_Zu)
    omega_k_Zface = grid.interp(omega_a_k, "Z")
    sDDt_Zface = grid.interp(sigma_D_Dt, "Z")
    domega_k_dz_Zface = grid.diff(omega_a_k, "Z") / (-drC_at_Zu)

    JB_divergence_k_term1 = grid.interp(dsDDt_dz_Zface * omega_k_Zface, "Z")   # (∂_z σ̇) ω_k
    JB_divergence_k_term2 = grid.interp(sDDt_Zface * domega_k_dz_Zface, "Z")   # σ̇ (∂_z ω_k)
    JB_divergence_k = JB_divergence_k_term1 + JB_divergence_k_term2

    JB_divergence = JB_divergence_i + JB_divergence_j + JB_divergence_k
    #JB_divergence_intZ = grid.integrate(JB_divergence, "Z")

    print(4)
    ## Setup momentum equation terms
    u_D_i = (grid.interp(uvel, "X") * grid.diff(uvel, "X") / grid.interp(ds.dxC, "X"))

    u_D_j = (grid.interp(vvel, "Y") * grid.interp(grid.diff(uvel, "Y"), ["X","Y"]) / grid.interp(ds.dyC, "Y"))

    u_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(uvel, "Z"), ["X","Z"]) / (-ds.drF))

    v_D_i = (grid.interp(uvel, "X") * grid.interp(grid.diff(vvel, "X") / grid.interp(ds.dxC, "Y"), ["X","Y"]))

    v_D_j = (grid.interp(vvel, "Y") * grid.diff(vvel, "Y") / grid.interp(ds.dyC, "Y"))

    v_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(vvel, "Z"), ["Y","Z"]) / (-ds.drF))
    
    u_d_t = time_derivative(uvel, delta_t=delta_t, timeax=ds.T)
    v_d_t = time_derivative(vvel, delta_t=delta_t, timeax=ds.T)
    w_d_t = 0
    print(5)
    pres = ds["PHIHYD"].where(ds.Z > -ds.Depth)
    pres_surf = ds["PHI_SURF"]

    # Compute PHIHYD gradients (3D)
    p_div_i = grid.interp(grid.diff(pres, "X") / ds.dxC, "X")
    p_div_j = grid.interp(grid.diff(pres, "Y") / ds.dyC, "Y")

    # Compute PHI_SURF gradients (2D)
    ps_div_i = grid.interp(grid.diff(pres_surf, "X") / ds.dxC, "X")
    ps_div_j = grid.interp(grid.diff(pres_surf, "Y") / ds.dyC, "Y")

    # Add the surface pressure gradient contribution (broadcasts to all depths)
    p_div_i = p_div_i + ps_div_i
    p_div_j = p_div_j + ps_div_j
    
    ## Calculate JF components using face-based product rule decomposition
    ## This ensures exact closure: sum of sub-terms = JF_divergence
    
    # F vector components (at tracer points)
    F_i = grid.interp(u_d_t, "X") + u_D_i + u_D_j + u_D_k - (f * grid.interp(vvel, "Y")) + p_div_i 
    F_j = grid.interp(v_d_t, "Y") + v_D_i + v_D_j + v_D_k + (f * grid.interp(uvel, "X")) + p_div_j 
    # F_k = 0
    # --- JF_div_i = ∂_x(F_j σ_z) ---
    sigma_z = grid.interp(grid.diff(sigma, "Z") / (-drC_at_Zu), "Z")
    dFj_dx_Xface = grid.diff(F_j, "X") / ds.dxC
    sigma_z_Xface = grid.interp(sigma_z, "X")
    Fj_Xface = grid.interp(F_j, "X")
    dsigmaz_dx_Xface = grid.diff(sigma_z, "X") / ds.dxC
    
    JF_divergence_i_term1 = grid.interp(dFj_dx_Xface * sigma_z_Xface, "X")   # (∂_x F_j) σ_z
    JF_divergence_i_term2 = grid.interp(Fj_Xface * dsigmaz_dx_Xface, "X")    # F_j (∂_x σ_z)
    JF_div_i = JF_divergence_i_term1 + JF_divergence_i_term2

    # --- JF_div_j = -∂_y(F_i σ_z) ---
    dFi_dy_Yface = grid.diff(F_i, "Y") / ds.dyC
    sigma_z_Yface = grid.interp(sigma_z, "Y")
    Fi_Yface = grid.interp(F_i, "Y")
    dsigmaz_dy_Yface = grid.diff(sigma_z, "Y") / ds.dyC
    
    JF_divergence_j_term1 = -grid.interp(dFi_dy_Yface * sigma_z_Yface, "Y")  # -(∂_y F_i) σ_z
    JF_divergence_j_term2 = -grid.interp(Fi_Yface * dsigmaz_dy_Yface, "Y")   # -F_i (∂_y σ_z)
    JF_div_j = JF_divergence_j_term1 + JF_divergence_j_term2

    # --- JF_div_k = ∂_z(F_i σ_y) - ∂_z(F_j σ_x) ---
    sigma_x = grid.interp(grid.diff(sigma, "X") / ds.dxC, "X")
    sigma_y = grid.interp(grid.diff(sigma, "Y") / ds.dyC, "Y")

    # ∂_z(F_i σ_y) part
    dFi_dz_Zface = grid.diff(F_i, "Z") / (-drC_at_Zu)
    sigma_y_Zface = grid.interp(sigma_y, "Z")
    Fi_Zface = grid.interp(F_i, "Z")
    dsigmay_dz_Zface = grid.diff(sigma_y, "Z") / (-drC_at_Zu)
    
    JF_divergence_k_term1 = grid.interp(dFi_dz_Zface * sigma_y_Zface, "Z")   # (∂_z F_i) σ_y
    JF_divergence_k_term2 = grid.interp(Fi_Zface * dsigmay_dz_Zface, "Z")    # F_i (∂_z σ_y)

    # -∂_z(F_j σ_x) part
    dFj_dz_Zface = grid.diff(F_j, "Z") / (-drC_at_Zu)
    sigma_x_Zface = grid.interp(sigma_x, "Z")
    Fj_Zface = grid.interp(F_j, "Z")
    dsigmax_dz_Zface = grid.diff(sigma_x, "Z") / (-drC_at_Zu)
    
    JF_divergence_k_term3 = -grid.interp(dFj_dz_Zface * sigma_x_Zface, "Z")  # -(∂_z F_j) σ_x
    JF_divergence_k_term4 = -grid.interp(Fj_Zface * dsigmax_dz_Zface, "Z")   # -F_j (∂_z σ_x)
    
    JF_div_k = JF_divergence_k_term1 + JF_divergence_k_term2 + JF_divergence_k_term3 + JF_divergence_k_term4
    JF_div_k.load()
    
    JF_divergence = JF_div_i + JF_div_j + JF_div_k
    #JF_divergence_intZ = grid.integrate(JF_divergence, "Z")
    
    print(6)
    
    ## Calculate Jadv components and divergence, which will be returned as is!
    Jadv_i = rho0 * q_total * grid.interp(uvel, "X")
    Jadv_j = rho0 * q_total * grid.interp(vvel, "Y")
    Jadv_k = rho0 * q_total * grid.interp(wvel, "Z")
    
    Jadv_div_i = grid.interp((grid.diff(Jadv_i, "X") / ds.dxC), "X")
    Jadv_div_j = grid.interp((grid.diff(Jadv_j, "Y") / ds.dyC), "Y")
    Jadv_div_k = grid.interp(grid.diff(Jadv_k, "Z"), "Z") / (-ds.drF)
    Jadv_divergence = Jadv_div_i + Jadv_div_j + Jadv_div_k
    #Jadv_div_intZ = grid.integrate(Jadv_divergence, "Z")

    print(7)
    
    # Providing attributes below as requested
    # PV: qh_i, qh_j, qz, q_total
    # JB: JB_divergence_i_term1, JB_divergence_i_term2, JB_divergence_j_term1, JB_divergence_j_term2, JB_divergence_k_term1, JB_divergence_k_term2, JB_divergence
    # JF: curl_F_i, curl_F_j, curl_F_k, sigma_x, sigma_y, sigma_z, JF_divergence
    # Jadv: Jadv_div_i, Jadv_div_j, Jadv_div_k, Jadv_divergence

    ds_PV = xr.Dataset()
    if return_q_full:
        ds_PV = ds_PV.merge( xr.Dataset(data_vars = {'qh_i':(qh_i.dims, qh_i.data, {"long_name":"i-component of horizontal PV (m^{-1} s^{-1} )"}),
                                                    'qh_j':(qh_j.dims, qh_j.data, {"long_name":"j-component of horizontal PV (m^{-1} s^{-1} )"}),
                                                    'qz':(qz.dims, qz.data, {"long_name":"Vertical component of PV (m^{-1} s^{-1} )"}),
                                                    'q_total':(q_total.dims, q_total.data, {"long_name":"Total PV (m^{-1} s^{-1} )"}) },
                                        coords = qh_i.coords) )
    if return_B_full:
        ds_PV = ds_PV.merge( xr.Dataset(data_vars = {'JB_divergence_i_term1':(JB_divergence_i_term1.dims, JB_divergence_i_term1.data, {"long_name":"d/dx(Dsigma/Dt) * omega_a_i, units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_i_term2':(JB_divergence_i_term2.dims, JB_divergence_i_term2.data, {"long_name":"Dsigma/Dt * d/dx(omega_a_i), units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_j_term1':(JB_divergence_j_term1.dims, JB_divergence_j_term1.data, {"long_name":"d/dy(Dsigma/Dt) * omega_a_j, units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_j_term2':(JB_divergence_j_term2.dims, JB_divergence_j_term2.data, {"long_name":"Dsigma/Dt * d/dy(omega_a_j), units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_k_term1':(JB_divergence_k_term1.dims, JB_divergence_k_term1.data, {"long_name":"d/dz(Dsigma/Dt) * omega_a_k, units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_k_term2':(JB_divergence_k_term2.dims, JB_divergence_k_term2.data, {"long_name":"Dsigma/Dt * d/dz(omega_a_k), units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence':(JB_divergence.dims, JB_divergence.data,  {"long_name":"Divergence of JB, units: kgm^{-4}s^{-2}"}) },
                                        coords = qh_i.coords) )
    if return_F_full:
        ds_PV = ds_PV.merge(xr.Dataset(data_vars={'JF_divergence_i_term1': (JF_divergence_i_term1.dims, JF_divergence_i_term1.data, {"long_name": "(∂_x F_j) σ_z", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_i_term2': (JF_divergence_i_term2.dims, JF_divergence_i_term2.data, {"long_name": "F_j (∂_x σ_z)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_j_term1': (JF_divergence_j_term1.dims, JF_divergence_j_term1.data, {"long_name": "-(∂_y F_i) σ_z", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_j_term2': (JF_divergence_j_term2.dims, JF_divergence_j_term2.data, {"long_name": "-F_i (∂_y σ_z)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term1': (JF_divergence_k_term1.dims, JF_divergence_k_term1.data, {"long_name": "(∂_z F_i) σ_y", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term2': (JF_divergence_k_term2.dims, JF_divergence_k_term2.data, {"long_name": "F_i (∂_z σ_y)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term3': (JF_divergence_k_term3.dims, JF_divergence_k_term3.data, {"long_name": "-(∂_z F_j) σ_x", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term4': (JF_divergence_k_term4.dims, JF_divergence_k_term4.data, {"long_name": "-F_j (∂_z σ_x)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence': (JF_divergence.dims, JF_divergence.data, {"long_name": "div(J_F) = div(F × ∇σ)", "units": "kg m^{-4} s^{-2}"}),},
                                    coords=qh_i.coords))

    if return_adv_full:
        ds_PV = ds_PV.merge( xr.Dataset(data_vars = {'Jadv_div_i':(Jadv_div_i.dims, Jadv_div_i.data, {"long_name":"i-component of Jadv divergence, units: kgm^{-4}s^{-2}"}),
                                                    'Jadv_div_j':(Jadv_div_j.dims, Jadv_div_j.data, {"long_name":"j-component of Jadv divergence, units: kgm^{-4}s^{-2}"}),
                                                    'Jadv_div_k':(Jadv_div_k.dims, Jadv_div_k.data, {"long_name":"k-component of Jadv divergence, units: kgm^{-4}s^{-2}"}),
                                                    'Jadv_divergence':(Jadv_divergence.dims, Jadv_divergence.data, {"long_name":"Divergence of Jadv, units: kgm^{-4}s^{-2}"}) },
                                        coords = qh_i.coords) )
    ds_PV.attrs = {"rho0":rho0, "g":g}
    return ds_PV

def compute_PV_terms_components(ds, grid, rho0=1035., g=9.81, delta_t=86400*1., return_q_full=True, return_B_full=True, return_F_full=True, return_adv_full=True, EOS='JMD95Z'):
    """
    Updated to the new mds output format
    """
    print(0)
    omega = 2*np.pi / (86400)
    f = 2.* omega * np.sin(np.deg2rad(ds["YC"]))
    uvel = ds['UVEL']
    vvel = ds['VVEL']
    wvel = ds['WVEL']

    zeta = ((-grid.diff(ds['UVEL'] * ds.dxC, 'Y') + grid.diff(ds['VVEL'] * ds.dyC, 'X'))/ds.rAz).compute()

    if EOS == 'LINEAR':
        print("Using a linear EOS.")
        rhoNil, tAlpha, sBeta, tRef, sRef = 1023.7, 2e-4, 7.4e-4, -2.0, 35.0

        wet   = ds.hFacC > 0
        theta = ds['THETA'].where(wet)
        salt  = ds['SALT'].where(wet)

        rho   = rhoNil*(1 - tAlpha*(theta - tRef) + sBeta*(salt - sRef))
        sigma = rho - 1000.0
    elif EOS == 'JMD95Z':
        print("Using the JMD95Z EOS")
        salt = ds['SALT'].where(ds.Z > -ds.Depth)
        theta = ds['THETA'].where(ds.Z > -ds.Depth)

        pres_dbar = gsw.p_from_z(ds.Z, ds.YC)

        SA = gsw.SA_from_SP(salt, pres_dbar, salt.XC, salt.YC).compute()
        CT = gsw.CT_from_pt(SA, theta)
        sigma = gsw.sigma0(SA, CT)
    else:
        sys.exit("Invalid EOS provided. LINEAR and JMD95Z are the two options currently.")
    print(1)

    omega_a_i = (grid.interp(grid.diff(wvel, "Y") / ds.dyC, ["Z", "Y"]) - grid.interp( grid.interp(grid.diff(vvel, "Z"), "Z") / (-ds.drS), ["Y"]))
    omega_a_j = (grid.interp( grid.interp(grid.diff(uvel, "Z"), "Z")/ (-ds.drW), ["X"]) - grid.interp(grid.diff(wvel, "X") / ds.dxC, ["Z", "X"]))
    omega_a_k = (f + grid.interp(zeta, ["X", "Y"]))
    #################################################################################
    sigma_D_i = grid.interp(uvel, "X") * \
                 grid.interp(grid.diff(sigma, "X") / ds.dxC, "X")
    
    sigma_D_j = grid.interp(vvel, "Y") * \
                   grid.interp(grid.diff(sigma, "Y")/ ds.dyC, "Y")

    sigma_D_k = grid.interp(wvel, "Z") * \
                   grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drF)
    print(2)
    ## Calculate PV components (qz, qh_i, qh_j)
    qz = ((-omega_a_k) * \
               grid.interp(grid.diff(sigma, "Z"), "Z") / (-ds.drF) ).compute() / rho0
    qz = qz.where(np.isfinite(qz) ) # make invalid values as NaN

    qh_i = -(grid.interp(grid.diff(sigma, "X") / ds.dxC, ["X"]) * omega_a_i).compute() / rho0
    qh_i = qh_i.where(np.isfinite(qh_i))

    qh_j = -(grid.interp(grid.diff(sigma, "Y") / ds.dyC, ["Y"]) * omega_a_j).compute() / rho0
    qh_j = qh_j.where(np.isfinite(qh_j))

    qh = qh_i + qh_j
    q_total = qh + qz
    print(3)

    # Prepare vertical metric aligned with Zu
    #drC_at_Zu = (ds.drC.isel(Zp1=slice(1, None))
    #             .rename({'Zp1': 'Zu'})
    #             .assign_coords(Zu=ds.Zu))

    ## Calculate JB components and divergence (d/dx(Dsigma/Dt) * omega_a, Dsigma/Dt * d/dx(omega_a), etc.) (6 terms total + final divergence)
    sigma_diff_t = time_derivative(sigma, delta_t=delta_t, timeax=ds.time)
    sigma_D_Dt = sigma_diff_t + sigma_D_i + sigma_D_j + sigma_D_k
    del sigma_D_i, sigma_D_j, sigma_D_k
    gc.collect()
    #JB_i = sigma_D_Dt * omega_a_i
    #JB_j = sigma_D_Dt * omega_a_j
    #JB_k = sigma_D_Dt * omega_a_k
    
    ## Calculate JB components using face-based product rule decomposition
    ## This ensures exact closure: sum of sub-terms = JB_divergence
    # --- JB_div_i = ∂_x(σ̇ ω_i) ---
    dsDDt_dx_Xface = grid.diff(sigma_D_Dt, "X") / ds.dxC
    omega_i_Xface = grid.interp(omega_a_i, "X")
    sDDt_Xface = grid.interp(sigma_D_Dt, "X")
    domega_i_dx_Xface = grid.diff(omega_a_i, "X") / ds.dxC

    JB_divergence_i_term1 = grid.interp(dsDDt_dx_Xface * omega_i_Xface, "X")   # (∂_x σ̇) ω_i
    JB_divergence_i_term2 = grid.interp(sDDt_Xface * domega_i_dx_Xface, "X")   # σ̇ (∂_x ω_i)
    JB_divergence_i = JB_divergence_i_term1 + JB_divergence_i_term2

    # --- JB_div_j = ∂_y(σ̇ ω_j) ---
    dsDDt_dy_Yface = grid.diff(sigma_D_Dt, "Y") / ds.dyC
    omega_j_Yface = grid.interp(omega_a_j, "Y")
    sDDt_Yface = grid.interp(sigma_D_Dt, "Y")
    domega_j_dy_Yface = grid.diff(omega_a_j, "Y") / ds.dyC

    JB_divergence_j_term1 = grid.interp(dsDDt_dy_Yface * omega_j_Yface, "Y")   # (∂_y σ̇) ω_j
    JB_divergence_j_term2 = grid.interp(sDDt_Yface * domega_j_dy_Yface, "Y")   # σ̇ (∂_y ω_j)
    JB_divergence_j = JB_divergence_j_term1 + JB_divergence_j_term2
    
    # --- JB_div_k = ∂_z(σ̇ ω_k) ---
    
    dsDDt_dz_Zface = grid.diff(sigma_D_Dt, "Z") / grid.diff(ds.Z, "Z")
    omega_k_Zface = grid.interp(omega_a_k, "Z")
    sDDt_Zface = grid.interp(sigma_D_Dt, "Z")
    domega_k_dz_Zface = grid.diff(omega_a_k, "Z") / grid.diff(ds.Z, "Z")

    JB_divergence_k_term1 = grid.interp(dsDDt_dz_Zface * omega_k_Zface, "Z")   # (∂_z σ̇) ω_k
    JB_divergence_k_term2 = grid.interp(sDDt_Zface * domega_k_dz_Zface, "Z")   # σ̇ (∂_z ω_k)
    JB_divergence_k = JB_divergence_k_term1 + JB_divergence_k_term2

    JB_divergence = JB_divergence_i + JB_divergence_j + JB_divergence_k
    #JB_divergence_intZ = grid.integrate(JB_divergence, "Z")

    print(4)
    ## Setup momentum equation terms
    u_D_i = (grid.interp(uvel, "X") * grid.diff(uvel, "X") / grid.interp(ds.dxC, "X"))

    u_D_j = (grid.interp(vvel, "Y") * grid.interp(grid.diff(uvel, "Y"), ["X","Y"]) / grid.interp(ds.dyC, "Y"))

    u_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(uvel, "Z"), ["X","Z"]) / (-ds.drF))

    v_D_i = (grid.interp(uvel, "X") * grid.interp(grid.diff(vvel, "X") / grid.interp(ds.dxC, "Y"), ["X","Y"]))

    v_D_j = (grid.interp(vvel, "Y") * grid.diff(vvel, "Y") / grid.interp(ds.dyC, "Y"))

    v_D_k = (grid.interp(wvel, "Z") * grid.interp(grid.diff(vvel, "Z"), ["Y","Z"]) / (-ds.drF))
    
    u_d_t = time_derivative(uvel, delta_t=delta_t, timeax=ds.time)
    v_d_t = time_derivative(vvel, delta_t=delta_t, timeax=ds.time)
    w_d_t = 0
    print(5)
    pres = ds["PHIHYD"].where(ds.Z > -ds.Depth)
    pres_surf = ds["PHI_SURF"]

    # Compute PHIHYD gradients (3D)
    p_div_i = grid.interp(grid.diff(pres, "X") / ds.dxC, "X")
    p_div_j = grid.interp(grid.diff(pres, "Y") / ds.dyC, "Y")

    # Compute PHI_SURF gradients (2D)
    ps_div_i = grid.interp(grid.diff(pres_surf, "X") / ds.dxC, "X")
    ps_div_j = grid.interp(grid.diff(pres_surf, "Y") / ds.dyC, "Y")

    # Add the surface pressure gradient contribution (broadcasts to all depths)
    p_div_i = p_div_i + ps_div_i
    p_div_j = p_div_j + ps_div_j
    
    ## Calculate JF components using face-based product rule decomposition
    ## This ensures exact closure: sum of sub-terms = JF_divergence
    
    # F vector components (at tracer points)
    F_i = grid.interp(u_d_t, "X") + u_D_i + u_D_j + u_D_k - (f * grid.interp(vvel, "Y")) + p_div_i 
    F_j = grid.interp(v_d_t, "Y") + v_D_i + v_D_j + v_D_k + (f * grid.interp(uvel, "X")) + p_div_j 
    # F_k = 0
    # --- JF_div_i = ∂_x(F_j σ_z) ---
    sigma_z = grid.interp(grid.diff(sigma, "Z") / grid.diff(ds.Z, "Z"), "Z")
    dFj_dx_Xface = grid.diff(F_j, "X") / ds.dxC
    sigma_z_Xface = grid.interp(sigma_z, "X")
    Fj_Xface = grid.interp(F_j, "X")
    dsigmaz_dx_Xface = grid.diff(sigma_z, "X") / ds.dxC
    
    JF_divergence_i_term1 = grid.interp(dFj_dx_Xface * sigma_z_Xface, "X")   # (∂_x F_j) σ_z
    JF_divergence_i_term2 = grid.interp(Fj_Xface * dsigmaz_dx_Xface, "X")    # F_j (∂_x σ_z)
    JF_div_i = JF_divergence_i_term1 + JF_divergence_i_term2

    # --- JF_div_j = -∂_y(F_i σ_z) ---
    dFi_dy_Yface = grid.diff(F_i, "Y") / ds.dyC
    sigma_z_Yface = grid.interp(sigma_z, "Y")
    Fi_Yface = grid.interp(F_i, "Y")
    dsigmaz_dy_Yface = grid.diff(sigma_z, "Y") / ds.dyC
    
    JF_divergence_j_term1 = -grid.interp(dFi_dy_Yface * sigma_z_Yface, "Y")  # -(∂_y F_i) σ_z
    JF_divergence_j_term2 = -grid.interp(Fi_Yface * dsigmaz_dy_Yface, "Y")   # -F_i (∂_y σ_z)
    JF_div_j = JF_divergence_j_term1 + JF_divergence_j_term2

    # --- JF_div_k = ∂_z(F_i σ_y) - ∂_z(F_j σ_x) ---
    sigma_x = grid.interp(grid.diff(sigma, "X") / ds.dxC, "X")
    sigma_y = grid.interp(grid.diff(sigma, "Y") / ds.dyC, "Y")

    # ∂_z(F_i σ_y) part
    dFi_dz_Zface = grid.diff(F_i, "Z") / grid.diff(ds.Z, "Z")
    sigma_y_Zface = grid.interp(sigma_y, "Z")
    Fi_Zface = grid.interp(F_i, "Z")
    dsigmay_dz_Zface = grid.diff(sigma_y, "Z") / grid.diff(ds.Z, "Z")
    
    JF_divergence_k_term1 = grid.interp(dFi_dz_Zface * sigma_y_Zface, "Z")   # (∂_z F_i) σ_y
    JF_divergence_k_term2 = grid.interp(Fi_Zface * dsigmay_dz_Zface, "Z")    # F_i (∂_z σ_y)

    # -∂_z(F_j σ_x) part
    dFj_dz_Zface = grid.diff(F_j, "Z") / grid.diff(ds.Z, "Z")
    sigma_x_Zface = grid.interp(sigma_x, "Z")
    Fj_Zface = grid.interp(F_j, "Z")
    dsigmax_dz_Zface = grid.diff(sigma_x, "Z") / grid.diff(ds.Z, "Z")
    
    JF_divergence_k_term3 = -grid.interp(dFj_dz_Zface * sigma_x_Zface, "Z")  # -(∂_z F_j) σ_x
    JF_divergence_k_term4 = -grid.interp(Fj_Zface * dsigmax_dz_Zface, "Z")   # -F_j (∂_z σ_x)
    
    JF_div_k = JF_divergence_k_term1 + JF_divergence_k_term2 + JF_divergence_k_term3 + JF_divergence_k_term4
    JF_div_k.load()
    
    JF_divergence = JF_div_i + JF_div_j + JF_div_k
    #JF_divergence_intZ = grid.integrate(JF_divergence, "Z")
    
    print(6)
    
    ## Calculate Jadv components and divergence, which will be returned as is!
    Jadv_i = rho0 * q_total * grid.interp(uvel, "X")
    Jadv_j = rho0 * q_total * grid.interp(vvel, "Y")
    Jadv_k = rho0 * q_total * grid.interp(wvel, "Z")
    
    Jadv_div_i = grid.interp((grid.diff(Jadv_i, "X") / ds.dxC), "X")
    Jadv_div_j = grid.interp((grid.diff(Jadv_j, "Y") / ds.dyC), "Y")
    Jadv_div_k = grid.interp(grid.diff(Jadv_k, "Z"), "Z") / (-ds.drF)
    Jadv_divergence = Jadv_div_i + Jadv_div_j + Jadv_div_k
    #Jadv_div_intZ = grid.integrate(Jadv_divergence, "Z")

    print(7)
    
    # Providing attributes below as requested
    # PV: qh_i, qh_j, qz, q_total
    # JB: JB_divergence_i_term1, JB_divergence_i_term2, JB_divergence_j_term1, JB_divergence_j_term2, JB_divergence_k_term1, JB_divergence_k_term2, JB_divergence
    # JF: curl_F_i, curl_F_j, curl_F_k, sigma_x, sigma_y, sigma_z, JF_divergence
    # Jadv: Jadv_div_i, Jadv_div_j, Jadv_div_k, Jadv_divergence

    ds_PV = xr.Dataset()
    if return_q_full:
        ds_PV = ds_PV.merge( xr.Dataset(data_vars = {'qh_i':(qh_i.dims, qh_i.data, {"long_name":"i-component of horizontal PV (m^{-1} s^{-1} )"}),
                                                    'qh_j':(qh_j.dims, qh_j.data, {"long_name":"j-component of horizontal PV (m^{-1} s^{-1} )"}),
                                                    'qz':(qz.dims, qz.data, {"long_name":"Vertical component of PV (m^{-1} s^{-1} )"}),
                                                    'q_total':(q_total.dims, q_total.data, {"long_name":"Total PV (m^{-1} s^{-1} )"}) },
                                        coords = qh_i.coords) )
    if return_B_full:
        ds_PV = ds_PV.merge( xr.Dataset(data_vars = {'JB_divergence_i_term1':(JB_divergence_i_term1.dims, JB_divergence_i_term1.data, {"long_name":"d/dx(Dsigma/Dt) * omega_a_i, units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_i_term2':(JB_divergence_i_term2.dims, JB_divergence_i_term2.data, {"long_name":"Dsigma/Dt * d/dx(omega_a_i), units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_j_term1':(JB_divergence_j_term1.dims, JB_divergence_j_term1.data, {"long_name":"d/dy(Dsigma/Dt) * omega_a_j, units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_j_term2':(JB_divergence_j_term2.dims, JB_divergence_j_term2.data, {"long_name":"Dsigma/Dt * d/dy(omega_a_j), units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_k_term1':(JB_divergence_k_term1.dims, JB_divergence_k_term1.data, {"long_name":"d/dz(Dsigma/Dt) * omega_a_k, units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence_k_term2':(JB_divergence_k_term2.dims, JB_divergence_k_term2.data, {"long_name":"Dsigma/Dt * d/dz(omega_a_k), units: kgm^{-4}s^{-2}"}),
                                                    'JB_divergence':(JB_divergence.dims, JB_divergence.data,  {"long_name":"Divergence of JB, units: kgm^{-4}s^{-2}"}) },
                                        coords = qh_i.coords) )
    if return_F_full:
        ds_PV = ds_PV.merge(xr.Dataset(data_vars={'JF_divergence_i_term1': (JF_divergence_i_term1.dims, JF_divergence_i_term1.data, {"long_name": "(∂_x F_j) σ_z", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_i_term2': (JF_divergence_i_term2.dims, JF_divergence_i_term2.data, {"long_name": "F_j (∂_x σ_z)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_j_term1': (JF_divergence_j_term1.dims, JF_divergence_j_term1.data, {"long_name": "-(∂_y F_i) σ_z", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_j_term2': (JF_divergence_j_term2.dims, JF_divergence_j_term2.data, {"long_name": "-F_i (∂_y σ_z)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term1': (JF_divergence_k_term1.dims, JF_divergence_k_term1.data, {"long_name": "(∂_z F_i) σ_y", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term2': (JF_divergence_k_term2.dims, JF_divergence_k_term2.data, {"long_name": "F_i (∂_z σ_y)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term3': (JF_divergence_k_term3.dims, JF_divergence_k_term3.data, {"long_name": "-(∂_z F_j) σ_x", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence_k_term4': (JF_divergence_k_term4.dims, JF_divergence_k_term4.data, {"long_name": "-F_j (∂_z σ_x)", "units": "kg m^{-4} s^{-2}"}),
                                                  'JF_divergence': (JF_divergence.dims, JF_divergence.data, {"long_name": "div(J_F) = div(F × ∇σ)", "units": "kg m^{-4} s^{-2}"}),},
                                    coords=qh_i.coords))

    if return_adv_full:
        ds_PV = ds_PV.merge( xr.Dataset(data_vars = {'Jadv_div_i':(Jadv_div_i.dims, Jadv_div_i.data, {"long_name":"i-component of Jadv divergence, units: kgm^{-4}s^{-2}"}),
                                                    'Jadv_div_j':(Jadv_div_j.dims, Jadv_div_j.data, {"long_name":"j-component of Jadv divergence, units: kgm^{-4}s^{-2}"}),
                                                    'Jadv_div_k':(Jadv_div_k.dims, Jadv_div_k.data, {"long_name":"k-component of Jadv divergence, units: kgm^{-4}s^{-2}"}),
                                                    'Jadv_divergence':(Jadv_divergence.dims, Jadv_divergence.data, {"long_name":"Divergence of Jadv, units: kgm^{-4}s^{-2}"}) },
                                        coords = qh_i.coords) )
    ds_PV.attrs = {"rho0":rho0, "g":g, "EOS":EOS}
    return ds_PV






def plot_PV_components(PV_terms, grid, ax=None, ylmin=None, ylmax=None, yrmin=None, yrmax=None):
    if not ax:
        fig = plt.figure()
        ax = plt.subplot()
        axr = ax.twinx()
    else:
        axr = ax.twinx()

    lns1 = ax.plot(PV_terms.time, grid.integrate(PV_terms["q_i"], "Z").mean(["XC", "YC"]), label="q_i")
    lns2 = ax.plot(PV_terms.time, grid.integrate(PV_terms["q_j"], "Z").mean(["XC", "YC"]), label="q_j")
    lns3 = axr.plot(PV_terms.time, grid.integrate(PV_terms["q_k"], "Z").mean(["XC", "YC"]), label="q_k", color="g")

    lns = lns1 + lns2 + lns3
    labs = [l.get_label() for l in lns]

    ax.set_ylabel("q_i and q_j")
    axr.set_ylabel("q_k $(m^{-1}s^{-1})$")

    ax.set_xticks(PV_terms.time[::36].values)
    time_label = []
    for t in PV_terms.time[::36]:
        time_label.append(str(t.dt.month.values)+"-"+str(t.dt.year.values))

    if (type(ylmin) == float) and (type(ylmax) == float):
        ax.set_ylim(ylmin, ylmax)

    if (type(yrmin) == float) and (type(yrmax) == float):
        axr.set_ylim(yrmin, yrmax)

    ax.set_xticklabels(time_label, rotation=90)
    ax.legend(lns, labs, loc=0)
    ax.grid()

def plot_PV_Jterms_rates(PV_terms, siarea, ax=None, axSI = None, ymin=None, ymax=None):
    if (not ax) and (not axSI):
        fig = plt.figure(figsize=(190*2/25.4, 230*0.5/25.4))
        gs = gridspec.GridSpec(2, 1, wspace=None, hspace=None, height_ratios=[0.25, 1])
        ax = plt.subplot(gs[1,0])
        axSI = plt.subplot(gs[0,0])
    axSI.set_frame_on(False)
    axSI.patch.set_visible(False)


    ax.plot(PV_terms.time, PV_terms.rho0 * PV_terms["q_t_intZ"].mean(["XC", "YC"]), label = "$\\rho_O$ q_t", color="k")
    ax.plot(PV_terms.time, PV_terms["JB_div_intZ"].mean(["XC", "YC"]), label = "$\\nabla \\cdot$JB", color="r")
    ax.plot(PV_terms.time, PV_terms["JF_div_intZ"].mean(["XC", "YC"]), label = "$\\nabla \\cdot$JF", color="b")
    ax.plot(PV_terms.time, PV_terms["Jadv_div_intZ"].mean(["XC", "YC"]), label = "$\\nabla \\cdot$Jadv", color="0.5", linestyle="--")
    ax.plot(PV_terms.time, PV_terms["Jtherm_div_intZ"].mean(["XC", "YC"]), label = "$\\nabla \\cdot$Jtherm", color="magenta")
    
    if (type(ymin) == float) and (type(ymax) == float):
        ax.set_ylim(ymin, ymax)
    ax.set_ylabel("PV tendency terms $(kgm^{-3}s^{-2})$")
    ax.set_xticks(PV_terms.time[::18].values)
    ax.set_xlim(PV_terms.time.values[0], PV_terms.time.values[-1])
    time_label = []
    for t in PV_terms.time[::18]:
        time_label.append(str(t.dt.month.values)+"-"+str(t.dt.year.values))
    ax.set_xticklabels(time_label, rotation=45)

    axSI.plot(siarea.time, siarea)
    axSI.grid()
    axSI.set_ylabel("SI ($m^2$)")
    axSI.set_xticks(PV_terms.time[::18].values)
    axSI.set_xticklabels([])
    axSI.set_xlim(PV_terms.time.values[0], PV_terms.time.values[-1])

    ax.grid()
    ax.legend(ncol=2)


def plot_PV_vs_Jtotal_rates(PV_terms, ax=None, ymin=None, ymax=None):
    if not ax:
        fig = plt.figure(figsize=(190*2/25.4, 230*0.5/25.4))
        ax = plt.subplot()
        
    rhoXq_t = (PV_terms.rho0 * PV_terms["q_t_intZ"] )
    PV_terms["J_div_total_intZ"] = PV_terms["JB_div_intZ"] + PV_terms["JF_div_intZ"] + PV_terms["Jadv_div_intZ"] + PV_terms["Jtherm_div_intZ"]
    PV_residue = rhoXq_t + PV_terms["J_div_total_intZ"] 
    PV_residue_percentage = np.abs(PV_residue).mean(["XC", "YC"]) / np.abs(rhoXq_t).mean(["XC", "YC"]) * 100

    lns1 = ax.plot(PV_terms.time, rhoXq_t.mean(["XC", "YC"]), label = "$\\rho_O$ q_t")
    lns2 = ax.plot(PV_terms.time, -PV_terms["J_div_total_intZ"].mean(["XC", "YC"]), label = "-$\\nabla \\cdot$J_total", color="k")
    lns3 = ax.plot(PV_terms.time, PV_residue.mean(["XC", "YC"]), label = "PV_res", color="0.5", linestyle="-")

    SS_tot = ((rhoXq_t.mean(["XC", "YC"]) - rhoXq_t.mean(["XC", "YC"]).mean("time") )**2).sum()
    SS_res = ((PV_residue.mean(["XC", "YC"]))**2).sum()
    Rsqrd = 1 - SS_res / SS_tot

    rmse = np.sqrt(np.mean(PV_residue.mean(["XC", "YC"])**2 ) )
    # axr = ax.twinx()
    # lns4 = axr.plot(PV_terms.time, PV_residue_percentage, color="0.5", linestyle="--", label="PV_res %")

    # axr.set_ylabel("PV_res Percentage")
    ax.set_ylabel("PV tendency $(kgm^{-3}s^{-2})$")
    ax.grid()
    

    if (type(ymin) == float ) and (type(ymax) == float):
        ax.set_ylim(ymin, ymax)
    lns = lns1 + lns2 + lns3
    labels = [l.get_label() for l in lns]
    ax.legend(lns, labels, loc=0)
    return rmse, Rsqrd


def compute_cumsum(gds):
    return gds.cumsum()

def compute_cumsum_with_qt0_IV(gds, qt0, delta_t=1*86400):
    # a function that time integrates the budget terms with qt0 as the IV
    gds = (gds).mean(["i", "j"])#.groupby(PV_terms.time.dt.year).apply(compute_cumsum) * delta_t
    gds = gds.load()
    gds = gds.cumsum() * delta_t
    gds = gds - gds[0]
    gds = gds - qt0
    return gds


def plot_PV_Jterms_rates_cumulative(PV_terms, ax=None, ymin=None, ymax=None, plot_legend = True, save=False, savename="./Untitled.jpg", wd=190/25.4, ht=230*0.5/25.4, delta_t=1*86400):

    if not ax:
        fig = plt.figure(figsize=(wd, ht))
        gs = gridspec.GridSpec(3, 1, height_ratios=[0.1, 0.05, 1])
        ax = plt.subplot(gs[2, 0])
        legend_ax = plt.subplot(gs[0,0])
        legend_ax.axis("off")

    if delta_t >= 30*86400:
        print("Using monthly time axis for plotting")
        time = PV_terms.T.values #To next time it is run!!
        month = np.array([t.month for t in time])
        days = np.array([t.day for t in time])
        converted_time = (days-1)/30 + month + (PV_terms.T.dt.year - PV_terms.T.dt.year[0]) * 12
    elif delta_t >= 1*86400:
        print("Using daily time axis for plotting")
        time = PV_terms.time.values #To next time it is run!!
        days = np.array([t.day for t in time])
        month = np.array([t.month for t in time])
        converted_time = days + (month - 1) * 30  + (PV_terms.time.dt.year - PV_terms.time.dt.year[0]) * 360 # Approximate day of year
    else:
        print("Using hourly time axis for plotting")
        time = PV_terms.T.values #To next time it is run!!
        hour = np.array([t.hour for t in time])
        minute = np.array([t.minute for t in time])
        days = np.array([t.day for t in time])
        converted_time = hour * 60 + minute + (days - 1) * 1440  # Approximate minute of month

    q_total_intZ = PV_terms["q_total_intZ"]
    q_total_t0 = q_total_intZ.isel(time=0).mean(["i", "j"]) * PV_terms.rho0
    q_total_intZ = q_total_intZ.mean(["i", "j"])

    Jtotal = PV_terms["JB_div_intZ"] + PV_terms["JF_div_intZ"] + PV_terms["Jadv_div_intZ"] #+ PV_terms["Jtherm_div_intZ"]
    # Jtotal = (Jtotal).mean(["XC", "YC"])
    # Jtotal = Jtotal.load()
    # Jtotal[0] = 0
    # Jtotal = Jtotal.cumsum() * delta_t
    # Jtotal = -Jtotal + q_total_t0
    Jtotal = compute_cumsum_with_qt0_IV(Jtotal, q_total_t0, delta_t=delta_t)
    JB_intT = compute_cumsum_with_qt0_IV(PV_terms["JB_div_intZ"], q_total_t0, delta_t=delta_t)
    JF_intT = compute_cumsum_with_qt0_IV(PV_terms["JF_div_intZ"], q_total_t0, delta_t=delta_t)
    Jadv_intT = compute_cumsum_with_qt0_IV(PV_terms["Jadv_div_intZ"], q_total_t0, delta_t=delta_t)

    residual = q_total_intZ * PV_terms.rho0 + Jtotal

    ax.plot(converted_time, -q_total_intZ * PV_terms.rho0, label = "$-\\rho_O$ q", color="k", linestyle="--")
    ax.plot(converted_time, residual, label="res.", color = "0.5", linestyle="-.")

    ax.plot(converted_time, Jtotal, label="J$_{\\mathregular{total}}$", color="k")
    ax.plot(converted_time, JB_intT, label = "$\\int \\nabla \\cdot$JB dt", color="r")
    ax.plot(converted_time, JF_intT, label = "$\\int \\nabla \\cdot$JF dt", color="g")
    ax.plot(converted_time, Jadv_intT, label = "$\\int \\nabla \\cdot$Jadv dt", color="b")

    ax.fill_between(converted_time, Jtotal, -q_total_intZ * PV_terms.rho0, color="0.8", alpha=0.5)
    ax.fill_between(converted_time, residual, color="0.6", alpha=0.1)

    ax.set_title("Shaded area = Integrated PV imbalance\n $\\rho_O q + \\int (\\nabla \\cdot J_{total}) dt = residual$\n")

    if (type(ymin) == float) and (type(ymax) == float):
        ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Vertically Integrated PV budget terms $(kgm^{-3}s^{-1})$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0,0))
    ax.set_xticks(converted_time, minor=False)
    #ax.set_xticks(PV_terms.time[::1].dt.month, minor=False)
    #ax.set_xlim(PV_terms.time.dt.month[0], PV_terms.time.dt.month[-1])
    time_label = []
    if delta_t >= 1*86400:
        for d, m in zip(days, month):
            time_label.append(str(m).zfill(2)+"-"+str(d).zfill(2))
    else:
        for h, m in zip(hour, minute):
            time_label.append(str(h).zfill(2)+":"+str(m).zfill(2))
    ax.set_xticklabels(time_label, rotation=45)

    ax.grid(which="minor", linewidth=0.2)
    ax.axhline(y=0, color='k', linewidth=1)
    ax.grid()
    if plot_legend:
        handles, labels = ax.get_legend_handles_labels()
        legend_ax.legend(handles, labels, ncol=5, loc="upper center")
        
    if save:
        plt.savefig(savename, dpi=150, bbox_inches="tight")

    print("Mean absolute PV residual: ", '{:.3e}'.format(np.mean(np.abs(residual.values))), 'kgm^{-3}s^{-1}')
    print("Max absolute PV residual: ", '{:.3e}'.format(np.max(np.abs(residual.values))), 'kgm^{-3}s^{-1}')




def add_annual_IV(gds, q_total):
    year = gds.time.dt.year.values[0]
    q_IV = q_total.sel(time = str(year)).isel(time = 0)
    return gds + q_IV * 1035.


def plot_PV_Jterms_rates_cumulative_yearly(PV_terms, ax=None, ymin=None, ymax=None, plot_legend = True, save=False, savename="./Untitled.jpg"):

    if not ax:
        fig = plt.figure(figsize=(190/25.4, 230*0.5/25.4))
        ax = plt.subplot()

    delta_t = 5. * 86400.

    q_total_intZ = PV_terms["q_total_intZ"]
    q_total_t0 = q_total_intZ.isel(time=0).mean(["XC", "YC"]) * PV_terms.rho0
    q_total_intZ = q_total_intZ.mean(["XC", "YC"])

    years = np.unique(PV_terms.time.dt.year)
    ind_nan = np.zeros(len(PV_terms.time))
    for i in range(len(years)):
       ind_nan[np.argwhere(PV_terms.time.dt.year.values == years[i])[0][0]] = 1

    JB_curve = PV_terms["JB_div_intZ"].mean(["XC", "YC"]).groupby(PV_terms.time.dt.year).apply(compute_cumsum) * delta_t
    JF_curve = PV_terms["JF_div_intZ"].mean(["XC", "YC"]).groupby(PV_terms.time.dt.year).apply(compute_cumsum) * delta_t
    Jadv_curve = PV_terms["Jadv_div_intZ"].mean(["XC", "YC"]).groupby(PV_terms.time.dt.year).apply(compute_cumsum) * delta_t

    JB_curve = ma.masked_array(JB_curve, mask=ind_nan)
    JF_curve = ma.masked_array(JF_curve, mask=ind_nan)
    Jadv_curve = ma.masked_array(Jadv_curve, mask=ind_nan)



    Jtotal = PV_terms["JB_div_intZ"] + PV_terms["JF_div_intZ"] + PV_terms["Jadv_div_intZ"]
    Jtotal = (Jtotal).mean(["XC", "YC"]).groupby(PV_terms.time.dt.year).apply(compute_cumsum) * delta_t
    Jtotal = (-Jtotal).groupby(PV_terms.time.dt.year).apply(add_annual_IV, args=[q_total_intZ] )


    ax.plot(PV_terms.time, -JB_curve, label = "$\\int \\nabla \\cdot$JB dt", color="r")
    ax.plot(PV_terms.time, -JF_curve, label = "$\\int \\nabla \\cdot$JF dt", color="b")
    ax.plot(PV_terms.time, -Jadv_curve, label = "$\\int \\nabla \\cdot$Jadv dt", color="0.5")

    ax.plot(PV_terms.time, q_total_intZ * PV_terms.rho0, label = "$\\rho_O$ q", color="k")
    ax.plot(PV_terms.time, Jtotal, label="J$_{\\mathregular{total}}$", color="k", linestyle="--")

    if (type(ymin) == float) and (type(ymax) == float):
        ax.set_ylim(ymin, ymax)
    ax.set_ylabel("PV budget terms $(kgm^{-3}s^{-1})$")
    ax.set_xticks(PV_terms.time[::6].values, minor=True)
    ax.set_xticks(PV_terms.time[::18].values, minor=False)

    ax.set_xlim(PV_terms.time.values[0], PV_terms.time.values[-1])
    time_label = []
    for t in PV_terms.time[::18]:
        time_label.append(str(t.dt.month.values)+"-"+str(t.dt.year.values))
    ax.set_xticklabels(time_label, rotation=45)

    ax.grid(which="minor", linewidth=0.2)
    ax.grid()
    if plot_legend:
        ax.legend(ncol=5, loc="upper center")
        
    if save:
        plt.savefig(savename, dpi=150, bbox_inches="tight")




def plot_PV_Jterms(PV_terms, siarea, ax=None, axSI = None, ymin=None, ymax=None, delta_t=1*86400):
    if (not ax) and (not axSI):
        fig = plt.figure(figsize=(190*2/25.4, 230*1/25.4))
        gs = gridspec.GridSpec(2, 1, wspace=None, hspace=None, height_ratios=[0.25, 1])
        ax = plt.subplot(gs[1,0])
        axSI = plt.subplot(gs[0,0])
    axSI.set_frame_on(False)
    axSI.patch.set_visible(False)

    # Create converted day axis
    if delta_t >= 30*86400:
        print("Using monthly time axis for plotting")
        time = PV_terms.time.values #To next time it is run!!
        month = np.array([t.month for t in time])
        days = np.array([t.day for t in time])
        converted_time = month + (PV_terms.time.dt.year - PV_terms.time.dt.year[0]) * 12 + (days-1)/30
    elif delta_t >= 1*86400:
        print("Using daily time axis for plotting")
        time = PV_terms.time.values #To next time it is run!!
        days = np.array([t.day for t in time])
        month = np.array([t.month for t in time])
        converted_time = days + (month - 1) * 30  + (PV_terms.time.dt.year - PV_terms.time.dt.year[0]) * 360 # Approximate day of year
    else:
        print("Using hourly time axis for plotting")
        time = PV_terms.T.values #To next time it is run!!
        hour = np.array([t.hour for t in time])
        minute = np.array([t.minute for t in time])
        days = np.array([t.day for t in time])
        converted_time = hour * 60 + minute + (days - 1) * 1440  # Approximate minute of month
    
    #offset_converted_time = converted_time[:-1] + (converted_time[1]-converted_time[0])/2
    # internal = converted[1:-1] and offset

    q_total = PV_terms["q_total_intZ"] / delta_t # convert to per second

    #dq_total_dt = PV_terms["q_total_intZ"].diff("T", label="lower") / delta_t  # convert to per second
    #dq_total_dt = dq_total_dt.where(np.isfinite(dq_total_dt))
    #dq_total_dt.assign_coords(T=offset_converted_time)
    #dq_total_dt = dq_total_dt.assign_coords(T=num2date( date2num(PV_terms.T[:-1]) + (date2num(PV_terms.T[1])-date2num(PV_terms.T[0]))/2 ))
    dq_total_dt = time_derivative(PV_terms["q_total_intZ"], delta_t=delta_t, timeax=PV_terms.time)

    #internal_converted_time = np.sort(np.concatenate((converted_time[1:-1], offset_converted_time)))
    #internal_times = np.sort(np.concatenate((PV_terms['T'][1:-1].values, dq_total_dt['T'].values)))

    ax.plot(converted_time, -PV_terms.rho0 * dq_total_dt.mean(["i", "j"]), label = "$-d(\\rho_O$ q)/dt", color="k", linestyle="--") # was q_total before d/dt included
    ax.plot(converted_time, PV_terms["JB_div_intZ"].mean(["i", "j"]), label = "$\\nabla \\cdot$JB", color="r")
    ax.plot(converted_time, PV_terms["JF_div_intZ"].mean(["i", "j"]), label = "$\\nabla \\cdot$JF", color="g")
    ax.plot(converted_time, PV_terms["Jadv_div_intZ"].mean(["i", "j"]), label = "$\\nabla \\cdot$Jadv", color="b")
    #ax.plot(converted_month, PV_terms["Jtherm_div_intZ"].mean(["X", "Y"]), label = "$\\nabla \\cdot$Jtherm", color="magenta")
    J_div_total_intZ = PV_terms["JB_div_intZ"] + PV_terms["JF_div_intZ"] + PV_terms["Jadv_div_intZ"] #+ PV_terms["Jtherm_div_intZ"]
    ax.plot(converted_time, J_div_total_intZ.mean(["i", "j"]), label = "$\\nabla \\cdot$J$_{\\mathregular{total}}$", color="k")

    #internal_dq_total_dt = dq_total_dt.interp(T=internal_times)
    #internal_J_div_total_intZ = J_div_total_intZ.interp(T=internal_times)
    residual = PV_terms.rho0 * dq_total_dt + J_div_total_intZ

    ax.plot(converted_time, residual.mean(["i", "j"]), label="residual", color = "0.5", linestyle="-.")
    ax.fill_between(converted_time, residual.mean(["i", "j"]), color="0.6", alpha=0.1)
    ax.fill_between(converted_time, J_div_total_intZ.mean(["i", "j"]), -PV_terms.rho0 * dq_total_dt.mean(["i", "j"]), color="0.8", alpha=0.5)

    if (type(ymin) == float) and (type(ymax) == float):
        ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Vertically Integrated PV tendency terms $(kgm^{-3}s^{-2})$")
    ax.set_xticks(converted_time[::3], minor=False)
    ax.set_xticks(converted_time, minor=True)
    #ax.set_xlim(PV_terms.time.values[0], PV_terms.time.values[-1])
    time_label = []
    if delta_t >= 1*86400:
        for d, m in zip(days, month):
            if d == 6:
                time_label.append(str(m).zfill(2)+"-"+str(d).zfill(2))
            else:
                time_label.append("")
    else:
        for h, m in zip(hour, minute):
            time_label.append(str(h).zfill(2)+":"+str(m).zfill(2))

    ax.set_xticklabels(time_label[::3], rotation=45)

    converted_time_SI = converted_time#(siarea.time.dt.month-2)%12+2
    axSI.plot(converted_time_SI, siarea)
    axSI.grid()
    axSI.set_ylabel("SI ($m^2$)")
    axSI.set_xticks(converted_time_SI)
    axSI.set_xticklabels([])
    axSI.set_ylim(-0.01*siarea.max(), 1.1*siarea.max())
    #axSI.set_xlim(PV_terms.time.values[0], PV_terms.time.values[-1])

    ax.grid()
    ax.legend(ncol=2)
    # remove nan from residual for printing
    #residual = residual.where(np.isfinite(residual)).mean(["X", "Y"])
    #print("Mean absolute PV residual: ", '{:.3e}'.format(np.mean(np.abs(residual.values))), 'kgm^{-3}s^{-2}')
    #print("Max absolute PV residual: ", '{:.3e}'.format(np.max(np.abs(residual.values))), 'kgm^{-3}s^{-2}')
    return ax, axSI

def plot_JintZ_map(Jterm, mapax):
    
    #    topView.plot_fields_orthographic(Jterm, 
    #                                 Jterm.XC, Jterm.YC, 0, 1, cmap="viridis", mapax=mapax, plot_latlon_labels=False,
    #                                xticks=np.arange(-180, 180.01, 60))        
    return