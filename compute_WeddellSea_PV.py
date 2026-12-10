import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import h5py
import gsw
from matplotlib.axes import Axes
from cartopy.mpl.geoaxes import GeoAxes
GeoAxes._pcolormesh_patched = Axes.pcolormesh
from haversine import haversine
import numpy.ma as ma
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import pandas as pd
import sys
from xgcm import Grid
from xgcm.autogenerate import generate_grid_ds


import compute_PV_budget as PV
import importlib
importlib.reload(PV)


sys.path.append("../SO12_analysis/") 

import plot_topView_contourf as topView

grid = xr.open_dataset("/data/SOSE/SOSE/SO6/SETUP/grid.nc")

XC = grid.XC[0, :].values
XG = grid.XG[0, :].values
YC = grid.YC[:, 0].values
YG = grid.YG[:, 0].values
RC = grid.RC.values
RF = grid.RF.values

uvel = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_Uvel.nc", chunks={"time":72})
vvel = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_Vvel.nc", chunks={"time":72})
wvel = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_Wvel.nc", chunks={"time":72})
taux = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_oceTAUX.nc", chunks={"time":72})
tauy = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_oceTAUY.nc", chunks={"time":72})
strat = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_Strat.nc", chunks={"time":72})
theta = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_Theta.nc", chunks={"time":72})
salt = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_Salt.nc", chunks={"time":72})
pres = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_Pres.nc", chunks={"time":72})

SIarea = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_SeaIceArea.nc")
fwflx = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_oceFWflx.nc")
siheff = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_SeaIceHeff.nc")
mld = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_MLD.nc")

taux = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_oceTAUX.nc")
tauy = xr.open_dataset("/data/SOSE/SOSE/SO6/ITER135/bsose_Iter135_2013to2019_5day_oceTAUY.nc")


#time_inner = np.diff(uvel.time)
time_inner = uvel.time[:-1] + np.diff(uvel.time)*0.5

ds = xr.Dataset(coords = {"XC":(["XC"], XC, {'axis': 'X'}), 
                              "XG":(["XG"], XG, {'axis': 'X', 'c_grid_axis_shift': -0.5}), 
                              "YC":(["YC"], YC, {'axis':"Y"}), 
                              "YG":(["YG"], YG, {'axis':'Y', 'c_grid_axis_shift': -0.5}),
                             "Z":(["Z"], RC, {'axis':"Z"}), 
                              "Zl":(["Zl"], RF[:-1], {'axis':'Z', 'c_grid_axis_shift': -0.5}),
                              "time":(["time"], uvel.time.values, {'axis': 'T'}),
                              "time_inner":(["time_inner"], time_inner.values, 
                                            {'axis': 'T', 'c_grid_axis_shift':0.5})})

ds = ds.assign_coords({"dxC" : xr.DataArray(grid.DXC.values, dims=["YC", "XG"], 
                                    coords={"XG":(["XG"], XG, {'axis': 'X', 'c_grid_axis_shift': -0.5}), 
                                                            "YC":(["YC"], YC, {'axis':"Y"}), })})

ds = ds.assign_coords({"Depth" : xr.DataArray(grid.Depth.values, dims=["YC", "XC"],
                                        coords={"XC":(["XC"], XC, {'axis': 'X'}), 
                                                            "YC":(["YC"], YC, {'axis':"Y"}), })})

ds = ds.assign_coords({"dxG": xr.DataArray(grid.DXG.values, dims=["YG", "XC"],
                                        coords={"XC":(["XC"], XC, {'axis': 'X'}), 
                                                 "YG":(["YG"], YG, {'axis':'Y', 'c_grid_axis_shift': -0.5}),})})

ds = ds.assign_coords({"dyC": xr.DataArray(grid.DYC.values, dims=["YG", "XC"],
                                                  coords={"XC":(["XC"], XC, {'axis': 'X'}), 
                                                 "YG":(["YG"], YG, {'axis':'Y', 'c_grid_axis_shift': -0.5}),})})

ds = ds.assign_coords({"dyG": xr.DataArray(grid.DYG.values, dims=["YC", "XG"],
                                        coords={"XG":(["XG"], XG, {'axis': 'X', 'c_grid_axis_shift': -0.5}), 
                                                "YC":(["YC"], YC, {'axis':"Y"}), })})

ds = ds.assign_coords({"drF": xr.DataArray(grid.DRF.values, dims=["Z"],
                                                  coords={"Z":(["Z"], RC, {'axis':"Z"}), })})

ds = ds.assign_coords({"rA": xr.DataArray(grid.RAC.values, dims=["YC", "XC"],
                                            coords={"XC":(["XC"], XC, {'axis': 'X'}), 
                                                            "YC":(["YC"], YC, {'axis':"Y"}), })})

ds = ds.assign_coords({"rAw": xr.DataArray(grid.RAW.values, dims=["YC", "XG"],
                                coords={"XG":(["XG"], XG, {'axis': 'X', 'c_grid_axis_shift': -0.5}), 
                                                "YC":(["YC"], YC, {'axis':"Y"}), })})

ds = ds.assign_coords({"rAs": xr.DataArray(grid.RAC.values, dims=["YG", "XC"],
                                    coords={"XC":(["XC"], XC, {'axis': 'X'}), 
                                                 "YG":(["YG"], YG, {'axis':'Y', 'c_grid_axis_shift': -0.5}),})})

ds = ds.assign_coords({"rAz": xr.DataArray(grid.DXC.values * grid.DYC.values, dims=["YG", "XG"],
                                    coords={"XG":(["XG"], XG, {'axis': 'X', 'c_grid_axis_shift': -0.5}), 
                                                 "YG":(["YG"], YG, {'axis':'Y', 'c_grid_axis_shift': -0.5}),} )})

ds = ds.assign_coords({'drW': xr.DataArray(grid.hFacW.values * np.array([[grid.DRF.values]]).T, dims=["Z",
                                "YC", "XG"],
                            coords={"Z":(["Z"], RC, {'axis':"Z"}), "YC":(["YC"], YC, {'axis':"Y"}), 
                                    "XG":(["XG"], XG, {'axis': 'X', 'c_grid_axis_shift': -0.5}), })}) #vertical cell size at u point

ds = ds.assign_coords({'drS': xr.DataArray(grid.hFacS.values * np.array([[grid.DRF.values]]).T, dims=["Z",
                                "YG", "XC"],
                                coords={"Z":(["Z"], RC, {'axis':"Z"}), 
                                       "YG":(["YG"], YG, {'axis':'Y', 'c_grid_axis_shift': -0.5}),
                                       "XC":(["XC"], XC, {'axis': 'X'}), } )}) #vertical cell size at v point

ds = ds.assign_coords({'drC': xr.DataArray(grid.hFacC.values * np.array([[grid.DRF.values]]).T, dims=["Z",
                                "YC", "XC"],
                                coords={"Z":(["Z"], RC, {'axis':"Z"}),
                                        "YC":(["YC"], YC, {'axis':"Y"}),
                                       "XC":(["XC"], XC, {'axis': 'X'})} )}) #vertical cell size at tracer point

ds = ds.assign_coords({'drF': xr.DataArray(grid.hFacC * (grid.DRC.values[:-1] + grid.DRF*0), dims=["Zl",
                                "YC", "XC"],
                                coords={"Zl":(["Zl"], RF[:-1], {'axis':"Z", 'c_grid_axis_shift': -0.5}),
                                        "YC":(["YC"], YC, {'axis':"Y"}),
                                       "XC":(["XC"], XC, {'axis': 'X'})} )}) #vertical cell size at tracer point

ds = ds.assign_coords({'dtC': xr.DataArray(np.diff(uvel.time), dims=["time_inner"])})
ds = ds.assign_coords({'dtI': xr.DataArray([np.diff(time_inner)[0]]*len(uvel.time), dims=["time"])})



metrics = {
    ('X',): ['dxC', 'dxG'], # X distances
    ('Y',): ['dyC', 'dyG'], # Y distances
    ('Z',): ['drW', 'drS', 'drC', 'drF'], # Z distances
    ('T'):  ['dtC', 'dtI'], # T distances
    ('X', 'Y'): ['rA', 'rAz', 'rAs', 'rAw'] # Areas
}


ds["UVEL"] = uvel["UVEL"]
ds["VVEL"] = vvel["VVEL"]
ds["WVEL"] = wvel["WVEL"]
ds["SALT"] = salt["SALT"]
ds["THETA"] = theta["THETA"]
ds["PHIHYD"] = pres["PHIHYD"]
ds["SIarea"] = SIarea["SIarea"]
ds["ocetaux"] = taux["oceTAUX"]
ds["ocetauy"] = tauy["oceTAUY"]



ds_WS = ds.sel(XC = list(XC[1769:])+list(XC[0:179]), XG = list(XG[1769:])+list(XG[0:179]))

XG_WS = (ds_WS['XG'] + 180) % 360 - 180

XC_WS = (ds_WS['XC'] + 180) % 360 - 180

ds_WS = ds_WS.assign_coords(XG = (["XG"], XG_WS.values, {'axis': 'X', 'c_grid_axis_shift': -0.5}))

ds_WS = ds_WS.assign_coords(XC = (["XC"], XC_WS.values, {'axis': 'X'}))


metrics = {
    ('X',): ['dxC', 'dxG'], # X distances
    ('Y',): ['dyC', 'dyG'], # Y distances
    ('Z',): ['drW', 'drS', 'drC', 'drF'], # Z distances
    ('T'):  ['dtC', 'dtI'], # T distances
    ('X', 'Y'): ['rA', 'rAz', 'rAs', 'rAw'] # Areas
}
xgrid_WS = Grid(ds_WS, periodic="None", metrics=metrics,
                  boundary={"X":"extrapolate", "Y":"extrapolate", "Z":"extrapolate"} )



for y in range(2013, 2019):
    for m in range(1,13):
        if m < 10:
            m = "0"+str(m)
        with ds_WS.sel(time = str(y)+"-"+str(m) ) as ds_WS_slice:
            print(m, y)
            PV_WS = PV.compute_PV_terms(ds_WS_slice, xgrid_WS, return_full=False)
            PV_WS.to_netcdf("/data/SO12/sio-anarayanan/SO6/PV_WS_"+str(y)+"_"+str(m)+".nc")
            
    del(PV_WS)
