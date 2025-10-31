""" A script to extract COSMO-1E control run surface wind fields.
"""
import logging
import multiprocessing
import re
import glob
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import dask
from dask.distributed import Client, LocalCluster
from dask.diagnostics.progress import ProgressBar
import xarray as xr

logging.basicConfig(
    level="INFO",
    stream=sys.stdout,
    format="%(levelname)s: [%(filename)s, line %(lineno)s] - %(message)s ",
)
log = logging.getLogger(__name__)

# INPUT_DIR = Path("/store/s83/osm/KENDA-1/")
INPUT_DIR = Path("/store_new/mch/msopr/osm/KENDA-1/")
OUTPUT_DIR = Path("/scratch/mch/fzanetta/data/swagp")
MAX_PROCESSES = 15
RENAME_MAP = {
    "x_1": "x",
    "y_1": "y",
    "lon_1": "lon",
    "lat_1": "lat",
}


def create_namelist(
    ana_input_dir: str, fg_input_dir: str, out_dir: str, date: str
) -> str:

    out_data_dir = out_dir / "fieldextra_output"
    out_nl_dir = out_dir / "fieldextra_namelists"
    out = f"""
        &RunSpecification
            additional_profiling       = .true.
            strict_nl_parsing          = .true.
            verbosity                  = "moderate"
            diagnostic_length          = 110
            soft_memory_limit          = 300.0 
            out_cost_expensive         = 1000
            out_production_pooltime    = .true.
            out_production_granularity = 200
            n_ompthread_total          = 3
            n_ompthread_collect        = 2
            n_ompthread_generate       = 1
        /

        &GlobalResource
            dictionary               = "/scratch/mch/jenkins/fieldextra/balfrin/resources/dictionary_cosmo.txt"
            grib_definition_path     = "/scratch/mch/jenkins/fieldextra/balfrin/resources/eccodes_definitions_cosmo", 
                                        "/scratch/mch/jenkins/fieldextra/balfrin/resources/eccodes_definitions_vendor"
            grib2_sample             = "/scratch/mch/jenkins/fieldextra/balfrin/resources/eccodes_samples/COSMO_GRIB2_default.tmpl"
            rttov_coefs_path         = "/scratch/mch/jenkins/fieldextra/balfrin/resources/rttov_coefficients"
        /

        &GlobalSettings
            default_model_name      = "cosmo-1e"
            location_to_gridpoint   = "sn" 
            slice_to_gridpoint      = "nn" 
            slice_resolution_factor = 0.5
            slice_upscaling_factor  = 10
            auxiliary_metainfo      = "localNumberOfExperiment=309"
        /

        &ModelSpecification
            model_name         = "cosmo-1e"
            earth_axis_large   = 6371229.
            earth_axis_small   = 6371229.
            hydrometeor        = "QR", "QG", "QS"
            precip_all         = "RAIN_GSP", "SNOW_GSP", "GRAU_GSP"
            precip_snow        = "SNOW_GSP", "GRAU_GSP"
            precip_rain        = "RAIN_GSP"
            precip_convective  =
            precip_gridscale   = "RAIN_GSP", "SNOW_GSP", "GRAU_GSP"
        /

        &ModelSpecification
            model_name         = "inca-1"
            earth_axis_large   = 6371229.
            earth_axis_small   = 6371229.
        /

        &Process
            in_file  = "/store_new/mch/msopr/osm/KENDA-1/ANA24/det/laf2024060322"
            out_type = "INCORE" /
            &Process in_field    = "FR_LAND" /
            &Process in_field    = "FR_LAKE" /
            &Process in_field    = "SOILTYP" /
            &Process in_field    = "HSURF", tag='GRID' /


        &Process
            in_file           = "/users/mbuzzi/inca/DIV/inca_topo_levels_hsurf_ccs4_nc.gb1"
            in_model_name     = "inca-1"
            out_type          = "INCORE"
        /
        &Process in_field="HSURF", tag="hsurf_inca", reference_field=.false. /


        &Process
            in_file = "{ana_input_dir}/lafsurf<YYYYMMDDHH:{date}00>_det"
            tstart=0, tstop=23, tincr=1,
            in_regrid_target         = "GRID"
            in_regrid_method         = "average,square,0.9"
            in_regrid_all            = .TRUE.
            out_file                 = "{out_data_dir}/__tmp_co1_analysis_{date}_inca.gb2"
            out_type                 = "GRIB2"
            out_type_justontime      = "no"
        /

        &Process in_field = "U_10M", poper="n2geog" /
        &Process in_field = "V_10M", poper="n2geog" /
        
        &Process
            in_file = "{fg_input_dir}/lffsurf<YYYYMMDDHH:{date}00>_det"
            tstart=0, tstop=23, tincr=1,
            in_regrid_target         = "GRID"
            in_regrid_method         = "average,square,0.9"
            in_regrid_all            = .TRUE.
            out_file                 = "{out_data_dir}/__tmp_co1_analysis_{date}_inca.gb2"
            out_type                 = "GRIB2"
            out_type_justontime      = "no"
        /

        &Process in_field = "VMAX_10M" /
        
        &Process tmp1_field = "U_10M" /
        &Process tmp1_field = "V_10M" /
        &Process tmp1_field = "VMAX_10M" /
        
        &Process out_field = "U_10M" /
        &Process out_field = "V_10M" /
        &Process out_field = "VMAX_10M" /

        &Process
            in_file = "{out_data_dir}/__tmp_co1_analysis_{date}_inca.gb2"
            in_size_vdate = 24
            in_regrid_target = "hsurf_inca"
            in_regrid_method = "next_neighbour,square,1.5"
            in_regrid_all = .true.
            out_file                 = "{out_data_dir}/co1_analysis_{date}_inca.nc"
            out_type                 = "NETCDF"
            out_type_ncdeflate       = 1
            out_type_ncshuffle       = .true.
            out_type_ncformat        = "nc4_classic"
            out_type_ncunlimitedtime = .false.
            out_type_ncaspect        = "simplified"
            out_type_nccoordbnds     = .false.
            out_type_justontime      = "no"
        /

        &Process in_field = "U_10M" /
        &Process in_field = "V_10M" /
        &Process in_field = "VMAX_10M" /

        &Process out_field = "U_10M" /
        &Process out_field = "V_10M" /
        &Process out_field = "VMAX_10M" /


    """

    namelist_path = out_nl_dir / date
    with open(namelist_path, mode="w") as f:
        f.write(out)
    return namelist_path


def process_date(date, namelist):
    result = subprocess.run(
        f"/users/oprusers/osm/bin/fieldextra {namelist}",
        stdout=subprocess.PIPE,
        check=True,
        shell=True,
    )
    if "Program successfully completed" in str(result.stdout):
        print(f"Successfully generated file for date: {date}")
        return True
    else:
        raise RuntimeError(f"Fieldextra failed for date {date}!")


def process_hsurf(namelist):
    result = subprocess.run(
        f"/users/oprusers/osm/bin/fieldextra {namelist}",
        stdout=subprocess.PIPE,
        check=True,
        shell=True,
    )
    if "Program successfully completed" in str(result.stdout):
        print(f"Successfully generated file for hsurf")
        return True
    else:
        raise RuntimeError(f"Fieldextra failed for hsurf!")


def preproc_netcdf(ds: xr.Dataset):
    # ds = ds.persist()
    ds = ds.rename(RENAME_MAP)
    if "time" in ds.dims:
        date = re.search(r"\d{8}", ds.encoding["source"])[0]
        date = datetime.strptime(date, "%Y%m%d")
        times = np.datetime64(date) + (ds["time"].values - 1).astype("timedelta64[h]")
        ds["time"] = times.astype("datetime64[ns]")
    ds.attrs = {
        "institution": "MeteoSwiss (NMC Switzerland)",
        "source": "COSMO-1E",
        "crs": "EPSG:2056",
    }
    ds = ds.drop_vars("grid_mapping_1")
    ds = ds.assign_coords(lon=ds["lon"], lat=ds["lat"])
    return ds


def read_netcdfs(files, transform_func=None):
    def process_one_path(path):
        with xr.open_dataset(path, decode_cf=False) as ds:
            if transform_func is not None:
                ds = transform_func(ds)
            # ds.load()
            return ds

    paths = sorted(glob.glob(files))
    datasets = [dask.delayed(process_one_path)(p) for p in paths]
    combined = xr.concat(dask.compute(datasets)[0], "time")
    return combined


def find_files(base_dir: Path, pattern: str, years=list[str] | str) -> tuple[list]:
    years = list(years)
    files = []
    for y in years:
        files += sorted(list(base_dir.glob(pattern.format(y[-2:]))))
    timestamps = [re.search(r"\d{10}", f.as_posix())[0] for f in files]
    return files, timestamps


def main():
    # years = ["2021", "2022", "2023", "2024"]
    years = ["2024"]
    anafiles, anatimestamps = find_files(
        INPUT_DIR, "ANASURF{}/det/lafsurf*_det", years=years
    )
    fgfiles, fgtimestamps = find_files(
        INPUT_DIR, "FGSURF{}/det/lffsurf*_det", years=years
    )

    log.info(f"Found {len(anafiles)} analysis files")
    log.info(f"Found {len(fgfiles)} first guess files")
    log.info(f"First analysis file: {anafiles[0]}, last: {anafiles[-1]}")

    if set(anatimestamps) != set(fgtimestamps):
        log.info("Available timestamps are different! Taking the intersection.")
    timestamps = sorted(list(set(anatimestamps) & set(fgtimestamps)))

    anafiles = [
        f for f in anafiles if re.search(r"\d{10}", f.as_posix())[0] in timestamps
    ]
    fgfiles = [
        f for f in fgfiles if re.search(r"\d{10}", f.as_posix())[0] in timestamps
    ]

    dates = [t[:-2] for t in timestamps if t[-2:] == "00"][:]
    dates = dates[:-1]  # exclude today
    # dates = dates[-20:]  # debug
    anadatefiles = [f for f in anafiles if f.as_posix()[-6:] == "00_det"][:]
    fgdatefiles = [f for f in fgfiles if f.as_posix()[-6:] == "00_det"][:]

    # run fieldextra subprocesses asynchronously
    consecutive_fails = 0
    with multiprocessing.Pool(processes=MAX_PROCESSES) as pool:
        results = []
        for i, date in enumerate(dates):
            # log.info("")

            ana_input_dir = anadatefiles[i].parents[0]
            fg_input_dir = fgdatefiles[i].parents[0]

            filename = OUTPUT_DIR / "fieldextra_output" / f"co1_analysis_{date}_inca.nc"
            if filename.exists():
                log.info(f"{filename} already exists, skipping...")
                continue

            namelist = create_namelist(ana_input_dir, fg_input_dir, OUTPUT_DIR, date)

            log.info(f"Created namelist: {namelist}")

            results.append(pool.apply_async(process_date, args=(date, namelist)))

        for r in results:
            try:
                r.get()
                consecutive_fails = 0
            except Exception as e:
                consecutive_fails += 1
                if consecutive_fails > 1:
                    raise e

    # delete intermediate files
    for file in (OUTPUT_DIR / "fieldextra_output").glob("__tmp*"):
        file.unlink(missing_ok=True)

    # run fieldextra for HSURF (just once)
    # process_hsurf("/users/fzanetta/scripts/co1_hsurf_inca.nl")

    client = Client(
        LocalCluster(
            n_workers=1, memory_limit="100GiB", processes=False, threads_per_worker=5
        )
    )
    # collect results with xarray and preprocess
    log.info("Reading all fieldextra outputs...")
    name = "co1_analysis*_inca.nc"
    open_kwargs = dict(
        chunks=-1, decode_cf=False, decode_times=False, inline_array=False
    )
    ds = xr.open_mfdataset(
        (OUTPUT_DIR / "fieldextra_output"/ name).as_posix(),
        **open_kwargs,
        # parallel=True,
        preprocess=preproc_netcdf,
        engine="netcdf4",
    )
    chunks = {"time": "512MB", "x": -1, "y": -1}
    ds: xr.Dataset = dask.optimize(ds.chunk(chunks))[0]

    # ds = preproc_netcdf(ds)
    hsurf = preproc_netcdf(
        xr.open_dataset(OUTPUT_DIR / "auxiliary/co1_hsurf_inca.nc", **open_kwargs)
    )
    hsurf = hsurf.chunk(-1)
    ds = ds.assign_coords({"HSURF": hsurf["HSURF"].compute()})

    log.info(ds)

    log.info("Writing zarr archive...")
    with ProgressBar():
        # write to zarr
        ds.to_zarr(
            OUTPUT_DIR / "cosmo1e_raw_inca.zarr",
            mode="w",
            compute=True,
        )
    client.shutdown()


if __name__ == "__main__":
    main()

    # client.close()

    # files = (OUTPUT_DIR / "co1_analysis_202*.nc").as_posix()
    # # files = glob.glob(files)
    # open_kwargs = dict(
    #     chunks=-1, decode_cf=False, decode_times=False, inline_array=False
    # )
    # we = xr.open_mfdataset(
    #     files, **open_kwargs, parallel=True, preprocess=preproc_netcdf
    # )

    # we = dask.optimize(we.chunk({"time": "512MB"}))

    # client = Client(
    #     LocalCluster(
    #         n_workers=10, memory_limit="100GiB", processes=True, threads_per_worker=2
    #     )
    # )

    # with ProgressBar():
    #     # with dask.config.set(scheduler="processes", num_workers=20):
    #     # write to zarr
    #     we[0].to_zarr(
    #         "/scratch/fzanetta/mlpp/wind-analysis/cosmo1e_raw_inca.zarr",
    #         mode="w",
    #         compute=True,
    #     )
