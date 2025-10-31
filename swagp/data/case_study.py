import xarray as xr

EVENTS_IDX = {
    "northfoehn_20220132": slice("2022-01-31T00:00", "2022-02-01T23:00"),
    "northfoehn_20231223": slice("2023-12-23T00:00", "2023-12-23T23:00"),
    "mathis_20230331": slice("2023-03-31T00:00", "2023-04-01T23:00"),
    "bise_20230226": slice("2023-02-26T00:00", "2023-02-27T23:00"),
    "random_20240401": slice("2024-04-01T00:00", "2024-04-01T23:00"),
    "NW-storm": slice("2024-01-24T00:00", "2024-01-25T23:00")
}

ac = [2664200, 1198700]
ac_buf = 20000

REGIONS_IDX = {
    "inca": {"x": slice(None, None), "y": slice(None,None)},
    "switzerland": {"x": slice(2.45e6, 2.85e6), "y": slice(0.98e6, 1.37e6)},
    "nw_switzerland": {"x": slice(2.55e6, 2.65e6), "y": slice(1.15e6, 1.25e6)},
    "ticino": {"x": slice(2.66e6, 2.76e6), "y": slice(1.06e6, 1.16e6)},
    "alpnach": {"x": slice(ac[0]-ac_buf, ac[0]+ac_buf), "y": slice(ac[1]-ac_buf, ac[1]+ac_buf)},
    "lachauxdefonds": {"x": slice(2.538e6, 2.568e6), "y": slice(1.202e6, 1.232e6)},
    }

def case_study_idx(event: str, region: str):
    return {"time": EVENTS_IDX[event], **REGIONS_IDX[region]}


def sel_case_study(
    nwp: xr.Dataset, topo: xr.Dataset, obs: xr.Dataset, event: str, region: str
):
    event_idx = case_study_idx(event, region)
    return (
        nwp.sel(event_idx),
        topo.sel(REGIONS_IDX[region]),
        obs.sel(time=event_idx["time"]),
    )
