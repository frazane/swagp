library(mchdwh)
library(stringr)
library(arrow)

# param_short <- c("fkl010h0", "dkl010h0", "fkl010h1")
param_short <- "fkl010h1"

dwhget_args <- list(
    param_short = param_short,
    # year = 2019,
    # month = 1,
    # day = 1,
    reshape = "tsp"
)

stations_args <- list(
    latitude = c(43.62413, 49.46384),
    longitude = c(2.6967576, 12.455181),
    meas_site_type = c(
        "ARPAE Emilia-Romagna", "ARPA Piemonte", "ARPA Lombardei",
        "DWD", "IMIS-Stationen", "INNET", "Kanton Aargau",
        "Kanton Basel Luft", "Kanton Graubünden Luft", "Kanton Neuenburg",
        "Kanton Tessin Luft", "Kanton Wallis Luft", "MeteoFrance",
        "NABEL", "Ostluft", "SMN", "Suedtirol", "Trentino",
        "Valle Aosta", "Vorarlberg", "ZAMG"
    )
)


stations <- do.call(station_info, stations_args)
param_at_station <- t(is_param_at_station(param_short=param_short, nat_abbr=stations$nat_abbr))
idx = as.vector(apply(param_at_station, 1, all))
stations_with_all_params <- stations[idx,]
stations_with_all_params <- stations_with_all_params[order(stations_with_all_params$nat_abbr),]
dwhget_args$nat_abbr <- stations_with_all_params$nat_abbr

write_csv_arrow(stations_with_all_params, "/scratch/mch/fzanetta/data/swagp/dwh/stations_metadata.csv")

for (p in param_short) {
    param_meta_data <- installation_info(
        param_short=p,
        station_id=stations_with_all_params$station_id,
        output=c("nat_abbr", "meas_site_height", "height_on_roof", "height_ag", "installation_height")
    )
    out_fn <- str_interp("/scratch/mch/fzanetta/data/swagp/dwh/${p}_metadata.csv")
    write_csv_arrow(param_meta_data, out_fn)
}

# dummy request to warm up (sometimes the first request fails)
# dwhget_surface(param_short=param_short, year=2020, reshape="tsp", nat_abbr="ABO")


for (station in dwhget_args$nat_abbr) {

    out_fn <- str_interp("/scratch/mch/fzanetta/data/swagp/dwh/dataset/${station}.parquet")

    # if the file already, skip loop iteration
    if (file.exists(out_fn)) {
        cat(sprintf("File %s already exists. Skipping...\n", out_fn))
        next
    }

    tryCatch({
        out <- dwhget_surface(param_short=param_short, year=2020:2024, reshape="tsp", nat_abbr=station)
        
        write_parquet(out, out_fn)
        cat("Saved: ", out_fn, "\n")
    }, error = function(e){
        cat("Error in dwhget_surface for ", station, ". Continuing...\n")
    })
}

# # warm up (?)
# tryCatch({
#     out <- dwhget_surface(param_short=param_short, year=2019, month=1, reshape="tsp", nat_abbr=stations_with_all_params$nat_abbr)
# }, error = function(e) {
#     cat("Error in warm up. Continuing...\n")
# })

for (year in 2024:2024) {
    for (month in 1:9) {

        dwhget_args$year <- year
        dwhget_args$month <- month 
        out_fn <- str_interp("/scratch/mch/fzanetta/data/swagp/dwh/dataset/${year}_$[02i]{month}.parquet")

        # Check if file already exists
        if (!file.exists(out_fn)) {
            out <- do.call(dwhget_surface, dwhget_args)
            write_parquet(out, out_fn)
        } else {
            cat(sprintf("File %s already exists. Skipping...\n", out_fn))
        }
    }
}
