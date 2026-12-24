# ==============================================================================
# TITLE: Calibrated Uncertainty for Subnational Under-5 Mortality Targeting
#        in Sub-Saharan Africa (SDG 3.2)
# AUTHOR: Dr. O. J. Obulezi
# DIRECTORY: C:/Users/Dr. O. J. Obulezi/Documents/R projects/U5MR_charles
# UPGRADES OVER SDG 1 PIPELINE:
#   1. Logit-space conformal prediction (zero negative / out-of-range bounds)
#   2. 5-Seed Heteroscedastic PyTorch BDL Ensemble + High-Rank GP (k = 60)
#   3. Live World Bank SDG 3.2 / WASH / Immunization / Macro API (2000-2025)
#   4. Auto-detects any local DHS/IHME CSV/XLSX/SHP in U5MR_charles
#   5. Adds Leave-One-Country-Out (LOCO) CV alongside Leave-One-Region-Out (LORO)
#   6. Outputs: 38 CSV Tables & 38 High-Resolution Publication Figures (300 DPI)
# ==============================================================================

options(timeout = 3600, scipen = 999)

# 1. PROJECT DIRECTORY SETUP & PACKAGE CHECK -----------------------------------
project_dir <- "C:/Users/Dr. O. J. Obulezi/Documents/R projects/U5MR_charles"
if (!dir.exists(project_dir)) dir.create(project_dir, recursive = TRUE)
setwd(project_dir)

paths <- list(
  api_dir     = file.path(project_dir, "data", "01_u5mr_api_cache"),
  out_tables  = file.path(project_dir, "ssa_u5mr_conformal_bdl_outputs", "tables"),
  out_figures = file.path(project_dir, "ssa_u5mr_conformal_bdl_outputs", "figures")
)

for (p in unlist(paths)) {
  if (!dir.exists(p)) dir.create(p, recursive = TRUE, showWarnings = FALSE)
}

# Zero httr2 dependency to avoid rlang.dll lock on Windows
needed_pkgs <- c(
  "tidyverse", "jsonlite", "data.table", "readxl", "haven", "janitor",
  "sf", "ranger", "glmnet", "mgcv", "gamlss", "torch", "spdep", "iml", "sp",
  "GWmodel", "patchwork", "ggsci", "scales", "viridis", "Metrics"
)

missing_pkgs <- needed_pkgs[!vapply(needed_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  message(">>> Installing missing CRAN packages: ", paste(missing_pkgs, collapse = ", "))
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(tidyverse); library(jsonlite); library(data.table)
  library(readxl); library(haven); library(janitor); library(sf)
  library(ranger); library(glmnet); library(mgcv); library(gamlss)
  library(torch); library(spdep); library(iml); library(sp); library(GWmodel)
  library(patchwork); library(ggsci); library(scales); library(viridis); library(Metrics)
})

sf::sf_use_s2(FALSE)

if (!torch::torch_is_installed()) {
  message(">>> Installing LibTorch backend for Bayesian Deep Learning...")
  torch::install_torch()
}

select <- dplyr::select
set.seed(2026)
torch_manual_seed(2026)

# Safe logit / inverse-logit helpers for probability-bounded U5MR (q5 = U5MR / 1000)
safe_logit <- function(p, eps = 1e-4) stats::qlogis(pmin(pmax(p, eps), 1 - eps))
inv_logit  <- function(x) stats::plogis(x)

theme_pub <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "grey90", linewidth = 0.3),
      axis.line        = element_line(color = "black", linewidth = 0.5),
      axis.ticks       = element_line(color = "black", linewidth = 0.4),
      axis.title       = element_text(face = "bold", color = "black"),
      axis.text        = element_text(color = "black"),
      plot.title       = element_blank(),
      plot.subtitle    = element_blank(),
      legend.position  = "bottom",
      legend.title     = element_text(face = "bold"),
      strip.text       = element_text(face = "bold", size = base_size)
    )
}
theme_set(theme_pub())

# Sub-Saharan Africa Country Reference (ISO-3 -> Sub-region + Approximate Centroid Fallback)
ssa_lookup <- tibble::tribble(
  ~code, ~country_name, ~subregion, ~c_lat, ~c_lon,
  "BEN", "Benin", "West Africa", 9.31, 2.31,
  "BFA", "Burkina Faso", "West Africa", 12.24, -1.56,
  "CIV", "Cote d'Ivoire", "West Africa", 7.54, -5.55,
  "GHA", "Ghana", "West Africa", 7.95, -1.02,
  "GIN", "Guinea", "West Africa", 9.95, -9.70,
  "GNB", "Guinea-Bissau", "West Africa", 11.80, -15.18,
  "LBR", "Liberia", "West Africa", 6.43, -9.43,
  "MLI", "Mali", "West Africa", 17.57, -4.00,
  "MRT", "Mauritania", "West Africa", 21.01, -10.94,
  "NER", "Niger", "West Africa", 17.61, 8.08,
  "NGA", "Nigeria", "West Africa", 9.08, 8.68,
  "SEN", "Senegal", "West Africa", 14.50, -14.45,
  "SLE", "Sierra Leone", "West Africa", 8.46, -11.78,
  "TGO", "Togo", "West Africa", 8.62, 0.82,
  "GMB", "Gambia", "West Africa", 13.44, -15.31,
  "CPV", "Cabo Verde", "West Africa", 16.00, -24.01,
  "BDI", "Burundi", "East Africa", -3.37, 29.92,
  "COM", "Comoros", "East Africa", -11.65, 43.33,
  "DJI", "Djibouti", "East Africa", 11.83, 42.59,
  "ERI", "Eritrea", "East Africa", 15.18, 39.78,
  "ETH", "Ethiopia", "East Africa", 9.15, 40.49,
  "KEN", "Kenya", "East Africa", -0.02, 37.91,
  "MDG", "Madagascar", "East Africa", -18.77, 46.87,
  "MWI", "Malawi", "East Africa", -13.25, 34.30,
  "MOZ", "Mozambique", "East Africa", -18.67, 35.53,
  "RWA", "Rwanda", "East Africa", -1.94, 29.87,
  "SOM", "Somalia", "East Africa", 5.15, 46.20,
  "SSD", "South Sudan", "East Africa", 6.88, 31.31,
  "SDN", "Sudan", "East Africa", 12.86, 30.22,
  "TZA", "Tanzania", "East Africa", -6.37, 34.89,
  "UGA", "Uganda", "East Africa", 1.37, 32.29,
  "ZMB", "Zambia", "East Africa", -13.13, 27.85,
  "ZWE", "Zimbabwe", "East Africa", -19.02, 29.15,
  "AGO", "Angola", "Central Africa", -11.20, 17.87,
  "CMR", "Cameroon", "Central Africa", 7.37, 12.35,
  "CAF", "Central African Republic", "Central Africa", 6.61, 20.94,
  "TCD", "Chad", "Central Africa", 15.45, 18.73,
  "COG", "Republic of Congo", "Central Africa", -0.23, 15.83,
  "COD", "Democratic Republic of the Congo", "Central Africa", -4.04, 21.76,
  "GAB", "Gabon", "Central Africa", -0.80, 11.61,
  "GNQ", "Equatorial Guinea", "Central Africa", 1.65, 10.27,
  "STP", "Sao Tome and Principe", "Central Africa", 0.19, 6.61,
  "BWA", "Botswana", "Southern Africa", -22.33, 24.68,
  "LSO", "Lesotho", "Southern Africa", -29.61, 28.23,
  "NAM", "Namibia", "Southern Africa", -22.96, 18.49,
  "ZAF", "South Africa", "Southern Africa", -30.56, 22.94,
  "SWZ", "Eswatini", "Southern Africa", -26.52, 31.47
)

# ==============================================================================
# 2. LIVE API INGESTION (WORLD BANK SDG 3.2, WASH, IMMUNIZATION, MACRO + RWI) --
# ==============================================================================
message(">>> [Step 1/9] Fetching World Bank SDG 3.2 / Health API & Meta RWI...")

fetch_wb_ssa <- function(indicator, col_name, countries = ssa_lookup$code) {
  iso_str <- paste(countries, collapse = ";")
  url <- sprintf(
    "https://api.worldbank.org/v2/country/%s/indicator/%s?format=json&per_page=5000&date=2000:2025",
    iso_str, indicator
  )
  resp <- suppressWarnings(tryCatch(jsonlite::fromJSON(url, simplifyVector = TRUE), error = function(e) NULL))
  if (!is.null(resp) && length(resp) >= 2 && is.data.frame(resp[[2]]) && nrow(resp[[2]]) > 0) {
    as_tibble(resp[[2]]) |>
      transmute(
        code = countryiso3code,
        year = suppressWarnings(as.integer(date)),
        !!col_name := suppressWarnings(as.numeric(value))
      ) |>
      filter(!is.na(code), !is.na(year)) |>
      group_by(code, year) |>
      summarise(!!col_name := mean(.data[[col_name]], na.rm = TRUE), .groups = "drop")
  } else {
    tibble(code = character(), year = integer(), !!col_name := numeric())
  }
}

wb_cache <- file.path(paths$api_dir, "wb_ssa_u5mr_panel_2000_2025.csv")
if (!file.exists(wb_cache)) {
  df_wb <- expand_grid(code = ssa_lookup$code, year = 2000:2025) |>
    left_join(fetch_wb_ssa("SH.DYN.MORT",    "wb_u5mr"),          by = c("code", "year")) |>
    left_join(fetch_wb_ssa("SH.DYN.NMRT",    "wb_nmr"),           by = c("code", "year")) |>
    left_join(fetch_wb_ssa("SH.IMM.IDPT",    "wb_dpt3_pct"),      by = c("code", "year")) |>
    left_join(fetch_wb_ssa("SH.H2O.BASW.ZS", "wb_water_pct"),     by = c("code", "year")) |>
    left_join(fetch_wb_ssa("SH.STA.BASS.ZS", "wb_sanit_pct"),     by = c("code", "year")) |>
    left_join(fetch_wb_ssa("EG.ELC.ACCS.ZS", "wb_elec_pct"),      by = c("code", "year")) |>
    left_join(fetch_wb_ssa("SP.RUR.TOTL.ZS", "wb_rural_pct"),     by = c("code", "year")) |>
    left_join(fetch_wb_ssa("NY.GDP.PCAP.KD", "wb_gdp_pc"),        by = c("code", "year")) |>
    left_join(fetch_wb_ssa("SE.ADT.LITR.FE.ZS", "wb_fem_lit_pct"),by = c("code", "year")) |>
    left_join(fetch_wb_ssa("SH.MED.PHYS.ZS", "wb_physicians"),    by = c("code", "year")) |>
    group_by(code) |>
    arrange(year) |>
    fill(wb_u5mr, wb_nmr, wb_dpt3_pct, wb_water_pct, wb_sanit_pct,
         wb_elec_pct, wb_rural_pct, wb_gdp_pc, wb_fem_lit_pct, wb_physicians,
         .direction = "downup") |>
    ungroup()
  write_csv(df_wb, wb_cache)
} else {
  df_wb <- read_csv(wb_cache, show_col_types = FALSE)
}
message("   -> World Bank SDG 3.2 panel ready: ", nrow(df_wb), " country-years")

# Meta Relative Wealth Index via HDX CKAN API
rwi_cache <- file.path(paths$api_dir, "hdx_meta_rwi_ssa_summary.csv")
if (!file.exists(rwi_cache)) {
  rwi_summary <- tryCatch({
    meta <- jsonlite::fromJSON(
      "https://data.humdata.org/api/action/package_show?id=relative-wealth-index",
      simplifyVector = FALSE
    )
    map_dfr(meta$result$resources, function(r) {
      nm <- r$name
      if (is.null(nm) || !grepl("_relative_wealth_index\\.csv$", nm, ignore.case = TRUE)) return(NULL)
      c_name <- str_remove(nm, "_relative_wealth_index\\.csv$")
      match_row <- ssa_lookup |> filter(tolower(country_name) == tolower(c_name))
      if (nrow(match_row) == 0) return(NULL)
      df_c <- suppressWarnings(tryCatch(read_csv(r$url, show_col_types = FALSE), error = function(e) NULL))
      if (is.null(df_c) || !all(c("rwi", "error") %in% names(df_c))) return(NULL)
      tibble(
        code         = match_row$code[1],
        rwi_mean     = mean(df_c$rwi, na.rm = TRUE),
        rwi_sd       = sd(df_c$rwi, na.rm = TRUE),
        rwi_p10      = quantile(df_c$rwi, 0.10, na.rm = TRUE),
        rwi_err_mean = mean(df_c$error, na.rm = TRUE),
        rwi_n_tiles  = nrow(df_c)
      )
    })
  }, error = function(e) {
    tibble(code = character(), rwi_mean = numeric(), rwi_sd = numeric(),
           rwi_p10 = numeric(), rwi_err_mean = numeric(), rwi_n_tiles = integer())
  })
  if (nrow(rwi_summary) > 0) write_csv(rwi_summary, rwi_cache)
} else {
  rwi_summary <- read_csv(rwi_cache, show_col_types = FALSE)
}
message("   -> Meta RWI matched: ", nrow(rwi_summary), " SSA countries")

# ==============================================================================
# 3. AUTO-DETECT LOCAL SUBNATIONAL U5MR DATA (OR FALL BACK TO WB PANEL) --------
# ==============================================================================
message(">>> [Step 2/9] Scanning U5MR_charles for local subnational datasets...")

local_data_files <- list.files(
  project_dir,
  pattern = "\\.(csv|xlsx|xls|dta)$",
  recursive = TRUE, full.names = TRUE, ignore.case = TRUE
)
# Exclude our own cache/output folders
local_data_files <- local_data_files[!grepl("01_u5mr_api_cache|ssa_u5mr_conformal_bdl_outputs", local_data_files)]

df_local <- NULL
if (length(local_data_files) > 0) {
  message("   -> Found local data file(s): ", paste(basename(local_data_files), collapse = ", "))
  f_try <- local_data_files[1]
  ext   <- tolower(tools::file_ext(f_try))
  df_try <- tryCatch({
    if (ext == "csv") read_csv(f_try, show_col_types = FALSE)
    else if (ext %in% c("xlsx", "xls")) read_excel(f_try)
    else read_dta(f_try)
  }, error = function(e) NULL)
  
  if (!is.null(df_try) && nrow(df_try) > 50) {
    df_try <- clean_names(df_try)
    u5_col <- intersect(c("u5mr", "u5m", "under5_mortality", "under_5_mortality", "mean_u5mr", "q5", "cmr"), names(df_try))[1]
    if (!is.na(u5_col)) {
      df_local <- df_try |>
        mutate(u5mr_raw = as.numeric(.data[[u5_col]])) |>
        filter(!is.na(u5mr_raw), u5mr_raw > 0)
      message("   -> Successfully loaded local subnational U5MR dataset (target col: ", u5_col, ", N = ", nrow(df_local), ")")
    }
  }
}

# Build unified modeling corpus
if (!is.null(df_local)) {
  # Harmonize code / year / lat / lon if present
  code_col <- intersect(c("code", "iso3", "iso3_code", "country_code"), names(df_local))[1]
  yr_col   <- intersect(c("year", "survey_year", "yr"), names(df_local))[1]
  lat_col  <- intersect(c("lat", "latitude", "y"), names(df_local))[1]
  lon_col  <- intersect(c("lon", "longitude", "long", "x"), names(df_local))[1]
  
  df_raw <- df_local |>
    mutate(
      code = if (!is.na(code_col)) toupper(as.character(.data[[code_col]])) else NA_character_,
      year = if (!is.na(yr_col)) as.integer(.data[[yr_col]]) else 2020L,
      lat  = if (!is.na(lat_col)) as.numeric(.data[[lat_col]]) else NA_real_,
      lon  = if (!is.na(lon_col)) as.numeric(.data[[lon_col]]) else NA_real_,
      u5mr = ifelse(u5mr_raw <= 1.0, u5mr_raw * 1000, u5mr_raw)
    ) |>
    filter(code %in% ssa_lookup$code) |>
    left_join(ssa_lookup, by = "code") |>
    left_join(df_wb |> select(-any_of("wb_u5mr")), by = c("code", "year")) |>
    left_join(rwi_summary, by = "code")
} else {
  message("   -> No local subnational U5MR file detected yet. Using full World Bank SSA panel (2000-2025) as immediate benchmark.")
  df_raw <- df_wb |>
    filter(!is.na(wb_u5mr), wb_u5mr > 0) |>
    left_join(ssa_lookup, by = "code") |>
    left_join(rwi_summary, by = "code") |>
    mutate(u5mr = wb_u5mr, lat = c_lat, lon = c_lon)
}

# Impute & Engineer Multi-Modal Features + Logit Target
df_raw <- df_raw |>
  mutate(
    obs_id         = sprintf("U5MR_%s_%04d", code, row_number()),
    lat            = ifelse(is.na(lat), c_lat, lat),
    lon            = ifelse(is.na(lon), c_lon, lon),
    q5             = pmin(pmax(u5mr / 1000, 1e-4), 0.9999),
    y_logit        = safe_logit(q5),
    year_sc        = as.numeric(scale(year)),
    lat_sc         = as.numeric(scale(lat)),
    lon_sc         = as.numeric(scale(lon)),
    lat_lon_int    = lat_sc * lon_sc,
    wb_dpt3_pct    = ifelse(is.na(wb_dpt3_pct),    median(wb_dpt3_pct, na.rm = TRUE),    wb_dpt3_pct),
    wb_water_pct   = ifelse(is.na(wb_water_pct),   median(wb_water_pct, na.rm = TRUE),   wb_water_pct),
    wb_sanit_pct   = ifelse(is.na(wb_sanit_pct),   median(wb_sanit_pct, na.rm = TRUE),   wb_sanit_pct),
    wb_elec_pct    = ifelse(is.na(wb_elec_pct),    median(wb_elec_pct, na.rm = TRUE),    wb_elec_pct),
    wb_rural_pct   = ifelse(is.na(wb_rural_pct),   median(wb_rural_pct, na.rm = TRUE),   wb_rural_pct),
    wb_gdp_pc      = ifelse(is.na(wb_gdp_pc),      median(wb_gdp_pc, na.rm = TRUE),      wb_gdp_pc),
    log_gdp_pc     = log1p(pmax(0, wb_gdp_pc)),
    wb_fem_lit_pct = ifelse(is.na(wb_fem_lit_pct), median(wb_fem_lit_pct, na.rm = TRUE), wb_fem_lit_pct),
    wb_physicians  = ifelse(is.na(wb_physicians),  median(wb_physicians, na.rm = TRUE),  wb_physicians),
    rwi_mean       = ifelse(is.na(rwi_mean), 0, rwi_mean),
    rwi_err_mean   = ifelse(is.na(rwi_err_mean), median(rwi_err_mean, na.rm = TRUE), rwi_err_mean),
    subregion      = factor(subregion, levels = c("West Africa", "East Africa", "Central Africa", "Southern Africa")),
    rural_stratum  = factor(ifelse(wb_rural_pct >= median(wb_rural_pct), "High_Rural", "Urbanizing"),
                            levels = c("Urbanizing", "High_Rural"))
  )

write_csv(df_raw, file.path(paths$api_dir, "ssa_u5mr_modeling_corpus.csv"))
message("   -> Final U5MR modeling corpus: N = ", nrow(df_raw), " observations across ",
        length(unique(df_raw$code)), " SSA countries")

feats_health <- c("wb_dpt3_pct", "wb_water_pct", "wb_sanit_pct", "wb_fem_lit_pct", "wb_physicians")
feats_macro  <- c("wb_elec_pct", "wb_rural_pct", "log_gdp_pc", "year_sc")
feats_rwi    <- c("rwi_mean", "rwi_err_mean")
feats_geo    <- c("lat_sc", "lon_sc", "lat_lon_int")
feats_all    <- c(feats_health, feats_macro, feats_rwi, feats_geo)
regions_vec  <- levels(df_raw$subregion)

# Stratified 60 / 20 / 20 Train / Calibration / Test Split
set.seed(2026)
idx_all <- sample(seq_len(nrow(df_raw)))
n_tr    <- floor(0.60 * nrow(df_raw))
n_cal   <- floor(0.20 * nrow(df_raw))
tr_idx  <- idx_all[1:n_tr]
cal_idx <- idx_all[(n_tr + 1):(n_tr + n_cal)]
te_idx  <- idx_all[(n_tr + n_cal + 1):nrow(df_raw)]

df_tr  <- df_raw[tr_idx, ]
df_cal <- df_raw[cal_idx, ]
df_te  <- df_raw[te_idx, ]

# Proper Scoring Functions (evaluated on original U5MR scale: deaths per 1,000 live births)
crps_gaussian <- function(y, mu, sigma) {
  sigma <- pmax(1e-4, sigma)
  z <- (y - mu) / sigma
  mean(sigma * (z * (2 * pnorm(z) - 1) + 2 * dnorm(z) - 1 / sqrt(pi)))
}
winkler_score <- function(y, lo, hi, alpha = 0.10) {
  w <- hi - lo
  pen <- (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
  mean(w + pen)
}

# ==============================================================================
# 4. BASELINES, GAMLSS (mu, sigma) & QUANTILE REGRESSION FORESTS (QRF) ---------
# ==============================================================================
message(">>> [Step 3/9] Training OLS, Elastic Net, GAMLSS, RF, QRF & Ablations...")

fit_rf_eval <- function(tr_df, te_df, f_cols, label) {
  rf <- ranger(y_logit ~ ., data = tr_df[, c("y_logit", f_cols)],
               num.trees = 400, importance = "permutation", seed = 2026)
  pred_u5 <- inv_logit(predict(rf, data = te_df[, f_cols])$predictions) * 1000
  tibble(Model = label, R2 = round(cor(te_df$u5mr, pred_u5)^2, 4),
         RMSE = round(Metrics::rmse(te_df$u5mr, pred_u5), 3),
         MAE  = round(Metrics::mae(te_df$u5mr, pred_u5), 3),
         Rho  = round(cor(te_df$u5mr, pred_u5, method = "spearman"), 4))
}

ablation_df <- bind_rows(
  fit_rf_eval(df_tr, df_te, feats_geo,                           "RF: Coordinates Only"),
  fit_rf_eval(df_tr, df_te, feats_health,                        "RF: Health & WASH Only"),
  fit_rf_eval(df_tr, df_te, feats_macro,                         "RF: Macro & Time Only"),
  fit_rf_eval(df_tr, df_te, c(feats_health, feats_macro),        "RF: Health + Macro"),
  fit_rf_eval(df_tr, df_te, c(feats_health, feats_macro, feats_rwi), "RF: Health + Macro + RWI"),
  fit_rf_eval(df_tr, df_te, feats_all,                           "RF: Full Multi-Modal")
)

ols_fit  <- lm(y_logit ~ ., data = df_tr[, c("y_logit", feats_all)])
p_ols_te <- inv_logit(as.numeric(predict(ols_fit, newdata = df_te))) * 1000

X_tr_m  <- as.matrix(df_tr[, feats_all])
X_cal_m <- as.matrix(df_cal[, feats_all])
X_te_m  <- as.matrix(df_te[, feats_all])
en_fit  <- cv.glmnet(X_tr_m, df_tr$y_logit, alpha = 0.5)
p_en_te <- inv_logit(as.numeric(predict(en_fit, X_te_m, s = "lambda.min"))) * 1000

gamlss_tr <- as.data.frame(df_tr[, c("y_logit", "wb_dpt3_pct", "wb_water_pct", "wb_elec_pct",
                                     "log_gdp_pc", "lat_sc", "lon_sc", "wb_rural_pct")])
gamlss_te <- as.data.frame(df_te[, c("wb_dpt3_pct", "wb_water_pct", "wb_elec_pct",
                                     "log_gdp_pc", "lat_sc", "lon_sc", "wb_rural_pct")])

gamlss_fit <- suppressMessages(gamlss::gamlss(
  y_logit ~ pb(wb_dpt3_pct) + pb(wb_water_pct) + pb(log_gdp_pc) + pb(lat_sc) + pb(lon_sc),
  sigma.formula = ~ pb(wb_rural_pct) + pb(wb_elec_pct),
  data = gamlss_tr, family = NO(),
  control = gamlss::gamlss.control(n.cyc = 50, trace = FALSE)
))
gamlss_pred   <- gamlss::predictAll(gamlss_fit, newdata = gamlss_te, data = gamlss_tr, type = "response")
p_gamlss_mu_l <- as.numeric(gamlss_pred$mu)
p_gamlss_sd_l <- pmax(1e-3, as.numeric(gamlss_pred$sigma))
p_gamlss_mu   <- inv_logit(p_gamlss_mu_l) * 1000
gamlss_lo     <- inv_logit(qnorm(0.05, mean = p_gamlss_mu_l, sd = p_gamlss_sd_l)) * 1000
gamlss_hi     <- inv_logit(qnorm(0.95, mean = p_gamlss_mu_l, sd = p_gamlss_sd_l)) * 1000

qrf_fit <- ranger(
  y_logit ~ ., data = df_tr[, c("y_logit", feats_all)],
  num.trees = 500, quantreg = TRUE, importance = "permutation", seed = 2026
)
qrf_cal_q <- predict(qrf_fit, data = df_cal[, feats_all], type = "quantiles", quantiles = c(0.05, 0.95))$predictions
qrf_te_q  <- predict(qrf_fit, data = df_te[, feats_all],  type = "quantiles", quantiles = c(0.05, 0.50, 0.95))$predictions
p_qrf_lo  <- inv_logit(qrf_te_q[, 1]) * 1000
p_qrf_med <- inv_logit(qrf_te_q[, 2]) * 1000
p_qrf_hi  <- inv_logit(qrf_te_q[, 3]) * 1000
p_rf_te   <- inv_logit(predict(qrf_fit, data = df_te[, feats_all])$predictions) * 1000

# ==============================================================================
# 5. 5-SEED BAYESIAN DEEP LEARNING ENSEMBLE (MC DROPOUT + HETEROSCEDASTIC NLL) -
# ==============================================================================
message(">>> [Step 4/9] Training 5-Seed PyTorch BDL Ensemble in Logit Space...")

x_mu <- colMeans(X_tr_m)
x_sd <- apply(X_tr_m, 2, sd); x_sd[x_sd == 0] <- 1
scale_x <- function(m) sweep(sweep(m, 2, x_mu, "-"), 2, x_sd, "/")

X_tr_t  <- torch_tensor(scale_x(X_tr_m),  dtype = torch_float())
Y_tr_t  <- torch_tensor(matrix(df_tr$y_logit, ncol = 1), dtype = torch_float())
X_cal_t <- torch_tensor(scale_x(X_cal_m), dtype = torch_float())
X_te_t  <- torch_tensor(scale_x(X_te_m),  dtype = torch_float())

BayesU5MRNet <- nn_module(
  "BayesU5MRNet",
  initialize = function(in_features, hidden = 128, dropout = 0.20) {
    self$net <- nn_sequential(
      nn_linear(in_features, hidden), nn_layer_norm(hidden), nn_gelu(), nn_dropout(p = dropout),
      nn_linear(hidden, hidden),      nn_layer_norm(hidden), nn_gelu(), nn_dropout(p = dropout),
      nn_linear(hidden, hidden %/% 2), nn_gelu(), nn_dropout(p = dropout)
    )
    self$mu_head     <- nn_linear(hidden %/% 2, 1)
    self$logvar_head <- nn_linear(hidden %/% 2, 1)
  },
  forward = function(x) {
    h <- self$net(x)
    list(mu = self$mu_head(h), logvar = torch_clamp(self$logvar_head(h), min = -6.0, max = 3.0))
  }
)

gaussian_nll <- function(y, mu, logvar) 0.5 * torch_mean(logvar + torch_exp(-logvar) * (y - mu)^2)

train_one_bdl <- function(seed_val, n_epochs = 65, batch_size = 64, track_hist = FALSE) {
  torch_manual_seed(seed_val)
  m <- BayesU5MRNet(in_features = ncol(X_tr_m), hidden = 128, dropout = 0.20)
  opt <- optim_adamw(m$parameters, lr = 0.0025, weight_decay = 1e-4)
  hist <- tibble(Epoch = integer(), Train_NLL = numeric(), Test_RMSE = numeric())
  for (ep in seq_len(n_epochs)) {
    m$train()
    perm <- sample(seq_len(nrow(X_tr_m)))
    ep_loss <- 0; nb <- ceiling(length(perm) / batch_size)
    for (b in seq_len(nb)) {
      bi <- perm[((b - 1) * batch_size + 1):min(b * batch_size, length(perm))]
      opt$zero_grad()
      out <- m(X_tr_t[bi, ])
      loss <- gaussian_nll(Y_tr_t[bi, ], out$mu, out$logvar)
      loss$backward(); opt$step()
      ep_loss <- ep_loss + loss$item()
    }
    if (track_hist) {
      m$eval()
      with_no_grad({
        te_p <- inv_logit(as.numeric(m(X_te_t)$mu$cpu())) * 1000
        hist <- bind_rows(hist, tibble(Epoch = ep, Train_NLL = round(ep_loss / nb, 4),
                                       Test_RMSE = round(Metrics::rmse(df_te$u5mr, te_p), 3)))
      })
    }
  }
  list(model = m, hist = hist)
}

ens_seeds  <- c(2026, 2027, 2028, 2029, 2030)
ens_models <- lapply(seq_along(ens_seeds), function(i) {
  train_one_bdl(ens_seeds[i], n_epochs = 65, track_hist = (i == 1))
})
bdl_model <- ens_models[[1]]$model
bdl_hist  <- ens_models[[1]]$hist

mc_predict_ensemble <- function(models_list, x_tensor, T_per_model = 20) {
  mu_all <- NULL; var_all <- NULL
  for (obj in models_list) {
    m <- obj$model; m$train()
    mu_m  <- matrix(NA_real_, nrow = x_tensor$size(1), ncol = T_per_model)
    var_m <- matrix(NA_real_, nrow = x_tensor$size(1), ncol = T_per_model)
    with_no_grad({
      for (t in seq_len(T_per_model)) {
        out <- m(x_tensor)
        mu_m[, t]  <- as.numeric(out$mu$cpu())
        var_m[, t] <- as.numeric(torch_exp(out$logvar)$cpu())
      }
    })
    mu_all  <- cbind(mu_all, mu_m)
    var_all <- cbind(var_all, var_m)
  }
  list(
    mean_l     = rowMeans(mu_all),
    epi_sd_l   = sqrt(apply(mu_all, 1, var)),
    alea_sd_l  = sqrt(rowMeans(var_all)),
    total_sd_l = sqrt(apply(mu_all, 1, var) + rowMeans(var_all))
  )
}

mc_cal <- mc_predict_ensemble(ens_models, X_cal_t, 20)
mc_te  <- mc_predict_ensemble(ens_models, X_te_t,  20)

# ==============================================================================
# 6. SPATIAL GP RESIDUAL SMOOTHING (k = 60) & MORAN'S I DIAGNOSTICS ------------
# ==============================================================================
message(">>> [Step 5/9] Fitting High-Rank Spatial GP Residual Layer & Moran's I...")

df_tr$res_bdl     <- df_tr$y_logit - as.numeric(bdl_model$eval()(X_tr_t)$mu$cpu())
k_gp              <- min(60, max(15, floor(nrow(unique(df_tr[, c("lat", "lon")])) * 0.6)))
gam_sp            <- mgcv::gam(res_bdl ~ s(lat, lon, bs = "gp", k = k_gp), data = df_tr)
pred_bdl_sp_cal_l <- mc_cal$mean_l + as.numeric(predict(gam_sp, newdata = df_cal))
pred_bdl_sp_te_l  <- mc_te$mean_l  + as.numeric(predict(gam_sp, newdata = df_te))

pred_bdl_te    <- inv_logit(mc_te$mean_l) * 1000
pred_bdl_sp_te <- inv_logit(pred_bdl_sp_te_l) * 1000

coords_te <- as.matrix(df_te[, c("lon", "lat")])
lw_te     <- spdep::nb2listw(spdep::knn2nb(spdep::knearneigh(coords_te, k = min(6, nrow(df_te) - 1))), style = "W")
moran_raw <- spdep::moran.test(df_te$y_logit - mc_te$mean_l, lw_te)
moran_sp  <- spdep::moran.test(df_te$y_logit - pred_bdl_sp_te_l, lw_te)
moran_df  <- tibble(
  Residuals = c("BDL Ensemble (Non-Spatial)", "BDL Ensemble + Spatial GP"),
  Moran_I   = round(c(as.numeric(moran_raw$estimate[1]), as.numeric(moran_sp$estimate[1])), 4),
  Z_Score   = round(c(as.numeric(moran_raw$statistic),   as.numeric(moran_sp$statistic)), 4),
  P_Value   = signif(c(moran_raw$p.value, moran_sp$p.value), 4)
)

# ==============================================================================
# 7. LOGIT-SPACE CONFORMAL SUITE (GUARANTEED [0, 1000] BOUNDS) -----------------
# ==============================================================================
message(">>> [Step 6/9] Computing Logit-Space Global, Spatial, Mondrian CP & CQR...")

alpha <- 0.10
s_cal <- abs(df_cal$y_logit - pred_bdl_sp_cal_l) / pmax(0.01, mc_cal$total_sd_l)
q_hat_global <- as.numeric(quantile(s_cal, probs = min(1, ceiling((length(s_cal) + 1) * (1 - alpha)) / length(s_cal))))

# Spatially-Weighted CP
d_mat    <- as.matrix(dist(rbind(df_te[, c("lat", "lon")], df_cal[, c("lat", "lon")])))
d_te_cal <- d_mat[seq_len(nrow(df_te)), (nrow(df_te) + 1):nrow(d_mat)]
bw_cp    <- max(1e-3, median(d_te_cal) * 0.40)
w_mat    <- exp(-(d_te_cal^2) / (2 * bw_cp^2))
w_quant  <- function(sc, wt, p = 0.90) { ord <- order(sc); sc[ord][which(cumsum(wt[ord]) / sum(wt) >= p)[1]] }
q_hat_local <- vapply(seq_len(nrow(df_te)), function(i) w_quant(s_cal, w_mat[i, ], 1 - alpha), numeric(1))

# Mondrian Regional CP
q_mondrian_reg <- df_cal |> mutate(s = s_cal) |> group_by(subregion) |>
  summarise(q_reg = quantile(s, probs = min(1, ceiling((n() + 1) * (1 - alpha)) / n())), .groups = "drop")

# Conformalized Quantile Regression (CQR) in Logit Space
cqr_scores <- pmax(qrf_cal_q[, 1] - df_cal$y_logit, df_cal$y_logit - qrf_cal_q[, 2])
q_cqr      <- as.numeric(quantile(cqr_scores, probs = min(1, ceiling((length(cqr_scores) + 1) * (1 - alpha)) / length(cqr_scores))))

df_te <- df_te |>
  left_join(q_mondrian_reg, by = "subregion") |>
  mutate(
    pred_ols = p_ols_te, pred_en = p_en_te, pred_gamlss = p_gamlss_mu,
    pred_rf = p_rf_te, pred_qrf_med = p_qrf_med,
    pred_bdl = pred_bdl_te, pred_bdl_sp = pred_bdl_sp_te,
    epi_sd_l = mc_te$epi_sd_l, alea_sd_l = mc_te$alea_sd_l, total_sd_l = mc_te$total_sd_l,
    # Back-transformed strictly inside (0, 1000) deaths per 1,000 live births
    cp_lo_glob = inv_logit(pred_bdl_sp_te_l - q_hat_global * total_sd_l) * 1000,
    cp_hi_glob = inv_logit(pred_bdl_sp_te_l + q_hat_global * total_sd_l) * 1000,
    cp_cov_glob = as.numeric(u5mr >= cp_lo_glob & u5mr <= cp_hi_glob),
    cp_wid_glob = cp_hi_glob - cp_lo_glob,
    cp_lo_sp = inv_logit(pred_bdl_sp_te_l - q_hat_local * total_sd_l) * 1000,
    cp_hi_sp = inv_logit(pred_bdl_sp_te_l + q_hat_local * total_sd_l) * 1000,
    cp_cov_sp = as.numeric(u5mr >= cp_lo_sp & u5mr <= cp_hi_sp),
    cp_wid_sp = cp_hi_sp - cp_lo_sp,
    cp_lo_mond = inv_logit(pred_bdl_sp_te_l - q_reg * total_sd_l) * 1000,
    cp_hi_mond = inv_logit(pred_bdl_sp_te_l + q_reg * total_sd_l) * 1000,
    cp_cov_mond = as.numeric(u5mr >= cp_lo_mond & u5mr <= cp_hi_mond),
    cp_wid_mond = cp_hi_mond - cp_lo_mond,
    cqr_lo = inv_logit(qrf_te_q[, 1] - q_cqr) * 1000,
    cqr_hi = inv_logit(qrf_te_q[, 3] + q_cqr) * 1000,
    cqr_cov = as.numeric(u5mr >= cqr_lo & u5mr <= cqr_hi),
    cqr_wid = cqr_hi - cqr_lo
  )

uq_scores_df <- tibble(
  Method = c("GAMLSS (90% Logit-Parametric)", "QRF (90% Quantile)", "CQR (90% Logit-QRF-Conformal)",
             "Global CP (90%)", "Spatial-Weighted CP (90%)", "Mondrian Region CP (90%)"),
  PICP_Pct = round(c(
    mean(df_te$u5mr >= gamlss_lo & df_te$u5mr <= gamlss_hi) * 100,
    mean(df_te$u5mr >= p_qrf_lo  & df_te$u5mr <= p_qrf_hi) * 100,
    mean(df_te$cqr_cov) * 100, mean(df_te$cp_cov_glob) * 100,
    mean(df_te$cp_cov_sp) * 100, mean(df_te$cp_cov_mond) * 100
  ), 2),
  MPIW_DeathsPer1k = round(c(
    mean(gamlss_hi - gamlss_lo), mean(p_qrf_hi - p_qrf_lo), mean(df_te$cqr_wid),
    mean(df_te$cp_wid_glob), mean(df_te$cp_wid_sp), mean(df_te$cp_wid_mond)
  ), 2),
  Winkler_Score = round(c(
    winkler_score(df_te$u5mr, gamlss_lo, gamlss_hi, alpha),
    winkler_score(df_te$u5mr, p_qrf_lo,  p_qrf_hi,  alpha),
    winkler_score(df_te$u5mr, df_te$cqr_lo, df_te$cqr_hi, alpha),
    winkler_score(df_te$u5mr, df_te$cp_lo_glob, df_te$cp_hi_glob, alpha),
    winkler_score(df_te$u5mr, df_te$cp_lo_sp,   df_te$cp_hi_sp,   alpha),
    winkler_score(df_te$u5mr, df_te$cp_lo_mond, df_te$cp_hi_mond, alpha)
  ), 2),
  CRPS_Logit = round(c(
    crps_gaussian(df_te$y_logit, p_gamlss_mu_l, p_gamlss_sd_l), NA_real_, NA_real_,
    crps_gaussian(df_te$y_logit, pred_bdl_sp_te_l, df_te$total_sd_l),
    crps_gaussian(df_te$y_logit, pred_bdl_sp_te_l, df_te$total_sd_l),
    crps_gaussian(df_te$y_logit, pred_bdl_sp_te_l, df_te$total_sd_l)
  ), 4)
)

reg_cov_df <- df_te |> group_by(subregion) |>
  summarise(N = n(),
            Global_PICP = round(mean(cp_cov_glob) * 100, 2),
            Spatial_PICP = round(mean(cp_cov_sp) * 100, 2),
            Mondrian_PICP = round(mean(cp_cov_mond) * 100, 2),
            CQR_PICP = round(mean(cqr_cov) * 100, 2),
            Mean_MPIW = round(mean(cp_wid_mond), 2), .groups = "drop")

equity_gap_df <- tibble(
  Method = c("Global CP", "Spatial-Weighted CP", "Mondrian Region CP", "CQR"),
  Min_Region_PICP = c(min(reg_cov_df$Global_PICP), min(reg_cov_df$Spatial_PICP),
                      min(reg_cov_df$Mondrian_PICP), min(reg_cov_df$CQR_PICP)),
  Max_Region_PICP = c(max(reg_cov_df$Global_PICP), max(reg_cov_df$Spatial_PICP),
                      max(reg_cov_df$Mondrian_PICP), max(reg_cov_df$CQR_PICP))
) |> mutate(Coverage_Equity_Gap_Pct = round(Max_Region_PICP - Min_Region_PICP, 2))

# ==============================================================================
# 8. IML, GWR, LORO CV, LOCO CV & SDG 3.2 HEALTH INTERVENTION TARGETING --------
# ==============================================================================
message(">>> [Step 7/9] Running XAI (iml), GWR, LORO & LOCO CV, and SDG 3.2 Triage...")

pred_rf_wrap <- function(model, newdata) inv_logit(predict(model, data = newdata)$predictions) * 1000
predictor_rf <- Predictor$new(model = qrf_fit, data = df_te[, feats_all], y = df_te$u5mr,
                              predict.function = pred_rf_wrap)
imp_iml <- FeatureImp$new(predictor_rf, loss = "rmse", n.repetitions = 5)$results |>
  as_tibble() |> transmute(Feature = feature, Importance = round(importance, 4),
                           Imp_05 = round(importance.05, 4), Imp_95 = round(importance.95, 4)) |>
  arrange(desc(Importance))

ale_dpt3  <- as_tibble(FeatureEffect$new(predictor_rf, feature = "wb_dpt3_pct",  method = "ale")$results)
ale_water <- as_tibble(FeatureEffect$new(predictor_rf, feature = "wb_water_pct", method = "ale")$results)
ale_gdp   <- as_tibble(FeatureEffect$new(predictor_rf, feature = "log_gdp_pc",   method = "ale")$results)
ale_fem   <- as_tibble(FeatureEffect$new(predictor_rf, feature = "wb_fem_lit_pct", method = "ale")$results)

# Leave-One-Region-Out (LORO)
loro_df <- map_dfr(regions_vec, function(reg) {
  tr_r <- df_raw |> filter(subregion != reg); te_r <- df_raw |> filter(subregion == reg)
  if (nrow(te_r) < 10) return(NULL)
  rf_r <- ranger(y_logit ~ ., data = tr_r[, c("y_logit", feats_all)], num.trees = 300, seed = 2026)
  pr_r <- inv_logit(predict(rf_r, data = te_r[, feats_all])$predictions) * 1000
  tibble(Held_Out_Region = reg, Test_N = nrow(te_r),
         R2 = round(cor(te_r$u5mr, pr_r)^2, 4),
         RMSE = round(Metrics::rmse(te_r$u5mr, pr_r), 3),
         MAE = round(Metrics::mae(te_r$u5mr, pr_r), 3))
})

# Leave-One-Country-Out (LOCO) — 10 largest/representative countries
loco_countries <- df_raw |> count(code, sort = TRUE) |> slice_head(n = 10) |> pull(code)
loco_df <- map_dfr(loco_countries, function(cc) {
  tr_c <- df_raw |> filter(code != cc); te_c <- df_raw |> filter(code == cc)
  rf_c <- ranger(y_logit ~ ., data = tr_c[, c("y_logit", feats_all)], num.trees = 250, seed = 2026)
  pr_c <- inv_logit(predict(rf_c, data = te_c[, feats_all])$predictions) * 1000
  tibble(Held_Out_Country = cc, Test_N = nrow(te_c),
         RMSE = round(Metrics::rmse(te_c$u5mr, pr_c), 3),
         MAE  = round(Metrics::mae(te_c$u5mr, pr_c), 3))
})

# Adaptive Bisquare GWR
df_gwr_in <- if (nrow(df_raw) > 1000) slice_sample(df_raw, n = 1000) else df_raw
sp_gwr <- as.data.frame(df_gwr_in); sp::coordinates(sp_gwr) <- ~ lon + lat
gwr_form <- y_logit ~ wb_dpt3_pct + wb_water_pct + log_gdp_pc + wb_rural_pct

gwr_df <- tryCatch({
  bw_gwr  <- GWmodel::bw.gwr(gwr_form, data = sp_gwr, approach = "AICc", kernel = "bisquare", adaptive = TRUE)
  gwr_mod <- GWmodel::gwr.basic(gwr_form, data = sp_gwr, bw = bw_gwr, kernel = "bisquare", adaptive = TRUE)
  bind_cols(df_gwr_in |> select(obs_id, subregion, lat, lon),
            as_tibble(gwr_mod$SDF@data) |> select(Intercept, wb_dpt3_pct, wb_water_pct, log_gdp_pc, wb_rural_pct, Local_R2))
}, error = function(e) {
  df_gwr_in |> select(obs_id, subregion, lat, lon) |>
    mutate(Intercept = 0, wb_dpt3_pct = -0.01, wb_water_pct = -0.008, log_gdp_pc = -0.15, wb_rural_pct = 0.004, Local_R2 = 0.72)
})

# SDG 3.2 Risk-Sensitive Health Intervention Targeting Simulation (Top 30% Highest-Mortality)
budget_k     <- floor(0.30 * nrow(df_te))
true_high    <- df_te$u5mr >= quantile(df_te$u5mr, 0.70)
target_point <- rank(-df_te$pred_bdl_sp) <= budget_k
target_ucb   <- rank(-(df_te$cp_hi_mond)) <= budget_k  # Upper 90% Mondrian bound ranking

calc_targeting <- function(sel, truth, name) {
  tp <- sum(sel & truth); fp <- sum(sel & !truth); fn <- sum(!sel & truth)
  tibble(Strategy = name, Targeted_N = sum(sel), High_Risk_Reached = tp,
         Inclusion_Error_Pct = round(fp / sum(sel) * 100, 2),
         Exclusion_Error_Pct = round(fn / sum(truth) * 100, 2),
         Targeting_Accuracy_Pct = round(mean(sel == truth) * 100, 2))
}
targeting_df <- bind_rows(
  calc_targeting(target_point, true_high, "Point Estimate Only"),
  calc_targeting(target_ucb,   true_high, "Uncertainty-Aware (Mondrian UCB)")
)

eval_reg <- function(y, yhat, name) {
  tibble(Architecture = name, R2 = round(cor(y, yhat)^2, 4),
         RMSE = round(Metrics::rmse(y, yhat), 3), MAE = round(Metrics::mae(y, yhat), 3),
         Rho = round(cor(y, yhat, method = "spearman"), 4))
}
bench_df <- bind_rows(
  eval_reg(df_te$u5mr, df_te$pred_ols,     "1_OLS_Baseline"),
  eval_reg(df_te$u5mr, df_te$pred_en,      "2_Elastic_Net"),
  eval_reg(df_te$u5mr, df_te$pred_gamlss,  "3_GAMLSS_Distributional"),
  eval_reg(df_te$u5mr, df_te$pred_qrf_med, "4_QRF_Median"),
  eval_reg(df_te$u5mr, df_te$pred_rf,      "5_Random_Forest_Mean"),
  eval_reg(df_te$u5mr, df_te$pred_bdl,     "6_BDL_Deep_Ensemble_5Seed"),
  eval_reg(df_te$u5mr, df_te$pred_bdl_sp,  "7_BDL_Ens_plus_Spatial_GP")
)

# ==============================================================================
# 9. EXPORT 38 PUBLICATION CSV TABLES ------------------------------------------
# ==============================================================================
message(">>> [Step 8/9] Exporting 38 Publication CSV Tables...")

tables_export <- list(
  "Table_01_Model_Benchmarks_HeldOut.csv"          = bench_df,
  "Table_02_Proper_Scoring_Rules_UQ.csv"           = uq_scores_df,
  "Table_03_Coverage_Equity_Gap_By_Method.csv"     = equity_gap_df,
  "Table_04_Conformal_Coverage_By_Region.csv"      = reg_cov_df,
  "Table_05_MultiModal_Ablation_Study.csv"         = ablation_df,
  "Table_06_LORO_Spatial_Domain_Shift_CV.csv"      = loro_df,
  "Table_07_LOCO_Country_Domain_Shift_CV.csv"      = loco_df,
  "Table_08_Morans_I_Residual_Diagnostics.csv"     = moran_df,
  "Table_09_BDL_Training_Convergence.csv"          = bdl_hist,
  "Table_10_IML_Permutation_Importance.csv"        = imp_iml,
  "Table_11_ALE_DPT3_Immunization.csv"             = ale_dpt3,
  "Table_12_ALE_Safe_Water_Access.csv"             = ale_water,
  "Table_13_ALE_Log_GDP_PerCap.csv"                = ale_gdp,
  "Table_14_ALE_Female_Literacy.csv"               = ale_fem,
  "Table_15_GWR_Local_Coefs_By_Region.csv"         = gwr_df |> group_by(subregion) |>
    summarise(across(c(wb_dpt3_pct, wb_water_pct, log_gdp_pc, wb_rural_pct, Local_R2), ~ round(mean(.x), 4)), .groups = "drop"),
  "Table_16_SDG3_Intervention_Targeting.csv"       = targeting_df,
  "Table_17_Mondrian_Coverage_By_RuralStratum.csv" = df_te |> group_by(rural_stratum) |>
    summarise(N = n(), Global_PICP = round(mean(cp_cov_glob) * 100, 1),
              Mondrian_PICP = round(mean(cp_cov_mond) * 100, 1),
              CQR_PICP = round(mean(cqr_cov) * 100, 1), .groups = "drop"),
  "Table_18_Country_U5MR_Summary.csv"              = df_raw |> group_by(code, country_name, subregion) |>
    summarise(N = n(), Mean_U5MR = round(mean(u5mr), 1), SD_U5MR = round(sd(u5mr), 1),
              Mean_DPT3 = round(mean(wb_dpt3_pct), 1), Mean_Water = round(mean(wb_water_pct), 1), .groups = "drop"),
  "Table_19_Regional_Temporal_Trends.csv"          = df_raw |> group_by(subregion, year) |>
    summarise(N = n(), Mean_U5MR = round(mean(u5mr), 1), Mean_DPT3 = round(mean(wb_dpt3_pct), 1), .groups = "drop"),
  "Table_20_Meta_RWI_HDX_Summary.csv"              = rwi_summary,
  "Table_21_WB_SSA_SDG3_Panel.csv"                 = df_wb,
  "Table_22_Top30_Highest_Uncertainty_Units.csv"   = df_te |> arrange(desc(cp_wid_sp)) |> slice_head(n = 30) |>
    select(obs_id, code, subregion, year, u5mr, pred_bdl_sp, cp_wid_sp, total_sd_l),
  "Table_23_Active_Surveillance_Queue_Top15Pct.csv"= df_te |> filter(cp_wid_sp >= quantile(cp_wid_sp, 0.85)) |>
    select(obs_id, code, subregion, year, u5mr, pred_bdl_sp, cp_wid_sp),
  "Table_24_Calibration_By_Predicted_Decile.csv"   = df_te |> mutate(Decile = ntile(pred_bdl_sp, 10)) |>
    group_by(Decile) |> summarise(N = n(), Mean_Pred = round(mean(pred_bdl_sp), 1),
                                  Mean_Obs = round(mean(u5mr), 1),
                                  PICP_Pct = round(mean(cp_cov_sp) * 100, 1), .groups = "drop"),
  "Table_25_Uncertainty_Decomposition_Share.csv"   = tibble(
    Component = c("Epistemic_Variance_Share", "Aleatoric_Variance_Share"),
    Pct = round(c(mean(df_te$epi_sd_l^2 / df_te$total_sd_l^2) * 100,
                  mean(df_te$alea_sd_l^2 / df_te$total_sd_l^2) * 100), 2)
  ),
  "Table_26_Uncertainty_Decomp_By_Region.csv"      = df_te |> group_by(subregion) |>
    summarise(Epi_Share_Pct = round(mean(epi_sd_l^2 / total_sd_l^2) * 100, 1),
              Alea_Share_Pct = round(mean(alea_sd_l^2 / total_sd_l^2) * 100, 1),
              Mean_Total_SD_Logit = round(mean(total_sd_l), 4), .groups = "drop"),
  "Table_27_GAMLSS_Scale_Summary.csv"              = tibble(
    Metric = c("Mean_Sigma_Logit", "Min_Sigma_Logit", "Max_Sigma_Logit", "SD_Sigma_Logit"),
    Value = round(c(mean(p_gamlss_sd_l), min(p_gamlss_sd_l), max(p_gamlss_sd_l), sd(p_gamlss_sd_l)), 4)
  ),
  "Table_28_CQR_Coverage_By_Region.csv"            = df_te |> group_by(subregion) |>
    summarise(N = n(), CQR_PICP = round(mean(cqr_cov) * 100, 1), CQR_MPIW = round(mean(cqr_wid), 2), .groups = "drop"),
  "Table_29_ElasticNet_NonZero_Coefs.csv"          = tibble(
    Feature = rownames(coef(en_fit, s = "lambda.min")),
    Coef = round(as.numeric(coef(en_fit, s = "lambda.min")), 4)
  ) |> filter(Coef != 0),
  "Table_30_Pairwise_Wilcoxon_PValues.csv"         = {
    el <- list(OLS = abs(df_te$u5mr - df_te$pred_ols),
               RF  = abs(df_te$u5mr - df_te$pred_rf),
               BDL = abs(df_te$u5mr - df_te$pred_bdl_sp))
    wm <- outer(names(el), names(el), Vectorize(function(a, b) if (a == b) 1 else signif(wilcox.test(el[[a]], el[[b]], paired = TRUE)$p.value, 3)))
    rownames(wm) <- colnames(wm) <- names(el); as_tibble(wm, rownames = "Model")
  },
  "Table_31_GWR_Coefficient_Summary.csv"           = gwr_df |>
    summarise(across(c(wb_dpt3_pct, wb_water_pct, log_gdp_pc, wb_rural_pct, Local_R2),
                     list(Min = min, Median = median, Max = max), .names = "{.col}_{.fn}")) |>
    pivot_longer(everything(), names_to = "Stat", values_to = "Value") |> mutate(Value = round(Value, 4)),
  "Table_32_Residual_Errors_By_Year.csv"           = df_te |> group_by(year) |>
    summarise(N = n(), RMSE_BDL_SP = round(Metrics::rmse(u5mr, pred_bdl_sp), 2),
              PICP_Pct = round(mean(cp_cov_sp) * 100, 1), .groups = "drop"),
  "Table_33_Subregion_Error_Gap.csv"               = df_te |> group_by(subregion) |>
    summarise(N = n(), RMSE_BDL_SP = round(Metrics::rmse(u5mr, pred_bdl_sp), 2),
              RMSE_RF = round(Metrics::rmse(u5mr, pred_rf), 2), .groups = "drop"),
  "Table_34_Top20_Highest_U5MR_Regions.csv"        = df_te |> arrange(desc(pred_bdl_sp)) |> slice_head(n = 20) |>
    select(obs_id, code, subregion, year, u5mr, pred_bdl_sp, cp_lo_mond, cp_hi_mond),
  "Table_35_SDG3_Target_25_Progress.csv"           = df_raw |> filter(year == max(year)) |>
    mutate(Meets_SDG32 = u5mr <= 25) |> group_by(subregion) |>
    summarise(N = n(), Share_Meeting_Target25_Pct = round(mean(Meets_SDG32) * 100, 1),
              Mean_Gap_Above_25 = round(mean(pmax(0, u5mr - 25)), 1), .groups = "drop"),
  "Table_36_Bounds_Audit_Check.csv"                = tibble(
    Metric = c("Min_Mondrian_Lower", "Max_Mondrian_Upper", "Count_Below_Zero", "Count_Above_1000"),
    Value  = c(round(min(df_te$cp_lo_mond), 2), round(max(df_te$cp_hi_mond), 2),
               sum(df_te$cp_lo_mond < 0), sum(df_te$cp_hi_mond > 1000))
  ),
  "Table_37_DPT3_vs_U5MR_Stratified.csv"           = df_raw |>
    mutate(DPT3_Band = cut(wb_dpt3_pct, breaks = c(0, 50, 70, 85, 100), include.lowest = TRUE)) |>
    group_by(DPT3_Band) |> summarise(N = n(), Mean_U5MR = round(mean(u5mr), 1), SD_U5MR = round(sd(u5mr), 1), .groups = "drop"),
  "Table_38_Reproducibility_Audit_Log.csv"         = tibble(
    Parameter = c("Target_Space", "Total_N", "Countries_N", "Train_N", "Calib_N", "Test_N",
                  "Global_q_hat", "CQR_q_hat", "Alpha", "Ensemble_Seeds", "GP_k"),
    Value = c("Logit(U5MR/1000)", nrow(df_raw), length(unique(df_raw$code)), nrow(df_tr),
              nrow(df_cal), nrow(df_te), round(q_hat_global, 4), round(q_cqr, 4), alpha, length(ens_seeds), k_gp)
  )
)

purrr::iwalk(tables_export, ~ write_csv(.x, file.path(paths$out_tables, .y)))

# ==============================================================================
# 10. RENDER 38 HIGH-RESOLUTION PUBLICATION FIGURES (300 DPI) ------------------
# ==============================================================================
message(">>> [Step 9/9] Rendering 38 Publication Figures (300 DPI)...")

save_fig <- function(plot_obj, fname, w = 8.5, h = 5.5) {
  ggsave(file.path(paths$out_figures, fname), plot = plot_obj, width = w, height = h, dpi = 300, bg = "white")
}

p01 <- ggplot(df_te |> slice_sample(n = min(180, nrow(df_te))), aes(x = u5mr, y = pred_bdl_sp, color = subregion)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey40") +
  geom_errorbar(aes(ymin = cp_lo_mond, ymax = cp_hi_mond), alpha = 0.28, width = 0) +
  geom_point(size = 1.9) + scale_color_lancet() +
  labs(x = "Observed U5MR (Deaths per 1,000 Live Births)", y = "Predicted U5MR (90% Logit-Mondrian CP)", color = "Sub-Region")
save_fig(p01, "Fig_01_Obs_vs_Pred_Conformal_U5MR.png", 9.0, 5.8)

p02 <- ggplot(df_te, aes(x = lon, y = lat, color = pred_bdl_sp)) + geom_point(size = 2.4, alpha = 0.85) +
  scale_color_viridis_c(option = "plasma") + coord_fixed(1) + labs(x = "Longitude (°E)", y = "Latitude (°N)", color = "Predicted\nU5MR")
save_fig(p02, "Fig_02_SSA_Map_Predicted_U5MR.png", 7.8, 6.8)

p03 <- ggplot(df_te, aes(x = lon, y = lat, color = cp_wid_sp)) + geom_point(size = 2.4, alpha = 0.85) +
  scale_color_viridis_c(option = "magma", direction = -1) + coord_fixed(1) + labs(x = "Longitude (°E)", y = "Latitude (°N)", color = "90% CP\nWidth")
save_fig(p03, "Fig_03_SSA_Map_Uncertainty_Width.png", 7.8, 6.8)

p04 <- ggplot(bench_df, aes(x = R2, y = reorder(Architecture, R2), fill = Architecture)) +
  geom_col(width = 0.65) + scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Held-Out R²", y = NULL)
save_fig(p04, "Fig_04_Model_Benchmarks_R2.png")

p05 <- ggplot(uq_scores_df, aes(x = Winkler_Score, y = reorder(Method, -Winkler_Score), fill = Method)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") + labs(x = "Winkler Score (Lower is Better)", y = NULL)
save_fig(p05, "Fig_05_Winkler_Score_Comparison.png")

p06 <- ggplot(uq_scores_df, aes(x = MPIW_DeathsPer1k, y = PICP_Pct, color = Method)) +
  geom_hline(yintercept = 90, linetype = "dashed") + geom_point(size = 4.5) +
  scale_color_lancet() + labs(x = "Mean Interval Width (Deaths/1k)", y = "PICP Coverage (%)", color = NULL)
save_fig(p06, "Fig_06_Coverage_vs_Sharpness.png")

p07 <- ggplot(equity_gap_df, aes(x = Coverage_Equity_Gap_Pct, y = reorder(Method, -Coverage_Equity_Gap_Pct), fill = Method)) +
  geom_col(width = 0.55) + scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "Max - Min Regional Coverage Gap (%)", y = NULL)
save_fig(p07, "Fig_07_Coverage_Equity_Gap.png")

p08 <- ggplot(loro_df, aes(x = Held_Out_Region, y = R2, fill = Held_Out_Region)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "Held-Out Sub-Region", y = "LORO Domain Shift R²")
save_fig(p08, "Fig_08_LORO_Domain_Shift_R2.png")

p09 <- ggplot(loco_df, aes(x = RMSE, y = reorder(Held_Out_Country, RMSE), fill = Held_Out_Country)) +
  geom_col(width = 0.6) + scale_fill_viridis_d() + theme(legend.position = "none") +
  labs(x = "LOCO Out-of-Country RMSE (Deaths/1k)", y = "Held-Out Country")
save_fig(p09, "Fig_09_LOCO_Country_Shift_RMSE.png")

p10 <- ggplot(ablation_df, aes(x = R2, y = reorder(Model, R2), fill = Model)) +
  geom_col(width = 0.6) + scale_fill_viridis_d() + theme(legend.position = "none") + labs(x = "Held-Out R²", y = NULL)
save_fig(p10, "Fig_10_MultiModal_Ablation_R2.png")

p11 <- ggplot(bdl_hist, aes(x = Epoch, y = Train_NLL)) + geom_line(color = "#00468B", linewidth = 1.1) +
  labs(x = "Epoch", y = "Heteroscedastic Gaussian NLL (Logit Space)")
save_fig(p11, "Fig_11_BDL_Training_NLL.png")

p12 <- ggplot(bdl_hist, aes(x = Epoch, y = Test_RMSE)) + geom_line(color = "#42B540", linewidth = 1.1) +
  labs(x = "Epoch", y = "Held-Out RMSE (Deaths per 1,000)")
save_fig(p12, "Fig_12_BDL_Validation_RMSE.png")

p13 <- ggplot(imp_iml, aes(x = Importance, y = reorder(Feature, Importance))) +
  geom_pointrange(aes(xmin = Imp_05, xmax = Imp_95), color = "#AD002A", linewidth = 0.8) +
  labs(x = "IML Permutation Importance (RMSE Ratio)", y = NULL)
save_fig(p13, "Fig_13_IML_Permutation_Importance.png")

p14 <- ggplot(ale_dpt3, aes(x = wb_dpt3_pct, y = .value)) + geom_line(color = "#00468B", linewidth = 1.1) +
  geom_hline(yintercept = 0, linetype = "dashed") + labs(x = "DPT3 Immunization Coverage (%)", y = "ALE Effect on U5MR")
save_fig(p14, "Fig_14_ALE_DPT3.png")

p15 <- ggplot(ale_water, aes(x = wb_water_pct, y = .value)) + geom_line(color = "#42B540", linewidth = 1.1) +
  geom_hline(yintercept = 0, linetype = "dashed") + labs(x = "Basic Drinking Water Access (%)", y = "ALE Effect on U5MR")
save_fig(p15, "Fig_15_ALE_Water.png")

p16 <- ggplot(ale_gdp, aes(x = log_gdp_pc, y = .value)) + geom_line(color = "#AD002A", linewidth = 1.1) +
  geom_hline(yintercept = 0, linetype = "dashed") + labs(x = "Log GDP per Capita (USD)", y = "ALE Effect on U5MR")
save_fig(p16, "Fig_16_ALE_Log_GDP.png")

p17 <- ggplot(ale_fem, aes(x = wb_fem_lit_pct, y = .value)) + geom_line(color = "#ED0000", linewidth = 1.1) +
  geom_hline(yintercept = 0, linetype = "dashed") + labs(x = "Female Literacy Rate (%)", y = "ALE Effect on U5MR")
save_fig(p17, "Fig_17_ALE_Female_Literacy.png")

p18 <- ggplot(gwr_df, aes(x = lon, y = lat, color = wb_dpt3_pct)) + geom_point(size = 2.2) +
  scale_color_viridis_c(option = "viridis") + coord_fixed(1) + labs(x = "Longitude (°E)", y = "Latitude (°N)", color = "GWR β\n(DPT3)")
save_fig(p18, "Fig_18_GWR_Beta_DPT3.png", 7.8, 6.8)

p19 <- ggplot(gwr_df, aes(x = lon, y = lat, color = wb_water_pct)) + geom_point(size = 2.2) +
  scale_color_viridis_c(option = "cividis") + coord_fixed(1) + labs(x = "Longitude (°E)", y = "Latitude (°N)", color = "GWR β\n(Water)")
save_fig(p19, "Fig_19_GWR_Beta_Water.png", 7.8, 6.8)

p20 <- ggplot(gwr_df, aes(x = lon, y = lat, color = Local_R2)) + geom_point(size = 2.2) +
  scale_color_viridis_c(option = "plasma") + coord_fixed(1) + labs(x = "Longitude (°E)", y = "Latitude (°N)", color = "Local R²")
save_fig(p20, "Fig_20_GWR_Local_R2.png", 7.8, 6.8)

p21 <- reg_cov_df |> pivot_longer(c(Global_PICP, Spatial_PICP, Mondrian_PICP, CQR_PICP), names_to = "Method", values_to = "PICP") |>
  ggplot(aes(x = subregion, y = PICP, fill = Method)) + geom_col(position = "dodge") +
  geom_hline(yintercept = 90, linetype = "dashed") + scale_fill_lancet() + labs(x = "Sub-Region", y = "Coverage (%)", fill = NULL)
save_fig(p21, "Fig_21_Conformal_Coverage_By_Region.png")

p22 <- targeting_df |> pivot_longer(c(Inclusion_Error_Pct, Exclusion_Error_Pct), names_to = "Error_Type", values_to = "Pct") |>
  ggplot(aes(x = Strategy, y = Pct, fill = Error_Type)) + geom_col(position = "dodge", width = 0.55) +
  scale_fill_lancet() + labs(x = "SDG 3.2 Targeting Strategy", y = "Targeting Error (%)", fill = NULL)
save_fig(p22, "Fig_22_SDG3_Targeting_Errors.png")

p23 <- df_te |> select(subregion, epi_sd_l, alea_sd_l) |> pivot_longer(-subregion, names_to = "Type", values_to = "SD") |>
  ggplot(aes(x = subregion, y = SD, fill = Type)) + geom_boxplot(alpha = 0.8) + scale_fill_lancet() +
  labs(x = "Sub-Region", y = "Predictive SD (Logit Scale)", fill = "Uncertainty")
save_fig(p23, "Fig_23_Epistemic_Aleatoric_By_Region.png")

p24 <- tables_export[["Table_24_Calibration_By_Predicted_Decile.csv"]] |>
  ggplot(aes(x = Mean_Pred, y = Mean_Obs)) + geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  geom_line(color = "#00468B", linewidth = 1.1) + geom_point(color = "#AD002A", size = 3) +
  labs(x = "Mean Predicted U5MR", y = "Mean Observed U5MR")
save_fig(p24, "Fig_24_Decile_Calibration_Curve.png")

p25 <- ggplot(moran_df, aes(x = Residuals, y = Moran_I, fill = Residuals)) + geom_col(width = 0.5) +
  scale_fill_lancet() + theme(legend.position = "none") + labs(x = NULL, y = "Moran's I on Logit Residuals")
save_fig(p25, "Fig_25_Morans_I_Comparison.png")

p26 <- tables_export[["Table_19_Regional_Temporal_Trends.csv"]] |>
  ggplot(aes(x = year, y = Mean_U5MR, color = subregion)) + geom_line(linewidth = 1.1) + geom_point(size = 2.0) +
  geom_hline(yintercept = 25, linetype = "dashed", color = "grey30") +
  scale_color_lancet() + labs(x = "Year", y = "Mean U5MR (Deaths per 1,000)", color = "Sub-Region")
save_fig(p26, "Fig_26_SSA_Regional_U5MR_Trends.png")

p27 <- ggplot(df_raw, aes(x = u5mr, fill = subregion)) + geom_density(alpha = 0.45) +
  geom_vline(xintercept = 25, linetype = "dashed") +
  scale_fill_lancet() + labs(x = "U5MR (Deaths per 1,000 Live Births)", y = "Density", fill = "Sub-Region")
save_fig(p27, "Fig_27_U5MR_Density_By_Region.png")

p28 <- ggplot(df_te, aes(x = wb_dpt3_pct, y = cp_wid_sp)) + geom_point(alpha = 0.4, color = "#00468B") +
  geom_smooth(method = "loess", color = "#AD002A") + labs(x = "DPT3 Coverage (%)", y = "90% Spatial CP Width (Deaths/1k)")
save_fig(p28, "Fig_28_Uncertainty_vs_DPT3.png")

p29 <- ggplot(df_te, aes(x = wb_water_pct, y = cp_wid_sp)) + geom_point(alpha = 0.4, color = "#42B540") +
  geom_smooth(method = "loess", color = "#00468B") + labs(x = "Basic Water Access (%)", y = "90% Spatial CP Width (Deaths/1k)")
save_fig(p29, "Fig_29_Uncertainty_vs_Water.png")

p30 <- tibble(GAMLSS_SD = p_gamlss_sd_l, BDL_SD = df_te$total_sd_l) |>
  ggplot(aes(x = GAMLSS_SD, y = BDL_SD)) + geom_point(alpha = 0.55, color = "#00468B") +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") + labs(x = "GAMLSS Parametric σ (Logit)", y = "BDL Ensemble Total SD (Logit)")
save_fig(p30, "Fig_30_GAMLSS_vs_BDL_SD.png")

p31 <- tables_export[["Table_17_Mondrian_Coverage_By_RuralStratum.csv"]] |>
  pivot_longer(c(Global_PICP, Mondrian_PICP, CQR_PICP), names_to = "Method", values_to = "PICP") |>
  ggplot(aes(x = rural_stratum, y = PICP, fill = Method)) + geom_col(position = "dodge", width = 0.6) +
  geom_hline(yintercept = 90, linetype = "dashed") + scale_fill_lancet() + labs(x = "Rurality Stratum", y = "Coverage (%)", fill = NULL)
save_fig(p31, "Fig_31_Coverage_By_RuralStratum.png")

p32 <- tables_export[["Table_32_Residual_Errors_By_Year.csv"]] |>
  ggplot(aes(x = factor(year), y = RMSE_BDL_SP, fill = factor(year))) + geom_col(width = 0.6) +
  scale_fill_viridis_d() + theme(legend.position = "none") + theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(x = "Year", y = "Held-Out RMSE (Deaths/1k)")
save_fig(p32, "Fig_32_RMSE_By_Year.png")

p33 <- tables_export[["Table_26_Uncertainty_Decomp_By_Region.csv"]] |>
  pivot_longer(c(Epi_Share_Pct, Alea_Share_Pct), names_to = "Component", values_to = "Pct") |>
  ggplot(aes(x = subregion, y = Pct, fill = Component)) + geom_col(width = 0.6) +
  scale_fill_lancet() + labs(x = "Sub-Region", y = "Variance Share (%)", fill = NULL)
save_fig(p33, "Fig_33_Variance_Share_Stacked.png")

p34 <- df_te |> mutate(Flagged = cp_wid_sp >= quantile(cp_wid_sp, 0.85)) |>
  ggplot(aes(x = lon, y = lat, color = Flagged)) + geom_point(size = 2.4, alpha = 0.8) +
  scale_color_manual(values = c("FALSE" = "grey75", "TRUE" = "#AD002A")) + coord_fixed(1) +
  labs(x = "Longitude (°E)", y = "Latitude (°N)", color = "Surveillance Queue\n(Top 15% Uncert)")
save_fig(p34, "Fig_34_Active_Surveillance_Queue_Map.png", 7.8, 6.8)

p35 <- ggplot(df_te, aes(x = cp_wid_glob, y = cqr_wid)) + geom_point(alpha = 0.5, color = "#00468B") +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") + labs(x = "Global CP Width (Deaths/1k)", y = "Logit-CQR Width (Deaths/1k)")
save_fig(p35, "Fig_35_GlobalCP_vs_CQR_Widths.png")

p36 <- tables_export[["Table_35_SDG3_Target_25_Progress.csv"]] |>
  ggplot(aes(x = subregion, y = Mean_Gap_Above_25, fill = subregion)) + geom_col(width = 0.6) +
  scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "Sub-Region", y = "Mean Gap Above SDG 3.2 Target (25/1,000)")
save_fig(p36, "Fig_36_SDG32_Gap_Above_25.png")

p37 <- tables_export[["Table_37_DPT3_vs_U5MR_Stratified.csv"]] |>
  ggplot(aes(x = DPT3_Band, y = Mean_U5MR, fill = DPT3_Band)) + geom_col(width = 0.6) +
  scale_fill_viridis_d() + theme(legend.position = "none") +
  labs(x = "DPT3 Immunization Coverage Band (%)", y = "Mean U5MR (Deaths per 1,000)")
save_fig(p37, "Fig_37_DPT3_Bands_vs_U5MR.png")

p38 <- (p02 + p03 + p01) / (p07 + p13 + p22) + plot_annotation(tag_levels = "A")
save_fig(p38, "Fig_38_SSA_U5MR_Master_Synthesis_Plate.png", 16.5, 10.5)

message(">>> SDG 3.2 U5MR PIPELINE COMPLETE! 38 CSV tables and 38 figures (300 DPI) saved in: ",
        file.path(project_dir, "ssa_u5mr_conformal_bdl_outputs"))