# survextrap baseline (Jackson 2023): M-spline hazard, Bayesian, background hazard included.
# 2026-12-10 copy of survextrap_bl.R that also writes S(t) (posterior median, monthly grid 0..240, stat "S") for the
# arm-level landmark analysis (Fig. 2e / S2); model settings unchanged, seeded. Outputs go to a new directory.
# Usage: Rscript survextrap_bl_S.R <in_dir> <out_dir> <ncores>   (same input format as baselines.R)
suppressMessages({
  library(survextrap); library(parallel)
})
args <- commandArgs(TRUE)
in_dir <- args[1]; out_dir <- args[2]; ncores <- as.integer(args[3])
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
taus <- c(24, 36, 48, 60, 72, 84, 96, 108, 120, 180, 240)
run_trial <- function(id) {
  of <- file.path(out_dir, paste0(id, ".csv")); if (file.exists(of)) return(NULL)
  dat <- read.csv(file.path(in_dir, paste0(id, ".csv")))
  bg <- read.csv(file.path(in_dir, paste0(id, "_bg.csv")))
  bh <- data.frame(time = bg$t, hazard = bg$h)
  set.seed(1)
  draws <- list(); Sm <- list()
  for (a in 0:1) {
    da <- dat[dat$arm == a, ]
    # knots extend beyond follow-up so the hazard can change after the data (survextrap default practice)
    fit <- survextrap(Surv(time, event) ~ 1, data = da, backhaz = bh,
                      mspline = list(df = 10, add_knots = c(120, 240)),
                      chains = 1, iter = 1000, refresh = 0, cores = 1)
    r <- rmst(fit, t = taus, niter = 500, sample = TRUE)
    draws[[a + 1]] <- t(matrix(r[, , 1], nrow = length(taus)))
    sv <- survival(fit, t = 1:240, niter = 500, sample = TRUE)
    Sm[[a + 1]] <- c(1, apply(matrix(sv[, , 1], nrow = 240), 1, median))
  }
  rows <- list()
  for (a in 0:1) {
    s <- draws[[a + 1]]
    rows[[a + 1]] <- data.frame(method = "survextrap", arm = a, stat = "RMST", tau = taus,
      est = apply(s, 2, median), lo = apply(s, 2, quantile, .025), hi = apply(s, 2, quantile, .975))
  }
  for (a in 0:1) rows[[length(rows) + 1]] <- data.frame(method = "survextrap", arm = a, stat = "S", tau = 0:240, est = Sm[[a + 1]], lo = NA, hi = NA)
  dd <- draws[[2]] - draws[[1]]
  rows[[length(rows) + 1]] <- data.frame(method = "survextrap", arm = 9, stat = "dRMST", tau = taus,
      est = apply(dd, 2, median), lo = apply(dd, 2, quantile, .025), hi = apply(dd, 2, quantile, .975))
  write.csv(do.call(rbind, rows), of, row.names = FALSE)
}
ids <- sub("\\.csv$", "", list.files(in_dir, pattern = "\\.csv$")); ids <- ids[!grepl("_bg$", ids)]
if (length(args) > 3) ids <- head(ids, as.integer(args[4]))
cat("trials:", length(ids), "\n")
invisible(mclapply(ids, function(id) tryCatch(run_trial(id), error = function(e) { message(id, ": ", conditionMessage(e)); NULL }),
                   mc.cores = ncores, mc.preschedule = FALSE))
cat("done\n")
