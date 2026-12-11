# Joint two-arm flexsurv baselines for EVERY flexsurv family of the main table (2026-12-11), so that each single-arm
# baseline of baselines.R has a joint counterpart (arm as covariate, one model for both arms, paired draws).
# No informative priors (user decision 2026-12-10). Families and specs mirror baselines.R:
#   std        exp, weibull, gompertz, llogis, lnorm, gengamma; arm on the location parameter (shared shape)
#   spline     RP spline on the hazard scale, k = 1, 2, 3; PH, or arm also on gamma1 (non-PH)
#   spline_rel relative-survival spline, k = 1, 2; PH or non-PH (as above)            [same as fsj_rel in joint_bl.R]
#   mixcure / nmixcure  weibull, llogis, lnorm with background hazard; arm on the cure fraction AND on the location
#              parameter of the uncured / latent distribution
#   all        every fit above
# Output methods: fsj_<family>_aic and fsj_<family>_avg (AIC-best / AIC-weighted mixture of paired draws).
# Usage: Rscript joint_flex.R <in_dir> <out_dir> <ncores>
suppressMessages({
  library(flexsurv); library(flexsurvcure); library(parallel)
})
args <- commandArgs(TRUE)
in_dir <- args[1]; out_dir <- args[2]; ncores <- as.integer(args[3])
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
taus <- c(24, 36, 48, 60, 72, 84, 96, 108, 120, 180, 240)
tgrid <- 0:240
B <- 300
nd <- data.frame(arm = c(0, 1))
LOC <- c(weibull = "scale", llogis = "scale", lnorm = "meanlog")

rmst_grid <- function(S, tau) sapply(tau, function(tt) { i <- tgrid <= tt; x <- tgrid[i]; y <- S[i]; sum(diff(x) * (head(y, -1) + tail(y, -1)) / 2) })

# summary rows from paired draws: S0, S1 are (ndraw x 241) matrices from the same parameter draws; est0/est1 point curves
summ <- function(name, est0, est1, S0, S1) {
  r0 <- t(apply(S0, 1, rmst_grid, tau = taus)); r1 <- t(apply(S1, 1, rmst_grid, tau = taus)); dd <- r1 - r0
  q <- function(m, p) apply(m, 2, quantile, p, na.rm = TRUE)
  rbind(
    data.frame(method = name, arm = 0, stat = "RMST", tau = taus, est = rmst_grid(est0, taus), lo = q(r0, .025), hi = q(r0, .975)),
    data.frame(method = name, arm = 1, stat = "RMST", tau = taus, est = rmst_grid(est1, taus), lo = q(r1, .025), hi = q(r1, .975)),
    data.frame(method = name, arm = 9, stat = "dRMST", tau = taus, est = rmst_grid(est1, taus) - rmst_grid(est0, taus), lo = q(dd, .025), hi = q(dd, .975)),
    data.frame(method = name, arm = 0, stat = "S", tau = tgrid, est = est0, lo = NA, hi = NA),
    data.frame(method = name, arm = 1, stat = "S", tau = tgrid, est = est1, lo = NA, hi = NA))
}

fs_fit <- function(dat, kind, spec, Sbg) {
  rel <- kind %in% c("rel", "mixcure", "nmixcure")
  k <- suppressWarnings(as.integer(substr(spec, 1, 1)))
  np <- grepl("np$", spec)
  fit <- tryCatch(suppressWarnings({
    if (kind == "std") flexsurvreg(Surv(time, event) ~ arm, data = dat, dist = spec)
    else if (kind == "spline" && !np) flexsurvspline(Surv(time, event) ~ arm, data = dat, k = k, scale = "hazard")
    else if (kind == "spline") flexsurvspline(Surv(time, event) ~ arm + gamma1(arm), data = dat, k = k, scale = "hazard")
    else if (kind == "rel" && !np) flexsurvspline(Surv(time, event) ~ arm, data = dat, k = k, scale = "hazard", bhazard = bh)
    else if (kind == "rel") flexsurvspline(Surv(time, event) ~ arm + gamma1(arm), data = dat, k = k, scale = "hazard", bhazard = bh)
    else {
      anc <- setNames(list(~ arm), LOC[[spec]])
      flexsurvcure(Surv(time, event) ~ arm, data = dat, dist = spec, mixture = (kind == "mixcure"), bhazard = bh, anc = anc)
    }
  }), error = function(e) NULL)
  if (is.null(fit) || !is.finite(fit$AIC)) return(NULL)
  pars <- tryCatch(normboot.flexsurvreg(fit, B = B, newdata = nd), error = function(e) NULL)   # same draws, both arms
  if (is.null(pars) || !is.list(pars) || length(pars) != 2) return(NULL)
  fn <- function(p) {
    a <- c(list(q = tgrid), as.list(p), fit$aux)
    fa <- names(formals(fit$dfns$p)); if (!("..." %in% fa)) a <- a[names(a) %in% fa]
    s <- tryCatch(do.call(fit$dfns$p, c(a, list(lower.tail = FALSE))), error = function(e) rep(NA, length(tgrid)))
    s[tgrid == 0] <- 1; if (rel) s <- s * Sbg; pmin(pmax(s, 0), 1)
  }
  D <- lapply(pars, function(m) t(apply(m, 1, fn)))
  ok <- complete.cases(D[[1]]) & complete.cases(D[[2]])
  if (sum(ok) < 20) return(NULL)
  est <- lapply(0:1, function(a) {
    s <- summary(fit, newdata = data.frame(arm = a), type = "survival", t = tgrid, ci = FALSE, tidy = TRUE)$est
    s[tgrid == 0] <- 1; if (rel) s <- s * Sbg; pmin(pmax(s, 0), 1) })
  if (any(!is.finite(est[[1]])) || any(!is.finite(est[[2]]))) return(NULL)
  list(aic = fit$AIC, est0 = est[[1]], est1 = est[[2]], S0 = D[[1]][ok, , drop = FALSE], S1 = D[[2]][ok, , drop = FALSE])
}

fs_combine <- function(fits, avg) {
  fits <- fits[!sapply(fits, is.null)]; if (!length(fits)) return(NULL)
  aic <- sapply(fits, `[[`, "aic")
  if (!avg) return(fits[[which.min(aic)]])
  w <- exp(-(aic - min(aic)) / 2); w <- w / sum(w)
  nd_ <- round(w * B); S0 <- NULL; S1 <- NULL
  for (j in seq_along(fits)) if (nd_[j] > 0) {
    k <- sample.int(nrow(fits[[j]]$S0), nd_[j], TRUE)                 # same rows for both arms: keeps the pairing
    S0 <- rbind(S0, fits[[j]]$S0[k, , drop = FALSE]); S1 <- rbind(S1, fits[[j]]$S1[k, , drop = FALSE])
  }
  list(est0 = Reduce(`+`, Map(function(f, ww) f$est0 * ww, fits, w)), est1 = Reduce(`+`, Map(function(f, ww) f$est1 * ww, fits, w)), S0 = S0, S1 = S1)
}

FAM <- list(std = c("exp", "weibull", "gompertz", "llogis", "lnorm", "gengamma"),
            spline = c("1ph", "2ph", "3ph", "1np", "2np", "3np"),
            rel = c("1ph", "2ph", "1np", "2np"),
            mixcure = c("weibull", "llogis", "lnorm"),
            nmixcure = c("weibull", "llogis", "lnorm"))
OUTNAME <- c(std = "std", spline = "spline", rel = "spline_rel", mixcure = "mixcure", nmixcure = "nmixcure")

run_trial <- function(id) {
  of <- file.path(out_dir, paste0(id, ".csv")); if (file.exists(of)) return(NULL)
  set.seed(1)
  dat <- read.csv(file.path(in_dir, paste0(id, ".csv")))
  bg <- read.csv(file.path(in_dir, paste0(id, "_bg.csv")))
  hbg <- bg$h; Sbg <- exp(-c(0, cumsum(head(hbg, -1))))
  dat$bh <- approx(tgrid, hbg, dat$time, rule = 2)$y
  fits <- lapply(names(FAM), function(f) lapply(FAM[[f]], function(s) fs_fit(dat, f, s, Sbg))); names(fits) <- names(FAM)
  out <- list(); nfit <- c()
  for (f in c(names(FAM), "all")) {
    ff <- if (f == "all") unlist(fits, recursive = FALSE) else fits[[f]]
    nm <- if (f == "all") "all" else OUTNAME[[f]]
    nfit[nm] <- sum(!sapply(ff, is.null))
    for (avg in c(FALSE, TRUE)) {
      r <- fs_combine(ff, avg)
      if (!is.null(r)) out[[length(out) + 1]] <- summ(paste0("fsj_", nm, if (avg) "_avg" else "_aic"), r$est0, r$est1, r$S0, r$S1)
    }
  }
  write.csv(do.call(rbind, out), of, row.names = FALSE)
  message(id, " fits: ", paste(names(nfit), nfit, sep = "=", collapse = " "))
}

ids <- sub("\\.csv$", "", list.files(in_dir, pattern = "\\.csv$")); ids <- ids[!grepl("_bg$", ids)]
if (length(args) > 3) ids <- head(ids, as.integer(args[4]))
cat("trials:", length(ids), "\n")
invisible(mclapply(ids, function(id) tryCatch(run_trial(id), error = function(e) { message(id, ": ", conditionMessage(e)); NULL }),
                   mc.cores = ncores, mc.preschedule = FALSE))
cat("done\n")
