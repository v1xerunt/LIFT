# Joint two-arm baselines (2026-12-10, reviewer question: is LIFT's dRMST advantage just joint modelling + an HR prior?).
# Both arms are fitted in ONE model with arm as a covariate, so the two arms share the baseline hazard shape and the
# dRMST draws come from the same posterior / parameter draws.
#   sxj_vague  survextrap ~ arm, non-proportional hazards, default vague prior on log HR (normal(0, 2.5))
#   sxj_hr     survextrap ~ arm, non-proportional hazards, log HR ~ normal(-0.375, 0.25): the moments of LIFT's
#              simulator prior on the central HR (log-uniform on 0.45-1.05: mean log 0.687, SD 0.245)
#   sxj_hr_ph  as sxj_hr but proportional hazards (strongest structure)
#   fsj_std_aic / fsj_std_avg   flexsurv standard distributions, arm on the location parameter (shared shape), AIC / AIC-weighted average
#   fsj_rel_aic                 relative-survival spline (k=1,2) with arm, PH or arm also on gamma1 (non-PH), AIC
# Usage: Rscript joint_bl.R <in_dir> <out_dir> <ncores>   (same input / output format as baselines.R, stat RMST, dRMST, S)
suppressMessages({
  library(survextrap); library(flexsurv); library(parallel)
})
args <- commandArgs(TRUE)
in_dir <- args[1]; out_dir <- args[2]; ncores <- as.integer(args[3])
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
taus <- c(24, 36, 48, 60, 72, 84, 96, 108, 120, 180, 240)
tgrid <- 0:240
B <- 300
nd <- data.frame(arm = c(0, 1))
LOGHR_PRIOR <- p_normal(-0.375, 0.25)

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

# ---------------- survextrap (Bayesian M-spline, background hazard included) ----------------
sx_fit <- function(dat, bh, nonprop, prior) {
  fit <- survextrap(Surv(time, event) ~ arm, data = dat, backhaz = bh, nonprop = nonprop, prior_loghr = prior,
                    mspline = list(df = 10, add_knots = c(120, 240)), chains = 1, iter = 2000, refresh = 0, cores = 1)
  s <- survival(fit, t = tgrid[-1], newdata = nd, niter = 500, sample = TRUE)        # [t, iter, arm]
  S0 <- rbind(1, s[, , 1]); S1 <- rbind(1, s[, , 2])                                 # (241 x iter)
  list(S0 = t(S0), S1 = t(S1))
}

# ---------------- flexsurv joint fits ----------------
fs_fit <- function(dat, kind, spec, Sbg) {
  rel <- kind == "rel"
  fit <- tryCatch(suppressWarnings({
    if (kind == "std") flexsurvreg(Surv(time, event) ~ arm, data = dat, dist = spec)
    else if (spec == "1ph") flexsurvspline(Surv(time, event) ~ arm, data = dat, k = 1, scale = "hazard", bhazard = bh)
    else if (spec == "2ph") flexsurvspline(Surv(time, event) ~ arm, data = dat, k = 2, scale = "hazard", bhazard = bh)
    else if (spec == "1np") flexsurvspline(Surv(time, event) ~ arm + gamma1(arm), data = dat, k = 1, scale = "hazard", bhazard = bh)
    else if (spec == "2np") flexsurvspline(Surv(time, event) ~ arm + gamma1(arm), data = dat, k = 2, scale = "hazard", bhazard = bh)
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
    if (rel) s <- s * Sbg; s })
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

run_trial <- function(id) {
  of <- file.path(out_dir, paste0(id, ".csv")); if (file.exists(of)) return(NULL)
  set.seed(1)
  dat <- read.csv(file.path(in_dir, paste0(id, ".csv")))
  bg <- read.csv(file.path(in_dir, paste0(id, "_bg.csv")))
  hbg <- bg$h; Sbg <- exp(-c(0, cumsum(head(hbg, -1))))
  dat$bh <- approx(tgrid, hbg, dat$time, rule = 2)$y
  bh <- data.frame(time = bg$t, hazard = bg$h)
  out <- list()
  for (v in list(list("sxj_vague", TRUE, p_normal(0, 2.5)), list("sxj_hr", TRUE, LOGHR_PRIOR), list("sxj_hr_ph", FALSE, LOGHR_PRIOR))) {
    r <- tryCatch(sx_fit(dat, bh, v[[2]], v[[3]]), error = function(e) { message(id, " ", v[[1]], ": ", conditionMessage(e)); NULL })
    if (!is.null(r)) out[[length(out) + 1]] <- summ(v[[1]], apply(r$S0, 2, median), apply(r$S1, 2, median), r$S0, r$S1)
  }
  std <- lapply(c("exp", "weibull", "gompertz", "llogis", "lnorm", "gengamma"), function(d) fs_fit(dat, "std", d, Sbg))
  rel <- lapply(c("1ph", "2ph", "1np", "2np"), function(s) fs_fit(dat, "rel", s, Sbg))
  for (v in list(list("fsj_std_aic", std, FALSE), list("fsj_std_avg", std, TRUE), list("fsj_rel_aic", rel, FALSE))) {
    r <- fs_combine(v[[2]], v[[3]])
    if (!is.null(r)) out[[length(out) + 1]] <- summ(v[[1]], r$est0, r$est1, r$S0, r$S1)
  }
  write.csv(do.call(rbind, out), of, row.names = FALSE)
}

ids <- sub("\\.csv$", "", list.files(in_dir, pattern = "\\.csv$")); ids <- ids[!grepl("_bg$", ids)]
if (length(args) > 3) ids <- head(ids, as.integer(args[4]))
cat("trials:", length(ids), "\n")
invisible(mclapply(ids, function(id) tryCatch(run_trial(id), error = function(e) { message(id, ": ", conditionMessage(e)); NULL }),
                   mc.cores = ncores, mc.preschedule = FALSE))
cat("done\n")
