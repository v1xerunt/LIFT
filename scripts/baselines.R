# HTA-style per-trial extrapolation baselines.
# Usage: Rscript baselines.R <in_dir> <out_dir> <ncores>
# in_dir/<id>.csv: arm,time,event (months); in_dir/<id>_bg.csv: t,h (background hazard per month, monthly grid 0..240)
# out_dir/<id>.csv: method,arm,stat,tau,est,lo,hi   (stat in S,RMST)
suppressMessages({
library(flexsurv); library(flexsurvcure); library(parallel)
})
args <- commandArgs(TRUE)
in_dir <- args[1]; out_dir <- args[2]; ncores <- as.integer(args[3])
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
taus <- c(24, 36, 48, 60, 72, 84, 96, 108, 120, 180, 240)
tgrid <- 0:240
B <- 300

rmst_grid <- function(S, tau) {  # S on tgrid, trapezoid
  sapply(tau, function(tt) { i <- tgrid <= tt; x <- tgrid[i]; y <- S[i]; sum(diff(x) * (head(y, -1) + tail(y, -1)) / 2) })
}

# draws of S on tgrid for one fit: parameter draws from asymptotic normal
draw_S <- function(fit, Sbg, rel) {
  pars <- tryCatch(normboot.flexsurvreg(fit, B = B, raw = TRUE), error = function(e) NULL)
  if (is.null(pars)) return(NULL)
  fn <- function(p) {
    args <- c(list(q = tgrid), as.list(p), fit$aux)
    fa <- names(formals(fit$dfns$p)); if (!("..." %in% fa)) args <- args[names(args) %in% fa]
    s <- tryCatch(do.call(fit$dfns$p, c(args, list(lower.tail = FALSE))), error = function(e) rep(NA, length(tgrid)))
    s[tgrid == 0] <- 1
    if (rel) s <- s * Sbg
    s
  }
  # point estimate
  est <- fn(setNames(fit$res[, "est"], rownames(fit$res)))
  dr <- t(apply(pars, 1, fn)); dr <- pmin(pmax(dr, 0), 1); dr <- dr[complete.cases(dr), , drop = FALSE]
  if (nrow(dr) < 20 || any(!is.finite(est))) return(NULL)
  list(est = est, draws = dr)
}

fit_one <- function(dat, dist, method, Sbg, hbg) {
  rel <- grepl("rel|cure", method)
  dat$bh <- approx(tgrid, hbg, dat$time, rule = 2)$y
  fit <- tryCatch(suppressWarnings({
    if (method == "std") flexsurvreg(Surv(time, event) ~ 1, data = dat, dist = dist)
    else if (method == "spline") flexsurvspline(Surv(time, event) ~ 1, data = dat, k = dist, scale = "hazard")
    else if (method == "spline_rel") flexsurvspline(Surv(time, event) ~ 1, data = dat, k = dist, scale = "hazard", bhazard = bh)
    else if (method == "mixcure") flexsurvcure(Surv(time, event) ~ 1, data = dat, dist = dist, mixture = TRUE, bhazard = bh)
    else if (method == "nmixcure") flexsurvcure(Surv(time, event) ~ 1, data = dat, dist = dist, mixture = FALSE, bhazard = bh)
  }), error = function(e) NULL)
  if (is.null(fit) || !is.finite(fit$AIC)) return(NULL)
  d <- tryCatch(draw_S(fit, Sbg, rel), error = function(e) NULL)
  if (is.null(d)) return(NULL)
  list(aic = fit$AIC, est = d$est, draws = d$draws)
}

specs <- rbind(
  data.frame(method = "std", dist = c("exp", "weibull", "gompertz", "llogis", "lnorm", "gengamma")),
  data.frame(method = "spline", dist = c("1", "2", "3")),
  data.frame(method = "spline_rel", dist = c("1", "2")),
  data.frame(method = "mixcure", dist = c("weibull", "llogis", "lnorm")),
  data.frame(method = "nmixcure", dist = c("weibull", "llogis", "lnorm")))

summ <- function(name, arm_res, tag) {
  rows <- list()
  for (a in 0:1) {
    r <- arm_res[[a + 1]]
    S <- r$est; dr <- r$draws
    rm <- rmst_grid(S, taus)
    rmd <- t(apply(dr, 1, rmst_grid, tau = taus))
    rows[[length(rows) + 1]] <- data.frame(method = name, arm = a, stat = "RMST", tau = taus, est = rm,
      lo = apply(rmd, 2, quantile, 0.025, na.rm = TRUE), hi = apply(rmd, 2, quantile, 0.975, na.rm = TRUE))
    rows[[length(rows) + 1]] <- data.frame(method = name, arm = a, stat = "S", tau = tgrid, est = S, lo = NA, hi = NA)
  }
  # difference (arms independent): pair draws by index
  d0 <- t(apply(arm_res[[1]]$draws, 1, rmst_grid, tau = taus)); d1 <- t(apply(arm_res[[2]]$draws, 1, rmst_grid, tau = taus))
  nn <- min(nrow(d0), nrow(d1)); dd <- d1[sample.int(nrow(d1), nn), , drop = FALSE] - d0[sample.int(nrow(d0), nn), , drop = FALSE]
  rows[[length(rows) + 1]] <- data.frame(method = name, arm = 9, stat = "dRMST", tau = taus,
    est = rmst_grid(arm_res[[2]]$est, taus) - rmst_grid(arm_res[[1]]$est, taus),
    lo = apply(dd, 2, quantile, 0.025, na.rm = TRUE), hi = apply(dd, 2, quantile, 0.975, na.rm = TRUE))
  do.call(rbind, rows)
}

run_trial <- function(id) {
  of <- file.path(out_dir, paste0(id, ".csv"))
  if (file.exists(of)) return(NULL)
  dat <- read.csv(file.path(in_dir, paste0(id, ".csv")))
  bg <- read.csv(file.path(in_dir, paste0(id, "_bg.csv")))
  hbg <- bg$h; Sbg <- exp(-c(0, cumsum(head(hbg, -1))))
  fits <- list(list(), list())
  for (a in 0:1) {
    da <- dat[dat$arm == a, ]
    for (i in seq_len(nrow(specs))) {
      key <- paste(specs$method[i], specs$dist[i], sep = ":")
      dist <- specs$dist[i]; if (grepl("spline", specs$method[i])) dist <- as.integer(dist)
      fits[[a + 1]][[key]] <- fit_one(da, dist, specs$method[i], Sbg, hbg)
    }
  }
  out <- list()
  pick <- function(a, pat) { f <- fits[[a + 1]]; f <- f[grepl(pat, names(f)) & !sapply(f, is.null)]; f }
  for (fam in c("std", "spline", "spline_rel", "mixcure", "nmixcure", "all")) {
    pat <- if (fam == "all") "." else paste0("^", fam, ":")
    ok <- TRUE; best <- list(); avg <- list()
    for (a in 0:1) {
      f <- pick(a, pat)
      if (length(f) == 0) { ok <- FALSE; break }
      aic <- sapply(f, `[[`, "aic")
      best[[a + 1]] <- f[[which.min(aic)]]
      w <- exp(-(aic - min(aic)) / 2); w <- w / sum(w)
      # model averaging: mixture of draws proportional to weights
      nd <- round(w * B); idx <- unlist(lapply(seq_along(f), function(j) if (nd[j] > 0) sample.int(nrow(f[[j]]$draws), nd[j], TRUE)))
      src <- rep(seq_along(f), nd)
      dr <- do.call(rbind, lapply(seq_along(idx), function(k) f[[src[k]]]$draws[idx[k], ]))
      est <- Reduce(`+`, Map(function(x, ww) x$est * ww, f, w))
      avg[[a + 1]] <- list(est = est, draws = dr)
      attr(best[[a + 1]], "name") <- names(f)[which.min(aic)]
    }
    if (!ok) next
    out[[length(out) + 1]] <- summ(paste0(fam, "_aic"), best, "best")
    out[[length(out) + 1]] <- summ(paste0(fam, "_avg"), avg, "avg")
  }
  # also every individual spec for analysis
  for (k in names(fits[[1]])) {
    if (is.null(fits[[1]][[k]]) || is.null(fits[[2]][[k]])) next
    out[[length(out) + 1]] <- subset(summ(k, list(fits[[1]][[k]], fits[[2]][[k]]), "one"), stat != "S")
  }
  res <- do.call(rbind, out)
  write.csv(res, of, row.names = FALSE)
  NULL
}

ids <- sub("\\.csv$", "", list.files(in_dir, pattern = "\\.csv$"))
ids <- ids[!grepl("_bg$", ids)]
cat("trials:", length(ids), "\n")
invisible(mclapply(ids, function(id) tryCatch(run_trial(id), error = function(e) { message(id, ": ", conditionMessage(e)); NULL }),
                   mc.cores = ncores, mc.preschedule = FALSE))
cat("done\n")
