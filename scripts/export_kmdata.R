suppressMessages(library(kmdata))
k <- as.data.frame(kmdata::kmdata_key)
k$file <- NA; k$arm_names <- NA; k$n0 <- NA; k$n1 <- NA
for (i in seq_len(nrow(k))) {
  nm <- k$name[i]
  d <- tryCatch(get(nm, envir = asNamespace("kmdata")), error=function(e) tryCatch(kmdata::ipd(nm), error=function(e) NULL))
  if (is.null(d)) next
  d <- as.data.frame(d); arms <- levels(factor(d$arm))
  k$arm_names[i] <- paste(arms, collapse=" | ")
  if (length(arms)!=2) next
  d$armi <- as.integer(factor(d$arm)) - 1
  f <- file.path("data/raw/kmdata", paste0(gsub("[^A-Za-z0-9]","_",nm), ".csv"))
  write.csv(data.frame(time=d$time, event=d$event, arm=d$armi), f, row.names=FALSE)
  k$file[i] <- f; k$n0[i] <- sum(d$armi==0); k$n1[i] <- sum(d$armi==1)
}
write.csv(k, "data/raw/kmdata_key.csv", row.names=FALSE)
cat(sum(!is.na(k$file)), "exported\n"); print(table(k$Outcome[!is.na(k$file)])); print(table(k$InterventionClass)); print(table(k$Cancer)); print(table(k$Units))
