suppressPackageStartupMessages(library(nlme))
d <- data.table::fread("panel.csv", nThread=1)
d$day <- factor(d$day)
t <- system.time({
    fit <- lme(y ~ 1, random = ~ 1 | day, data = d, method = "REML",
               control = lmeControl(tolerance = 1e-10, msTol = 1e-10))
}, gcFirst=FALSE)
s <- fit$sigma^2
out <- c(t[["elapsed"]]*1000, fixef(fit), s*as.numeric(pdMatrix(fit$modelStruct$reStruct$day)), s,
         as.numeric(logLik(fit))/nrow(d))
cat(sprintf("%.17g", out), "\n")
