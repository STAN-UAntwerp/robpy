# Reference results of cellWise::MacroPCA and cellWise::MacroPCApredict for robpy's tests.
#
# Run from the repository root, after generate_inputs.py:
#
#   Rscript tests/reference/macropca_reference.R
#
# Generated with R 4.5.1 and cellWise 2.5.7. MacroPCA is deterministic (its directions come
# from the pseudo-random generator of cellWise, and the MCD of the scores is the
# deterministic MCD), so robpy can reproduce it exactly. checkDataSet leaves these data sets
# unchanged (checked below).

suppressMessages(library(cellWise))
stopifnot(packageVersion("cellWise") == "2.5.7")

here <- "tests/reference"
data_dir <- file.path(here, "data")
out_dir <- file.path(here, "expected")
dir.create(out_dir, showWarnings = FALSE)

read_data <- function(name) as.matrix(read.csv(file.path(data_dir, paste0(name, ".csv"))))
write_out <- function(x, name) {
  # 10 significant digits; the tests compare with a relative tolerance of 1e-8
  x <- as.data.frame(x)
  num <- vapply(x, is.numeric, logical(1))
  x[num] <- lapply(x[num], signif, digits = 10)
  write.csv(x, file.path(out_dir, paste0(name, ".csv")), row.names = FALSE)
}
derived_input <- function(x, name) {
  # write a derived input and read it back, so that R and robpy use the same numbers
  write_out(x, name)
  as.matrix(read.csv(file.path(out_dir, paste0(name, ".csv"))))
}
cellmask <- function(ind, X) {
  W <- matrix(0L, nrow(X), ncol(X))
  W[ind] <- 1L
  W
}

write_rows <- function(out, X, name, imputed_cells) {
  # the outputs per row and per cell that MacroPCA and MacroPCApredict share
  rows <- seq_len(nrow(X))
  write_out(data.frame(od = out$OD, sd = out$SD, high_od = rows %in% out$highOD + 0L,
                       high_sd = rows %in% out$highSD + 0L), paste0(name, "_rows"))
  write_out(out$scores, paste0(name, "_scores"))
  write_out(out$stdResid, paste0(name, "_residuals"))
  write_out(cellmask(out$indcells, X), paste0(name, "_flags"))
  write_out(imputed_cells, paste0(name, "_cells"))
  write_out(out$Fullimp$Xfi, paste0(name, "_full"))
}

run_macropca <- function(case, X, k, pars = list(), n_fit = nrow(X)) {
  Xfit <- X[seq_len(n_fit), , drop = FALSE]
  out <- MacroPCA(Xfit, k = k, MacroPCApars = c(pars, list(silent = TRUE)))
  stopifnot(identical(dim(out$remX), dim(Xfit)))
  write_out(out$loadings, paste0(case, "_loadings"))
  write_out(data.frame(eigenvalue = out$eigenvalues), paste0(case, "_eigenvalues"))
  write_out(data.frame(center = out$center, scale = out$scaleX, resid_scale = out$residScale),
            paste0(case, "_columns"))
  write_out(data.frame(k = out$k, h = out$h, cutoff_od = out$cutoffOD, cutoff_sd = out$cutoffSD),
            paste0(case, "_summary"))
  write_rows(out, Xfit, case, out$Cellimp$Xci)
  write_out(out$X.NAimp, paste0(case, "_na"))
  if (n_fit < nrow(X)) {
    Xnew <- X[(n_fit + 1):nrow(X), , drop = FALSE]
    new <- MacroPCApredict(Xnew, out)
    # Cellimp of MacroPCApredict reverts the rows with a high OD to their NA imputation with
    # Xci[highOD] (elementwise); the intended rowwise version is the reference for robpy
    cells <- new$Fullimp$Xfi
    cells[new$highOD, ] <- new$Xnew.NAimp[new$highOD, ]
    write_rows(new, Xnew, paste0(case, "_new"), cells)
    write_out(new$Xnew.NAimp, paste0(case, "_new_na"))
  }
}

M <- read_data("macropca")
run_macropca("macropca_k3", M, k = 3, n_fit = 200)
run_macropca("macropca_k2_noscale", M[1:200, ], k = 2, pars = list(scale = FALSE))

# k = 0: the explained variance of the initial h-subset, from which k is chosen
pdf(NULL)  # MacroPCA draws a scree plot for k = 0
k0 <- MacroPCA(M[1:200, ], k = 0, MacroPCApars = list(silent = TRUE))
write_out(data.frame(eigenvalue = k0$eigenvalues, cumulative = k0$cumulativeVar),
          "macropca_k0_table")

# glass data: every 15th wavelength, without the columns whose MAD is 0 (which checkDataSet
# would remove)
data(data_glass)
G <- as.matrix(data_glass)[, seq(1, ncol(data_glass), by = 15)]
G <- derived_input(G[, apply(G, 2, mad) > 1e-12], "macropca_glass_input")
run_macropca("macropca_glass", G, k = 4)
