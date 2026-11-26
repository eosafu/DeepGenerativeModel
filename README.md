# Copula and spatial-regularized deep generative model for mapping disease comorbidity
Geospatial health disproportionality remains a critical public health concern, driven by spatially varying environmental, socioeconomic, and demographic factors. Although statistical models have been developed to identify risk factors and characterize spatial patterns,  methods that jointly account for nonlinear covariate effects, spatial dependence, and complex associations among comorbid conditions remain limited. To address this gap, this study proposes a hybrid deep generative framework that integrates a variational autoencoder, spatial modeling, and copula-based dependence structure in a unified modeling framework to characterize geospatial disproportionalities in childhood disease comorbidity. The variational autoencoder captures nonlinear relationships between covariates and disease outcomes, the spatial component accounts for geographic heterogeneity and spatial dependence, and the copula formulation flexibly characterizes dependence between disease conditions. Additionally, covariate effects within the framework were quantified to facilitate epidemiological interpretation of exposures. The proposed method was benchmarked against commonly used methods and applied to characterize comorbidity in West African countries using the Demographic and Health Survey data. 


<img width="1098" height="533" alt="image" src="https://github.com/user-attachments/assets/55af9f88-8f1b-41bb-8a29-f544b56e3523" />


```{R}
# Run from the extracted spatial_copula_vae directory.
# install.packages(c("torch", "Matrix", "sf", "spdep", "pROC"))
# torch::install_torch()  # only if the runtime has not been installed
source("spatial_copula_vae.R")

# Self-contained demonstration: six regions on a chain, 480 observations.
set.seed(42)
ids <- sprintf("area_%02d", 1:6)
W <- matrix(0, 6, 6)
W[cbind(1:5, 2:6)] <- 1
W <- W + t(W)
Q <- diag(rowSums(W)) - W
# Deliberately name the matrix, so region labels are never interpreted as row numbers.
dimnames(Q) <- list(ids, ids)
n <- 480L
region <- sample(ids, n, replace = TRUE)
x <- cbind(age_scaled = rnorm(n), exposure = rbinom(n, 1, .4), income_scaled = rnorm(n))
shared <- rnorm(n)
y <- cbind(outcome_1 = as.integer(x[,1] + shared + rnorm(n) > 0),
           outcome_2 = as.integer(-x[,3] + shared + rnorm(n) > 0))

fit <- fit_spatial_copula_vae(
  x = x, y = y, region = region,
  precision = Q, ridge = .1,  # Q is singular until a positive ridge is added
  family = "gaussian",      # also "clayton", "frank", "gumbel"
  mode = "auto", memory_mb = 512,
  validation_strategy = "spatial",
  hidden_dim = 32L, latent_dim = 4L,
  epochs = 300L, patience = 30L, min_epochs = 20L, seed = 42L
)
print(fit)
pred <- predict(fit, x, region = region)
head(pred)
plot(fit$history$epoch, fit$history$validation_joint_nll, type = "l",
     xlab = "Epoch", ylab = "Validation joint negative log likelihood")
abline(v = fit$best_epoch, lty = 2)

# User-data adaptation (replace paths/column names; do not run unchanged):
if (FALSE) {
  df <- read.csv("malnutrition.csv", check.names = FALSE)
  predictors <- c("mother_age", "child_age", "haz", "waz", "whz")
  # Never include outcomes, their deterministic derivatives, or row identifiers in x.
  # Match your scientific prediction time: future/unavailable covariates also leak information.
  x <- as.matrix(df[, predictors])
  y <- as.matrix(df[, c("fever", "diarrhea")])

  # A: named precision matrix (row/column IDs must match df$region values).
  fit <- fit_spatial_copula_vae(x, y, df$region,
    precision = Q_matrix, family = "frank", ridge = 0)

  # B: unnamed precision matrix; supply its real, original row order.
  fit <- fit_spatial_copula_vae(x, y, df$region,
    precision = Q_matrix, precision_ids = matrix_region_ids,
    family = "clayton", ridge = .1)

  # C: polygons in a shapefile (keep .shp/.shx/.dbf/.prj companions together).
  # No existing precision is passed in this branch.
  fit <- fit_spatial_copula_vae(x, y, df$region,
    shape = "boundaries/regions.shp", shape_id = "REGION_ID",
    family = "gumbel", queen = TRUE, ridge = .1)

  # D: an sf object or GeoPackage works through the same shape argument.
  polygons <- sf::st_read("boundaries.gpkg", layer = "regions", quiet = TRUE)
  fit <- fit_spatial_copula_vae(x, y, df$region,
    shape = polygons, shape_id = "REGION_ID", family = "gaussian")

  # Compare copulas on IDENTICAL train/validation rows. Keep a separate final test set.
  spatial <- prepare_spatial(df$region, precision = Q_matrix, ridge = .1)
  split <- make_spatial_split(spatial$index, spatial$neighbors, strategy = "spatial")
  fits <- setNames(lapply(c("gaussian", "clayton", "frank", "gumbel"), function(fam) {
    fit_spatial_copula_vae(x, y, df$region, precision = Q_matrix, ridge = .1,
                          family = fam, split = split, seed = 1234L)
  }), c("gaussian", "clayton", "frank", "gumbel"))
  sapply(fits, function(f) f$best_validation_nll)

  # An explicit split can leave test rows out of both training and validation.
  # Predefine train_rows, validation_rows, and test_rows without overlap.
  fit <- fit_spatial_copula_vae(x, y, df$region, precision = Q_matrix, ridge = .1,
    split = list(train = train_rows, validation = validation_rows))
  ptest <- predict(fit, x[test_rows, , drop = FALSE], df$region[test_rows])
  source("score_binary.R")
  score_binary(y[test_rows, 1], ptest$p1)
  score_binary(y[test_rows, 2], ptest$p2)
}

```
