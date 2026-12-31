suppressPackageStartupMessages({
    library(splatter)
    library(Matrix)
    library(hdf5r)
})

baron_parameters <- function() {
    newSplatParams(
        mean.shape = 0.56718043112726702, mean.rate = 3.9277767247000739,
        lib.norm = FALSE, lib.loc = 8.3208451290878109,
        lib.scale = 0.63558579081333011,
        out.prob = 0.0098305084745762706,
        out.facLoc = 4.2585372860056783, out.facScale = 0.83003143886731945,
        bcv.common = 0.52115773991376035, bcv.df = 45.034417567145944,
        dropout.mid = 0.11589467442553661, dropout.shape = -0.99716709790822278
    )
}

scenarios <- list(
    reference = list(batchCells = 4000, de.facLoc = 1, dropout.type = "none"),
    expression_dropout = list(batchCells = 6000, de.facLoc = 1,
                              dropout.type = "experiment", dropout.mid = -1,
                              dropout.shape = -1),
    d70_spread = list(batchCells = 6000, de.facLoc = 0.7,
                      dropout.type = "none", dropout.mid = 0, dropout.shape = -1)
)

generate_scenario <- function(name, output) {
    params <- baron_parameters()
    settings <- scenarios[[name]]
    if (name == "d70_spread") {
        settings$lib.scale <- 1.6 * getParam(params, "lib.scale")
    }
    sim <- do.call(splatSimulate, c(list(
        params = params, method = "groups", seed = 0, verbose = FALSE,
        nGenes = 5000, group.prob = rep(1 / 6, 6),
        de.prob = 0.1, de.downProb = 0.5, de.facScale = 0.4
    ), settings))
    x <- as.matrix(SummarizedExperiment::assay(sim, "counts"))
    labels <- as.character(SummarizedExperiment::colData(sim)$Group)
    cells <- paste0(name, "_", colnames(sim))
    genes <- rownames(sim)
    stopifnot(nrow(x) == 5000, ncol(x) == settings$batchCells,
              length(unique(labels)) == 6, all(colSums(x) > 0))
    parts <- partitions(labels)
    stopifnot(all(lengths(parts) == 2000L),
              identical(sort(unlist(parts, use.names = FALSE)), seq_along(labels)))
    test <- parts$evaluation
    verify_evaluation(name, x[, test], cells[test], genes, labels[test])

    for (part in names(parts)) {
        idx <- parts[[part]]
        dest <- file.path(output, name, part)
        if (!dir.create(dest, recursive = TRUE)) stop("Cannot create ", dest)
        write_h5ad(file.path(dest, "counts.h5ad"), x[, idx], cells[idx],
                   genes, labels[idx])
    }
    message(name, ": evaluation verified; wrote ", length(parts), " partitions.")
}

partitions <- function(labels) {
    a <- stratified_split(seq_along(labels), labels)
    if (length(labels) == 4000L) {
        return(list(development = sort(a$first), evaluation = sort(a$rest)))
    }
    b <- stratified_split(a$rest, labels)
    list(development_a = sort(a$first), development_b = sort(b$first),
         evaluation = sort(b$rest))
}

stratified_split <- function(ids, labels) {
    shuffle <- numpy_shuffle()
    groups <- split(ids, labels[ids])
    target <- lengths(groups) / length(ids) * 2000
    n <- floor(target)
    fraction <- target - n
    for (v in sort(unique(fraction), decreasing = TRUE)) {
        missing <- 2000 - sum(n)
        if (!missing) break
        ties <- shuffle(which(fraction == v))
        add <- head(ties, min(missing, length(ties)))
        n[add] <- n[add] + 1L
    }
    groups <- lapply(groups, shuffle)
    first <- unlist(Map(head, groups, n), use.names = FALSE)
    rest <- unlist(Map(tail, groups, -n), use.names = FALSE)
    list(first = shuffle(first), rest = shuffle(rest))
}

numpy_shuffle <- function() {
    saved <- get(".Random.seed", envir = .GlobalEnv)
    on.exit(assign(".Random.seed", saved, envir = .GlobalEnv))
    state <- integer(624L)
    for (i in 1:623) {
        z <- bitwXor(state[i], bitwShiftR(state[i], 30L))
        u <- (1812433253 * (z %% 65536) +
              ((1812433253 * (z %/% 65536)) %% 65536) * 65536 + i) %% 2^32
        state[i + 1L] <- as.integer(if (u >= 2^31) u - 2^32 else u)
    }
    assign(".Random.seed", c(saved[1L], 624L, state), envir = .GlobalEnv)
    words <- floor(stats::runif(40000L) * 2^32)
    pos <- 0L
    function(x) {
        if (length(x) < 2L) return(x)
        for (i in length(x):2L) {
            span <- 2^ceiling(log2(i))
            repeat {
                pos <<- pos + 1L
                if (pos > length(words)) stop("Permutation stream exhausted")
                j <- 1L + words[pos] %% span
                if (j <= i) break
            }
            tmp <- x[i]
            x[i] <- x[j]
            x[j] <- tmp
        }
        x
    }
}

verify_evaluation <- function(name, x, cells, genes, labels) {
    expected <- c(
        reference = "df92e51df81e693585b604fe311343fdd74038bc4c2eb98ed92912184d3a70ed",
        expression_dropout = "1e6ef79a6a743b0812c53c53c4190acc36bbaa1eaf3538501b6097654666ac32",
        d70_spread = "30ea8a109b93de3f6eeb0e58714c647ebe9a639b6f7d775ee5413d4f283a8d6a"
    )
    header <- charToRaw(paste(c(cells, genes, labels), collapse = "\n"))
    counts <- writeBin(as.integer(x), raw(), size = 4L, endian = "little")
    actual <- digest::digest(c(header, counts), algo = "sha256", serialize = FALSE)
    if (actual != expected[[name]]) {
        stop(name, ": evaluation differs from the archived input. ",
             "Check the R and package versions listed above. SHA-256: ", actual)
    }
}

write_h5ad <- function(path, counts, cells, genes, labels) {
    f <- H5File$new(path, mode = "w-")
    on.exit(f$close_all())
    text_type <- H5T_STRING$new(size = Inf)
    text_type$set_cset("UTF-8")
    scalar <- H5S$new("scalar")
    attr_text <- function(obj, key, value) {
        obj$create_attr(key, robj = value, dtype = text_type, space = scalar)
    }
    encode <- function(obj, type, version = "0.2.0") {
        attr_text(obj, "encoding-type", type)
        attr_text(obj, "encoding-version", version)
    }
    strings <- function(obj, key, values) {
        ds <- obj$create_dataset(key, robj = values, dtype = text_type)
        encode(ds, "string-array")
    }
    frame <- function(key, ids, columns) {
        g <- f$create_group(key)
        encode(g, "dataframe")
        attr_text(g, "_index", "_index")
        space <- H5S$new("simple", dims = length(columns))
        if (length(columns)) {
            g$create_attr("column-order", robj = columns, dtype = text_type, space = space)
        } else {
            g$create_attr("column-order", dtype = h5types$H5T_IEEE_F64LE, space = space)
        }
        strings(g, "_index", ids)
        g
    }
    encode(f, "anndata", "0.1.0")
    x <- f$create_group("X")
    encode(x, "csr_matrix", "0.1.0")
    m <- as(Matrix::Matrix(counts, sparse = TRUE), "dgCMatrix")
    h5attr(x, "shape") <- rev(dim(m))
    x$create_dataset("data", robj = m@x, dtype = h5types$H5T_IEEE_F32LE)
    x$create_dataset("indices", robj = m@i)
    x$create_dataset("indptr", robj = m@p)
    obs <- frame("obs", cells, "celltype")
    frame("var", genes, character())
    ct <- obs$create_group("celltype")
    encode(ct, "categorical")
    boolean <- H5T_ENUM$new(c("FALSE", "TRUE"), 0:1)
    ct$create_attr("ordered", robj = 0L, dtype = boolean, space = scalar)
    levels <- sort(unique(labels))
    strings(ct, "categories", levels)
    codes <- ct$create_dataset("codes", robj = match(labels, levels) - 1L,
                               dtype = h5types$H5T_STD_I8LE)
    encode(codes, "array")
    for (key in c("layers", "obsm", "obsp", "uns", "varm", "varp")) {
        encode(f$create_group(key), "dict", "0.1.0")
    }
}

main <- function(args) {
    if (length(args) > 1L || any(args %in% c("-h", "--help"))) {
        message("Usage: Rscript --vanilla generate_splat.R [new_output_directory]")
        return(invisible(NULL))
    }
    output <- if (length(args)) args[[1L]] else "splat_data"
    if (file.exists(output)) stop("Choose a new output directory: ", output)
    if (!dir.create(output, recursive = TRUE)) stop("Cannot create ", output)
    RNGkind("Mersenne-Twister", "Inversion", "Rejection")
    set.seed(0L)
    for (name in names(scenarios)) {
        message("Generating ", name, " ...")
        generate_scenario(name, output)
        gc()
    }
    message("Done. Output: ", normalizePath(output))
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))
