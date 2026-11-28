#!/usr/bin/env julia
using ArgParse
using CSV
using DataFrames
using Distributions
using LinearAlgebra
using MixedModels
using Random
using Statistics
using StatsModels

BLAS.set_num_threads(parse(Int, get(ENV, "OPENBLAS_NUM_THREADS", "4")))
Random.seed!(123)

function get_coef(model::LinearMixedModel, param_name::AbstractString, col_name::AbstractString)
    cnames = coefnames(model)
    idx = findfirst(==(string(param_name)), cnames)
    isnothing(idx) && return NaN
    ct = coeftable(model)
    col_idx = findfirst(==(string(col_name)), ct.colnms)
    isnothing(col_idx) && return NaN
    return ct.cols[col_idx][idx]
end

function parse_commandline()
    s = ArgParseSettings(description = "Fit LMMs evaluating current-word surprisal against log-frequency and spillover RT baselines.")
    @add_arg_table! s begin
        "--cleaned-data"
            help = "Path to preprocessed reading time CSV (exploratory or held-out split)"
            arg_type = String
            required = true
        "--surprisal-file"
            help = "Path to full-story language model surprisal CSV"
            arg_type = String
            required = true
        "--output-dir"
            help = "Output directory for evaluation CSV"
            arg_type = String
            default = "output/lmm_results"
        "--metrics"
            help = "Comma-separated list of surprisal columns to evaluate (default: auto-detect surprisal_*)"
            arg_type = String
            default = ""
        "--dv"
            help = "Dependent variable column name (default: log_rt)"
            arg_type = String
            default = "log_rt"
    end
    return parse_args(s)
end

function main()
    args = parse_commandline()
    model_id = replace(basename(args["surprisal-file"]), ".csv" => "")
    subset_id = replace(basename(args["cleaned-data"]), ".csv" => "")
    dv = args["dv"]
    dv_suffix = dv == "log_rt" ? "" : "_$(dv)"
    output_path = joinpath(args["output-dir"], "eval_$(model_id)_on_$(subset_id)$(dv_suffix).csv")

    if isfile(output_path)
        println("Output already exists at: $output_path. Skipping.")
        return
    end

    df_beh = CSV.read(args["cleaned-data"], DataFrame)
    df_metrics = CSV.read(args["surprisal-file"], DataFrame)

    # Ensure log-frequency controls exist (computing log2 from raw freq if loading legacy splits)
    if !("log_freq" in names(df_beh))
        df_beh.log_freq = log2.(Float64.(df_beh.freq))
        df_beh.prev_log_freq = passmissing(log2).(df_beh.prev_freq)
        df_beh.prev2_log_freq = passmissing(log2).(df_beh.prev2_freq)
    end

    if !isempty(strip(args["metrics"]))
        active_metrics = String.(filter(m -> string(m) in names(df_metrics), split(strip(args["metrics"]), ",")))
    else
        active_metrics = filter(c -> c == "surprisal" || startswith(c, "surprisal_"), names(df_metrics))
    end
    isempty(active_metrics) && error("No testable metrics found in $(args["surprisal-file"]).")

    keep_metric_cols = unique(vcat(["story_id", "wordnum"], active_metrics))
    df_eval = innerjoin(df_beh, df_metrics[:, keep_metric_cols], on = [:story_id, :wordnum], makeunique = true)

    df_eval.word = string.(df_eval.word)
    df_eval.subject_id = string.(df_eval.subject_id)
    df_eval.subj_sent = df_eval.subject_id .* "_" .* string.(df_eval.story_id) .* "_" .* string.(df_eval.sentence_id)

    baseline_controls = ["log_freq", "len", "wordnum", "prev_log_freq", "prev_len", "prev2_log_freq", "prev2_len"]
    required_vars = vcat([dv, "subj_sent", "subject_id", "word"], baseline_controls, active_metrics)
    dropmissing!(df_eval, required_vars)
    nrow(df_eval) == 0 && error("No valid observations remain after dropping missing values.")

    for col in vcat(baseline_controls, active_metrics)
        vals = Float64.(df_eval[!, col])
        s = std(vals)
        df_eval[!, col] = s > 0 ? (vals .- mean(vals)) ./ s : vals
    end

    println("Fitting baseline LMM across $(nrow(df_eval)) observations...")
    base_rhs = "log_freq + len + wordnum + prev_log_freq + prev_len + prev2_log_freq + prev2_len + (1 | subject_id) + (1 | word) + (1 | subj_sent)"
    m_base = fit(LinearMixedModel, eval(Meta.parse("@formula($dv ~ $base_rhs)")), df_eval; REML = false, progress = false)

    check_conv(m) = m.optsum.returnvalue ∈ (:FTOL_REACHED, :XTOL_REACHED, :SUCCESS)
    base_conv = check_conv(m_base)
    base_sing = issingular(m_base)
    ll_base = loglikelihood(m_base)

    results = []
    for metric in active_metrics
        println("  -> Evaluating metric: $metric")
        f_full = eval(Meta.parse("@formula($dv ~ $metric + $base_rhs)"))
        m_full = fit(LinearMixedModel, f_full, df_eval; REML = false, progress = false)

        ll_full = loglikelihood(m_full)
        delta_ll = ll_full - ll_base
        lrt_stat = max(0.0, 2.0 * delta_ll)
        p_val = ccdf(Chisq(1), lrt_stat)

        push!(results, (
            dataset_source = args["cleaned-data"],
            model_source   = args["surprisal-file"],
            metric_tested  = metric,
            n_observations = nrow(df_eval),
            ll_baseline    = ll_base,
            ll_full        = ll_full,
            delta_ll       = delta_ll,
            p_value        = p_val,
            is_significant = p_val < 0.05,
            base_converged = base_conv,
            full_converged = check_conv(m_full),
            base_singular  = base_sing,
            full_singular  = issingular(m_full),
            coef           = get_coef(m_full, metric, "Coef."),
            se             = get_coef(m_full, metric, "Std. Error"),
            p_coef         = get_coef(m_full, metric, "Pr(>|z|)"),
        ))
    end

    out_df = DataFrame(results)
    mkpath(args["output-dir"])
    CSV.write(output_path, out_df)

    println("\n=== Evaluation Summary ===")
    for r in eachrow(out_df)
        println("$(rpad(r.metric_tested, 26)) | ΔLL: $(rpad(round(r.delta_ll, digits=2), 8)) | p: $(r.p_value) | β: $(round(r.coef, digits=4))")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
