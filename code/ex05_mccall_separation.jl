# Exercise 5(e): McCall with Separation & Offer Probabilities
# Pure base Julia (stdlib only); 7-bit ASCII, <= 65 chars/line

using Random, Statistics, DelimitedFiles, Printf

# Grid size, VFI tolerance, and iteration cap.
const N_GRID = 4000
const TOL = 1e-6
const MAX_ITER = 10_000
# Simulation sample size and duration cap.
const M_SIM = 100_000
const T_MAX = 10_000

function check_ex05_parameters(alpha, gamma, c, beta)
    0 <= alpha <= 1 ||
        throw(ArgumentError("alpha must be in [0,1]"))
    0 <= gamma <= 1 ||
        throw(ArgumentError("gamma must be in [0,1]"))
    0 < beta < 1 || throw(ArgumentError("beta must be in (0,1)"))
    isfinite(c) || throw(ArgumentError("c must be finite"))
end

# Simultaneous (Jacobi) Bellman step on midpoints (Ex. 5c/5e).
function bellman_step_sep(alpha, gamma, c, beta, h, v, w)
    if isempty(v) || length(v) != length(w)
        throw(ArgumentError("v and w need matching lengths"))
    end
    # Midpoint average approximates E[max(v(w'), h)] on U[0,1].
    ev_max = mean(max.(v, h))
    # Update unemployed h and employed v from prior (h, v).
    h_new = c + beta * (gamma * ev_max + (1.0 - gamma) * h)
    v_new = w .+ beta .* ((1.0 - alpha) .* v .+ alpha * h)
    # Joint sup-norm step max(|h_new - h|, ||v_new - v||_inf).
    v_diff = maximum(abs(new - old)
                     for (new, old) in zip(v_new, v))
    diff = max(abs(h_new - h), v_diff)
    # Return (h_new, v_new, diff): new values and step norm.
    return h_new, v_new, diff
end

function solve_ex05(alpha, gamma, c, beta; n=N_GRID,
                    tol=TOL, max_iter=MAX_ITER)
    check_ex05_parameters(alpha, gamma, c, beta)
    n isa Integer && n > 0 ||
        throw(ArgumentError("n must be a positive integer"))
    isfinite(tol) && tol > 0 ||
        throw(ArgumentError("tol must be finite and positive"))
    if !(max_iter isa Integer && max_iter > 0)
        throw(ArgumentError("max_iter must be positive integer"))
    end
    # N equally weighted midpoints on [0,1]; initialize at zero.
    w = [(i - 0.5) / n for i in 1:n]
    h = 0.0
    v = zeros(n)
    diff = Inf
    iters = 0
    # Stop once the joint sup-norm step falls below tol.
    for it in 1:max_iter
        h, v, diff = bellman_step_sep(alpha, gamma, c, beta,
                                      h, v, w)
        iters = it
        if diff < tol
            break
        end
    end
    # Guard against nonconvergence before computing cutoff.
    if diff >= tol || !isfinite(diff)
        error("VFI failed to converge after $iters steps: $diff")
    end
    # Map unemployed value to cutoff w_R^num = (1 - beta) * h.
    w_R_num = (1.0 - beta) * h
    return (w=w, h=h, v=v, w_R_num=w_R_num,
            iters=iters, diff=diff)
end

# Exact closed-form reservation wage for u(x)=x, F=U[0,1]
function w_R_ana_ex05(alpha, gamma, c, beta)
    check_ex05_parameters(alpha, gamma, c, beta)
    a_coef = beta * gamma / (1.0 - beta + beta * alpha)
    if c >= 1.0 || gamma == 0.0
        return c
    elseif c <= -a_coef / 2.0
        return (c + a_coef / 2.0) / (1.0 + a_coef)
    else
        flow_gap = 1.0 - c
        root = sqrt(1.0 + 2.0 * a_coef * flow_gap)
        if c > 0.5
            return 1.0 - 2.0 * flow_gap / (1.0 + root)
        end
        return (2.0 * c + a_coef) / (1.0 + a_coef + root)
    end
end

function acceptance_probability_ex05(gamma, w_R)
    0 <= gamma <= 1 ||
        throw(ArgumentError("gamma must be in [0,1]"))
    isnan(w_R) && throw(ArgumentError("w_R must not be NaN"))
    return gamma * (1.0 - clamp(w_R, 0.0, 1.0))
end

# Count unemployment periods through the first acceptance. With a
# finite cap, mean_d and se_d summarize capped durations.
# With no cap and zero acceptance, mean_d is infinite.
function simulate_spells_ex05(gamma, w_R, m, rng;
                              t_max=typemax(Int))
    m isa Integer && m > 0 ||
        throw(ArgumentError("m must be a positive integer"))
    if !(t_max isa Integer && t_max > 0)
        throw(ArgumentError("t_max must be a positive integer"))
    end
    # Zero acceptance prob: every spell hits t_max (or Inf).
    if acceptance_probability_ex05(gamma, w_R) == 0
        uncapped = t_max == typemax(Int)
        mean_d = uncapped ? Inf : Float64(t_max)
        se_d = uncapped || m == 1 ? NaN : 0.0
        return (mean_d=mean_d, se_d=se_d, cens=m)
    end
    total = 0.0
    total_sq = 0.0
    censored = 0
    # Offer arrives with prob gamma; accept on tie (>= w_R).
    for _ in 1:m
        d = 0
        accepted = false
        while d < t_max
            d += 1
            if rand(rng) < gamma && rand(rng) >= w_R
                accepted = true
                break
            end
        end
        # Count spells hitting t_max without acceptance.
        if !accepted
            censored += 1
        end
        total += d
        total_sq += Float64(d)^2
    end
    m_d = total / m
    se_d = NaN
    if m > 1
        var_d = max(0.0, (total_sq - m * m_d^2) / (m - 1))
        se_d = sqrt(var_d / m)
    end
    return (mean_d=m_d, se_d=se_d, cens=censored)
end

function run_case(label, a, g, c, b, rng)
    s = solve_ex05(a, g, c, b)
    wa = w_R_ana_ex05(a, g, c, b)
    err = abs(s.w_R_num - wa)
    p_acc = acceptance_probability_ex05(g, wa)
    if p_acc == 0
        exact = simulate_spells_ex05(g, wa, M_SIM, rng;
                                     t_max=T_MAX)
        @printf("%-8s | %4d | %.6f | %.6f | %.2e | Inf\n",
                label, s.iters, s.w_R_num, wa, err)
        @printf("  Exact: cap=%d, mean=%.1f, censored=%d/%d\n",
                T_MAX, exact.mean_d, exact.cens, M_SIM)
        p_num = acceptance_probability_ex05(g, s.w_R_num)
        if p_num > 0
            approx = simulate_spells_ex05(g, s.w_R_num, M_SIM,
                                           rng; t_max=T_MAX)
            @printf("  VFI cutoff: P(acc)=%.3e, ", p_num)
            @printf("censored=%d/%d\n", approx.cens, M_SIM)
        end
    else
        sim = simulate_spells_ex05(g, s.w_R_num, M_SIM, rng;
                                   t_max=T_MAX)
        theo = 1.0 / p_acc
        @printf("%-8s | %4d | %.6f | %.6f | %.2e | %6.3f",
                label, s.iters, s.w_R_num, wa, err, theo)
        @printf(" | %6.3f (%5.3f)\n", sim.mean_d, sim.se_d)
        if sim.cens > 0
            @printf("  Censored=%d/%d at cap=%d\n",
                    sim.cens, M_SIM, T_MAX)
        end
    end
    return s
end

function write_csv(path, header, data)
    open(path, "w") do io
        println(io, join(header, ","))
        writedlm(io, data, ",")
    end
end

function main()
    out_dir = @__DIR__
    rng = MersenneTwister(202605)
    a0, g0, c0, b0 = 0.05, 0.60, 0.30, 0.90

    println("=== Ex. 5(e): McCall with Separation ===")
    println(@sprintf("Base (a=%.2f,g=%.2f,c=%.2f,b=%.2f)",
                     a0, g0, c0, b0))
    println(@sprintf("N=%d, tol=%.1e, M=%d",
                     N_GRID, TOL, M_SIM))
    hdr = "  case   | iter | w_R_num  | w_R_ana  |  abs_err " *
          "| theo_D | sim_D (SE)"

    println("\n--- Sweep over alpha ---")
    println(hdr)
    for a in [0.00, 0.02, 0.05, 0.10, 0.15, 0.25]
        run_case(@sprintf("a=%.2f", a), a, g0, c0, b0, rng)
    end

    println("\n--- Sweep over gamma ---")
    println(hdr)
    for g in [0.20, 0.40, 0.60, 0.80, 1.00]
        run_case(@sprintf("g=%.2f", g), a0, g, c0, b0, rng)
    end

    println("\n--- Sweep over c ---")
    println(hdr)
    for c in [0.00, 0.30, 0.50, 0.70, 0.90, 1.00]
        run_case(@sprintf("c=%.2f", c), a0, g0, c, b0, rng)
    end

    println("\n--- Sweep over beta ---")
    println(hdr)
    for b in [0.80, 0.85, 0.90, 0.95]
        run_case(@sprintf("b=%.2f", b), a0, g0, c0, b, rng)
    end

    # Export CSV 1: Bellman profiles at the converged h.
    # Use the support endpoints and every twentieth midpoint.
    w_sub = [0.0; ((20:20:N_GRID) .- 0.5) ./ N_GRID; 1.0]
    vf_mat = zeros(length(w_sub), 7)
    vf_mat[:, 1] = w_sub
    value_cases = [(a0, g0), (0.15, g0), (a0, 0.30)]
    for (i, (a, g)) in enumerate(value_cases)
        h = solve_ex05(a, g, c0, b0).h
        denominator = 1.0 - b0 + b0 * a
        vf_mat[:, 2i] = (w_sub .+ b0 * a * h) ./ denominator
        vf_mat[:, 2i + 1] .= h
    end
    write_csv(joinpath(out_dir, "ex05_value_functions.csv"),
              ["w", "v_base", "h_base", "v_high_a",
               "h_high_a", "v_low_g", "h_low_g"], vf_mat)

    # Export CSV 2: Comparative statics in alpha for 3 gammas
    a_grid = collect(0.00:0.01:0.30)
    cs_mat = zeros(length(a_grid), 7)
    for (k, a) in enumerate(a_grid)
        s03 = solve_ex05(a, 0.30, c0, b0)
        s06 = solve_ex05(a, 0.60, c0, b0)
        s10 = solve_ex05(a, 1.00, c0, b0)
        cs_mat[k, :] = [a,
                        s03.w_R_num,
                        w_R_ana_ex05(a, 0.30, c0, b0),
                        s06.w_R_num,
                        w_R_ana_ex05(a, 0.60, c0, b0),
                        s10.w_R_num,
                        w_R_ana_ex05(a, 1.00, c0, b0)]
    end
    write_csv(joinpath(out_dir, "ex05_comp_statics.csv"),
              ["alpha", "w_R_num_g03", "w_R_ana_g03",
               "w_R_num_g06", "w_R_ana_g06",
               "w_R_num_g10", "w_R_ana_g10"], cs_mat)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
