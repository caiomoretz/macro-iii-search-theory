# Exercise 4: Computational McCall Search Model
# Pure base Julia (stdlib only); 7-bit ASCII, <= 65 chars/line

using Random, Statistics, DelimitedFiles, Printf

# Grid size, VFI tolerance, and iteration cap (10_000 = 10000).
const N_GRID = 4000
const TOL = 1e-6
const MAX_ITER = 10_000
const BETA = 0.9
const M_SIM = 100_000
const T_MAX = 10_000

# Check the model parameters shared by the solver and benchmark.
function check_mccall_parameters(beta, c)
    0 < beta < 1 || throw(ArgumentError("beta must be in (0,1)"))
    isfinite(c) || throw(ArgumentError("c must be finite"))
end

# N midpoints (i - 0.5)/N on [0,1], each with equal weight 1/N.
midpoint_grid(n) = [(i - 0.5) / n for i in 1:n]

# Apply one Bellman step with precomputed employment values.
function bellman_step_on_grid(beta, c, v, employed)
    # Waiting value: mean(v) approximates int_0^1 v(w') dw'.
    u_wait = c + beta * mean(v)
    # Update post-offer values and step ||v_new - v||_inf.
    v_new = max.(employed, u_wait)
    diff = maximum(abs(new - old)
                   for (new, old) in zip(v_new, v))
    # Return (v_new, diff): updated vector and sup-norm step.
    return v_new, diff
end

# One Bellman step on equally weighted midpoints (Ex. 4c).
function bellman_step(beta, c, v0)
    check_mccall_parameters(beta, c)
    if isempty(v0) || !all(isfinite, v0)
        throw(ArgumentError("v0 must contain finite values"))
    end
    w = midpoint_grid(length(v0))
    return bellman_step_on_grid(beta, c, v0, w ./ (1.0 - beta))
end

function solve_mccall(beta, c; n=N_GRID, tol=TOL,
                      max_iter=MAX_ITER)
    check_mccall_parameters(beta, c)
    n isa Integer && n > 0 ||
        throw(ArgumentError("n must be a positive integer"))
    isfinite(tol) && tol > 0 ||
        throw(ArgumentError("tol must be finite and positive"))
    if !(max_iter isa Integer && max_iter > 0)
        throw(ArgumentError("max_iter must be positive integer"))
    end
    # Build midpoint grid, fixed employment values, and v^(0)=0.
    w = midpoint_grid(n)
    employed = w ./ (1.0 - beta)
    v = zeros(n)
    diff = Inf
    iters = 0
    # Iterate until sup-norm step < tol (or hit max_iter).
    for it in 1:max_iter
        v, diff = bellman_step_on_grid(beta, c, v, employed)
        iters = it
        if diff < tol
            break
        end
    end
    # Stop with an error if VFI does not meet tolerance.
    if diff >= tol || !isfinite(diff)
        error("VFI failed to converge after $iters steps: $diff")
    end
    # Recover w_R^num (w_R_num) and lowest accepted grid node.
    v_bar = mean(v)
    u_wait = c + beta * v_bar
    w_R_num = (1.0 - beta) * u_wait
    n_acc = count(x -> x >= w_R_num, w)
    w_R_grid = n_acc > 0 ? w[n - n_acc + 1] : NaN
    return (w=w, v=v, v_bar=v_bar, u_wait=u_wait,
            w_R_num=w_R_num, w_R_grid=w_R_grid,
            n_acc=n_acc, iters=iters, diff=diff)
end

# Closed-form continuous cutoff w_R^analytical (Ex. 4f).
function w_R_ana(beta, c)
    check_mccall_parameters(beta, c)
    # Boundary regimes: reject all (c >= 1) or accept all.
    c >= 1 && return c
    all_accept_cutoff = (1.0 - beta) * c + beta / 2.0
    all_accept_cutoff <= 0 && return all_accept_cutoff
    discount_gap = 1.0 - beta
    flow_gap = 1.0 - c
    disc = discount_gap * (discount_gap + 2.0 * beta * flow_gap)
    root = sqrt(disc)
    if c > 0.5
        # Compute the distance to the upper support directly.
        return 1.0 - 2.0 * discount_gap * flow_gap /
                     (discount_gap + root)
    end
    # Rationalize the smaller root for beta close to zero.
    return 2.0 * all_accept_cutoff / (1.0 + root)
end

# Test the exact scalar cutoff equation at each midpoint.
function first_accepted_midpoint(beta, c, w)
    n = length(w)
    for i in eachindex(w)
        tail_gain = 0.5 * ((n - i) / n) * ((n - i + 1) / n)
        if (1.0 - beta) * (w[i] - c) >= beta * tail_gain
            return i
        end
    end
    return nothing
end

# Count offers through the first acceptance. With a finite cap,
# mean_d and se_d summarize capped durations. The number of
# censored spells is cens. With no cap and no acceptable offers,
# mean_d is infinite.
function simulate_spells(w_R, m, rng; w_grid=nothing,
                         t_max=typemax(Int))
    m isa Integer && m > 0 ||
        throw(ArgumentError("m must be a positive integer"))
    if !(t_max isa Integer && t_max > 0)
        throw(ArgumentError("t_max must be a positive integer"))
    end
    isnan(w_R) && throw(ArgumentError("w_R must not be NaN"))
    if w_grid !== nothing && (isempty(w_grid) ||
                              !all(isfinite, w_grid))
        throw(ArgumentError("w_grid must contain finite wages"))
    end

    has_acceptable_offer = w_grid === nothing ? w_R < 1 :
                           any(w -> w >= w_R, w_grid)
    # Zero acceptance prob: every spell hits t_max (or Inf).
    if !has_acceptable_offer
        uncapped = t_max == typemax(Int)
        mean_d = uncapped ? Inf : Float64(t_max)
        se_d = uncapped || m == 1 ? NaN : 0.0
        return (mean_d=mean_d, se_d=se_d, cens=m)
    end
    total = 0.0
    total_sq = 0.0
    censored = 0
    n = w_grid === nothing ? 0 : length(w_grid)
    # Draw offers up to t_max; accept on tie (offer >= w_R).
    for _ in 1:m
        d = 0
        accepted = false
        while d < t_max
            d += 1
            offer = w_grid === nothing ? rand(rng) :
                    w_grid[rand(rng, 1:n)]
            if offer >= w_R
                accepted = true
                break
            end
        end
        # Mark t_max spells without acceptance as censored.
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
    # Return capped mean, standard error, and censored count.
    return (mean_d=m_d, se_d=se_d, cens=censored)
end

function write_csv(path, header, data)
    open(path, "w") do io
        println(io, join(header, ","))
        writedlm(io, data, ",")
    end
end

function main()
    out_dir = @__DIR__
    rng = MersenneTwister(202604)

    c_list = [0.0, 0.25, 0.50, 0.75, 0.90, 1.00]
    sols = Dict(c => solve_mccall(BETA, c) for c in c_list)

    @printf("=== Ex. 4: VFI & Reservation Wage (beta=%g) ===\n",
            BETA)
    println(@sprintf("Grid N=%d, tol=%.1e, M=%d",
                     N_GRID, TOL, M_SIM))
    println("  c   | iter |   diff   | w_R_num  | " *
            "w_R_ana  | abs_err")
    for c in c_list
        s = sols[c]
        wa = w_R_ana(BETA, c)
        err = abs(s.w_R_num - wa)
        @printf("%5.2f | %4d | %.2e | %.6f | %.6f | %.2e\n",
                c, s.iters, s.diff, s.w_R_num, wa, err)
    end

    # Table 2: Simulation vs theory for c < 1
    c_sim = c_list[1:end-1]
    sim_rows = zeros(length(c_sim), 8)
    println("\n=== Ex. 4(g): Duration (c < 1, M=100k) ===")
    println("  c   | cont (SE)      | grid (SE)      | " *
            "cont exact | cont policy | grid policy")
    for (k, c) in enumerate(c_sim)
        s = sols[c]
        wa = w_R_ana(BETA, c)
        first_acc = first_accepted_midpoint(BETA, c, s.w)
        grid_cutoff = first_acc === nothing ? Inf :
                      s.w[first_acc]
        sc = simulate_spells(s.w_R_num, M_SIM, rng; t_max=T_MAX)
        sg = simulate_spells(grid_cutoff, M_SIM, rng;
                             w_grid=s.w, t_max=T_MAX)
        if sc.cens > 0 || sg.cens > 0
            @printf("Censored at %d: %d continuous, %d grid\n",
                    T_MAX, sc.cens, sg.cens)
        end
        theo_ana = 1.0 / (1.0 - clamp(wa, 0.0, 1.0))
        theo_cont = 1.0 / (1.0 - clamp(s.w_R_num, 0.0, 1.0))
        theo_grid = first_acc === nothing ? Inf :
                    N_GRID / (N_GRID - first_acc + 1)
        sim_rows[k, :] = [c, sc.mean_d, sc.se_d,
                          sg.mean_d, sg.se_d, theo_ana,
                          theo_cont, theo_grid]
        @printf("%5.2f | %6.3f (%5.3f) | ",
                c, sc.mean_d, sc.se_d)
        @printf("%6.3f (%5.3f) | %10.3f | %11.3f | %11.3f\n",
                sg.mean_d, sg.se_d, theo_ana, theo_cont,
                theo_grid)
    end

    # Critical c = 1.0 diagnostic block
    s1 = sols[1.00]
    v_exact = 1.0 / (1.0 - BETA)
    val_gap = v_exact - s1.v_bar
    w_gap = 1.0 - s1.w_R_num
    sc1_num = simulate_spells(s1.w_R_num, M_SIM, rng;
                              t_max=T_MAX)
    sc1_ana = simulate_spells(1.0, M_SIM, rng; t_max=T_MAX)
    sg1_exact = simulate_spells(1.0, M_SIM, rng;
                                w_grid=s1.w, t_max=T_MAX)
    println("\n=== Ex. 4(g): Diagnostic for c = 1.0 ===")
    println("1) Cont U[0,1]: w_R=1.0, P(acc)=0, E[D]=Inf")
    @printf("   Capped T_max=%d: mean=%.1f, censored=%d/%d\n",
            T_MAX, sc1_ana.mean_d, sc1_ana.cens, M_SIM)
    @printf("2) Exact grid FP: v*=%.4f, w_R_N=1.0, acc=0/%d\n",
            v_exact, N_GRID)
    @printf("3) VFI tol=%.1e: iters=%d, diff=%.3e\n",
            TOL, s1.iters, s1.diff)
    @printf("   v_bar=%.7f, gap=%.3e (9*diff=%.3e)\n",
            s1.v_bar, val_gap, (BETA / (1.0 - BETA)) * s1.diff)
    @printf("   w_R_num=%.8f, 1-w_R=%.3e (b^2*diff=%.3e)\n",
            s1.w_R_num, w_gap, BETA^2 * s1.diff)
    @printf("   Grid nodes >= w_R_num: %d/%d (w_N=%.6f)\n",
            s1.n_acc, N_GRID, s1.w[end])
    @printf("   Exact grid sim (cap=%d): mean=%.1f, ",
            T_MAX, sg1_exact.mean_d)
    @printf("cens=%d/%d\n", sg1_exact.cens, M_SIM)
    @printf("   Cont sim w/ w_R_num: P(acc)=%.3e, cens=%d/%d\n",
            w_gap, sc1_num.cens, M_SIM)

    # Export the Bellman profiles, including each kink and
    # endpoint.
    c_mk = [0.0, 0.25, 0.50, 0.75, 1.00]
    nodes = sols[0.0].w[20:20:end]
    cutoffs = [sols[c].w_R_num for c in c_mk]
    w_sub = sort!(unique!([0.0; nodes; cutoffs; 1.0]))
    employed = w_sub ./ (1.0 - BETA)
    curves = [max.(employed, sols[c].u_wait) for c in c_mk]
    vf_mat = hcat(w_sub, curves..., employed)
    write_csv(joinpath(out_dir, "ex04_value_functions.csv"),
              ["w", "v_c000", "v_c025", "v_c050",
               "v_c075", "v_c100", "w_emp"], vf_mat)

    # Export CSV 2: Value markers at w_R(c)
    mk_mat = zeros(length(c_mk), 3)
    for (k, c) in enumerate(c_mk)
        wr = sols[c].w_R_num
        mk_mat[k, :] = [c, wr, wr / (1.0 - BETA)]
    end
    write_csv(joinpath(out_dir, "ex04_value_markers.csv"),
              ["c", "w_R_num", "v_at_w_R"], mk_mat)

    # Export CSV 3: Reservation wage curve c = 0.00:0.01:1.00
    c_dense = collect(0.00:0.01:1.00)
    rw_mat = zeros(length(c_dense), 4)
    for (k, c) in enumerate(c_dense)
        s = solve_mccall(BETA, c)
        wa = w_R_ana(BETA, c)
        rw_mat[k, :] = [c, s.w_R_num, wa, abs(s.w_R_num - wa)]
    end
    write_csv(joinpath(out_dir, "ex04_reservation_wage.csv"),
              ["c", "w_R_num", "w_R_ana", "abs_err"], rw_mat)

    # Export CSV 4: Theoretical duration curve c = 0.00:0.02:0.90
    c_dur = collect(0.00:0.02:0.90)
    dur_mat = zeros(length(c_dur), 3)
    for (k, c) in enumerate(c_dur)
        s = solve_mccall(BETA, c)
        wa = w_R_ana(BETA, c)
        dur_mat[k, :] = [c, 1.0 / (1.0 - wa),
                         1.0 / (1.0 - s.w_R_num)]
    end
    write_csv(joinpath(out_dir, "ex04_duration_curve.csv"),
              ["c", "theo_dur_ana", "theo_dur_num"], dur_mat)

    # Export CSV 5: Simulation points
    write_csv(joinpath(out_dir, "ex04_simulation_points.csv"),
              ["c", "sim_cont_mean", "sim_cont_se",
               "sim_grid_mean", "sim_grid_se",
               "theo_dur_ana", "theo_dur_cont_num",
               "theo_dur_grid"], sim_rows)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
