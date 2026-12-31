using Manifolds

using OrdinaryDiffEq
using DiffEqCallbacks
using Test
using Manifolds: TFVector
using RecursiveArrayTools
using StaticArrays
using StatsBase: pweights
using BoundaryValueDiffEq
using TensorOperations: @tensor
using LinearAlgebra
using Random

@testset "Torus in ℝ³" begin
    M = Manifolds.EmbeddedTorus(3, 2)
    A = Manifolds.DefaultTorusAtlas()
    @test !is_flat(M)

    p0x = [0.5, -1.2]
    X_p0x = [-1.2, 0.4]
    Y_p0x = [-0.2, -0.3]
    p = [Manifolds._torus_param(M, p0x...)...]
    @test p ≈ [1.7230709564189848, -4.431999755591838, 0.958851077208406]
    i_p0x = Manifolds.get_chart_index(M, A, p)
    @test [i_p0x...] ≈ p0x
    @test Manifolds.get_parameters(M, A, i_p0x, p) ≈ [0.0, 0.0]
    @test Manifolds.get_point(M, A, i_p0x, p0x) ≈ [Manifolds._torus_param(M, (2 .* p0x)...)...]
    B = induced_basis(M, A, i_p0x)
    X = get_vector(M, p, X_p0x, B)
    Y = get_vector(M, p, Y_p0x, B)
    @test get_coordinates(M, p, X, B) ≈ X_p0x
    Γ_X_Y = [-0.20602262287496229, -0.11547890480178581]
    @test affine_connection(M, A, i_p0x, p0x, X_p0x, Y_p0x) ≈ Γ_X_Y
    Z_p0x = similar(X_p0x)
    Manifolds.levi_civita_affine_connection!(M, Z_p0x, A, i_p0x, p0x, X_p0x, Y_p0x)
    @test Z_p0x ≈ Γ_X_Y
    Γ_alloc = Manifolds.levi_civita_affine_connection(M, A, i_p0x, p0x, X_p0x, Y_p0x)
    @test Γ_alloc ≈ Γ_X_Y
    css_ref = [0.0 0.0; 0.0 -0.41242466000637795;;; 0.0 1.7168551906246856; -0.41242466000637795 0.0]
    @test christoffel_symbols_second(M, A, i_p0x, p0x) ≈ css_ref
    g_i = local_metric(M, A, i_p0x, p0x)
    @tensor csf_ref[ii, j, k] := g_i[k, l] * css_ref[l, ii, j]
    @test christoffel_symbols_first(M, A, i_p0x, p0x) ≈ csf_ref

    RR = [0.0 0.0; 0.0 0.2648148288193222;;; 0.0 0.0; -0.2648148288193222 0.0;;;; 0.0 -1.1023800405286386; 0.0 0.0;;; 1.1023800405286386 0.0; 0.0 0.0]
    @test riemann_tensor(M, A, i_p0x, p0x) ≈ RR
    W_p0x = similar(X_p0x)
    @tensor W_p0x[i] = RR[i, j, k, l] * X_p0x[j] * Y_p0x[k] * X_p0x[l]
    @test riemann_tensor(M, A, i_p0x, p0x, X_p0x, Y_p0x, X_p0x) ≈ W_p0x

    Ric = ricci_tensor(M, A, i_p0x, p0x)
    Ric_ref = zeros(2, 2)
    @tensor Ric_ref[i, j] = RR[k, k, i, j]
    @test Ric ≈ Ric_ref
    @test ricci_curvature(M, A, i_p0x, p0x) ≈ sum(inverse_local_metric(M, A, i_p0x, p0x) .* Ric)
    a_p = get_parameters(M, A, i_p0x, p)
    @test ricci_curvature(M, A, i_p0x, a_p) / 2 ≈ gaussian_curvature(M, p)
    @test gaussian_curvature(M, A, i_p0x, a_p) ≈ gaussian_curvature(M, p)
    @test Manifolds.kretschmann_scalar(M, A, i_p0x, p0x) ≈ 0.017531723390651732

    einstein_tensor_ref = ricci_tensor(M, A, i_p0x, p0x) - local_metric(M, A, i_p0x, p0x) * ricci_curvature(M, A, i_p0x, p0x) / 2
    @test einstein_tensor(M, A, i_p0x, p0x) ≈ einstein_tensor_ref
    @test det_local_metric(M, A, i_p0x, p0x) ≈ det(local_metric(M, A, i_p0x, p0x))
    @test log_local_metric_density(M, A, i_p0x, p0x) ≈ log(sqrt(abs(det(local_metric(M, A, i_p0x, p0x)))))

    q = [Manifolds._torus_param(M, 3.0, 3.1)...]
    X_q = get_vector(M, q, X_p0x, induced_basis(M, A, Manifolds.get_chart_index(M, A, q)))
    n = Manifolds.normal_vector(M, p)
    Manifolds.Test.test_manifold(
        M,
        Dict(
            :Functions => [
                copy, embed, get_embedding, inner, is_default_metric, is_flat, is_point, is_vector,
                manifold_dimension, manifold_volume, norm, project, rand, representation_size,
                zero_vector,
            ],
            :Points => [p, q], :Vectors => [X, X_q], :SecondVector => Y,
            :EmbeddedPoints => [p + 0.5 * n],
            :EmbeddedVectors => [X + 0.5 * n],
            :InvalidPoints => [[0.0, 0.0, 0.0]],
            :InvalidVectors => [n],
            :Rng => Xoshiro(42),
            :TestRandScaling => true,
        ),
        # Expectations
        Dict(
            :atol => 1.0e-11,
            get_embedding => Euclidean(3),
            inner => inner(M, A, (0, 0), p0x, X_p0x, Y_p0x),
            is_default_metric => EuclideanMetric(),
            is_flat => false,
            manifold_dimension => 2,
            manifold_volume => 24 * π^2,
            norm => norm(X),
            (project, :Point) => p,
            (project, :Vector) => X,
            representation_size => (3,),
        ),
    )

    @testset "Volume" begin
        # the volume density depends only on the first parameter
        θs = range(-π, π; length = 33)[1:(end - 1)]
        densities = [sqrt(det_local_metric(M, A, (0.0, 0.0), [θ, 0.0])) for θ in θs]
        @test manifold_volume(M) ≈ (2 * π)^2 * sum(densities) / length(densities)
        @test manifold_volume(Manifolds.EmbeddedTorus(3.0f0, 1.0f0)) isa Float32
    end

    @testset "Projection of points without a unique closest point" begin
        # the z axis and the circle in the middle of the tube
        for q_e in ([0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [3.0, 0.0, 0.0])
            @test is_point(M, project(M, q_e))
        end
        @test norm(project(M, [0.0, 0.0, 1.5]) - [0.0, 0.0, 1.5]) ≈ hypot(3, 1.5) - 2
    end

    @testset "Random points and vectors" begin
        rng = Xoshiro(42)
        # the outer half of the surface has a larger area
        outer = count(p_r -> hypot(p_r[1], p_r[2]) > M.R, rand(rng, M, 10_000)) / 10_000
        @test outer ≈ 1 / 2 + M.r / (π * M.R) atol = 0.02
        # vectors of any length are tangent with the default tolerance
        for σ in (1.0e-3, 1.0, 1.0e3), _ in 1:100
            p_r = rand(rng, M)
            @test is_vector(M, p_r, rand(rng, M; vector_at = p_r, σ))
        end
        X_t = rand(rng, M; vector_at = p)
        @test !is_vector(M, p, X_t + 1.0e-6 * n)
        @test eltype(rand!(rng, Manifolds.EmbeddedTorus(3.0f0, 1.0f0), zeros(Float32, 3))) === Float32
    end

    @testset "Parameters stay in the domain of the chart" begin
        for i in ((3.0, -3.0), (-3.0, 3.0), (0.0, 0.0)), a in ([1.0, -1.0], [-1.0, 1.0], [3.0, -3.0])
            @test get_parameters(M, A, i, get_point(M, A, i, a)) ≈ a
        end
    end

    @testset "generic, default implementation" begin
        Z = similar(X)
        invoke(
            Manifolds.get_vector_induced_basis!,
            Tuple{AbstractManifold, Any, Any, Any, InducedBasis{ℝ, Manifolds.TangentSpaceType, <:AbstractAtlas}},
            M, Z, p, X_p0x, B
        )
        @test Z ≈ X
        invoke(
            Manifolds.get_coordinates_induced_basis!,
            Tuple{AbstractManifold, Any, Any, Any, InducedBasis{ℝ, Manifolds.TangentSpaceType, <:AbstractAtlas}},
            M, Z_p0x, p, X, B
        )
        @test Z_p0x ≈ X_p0x
    end

    @test norm(X) ≈ norm(M, A, (0.0, 0.0), p0x, X_p0x)

    @test Manifolds.aspect_ratio(M) == 3 / 2
    @test check_point(M, p) === nothing
    @test check_point(M, [0.0, 0.0, 0.0]) isa DomainError

    @test check_vector(M, p, X) === nothing
    @test check_vector(M, p, [1, 2, 3]) isa DomainError

    @test get_embedding(M) === Euclidean(3)
    @test Manifolds.inverse_chart_injectivity_radius(M, A, i_p0x) === π
    @test gaussian_curvature(M, p) ≈ 0.09227677052701619
    @test Manifolds.normal_vector(M, p) ≈
        [0.3179988464944819, -0.8179412488450798, 0.479425538604203]

    p_exp = Manifolds.solve_chart_parallel_transport_ode(
        M, [0.0, 0.0], X_p0x, A, i_p0x, [1.0, 2.0];
        final_time = 3.0,
    )
    pexp_3 = p_exp(3.0)
    @test isapprox(
        pexp_3[1], [2.701765894057119, 2.668437820810143, -1.8341712552932237];
        atol = 2.0e-5,
    )
    @test isapprox(
        pexp_3[2], [-0.41778834843865575, 2.935021992911625, 0.7673987137187901];
        atol = 2.0e-5,
    )
    @test isapprox(
        pexp_3[3], [7.661627684089519, 4.629037950515605, 3.7839234533367194];
        atol = 1.0e-4,
    )
    @test_throws DomainError p_exp(10.0)
    @test_throws DomainError p_exp(-1.0)
    @test p_exp([3.0]) == [pexp_3]

    p_exp = Manifolds.solve_chart_exp_ode(M, [0.0, 0.0], X_p0x, A, i_p0x; final_time = 3.0)
    pexp_3 = p_exp(3.0)
    @test isapprox(
        pexp_3[1], [2.701765894057119, 2.668437820810143, -1.8341712552932237], rtol = 1.0e-5
    )
    @test isapprox(
        pexp_3[2], [-0.41778834843865575, 2.935021992911625, 0.7673987137187901], rtol = 1.0e-5
    )
    @test_throws DomainError p_exp(10.0)
    @test_throws DomainError p_exp(-1.0)

    p_exp_switch = Manifolds.solve_chart_exp_ode(
        M, [0.0, 0.0], X_p0x, A, i_p0x;
        final_time = 3.0, check_chart_switch_kwargs = (; ϵ = 1.5),
    )
    p_exp_switch_3 = p_exp_switch(3.0)
    @test isapprox(
        p_exp_switch_3[1],
        [2.701765894057119, 2.668437820810143, -1.8341712552932237],
        rtol = 1.0e-5,
    )
    @test length(p_exp_switch.sols) > length(p_exp.sols)

    i_to = (-1.0, -0.3)
    @test transition_map_diff(M, A, i_p0x, [0.0, 0.0], X_p0x, i_to) ≈ X_p0x
    X_i_to = similar(X_p0x)
    @test transition_map_diff!(M, X_i_to, A, i_p0x, [0.0, 0.0], X_p0x, i_to) === X_i_to
    @test X_i_to ≈ X_p0x

    a2 = [-0.5, 0.3]
    sol_log = Manifolds.solve_chart_log_bvp(M, p0x, a2, A, (0, 0))
    @test sol_log(0.0)[1:2] ≈ p0x
    @test sol_log(1.0)[1:2] ≈ a2 atol = 1.0e-7
    # a test randomly failed here on Julia 1.6 once for no clear reason?
    # so I bumped tolerance considerably
    bvp_atol = VERSION < v"1.7" ? 2.0e-3 : 1.0e-15
    @test isapprox(
        norm(M, A, (0, 0), p0x, sol_log(0.0)[3:4]),
        Manifolds.estimate_distance_from_bvp(M, p0x, a2, A, (0, 0));
        atol = bvp_atol,
    )

    @test Manifolds.IntegratorTerminatorNearChartBoundary().check_chart_switch_kwargs ===
        NamedTuple()

    @testset "projection and extrinsic mean" begin
        @test project(M, p) ≈ p
        @test project(M, p + 0.3 * Manifolds.normal_vector(M, p)) ≈ p
        q = [Manifolds._torus_param(M, 0.6, -1.1)...]
        w = pweights([0.5, 0.5])
        m = mean(M, [p, q], w, ExtrinsicEstimation(EfficientEstimator()))
        @test is_point(M, m; atol = 1.0e-9)
        @test m ≈ [Manifolds._torus_param(M, 0.55, -1.15)...] atol = 0.01
        # static points
        ms = @inferred mean(
            M, [SVector{3}(p), SVector{3}(q)], w, ExtrinsicEstimation(EfficientEstimator())
        )
        @test ms isa SVector{3, Float64}
        @test ms ≈ m
    end
end
