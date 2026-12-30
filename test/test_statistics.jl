using StatsBase: AbstractWeights, pweights, SimpleCovariance
using Distributions, RecursiveArrayTools, StaticArrays
using Quaternions: Quaternion
using Manifolds, ManifoldsBase, Test, Random, LinearAlgebra
import ManifoldsBase:
    check_point,
    manifold_dimension,
    exp!,
    log!,
    inner,
    zero_vector!
using Manifolds: normal_tvector_distribution
import Manifolds:
    cov, mean, mean!, median, median!, var, mean_and_var, default_approximation_method

struct TestStatsSphere{N} <: AbstractManifold{ℝ} end
TestStatsSphere(N) = TestStatsSphere{N}()
manifold_dimension(::TestStatsSphere{N}) where {N} = manifold_dimension(Sphere(N))
function check_point(M::TestStatsSphere, p; kwargs...)
    if !isapprox(norm(p), 1.0; kwargs...)
        return DomainError(
            norm(p), "The point $(p) does not lie on the $(M) since its norm is not 1."
        )
    end
    return nothing
end
function exp!(::TestStatsSphere{N}, q, p, X; kwargs...) where {N}
    return exp!(Sphere(N), q, p, X; kwargs...)
end
function Manifolds.exp_fused!(::TestStatsSphere{N}, q, p, X, t::Number; kwargs...) where {N}
    return Manifolds.exp_fused!(Sphere(N), q, p, X, t; kwargs...)
end
function log!(::TestStatsSphere{N}, X, p, q; kwargs...) where {N}
    return log!(Sphere(N), X, p, q; kwargs...)
end
function inner(::TestStatsSphere{N}, p, X, Y; kwargs...) where {N}
    return inner(Sphere(N), p, X, Y; kwargs...)
end
function zero_vector!(::TestStatsSphere{N}, X, p; kwargs...) where {N}
    return zero_vector!(Sphere(N), X, p; kwargs...)
end

struct TestStatsEuclidean{N} <: AbstractManifold{ℝ} end
TestStatsEuclidean(N) = TestStatsEuclidean{N}()
manifold_dimension(::TestStatsEuclidean{N}) where {N} = manifold_dimension(Euclidean(N))
function exp!(::TestStatsEuclidean{N}, q, p, X; kwargs...) where {N}
    return exp!(Euclidean(N), q, p, X; kwargs...)
end
function Manifolds.exp_fused!(::TestStatsEuclidean{N}, q, p, X, t::Number; kwargs...) where {N}
    return Manifolds.exp_fused!(Euclidean(N), q, p, X, t; kwargs...)
end
function log!(::TestStatsEuclidean{N}, X, p, q; kwargs...) where {N}
    return log!(Euclidean(N), X, p, q; kwargs...)
end
function inner(::TestStatsEuclidean{N}, p, X, Y; kwargs...) where {N}
    return inner(Euclidean(N), p, X, Y; kwargs...)
end
function zero_vector!(::TestStatsEuclidean{N}, X, p; kwargs...) where {N}
    return zero_vector!(Euclidean(N), X, p; kwargs...)
end

struct TestStatsNotImplementedManifold <: AbstractDecoratorManifold{ℝ} end

function test_mean(M, x, yexp = nothing; kwargs...)
    @testset "mean unweighted" begin
        y = mean(M, x; kwargs...)
        @test is_point(M, y; atol = 10^-9)
        if yexp !== nothing
            @test isapprox(M, y, yexp; atol = 10^-7)
        end
        y2, _ = mean_and_var(M, x; kwargs...)
        @test isapprox(M, y2, y; atol = 10^-7)
        y3, _ = mean_and_std(M, x; kwargs...)
        @test isapprox(M, y3, y; atol = 10^-7)
    end

    @testset "mean weighted" begin
        n = length(x)
        w1 = pweights(ones(n) / n)
        w2 = pweights(ones(n))
        w3 = pweights(2 * ones(n))
        y = mean(M, x; kwargs...)
        for w in (w1, w2, w3)
            @test is_point(M, mean(M, x, w; kwargs...); atol = 10^-9)
            @test isapprox(M, mean(M, x, w; kwargs...), y)

            @test isapprox(M, mean_and_var(M, x, w; kwargs...)[1], y; atol = 10^-7)
            @test isapprox(M, mean_and_std(M, x, w; kwargs...)[1], y; atol = 10^-7)
        end
        @test_throws DimensionMismatch mean(M, x, pweights(ones(n + 1)); kwargs...)
        @test_throws DimensionMismatch mean!(
            M, y, x, pweights(ones(n + 1)), Manifolds.default_approximation_method(M, mean);
            kwargs...,
        )
    end
    return nothing
end

function test_median(
        M, x, yexp = nothing;
        method::Union{Nothing, AbstractApproximationMethod} = nothing, kwargs...,
    )
    @testset "median unweighted$(!isnothing(method) ? " ($method)" : "")" begin
        y = isnothing(method) ? median(M, x; kwargs...) : median(M, x, method; kwargs...)
        @test is_point(M, y; atol = 10^-9)
        if yexp !== nothing
            @test isapprox(M, y, yexp; atol = 5 * 10^-5)
        end
    end

    @testset "median weighted$(!isnothing(method) ? " ($method)" : "")" begin
        n = length(x)
        w1 = pweights(ones(n) / n)
        w2 = pweights(ones(n))
        w3 = pweights(2 * ones(n))
        y = isnothing(method) ? median(M, x; kwargs...) : median(M, x, method; kwargs...)
        for w in (w1, w2, w3)
            if isnothing(method)
                @test is_point(M, median(M, x, w; kwargs...); atol = 10^-9)
                @test isapprox(M, median(M, x, w; kwargs...), y; atol = 10^-4)
            else
                @test is_point(M, median(M, x, w, method; kwargs...); atol = 10^-9)
                @test isapprox(M, median(M, x, w, method; kwargs...), y; atol = 10^-4)
            end
        end
        if isnothing(method)
            @test_throws Exception median(M, x, pweights(ones(n + 1)); kwargs...)
        else
            @test_throws Exception median(M, x, pweights(ones(n + 1)), method; kwargs...)
            @test is_point(M, median(M, x, method; kwargs...); atol = 10^-9)
        end
    end
    return nothing
end

function test_var(M, x, vexp = nothing; kwargs...)
    n = length(x)
    @testset "var unweighted" begin
        v = var(M, x; kwargs...)
        if vexp !== nothing
            @test v ≈ vexp
        end
        @test v ≈ var(M, x; corrected = true, kwargs...)
        _, v2 = mean_and_var(M, x; kwargs...)
        @test v2 ≈ v
        m = mean(M, x; kwargs...)
        @test var(M, x, m; kwargs...) ≈ var(M, x; kwargs...)
        @test var(M, x; corrected = false, kwargs...) ≈
            var(M, x, m; corrected = false, kwargs...)
        @test var(M, x; corrected = false, kwargs...) ≈ var(M, x; kwargs...) * (n - 1) / n
        @test var(M, x, m; corrected = false, kwargs...) ≈
            var(M, x, m; kwargs...) * (n - 1) / n
    end

    @testset "var weighted" begin
        n = length(x)
        w1 = pweights(ones(n) / n)
        w2 = pweights(ones(n))
        w3 = pweights(2 * ones(n))

        v = var(M, x; corrected = false, kwargs...)
        for w in (w1, w2, w3)
            @test var(M, x, w; kwargs...) ≈ v
            @test var(M, x, w; corrected = false, kwargs...) ≈ v
            @test mean_and_var(M, x, w; kwargs...)[2] ≈ var(M, x, w; kwargs...)
            m = mean(M, x, w; kwargs...)
            @test var(M, x, w, m; kwargs...) ≈ var(M, x, w; kwargs...)
            @test var(M, x, w; corrected = true, kwargs...) ≈
                var(M, x, w, m; corrected = true, kwargs...)
            @test var(M, x, w; corrected = true, kwargs...) ≈
                var(M, x, w; kwargs...) * n / (n - 1)
            @test var(M, x, w, m; corrected = true, kwargs...) ≈
                var(M, x, w, m; kwargs...) * n / (n - 1)
        end
        @test_throws DimensionMismatch var(M, x, pweights(ones(n + 1)); kwargs...)
        @test_throws DimensionMismatch mean_and_var(
            M, x, pweights(ones(n + 1)), GeodesicInterpolation();
            kwargs...,
        )
    end
    return nothing
end

function test_std(M, x, sexp = nothing; kwargs...)
    n = length(x)
    @testset "std unweighted" begin
        s = std(M, x; kwargs...)
        if sexp !== nothing
            @test s ≈ sexp
        end
        @test s ≈ std(M, x; corrected = true, kwargs...)
        @test s ≈ √var(M, x; corrected = true, kwargs...)
        _, s2 = mean_and_std(M, x; kwargs...)
        @test s2 ≈ s
        m = mean(M, x; kwargs...)
        @test std(M, x, m; kwargs...) ≈ std(M, x; kwargs...)
        @test std(M, x; corrected = false, kwargs...) ≈
            std(M, x, m; corrected = false, kwargs...)
        @test std(M, x; corrected = false, kwargs...) ≈
            std(M, x; kwargs...) * sqrt((n - 1) / n)
        @test std(M, x, m; corrected = false, kwargs...) ≈
            std(M, x, m; kwargs...) * sqrt((n - 1) / n)
    end

    @testset "std weighted" begin
        n = length(x)
        w1 = pweights(ones(n) / n)
        w2 = pweights(ones(n))
        w3 = pweights(2 * ones(n))

        s = std(M, x; corrected = false, kwargs...)
        for w in (w1, w2, w3)
            @test std(M, x, w; kwargs...) ≈ s
            @test std(M, x, w; corrected = false, kwargs...) ≈ s
            @test mean_and_std(M, x, w; kwargs...)[2] ≈ std(M, x, w; kwargs...)
            m = mean(M, x, w; kwargs...)
            @test std(M, x, w, m; kwargs...) ≈ std(M, x, w; kwargs...)
            @test std(M, x, w; corrected = true, kwargs...) ≈
                std(M, x, w, m; corrected = true, kwargs...)
            @test std(M, x, w; corrected = true, kwargs...) ≈
                std(M, x, w; kwargs...) * sqrt(n / (n - 1))
            @test std(M, x, w, m; corrected = true, kwargs...) ≈
                std(M, x, w, m; kwargs...) * sqrt(n / (n - 1))
        end
        @test_throws DimensionMismatch std(M, x, pweights(ones(n + 1)); kwargs...)
    end
    return nothing
end

function test_moments(M, x)
    @testset "moments unweighted" begin
        m = mean(M, x)
        for i in 1:5
            @test moment(M, x, i) ≈ mean(distance.(Ref(M), Ref(m), x) .^ i)
            @test moment(M, x, i, m) ≈ moment(M, x, i)
        end
        @test moment(M, x, 2) ≈ var(M, x; corrected = false)
        @test skewness(M, x) ≈ moment(M, x, 3) / moment(M, x, 2)^(3 / 2)
        @test kurtosis(M, x) ≈ moment(M, x, 4) / moment(M, x, 2)^2 - 3

        @test moment(M, x, 2, m) ≈ var(M, x; corrected = false)
        @test skewness(M, x, m) ≈ moment(M, x, 3) / moment(M, x, 2)^(3 / 2)
        @test kurtosis(M, x, m) ≈ moment(M, x, 4) / moment(M, x, 2)^2 - 3
    end

    @testset "moments weighted" begin
        n = length(x)
        w1 = pweights(ones(n) / n)
        w2 = pweights(ones(n))
        w3 = pweights(2 * ones(n))

        for w in (w1, w2, w3)
            m = mean(M, x, w)
            for i in 1:5
                @test moment(M, x, i, w) ≈ mean(distance.(Ref(M), Ref(m), x) .^ i, w)
                @test moment(M, x, i, w, m) ≈ moment(M, x, i, w)
            end
            @test moment(M, x, 2, w) ≈ var(M, x, w; corrected = false)
            @test skewness(M, x, w) ≈ moment(M, x, 3, w) / moment(M, x, 2, w)^(3 / 2)
            @test kurtosis(M, x, w) ≈ moment(M, x, 4, w) / moment(M, x, 2, w)^2 - 3

            @test moment(M, x, 2, w, m) ≈ var(M, x, w; corrected = false)
            @test skewness(M, x, w, m) ≈ moment(M, x, 3, w) / moment(M, x, 2, w)^(3 / 2)
            @test kurtosis(M, x, w, m) ≈ moment(M, x, 4, w) / moment(M, x, 2, w)^2 - 3
        end
        @test_throws DimensionMismatch moment(M, x, 3, pweights(ones(n + 1)))
        @test_throws DimensionMismatch skewness(M, x, pweights(ones(n + 1)))
        @test_throws DimensionMismatch kurtosis(M, x, pweights(ones(n + 1)))
    end
    return nothing
end

struct TestStatsOverload1 <: AbstractManifold{ℝ} end
struct TestStatsMethod1 <: AbstractApproximationMethod end

function mean!(
        ::TestStatsOverload1,
        y,
        ::AbstractVector,
        ::AbstractWeights,
        ::GradientDescentEstimation,
    )
    return fill!(y, 3)
end
function mean(
        ::TestStatsOverload1, ::AbstractVector, ::AbstractWeights, ::GradientDescentEstimation
    )
    return fill(3, 1)
end
function mean!(::TestStatsOverload1, y, ::AbstractVector, ::AbstractWeights, ::TestStatsMethod1)
    return fill!(y, 5)
end
function default_approximation_method(::TestStatsOverload1, ::typeof(mean), ::Type{<:Number})
    return TestStatsMethod1()
end

function median(
        ::TestStatsOverload1,
        ::AbstractVector,
        ::AbstractWeights,
        ::CyclicProximalPointEstimation,
    )
    return fill(3, 1)
end
function median!(
        ::TestStatsOverload1,
        y,
        ::AbstractVector,
        ::AbstractWeights,
        ::CyclicProximalPointEstimation,
    )
    return fill!(y, 3)
end

function var(::TestStatsOverload1, ::AbstractVector, ::AbstractWeights, m; corrected = false)
    return 4 + 5 * corrected
end
function mean_and_var(
        ::TestStatsOverload1, ::AbstractVector, ::AbstractWeights;
        corrected = false, kwargs...,
    )
    return [4.0], 4 + 5 * corrected
end
function mean_and_var(
        ::TestStatsOverload1, ::AbstractVector, ::AbstractWeights, ::TestStatsMethod1;
        corrected = false, kwargs...,
    )
    return [5.0], 9 + 7 * corrected
end

@testset "Statistics" begin
    @testset "defaults and overloads" begin
        w = pweights([2.0])
        x = [[0.0]]
        @testset "mean" begin
            M = TestStatsOverload1()
            y = similar(x[1])
            @test mean(M, x) == [3.0]
            @test mean!(M, y, x) == [3.0]
            @test mean(M, x, w) == [3.0]
            @test mean(M, x, w, GradientDescentEstimation()) == [3.0]
            @test mean!(M, y, x, w, GradientDescentEstimation()) == [3.0]
            @test mean(M, x, GradientDescentEstimation()) == [3.0]
            @test mean!(M, y, x, GradientDescentEstimation()) == [3.0]
            @test mean!(M, fill(0.0), [0.0]) == mean(M, [0.0]) == fill(5.0)
        end

        @testset "median" begin
            M = TestStatsOverload1()
            @test median(M, x) == [3.0]
            @test median(M, x, w) == [3.0]
            @test median(M, x, w, CyclicProximalPointEstimation()) == [3.0]
            @test median(M, x, CyclicProximalPointEstimation()) == [3.0]
        end

        @testset "var" begin
            M = TestStatsOverload1()
            @test mean_and_var(M, x) == ([3.0], 9)
            @test mean_and_var(M, x, w) == ([4.0], 4)
            @test mean_and_std(M, x) == ([3.0], 3.0)
            @test mean_and_std(M, x, w) == ([4.0], 2.0)
            @test var(M, x) == 9
            @test var(M, x, 2) == 9
            @test var(M, x, w) == 4
            @test var(M, x, w, 2) == 4
            @test std(M, x) == 3.0
            @test std(M, x, 2) == 3.0
            @test std(M, x, w) == 2.0
            @test std(M, x, w, 2) == 2.0

            @test Manifolds.default_approximation_method(M, mean_and_std) ==
                Manifolds.default_approximation_method(M, mean)
            @test mean_and_var(M, x, TestStatsMethod1()) == ([5.0], 16)
            @test mean_and_var(M, x, w, TestStatsMethod1()) == ([5.0], 9)
            @test mean_and_std(M, x, TestStatsMethod1()) == ([5.0], 4.0)
            @test mean_and_std(M, x, w, TestStatsMethod1()) == ([5.0], 3.0)
        end
    end

    @testset "TestStatsSphere" begin
        M = TestStatsSphere(2)

        @testset "consistency" begin
            p = [0.0, 0.0, 1.0]
            n = 3
            x = [
                exp(M, p, π / 6 * [cos(α), sin(α), 0.0]) for
                    α in range(0, 2 * π - 2 * π / n, length = n)
            ]
            test_mean(M, x)
            @testset "geodesic interpolation with a shuffled order" begin
                wz = pweights([1.0, 0.0, 1.0])
                ym = shortest_geodesic(M, x[1], x[3], 0.5)
                for seed in 1:10
                    y = mean(
                        M, x, wz, GeodesicInterpolation();
                        shuffle_rng = MersenneTwister(seed),
                    )
                    @test isapprox(M, y, ym; atol = 10^-7)
                    y2, _ = mean_and_var(
                        M, x, wz, GeodesicInterpolation();
                        shuffle_rng = MersenneTwister(seed),
                    )
                    @test isapprox(M, y2, ym; atol = 10^-7)
                end
            end
            test_median(M, x; atol = 1.0e-12)
            test_median(M, x; method = CyclicProximalPointEstimation(), atol = 1.0e-12)
            test_median(M, x; method = WeiszfeldEstimation())
            test_median(M, [[0.0, 0.0, 1.0]]; method = WeiszfeldEstimation())
            method = CyclicProximalPointEstimation()
            w = pweights(ones(n))
            @test median(M, x; stop_iter = 1) == median(M, x, method; stop_iter = 1)
            @test median(M, x, w; stop_iter = 1) == median(M, x, w, method; stop_iter = 1)
            test_var(M, x)
            test_std(M, x)
            test_moments(M, x)
        end

        @testset "zero variance" begin
            x = fill([0.0, 0.0, 1.0], 5)
            test_mean(M, x, [0.0, 0.0, 1.0])
            test_median(M, x, [0.0, 0.0, 1.0]; atol = 10^-12)
            test_var(M, x, 0.0)
            test_std(M, x, 0.0)
        end

        @testset "three points" begin
            x = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0] / √2, [0.0, 1.0, 0.0]]
            θ = π / 4
            @test isapprox(M, mean(M, x), geodesic(M, x[1], x[3], θ))
            test_mean(M, x, [1.0, 1.0, 0.0] / √2)
            test_median(M, x, [1.0, 1.0, 0.0] / √2; atol = 10^-12)
            test_var(M, x, θ^2)
            test_std(M, x, θ)
            test_moments(M, x)
        end
    end

    @testset "TestStatsEuclidean{N}" begin
        @testset "N=1" begin
            M = TestStatsEuclidean(1)

            rng = MersenneTwister(42)
            x = [randn(rng, 1) for _ in 1:10]
            vx = vcat(x...)

            test_mean(M, x, mean(x))
            test_median(M, x; atol = 10^-12)
            test_var(M, x, var(vx))
            test_std(M, x, std(vx))
            test_moments(M, x)

            w = pweights(rand(rng, 10))
            @test mean(M, x, w) ≈ [mean(vx, w)]
            @test var(M, x, w) ≈ var(vx, w)
            @test std(M, x, w) ≈ std(vx, w)
        end

        @testset "N=5" begin
            M = TestStatsEuclidean(5)

            rng = MersenneTwister(42)
            x = [randn(rng, 5) for _ in 1:10]
            test_mean(M, x, mean(x))
            test_var(M, x, sum(var(x)))
            test_std(M, x, sqrt(sum(std(x) .^ 2)))
            test_moments(M, x)

            w = pweights(rand(rng, 10))
            ax = hcat(x...)
            @test mean(M, x, w) ≈ mean(ax, w; dims = 2)
            @test var(M, x, w) ≈ sum(var(ax, w, 2))
            @test std(M, x, w) ≈ sqrt(sum(std(ax, w, 2) .^ 2))
        end
    end

    @testset "Euclidean statistics" begin
        @testset "N=1" begin
            M = Euclidean()
            @testset "scalar" begin
                x = [1.0, 2.0, 3.0, 4.0]
                w = pweights(ones(length(x)) / length(x))
                @test mean(M, x) ≈ mean(x)
                @test mean(Euclidean(; parameter = :field), x) ≈ mean(x)
                @test mean(M, x, w) ≈ mean(x, w)
                @test median(M, x; rng = MersenneTwister(1212), atol = 10^-12) ≈ median(x)
                @test median(M, x, w; rng = MersenneTwister(1212), atol = 10^-12) ≈ median(x, w)
                @test var(M, x) ≈ var(x)
                @test var(M, x, w) ≈ var(x, w)
                @test std(M, x) ≈ std(x)
                @test std(M, x, w) ≈ std(x, w)

                test_mean(M, x)
                test_median(M, x; atol = 10^-12)
                test_var(M, x)
                test_std(M, x)
                test_moments(M, x)
            end

            @testset "vector" begin
                x = [fill(1.0), fill(2.0), fill(3.0), fill(4.0)]
                vx = vcat(x...)
                w = pweights(ones(length(x)) / length(x))
                @test mean(M, x) ≈ mean(x)
                @test mean(M, x, w) ≈ [mean(vx, w)]
                @test var(M, x) ≈ var(vx)
                @test var(M, x, w) ≈ var(vx, w)
                @test std(M, x) ≈ std(vx)
                @test std(M, x, w) ≈ std(vx, w)

                test_mean(M, x)
                test_median(M, x; atol = 10^-12)
                test_var(M, x)
                test_std(M, x)
                test_moments(M, x)
                y = copy(x[1])
                mean!(M, y, x)
                @test y == mean(x)
            end
        end
    end

    @testset "Forwarding" begin
        M = CenteredMatrices(3, 2)
        p1 = [1.0 2; 4 5; -5 -7]
        p2 = [3.0 1; 2 5; -5 -6]
        @test mean(M, [p1, p2]) == mean([p1, p2])
        @test mean(M, [p1, p2]; atol = 1.0e-10) == mean([p1, p2])

        for mf in [mean, median, cov, var, mean_and_std, mean_and_var]
            @test ManifoldsBase.get_forwarding_type_embedding(
                ManifoldsBase.EmbeddedSubmanifoldType{ManifoldsBase.DirectEmbedding}(), M, mf
            ) === ManifoldsBase.EmbeddedForwardingType(ManifoldsBase.DirectEmbedding())

            @test ManifoldsBase.get_forwarding_type_embedding(
                ManifoldsBase.EmbeddedSubmanifoldType{ManifoldsBase.IndirectEmbedding}(), M, mf
            ) === ManifoldsBase.EmbeddedForwardingType(ManifoldsBase.IndirectEmbedding())
        end
    end

    @testset "GeodesicInterpolation" begin
        @testset "mean" begin
            rng = MersenneTwister(1212)
            @testset "exact for Euclidean" begin
                M = Euclidean(2, 2)
                x = [randn(rng, 2, 2) for _ in 1:10]
                w = pweights([rand(rng) for _ in 1:10])
                @test mean(M, x, GeodesicInterpolation()) ≈ mean(x)
                @test mean(M, x, w, GeodesicInterpolation()) ≈
                    mean(M, x, w, GradientDescentEstimation())
            end

            @testset "three points" begin
                S = Sphere(2)
                x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0] / √2]
                @test mean(S, [x[1], x[1]], GeodesicInterpolation()) ≈ x[1]
                @test mean(S, x[1:2], GeodesicInterpolation()) ≈ x[3]
                @test mean(S, x[1:2], pweights([1, 0]), GeodesicInterpolation()) ≈ x[1]
                @test mean(S, x[1:2], pweights([0, 1]), GeodesicInterpolation()) ≈ x[2]
                @test mean(S, x[1:2], pweights([1, 2]), GeodesicInterpolation()) ≈
                    shortest_geodesic(S, x[1], x[2], 2 / 3)
                m = mean(S, x, pweights([1, 2, 3]), GeodesicInterpolation())
                @test m ≈ shortest_geodesic(
                    S, shortest_geodesic(S, x[1], x[2], 2 / 3), x[3], 1 / 2
                )
            end

            @testset "Zero weights" begin
                M = Sphere(2)
                a = sqrt(2)
                pV = [[0.0, 0.0, 1.0], [1 / a, 1 / a, 0], [-1 / a, 1 / a, 0.0]]
                for method in [GeodesicInterpolation(), GradientDescentEstimation()]
                    @testset "with $method" begin
                        m1 = mean(M, pV, [0.0, 0.5, 0.5], method)
                        g1 = shortest_geodesic(M, pV[2], pV[3], 0.5)
                        @test isapprox(M, m1, g1; atol = 1.0e-7)
                        m2 = mean(M, pV, [0.5, 0.0, 0.5], method)
                        @test isapprox(M, m2, shortest_geodesic(M, pV[1], pV[3], 0.5))
                        m3 = mean(M, pV, [0.5, 0.0, 0.0], method)
                        @test isapprox(M, m3, pV[1])
                        m4 = mean(M, pV, [0.0, 1.0, 0.0], method)
                        @test isapprox(M, m4, pV[2])
                        m5 = mean(M, pV, [0.0, 0.0, 1.0], method)
                        @test isapprox(M, m5, pV[3])
                    end
                end
            end

            @testset "resumable" begin
                S = Sphere(2)
                x = [normalize(randn(rng, 3)) for _ in 1:10]
                w = pweights([rand(rng) for _ in 1:10])
                ypart = mean(S, x[1:5], pweights(w[1:5]), GeodesicInterpolation())
                yfull = mean(S, x, w, GeodesicInterpolation())
                x2 = [[ypart]; x[6:end]]
                w2 = pweights([sum(w[1:5]); w[6:end]])
                @test mean(S, x2, w2, GeodesicInterpolation()) ≈ yfull
            end
        end

        @testset "welford" begin
            rng = MersenneTwister(56)

            @testset "exact for Euclidean" begin
                M = TestStatsEuclidean(4)
                x = [randn(rng, 4) for _ in 1:10]
                w = pweights([rand(rng) for _ in 1:10])
                m1, v1 = mean_and_var(M, x, GeodesicInterpolation())
                @test m1 ≈ mean(x)
                @test v1 ≈ sum(var(x))
                m2, v2 = mean_and_var(M, x, w, GeodesicInterpolation())
                @test m2 ≈ mean(M, x, w, GradientDescentEstimation())
                @test v2 ≈ var(M, x, w)
            end

            @testset "three points" begin
                S = Sphere(2)
                x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0] / √2]
                m1, v1 = mean_and_var(S, [x[1], x[1]], GeodesicInterpolation())
                @test m1 ≈ x[1]
                @test v1 ≈ 0 atol = 1.0e-6
                m2, v2 = mean_and_var(S, x[1:2], GeodesicInterpolation())
                @test m2 ≈ x[3]
                @test v2 ≈ (π / 4)^2 * 2 / (2 - 1)
                m3, v3 = mean_and_var(S, x[1:2], pweights([1, 0]), GeodesicInterpolation())
                @test m3 ≈ x[1]
                @test v3 ≈ 0 atol = 1.0e-6
                m4, v4 = mean_and_var(S, x[1:2], pweights([0, 1]), GeodesicInterpolation())
                @test m4 ≈ x[2]
                @test v4 ≈ 0 atol = 1.0e-6
                m5, v5 = mean_and_var(S, x, pweights([1, 2, 3]), GeodesicInterpolation())
                @test m5 ≈ shortest_geodesic(
                    S, shortest_geodesic(S, x[1], x[2], 2 / 3), x[3], 1 / 2
                )
                @test v5 ≈ var(S, x, pweights([1, 2, 3]), m5)
                m6, v6 = mean_and_var(S, x, pweights([0, 0, 1]), GeodesicInterpolation())
                @test m6 ≈ x[3]
                @test v6 ≈ 0 atol = 1.0e-6
            end

            @testset "within radius" begin
                rng = MersenneTwister(47)
                @test repr(GeodesicInterpolationWithinRadius(Inf)) ==
                    "GeodesicInterpolationWithinRadius(Inf)"
                @test_throws DomainError GeodesicInterpolationWithinRadius(-0.1)
                S = Sphere(2)
                x = [[1.0, 0, 0], [0, 1.0, 0]]
                m = mean(S, x, GeodesicInterpolation())
                mg = mean(S, x, GradientDescentEstimation(); p0 = m)
                vg = var(S, x, mg)

                @test mean(S, x, GeodesicInterpolationWithinRadius(Inf)) == m
                @test mean(S, x, GeodesicInterpolationWithinRadius(π)) == m
                @test mean(S, x, GeodesicInterpolationWithinRadius(π / 8)) != m
                @test mean(S, x, GeodesicInterpolationWithinRadius(π / 8)) == mg

                m, v = mean_and_var(S, x, GeodesicInterpolation())
                @test mean_and_var(S, x, GeodesicInterpolationWithinRadius(Inf)) == (m, v)
                @test mean_and_var(S, x, GeodesicInterpolationWithinRadius(π)) == (m, v)
                @test mean_and_var(S, x, GeodesicInterpolationWithinRadius(π / 8)) != (m, v)
                @test mean_and_var(S, x, GeodesicInterpolationWithinRadius(π / 8)) ==
                    (mg, vg)
                # Just below π, i.e. we check whether we recompute but we do not.
                @test mean_and_var(S, x, GeodesicInterpolationWithinRadius(9 * π / 10)) ==
                    (m, v)
            end
        end

        @testset "SymmetricPositiveDefinite default" begin
            rng = MersenneTwister(36)
            P1 = SymmetricPositiveDefinite(3)
            P2 = MetricManifold(P1, AffineInvariantMetric())
            @testset "$P" for P in [P1, P2]
                p0 = collect(exp(Symmetric(randn(rng, 3, 3) * 0.1)))
                x = [exp(P, p0, Symmetric(randn(rng, 3, 3) * 0.1)) for _ in 1:10]
                w = pweights([rand(rng) for _ in 1:length(x)])
                m = mean(P, x, w)
                mg = mean(P, x, w, GeodesicInterpolation())
                mf = mean(P, x, w, GradientDescentEstimation())
                @test m == mg
                @test m != mf
            end
            @test default_approximation_method(P2, cov) === GradientDescentEstimation()
        end

        @testset "Sphere default" begin
            rng = MersenneTwister(47)
            S = Sphere(2)
            x = [normalize(randn(rng, 3)) for _ in 1:10]
            x = [x; -x]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(S, x, w)
            mg = mean(S, x, w, GeodesicInterpolation())
            mf = mean(S, x, w, GradientDescentEstimation(); p0 = mg)
            @test m != mg
            @test m == mf

            μ = randn(rng, 3) .* 10
            x = [normalize(randn(rng, 3) .+ μ) for _ in 1:10]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(S, x, w)
            mg = mean(S, x, w, GeodesicInterpolation())
            @test m == mg
            @test mean(S, x, w; shuffle_rng = MersenneTwister(42)) ==
                mean(S, x, w, GeodesicInterpolation(); shuffle_rng = MersenneTwister(42))
            @test mean(S, x; shuffle_rng = MersenneTwister(42)) !=
                mean(S, x, GeodesicInterpolation())
        end

        @testset "Sphere skewness and kurtosis" begin
            S = Sphere(2)
            x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.8, 0.0]]
            w = pweights([1.0, 2.0, 1.0, 0.5])
            @test skewness(S, x) ≈ skewness(S, x, mean(S, x))
            @test kurtosis(S, x) ≈ kurtosis(S, x, mean(S, x))
            @test skewness(S, x, w) ≈ skewness(S, x, w, mean(S, x, w))
            @test kurtosis(S, x, w) ≈ kurtosis(S, x, w, mean(S, x, w))
        end

        @testset "ProjectiveSpace default" begin
            rng = MersenneTwister(47)
            M = ProjectiveSpace(2)
            x = [normalize(randn(rng, 3)) for _ in 1:10]
            x = [x; -x]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(M, x, w)
            mg = mean(M, x, w, GeodesicInterpolation())
            mf = mean(M, x, w, GradientDescentEstimation(); p0 = mg)
            @test !isapprox(M, m, mg)
            @test isapprox(M, m, mf)

            μ = randn(rng, 3) .* 10
            x = [normalize(randn(rng, 3) .+ μ) for _ in 1:10]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(M, x, w)
            mg = mean(M, x, w, GeodesicInterpolation())
            @test m == mg
        end

        @testset "Rotations default" begin
            rng = MersenneTwister(47)
            R = Manifolds.Rotations(3)
            p0 = collect(Diagonal(ones(3)))
            X1 = hat(R, p0, [1.0, 0.0, 0.0])
            X2 = hat(R, p0, [0.0, 1.0, 0.0])
            x = [geodesic(R, p0, X1, π / 2 * (1:4)); geodesic(R, p0, X2, π / 2 * (1:4))]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(R, x, w)
            mg = mean(R, x, w, GeodesicInterpolationWithinRadius(π / (2 * √2)))
            mf = mean(R, x, w, GradientDescentEstimation(); p0 = mg)
            @test m == mg
            @test m != mf

            μ = project(R, randn(rng, 3, 3))
            d = normal_tvector_distribution(R, μ, 0.1)
            x = [exp(R, μ, rand(rng, d)) for _ in 1:10]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(R, x, w)
            mg = mean(R, x, w, GeodesicInterpolationWithinRadius(π / (2 * √2)))
            @test m == mg
        end

        @testset "Grassmann default" begin
            rng = MersenneTwister(47)
            G = Manifolds.Grassmann(3, 2)
            p0 = [1.0 0.0; 0.0 1.0; 0.0 0.0]
            x = [exp(G, p0, project(G, p0, randn(rng, 3, 2) * 10)) for _ in 1:10]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(G, x, w)
            mg = mean(G, x, w, GeodesicInterpolation())
            mf = mean(G, x, w, GradientDescentEstimation(); p0 = mg)
            @test m != mg
            @test m == mf

            x = [exp(G, p0, project(G, p0, randn(rng, 3, 2) * 0.01)) for _ in 1:10]
            w = pweights([rand(rng) for _ in 1:length(x)])
            m = mean(G, x, w)
            mg = mean(G, x, w, GeodesicInterpolation())
            @test m == mg
        end
    end

    @testset "Extrinsic mean" begin
        rng = MersenneTwister(47)
        S = Sphere(2)
        x = [normalize(randn(rng, 3)) for _ in 1:10]
        w = pweights([rand(rng) for _ in 1:length(x)])
        m = normalize(mean(reduce(hcat, x), w; dims = 2)[:, 1])
        mg = mean(S, x, w, ExtrinsicEstimation(EfficientEstimator()))
        @test isapprox(S, m, mg)
    end

    @testset "Closed-form extrinsic means" begin
        rng = MersenneTwister(47)
        e = ExtrinsicEstimation(EfficientEstimator())
        w = pweights([0.1, 0.4, 0.2, 0.3])
        B = [2.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 1.5]

        # points close to each other
        function close_points(M, p)
            return [retract(M, p, 0.05 * rand(rng, M; vector_at = p)) for _ in w]
        end
        # weighted sum of squared distances to `q`
        cost(M, x, q) = sum(w[i] * distance(M, x[i], q)^2 for i in eachindex(w))

        @testset "$M" for M in [
                Sphere(2), Sphere(2; parameter = :field), Sphere(1, ℂ), ArraySphere(2, 2),
                KendallsPreShapeSpace(2, 3), SphereSymmetricMatrices(2),
                ProjectiveSpace(2), ProjectiveSpace(2, ℂ), ProjectiveSpace(1, ℍ),
                ArrayProjectiveSpace(2, 2),
                Grassmann(4, 2), Grassmann(3, 2, ℂ), GeneralizedGrassmann(3, 2, B),
                Rotations(3), UnitaryMatrices(2), Stiefel(3, 2), Hyperrectangle([-9.0, -9.0], [9.0, 9.0]),
                Flag(4, 1, 3), KendallsShapeSpace(1, 4), KendallsShapeSpace(2, 4),
                Euclidean(3), Torus(2), Oblique(3, 2), PowerManifold(Sphere(2), 2),
                PowerManifold(Grassmann(3, 1), NestedPowerRepresentation(), 2),
                ProductManifold(Sphere(2), ProjectiveSpace(2)),
            ]
            p = rand(rng, M)
            x = close_points(M, p)
            q = mean(M, x, w, e)
            @test is_point(M, q; atol = 1.0e-9)
            @test typeof(q) === typeof(first(x))
            # weights do not have to be normalized
            @test isapprox(M, q, mean(M, x, pweights(5 .* w), e); atol = 1.0e-7)
            q2 = allocate(p)
            @test mean!(M, q2, x, w, e) === q2
            @test isapprox(M, q, q2; atol = 1.0e-7)
            @test isapprox(M, mean(M, x, e), mean(M, x, pweights(ones(4)), e); atol = 1.0e-7)
            # the result is close to the minimizer
            M isa Flag || @test cost(M, x, q) < 1.01 * cost(M, x, mean(M, x, w, GeodesicInterpolation()))
            @test_throws DimensionMismatch mean(M, x, pweights(w[1:2]), e)
        end

        @testset "Independence of representatives" begin
            for (M, act) in [
                    ProjectiveSpace(2) => (p, i) -> (-1)^i * p,
                    ProjectiveSpace(2, ℂ) => (p, i) -> p * cis(i),
                    ProjectiveSpace(1, ℍ) => (p, i) -> p * sign(Quaternion(1.0, i, 2, 3)),
                    Grassmann(4, 2) => (p, i) -> p * [cos(i) -sin(i); sin(i) cos(i)],
                    GeneralizedGrassmann(3, 2, B) => (p, i) -> p * [cos(i) sin(i); sin(i) -cos(i)],
                    Flag(4, 1, 3) => (p, i) -> p * [(-1)^i 0 0; 0 cos(i) sin(i); 0 sin(i) -cos(i)],
                    KendallsShapeSpace(2, 4) => (p, i) -> [cos(i) -sin(i); sin(i) cos(i)] * p,
                ]
                x = close_points(M, rand(rng, M))
                q = mean(M, x, w, e)
                r = mean(M, [act(p, i) for (i, p) in enumerate(x)], w, e)
                if M isa Flag
                    @test q[:, 1] * q[:, 1]' ≈ r[:, 1] * r[:, 1]'
                    @test q * q' ≈ r * r'
                else
                    @test isapprox(M, q, r; atol = 1.0e-7)
                end
            end
            for k in 1:2
                M = Spectrahedron(4, k)
                p = rand(rng, M)
                x = [project(M, p + 0.05 * randn(rng, 4, k)) for _ in w]
                q = mean(M, x, w, e)
                @test is_point(M, q)
                R = k == 1 ? [-1.0;;] : [0.0 1.0; -1.0 0.0]
                r = mean(M, [isodd(i) ? x[i] : x[i] * R for i in eachindex(x)], w, e)
                @test q * q' ≈ r * r'
                A = sum(w .* [p * p' for p in x])
                @test norm(q * q' - A) < 0.1
                @test mean(M, [p, p * R], pweights([0.5, 0.5]), e) |> (q -> q * q') ≈ p * p'
            end
        end

        @testset "Static arrays" begin
            for (M, P) in [
                    Sphere(2) => SVector{3, Float64}, Rotations(3) => SMatrix{3, 3, Float64, 9},
                    ProjectiveSpace(2) => SVector{3, Float64},
                    Grassmann(4, 2) => SMatrix{4, 2, Float64, 8},
                    Flag(4, 1, 3) => SMatrix{4, 3, Float64, 12},
                    KendallsPreShapeSpace(2, 3) => SMatrix{2, 3, Float64, 6},
                    SphereSymmetricMatrices(2) => SMatrix{2, 2, Float64, 4},
                    KendallsShapeSpace(2, 4) => SMatrix{2, 4, Float64, 8},
                    Hyperrectangle([-9.0, -9.0], [9.0, 9.0]) => SVector{2, Float64},
                    Euclidean(3) => SVector{3, Float64}, Torus(2) => SVector{2, Float64},
                    PowerManifold(Sphere(2), 2) => SMatrix{3, 2, Float64, 6},
                ]
                x = close_points(M, rand(rng, M))
                q = @inferred mean(M, map(P, x), w, e)
                @test q isa P
                @test isapprox(M, q, mean(M, x, w, e); atol = 1.0e-7)
            end
            x = [normalize(SVector(1.0, 0.1i, 0.2)) for i in 1:4]
            static_mean(x, w, e) = mean(Sphere(2), x, w, e)
            static_mean(x, w, e)
            if VERSION >= v"1.13"
                @test (@allocated static_mean(x, w, e)) == 0
            else
                @test (@allocated static_mean(x, w, e)) <= 32
            end

            N = PowerManifold(Sphere(2), NestedPowerRepresentation(), 2)
            R = PowerManifold(Sphere(2), NestedReplacingPowerRepresentation(), 2)
            y = [[p, -p] for p in x]
            q = mean(Sphere(2), x, w, e)
            for M in (N, R)
                @test mean(M, y, w, e) isa Vector{SVector{3, Float64}}
                @test mean(M, y, w, e) ≈ [q, -q]
            end
            @test mean!(R, similar(y[1]), y, w, e) ≈ [q, -q]
            M = ProductManifold(Sphere(2), Circle())
            r = mean(M, [ArrayPartition(p, 0.5) for p in x], w, e)
            @test r isa ArrayPartition{Float64, Tuple{SVector{3, Float64}, Float64}}
            @test r.x[1] ≈ q
            @test r.x[2] ≈ 0.5
        end

        @testset "Views" begin
            A = [1.0 0.0; 0.0 1.0; 0.0 0.0]
            for M in (Sphere(2), ProjectiveSpace(2))
                q = mean(M, eachcol(A), pweights([0.3, 0.7]), e)
                @test q isa Vector{Float64}
                @test isapprox(M, q, mean(M, [A[:, 1], A[:, 2]], pweights([0.3, 0.7]), e))
            end
        end

        @testset "Numbers and circles" begin
            @test mean(Circle(), [3.0, -3.0], pweights([0.5, 0.5]), e) ≈ π
            @test mean(Circle(), [0.1, 0.4], pweights([1.0, 2.0]), e) == mean(Circle(), [0.1, 0.4], [1.0, 2.0])
            @test mean!(Circle(), fill(0.0), [0.1, 0.3], pweights([0.5, 0.5]), e) ≈ fill(0.2)
            @test mean(Circle(ℂ), [cis(0.1), cis(0.3)], pweights([0.5, 0.5]), e) ≈ cis(0.2)
            @test_throws DimensionMismatch mean(Circle(), [0.1, 0.4], [1.0])

            g = GeodesicInterpolation()
            @test (@inferred mean(Circle(), [3.0, -3.0, 0.0], pweights([0.25, 0.75, 0.0]), g)) ≈ -3 - (2π - 6) / 4
            @test mean(Circle(ℂ), cis.([3.0, -3.0]), pweights([0.25, 0.75]), g) ≈ cis(-3 - (2π - 6) / 4)
            @test mean(Circle(), [0.1, 0.4, 0.7], g) ≈ 0.4
            @test mean(Circle(), [0.1, 0.4, 0.7], g; shuffle_rng = MersenneTwister(1)) ≈ 0.4
            @test_throws DimensionMismatch mean(Circle(), [0.1, 0.4], pweights([1.0]), g)
        end

        @testset "Quaternions" begin
            a, b = sign(Quaternion(1.0, 0.1, 0.0, 0.2)), sign(Quaternion(1.0, 0.0, 0.3, 0.1))
            c = sign(a + b)
            for M in (UnitaryMatrices(1, ℍ), Stiefel(1, 1, ℍ))
                @test only(mean(M, [SMatrix{1, 1}(a), SMatrix{1, 1}(b)], pweights([0.5, 0.5]), e)) ≈ c
                @test only(mean(M, [fill(a, 1, 1), fill(b, 1, 1)], pweights([0.5, 0.5]), e)) ≈ c
            end
            @test mean(UnitaryMatrices(1, ℍ), [a, b], pweights([0.5, 0.5]), e) ≈ c
            p = normalize([a, 2 * b])
            q = mean(Grassmann(2, 1, ℍ), [reshape(p, 2, 1), reshape(p * a, 2, 1)], pweights([0.3, 0.7]), e)
            @test q * q' ≈ p * p'
            x = [reshape([a 0; 0 b], 2, 2) for _ in 1:2]
            @test_throws ArgumentError mean(Grassmann(2, 2, ℍ), x, pweights([0.5, 0.5]), e)
        end

        @testset "Unsupported quotients" begin
            for M in (EssentialManifold(), KendallsShapeSpace(3, 4))
                x = [rand(rng, M) for _ in w]
                @test_throws ArgumentError mean(M, x, w, e)
            end
            r = SMatrix{3, 3}(1.0I)
            @test_throws ArgumentError mean(EssentialManifold(), [[r, r], [r, r]], pweights([0.5, 0.5]), e)
        end
    end

    @testset "Types of results for static points" begin
        points = [normalize(SVector(1.0, 0.1i, 0.2)) for i in 1:3]
        far_points = [SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0), SVector(-0.8, 0.0, 0.6)]
        w = pweights([0.3, 0.3, 0.4])
        N = PowerManifold(Sphere(2), NestedPowerRepresentation(), 2)
        P = ProductManifold(Sphere(2), Euclidean(3))
        function test_equal(M, a, b)
            @test isapprox(M, a, b; atol = 1.0e-7)
            return nothing
        end
        for (M, f) in (
                    Sphere(2) => identity, N => (p -> [p, -p]), P => (p -> ArrayPartition(p, 2 * p)),
                ), y in (points, far_points)
            x = map(f, y)
            T = eltype(x)
            for m in (
                    GradientDescentEstimation(), GeodesicInterpolation(),
                    GeodesicInterpolationWithinRadius(0.5), CyclicProximalPointEstimation(),
                )
                kw = m isa CyclicProximalPointEstimation ? (; stop_iter = 10) : (;)
                q = mean(M, x, w, m; kw...)
                @test q isa T
                @test mean(M, x, m; kw...) isa T
                r, v = mean_and_var(M, x, w, m; kw...)
                @test r isa T
                test_equal(M, q, r)
                # the same as for mutable points
                M isa ProductManifold && continue
                xm = M === N ? map(p -> map(Vector, p), x) : map(Vector, x)
                rm, vm = mean_and_var(M, xm, w, m; kw...)
                test_equal(M, q, rm)
                @test v ≈ vm
            end
            @test mean_and_var(M, x)[1] isa T
            @test mean_and_std(M, x, w)[1] isa T
            @test median(M, x, WeiszfeldEstimation()) isa T
            @test median(M, x, w, CyclicProximalPointEstimation(); stop_iter = 10) isa T
        end
        @inferred mean(Sphere(2), points, w, GeodesicInterpolation())
        # results for views are not converted
        A = reduce(hcat, points)
        @test mean(Sphere(2), eachcol(Matrix(A))) isa Vector{Float64}
    end

    @testset "Nested power manifolds agree with arrays and don't modify data" begin
        w = pweights([0.3, 0.3, 0.4])
        N = PowerManifold(Sphere(2), NestedPowerRepresentation(), 2)
        A = PowerManifold(Sphere(2), 2)
        cpp = CyclicProximalPointEstimation()
        for points in (
                    [normalize([1.0, 0.1i, 0.2]) for i in 1:3],
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.8, 0.0, 0.6]],
                ), (f, m) in (
                    (mean, GradientDescentEstimation()), (mean, cpp),
                    (mean, GeodesicInterpolationWithinRadius(0.5)),
                    (median, cpp), (median, WeiszfeldEstimation()),
                )
            x = [[copy(p), -p] for p in points]
            x_copy = deepcopy(x)
            kw = m isa CyclicProximalPointEstimation ? (; stop_iter = 10) : (;)
            q = f(N, x, w, m; kw...)
            @test x == x_copy
            @test reduce(hcat, q) ≈ f(A, map(p -> reduce(hcat, p), x), w, m; kw...)
        end
    end

    @testset "Extrinsic median" begin
        rng = MersenneTwister(47)
        S = Sphere(2)
        x = [normalize(randn(rng, 3)) for _ in 1:10]
        w = pweights([rand(rng) for _ in 1:length(x)])
        m = normalize(median(Euclidean(3), x, w))
        mg = median(S, x, w, ExtrinsicEstimation(CyclicProximalPointEstimation()))
        @test isapprox(S, m, mg)
    end

    @testset "Covariance Default" begin
        @test default_approximation_method(TestStatsSphere{2}(), cov) ==
            GradientDescentEstimation()
    end

    @testset "Covariance matrix, Euclidean" begin
        rng = MersenneTwister(47)
        M = Euclidean(3)
        x = [randn(rng, 3) for _ in 1:10]
        @test isapprox(cov(M, x), cov(x))
        covest = SimpleCovariance(; corrected = false)
        @test isapprox(cov(M, x; tangent_space_covariance_estimator = covest), cov(covest, x))
    end

    @testset "Covariance matrix, sphere" begin
        rng = MersenneTwister(47)
        S = Sphere(2)
        x = [normalize(randn(rng, 3)) for _ in 1:10]
        covm = cov(S, x)
        @test size(covm) == (2, 2)
        @test isposdef(covm)
        @test issymmetric(covm)
    end

    @testset "Default Fallbacks for non-implemented with stop forwarding" begin
        M = TestStatsNotImplementedManifold()
        a = GradientDescentEstimation()
        @test default_approximation_method(ManifoldsBase.StopForwardingType(), M, cov) === a
        @test default_approximation_method(ManifoldsBase.StopForwardingType(), M, mean) === a
        b = CyclicProximalPointEstimation()
        @test default_approximation_method(ManifoldsBase.StopForwardingType(), M, median) === b
        @test default_approximation_method(ManifoldsBase.StopForwardingType(), M, mean_and_var) === a
    end
end
