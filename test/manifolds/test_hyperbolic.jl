using LinearAlgebra, ManifoldDiff, Manifolds, ManifoldsBase, Random, StaticArrays, StatsBase, Test
using ForwardDiff
using ADTypes: AutoFiniteDifferences
using FiniteDifferences: FiniteDifferences, central_fdm

@testset "tangent vectors of the hyperbolic space far from the apex" begin
    @test_throws DomainError Hyperbolic(-1)
    M = Hyperbolic(2)
    p = exp(M, [0.0, 0.0, 1.0], [5.0, 0.0, 0.0])
    @test is_vector(M, p, project(M, p, [100.0, -50.0, 30.0]))
    @test !is_vector(M, p, [1.0, 0.0, 0.0])
end

@testset "random tangent vectors of the hyperbolic space far from the apex" begin
    M = Hyperbolic(2)
    p = [0.6 * sinh(3.0), 0.8 * sinh(3.0), cosh(3.0)]
    X = rand(MersenneTwister(42), M; vector_at = p, σ = 0.5)
    @test is_vector(M, p, X)
    @test norm(M, p, X) ≈ 0.5 * norm(randn(MersenneTwister(42), 3)[1:2])
    @test rand(MersenneTwister(42), M; vector_at = SVector{3}(p), σ = 0.5) ≈ X
    # the default σ is 1 / sqrt(manifold_dimension(M)), so compare two explicit values
    Y = rand(MersenneTwister(42), M; vector_at = p, σ = 1.0)
    @test rand(MersenneTwister(42), M; vector_at = p, σ = 2.0) ≈ 2 .* Y
end

@testset "distance of single precision points on the hyperboloid" begin
    M = Hyperbolic(2)
    p = Manifolds._hyperbolize(M, Float32[0.3, 0.4])
    q = Manifolds._hyperbolize(M, Float32[-0.2, 0.1])
    @test distance(M, p, q) isa Float32
    @test distance(M, HyperboloidPoint(p), HyperboloidPoint(q)) isa Float32
    @test distance(M, p, q) ≈ distance(M, Float64.(p), Float64.(q))
end

@testset "exp differentiability " begin
    M = Hyperbolic(2)
    # exp is differentiable at X = 0, and its series branch agrees with the closed form
    p = [0.3, 0.4, sqrt(1.25)]
    V = [0.2, -0.1, (0.3 * 0.2 - 0.4 * 0.1) / sqrt(1.25)]
    @test ForwardDiff.derivative(s -> exp(M, p, s .* V), 0.0) ≈ V
    @test ForwardDiff.derivative(s -> exp(M, [0.0, 0.0, 1.0], s .* [1.0, 0.5, 0.0]), 0.0) ≈ [1.0, 0.5, 0.0]
    for s in (1.0e-5, 1.0e-4 * (1 + 1.0e-6), 0.3)
        v = s * norm(M, p, V)
        @test exp(M, p, s .* V) ≈ cosh(v) .* p .+ (sinh(v) / v) .* (s .* V) rtol = 1.0e-15
    end
    @test exp(M, p, zero(V)) == p
end

@testset "The hyperbolic space" begin
    M = Hyperbolic(2)

    p1, p2, p3 = [0.0, 0.0, 1.0], [1.0, 0.0, sqrt(2.0)], [0.0, 1.0, sqrt(2.0)]
    a = asinh(1.0) # the distance from p1 to p2 and p3
    X = [a, 0.0, 0.0] # log(M, p1, p2)
    Y = [0.0, 1.0, 0.0]
    vector_types = Dict(
        HyperboloidPoint => HyperboloidTangentVector,
        PoincareBallPoint => PoincareBallTangentVector,
        PoincareHalfSpacePoint => PoincareHalfSpaceTangentVector,
    )
    @testset "Points of type $P" for P in [
            Vector{Float64}, SizedVector{3, Float64},
            HyperboloidPoint, PoincareBallPoint, PoincareHalfSpacePoint,
        ]
        is_plain_array = !haskey(vector_types, P)
        is_poincare = P <: Union{PoincareBallPoint, PoincareHalfSpacePoint}
        T = get(vector_types, P, P)
        cp(p) = convert(P, p)
        cv(p, X) = is_plain_array ? convert(P, X) : convert(T, p, X)
        pts = cp.([p1, p2, p3])
        default_retraction = is_poincare ? ExponentialRetraction() :
            StabilizedRetraction(ExponentialRetraction())
        functions = [
            copy, copyto!, default_inverse_retraction_method, default_vector_transport_method, distance, embed, exp, geodesic,
            injectivity_radius, inner, inverse_retract, is_flat, is_point, is_vector, log,
            manifold_dimension, manifold_volume, mid_point, norm, parallel_transport_direction,
            parallel_transport_to, rand, repr, representation_size, retract,
            sectional_curvature, shortest_geodesic, vector_transport_direction,
            vector_transport_to, volume_density, zero_vector,
        ]
        # the default retraction on M differs from the one for Poincaré points, see below
        is_poincare || append!(
            functions,
            [default_retraction_method, get_coordinates, get_embedding, get_vector, project],
        )
        is_plain_array && append!(functions, [flat, get_basis, get_vectors, sharp])
        invalid_points = Dict(
            HyperboloidPoint => [HyperboloidPoint([2.0, 0.0, 0.0])],
            PoincareBallPoint => [PoincareBallPoint([1.1, 0.0]), PoincareBallPoint([0.9, 0.0, 0.0])],
            PoincareHalfSpacePoint => [
                PoincareHalfSpacePoint([0.0, -1.0]), PoincareHalfSpacePoint([0.0, 0.0, 1.0]),
            ],
        )
        invalid_vectors = Dict(
            HyperboloidPoint => [HyperboloidTangentVector([1.0, 0.0, 1.0])],
            PoincareBallPoint => [PoincareBallTangentVector([2.0, 2.0, 3.0])],
            PoincareHalfSpacePoint => [PoincareHalfSpaceTangentVector(zeros(3))],
        )
        properties = Dict(
            :Functions => functions,
            :InvalidPoints => get(invalid_points, P, [[2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
            :InvalidVectors => get(invalid_vectors, P, [[1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]),
            :InverseRetractionMethods => [LogarithmicInverseRetraction(), LogarithmicInverseRetraction()],
            :Points => pts,
            :RetractionMethods => [ExponentialRetraction(), default_retraction],
            :SecondVector => cv(p1, Y),
            :Vectors => [cv(p1, X), cv(p2, log(M, p2, p3)), cv(p3, log(M, p3, p1))],
            :VectorTransportMethods => [
                ParallelTransport(), SchildsLadderTransport(), PoleLadderTransport(),
            ],
            :Seed => 42,
        )
        if !is_poincare
            properties[:Bases] = [DefaultOrthonormalBasis()]
            properties[:Coordinates] = [[1.0, 0.5]]
            properties[:EmbeddedPoints] = [[0.0, 0.0, 2.0]]
            properties[:EmbeddedVectors] = [[1.0, 1.0, 1.0]]
        end
        is_plain_array && (properties[:Covectors] = [flat(M, pts[1], cv(p1, X))])
        expectations = Dict(
            :atol => 1.0e-13,
            # distances in the Poincaré models are less accurate
            :atols => Dict(geodesic => 1.0e-11, shortest_geodesic => 1.0e-11),
            default_inverse_retraction_method => LogarithmicInverseRetraction(),
            default_retraction_method => default_retraction,
            default_vector_transport_method => ParallelTransport(),
            distance => a,
            exp => pts[2],
            get_embedding => Lorentz(3, MinkowskiMetric()),
            (get_coordinates, DefaultOrthonormalBasis()) => [a, 0.0],
            (get_vectors, DefaultOrthonormalBasis()) => :Orthonormal,
            injectivity_radius => Inf,
            (injectivity_radius, ExponentialRetraction()) => Inf,
            inner => 0.0,
            is_flat => false,
            log => cv(p1, X),
            manifold_dimension => 2,
            manifold_volume => Inf,
            mid_point => cp([sinh(a / 2), 0.0, cosh(a / 2)]),
            norm => a,
            parallel_transport_to => cv(p2, -log(M, p2, p1)),
            (project, :Point) => p1,
            (project, :Vector) => [1.0, 1.0, 0.0],
            repr => "Hyperbolic(2)",
            representation_size => (3,),
            sectional_curvature => -1.0,
            sectional_curvature_max => -1.0,
            sectional_curvature_min => -1.0,
            sharp => cv(p1, X),
            (vector_transport_to, ParallelTransport()) => cv(p2, -log(M, p2, p1)),
            volume_density => 1 / a,
            # inputs of a wrong size are reported by the embedding
            :IsPointErrors => is_plain_array ? [DomainError, ManifoldDomainError, DomainError] :
                fill(DomainError, length(properties[:InvalidPoints])),
            :IsVectorErrors => is_plain_array ? [DomainError, ManifoldDomainError] : [DomainError],
        )
        is_plain_array && (expectations[:IsVectorBasepointError] = ManifoldDomainError)
        Manifolds.Test.test_manifold(M, properties, expectations)
        @test default_retraction_method(M, P) == default_retraction
    end

    @testset "Hyperbolic Basics" begin
        @test base_manifold(M) == M
        @test typeof(get_embedding(M)) ==
            MetricManifold{ℝ, Euclidean{ℝ, ManifoldsBase.TypeParameter{Tuple{3}}}, MinkowskiMetric}
        @test is_default_metric(M, MinkowskiMetric())
        for (P, T) in zip(
                [HyperboloidPoint, PoincareBallPoint, PoincareHalfSpacePoint],
                [
                    HyperboloidTangentVector,
                    PoincareBallTangentVector,
                    PoincareHalfSpaceTangentVector,
                ],
            )
            p = convert(P, [1.0, 0.0, sqrt(2.0)])
            X = convert(T, [1.0, 0.0, sqrt(2.0)], [0.0, 1.0, 0.0])
            @test number_eltype(p) == eltype(p.value)
            @test X * 2.0 == T(X.value * 2.0)
            @test 2 \ X == T(2 \ X.value)
            @test +X == T(+X.value)
            @test Manifolds.allocate_result_type(M, log, (p, p)) == T
            @test Manifolds.allocate_result_type(M, inverse_retract, (p, p)) == T
            @test convert(T, p, X) == X
            # copyto
            pC = allocate(p)
            copyto!(M, pC, p)
            @test pC.value == p.value
            XC = allocate(X)
            @test copyto!(M, XC, p, X) == X # does copyto return the right value?
            @test XC == X # does copyto store the right value?
            @test XC.value == X.value # another check
            @test zero_vector(M, p) isa T
            @test zero_vector!(M, XC, p) === XC
            # random points and tangent vectors written into the wrapped representations
            pR = allocate(p)
            @test rand!(MersenneTwister(42), M, pR) === pR
            @test is_point(M, pR; error = :error)
            XR = allocate(X)
            @test rand!(MersenneTwister(42), M, XR; vector_at = p) === XR
            @test is_vector(M, p, XR; error = :error)
        end
    end
    @testset "Hyperbolic Representation Conversion I" begin
        p = [0.0, 0.0, 1.0]
        pH = HyperboloidPoint(p)

        @test minkowski_metric(pH, pH) == minkowski_metric(p, p)
        @test convert(HyperboloidPoint, p).value == pH.value
        @test convert(AbstractVector, pH) == p
        X = [1.0, 0.0, 0.0]
        XH = HyperboloidTangentVector(X)

        @test convert(HyperboloidTangentVector, X).value == XH.value
        @test convert(AbstractVector, XH) == X
        @test convert(HyperboloidPoint, p).value == pH.value
        @test is_point(M, pH)
        pB = convert(PoincareBallPoint, p)
        @test pB.value == convert(PoincareBallPoint, pH).value
        @test is_point(M, pB)
        @test convert(AbstractVector, pB) == p # convert back yields again p
        @test convert(HyperboloidPoint, pB).value == pH.value
        @test_throws DomainError is_point(M, PoincareBallPoint([0.9, 0.0, 0.0]); error = :error)
        @test_throws DomainError is_point(M, PoincareBallPoint([1.1, 0.0]); error = :error)

        @test is_vector(M, pB, PoincareBallTangentVector([2.0, 2.0]))
        @test_throws DomainError is_vector(
            M, pB, PoincareBallTangentVector([2.0, 2.0, 3.0]);
            error = :error,
        )
        pS = convert(PoincareHalfSpacePoint, p)
        pS2 = convert(PoincareHalfSpacePoint, pB)
        pS3 = convert(PoincareHalfSpacePoint, pH)

        @test_throws DomainError is_point(
            M, PoincareHalfSpacePoint([0.0, 0.0, 1.0]);
            error = :error,
        )
        @test_throws DomainError is_point(
            M, PoincareHalfSpacePoint([0.0, -1.0]);
            error = :error,
        )

        @test pS.value == pS2.value
        @test pS.value == pS3.value
        @test convert(AbstractVector, pS) == convert(HyperboloidPoint, pS).value
        @test convert(PoincareBallPoint, pS2).value == pB.value
    end
    @testset "PoincareHalfSpaceVector size test" begin
        M = Hyperbolic(2)
        p = PoincareHalfSpacePoint([1.0, 1.0])
        X = PoincareHalfSpaceTangentVector(zeros(3))
        @test_throws DomainError is_vector(M, p, X; error = :error)
    end
    @testset "Hyperbolic Representation Conversion II" begin
        M = Hyperbolic(2)
        pts = [[0.0, 0.0, 1.0], [1.0, 0.0, sqrt(2.0)]]
        X = log(M, pts[2], pts[1])
        # For HyperboloidTangentVector we can do a plain wrap/unwrap
        X1 = convert(HyperboloidTangentVector, X)
        @test convert(AbstractVector, X1) == X
        # Convert to types and back to Array
        for (P, T) in zip(
                [HyperboloidPoint, PoincareBallPoint, PoincareHalfSpacePoint],
                [
                    HyperboloidTangentVector,
                    PoincareBallTangentVector,
                    PoincareHalfSpaceTangentVector,
                ],
            )
            # convert to P,T
            p1 = convert(P, pts[2])
            X1 = convert(T, pts[2], X)
            (p2, X2) = convert(Tuple{P, T}, (pts[2], X))
            @test isapprox(M, p1, p2)
            @test isapprox(M, p1, X1, X2)
            # Test broadcast
            @test 2 .* X1 == T(2 .* X1.value)
            @test copy(X1) == X1
            @test copy(X1) !== X1
            X1s = similar(X1)
            X1s .= 2 .* X1
            @test X1s == 2 * X1
            X1s .= X1
            @test X1s == X1

            for (P2, T2) in zip(
                    [HyperboloidPoint, PoincareBallPoint, PoincareHalfSpacePoint],
                    [
                        HyperboloidTangentVector,
                        PoincareBallTangentVector,
                        PoincareHalfSpaceTangentVector,
                    ],
                )
                @test isapprox(M, convert(P2, p1), convert(P2, pts[2]))
                @test convert(T, p1, X1) == convert(T, pts[2], X)
                (p3, X3) = convert(Tuple{P2, T2}, (pts[2], X))
                (p3a, X3a) = convert(Tuple{P2, T2}, (p1, X1))
                @test isapprox(M, p3, p3a)
                @test isapprox(M, p3, X3, X3a)
                @test isapprox(M, convert(P2, p2), p3)
                @test isapprox(M, pts[2], convert(AbstractVector, p3))
                @test isapprox(M, p3, convert(T2, p2, X2), X3)
                # coupled conversion
                (pT, XT) = convert(Tuple{AbstractVector, AbstractVector}, (p2, X2))
                @test isapprox(M, pts[2], pT)
                @test isapprox(M, pts[2], X, XT)
            end
        end
    end
    @testset "derivatives of the hyperbolic models at the origin" begin
        M = Hyperbolic(2)
        # the conversions computed squared norms by `norm(x)^2`, whose derivative is NaN at x = 0;
        # the formulas are rational, so finite differences in the ambient space are a valid reference
        a = [0.0, 1.5]
        p = convert(AbstractVector, PoincareHalfSpacePoint(a))
        conversions = [
            (b -> convert(AbstractVector, PoincareHalfSpacePoint(b)), a),
            (q -> convert(PoincareHalfSpacePoint, q).value, p),
            (b -> convert(PoincareBallPoint, PoincareHalfSpacePoint(b)).value, a),
            (b -> convert(AbstractVector, PoincareBallPoint(b)), [0.0, 0.0]),
            (q -> Manifolds._hyperbolize(M, q), [0.0, 0.0]),
        ]
        for (f, x) in conversions
            @test ForwardDiff.jacobian(f, x) ≈ FiniteDifferences.jacobian(central_fdm(5, 1), f, x)[1]
        end
        y = a[2]
        @test ForwardDiff.jacobian(first(conversions[1]), a) ≈ [1 / y 0; 0 (y^2 + 1) / (2y^2); 0 (y^2 - 1) / (2y^2)]
    end

    @testset "Embedding test" begin
        p = [0.0, 0.0, 1.0]
        X = [1.0, 1.0, 0.0]
        @test embed(M, p) == p
        q = similar(p)
        embed!(M, q, p)
        @test q == p
        @test embed(M, p, X) == X
        Y = similar(X)
        embed!(M, Y, p, X)
        @test Y == X
        p2 = HyperboloidPoint(p)
        X2 = HyperboloidTangentVector(X)
        q2 = HyperboloidPoint(similar(p))
        q3 = similar(p)
        @test embed(M, p2) == p2.value
        embed!(M, q2, p2)
        embed!(M, q3, p2)
        @test q2.value == p2.value
        @test q3 == p2.value
        @test embed(M, p2, X2) == X2.value
        Y2 = HyperboloidTangentVector(similar(X))
        Y3 = similar(X)
        embed!(M, Y2, p2, X2)
        @test Y2.value == X2.value
        embed!(M, Y3, p2, X2)
        @test Y3 == X2.value
        # check embed for PoincareBall
        p4 = convert(PoincareBallPoint, p)
        X4 = convert(PoincareBallTangentVector, p, X)
        q4 = embed(M, p4)
        @test isapprox(q4, zeros(2))
        q4b = similar(q4)
        embed!(M, q4b, p4)
        @test q4b == q4
        Y4 = embed(M, p4, X4)
        @test Y4 == X4.value
        Y4b = similar(Y4)
        embed!(M, Y4b, p4, X4)
        @test Y4 == Y4b
        # check embed for PoincareHalfSpace
        p5 = convert(PoincareHalfSpacePoint, p)
        X5 = convert(PoincareHalfSpaceTangentVector, p, X)
        q5 = embed(M, p5)
        @test isapprox(q5, [0.0; 1.0])
        q5b = similar(q5)
        embed!(M, q5b, p5)
        @test q5b == q5
        Y5 = embed(M, p5, X5)
        @test Y5 == X5.value
        Y5b = similar(Y5)
        embed!(M, Y5b, p5, X5)
        @test Y5 == Y5b
    end
    @testset "Hyperbolic mean test" begin
        pts = [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, sqrt(2.0)],
            [-1.0, 0.0, sqrt(2.0)],
            [0.0, 1.0, sqrt(2.0)],
            [0.0, -1.0, sqrt(2.0)],
        ]
        ws = UnitWeights{Float64}(length(pts))
        @test isapprox(M, mean(M, pts), pts[1]; atol = 10^-4)
        @test isapprox(M, mean(M, pts, ws), pts[1]; atol = 10^-4)
        @test_throws DimensionMismatch mean(M, pts, UnitWeights{Float64}(length(pts) + 1))
    end
    @testset "Hyperbolic ONB test" begin
        M = Hyperbolic(2)
        p = Manifolds._hyperbolize(M, [1.0, 0.0])
        B = get_basis(M, p, DefaultOrthonormalBasis())
        V = get_vectors(M, p, B)
        for v in V
            @test is_vector(M, p, v; error = :error)
            for b in [DefaultOrthonormalBasis(), DiagonalizingOrthonormalBasis(V[1])]
                @test isapprox(M, p, v, get_vector(M, p, get_coordinates(M, p, v, b), b))
            end
        end
        for v in V, w in V
            @test inner(M, p, v, w) ≈ (v == w ? 1 : 0) atol = 5.0e-16 rtol = sqrt(eps())
        end
        X = 0.5 * V[1] + 1.0 .* V[2]
        @test is_vector(M, p, X)
        c = get_coordinates(M, p, X, B)
        @test c ≈ [0.5, 1.0]
        c2 = similar(c)
        get_coordinates!(M, c2, p, X, DefaultOrthonormalBasis())
        @test c2 ≈ c
        B2 = DiagonalizingOrthonormalBasis(X)
        V2 = get_vectors(M, p, get_basis(M, p, B2))
        @test V2[1] ≈ X ./ norm(M, p, X)
        @test inner(M, p, V2[1], V2[2]) ≈ 0.0 atol = 5.0e-16
        B3 = DiagonalizingOrthonormalBasis(-V[2])
        V3 = get_vectors(M, p, get_basis(M, p, B3))
        @test isapprox(M, p, V3[1], -V[2])
        pH, XH = HyperboloidPoint(p), HyperboloidTangentVector(X)
        B2H = DiagonalizingOrthonormalBasis(XH)
        cH = get_coordinates(M, p, X, B2)
        @test get_coordinates(M, pH, XH, B2H) == cH
        @test get_coordinates!(M, similar(cH), pH, XH, B2H) == cH
        @test get_vector(M, pH, cH, B2H).value ≈ X
        @test get_vector!(M, HyperboloidTangentVector(similar(X)), pH, cH, B2H).value ≈ X
    end
    @testset "Hyperboloid Minkowski Metric tests" begin
        p = Manifolds._hyperbolize(M, [0.0, 1.0])
        X = [1.0, 0.0, 0.0]
        pH = HyperboloidPoint(p)
        XH = HyperboloidTangentVector(X)
        @test minkowski_metric(XH, pH) == minkowski_metric(X, p)
        @test minkowski_metric(pH, XH) == minkowski_metric(p, X)
        @test minkowski_metric(XH, XH) == minkowski_metric(X, X)
    end
    @testset "PoincareBall project tangent test" begin
        p = PoincareBallPoint([0.5, 0.0])
        X = PoincareBallTangentVector([0.2, 0.2])
        Y = PoincareBallTangentVector(allocate(X.value))
        @test project!(M, Y, p, X) === Y
        @test Y == X
        Z = project(M, p, X)
        @test isa(Z, PoincareBallTangentVector)
        @test Z == X
        p2 = PoincareHalfSpacePoint([1.1, 1.1])
        X2 = PoincareHalfSpaceTangentVector([0.2, 0.2])
        Y2 = PoincareHalfSpaceTangentVector(allocate(X2.value))
        @test project!(M, Y2, p2, X2) === Y2
        @test Y2 == X2
        Z2 = project(M, p2, X2)
        @test isa(Z2, PoincareHalfSpaceTangentVector)
        @test Z2 == X2
        pH = HyperboloidPoint([1.0, 0.0, sqrt(2.0)])
        YH = HyperboloidTangentVector(zeros(3))
        @test project!(M, YH, pH, [0.0, 1.0, 0.0]) === YH
    end
    @testset "Metric conversion on Hyperboloid" begin
        M = Hyperbolic(2)
        p = [1.0, 1.0, sqrt(3)]
        X = [1.0, 2.0, sqrt(3)]
        Y = change_representer(M, EuclideanMetric(), p, X)
        @test inner(M, p, X, Y) == inner(Euclidean(3), p, X, X)
        # change metric not possible from Euclidean, since the embedding is Lorenzian
        @test_throws ErrorException change_metric(M, EuclideanMetric(), p, X)
        # but if we come from the same metric, we have the identity
        @test change_metric(M, MinkowskiMetric(), p, X) == X
    end
    @testset "Metric conversion on Poincare Ball" begin
        M = Hyperbolic(2)
        p = convert(PoincareBallPoint, [1.0, 1.0, sqrt(3)])
        X = convert(PoincareBallTangentVector, [1.0, 1.0, sqrt(3)], [1.0, 2.0, sqrt(3)])
        Y = change_representer(M, EuclideanMetric(), p, X)
        @test inner(M, p, X, Y) == inner(Euclidean(3), p, X.value, X.value)
        α = 2 / (1 - sum(abs2, p.value))
        @test Y.value == X.value ./ α^2
        Z = change_metric(M, EuclideanMetric(), p, X)
        @test Z.value == X.value ./ α
        A = change_metric(M, MinkowskiMetric(), p, X)
        @test A == X
    end
    @testset "other metric" begin
        M = Hyperbolic(2)
        p = [0.0, 0.0, 1.0]
        X = [-1.0, 0.0, 0.0]
        Y = [0.0, -1.0, 0.0]
        Z = [-0.5, -0.5, 0.0]
        @test riemann_tensor(M, p, X, Y, Z) == [0.5, -0.5, 0.0]
        Xout = [0.0, 0.0, 0.0]
        @test riemann_tensor!(M, Xout, p, X, Y, Z) === Xout
        @test Xout == [0.5, -0.5, 0.0]

        M1 = Hyperbolic(1)
        p1 = [0.0, 1.0]
        X1 = [1.0, 0.0]
        @test sectional_curvature(M1, p1, X1, X1) == 0.0
        @test sectional_curvature_max(M1) == 0.0
        @test sectional_curvature_min(M1) == 0.0
    end
    @testset "ManifoldDiff" begin
        # ManifoldDiff
        M = Hyperbolic(2)
        p = [1.0, 1.0, sqrt(3)]
        X = [1.0, 2.0, sqrt(3)]
        dpX = ManifoldDiff.diagonalizing_projectors(M, p, X)
        @test dpX[1][1] == 0.0
        @test dpX[1][2].X == 2 * normalize(X)
        @test dpX[2][1] == -1.0
        @test dpX[2][2].X == 2 * normalize(X)
    end
    @testset "Riemannian Hessian" begin
        M = Hyperbolic(2)
        p = [1.0, 1.0, sqrt(3)]
        G = [1.0, 0.2, 0.3]
        H = [2.0, 0.3, 0.4]
        X = [1.0, 2.0, sqrt(3)]
        D = diagm([1.0, 1.0, -1.0])
        rH = project(M, p, D * H + dot(p, G) .* X)
        @test riemannian_Hessian(M, p, G, H, X) ≈ rH
        @test H ≈ [2.0, 0.3, 0.4]
    end
    @testset "Riemannian gradient" begin
        M = Hyperbolic(2)
        p = [1.0, 1.0, sqrt(3)]
        G = [0.4, -0.7, 1.1]
        Y = riemannian_gradient(M, p, G)
        @test is_vector(M, p, Y)
        for V in (project(M, p, [1.0, 0.0, 0.0]), project(M, p, [0.0, 1.0, 0.0]))
            @test inner(M, p, Y, V) ≈ dot(G, V)
        end
        Y2 = similar(Y)
        riemannian_gradient!(M, Y2, p, G)
        @test Y2 == Y
    end
    @testset "Manifold volume" begin
        M = Hyperbolic(2)
        p = [1.0, 1.0, sqrt(3)]
        X = [1.0, 2.0, sqrt(3)]
        @test volume_density(M, p, X) ≈ 1.368298872008591
        @test volume_density(M, p, [0.0, 0.0, 0.0]) ≈ 1.0
    end
    @testset "field parameter" begin
        M = Hyperbolic(2; parameter = :field)
        @test repr(M) == "Hyperbolic(2; parameter=:field)"
        @test typeof(get_embedding(M)) === Lorentz{Tuple{Int64}, MinkowskiMetric}

        for Tp in [PoincareBallPoint, PoincareHalfSpacePoint]
            p = convert(Tp, [1.0, 0.0, sqrt(2.0)])
            @test get_embedding(M, typeof(p)) === Euclidean(2; parameter = :field)
        end
    end
    @testset "Project an Hyperboloid point inplace" begin
        p = [0.0, 0.0, 1.1]
        pH = HyperboloidPoint(p)
        M = Hyperbolic(2)
        qH = HyperboloidPoint([0.0, 0.0, 0.0])
        project!(M, qH, pH)
        @test is_point(M, qH; error = :error)
        @test qH.value == [0.0, 0.0, 1.0]
    end
end

@testset "Poincaré half space atlas" begin
    A = PoincareHalfSpaceAtlas()
    for n in (2, 3)
        M = Hyperbolic(n)
        a = [[0.3, -0.5][1:(n - 1)]; 0.7]
        b = [[-1.2, 0.4][1:(n - 1)]; 2.5]
        c = collect(range(0.6, -0.3; length = n))
        d = collect(range(-0.2, 0.9; length = n))
        p, q = get_point(M, A, nothing, a), get_point(M, A, nothing, b)
        B = induced_basis(M, A, nothing)
        Manifolds.Test.test_manifold(
            M,
            Dict(
                :Functions => [
                    affine_connection, check_chart_switch, det_local_metric, get_chart_index,
                    get_coordinates, get_parameters, get_point, get_vector, induced_basis,
                    Manifolds.inverse_chart_injectivity_radius, inverse_local_metric,
                    levi_civita_affine_connection, local_metric,
                ],
                :Atlases => [A],
                :Points => [p, q],
                :Vectors => [get_vector(M, p, c, B), get_vector(M, q, d, B)],
                :TestChartIndexParameters => true,
                :InducedBasisBackend => AutoFiniteDifferences(central_fdm(5, 1)),
                :Name => "PoincareHalfSpaceAtlas of Hyperbolic($n)",
            ),
            Dict(
                :atol => 1.0e-10,
                (check_chart_switch, A) => false,
                (get_chart_index, A) => nothing,
                (get_parameters, A) => a,
                (local_metric, A) => Diagonal(fill(1 / a[end]^2, n)),
                (Manifolds.inverse_chart_injectivity_radius, A) => Inf,
            ),
        )
        # the chart is the Poincaré half space model
        @test p ≈ convert(AbstractVector, PoincareHalfSpacePoint(a))
        @test inner(M, A, nothing, a, c, d) ≈ inner(
            M, PoincareHalfSpacePoint(a),
            PoincareHalfSpaceTangentVector(c), PoincareHalfSpaceTangentVector(d),
        )
        for P in (HyperboloidPoint, PoincareBallPoint, PoincareHalfSpacePoint)
            @test get_parameters(M, A, nothing, convert(P, p)) ≈ a
            r = convert(P, q)
            get_point!(M, r, A, nothing, a)
            @test isapprox(M, r, convert(P, p))
        end
        # the chart is differentiable on the axis x̃ = 0 as well
        a0 = [zeros(n - 1); 1.5]
        φ⁻¹(e) = get_point(M, A, nothing, e)
        @test ForwardDiff.jacobian(φ⁻¹, a0) ≈ FiniteDifferences.jacobian(central_fdm(5, 1), φ⁻¹, a0)[1]
    end
end
