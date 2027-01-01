using Distributions, LinearAlgebra, Manifolds, ManifoldsBase, Quaternions, Random, StaticArrays, Test
using DiffEqCallbacks, OrdinaryDiffEq
using ADTypes: AutoFiniteDifferences
using FiniteDifferences: central_fdm

@testset "The Grassmann manifolds" begin
    @test_throws DomainError Grassmann(2, 3)

    @testset "distance at a right and at a small angle" begin
        M = Grassmann(4, 2)
        p = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
        q = [0.0 0.0; 0.0 1.0; 1.0 0.0; 0.0 0.0]
        @test distance(M, p, q) ≈ π / 2
        t = 1.0e-10
        @test distance(M, p, [cos(t) 0.0; 0.0 1.0; sin(t) 0.0; 0.0 0.0]) ≈ t
    end

    @testset "Real" begin
        M = Grassmann(3, 2)
        p1 = [1.0 0.0; 0.0 1.0; 0.0 0.0]
        X = [0.0 0.0; 0.0 0.0; 0.0 1.0]
        X2 = [0.0 0.0; 0.0 0.0; 1.0 0.0]
        p2 = exp(M, p1, X)
        Y = [0.0 1.0; -1.0 0.0; 1.0 0.0]
        p3 = exp(M, p1, Y)
        # Invalids
        pf1 = [2.0 0.0; 0.0 1.0; 0.0 0.0]
        pf2 = [1.0, 0.0, 0.0, 0.0]
        pf3 = 1im * p1
        Xf1 = ones(3, 2)
        Xf2 = [0.0, 0.0, 1.0, 0.0]
        Xf3 = 1im * zero_vector(M, p1)

        Manifolds.Test.test_manifold(
            M,
            Dict(
                :Bases => [DefaultOrthonormalBasis()],
                :Coordinates => [[0.0, 1.0]],
                :EmbeddedPoints => [[1.0 0.0; 0.0 2.0; 0.0 0.0]],
                :EmbeddedVectors => [Y],
                :Functions => [
                    copy, copyto!, default_inverse_retraction_method, default_retraction_method,
                    default_vector_transport_method, distance, embed, exp, geodesic,
                    get_basis, get_coordinates, get_embedding, get_vector, get_vectors,
                    injectivity_radius, inner, inverse_retract, is_flat,
                    is_point, is_vector, log, manifold_dimension, mid_point, norm,
                    parallel_transport_direction, parallel_transport_to, project, rand, repr,
                    representation_size, retract, shortest_geodesic,
                    vector_transport_direction, vector_transport_to, zero_vector,
                ],
                :InvalidPoints => Array[pf1, pf2, pf3],
                :InvalidVectors => Array[Xf1, Xf2, Xf3],
                :InverseRetractionMethods => [
                    LogarithmicInverseRetraction(), PolarInverseRetraction(), QRInverseRetraction(),
                ],
                :Points => [p1, p2, p3],
                :RetractionMethods => [ExponentialRetraction(), PolarRetraction(), QRRetraction()],
                :SecondVector => X2,
                :Vectors => [X, project(M, p2, X2), project(M, p3, X)],
                :VectorTransportMethods => [ParallelTransport(), ProjectionTransport()],
                :Seed => 42,
                :TestRandScaling => true,
            ),
            # Expectations
            Dict(
                :atol => 1.0e-13,
                default_inverse_retraction_method => LogarithmicInverseRetraction(),
                default_retraction_method => ExponentialRetraction(),
                default_vector_transport_method => ParallelTransport(),
                distance => 1.0,
                exp => p2,
                get_embedding => Stiefel(3, 2),
                (get_vectors, DefaultOrthonormalBasis()) => :Orthonormal,
                injectivity_radius => π / 2,
                (injectivity_radius, ExponentialRetraction()) => π / 2,
                inner => 0.0,
                is_flat => false,
                log => X,
                manifold_dimension => 2,
                norm => 1.0,
                (project, :Point) => p1,
                (project, :Vector) => project(M, p1, Y),
                repr => "Grassmann(3, 2, ℝ)",
                representation_size => (3, 2),
                (vector_transport_to, ProjectionTransport()) => project(M, p2, X),
                :IsPointErrors => [ManifoldDomainError, missing, ManifoldDomainError],
                :IsVectorErrors => [ManifoldDomainError, missing, ManifoldDomainError],
                :IsVectorBasepointError => ManifoldDomainError,
            ),
        )

        @testset "Basics" begin
            @test get_total_space(M) == Stiefel(3, 2)
            @test is_flat(Grassmann(2, 1))
            @test default_retraction_method(M, ProjectorPoint) == ExponentialRetraction()
            @test default_vector_transport_method(M, typeof(StiefelPoint(p1))) == ParallelTransport()
            @test is_point(M, rand(Manifolds.uniform_distribution(M, p1)))
        end

        @testset "inner/norm" begin
            X1 = inverse_retract(M, p1, p2, PolarInverseRetraction())
            X2 = inverse_retract(M, p1, p3, PolarInverseRetraction())

            @test real(inner(M, p1, X1, X2)) ≈ real(inner(M, p1, X2, X1))
            @test imag(inner(M, p1, X1, X2)) ≈ -imag(inner(M, p1, X2, X1))
            @test imag(inner(M, p1, X1, X1)) ≈ 0

            @test norm(M, p1, X1) isa Real
            @test norm(M, p1, X1) ≈ sqrt(inner(M, p1, X1, X1))
        end
        @test riemann_tensor(M, p1, X, Y, 2 * X + Y) ≈ [-2 -2; 0 -1; -2 2]
        @test sectional_curvature(M, p1, X, X2) ≈ 1.0
        @testset "gradient and metric conversion" begin
            @test change_metric(M, EuclideanMetric(), p1, X) == X
            @test change_representer(M, EuclideanMetric(), p1, X) == X
        end

        @testset "Distribution tests" begin
            ugd_mmatrix = Manifolds.uniform_distribution(
                M, @MMatrix [
                    1.0 0.0
                    0.0 1.0
                    0.0 0.0
                ]
            )
            @test isa(rand(ugd_mmatrix), MMatrix)
        end

        @testset "Grassmann and Stiefel in the StiefelPoint representation" begin
            for M2 in [Grassmann(4, 2), Stiefel(4, 2)]
                p2 = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
                X2 = [0.0 0.0; 0.0 0.0; 0.1 0.2; -0.3 0.4]
                q2 = exp(M2, p2, X2)
                pS2, XS2, qS2 = StiefelPoint(p2), StiefelTangentVector(X2), StiefelPoint(q2)
                @test exp(M2, pS2, XS2).value ≈ q2
                @test log(M2, pS2, qS2).value ≈ log(M2, p2, q2)
                @test retract(M2, pS2, XS2).value ≈ retract(M2, p2, X2)
                @test inverse_retract(M2, pS2, qS2).value ≈ inverse_retract(M2, p2, q2)
                @test mid_point(M2, pS2, qS2).value ≈ mid_point(M2, p2, q2)
            end
        end
        @testset "A short ONB test" begin
            M = Grassmann(4, 2)
            p = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
            c = [1.0, 1.0, 0.0, 0.0]
            B = DefaultOrthonormalBasis()
            X = get_vector(M, p, c, B)
            # might be a bit dependent on nullspace, but it returns an ONB in x3,x4
            @test X == [0.0 0.0; 0.0 0.0; 1.0 0.0; 1.0 0.0]
            @test get_coordinates(M, p, X, B) == c
            cS = similar(c)
            get_coordinates!(M, cS, StiefelPoint(p), StiefelTangentVector(X), B)
            @test cS == c
            XS = StiefelTangentVector(similar(X))
            get_vector!(M, XS, StiefelPoint(p), c, B)
            @test XS.value == X
        end
    end

    @testset "Complex" begin
        M = Grassmann(3, 2, ℂ)
        p1 = [0.5 + 0.5im 0.5 + 0.5im; 0.5 + 0.5im -0.5 - 0.5im; 0.0 0.0]
        X = [0.0 0.0; 0.0 0.0; 0.0 1.0]
        X2 = [0.0 0.0; 0.0 0.0; 1.0im 0.0]
        p2 = exp(M, p1, X)
        Y = [0.0 1.0; -1.0 0.0; 1.0 0.0]
        p3 = exp(M, p1, Y)
        pe = [1.0 0.0; 0.0 1.0; 0.0 0.0]
        Manifolds.Test.test_manifold(
            M,
            Dict(
                :EmbeddedPoints => [2 .* p1],
                :EmbeddedVectors => [Y],
                :Functions => [
                    copy, copyto!, distance, embed, exp, get_embedding, injectivity_radius,
                    inner, inverse_retract, is_flat, is_point, is_vector, log,
                    manifold_dimension, mid_point, norm, project, rand, repr,
                    representation_size, retract, shortest_geodesic, zero_vector,
                ],
                :InvalidPoints => Array[[2.0 0.0; 0.0 1.0; 0.0 0.0], [1.0, 0.0, 0.0, 0.0]],
                :InvalidVectors => Array[ones(3, 2), [0.0, 0.0, 1.0, 0.0]],
                :InverseRetractionMethods => [
                    LogarithmicInverseRetraction(), PolarInverseRetraction(), QRInverseRetraction(),
                ],
                :Points => [p1, p2, p3],
                :RetractionMethods => [ExponentialRetraction(), PolarRetraction(), QRRetraction()],
                :SecondVector => X2,
                :Vectors => [X, project(M, p2, X2), project(M, p3, X)],
                :Seed => 42,
            ),
            # Expectations
            Dict(
                :atol => 1.0e-13,
                distance => 1.0,
                exp => p2,
                get_embedding => Stiefel(3, 2, ℂ),
                injectivity_radius => π / 2,
                is_flat => false,
                log => X,
                manifold_dimension => 4,
                norm => 1.0,
                (number_eltype, rand) => ComplexF64,
                (project, :Point) => p1,
                repr => "Grassmann(3, 2, ℂ)",
                representation_size => (3, 2),
                :IsPointErrors => [ManifoldDomainError, missing],
                :IsVectorErrors => [ManifoldDomainError, missing],
                :IsVectorBasepointError => ManifoldDomainError,
            ),
        )

        @testset "Basics" begin
            @test Manifolds.allocation_promotion_function(M, exp!, (1,)) == complex
            @test is_point(M, pe)
            @test is_vector(M, pe, 1im * zero_vector(M, pe))
            @test_throws ManifoldDomainError is_vector(
                M, [2.0 0.0; 0.0 1.0; 0.0 0.0], zeros(3, 2); error = :error,
            )
        end

        @testset "inner/norm" begin
            X1 = inverse_retract(M, p1, p2, PolarInverseRetraction())
            X2 = inverse_retract(M, p1, p3, PolarInverseRetraction())

            @test real(inner(M, p1, X1, X2)) ≈ real(inner(M, p1, X2, X1))
            @test imag(inner(M, p1, X1, X2)) ≈ -imag(inner(M, p1, X2, X1))
            @test isapprox(imag(inner(M, p1, X1, X1)), 0; atol = 1.0e-30)

            @test norm(M, p1, X1) isa Real
            @test norm(M, p1, X1) ≈ sqrt(inner(M, p1, X1, X1))
        end
    end

    @testset "Complex and conjugate" begin
        G = Grassmann(3, 1, ℂ)
        p = reshape([im, 0.0, 0.0], 3, 1)
        @test is_point(G, p)
        X = reshape([-0.5; 0.5; 0], 3, 1)
        @test_throws DomainError is_vector(G, p, X; error = :error)
        Y = project(G, p, X)
        @test is_vector(G, p, Y)
    end

    @testset "Quaternionic" begin
        G = Grassmann(3, 2, ℍ)
        p = rand(MersenneTwister(42), G)
        Manifolds.Test.test_manifold(
            G,
            Dict(
                :Functions => [is_point, rand],
                :Points => [p],
                :InvalidPoints => [2 .* p],
                :Seed => 42,
            ),
            # Expectations
            Dict(:atol => 1.0e-14, (number_eltype, rand) => Quaternion{Float64}),
        )
    end

    @testset "Projector representation" begin
        M = Grassmann(3, 2)
        p = ProjectorPoint([1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.0])
        X = ProjectorTangentVector([0.0 0.0 1.0; 0.0 0.0 1.0; 1.0 1.0 0.0])
        pS = StiefelPoint([1.0 0.0; 0.0 1.0; 0.0 0.0])
        Xs = StiefelTangentVector([0.0 1.0; -1.0 0.0; 0.0 0.0])
        @test representation_size(M, p) == (3, 3)
        @test isapprox(M, p, ProjectorPoint(p.value .+ 1.0e-12))
        @test !isapprox(M, p, ProjectorPoint([1.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 1.0]))
        @test isapprox(M, p, X, ProjectorTangentVector(X.value .+ 1.0e-12))
        @test !isapprox(M, p, X, ProjectorTangentVector(2 * X.value))
        @test ManifoldsBase.check_size(M, p; atol = 1.0e-8) === nothing
        @test ManifoldsBase.check_size(Grassmann(4, 2), p; atol = 1.0e-8) isa DomainError

        q = embed(M, p)
        @test q == p.value
        q2 = similar(q)
        embed!(M, q2, p)
        @test q2 == p.value
        q3 = similar(q)
        embed!(M, q3, p.value)
        @test q3 == p.value
        Y = embed(M, p, X)
        @test Y == X.value
        Y2 = similar(Y)
        embed!(M, Y2, p, X)
        @test Y2 == X.value
        Y3 = similar(Y)
        embed!(M, Y3, p.value, X.value)
        @test Y3 == X.value

        pSe = similar(pS.value)
        embed!(M, pSe, pS)
        @test pSe == pS.value
        Xse = similar(Xs.value)
        embed!(M, Xse, pS, Xs)
        @test Xse == Xs.value

        p2 = ProjectorPoint(similar(p.value))
        pC = pS.value * pS.value'
        canonical_project!(M, p2, pS)
        @test p2.value == pC
        p3 = ProjectorPoint(similar(p.value))
        canonical_project!(M, p3, pS.value)
        @test p3.value == pC
        p3 = canonical_project(M, pS)
        @test p3.value == pC

        Y = ProjectorTangentVector(similar(X.value))
        Yc = Xs.value * pS.value' + pS.value * Xs.value'
        Manifolds.diff_canonical_project!(M, Y, pS, Xs)
        @test Y.value == Yc
        Y2 = ProjectorTangentVector(similar(X.value))
        Manifolds.diff_canonical_project!(M, Y2, pS.value, Xs.value)
        @test Y2.value == Yc
        Xh = StiefelTangentVector([0.0 0.0; 0.0 0.0; 0.3 -0.2])
        Y3 = diff_canonical_project(M, pS, Xh)
        @test Y3 isa ProjectorTangentVector
        @test Y3.value == Xh.value * pS.value' + pS.value * Xh.value'

        @test horizontal_lift(Stiefel(3, 2), pS.value, X) == X.value[:, 1:2]

        exppx = exp(X.value * p.value - p.value * X.value)
        qc = exppx * p.value / exppx
        q = exp(M, p, X)
        @test qc == q.value

        d = -X
        edppd = exp(d.value * p.value - p.value * d.value)
        Yc2 = edppd * X.value / edppd
        Xp = parallel_transport_direction(M, p, X, d)
        @test Xp.value == Yc2
    end

    @testset "Projector representation agrees with the Stiefel one" begin
        M = Grassmann(4, 2)
        p = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
        q = [1 / sqrt(2) 0.0; 0.0 1.0; 1 / sqrt(2) 0.0; 0.0 0.0]
        X = [0.0 0.0; 0.0 0.0; 0.3 0.0; 0.0 -0.2]
        Y = [0.0 0.0; 0.0 0.0; 0.1 0.4; 0.5 0.0]
        P = convert(ProjectorPoint, p)
        Q = convert(ProjectorPoint, q)
        XP = ProjectorTangentVector(X * p' + p * X')
        YP = ProjectorTangentVector(Y * p' + p * Y')
        @test distance(M, P, Q) ≈ distance(M, p, q)
        @test distance(M, Q, Q) ≈ 0 atol = sqrt(eps())
        @test inner(M, P, XP, YP) ≈ inner(M, p, X, Y)
        @test norm(M, P, XP) ≈ norm(M, p, X)
    end

    @testset "is_point & convert & show" begin
        M = Grassmann(3, 2)
        p = StiefelPoint([1.0 0.0; 0.0 1.0; 0.0 0.0])
        X = StiefelTangentVector([0.0 1.0; -1.0 0.0; 0.0 0.0])
        @test is_point(M, p; error = :error)
        @test !is_vector(M, p, X) # X only rotates the basis of p
        @test is_vector(M, p, StiefelTangentVector([0.0 0.0; 0.0 0.0; 1.0 0.0]); error = :error)
        pg = project(M, [1.0 0.0; 1.0 1.0; 0.0 2.0])
        @test is_vector(M, pg, project(M, pg, [0.1 0.2; -0.3 0.4; 0.5 -0.6]))
        @test repr(p) == "StiefelPoint($(p.value))"
        @test repr(X) == "StiefelTangentVector($(X.value))"
        M2 = Stiefel(3, 2)
        @test is_point(M2, p; error = :error)
        @test is_vector(M2, p, X; error = :error)

        p2 = convert(ProjectorPoint, p)
        @test is_point(M, p2; error = :error)
        p3 = convert(ProjectorPoint, p.value)
        @test p2.value == p3.value
        X2 = ProjectorTangentVector([0.0 0.0 1.0; 0.0 0.0 1.0; 1.0 1.0 0.0])
        @test is_vector(M, p2, X2)
        @test repr(p2) == "ProjectorPoint($(p2.value))"
        @test repr(X2) == "ProjectorTangentVector($(X2.value))"

        # rank just 1
        pF1 = ProjectorPoint([1.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0])
        @test_throws DomainError is_point(M, pF1; error = :error)
        # not equal to its square
        pF2 = ProjectorPoint([1.0 0.0 0.0; 0.0 0.0 0.0; 0.0 1.0 0.0])
        @test_throws DomainError is_point(M, pF2; error = :error)
        # not symmetric
        pF3 = ProjectorPoint([0.0 1.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.0])
        @test_throws DomainError is_point(M, pF3; error = :error)
        # complex projectors are Hermitian, not symmetric
        G = Grassmann(3, 1, ℂ)
        pc = convert(ProjectorPoint, StiefelPoint(reshape([1.0, 1.0im, 0.0] ./ sqrt(2), 3, 1)))
        @test is_point(G, pc; error = :error)
        @test !is_point(G, ProjectorPoint([4 2im 0; 2im -1 0; 0 0 0] ./ 3))

        # not symmetric
        XF1 = ProjectorTangentVector([0.0 0.0 1.0; 0.0 0.0 1.0; 1.0 0.0 0.0])
        @test_throws DomainError is_vector(M, p2, XF1; error = :error)
        # XF2 is not p2*XF2 + XF2*p2
        XF2 = ProjectorTangentVector(ones(3, 3))
        @test_throws DomainError is_vector(M, p2, XF2; error = :error)

        # embed for Stiefel with its point
        M2 = Stiefel(3, 2)
        q = embed(M2, p)
        @test q == p.value
        q2 = similar(q)
        embed!(M2, q2, p)
        q3 = similar(q)
        @test q2 == p.value
        embed!(M2, q3, p.value)
        @test q3 == p.value
        Y = embed(M2, p, X)
        @test Y == X.value
        Y2 = similar(Y)
        embed!(M2, Y2, p, X)
        @test Y2 == X.value
        Y3 = similar(Y)
        embed!(M2, Y3, p.value, X.value)
        @test Y3 == X.value
    end

    @testset "small distance tests" begin
        n, k = 5, 3
        @testset for fT in (Float32, Float64), T in (fT, Complex{fT})
            𝔽 = T <: Complex ? ℂ : ℝ
            M = Grassmann(n, k, 𝔽)
            U = UnitaryMatrices(k, 𝔽)
            rT = real(T)
            atol = rtol = sqrt(eps(rT))
            @testset for t in (zero(rT), eps(rT)^(1 // 4) / 8, eps(rT)^(1 // 4)),
                    z in (I, rand(U))

                p = project(M, randn(T, representation_size(M)))
                @test is_point(M, p)
                X = project(M, p, randn(T, representation_size(M)))
                X ./= norm(M, p, X)
                project!(M, X, p, X)
                @test distance(M, p, exp(M, p, t * X) * z) ≈ t atol = atol rtol = rtol
            end
        end
    end
    @testset "Riemannian Hessian" begin
        M = Grassmann(3, 2)
        p = [1.0 0.0; 0.0 1.0; 0.0 0.0]
        X = [0.0 0.0; 0.0 0.0; 0.0 1.0]
        Y = [0.0 1.0; -1.0 0.0; 1.0 0.0]
        Z = [0.0 -1.0; 1.0 0.0; 1.0 0.0]
        @test riemannian_Hessian(M, p, Y, Z, X) == [0.0 0.0; 0.0 0.0; 2.0 0.0]
    end
    @testset "QR retraction with one sign per column" begin
        p = [1.0 0.0; 0.0 1.0; 0.0 0.0]
        X = [0.0 0.0; 0.0 0.0; 1.0 0.0]
        q = retract(Grassmann(3, 2), p, X, QRRetraction())
        @test q ≈ [1 / sqrt(2) 0.0; 0.0 1.0; 1 / sqrt(2) 0.0]
        qc = retract(Grassmann(3, 2, ℂ), complex(p), im * X, QRRetraction())
        @test qc ≈ [1 / sqrt(2) 0.0; 0.0 1.0; im / sqrt(2) 0.0]
    end
    @testset "field parameter" begin
        M = Grassmann(3, 2; parameter = :field)
        @test repr(M) == "Grassmann(3, 2, ℝ; parameter=:field)"
        @test typeof(get_embedding(M)) === Stiefel{ℝ, Tuple{Int64, Int64}}
        @test typeof(get_total_space(M)) === Stiefel{ℝ, Tuple{Int64, Int64}}
        p = StiefelPoint([1.0 0.0; 0.0 1.0; 0.0 0.0])
        p2 = convert(ProjectorPoint, p)
        @test get_embedding(M, typeof(p2)) == Euclidean(3, 3; parameter = :field)
        @test get_total_space(M) == Stiefel(3, 2; parameter = :field)
    end

    @testset "GrassmannAtlas" begin
        M = Grassmann(4, 2)
        A = GrassmannAtlas()
        charts = ([1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4])
        a = [0.1, -0.2, 0.3, -0.4]
        c = [0.2, -0.1, 0.4, 0.3]
        d = [-0.3, 0.5, 0.1, -0.2]

        @test Manifolds.get_chart_index(M, A, [1, 2], 3 * a) == [1, 4]
        p = get_point(M, A, [1, 2], a)
        q = get_point(M, A, [3, 4], a)
        Manifolds.Test.test_manifold(
            M,
            Dict(
                :Functions => [
                    affine_connection, check_chart_switch, det_local_metric, get_chart_index,
                    get_coordinates, get_parameters, get_point, get_vector, induced_basis,
                    Manifolds.inverse_chart_injectivity_radius, inverse_local_metric,
                    levi_civita_affine_connection, local_metric, log_local_metric_density,
                    transition_map, transition_map_diff,
                ],
                :Atlases => [GrassmannAtlas()],
                :Points => [p, q],
                :Vectors => [get_vector(M, p, c, induced_basis(M, A, [1, 2]))],
                :TestChartIndexParameters => true,
                :InducedBasisBackend => AutoFiniteDifferences(central_fdm(5, 1)),
            ),
            Dict(
                :atol => 1.0e-10,
                (Manifolds.inverse_chart_injectivity_radius, GrassmannAtlas()) => Inf,
                (check_chart_switch, GrassmannAtlas()) => false,
            ),
        )
        Manifolds.Test.test_inner(
            M, A, [1, 2], a, c, d;
            available_functions = [get_vector, norm], atol = 1.0e-12,
        )
        Manifolds.Test.test_norm(
            M, A, [1, 2], a, c;
            available_functions = [get_vector, inner], atol = 1.0e-12,
        )
        for i in charts
            @testset "chart $i" begin
                p = get_point(M, A, i, a)
                @test is_point(M, p; error = :error)
                @test get_parameters(M, A, i, p) ≈ a
                @test Manifolds.get_chart_index(M, A, i, a) ==
                    Manifolds.get_chart_index(M, A, p)
                @test Manifolds.inverse_chart_injectivity_radius(M, A, i) == Inf

                selected_i = Manifolds.get_chart_index(M, A, p)
                @test selected_i in charts
                selected_a = get_parameters(M, A, selected_i, p)
                @test isapprox(M, p, get_point(M, A, selected_i, selected_a))

                B = induced_basis(M, A, i)
                X = get_vector(M, p, c, B)
                Y = get_vector(M, p, d, B)
                @test is_vector(M, p, X; error = :error, atol = 1.0e-14)
                @test get_coordinates(M, p, X, B) ≈ c
                @test Manifolds.inner(M, A, i, a, c, c) ≈ Manifolds.inner(M, p, X, X)
                @test Manifolds.inner(M, A, i, a, c, d) ≈ Manifolds.inner(M, p, X, Y)
                @test Manifolds.det_local_metric(M, A, i, a) > 0
                g = local_metric(M, A, i, a)
                @test Manifolds.det_local_metric(M, A, i, a) ≈ det(g)
                @test log_local_metric_density(M, A, i, a) ≈ log(det(g)) / 2
                @test get_coordinates(M, p, riemann_tensor(M, p, X, Y, Y), B) ≈
                    riemann_tensor(M, A, i, a, c, d, d)

                # TODO: check against the embedding-based implementation of the Levi-Civita connection
                Zc = affine_connection(M, A, i, a, c, d)
                @test Zc ≈ Manifolds.levi_civita_affine_connection(M, A, i, a, c, d)
                affine_connection!(M, Zc, A, i, a, c, d)
                @test Zc ≈ Manifolds.levi_civita_affine_connection(M, A, i, a, c, d)
            end
        end

        @testset "metric density with k ≠ n - k" begin
            M52 = Grassmann(5, 2)
            a52 = [0.1, -0.2, 0.3, -0.4, 0.5, 0.2]
            for i in ([1, 2], [2, 4], [3, 5])
                g = local_metric(M52, A, i, a52)
                @test Manifolds.det_local_metric(M52, A, i, a52) ≈ det(g)
                @test log_local_metric_density(M52, A, i, a52) ≈ log(det(g)) / 2
            end
            @test_throws DimensionMismatch log_local_metric_density(M52, A, [1, 2], a)
        end

        @test_throws DomainError get_parameters(M, A, [1, 2], [0.0 0.0; 0.0 0.0; 1.0 0.0; 0.0 1.0])
        @test_throws ArgumentError get_point(M, A, [1, 1], a)

        @testset "chart integration" begin
            i = [1, 2]
            Xc = [0.04, -0.03, 0.02, 0.01]
            Yc = [-0.02, 0.03, 0.01, -0.04]
            p = get_point(M, A, i, a)
            B = induced_basis(M, A, i)
            X = get_vector(M, p, Xc, B)
            Y = get_vector(M, p, Yc, B)
            q = exp(M, p, X)

            exp_solution = Manifolds.solve_chart_exp_ode(
                M, a, Xc, A, i;
                final_time = 1.0, abstol = 1.0e-10, reltol = 1.0e-10,
            )
            q_chart, X_chart = exp_solution(1.0)
            @test isapprox(M, q_chart, q; atol = 1.0e-8)
        end
    end
end
