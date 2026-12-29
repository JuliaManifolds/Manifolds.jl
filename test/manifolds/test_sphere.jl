using LinearAlgebra, Manifolds, Test, StaticArrays, Quaternions, Random, Distributions, RecursiveArrayTools
using ManifoldDiff, ForwardDiff
using ADTypes: AutoFiniteDifferences
using FiniteDifferences: central_fdm


@testset "The Spheres" begin
    @test_throws DomainError Sphere(-1)
    @test_throws DomainError ArraySphere(0, 2)

    M = Sphere(2)
    p = [1.0, 0.0, 0.0]
    q = [1 / sqrt(2), 1 / sqrt(2), 0.0]
    X = [0.0, π / 4, 0.0]
    X2 = [0.0, 1.0, 0.1]
    Y = [0.0, 0.0, π / 4]
    V = [2.0, 0.0, 0.0]  # normal vector at p
    ξ = Manifolds.RieszRepresenterCotangentVector(M, p, [0.0, π / 4, 0.0])  # covector at p

    @testset "Basics" begin
        @test base_manifold(M) === M
        # tangent vectors of any length are accepted, a clearly normal part is not
        @test is_vector(M, q, project(M, q, [100.0, 200.0, 300.0]))
        @test !is_vector(M, q, project(M, q, [1.0, 2.0, 3.0]) .+ 1.0e-6 .* q)
    end

    # TODO: test ProjectedOrthonormalBasis(:svd), DiagonalizingOrthonormalBasis

    Manifolds.Test.test_manifold(
        M,
        Dict(
            :Functions => Manifolds.Test.all_functions(),
            :InverseRetractionMethods => [LogarithmicInverseRetraction(), ProjectionInverseRetraction()],
            :Points => [p, q], :Vectors => [X, Y], :SecondVector => X2,
            :EmbeddedPoints => [p],
            :EmbeddedVectors => [X],
            :Coordinates => [[π / 2, 0.0]],
            :Atlases => [RetractionAtlas(), Manifolds.StereographicAtlas()],
            :Bases => [DefaultOrthogonalBasis(), DefaultOrthonormalBasis()],
            :InvalidPoints => [2 * p],
            :InvalidVectors => [p],
            :NormalVectors => [V],
            :OtherMetrics => [MinkowskiMetric()],
            :Covectors => [ξ],
            :RetractionMethods => [ExponentialRetraction(), ProjectionRetraction()],
            :InducedBasisBackend => AutoFiniteDifferences(central_fdm(5, 1)),
            :VectorTransportMethods => [ParallelTransport(), SchildsLadderTransport(), PoleLadderTransport()]
        ),
        # Expectations
        Dict(
            :atol => 1.0e-7,
            default_inverse_retraction_method => LogarithmicInverseRetraction(),
            default_retraction_method => StabilizedRetraction(),
            default_vector_transport_method => ParallelTransport(),
            distance => π / 4,
            exp => q,
            get_embedding => Euclidean(3),
            (get_vectors, DefaultOrthonormalBasis()) => :Orthonormal,
            (get_vectors, DefaultOrthogonalBasis()) => :Orthogonal,
            injectivity_radius => π,
            (injectivity_radius, ProjectionRetraction()) => π / 2,
            is_flat => false,
            is_default_metric => EuclideanMetric(),
            log => X, norm => π / 4,
            parallel_transport_to => parallel_transport_to(M, p, X, q),
            parallel_transport_direction => parallel_transport_to(M, p, X, q),
            manifold_dimension => 2,
            repr => "Sphere(2)",
            Weingarten => -X * (p'V), # or [ 0, -π/2, 0 ]
            :IsPointErrors => [DomainError],
            :IsVectorBasepointError => ManifoldDomainError
        ),
    )

    @testset "Embedding test" begin
        p = [1.0, 0.0, 0.0]
        X1 = [0.0, 1.0, 1.0]
        q1 = similar(p)
        embed!(M, q1, p)
        @test q1 == p
        @test embed(M, p, X1) == X1
        Y1 = similar(X1)
        embed!(M, Y1, p, X1)
        @test Y1 == X1
    end

    # the stereographic atlas additionally provides the metric and the connection in charts
    Manifolds.Test.test_manifold(
        M,
        Dict(
            :Functions => [
                affine_connection, det_local_metric, get_chart_index, get_parameters, get_point,
                get_vector, inverse_local_metric, local_metric, log_local_metric_density,
            ],
            :Atlases => [Manifolds.StereographicAtlas()],
            :Points => [p, q, -p],
            :TestChartIndexParameters => true,
        ),
        Dict(
            :atol => 1.0e-12,
            (get_chart_index, Manifolds.StereographicAtlas()) => :north,
            (local_metric, Manifolds.StereographicAtlas()) => 4 * I(2),
        ),
    )

    @testset "Complex Sphere" begin
        M = Sphere(2, ℂ)

        p = [1.0, 1.0im, 1.0]
        q = project(M, p)
        Y = [2.0, 1.0im, 20.0]
        X = project(M, q, Y)

        Manifolds.Test.test_manifold(
            M,
            Dict(:Functions => [repr, get_embedding], :Points => [q], :Vectors => [X]),
            # Expectations
            Dict(repr => "Sphere(2, ℂ)", get_embedding => Euclidean(3; field = ℂ)),
        )

        # testing that the random point is actually a complex number with non-zero imaginary part
        Random.seed!(42)
        r = rand(M)
        @test is_point(M, r)
        @test norm(imag.(r)) != 0
    end

    @testset "Quaternion Sphere" begin
        M = Sphere(2, ℍ)
        p = [Quaternion(1.0), Quaternion(0, 1.0, 0, 0), Quaternion(0.0, 0.0, -1.0, 0.0)]
        q = project(M, p)

        Y = [Quaternion(2.0), Quaternion(0, 1.0, 0, 0), Quaternion(0.0, 0.0, 20.0, 0.0)]
        X = project(M, q, Y)

        Manifolds.Test.test_manifold(
            M,
            Dict(
                :Functions => [repr, get_embedding, is_point, is_vector, project],
                :Points => [q],
                :EmbeddedPoints => [p],
                :Vectors => [X],
                :EmbeddedVectors => [X],
            ),
            # Expectations
            Dict(
                :atol => 1.0e-14, repr => "Sphere(2, ℍ)",
                get_embedding => Euclidean(3; field = ℍ)
            ),
        )
    end

    Manifolds.Test.test_manifold(
        Sphere(2; parameter = :field),
        Dict(:Functions => [get_embedding, is_point, repr], :Points => [[1.0, 0.0, 0.0]]),
        # Expectations
        Dict(
            repr => "Sphere(2; parameter=:field)",
            get_embedding => Euclidean(3; parameter = :field),
        ),
    )

    @testset "Array Sphere" begin
        M = ArraySphere(2, 2; field = ℝ)
        @test representation_size(M) == (2, 2)
        p = ones(2, 2)
        q = project(M, p)
        @test is_point(M, q)
        Y = [1.0 0.0; 0.0 1.1]
        X = project(M, q, Y)
        @test is_vector(M, q, X)
        V = 2 * q  # normal vector at q
        @test Weingarten(M, q, X, V) ≈ -2 * X
        Z = similar(X)
        Weingarten!(M, Z, q, X, V)
        @test Z ≈ -2 * X

        Manifolds.Test.test_manifold(
            M,
            Dict(:Functions => [repr, get_embedding], :Points => [q], :Vectors => [X]),
            # Expectations
            Dict(repr => "ArraySphere(2, 2)", get_embedding => Euclidean(2, 2)),
        )
    end


    Manifolds.Test.test_manifold(
        ArraySphere(2, 2; field = ℂ),
        Dict(:Functions => [repr, get_embedding]),
        # Expectations
        Dict(repr => "ArraySphere(2, 2; field=ℂ)", get_embedding => Euclidean(2, 2; field = ℂ)),
    )

    Manifolds.Test.test_manifold(
        ArraySphere(2, 2; parameter = :field),
        Dict(:Functions => [get_embedding, repr]),
        # Expectations
        Dict(
            get_embedding => Euclidean(2, 2; parameter = :field),
            repr => "ArraySphere(2, 2; parameter=:field)",
        ),
    )

    @testset "Specific Tests and boundary cases" begin
        M = Sphere(2)
        @testset "small and large distance tests" begin
            p = [-0.18337624444127734, 0.8345313166281056, 0.5195484910396462]
            q = [-0.18337624444127681, 0.8345313166281058, 0.5195484910396464]
            @test isapprox(distance(M, p, q), 5.828670879282073e-16)
            @test isapprox(distance(M, p, -q), 3.1415926535897927; atol = eps())
        end

        @testset "DefaultOrthonormalBasis edge cases" begin
            B = DefaultOrthonormalBasis(ℝ)
            n = manifold_dimension(M)
            p = [1; zeros(n)]
            for i in 1:n  # p'x ± 1
                vcoord = [j == i for j in 1:n]
                v = [0; vcoord]
                @test get_coordinates(M, p, v, B) ≈ vcoord
                @test get_vector(M, p, vcoord, B) ≈ v
                @test get_coordinates(M, -p, v, B) ≈ vcoord
                @test get_vector(M, -p, vcoord, B) ≈ v
            end
            p = [0; 1; zeros(n - 1)] # p'x = 0
            for i in 1:n
                vcoord = [j == i for j in 1:n]
                v = get_vector(M, p, vcoord, B)
                @test is_vector(M, p, v)
                @test get_coordinates(M, p, v, B) ≈ vcoord
            end
            @test get_coordinates(M, [0, 0, 1], [1, 0, 0], B) ==
                get_coordinates(M, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], B)
            @test get_vector(M, [0, 0, 1], [1, 0], B) ==
                get_vector(M, [0.0, 0.0, 1.0], [1.0, 0.0], B)
        end

        @testset "log edge case" begin
            n = manifold_dimension(M)
            x = normalize(randn(n + 1))
            v = log(M, x, -x)
            @test norm(v) ≈ π
            @test isapprox(dot(x, v), 0; atol = 1.0e-12)
            vexp = normalize(project(M, x, [1, zeros(n)...]))
            @test v ≈ π * vexp

            # opposite points starting at the negative end of the first axis
            for (N, x) in [
                    (M, [-0.9999999999999999, 0.0, 0.0]),
                    (ArraySphere(2, 2), [-1.0 0.0; 0.0 0.0]),
                    (Sphere(2, ℂ), [-1.0 + 0.0im, 0.0, 0.0]),
                ]
                v = log(N, x, -x)
                @test is_vector(N, x, v)
                @test norm(v) ≈ π
                @test isapprox(N, -x, exp(N, x, v))
            end

            # nearly opposite points have a unique logarithm
            x = [1.0, 0.0, 0.0]
            y = [-cos(1.0e-4), 0.0, sin(1.0e-4)]
            v = log(M, x, y)
            @test isapprox(v, [0.0, 0.0, π - 1.0e-4])
            @test isapprox(M, y, exp(M, x, v))
            # a Float32 point and the opposite Float64 point
            x = Float32[0.58818454, -0.40576735, -0.69956553]
            v = log(M, x, [-0.5881844996901627, 0.4057673266826759, 0.6995654872283419])
            @test norm(v) ≈ π
            @test is_vector(M, x, v)

            x = [1, zeros(n)...]
            v = log(M, x, -x)
            @test norm(v) ≈ π
            @test isapprox(dot(x, v), 0; atol = 1.0e-12)
            vexp = normalize(project(M, x, [0, 1, zeros(n - 1)...]))
            @test v ≈ π * vexp

            # nearly opposite and nearly equal points, compared to a BigFloat reference
            p = [1.0, 0.0, 0.0]
            for θ in [1.0e-12, 1.0e-6, π - 1.0e-6, π - 1.0e-9, π - 1.0e-12]
                q = [cos(θ), 0.6 * sin(θ), 0.8 * sin(θ)]
                X = log(M, p, q)
                Xb = log(M, big.(p), big.(q))
                @test isapprox(X, Xb; atol = 4 * eps())
                @test isapprox(X, [0.0, 0.6 * θ, 0.8 * θ]; atol = 4 * eps())
            end
        end

        @testset "StereographicAtlas" begin
            M = Sphere(2)
            A = StereographicAtlas()
            @testset "chart index from coordinates" begin
                for (i, a, expected) in [
                        (:north, [0.5, 0.0], :north),
                        (:north, [1.0, 0.0], :north),
                        (:north, [2.0, 0.0], :south),
                        (:south, [0.5, 0.0], :south),
                        (:south, [1.0, 0.0], :north),
                        (:south, [2.0, 0.0], :north),
                    ]
                    @test get_chart_index(M, A, i, a) === expected
                end
            end
            p = [1 / sqrt(3), 1 / sqrt(3), 1 / sqrt(3)]
            for k in [1, -1]
                p *= k
                i = get_chart_index(M, A, p)
                @test i === (p[1] < 0 ? :south : :north)
                a = get_parameters(M, A, i, p)
                q = get_point(M, A, i, a)
                @test isapprox(M, p, q)

                p2 = [1 / sqrt(2), 1 / sqrt(2), 0]; p3 = [0, 1 / sqrt(2), 1 / sqrt(2)]
                X2 = log(M, p, p2); X3 = log(M, p, p3)
                B = induced_basis(M, A, i, Manifolds.TangentSpaceType())

                X2B = get_coordinates(M, p, X2, B)
                X3B = get_coordinates(M, p, X3, B)

                @test inner(M, p, X2, X3) ≈ dot(X2B, local_metric(M, p, B) * X3B)

                X2back = get_vector(M, p, X2B, B)
                X3back = get_vector(M, p, X3B, B)
                @test isapprox(M, p, X2, X2back)
                @test isapprox(M, p, X3, X3back)

                # the induced basis vectors are the derivatives of `get_point`
                h = 1.0e-6
                for e in ([1.0, 0.0], [0.0, 1.0])
                    dp = (get_point(M, A, i, a + h * e) - get_point(M, A, i, a - h * e)) / 2h
                    @test isapprox(get_vector(M, p, e, B), dp; atol = 1.0e-8)
                    @test isapprox(get_coordinates(M, p, dp, B), e; atol = 1.0e-8)
                end

                @testset "transition_map" begin
                    other_chart = i === :south ? :north : :south
                    a_other = transition_map(M, A, i, other_chart, a)
                    @test isapprox(M, p, get_point(M, A, other_chart, a_other))

                    a_other2 = allocate(a_other)
                    transition_map!(M, a_other2, A, i, A, other_chart, a)
                    @test isapprox(M, p, get_point(M, A, other_chart, a_other2))

                    a_other2 = allocate(a_other)
                    transition_map!(M, a_other2, A, i, other_chart, a)
                    @test isapprox(M, p, get_point(M, A, other_chart, a_other2))
                end
            end
            # TODO: test RetractionAtlas somewhere
        end

        @testset "sectional curvature" begin
            M = Sphere(2; parameter = :field)
            K = Manifolds.sectional_curvature_matrix(
                M, [1.0, 0.0, 0.0], DefaultOrthonormalBasis()
            )
            @test isapprox(K, [0 1; 1 0])
            @test isapprox(
                Manifolds.estimated_sectional_curvature_matrix(
                    M, [1.0, 0.0, 0.0], DefaultOrthonormalBasis()
                ),
                [0.0 1.0; 1.0 0.0],
                atol = 0.15,
            )
            B = DefaultOrthonormalBasis()
            for T in (Float32, BigFloat)
                p_T = T[1, 0, 0]
                @test eltype(Manifolds.sectional_curvature_matrix(M, p_T, B)) === T
                @test eltype(Manifolds.estimated_sectional_curvature_matrix(M, p_T, B)) === T
            end
        end

        @testset "Local Metric" begin
            p = [1.0, 0.0, 0.0]
            for M in [Sphere(2), Sphere(2; parameter = :field)]
                @test local_metric(M, p, DefaultOrthonormalBasis()) == Diagonal([1.0, 1.0])
            end
        end

        @testset "Volume density" begin
            M = Sphere(2)
            p = [1.0, 0.0, 0.0]
            @test manifold_volume(Sphere(0)) ≈ 2
            @test manifold_volume(Sphere(1)) ≈ 2 * π
            @test manifold_volume(Sphere(2)) ≈ 4 * π
            @test manifold_volume(Sphere(3)) ≈ 2 * π * π
            @test volume_density(M, p, [0.0, 0.5, 0.5]) ≈ 0.9187253698655684
        end

        @testset "ManifoldDiff" begin
            # ManifoldDiff
            M = Sphere(2)
            p = [1.0, 0.0, 0.0]
            X = [0.0, 2.0, -1.0]
            dpX = ManifoldDiff.diagonalizing_projectors(M, p, X)
            @test dpX[1][1] == 0.0
            @test dpX[1][2].X == normalize(X)
            @test dpX[2][1] == 1.0
            @test dpX[2][2].X == normalize(X)
        end

        @testset "other metric" begin
            M = Sphere(2)
            p = [0, 1, 0]
            X = [1, 0, 0]
            Y = [1, 0, 4]
            Z = [0, 0, 1]
            @test riemann_tensor(M, p, X, Y, Z) == [4, 0, 0]
            @test sectional_curvature(M, p, X, Y) == 1.0
            @test sectional_curvature_max(M) == 1.0
            @test sectional_curvature_min(M) == 1.0
            M1 = Sphere(1)
            @test sectional_curvature(M1, [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]) == 0.0
            @test sectional_curvature_max(M1) == 0.0
            @test sectional_curvature_min(M1) == 0.0
        end

        @testset "Distributions" begin
            sphere = Sphere(2)
            haar_measure = Manifolds.uniform_distribution(sphere)
            pts = rand(haar_measure, 5)
            @test all(p -> is_point(sphere, p), pts)

            usd_mvector = Manifolds.uniform_distribution(M, @MVector [1.0, 0.0, 0.0])
            @test isa(rand(usd_mvector), MVector)

            gtsd_mvector =
                Manifolds.normal_tvector_distribution(M, (@MVector [1.0, 0.0, 0.0]), 1.0)
            @test isa(rand(gtsd_mvector), MVector)

            @test Distributions.insupport(haar_measure, [0.0, 0.6, 0.8])
            @test !Distributions.insupport(haar_measure, [1.0, 1.0, 0.0])
            @test Distributions.insupport(gtsd_mvector, [0.0, 1.0, 2.0])
            @test !Distributions.insupport(gtsd_mvector, [1.0, 0.0, 0.0])
        end
    end
end
