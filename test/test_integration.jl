using Manifolds, Test
using Integrals: HCubatureJL, QuadGKJL

@testset "Integration" begin
    @testset "ManifoldQuadrature" begin
        M = Sphere(2)
        Q = ManifoldQuadrature([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], [2π, 2π])
        @test Q isa AbstractIntegrationMethod
        @test integrate(M, _ -> 1, Q) ≈ 4π
        @test integrate(M, p -> (1 + im) * p[1]^2, Q) ≈ 4π * (1 + im)
        @test_throws DimensionMismatch ManifoldQuadrature([[1.0, 0.0, 0.0]], [1.0, 2.0])
    end

    @testset "Partition-of-unity quadrature" begin
        M = Sphere(1)
        A = StereographicAtlas()
        coordinates = [[-2.0], [-1.0], [0.0], [1.0], [2.0]]
        weights = [0.5, 1.0, 1.0, 1.0, 0.5]
        north = ChartQuadraturePatch(:north, p -> max(0, 0.5 + p[1]), coordinates, weights)
        south = ChartQuadraturePatch(:south, p -> max(0, 0.5 - p[1]), coordinates, weights)
        @test north.i === :north
        @test north.coordinates === coordinates
        @test north.weights === weights
        @test_throws DimensionMismatch ChartQuadraturePatch(:north, north.bump, coordinates, [1.0])

        Q = @inferred partition_of_unity_quadrature(M, A, (north, south))
        @test Q isa ManifoldQuadrature
        # nodes with zero bump are dropped, at ±1 both patches contribute half of the weight
        @test length(Q.points) == 6
        @test integrate(M, _ -> 1, Q) ≈ 6
        @test integrate(M, p -> (1 + im) * p[1]^2, Q) ≈ 4 + 4im

        a = range(-2, 2; length = 1001)
        weights = fill(step(a), length(a))
        weights[[1, end]] ./= 2
        fine = map((north, south)) do patch
            return ChartQuadraturePatch(patch.i, patch.bump, [[x] for x in a], weights)
        end
        @test integrate(M, _ -> 1, partition_of_unity_quadrature(M, A, fine)) ≈ 2π rtol = 2.0e-6
        @test integrate(M, _ -> 1, partition_of_unity_quadrature(M, A, collect(fine))) ≈ 2π rtol = 2.0e-6

        @test_throws DimensionMismatch partition_of_unity_quadrature(Sphere(2), A, (north, south))
    end

    @testset "PartitionOfUnityIntegral" begin
        M = Sphere(1)
        A = StereographicAtlas()
        north = ChartBoxPatch(:north, p -> max(0, 0.5 + p[1]), -2.0, 2.0)
        south = ChartBoxPatch(:south, p -> max(0, 0.5 - p[1]), -2.0, 2.0)
        @test north.i === :north
        @test north.lower == -2.0 && north.upper == 2.0
        @test_throws DimensionMismatch ChartBoxPatch(:north, north.bump, [-1.0], [1.0, 1.0])
        @test_throws MethodError ChartBoxPatch(:north, north.bump, -1.0, [1.0])

        method = PartitionOfUnityIntegral(A, (north, south), QuadGKJL())
        @test method isa AbstractIntegrationMethod
        @test (@inferred integrate(M, p -> 1 + im * p[1]^2, method; reltol = 1.0e-9)) ≈
            2π + im * π

        M = Sphere(2)
        lower, upper = fill(-2.0, 2), fill(2.0, 2)
        north = ChartBoxPatch(:north, p -> max(0, 0.5 + p[1])^4, lower, upper)
        south = ChartBoxPatch(:south, p -> max(0, 0.5 - p[1])^4, lower, upper)
        method = PartitionOfUnityIntegral(A, (north, south), HCubatureJL())
        @test (@inferred integrate(M, _ -> 1, method; reltol = 1.0e-8)) ≈ 4π
        @test integrate(M, p -> p[1]^2, method; abstol = 1.0e-8) ≈ 4π / 3

        belt = ChartBoxPatch(:north, p -> max(0, 0.25 - p[1]^2)^4, lower, upper)
        with_belt = PartitionOfUnityIntegral(A, (north, south, belt), HCubatureJL())
        @test integrate(M, p -> 1 + im * p[1]^2, with_belt; reltol = 1.0e-8) ≈
            4π + im * 4π / 3

        @test_throws DimensionMismatch integrate(Sphere(3), _ -> 1, method)
    end
end
