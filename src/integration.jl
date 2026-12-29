"""
    AbstractIntegrationMethod

Abstract type for methods of numerical integration of functions on a manifold, see
[`integrate`](@ref).
"""
abstract type AbstractIntegrationMethod end

@doc raw"""
    integrate(M::AbstractManifold, f, method::AbstractIntegrationMethod; kwargs...)

Approximate the integral
```math
\int_{\mathcal M} f(p) \,\mathrm{d}V(p)
```
of the function `f(p)` with respect to the Riemannian volume measure ``V`` of `M`, using `method`.
"""
function integrate end

@doc raw"""
    ManifoldQuadrature{TP<:AbstractVector,TW<:AbstractVector{<:Real}} <: AbstractIntegrationMethod

A quadrature rule on a manifold given by points ``p_k`` and weights ``w_k``, which
approximates

```math
\int_{\mathcal M} f(p) \,\mathrm{d}V(p) ≈ \sum_k w_k f(p_k),
```

where ``V`` is the Riemannian volume measure of the manifold ``\mathcal M``.

# Constructor

    ManifoldQuadrature(points, weights)

See [`partition_of_unity_quadrature`](@ref) to obtain a quadrature rule from Euclidean
quadrature rules in charts.
"""
struct ManifoldQuadrature{TP <: AbstractVector, TW <: AbstractVector{<:Real}} <:
    AbstractIntegrationMethod
    points::TP
    weights::TW
    function ManifoldQuadrature(
            points::TP, weights::TW
        ) where {TP <: AbstractVector, TW <: AbstractVector{<:Real}}
        length(points) == length(weights) || throw(
            DimensionMismatch(
                "Number of points ($(length(points))) and weights ($(length(weights))) differ.",
            ),
        )
        return new{TP, TW}(points, weights)
    end
end

function integrate(::AbstractManifold, f::F, Q::ManifoldQuadrature) where {F}
    return sum(w * f(p) for (p, w) in zip(Q.points, Q.weights))
end

"""
    ChartQuadraturePatch{TI,TB,TC<:AbstractVector{<:AbstractVector{<:Real}},TW<:AbstractVector{<:Real}}

A Euclidean quadrature rule with nodes `coordinates` and weights `weights` in chart `i`,
together with a nonnegative function `bump(p)` that is supported within the image of the
nodes' domain under the inverse of the chart. Used by [`partition_of_unity_quadrature`](@ref).

# Constructor

    ChartQuadraturePatch(i, bump, coordinates, weights)
"""
struct ChartQuadraturePatch{
        TI, TB, TC <: AbstractVector{<:AbstractVector{<:Real}}, TW <: AbstractVector{<:Real},
    }
    i::TI
    bump::TB
    coordinates::TC
    weights::TW
    function ChartQuadraturePatch(
            i::TI, bump::TB, coordinates::TC, weights::TW
        ) where {
            TI, TB, TC <: AbstractVector{<:AbstractVector{<:Real}}, TW <: AbstractVector{<:Real},
        }
        length(coordinates) == length(weights) || throw(
            DimensionMismatch(
                "Number of nodes ($(length(coordinates))) and weights ($(length(weights))) differ.",
            ),
        )
        return new{TI, TB, TC, TW}(i, bump, coordinates, weights)
    end
end

"""
    ChartBoxPatch{TI,TB,TL<:Union{Real,AbstractVector{<:Real}}}

A box with corners `lower` and `upper` in chart `i`, together with a nonnegative function
`bump(p)` that is supported within the image of the box under the inverse of the chart.
For a one-dimensional chart the corners can also be real numbers. Used by
[`PartitionOfUnityIntegral`](@ref).

# Constructor

    ChartBoxPatch(i, bump, lower, upper)
"""
struct ChartBoxPatch{TI, TB, TL <: Union{Real, AbstractVector{<:Real}}}
    i::TI
    bump::TB
    lower::TL
    upper::TL
    function ChartBoxPatch(
            i::TI, bump::TB, lower::TL, upper::TL
        ) where {TI, TB, TL <: Union{Real, AbstractVector{<:Real}}}
        length(lower) == length(upper) || throw(
            DimensionMismatch(
                "Corners of the box have different lengths ($(length(lower)) and $(length(upper))).",
            ),
        )
        return new{TI, TB, TL}(i, bump, lower, upper)
    end
end

_chart_patch_dimension(patch::ChartQuadraturePatch) = length(first(patch.coordinates))
_chart_patch_dimension(patch::ChartBoxPatch) = length(patch.lower)

function _check_chart_patch_dimension(M::AbstractManifold, patch)
    n = _chart_patch_dimension(patch)
    n == manifold_dimension(M) || throw(
        DimensionMismatch(
            "Patch in chart $(patch.i) has $n coordinates, but the manifold has dimension $(manifold_dimension(M)).",
        ),
    )
    return nothing
end

# Value of the partition of unity function `bump_i(p) / ∑_j bump_j(p)` of `patch` at `p`,
# where `patch` is one of `patches`. The sum is only evaluated where `bump_i(p) > 0`, so it is
# positive whenever the result is used.
function _partition_of_unity_weight(patches, patch, p)
    b = patch.bump(p)
    iszero(b) && return zero(b) / one(b)
    return b / sum(q -> q.bump(p), patches)
end

@doc raw"""
    partition_of_unity_quadrature(M::AbstractManifold, A::AbstractAtlas{ℝ}, patches)

Construct a [`ManifoldQuadrature`](@ref) on `M` from Euclidean quadrature rules in charts of
the atlas `A`, given by a tuple or vector of [`ChartQuadraturePatch`](@ref)es.

Each patch ``i`` has a nonnegative function ``b_i \colon \mathcal M \to \mathbb{R}_{\geq 0}``
that can be used to define a partition of unity ``χ_i(p) = b_i(p) / \sum_j b_j(p)``,
so the bumps need to be defined in such way that their sum is positive for each `p` in `M`.
Then the integral can be calculated as
```math
\int_{\mathcal M} f \,\mathrm{d}V
= \sum_i \int_{\mathbb{R}^d} f(φ_i^{-1}(a))\, χ_i(φ_i^{-1}(a)) \sqrt{\lvert\det g_i(a)\rvert} \,\mathrm{d}a,
```
where ``φ_i`` is the chart of patch ``i`` and ``g_i`` the matrix of the metric in that chart.
A node ``a`` of patch ``i`` with Euclidean weight ``v`` becomes the point
``p = φ_i^{-1}(a)`` with weight ``v χ_i(p) \sqrt{\lvert\det g_i(a)\rvert}``.
Points with zero weight are dropped.

The charts have to provide [`get_point`](@ref) and [`log_local_metric_density`](@ref).
"""
function partition_of_unity_quadrature(
        M::AbstractManifold,
        A::AbstractAtlas{ℝ},
        patches::Union{Tuple{Vararg{ChartQuadraturePatch}}, AbstractVector{<:ChartQuadraturePatch}},
    )
    rules = map(patch -> _partition_of_unity_quadrature(M, A, patches, patch), patches)
    return ManifoldQuadrature(mapreduce(first, vcat, rules), mapreduce(last, vcat, rules))
end

function _partition_of_unity_quadrature(
        M::AbstractManifold, A::AbstractAtlas{ℝ}, patches, patch::ChartQuadraturePatch
    )
    _check_chart_patch_dimension(M, patch)
    points = [get_point(M, A, patch.i, a) for a in patch.coordinates]
    weights = map(patch.coordinates, patch.weights, points) do a, v, p
        χ = _partition_of_unity_weight(patches, patch, p)
        return v * χ * exp(log_local_metric_density(M, A, patch.i, a))
    end
    nonzero = findall(!iszero, weights)
    return points[nonzero], weights[nonzero]
end

@doc raw"""
    PartitionOfUnityIntegral{TA<:AbstractAtlas{ℝ},TP,TAlg} <: AbstractIntegrationMethod

Integrate over a manifold by solving one Euclidean integral per box in a chart of the atlas
`A`, given by a tuple or vector of [`ChartBoxPatch`](@ref)es, using the algorithm `algorithm`
from [Integrals.jl](https://docs.sciml.ai/Integrals/stable/solvers/IntegralSolvers/).
Using this type requires loading `Integrals.jl`.

Each patch ``i`` has a nonnegative function ``b_i \colon \mathcal M \to \mathbb{R}_{\geq 0}``
that can be used to define a partition of unity ``χ_i(p) = b_i(p) / \sum_j b_j(p)``,
so the bumps need to be defined in such way that their sum is positive for each `p` in `M`.
Then the integral can be calculated as
```math
\int_{\mathcal M} f \,\mathrm{d}V
= \sum_i \int_{B_i} f(φ_i^{-1}(a))\, χ_i(φ_i^{-1}(a)) \sqrt{\lvert\det g_i(a)\rvert} \,\mathrm{d}a,
```
where ``B_i`` is the box of patch ``i``, ``φ_i`` its chart and ``g_i`` the matrix of the
metric in that chart.

Keyword arguments of [`integrate`](@ref), such as `abstol`, `reltol` and `maxiters`, are
passed to `solve` for each patch.

The charts have to provide [`get_point`](@ref) and [`log_local_metric_density`](@ref).

# Constructor

    PartitionOfUnityIntegral(A::AbstractAtlas{ℝ}, patches, algorithm)
"""
struct PartitionOfUnityIntegral{
        TA <: AbstractAtlas{ℝ},
        TP <: Union{Tuple{Vararg{ChartBoxPatch}}, AbstractVector{<:ChartBoxPatch}},
        TAlg,
    } <: AbstractIntegrationMethod
    atlas::TA
    patches::TP
    algorithm::TAlg
end
