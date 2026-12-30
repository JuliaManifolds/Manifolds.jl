@doc raw"""
    Grassmann{𝔽, T} <: AbstractDecoratorManifold{𝔽}

The Grassmann manifold ``\mathrm{Gr}(n,k)`` consists of all subspaces spanned by ``k`` linear independent
vectors ``𝔽^n``, where ``𝔽  ∈ \{ℝ, ℂ\}`` is either the real- (or complex-) valued vectors.
This yields all ``k``-dimensional subspaces of ``ℝ^n`` for the real-valued case and all ``2k``-dimensional subspaces
of ``ℂ^n`` for the second.

The manifold can be represented as

````math
\mathrm{Gr}(n,k) := \bigl\{ \operatorname{span}(p) : p ∈ 𝔽^{n×k}, p^\mathrm{H}p = I_k\},
````

where ``⋅^{\mathrm{H}}`` denotes the complex conjugate transpose or Hermitian and
``I_k`` is the ``k×k`` identity matrix. This means, that the columns of ``p``
form an unitary basis of the subspace, that is a point on
``\operatorname{Gr}(n,k)``, and hence the subspace can actually be represented by
a whole equivalence class of representers.
Another interpretation is, that

````math
\mathrm{Gr}(n,k) = \mathrm{St}(n,k) / \operatorname{O}(k),
````

i.e the Grassmann manifold is the quotient of the [`Stiefel`](@ref) manifold and
the orthogonal group ``\operatorname{O}(k)`` of orthogonal ``k×k`` matrices.
Note that it doesn't matter whether we start from the Euclidean or canonical metric
on the Stiefel manifold, the resulting quotient metric on Grassmann is the same.

The tangent space at a point (subspace) ``p`` is given by

````math
T_p\mathrm{Gr}(n,k) = \bigl\{ X ∈ 𝔽^{n×k} : p^{\mathrm{H}}X = 0_{k} \bigr\},
````

where ``0_k`` is the ``k×k`` zero matrix.
Note that this is a subspace (called the horizontal space) of the tangent space of the
[`Stiefel`](@ref) manifold, whose tangent space requires ``p^{\mathrm{H}}X = -p^{\mathrm{H}}X``,
which is here fulfilled for all ``X`` automatically, even for any “rotated basis” ``pQ``, ``Q ∈ \operatorname{O}(k)``

Note that a point ``p ∈ \operatorname{Gr}(n,k)`` might be represented by
different matrices (i.e. matrices with unitary column vectors that span
the same subspace).

Points can also be represented as orthogonal projectors, where

```math
\operatorname{Gr}(n,k) := \bigl\{ p \in \mathbb 𝔽^{n×n} : p = p^{\mathrm{H}, p^2 = p, \operatorname{rank}(p) = k\},
```

with tangent space

```math
T_p\mathrm{Gr}(n,k) = \bigl\{
X ∈ \mathbb 𝔽^{n×n} : X=X^{\mathrm{H}} \text{ and } X = pX+Xp \bigr\},
```

see also [`ProjectorPoint`](@ref) and [`ProjectorTangentVector`](@ref).

The manifold is named after
[Hermann G. Graßmann](https://en.wikipedia.org/wiki/Hermann_Grassmann) (1809-1877).

A good overview can be found in[BendokatZimmermannAbsil:2020](@cite).

# Constructor

    Grassmann(n, k, field=ℝ, parameter::Symbol=:type)

Generate the Grassmann manifold ``\operatorname{Gr}(n,k)``, where the real-valued
case `field=ℝ` is the default.
"""
struct Grassmann{𝔽, T} <: AbstractDecoratorManifold{𝔽}
    size::T
end

#
# Generic functions independent of the representation of points
#
function Grassmann(n::Int, k::Int, field::AbstractNumbers = ℝ; parameter::Symbol = :type)
    0 <= k <= n || throw(
        DomainError(
            (n, k),
            "The number of columns k of a Grassmann manifold must satisfy 0 ≤ k ≤ n, but n and k were $(n) and $(k).",
        ),
    )
    size = wrap_type_parameter(parameter, (n, k))
    return Grassmann{field, typeof(size)}(size)
end

@doc raw"""
    GrassmannAtlas()

The standard atlas of the real Grassmann manifold ``\mathrm{Gr}(n,k)``. Its
``\binom{n}{k}`` charts are indexed by ordered tuples `i` of `k` row indices.
The chart indexed by `i` contains the subspaces whose corresponding `k`-by-`k`
minor in the rows `i` is invertible.

For a Stiefel representative `p`, let `pᵢ` denote this minor and let `j` be
the complementary row indices. The coordinate map is

````math
\varphi_i([p]) = \operatorname{vec}\left((p p_i^{-1})_j\right).
````

Its inverse inserts the reshaped coordinates into the rows `j`, inserts the
identity into the rows `i`, and orthonormalizes the resulting matrix.

The construction is similar to the one presented in [UsevichMarkovsky:2014](@cite).
"""
struct GrassmannAtlas <: AbstractAtlas{ℝ} end

function allocation_promotion_function(::Grassmann{ℂ}, f, args::Tuple)
    return complex
end

@doc raw"""
    change_representer(M::Grassmann, ::EuclideanMetric, p, X)

Change `X` to the corresponding representer of a cotangent vector at `p`.
Since the [`Grassmann`](@ref) manifold `M` is isometrically embedded, this is the identity.
"""
change_representer(::Grassmann, ::EuclideanMetric, ::Any, ::Any)

function change_representer!(M::Grassmann, Y, ::EuclideanMetric, p, X)
    copyto!(M, Y, p, X)
    return Y
end

@doc raw"""
    change_metric(M::Grassmann, ::EuclideanMetric, p, X)

Change `X` to the corresponding vector with respect to the metric of the [`Grassmann`](@ref) `M`,
which is just the identity, since the manifold is isometrically embedded.
"""
change_metric(M::Grassmann, ::EuclideanMetric, ::Any, ::Any)

function change_metric!(::Grassmann, Y, ::EuclideanMetric, p, X)
    copyto!(Y, X)
    return Y
end

@doc raw"""
    injectivity_radius(M::Grassmann)
    injectivity_radius(M::Grassmann, p)

Return the injectivity radius on the [`Grassmann`](@ref) `M`, which is ``\frac{π}{2}``.
"""
injectivity_radius(::Grassmann) = π / 2
injectivity_radius(::Grassmann, p) = π / 2
injectivity_radius(::Grassmann, ::AbstractRetractionMethod) = π / 2
injectivity_radius(::Grassmann, p, ::AbstractRetractionMethod) = π / 2

@doc raw"""
    isapprox(M::Grassmann, p, X, Y; kwargs...)

Test whether two tangent vectors `X`, `Y` at `p` on the [`Grassmann`](@ref) manifold `M` are (approximately)
the same, that is whether ``\lVert X - Y \rVert_p \approx 0`` with the classical `isapprox`.
The `kwargs...` are passed on to this; `atol` defaults to `sqrt(max_eps(X, Y))`.
"""
isapprox(::Grassmann, ::Any, ::Any, ::Any)

@doc raw"""
    isapprox(M::Grassmann, p, q; kwargs...)

Test whether two points `p`, `q` on the [`Grassmann`](@ref) manifold `M` are (approximately) the same.
Since this is a quotient manifold, the test is performed by checking their distance if they are
not equal, that is ``d_{\mathcal M}(p,q) \approx 0`` with the classical `isapprox`.
The `kwargs...` are passed on to this; `atol` defaults to `sqrt(max_eps(p, q))`.
"""
isapprox(::Grassmann, ::Any, ::Any)

function _isapprox(M::Grassmann, p, X, Y; atol = sqrt(max_eps(X, Y)), kwargs...)
    return isapprox(norm(M, p, X - Y), 0; atol = atol, kwargs...)
end
function _isapprox(M::Grassmann, p, q; atol = sqrt(max_eps(p, q)), kwargs...)
    return p == q || isapprox(distance(M, p, q), 0; atol = atol, kwargs...)
end

"""
    is_flat(M::Grassmann)

Return true if [`Grassmann`](@ref) `M` is one-dimensional.
"""
is_flat(M::Grassmann) = manifold_dimension(M) == 1

@doc raw"""
    manifold_dimension(M::Grassmann)

Return the dimension of the [`Grassmann`](@ref)`(n,k,𝔽)` manifold `M`, i.e.

````math
\dim \operatorname{Gr}(n,k) = k(n-k) \dim_ℝ 𝔽,
````

where ``\dim_ℝ 𝔽`` is the [`real_dimension`](@extref `ManifoldsBase.real_dimension-Tuple{ManifoldsBase.AbstractNumbers}`) of `𝔽`.
"""
function manifold_dimension(M::Grassmann{𝔽}) where {𝔽}
    n, k = get_parameter(M.size)
    return k * (n - k) * real_dimension(𝔽)
end

"""
    mean(
        M::Grassmann,
        x::AbstractVector,
        [w::AbstractWeights,]
        method = GeodesicInterpolationWithinRadius(π/4);
        kwargs...,
    )

Compute the Riemannian [`mean`](@ref mean(M::AbstractManifold, args...)) of `x` using
[`GeodesicInterpolationWithinRadius`](@extref `ManifoldsBase.GeodesicInterpolationWithinRadius`).
"""
mean(::Grassmann, ::Any...)

@doc raw"""
    mean(
        M::Grassmann,
        x::AbstractVector,
        w::AbstractWeights,
        ::ExtrinsicEstimation{EfficientEstimator},
    )

Compute the extrinsic mean of `x`, where a point `p` is embedded as the orthogonal projector
``pp^{\mathrm{H}}`` on the subspace it represents. The result is spanned by the leading
eigenvectors of the weighted mean of these projectors. It does not depend on the choice of
representatives of points.
"""
mean(::Grassmann, ::AbstractVector, ::AbstractWeights, ::ExtrinsicEstimation{EfficientEstimator})
function Statistics.mean!(
        ::Grassmann, y, x::AbstractVector{<:AbstractMatrix}, w::AbstractWeights, ::ExtrinsicMean;
        kwargs...,
    )
    q, _ = _leading_eigenvectors(_sum_projectors(x, w), size(first(x), 2))
    return copyto!(y, q)
end

function default_approximation_method(::Grassmann, ::typeof(mean))
    return GeodesicInterpolationWithinRadius(π / 4)
end

@doc raw"""
    get_total_space(::Grassmann)

Return the total space of the [`Grassmann`](@ref) manifold, which is the corresponding Stiefel manifold,
independent of whether the points are represented already in the total space or as [`ProjectorPoint`](@ref)s.
"""
function get_total_space(::Grassmann{𝔽, TypeParameter{Tuple{n, k}}}) where {n, k, 𝔽}
    return Stiefel(n, k, 𝔽)
end
function get_total_space(M::Grassmann{𝔽, Tuple{Int, Int}}) where {𝔽}
    n, k = get_parameter(M.size)
    return Stiefel(n, k, 𝔽; parameter = :field)
end

#
# Representer specific implementations in their corresponding subfiles
#
include("GrassmannStiefel.jl")
include("GrassmannProjector.jl")

#
# Quotient structure Stiefel and Projectors
#
#
# Conversions
#
@doc raw"""
    convert(::Type{ProjectorPoint}, p::AbstractMatrix)

Convert a point `p` on [`Stiefel`](@ref) that also represents a point (i.e. subspace) on [`Grassmann`](@ref)
to a projector representation of said subspace, i.e. compute the [`canonical_project!`](@ref)
for

```math
  π^{\mathrm{SG}}(p) = pp^{\mathrm{T}}.
```
"""
convert(::Type{ProjectorPoint}, p::AbstractMatrix) = ProjectorPoint(p * p')
@doc raw"""
    convert(::Type{ProjectorPoint}, ::StiefelPoint)

Convert a point `p` on [`Stiefel`](@ref) that also represents a point (i.e. subspace) on [`Grassmann`](@ref)
to a projector representation of said subspace, i.e. compute the [`canonical_project!`](@ref)
for

```math
  π^{\mathrm{SG}}(p) = pp^{\mathrm{T}}.
```
"""
convert(::Type{ProjectorPoint}, p::StiefelPoint) = ProjectorPoint(p.value * p.value')

"""
    default_retraction_method(M::Grassmann)
    default_retraction_method(M::Grassmann, ::Type{StiefelPoint})
    default_retraction_method(M::Grassmann, ::Type{ProjectorPoint})

Return `ExponentialRetraction` as the default on the [`Grassmann`](@ref) manifold
for both representations.
"""
default_retraction_method(::Grassmann) = ExponentialRetraction()

"""
    default_vector_transport_method(M::Grassmann)

Return the default vector transport method for the [`Grassmann`](@ref) manifold,
which is `ParallelTransport``()`.
"""
default_vector_transport_method(::Grassmann) = ParallelTransport()

function _grassmann_chart_rows(M::Grassmann, i::AbstractVector)
    n, k = get_parameter(M.size)
    rows = collect(i)
    if length(rows) != k || !all(row -> 1 <= row <= n, rows) || length(unique(rows)) != k
        throw(ArgumentError("A Grassmann chart index must contain $k distinct row indices in 1:$n."))
    end
    return rows
end

function _grassmann_chart_complement(M::Grassmann, i::AbstractVector)
    n, _ = get_parameter(M.size)
    return setdiff(collect(1:n), _grassmann_chart_rows(M, i))
end

@doc raw"""
    inner(M::Grassmann, A::GrassmannAtlas, i::AbstractVector, a, Xc, Yc)

Compute the Riemannian inner product of coordinate vectors `Xc` and `Yc` at
coordinates `a` in the chart `i` of the standard [`GrassmannAtlas`](@ref).
Writing `Z = reshape(a, n-k, k)`, `U = reshape(Xc, n-k, k)`,
`V = reshape(Yc, n-k, k)`, and `G = I + ZᵀZ`, the formula is

````math
g_Z(U,V) = \operatorname{tr}\left(G^{-1} U^\mathsf{T}
\left(I - ZG^{-1}Z^\mathsf{T}\right)V\right).
````
"""
function inner(M::Grassmann{ℝ}, ::GrassmannAtlas, i::AbstractVector, a, Xc, Yc)
    _grassmann_chart_rows(M, i)
    n, k = get_parameter(M.size)
    coordinate_dimension = k * (n - k)
    length(a) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension chart coordinates."))
    length(Xc) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension vector coordinates."))
    length(Yc) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension vector coordinates."))
    Z = reshape(a, n - k, k)
    U = reshape(Xc, n - k, k)
    V = reshape(Yc, n - k, k)
    G = I + transpose(Z) * Z
    return dot(U / G, V - Z * (G \ (transpose(Z) * V)))
end

@doc raw"""
    affine_connection!(M::Grassmann, Zc, A::GrassmannAtlas, i, a, Xc, Yc)

Store the Levi-Civita covariant derivative of `Yc` in direction `Xc` in
`Zc`, using the standard [`GrassmannAtlas`](@ref). Writing
`Z = reshape(a, n-k, k)`, `U = reshape(Xc, n-k, k)`,
`V = reshape(Yc, n-k, k)`, and `G = I + ZᵀZ`, the coordinate expression is

````math
\nabla_U V = -UG^{-1}Z^\mathsf{T}V - VG^{-1}Z^\mathsf{T}U.
````
"""
function affine_connection!(M::Grassmann{ℝ}, Zc, ::GrassmannAtlas, i::AbstractVector, a, Xc, Yc)
    _grassmann_chart_rows(M, i)
    n, k = get_parameter(M.size)
    coordinate_dimension = k * (n - k)
    length(a) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension chart coordinates."))
    length(Xc) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension vector coordinates."))
    length(Yc) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension vector coordinates."))
    length(Zc) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension output coordinates."))
    Z = reshape(a, n - k, k)
    U = reshape(Xc, n - k, k)
    V = reshape(Yc, n - k, k)
    G = I + transpose(Z) * Z
    Zc .= vec(-(U * (G \ (transpose(Z) * V)) + V * (G \ (transpose(Z) * U))))
    return Zc
end

@doc raw"""
    det_local_metric(M::Grassmann, A::GrassmannAtlas, i::AbstractVector, a)

Return the determinant of the local metric in the standard
[`GrassmannAtlas`](@ref) at coordinates `a` in chart `i`. Writing
`Z = reshape(a, n-k, k)`, it is given by

````math
\det g_Z = \det\left(I_k + Z^\mathsf{T}Z\right)^{-n},
````

see [`log_local_metric_density`](@ref log_local_metric_density(::Grassmann{ℝ}, ::GrassmannAtlas, ::AbstractVector, ::Any))
for a derivation.
"""
function det_local_metric(M::Grassmann{ℝ}, A::GrassmannAtlas, i::AbstractVector, a)
    return exp(2 * log_local_metric_density(M, A, i, a))
end

@doc raw"""
    log_local_metric_density(M::Grassmann, A::GrassmannAtlas, i::AbstractVector, a)

Return the logarithm of the metric density ``\sqrt{\det g_Z}`` in the standard
[`GrassmannAtlas`](@ref) at coordinates `a` in chart `i`. Writing
`Z = reshape(a, n-k, k)`, it is given by

````math
\log \sqrt{\det g_Z} = -\frac{n}{2} \log\det\left(I_k + Z^\mathsf{T}Z\right).
````

# Derivation

Let ``G = I_k + Z^\mathsf{T}Z`` and ``H = I_{n-k} + ZZ^\mathsf{T}``. The push-through identity
``Z G^{-1} = H^{-1} Z`` gives ``I_{n-k} - ZG^{-1}Z^\mathsf{T} = I_{n-k} - H^{-1}ZZ^\mathsf{T} = H^{-1}``,
so the metric from [`inner`](@ref inner(::Grassmann{ℝ}, ::GrassmannAtlas, ::AbstractVector, ::Any, ::Any, ::Any))
reads

````math
g_Z(U,V) = \operatorname{tr}\left(G^{-1} U^\mathsf{T} H^{-1} V\right)
= \operatorname{vec}(U)^\mathsf{T} \left(G^{-1} \otimes H^{-1}\right) \operatorname{vec}(V),
````

using ``\operatorname{tr}(A^\mathsf{T}B) = \operatorname{vec}(A)^\mathsf{T}\operatorname{vec}(B)``,
``\operatorname{vec}(H^{-1} V G^{-1}) = (G^{-1} \otimes H^{-1})\operatorname{vec}(V)``, and
the symmetry of ``G``. The matrix of the metric in the coordinates `a = vec(Z)` is
therefore the Kronecker product ``G^{-1} \otimes H^{-1}`` of a ``k×k`` and an
``(n-k)×(n-k)`` matrix, whose determinant is ``\det(G)^{-(n-k)}\det(H)^{-k}``. By the
[Weinstein–Aronszajn identity](https://en.wikipedia.org/wiki/Weinstein%E2%80%93Aronszajn_identity)
``\det(I_{n-k} + ZZ^\mathsf{T}) = \det(I_k + Z^\mathsf{T}Z)``, that is ``\det H = \det G``,
hence ``\det g_Z = \det(G)^{-n}``.
"""
function log_local_metric_density(M::Grassmann{ℝ}, ::GrassmannAtlas, i::AbstractVector, a)
    _grassmann_chart_rows(M, i)
    n, k = get_parameter(M.size)
    coordinate_dimension = k * (n - k)
    length(a) == coordinate_dimension || throw(DimensionMismatch("Expected $coordinate_dimension chart coordinates."))
    Z = reshape(a, n - k, k)
    return -n * logdet(I + transpose(Z) * Z) / 2
end

@doc raw"""
    inverse_chart_injectivity_radius(M::Grassmann, A::GrassmannAtlas, i)

Return the injectivity radius of an affine chart in the standard
[`GrassmannAtlas`](@ref), which is infinite.
"""
function inverse_chart_injectivity_radius(M::Grassmann{ℝ}, ::GrassmannAtlas, i::AbstractVector)
    return Inf
end
