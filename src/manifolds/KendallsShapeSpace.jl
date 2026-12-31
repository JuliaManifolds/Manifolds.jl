@doc raw"""
    KendallsShapeSpace{T} <: AbstractDecoratorManifold{ℝ}

Kendall's shape space, defined as quotient of a [`KendallsPreShapeSpace`](@ref)
(represented by n×k matrices) modulo column wise application of a single rotation.

The space can be interpreted as tuples of ``k`` points in ``ℝ^n`` up to simultaneous
translation and scaling and rotation of all points [Kendall:1984](@cite)[Kendall:1989](@cite).

# Constructor

    KendallsShapeSpace(n::Int, k::Int; parameter::Symbol=:type)

# References

[Kendall:1984](@cite), [Kendall:1989](@cite)
"""
struct KendallsShapeSpace{T} <: AbstractDecoratorManifold{ℝ}
    size::T
end

function KendallsShapeSpace(n::Int, k::Int; parameter::Symbol = :type)
    (n < 1 || k < 2) && throw(
        DomainError(
            (n, k),
            "Kendall's shape spaces need a positive dimension n and at least k = 2 landmarks, but n and k were $(n) and $(k).",
        ),
    )
    size = wrap_type_parameter(parameter, (n, k))
    return KendallsShapeSpace{typeof(size)}(size)
end

#
# A small internal function, given two shapes p, q as matrices (n,k) with columns of points,
# find the best alignment (without mirroring) to rotate q to p; this is done by
# the closed form solution of the orthogonal Procrustes problem – and a careful check to avoid that we mirror points.
#
function _optimal_alignment(::KendallsShapeSpace, p, q)
    Xmul = p * transpose(q)
    F = svd(Xmul)
    L = size(Xmul)[2]
    UVt = F.U * F.Vt
    Ostar = det(UVt) ≥ 0 ? UVt : F.U * Diagonal([i < L ? 1 : -1 for i in 1:L]) * F.Vt
    return convert(typeof(Xmul), Ostar)
end


@doc raw"""
    get_total_space(::KendallsShapeSpace)

Return the total space of the [`KendallsShapeSpace`](@ref) manifold, which is the
[`KendallsPreShapeSpace`](@ref) manifold.
"""
get_total_space(::KendallsShapeSpace)
function get_total_space(::KendallsShapeSpace{TypeParameter{Tuple{n, k}}}) where {n, k}
    return KendallsPreShapeSpace(n, k)
end
function get_total_space(M::KendallsShapeSpace{Tuple{Int, Int}})
    n, k = get_parameter(M.size)
    return KendallsPreShapeSpace(n, k; parameter = :field)
end

function distance(M::KendallsShapeSpace, p, q)
    rot_q = _optimal_alignment(M, p, q) * q
    return distance(get_embedding(M), p, rot_q)
end

"""
    exp(M::KendallsShapeSpace, p, X)

Compute the exponential map on [`KendallsShapeSpace`](@ref) `M`.
See [GuiguiMaignantTroouvePennec:2021](@cite) for discussion about its computation.

"""
exp(M::KendallsShapeSpace, p, X)

function exp!(M::KendallsShapeSpace, q, p, X)
    Xh = horizontal_component(M, p, X)
    return exp!(get_embedding(M), q, p, Xh)
end

embed(::KendallsShapeSpace, p) = p
embed(::KendallsShapeSpace, p, X) = X

"""
    get_embedding(M::KendallsShapeSpace)

Get the manifold in which [`KendallsShapeSpace`](@ref) `M` is embedded, i.e.
[`KendallsPreShapeSpace`](@ref) of matrices of the same shape.
"""
get_embedding(::KendallsShapeSpace)

function get_embedding(::KendallsShapeSpace{TypeParameter{Tuple{n, k}}}) where {n, k}
    return KendallsPreShapeSpace(n, k)
end
function get_embedding(M::KendallsShapeSpace{Tuple{Int, Int}})
    n, k = get_parameter(M.size)
    return KendallsPreShapeSpace(n, k; parameter = :field)
end

function ManifoldsBase.get_embedding_type(::KendallsShapeSpace)
    return ManifoldsBase.IsometricallyEmbeddedManifoldType()
end

metric(::KendallsShapeSpace) = EuclideanMetric()

"""
    horizontal_component(::KendallsShapeSpace, p, X)

Compute the horizontal component of tangent vector `X` at `p` on [`KendallsShapeSpace`](@ref)
`M`. See [GuiguiMaignantTroouvePennec:2021](@cite), Section 2.3 for details.
"""
horizontal_component(::KendallsShapeSpace, p, X)

function horizontal_component!(::KendallsShapeSpace, Y, p, X)
    B = p * transpose(p)
    n, k = size(p)
    if rank(B) < n
        # remove the projection onto the vertical space, spanned by (e_j e_i^T - e_i e_j^T) p
        V = zeros(promote_type(eltype(p), eltype(X)), n * k, div(n * (n - 1), 2))
        L = LinearIndices(p)
        c = 0
        for i in 1:n, j in (i + 1):n
            c += 1
            for l in 1:k
                V[L[i, l], c] = -p[j, l]
                V[L[j, l], c] = p[i, l]
            end
        end
        Y .= X .- reshape(V * (V \ vec(X)), n, k)
        return Y
    end
    C = X * transpose(p) - p * transpose(X)
    A = _sylvc(B, B, C)
    Y .= X .- A * p
    return Y
end

function inner(M::KendallsShapeSpace, p, X, Y)
    Xh = horizontal_component(M, p, X)
    Yh = horizontal_component(M, p, Y)
    return inner(get_embedding(M), p, Xh, Yh)
end

@doc raw"""
    isapprox(M::KendallsShapeSpace, p, X, Y; kwargs...)

Test whether two tangent vectors `X`, `Y` at `p` on the [`KendallsShapeSpace`](@ref) `M` are (approximately)
the same, that is whether ``\lVert X - Y \rVert_p \approx 0`` with the classical `isapprox`.
The `kwargs...` are passed on to this; `atol` defaults to `sqrt(max_eps(X, Y))`.
"""
isapprox(::KendallsShapeSpace, ::Any, ::Any, ::Any)

@doc raw"""
    isapprox(M::KendallsShapeSpace, p, q; kwargs...)

Test whether two points `p`, `q` on the [`KendallsShapeSpace`](@ref) `M` are (approximately) the same.
Since this is a quotient manifold, the test is performed by checking their distance if they are
not equal, that is ``d_{\mathcal M}(p,q) \approx 0`` with the classical `isapprox`.
The `kwargs...` are passed on to this; `atol` defaults to `sqrt(max_eps(p, q))`.
"""
isapprox(::KendallsShapeSpace, ::Any, ::Any)

function _isapprox(M::KendallsShapeSpace, p, X, Y; atol = sqrt(max_eps(X, Y)), kwargs...)
    return isapprox(norm(M, p, X - Y), 0; atol = atol, kwargs...)
end
function _isapprox(M::KendallsShapeSpace, p, q; atol = sqrt(max_eps(p, q)), kwargs...)
    return p == q || isapprox(distance(M, p, q), 0; atol = atol, kwargs...)
end

"""
    is_flat(::KendallsShapeSpace)

Return false. [`KendallsShapeSpace`](@ref) is not a flat manifold.
"""
is_flat(M::KendallsShapeSpace) = false

"""
    log(M::KendallsShapeSpace, p, q)

Compute the logarithmic map on [`KendallsShapeSpace`](@ref) `M`.
See the [`exp`](@ref exp(::KendallsShapeSpace, ::Any, ::Any))onential map for more details.
"""
log(M::KendallsShapeSpace, p, q)

function log!(M::KendallsShapeSpace, X, p, q)
    rot_q = _optimal_alignment(M, p, q) * q
    return log!(get_embedding(M), X, p, rot_q)
end

@doc raw"""
    manifold_dimension(M::KendallsShapeSpace)

Return the dimension of the [`KendallsShapeSpace`](@ref) manifold `M`. The dimension is
given by ``n(k - 1) - 1 - n(n - 1)/2`` in the typical case where ``k \geq n+1``, and
``(k + 1)(k - 2) / 2`` otherwise. See [Kendall:1984](@cite) for a discussion of the
over-dimensioned case.
"""
function manifold_dimension(M::KendallsShapeSpace)
    n, k = get_parameter(M.size)
    if k < n + 1 # over-dimensioned case
        return div((k + 1) * (k - 2), 2)
    else
        return n * (k - 1) - 1 - div(n * (n - 1), 2)
    end
end

@doc raw"""
    mean(
        M::KendallsShapeSpace,
        x::AbstractVector,
        w::AbstractWeights,
        ::ExtrinsicEstimation{EfficientEstimator},
    )

Compute the extrinsic mean of shapes `x` of landmarks in one or two dimensions. Shapes of
landmarks on a line form a sphere. Planar shapes are treated as points of a complex projective
space, see [`mean`](@ref mean(::AbstractProjectiveSpace, ::AbstractVector, ::AbstractWeights, ::ExtrinsicEstimation{EfficientEstimator})).
The result does not depend on the choice of representatives of points.

Landmarks in more than two dimensions are not supported and an `ArgumentError` is thrown for them.
"""
mean(::KendallsShapeSpace, ::AbstractVector, ::AbstractWeights, ::ExtrinsicEstimation{EfficientEstimator})
function Statistics.mean!(
        M::KendallsShapeSpace, y, x::AbstractVector{<:AbstractMatrix}, w::AbstractWeights,
        ::ExtrinsicMean;
        kwargs...,
    )
    n = get_parameter(M.size)[1]
    n == 1 && return project!(M, y, _arithmetic_mean(x, w))
    n == 2 || return _no_extrinsic_mean(M)
    z, _ = _leading_eigenvectors(_sum_projectors(map(p -> complex.(p[1, :], p[2, :]), x), w), 1)
    @views y[1, :] .= real.(z[:, 1])
    @views y[2, :] .= imag.(z[:, 1])
    return y
end

function norm(M::KendallsShapeSpace, p, X)
    Xh = horizontal_component(M, p, X)
    return norm(get_embedding(M), p, Xh)
end

function project!(M::KendallsShapeSpace, q, p)
    return project!(get_embedding(M), q, p)
end

function project!(M::KendallsShapeSpace, Y, p, X)
    project!(get_embedding(M), Y, p, X)
    horizontal_component!(M, Y, p, Y)
    return Y
end

@doc raw"""
    rand(::KendallsShapeSpace; vector_at=nothing)

When `vector_at` is `nothing`, return a random point `x` on the [`KendallsShapeSpace`](@ref)
manifold `M` by generating a random point in the embedding.

When `vector_at` is not `nothing`, return a random vector from the tangent space
with mean zero and standard deviation `σ`.
"""
rand(::KendallsShapeSpace; σ::Real = 1.0)

function Random.rand!(
        rng::AbstractRNG, M::KendallsShapeSpace, pX;
        vector_at = nothing, σ::Real = one(eltype(pX)),
    )
    rand!(rng, get_embedding(M), pX; vector_at = vector_at, σ = σ)
    vector_at === nothing || horizontal_component!(M, pX, vector_at, pX)
    return pX
end

function Base.show(io::IO, ::KendallsShapeSpace{TypeParameter{Tuple{n, k}}}) where {n, k}
    return print(io, "KendallsShapeSpace($n, $k)")
end
function Base.show(io::IO, M::KendallsShapeSpace{Tuple{Int, Int}})
    n, k = get_parameter(M.size)
    return print(io, "KendallsShapeSpace($n, $k; parameter=:field)")
end
