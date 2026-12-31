@doc raw"""
    Spectrahedron{T} <: AbstractDecoratorManifold{ℝ}

The Spectrahedron manifold, also known as the set of correlation matrices (symmetric
positive semidefinite matrices) of rank ``k`` with unit trace.

````math
\begin{aligned}
\mathcal S(n,k) =
\bigl\{p ∈ ℝ^{n×n}\ \big|\ &a^\mathrm{T}pa \geq 0 \text{ for all } a ∈ ℝ^{n},\\
&\operatorname{tr}(p) = \sum_{i=1}^n p_{ii} = 1,\\
&\text{and } p = qq^{\mathrm{T}} \text{ for } q \in  ℝ^{n×k}
\text{ with } \operatorname{rank}(p) = \operatorname{rank}(q) = k
\bigr\}.
\end{aligned}
````

This manifold is working solely on the matrices ``q``. Note that this ``q`` is not unique,
indeed for any orthogonal matrix ``A`` we have ``(qA)(qA)^{\mathrm{T}} = qq^{\mathrm{T}} = p``,
so the manifold implemented here is the quotient manifold. The unit trace translates to
unit Frobenius norm of ``q``.


The tangent space at ``p``, denoted ``T_p\mathcal E(n,k)``, is also represented by matrices
``Y\in ℝ^{n×k}`` and reads as

````math
T_p\mathcal S(n,k) = \bigl\{
X ∈ ℝ^{n×n}\,|\,X = qY^{\mathrm{T}} + Yq^{\mathrm{T}}
\text{ with } \operatorname{tr}(X) = \sum_{i=1}^{n}X_{ii} = 0
\bigr\}
````
endowed with the [`Euclidean`](@ref) metric from the embedding, i.e. from the ``ℝ^{n×k}``


This manifold was for example
investigated in [JourneeBachAbsilSepulchre:2010](@cite).

# Constructor

    Spectrahedron(n::Int, k::Int; parameter::Symbol=:type)

generates the manifold ``\mathcal S(n,k) \subset ℝ^{n×n}``.
"""
struct Spectrahedron{T} <: AbstractDecoratorManifold{ℝ}
    size::T
end

function Spectrahedron(n::Int, k::Int; parameter::Symbol = :type)
    1 <= k <= n || throw(
        DomainError(
            (n, k),
            "The rank k of a spectrahedron must satisfy 1 ≤ k ≤ n, but n and k were $(n) and $(k).",
        ),
    )
    size = wrap_type_parameter(parameter, (n, k))
    return Spectrahedron{typeof(size)}(size)
end

@doc raw"""
    check_point(M::Spectrahedron, q; kwargs...)

Check whether `q` is a valid representation of a point ``p=qq^{\mathrm{T}}`` on the [`Spectrahedron`](@ref) `M`.
This requires `q` to be a matrix of size `(N,K)` such that ``p`` is symmetric positive semidefinite
and has unit trace, i.e. ``q`` has to have unit Frobenius norm.
Since by construction ``p`` is symmetric and positive semidefinite, these two properties are not explicitly checked.
The tolerance for the unit trace can be set using the `kwargs...`.
"""
function check_point(M::Spectrahedron, q; kwargs...)
    fro_n = norm(q)
    if !isapprox(fro_n, 1.0; kwargs...)
        return DomainError(
            fro_n,
            "The point $(q) does not represent a point p=qq^T on $(M) since q has not Frobenius norm 1 (and hence p not unit trace).",
        )
    end
    return nothing
end

@doc raw"""
    check_vector(M::Spectrahedron, q, Y; kwargs...)

Check whether ``X = qY^{\mathrm{T}} + Yq^{\mathrm{T}}`` is a tangent vector to
``p=qq^{\mathrm{T}}`` on the [`Spectrahedron`](@ref) `M`,
i.e. after [`check_point`](@ref) of `q`, `Y` has to be of same dimension as `q`
and ``X`` has to be a symmetric matrix with zero trace.
The trace has to vanish up to `max(atol, 2 * rtol * norm(q) * norm(Y))`.
The relative tolerance `rtol` refers to the size of `X`; its default is the one of `isapprox`.
Note that symmetry of ``X`` holds by construction and is not explicitly checked.
"""
function check_vector(
        M::Spectrahedron, q, Y::T;
        atol::Real = sqrt(prod(representation_size(M))) * eps(real(float(number_eltype(T)))),
        rtol::Real = sqrt(eps(real(float(number_eltype(T))))),
        kwargs...,
    ) where {T}
    X = q * Y' + Y * q'
    n = tr(X)
    r = abs(n)
    if !(r <= atol || r <= 2 * rtol * norm(q) * norm(Y))
        return DomainError(
            n,
            "The vector $(X) is not a tangent to a point on $(M) (represented by $(q) and $(Y)), since its trace is nonzero.",
        )
    end
    return nothing
end

"""
    default_retraction_method(M::Spectrahedron)

Return [`ProjectionRetraction`](@extref `ManifoldsBase.ProjectionRetraction`) as the default retraction for the
[`Spectrahedron`](@ref) manifold.
"""
default_retraction_method(::Spectrahedron) = ProjectionRetraction()

"""
    default_vector_transport_method(M::Spectrahedron)

Return [`ProjectionTransport`](@extref `ManifoldsBase.ProjectionTransport`) as the default vector
transport for the [`Spectrahedron`](@ref) manifold.
"""
default_vector_transport_method(::Spectrahedron) = ProjectionTransport()

function get_embedding(::Spectrahedron{TypeParameter{Tuple{n, k}}}) where {n, k}
    return Euclidean(n, k)
end
function get_embedding(M::Spectrahedron{Tuple{Int, Int}})
    n, k = get_parameter(M.size)
    return Euclidean(n, k; parameter = :field)
end

function ManifoldsBase.get_embedding_type(::Spectrahedron)
    return ManifoldsBase.IsometricallyEmbeddedManifoldType()
end

metric(::Spectrahedron) = EuclideanMetric()

"""
    is_flat(::Spectrahedron)

Return false. [`Spectrahedron`](@ref) is not a flat manifold.
"""
is_flat(M::Spectrahedron) = false

@doc raw"""
    manifold_dimension(M::Spectrahedron)

returns the dimension of
[`Spectrahedron`](@ref) `M```=\mathcal S(n,k), n,k ∈ ℕ``, i.e.
````math
\dim \mathcal S(n,k) = nk - 1 - \frac{k(k-1)}{2}.
````
"""
function manifold_dimension(M::Spectrahedron)
    N, K = get_parameter(M.size)
    return N * K - 1 - div(K * (K - 1), 2)
end

@doc raw"""
    mean(
        M::Spectrahedron,
        x::AbstractVector,
        w::AbstractWeights,
        ::ExtrinsicEstimation{EfficientEstimator},
    )

Compute the extrinsic mean of `x`, where a point `q` is embedded as the matrix
``qq^{\mathrm{T}}``. The weighted mean of these matrices is approximated by a matrix of rank ``k``
given by its leading eigenvectors and scaled to trace one. The result does not depend on the
choice of representatives of points.
"""
mean(::Spectrahedron, ::AbstractVector, ::AbstractWeights, ::ExtrinsicEstimation{EfficientEstimator})
function Statistics.mean!(
        ::Spectrahedron, y, x::AbstractVector{<:AbstractMatrix}, w::AbstractWeights,
        ::ExtrinsicMean;
        kwargs...,
    )
    q, λ = _leading_eigenvectors(_sum_projectors(x, w), size(first(x), 2))
    q .*= sqrt.(max.(transpose(λ), 0))
    return copyto!(y, q ./ norm(q))
end

"""
    project(M::Spectrahedron, q)

project `q` onto the manifold [`Spectrahedron`](@ref) `M`, by normalizing w.r.t. the
Frobenius norm
"""
project(::Spectrahedron, ::Any)

project!(::Spectrahedron, r, q) = copyto!(r, q ./ norm(q))

"""
    project(M::Spectrahedron, q, Y)

Project `Y` onto the tangent space at `q`, i.e. row-wise onto the Spectrahedron manifold.
"""
project(::Spectrahedron, ::Any...)

function project!(::Spectrahedron, Z, q, Y)
    Y2 = Y - sum(q .* Y) * q
    Z .= Y2 - q * lyap(q' * q, -(q' * Y2 - Y2' * q))
    return Z
end

@doc raw"""
    rand(M::Spectrahedron; vector_at=nothing, σ::Real=1.0)
    rand!(rng::AbstractRNG, M::Spectrahedron, pX; vector_at=nothing, σ::Real=1.0)

Project a matrix of independent normally distributed entries with standard deviation `σ`
onto `M`, or onto the tangent space at `vector_at`.
"""
function Random.rand!(
        rng::AbstractRNG, M::Spectrahedron, pX;
        vector_at = nothing, σ::Real = one(real(eltype(pX))),
    )
    A = σ .* randn(rng, eltype(pX), representation_size(M))
    if vector_at === nothing
        project!(M, pX, A)
    else
        project!(M, pX, vector_at, A)
    end
    return pX
end

@doc raw"""
    retract(M::Spectrahedron, q, Y, ::ProjectionRetraction)

compute a projection based retraction by projecting ``q+Y`` back onto the manifold.
"""
retract(::Spectrahedron, ::Any, ::Any, ::ProjectionRetraction)

function ManifoldsBase.retract_project!(M::Spectrahedron, r, q, Y)
    return project!(M, r, q .+ Y)
end
function ManifoldsBase.retract_project_fused!(M::Spectrahedron, r, q, Y, t::Number)
    return project!(M, r, q .+ t .* Y)
end

@doc raw"""
    representation_size(M::Spectrahedron)

Return the size of an array representing an element on the
[`Spectrahedron`](@ref) manifold `M`, i.e. ``n×k``, the size of such factor of ``p=qq^{\mathrm{T}}``
on ``\mathcal M = \mathcal S(n,k)``.
"""
representation_size(M::Spectrahedron) = get_parameter(M.size)

function Base.show(io::IO, ::Spectrahedron{TypeParameter{Tuple{n, k}}}) where {n, k}
    return print(io, "Spectrahedron($n, $k)")
end
function Base.show(io::IO, M::Spectrahedron{Tuple{Int, Int}})
    n, k = get_parameter(M.size)
    return print(io, "Spectrahedron($n, $k; parameter=:field)")
end

"""
    vector_transport_to(M::Spectrahedron, p, X, q, ::ProjectionTransport)

Transport the tangent vector `X` at `p` to `q` by projecting it onto the tangent space
at `q`.
"""
vector_transport_to(::Spectrahedron, ::Any, ::Any, ::Any, ::ProjectionTransport)

function vector_transport_to_project!(M::Spectrahedron, Y, p, X, q)
    project!(M, Y, q, X)
    return Y
end

@doc raw"""
    zero_vector(M::Spectrahedron,p)

returns the zero tangent vector in the tangent space of the symmetric positive
definite matrix `p` on the [`Spectrahedron`](@ref) manifold `M`.
"""
zero_vector(::Spectrahedron, ::Any...)

zero_vector!(::Spectrahedron, X, ::Any) = fill!(X, 0)
