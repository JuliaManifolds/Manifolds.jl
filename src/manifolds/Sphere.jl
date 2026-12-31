"""
    AbstractSphere{𝔽} <: AbstractDecoratorManifold{𝔽}

An abstract type to represent a unit sphere that is represented isometrically in the embedding.
"""
abstract type AbstractSphere{𝔽} <: AbstractDecoratorManifold{𝔽} end

@doc raw"""
    Sphere{𝔽, T} <: AbstractSphere{𝔽}

The (unit) sphere manifold ``𝕊^{n}`` is the set of all unit norm vectors in ``𝔽^{n+1}``.
The sphere is represented in the embedding, i.e.

````math
𝕊^{n} := \bigl\{ p \in 𝔽^{n+1}\ \big|\ \lVert p \rVert = 1 \bigr\}
````

where ``𝔽\in\{ℝ,ℂ,ℍ\}``. Note that compared to the [`ArraySphere`](@ref), here the
argument `n` of the manifold is the dimension of the manifold, i.e. ``𝕊^{n} ⊂ 𝔽^{n+1}``, ``n\in ℕ``.

The tangent space at point ``p`` is given by

````math
T_p𝕊^{n} := \bigl\{ X ∈ 𝔽^{n+1}\ |\ \Re(⟨p,X⟩) = 0 \bigr \},
````

where ``𝔽\in\{ℝ,ℂ,ℍ\}`` and ``⟨⋅,⋅⟩`` denotes the inner product in the
embedding ``𝔽^{n+1}``.

For ``𝔽=ℂ``, the manifold is the complex sphere, written ``ℂ𝕊^n``, embedded in ``ℂ^{n+1}``.
``ℂ𝕊^n`` is the complexification of the real sphere ``𝕊^{2n+1}``.
Likewise, the quaternionic sphere ``ℍ𝕊^n`` is the quaternionification of the real sphere
``𝕊^{4n+3}``.
Consequently, ``ℂ𝕊^0`` is equivalent to ``𝕊^1`` and [`Circle`](@ref), while ``ℂ𝕊^1`` and ``ℍ𝕊^0``
are equivalent to ``𝕊^3``, though with different default representations.

This manifold is modeled as a special case of the more general case, i.e. as an embedded
manifold to the [`Euclidean`](@ref), and several functions like the [`inner`](@ref inner(::Euclidean, ::Any...)) product
and the [`zero_vector`](@ref zero_vector(::Euclidean, ::Any...)) are inherited from the embedding.

# Constructor

    Sphere(n[, field=ℝ]; parameter::Symbol=:type)

Generate the (real-valued) sphere ``𝕊^{n} ⊂ ℝ^{n+1}``, where `field` can also be used to
generate the complex- and quaternionic-valued sphere.
"""
struct Sphere{𝔽, T} <: AbstractSphere{𝔽}
    size::T
end
function Sphere(n::Int, field::AbstractNumbers = ℝ; parameter::Symbol = :type)
    n < 0 &&
        throw(DomainError(n, "The dimension n of a sphere must be nonnegative, but was $(n)."))
    size = wrap_type_parameter(parameter, (n,))
    return Sphere{field, typeof(size)}(size)
end

@doc raw"""
    ArraySphere{𝔽, T} <: AbstractSphere{𝔽}

The (unit) sphere manifold ``𝕊^{n₁,n₂,...,nᵢ}`` is the set of all unit (Frobenius) norm elements of
``𝔽^{n₁,n₂,...,nᵢ}``, where ``𝔽\in\{ℝ,ℂ,ℍ\}. The generalized sphere is
represented in the embedding, and supports arbitrary sized arrays or in other words arbitrary
tensors of unit norm. The set formally reads

````math
𝕊^{n_1, n_2, …, n_i} := \bigl\{ p \in 𝔽^{n_1, n_2, …, n_i}\ \big|\ \lVert p \rVert = 1 \bigr\}
````

where ``𝔽∈\{ℝ,ℂ,ℍ\}``. Setting ``i=1`` and ``𝔽=ℝ``  this  simplifies to unit vectors in ``ℝ^n``, see
[`Sphere`](@ref) for this special case. Note that compared to this classical case,
the argument for the generalized case here is given by the dimension of the embedding.
This means that `Sphere(2)` and `ArraySphere(3)` are the same manifold.

The tangent space at point ``p`` is given by

````math
T_p 𝕊^{n_1, n_2, …, n_i} := \bigl\{ X ∈ 𝔽^{n_1, n_2, …, n_i}\ |\ \Re(⟨p,X⟩) = 0 \bigr \},
````

where ``𝔽∈\{ℝ,ℂ,ℍ\}`` and ``⟨⋅,⋅⟩`` denotes the (Frobenius) inner product in the
embedding ``𝔽^{n_1, n_2, …, n_i}``.

This manifold is modelled as an embedded manifold to the [`Euclidean`](@ref), i.e.
several functions like the [`inner`](@ref inner(::Euclidean, ::Any...)) product and the
[`zero_vector`](@ref zero_vector(::Euclidean, ::Any...)) are inherited from the embedding.

# Constructor

    ArraySphere(n₁,n₂,...,nᵢ; field=ℝ, parameter::Symbol=:type)

Generate sphere in ``𝔽^{n_1, n_2, …, n_i}``, where ``𝔽`` defaults to the real-valued case ``ℝ``.
"""
struct ArraySphere{𝔽, T} <: AbstractSphere{𝔽}
    size::T
end
function ArraySphere(
        n::Vararg{Int, I};
        field::AbstractNumbers = ℝ, parameter::Symbol = :type,
    ) where {I}
    any(n .< 1) && throw(
        DomainError(
            n, "Every array size of an array sphere must be positive, but they were $(n)."
        ),
    )
    size = wrap_type_parameter(parameter, n)
    return ArraySphere{field, typeof(size)}(size)
end

"""
    check_point(M::AbstractSphere, p; kwargs...)

Check whether `p` is a valid point on the [`AbstractSphere`](@ref) `M`, i.e. is a point in
the embedding of unit length.
The tolerance for the last test can be set using the `kwargs...`.
"""
function check_point(M::AbstractSphere, p; kwargs...)
    if !isapprox(norm(p), 1.0; kwargs...)
        return DomainError(
            norm(p), "The point $(p) does not lie on the $(M) since its norm is not 1."
        )
    end
    return nothing
end

"""
    check_vector(M::AbstractSphere, p, X; atol, rtol, kwargs... )

Check whether `X` is a tangent vector to `p` on the [`AbstractSphere`](@ref) `M`, i.e.
after [`check_point`](@ref)`(M,p)`, `X` has to be of same dimension as `p`
and orthogonal to `p` up to `max(atol, rtol * norm(X))`.
The relative tolerance `rtol` refers to the size of `X`; its default is the one of `isapprox`.
"""
function check_vector(
        M::AbstractSphere, p, X::T;
        atol::Real = sqrt(prod(representation_size(M))) * eps(real(float(number_eltype(T)))),
        rtol::Real = sqrt(eps(real(float(number_eltype(T))))),
        kwargs...,
    ) where {T}
    absdot = abs(real(dot(p, X)))
    if !(absdot <= atol || absdot <= rtol * norm(X))
        return DomainError(
            absdot,
            "The vector $(X) is not a tangent vector to $(p) on $(M), since it is not orthogonal in the embedding (tolerance: $(max(atol, rtol * norm(X)))).",
        )
    end
    return nothing
end

metric(::AbstractSphere) = EuclideanMetric()

function diagonalizing_projectors(M::AbstractSphere{ℝ}, p, X)
    X_norm = norm(M, p, X)
    X_normed = X / X_norm
    return (
        (zero(number_eltype(p)), ProjectorOntoVector(M, p, X_normed)),
        (one(number_eltype(p)), CoprojectorOntoVector(M, p, X_normed)),
    )
end

@doc raw"""
    distance(M::AbstractSphere, p, q)

Compute the geodesic distance between `p` and `q` on the [`AbstractSphere`](@ref) `M`.
The formula is given by the (shorter) great arc length on the (or a) great circle
both `p` and `q` lie on.

````math
d_{𝕊}(p,q) = \arccos(\Re(⟨p,q⟩)).
````
"""
function distance(::AbstractSphere, p, q)
    cosθ = real(dot(p, q))
    T = float(real(Base.promote_eltype(p, q)))
    # abs and relative error of acos is less than sqrt(eps(T))
    -1 < cosθ < 1 - sqrt(eps(T)) / 8 && return acos(cosθ)
    # improved accuracy for q close to p or -p
    return 2 * abs(atan(norm(p - q), norm(p + q)))
end

embed(::AbstractSphere, p) = copy(p)
embed(::AbstractSphere, p, X) = copy(X)

@doc raw"""
    exp(M::AbstractSphere, p, X)

Compute the exponential map from `p` in the tangent direction `X` on the [`AbstractSphere`](@ref)
`M` by following the great arc emanating from `p` in direction `X`.

````math
\exp_p X = \cos(\lVert X \rVert_p)p + \sin(\lVert X \rVert_p)\frac{X}{\lVert X \rVert_p},
````
where ``\lVert X \rVert_p`` is the [`norm`](@ref norm(::AbstractSphere,p,X)) on the
tangent space at `p` of the [`AbstractSphere`](@ref) `M`.
"""
exp(::AbstractSphere, ::Any...)

# cos(θ) and sin(θ)/θ as functions of θ², using series for small θ so that automatic
# differentiation (also of higher order) stays finite at θ = 0
function _cos_usinc_sq(θ²)
    # the first omitted terms are about θ⁶ / 720
    if θ² < cbrt(eps(typeof(θ²)))
        return 1 - θ² * (1 // 2 - θ² / 24), 1 - θ² * (1 // 6 - θ² / 120)
    end
    θ = sqrt(θ²)
    return cos(θ), usinc(θ)
end

function exp!(::AbstractSphere, q, p, X)
    c, s = _cos_usinc_sq(real(dot(X, X)))
    q .= c .* p .+ s .* X
    return q
end
function exp_fused!(::AbstractSphere, q, p, X, t::Number)
    c, s = _cos_usinc_sq(abs2(t) * real(dot(X, X)))
    q .= c .* p .+ s .* t .* X
    return q
end

function get_basis_diagonalizing(M::Sphere{ℝ}, p, B::DiagonalizingOrthonormalBasis{ℝ})
    n = get_parameter(M.size)[1]
    A = zeros(n + 1, n + 1)
    A[1, :] = transpose(p)
    A[2, :] = transpose(B.frame_direction)
    V = nullspace(A)
    κ = ones(n)
    if !iszero(B.frame_direction)
        # if we have a nonzero direction for the geodesic, add it and it gets curvature zero from the tensor
        V = hcat(B.frame_direction / norm(M, p, B.frame_direction), V)
        κ[1] = 0 # no curvature along the geodesic direction, if x!=y
    end
    T = typeof(similar(B.frame_direction))
    Ξ = [convert(T, V[:, i]) for i in 1:n]
    return CachedBasis(B, κ, Ξ)
end

@doc raw"""
    get_coordinates(M::AbstractSphere{ℝ}, p, X, B::DefaultOrthonormalBasis)

Represent the tangent vector `X` at point `p` from the [`AbstractSphere`](@ref) `M` in
an orthonormal basis by rotating the hyperplane containing `X` to a hyperplane whose
normal is the ``x``-axis.

Given ``q = p λ + x``, where ``λ = \operatorname{sgn}(⟨x, p⟩)``, and ``⟨⋅, ⋅⟩_{\mathrm{F}}``
denotes the Frobenius inner product, the formula for ``Y`` is
````math
\begin{pmatrix}0 \\ Y\end{pmatrix} = X - q\frac{2 ⟨q, X⟩_{\mathrm{F}}}{⟨q, q⟩_{\mathrm{F}}}.
````
"""
get_coordinates(::AbstractSphere{ℝ}, p, X, ::DefaultOrthonormalBasis)

function get_coordinates_orthonormal!(M::AbstractSphere{ℝ}, Y, p, X, ::RealNumbers)
    n = manifold_dimension(M)
    p1 = p[1]
    cosθ = abs(p1)
    λ = nzsign(p1, cosθ)
    pend, Xend = view(p, 2:(n + 1)), view(X, 2:(n + 1))
    factor = λ * X[1] / (1 + cosθ)
    Y .= Xend .- pend .* factor
    return Y
end

function get_embedding(M::AbstractSphere{𝔽}) where {𝔽}
    return Euclidean(representation_size(M)...; field = 𝔽)
end
function get_embedding(M::Sphere{𝔽, <:Tuple}) where {𝔽}
    return Euclidean(representation_size(M)...; field = 𝔽, parameter = :field)
end
function get_embedding(M::ArraySphere{𝔽, <:Tuple}) where {𝔽}
    return Euclidean(representation_size(M)...; field = 𝔽, parameter = :field)
end

function ManifoldsBase.get_embedding_type(::AbstractSphere)
    return ManifoldsBase.IsometricallyEmbeddedManifoldType()
end

@doc raw"""
    get_vector(M::AbstractSphere{ℝ}, p, c, B::DefaultOrthonormalBasis)

Convert a one-dimensional vector of coefficients `c` with respect to an orthonormal basis `B`
of the tangent space at `p` on the [`AbstractSphere`](@ref) `M` to a tangent vector `Y` at `p`.
This is done by rotating the hyperplane containing `c`, whose normal is the ``x``-axis,
to the hyperplane whose normal is `p`.

Given ``q = p λ + c``, where ``λ = \operatorname{sgn}(⟨c, p⟩)``, and ``⟨⋅,⋅⟩_{\mathrm{F}}``
denotes the Frobenius inner product, the formula for ``Y`` is
````math
Y = c - q\frac{2 \left\langle q, \begin{pmatrix}0 \\ c\end{pmatrix}\right\rangle_{\mathrm{F}}}{⟨q, q⟩_{\mathrm{F}}}.
````
"""
get_vector(::AbstractSphere{ℝ}, p, c, ::DefaultOrthonormalBasis)

function get_vector_orthonormal!(M::AbstractSphere{ℝ}, Y, p, c, ::RealNumbers)
    n = manifold_dimension(M)
    p1 = p[1]
    cosθ = abs(p1)
    λ = nzsign(p1, cosθ)
    pend = view(p, 2:(n + 1))
    pX = dot(pend, c)
    factor = pX / (1 + cosθ)
    Y[1] = -λ * pX
    Y[2:(n + 1)] .= c .- pend .* factor
    return Y
end

_doc_injectivity_radius_sphere = raw"""
    injectivity_radius(M::AbstractSphere[, p, ::ExponentialRetraction])

Return the injectivity radius for the [`AbstractSphere`](@ref) `M`, which is globally ``π``.
"""
@doc "$(_doc_injectivity_radius_sphere)"
injectivity_radius(::AbstractSphere) = π
@doc "$(_doc_injectivity_radius_sphere)"
injectivity_radius(::AbstractSphere, p) = π
#avoid falling back but use the ones below

_doc_injectivity_radius_sphere_projection = raw"""
    injectivity_radius(M::Sphere, ::ProjectionRetraction)
    injectivity_radius(M::Sphere, p, ::ProjectionRetraction)

Return the injectivity radius for the [`ProjectionRetraction`](@extref `ManifoldsBase.ProjectionRetraction`) on the
[`AbstractSphere`](@ref), which is globally ``\frac{π}{2}``.
"""

@doc "$(_doc_injectivity_radius_sphere_projection)"
injectivity_radius(::AbstractSphere, ::ProjectionRetraction)

@doc "$(_doc_injectivity_radius_sphere_projection)"
injectivity_radius(::AbstractSphere, p, ::ProjectionRetraction)

# Resolve ambiguities
function injectivity_radius(M::AbstractSphere, m::AbstractRetractionMethod)
    return _injectivity_radius(M, m)
end
function injectivity_radius(M::AbstractSphere, p, m::AbstractRetractionMethod)
    return _injectivity_radius(M, p, m)
end
_injectivity_radius(::AbstractSphere, ::ExponentialRetraction) = π
_injectivity_radius(::AbstractSphere, ::ProjectionRetraction) = π / 2

@doc raw"""
    inverse_retract(M::AbstractSphere, p, q, ::ProjectionInverseRetraction)

Compute the inverse of the projection based retraction on the [`AbstractSphere`](@ref) `M`,
i.e. rearranging ``p+X = q\lVert p+X\rVert_2`` yields
since ``\Re(⟨p,X⟩) = 0`` and when ``d_{𝕊^2}(p,q) ≤ \frac{π}{2}`` that

````math
\operatorname{retr}_p^{-1}(q) = \frac{q}{\Re(⟨p, q⟩)} - p.
````
"""
inverse_retract(::AbstractSphere, ::Any, ::Any, ::ProjectionInverseRetraction)

function inverse_retract_project!(::AbstractSphere, X, p, q)
    return (X .= q ./ real(dot(p, q)) .- p)
end

"""
    is_flat(M::AbstractSphere)

Return true if [`AbstractSphere`](@ref) is of dimension 1 and false otherwise.
"""
is_flat(M::AbstractSphere) = manifold_dimension(M) == 1

@doc raw"""
    local_metric(M::Sphere{n}, p, ::DefaultOrthonormalBasis)

Return the local representation of the metric in a [`DefaultOrthonormalBasis`](@extref `ManifoldsBase.DefaultOrthonormalBasis`).
This is the diagonal matrix of size ``n×n`` with ones on the diagonal, since the metric is
obtained from the embedding by restriction to the tangent space ``T_p\mathcal M`` at ``p``.
"""
function local_metric(M::Sphere{ℝ, Tuple{Int}}, p, ::DefaultOrthonormalBasis)
    n = get_parameter(M.size)[1]
    return Diagonal(ones(eltype(p), n))
end
function local_metric(
        ::Sphere{ℝ, TypeParameter{Tuple{n}}}, p, B::DefaultOrthonormalBasis
    ) where {n}
    return Diagonal(ones(SVector{n, eltype(p)}))
end

@doc raw"""
    log(M::AbstractSphere, p, q)

Compute the logarithmic map on the [`AbstractSphere`](@ref) `M`, i.e. the tangent vector,
whose geodesic starting from `p` reaches `q` after time 1.
The formula reads for ``p ≠ -q``

````math
\log_p q = d_{𝕊}(p,q) \frac{q-\Re(⟨p,q⟩) p}{\lVert q-\Re(⟨p,q⟩) p \rVert_2},
````

and a deterministic choice from the set of tangent vectors of length ``π`` is returned if
``p = -q``, i.e. for opposite points.
To avoid cancellation, the direction is computed from ``q-p`` or, for nearly opposite
points, from ``q+p``, and the distance using `atan`.
"""
log(::AbstractSphere, ::Any...)

function log!(M::AbstractSphere, X, p, q)
    cosθ = clamp(real(dot(p, q)), -1, 1)
    # Work with q - p (or q + p for nearly opposite points), which avoids cancellation
    # in the direction; its tangent component equals q - cosθ p.
    if cosθ >= 0
        X .= q .- p
    else
        X .= q .+ p
    end
    X .-= real(dot(p, X)) .* p
    sin²θ = real(dot(X, X))
    if cosθ >= 0
        # scale X by θ / sinθ; for small θ use the series of asin(s) / s in s² = sin²θ,
        # which is accurate and keeps automatic differentiation finite at p = q
        # (the first omitted term is about sin⁶θ / 20)
        if sin²θ < cbrt(eps(typeof(sin²θ)))
            X .*= 1 + sin²θ * (1 // 6 + sin²θ * 3 // 40)
        else
            sinθ = sqrt(sin²θ)
            X .*= atan(sinθ, cosθ) / sinθ
        end
        return project!(M, X, p, X)
    end
    # q + p may be almost parallel to p, so the rounding error of the projection above can
    # be as large as the tangent component; orthogonalize once more
    X .-= real(dot(p, X)) .* p
    sinθ = norm(X)
    if iszero(sinθ) # opposing points, return deterministic choice from set-valued log
        fill!(X, zero(eltype(X)))
        if abs(real(p[1])) ≈ 1
            X[2] = 1
        else
            X[1] = 1
        end
        copyto!(X, X .- real(dot(p, X)) .* p)
        X .*= π / norm(X)
    else
        # θ = π - φ, where φ is the angle between -p and q
        θ = π - atan(sinθ, -cosθ)
        X .*= θ / sinθ
    end
    return project!(M, X, p, X)
end

@doc raw"""
    manifold_dimension(M::AbstractSphere)

Return the dimension of the [`AbstractSphere`](@ref) `M`, respectively i.e. the
dimension of the embedding -1.
"""
manifold_dimension(M::AbstractSphere) = manifold_dimension(get_embedding(M)) - 1

@doc raw"""
    manifold_volume(M::AbstractSphere{ℝ})

Volume of the ``n``-dimensional [`Sphere`](@ref) `M`. The formula reads

````math
\operatorname{Vol}(𝕊^{n}) = \frac{2\pi^{(n+1)/2}}{Γ((n+1)/2)},
````

where ``Γ`` denotes the [Gamma function](https://en.wikipedia.org/wiki/Gamma_function).
"""
function manifold_volume(M::AbstractSphere{ℝ})
    n = manifold_dimension(M) + 1
    return 2 * pi^(n / 2) / gamma(n / 2)
end

"""
    mean(
        S::AbstractSphere,
        x::AbstractVector,
        [w::AbstractWeights,]
        method = GeodesicInterpolationWithinRadius(π/2);
        kwargs...,
    )

Compute the Riemannian [`mean`](@ref mean(M::AbstractManifold, args...)) of `x` using
[`GeodesicInterpolationWithinRadius`](@extref `ManifoldsBase.GeodesicInterpolationWithinRadius`).
"""
mean(::AbstractSphere, ::Any...)

function Statistics.mean(
        ::AbstractSphere, x::AbstractVector{P}, w::AbstractWeights, ::ExtrinsicMean; kwargs...,
    ) where {P <: SArray}
    return _projected_mean(p -> p / norm(p), x, w)
end

function default_approximation_method(::AbstractSphere, ::typeof(mean))
    return GeodesicInterpolationWithinRadius(π / 2)
end

"""
    default_retraction_method(M::AbstractSphere)

The default retraction on the sphere is usually the exponential map. However, since that map
tends to be very sensitive to also only slight errors in tangent vectors (not being tangent),
we use a stabilized version as default that projects onto the sphere afterwards, see
[`StabilizedRetraction`](@extref `ManifoldsBase.StabilizedRetraction`).
"""
default_retraction_method(::AbstractSphere) = StabilizedRetraction(ExponentialRetraction())

function mid_point!(S::Sphere, q, p1, p2)
    q .= p1 .+ p2
    project!(S, q, q)
    return q
end

@doc raw"""
    project(M::AbstractSphere, p)

Project the point `p` from the embedding onto the [`Sphere`](@ref) `M`.

````math
\operatorname{proj}(p) = \frac{p}{\lVert p \rVert},
````
where ``\lVert⋅\rVert`` denotes the usual 2-norm for vectors if ``m=1`` and the Frobenius
norm for the case ``m>1``.
"""
project(::AbstractSphere, ::Any)

project!(::AbstractSphere, q, p) = (q .= p ./ norm(p))

@doc raw"""
    project(M::AbstractSphere, p, X)

Project the point `X` onto the tangent space at `p` on the [`Sphere`](@ref) `M`.

````math
\operatorname{proj}_{p}(X) = X - \Re(⟨p, X⟩)p
````
"""
project(::AbstractSphere, ::Any, ::Any)

project!(::AbstractSphere, Y, p, X) = (Y .= X .- real(dot(p, X)) .* p)

function Random.rand!(
        rng::AbstractRNG, M::AbstractSphere, pX;
        vector_at = nothing, σ = one(eltype(pX)),
    )
    if vector_at === nothing
        project!(M, pX, randn(rng, eltype(pX), representation_size(M)))
    else
        n = σ * randn(rng, eltype(pX), size(pX)) # Gaussian in embedding
        project!(M, pX, vector_at, n) #project to TpM (keeps Gaussianness)
    end
    return pX
end

@doc raw"""
    representation_size(M::AbstractSphere)

Return the size points on the [`AbstractSphere`](@ref) `M` are represented as, i.e., the
representation size of the embedding.
"""
function representation_size(M::ArraySphere)
    return get_parameter(M.size)
end
function representation_size(M::Sphere)
    n = get_parameter(M.size)[1]
    return (n + 1,)
end

@doc raw"""
    retract(M::AbstractSphere, p, X, ::ProjectionRetraction)

Compute the retraction that is based on projection, i.e.

````math
\operatorname{retr}_p(X) = \frac{p+X}{\lVert p+X \rVert_2}
````
"""
retract(::AbstractSphere, ::Any, ::Any, ::ProjectionRetraction)

function ManifoldsBase.retract_project!(M::AbstractSphere, q, p, X)
    q .= p .+ X
    return project!(M, q, q)
end
function ManifoldsBase.retract_project_fused!(M::AbstractSphere, q, p, X, t::Number)
    q .= p .+ t .* X
    return project!(M, q, q)
end

function Base.show(io::IO, ::Sphere{𝔽, TypeParameter{Tuple{n}}}) where {n, 𝔽}
    return print(io, "Sphere($(n)$(𝔽 == ManifoldsBase.ℝ ? "" : ", $𝔽"))")
end
function Base.show(io::IO, M::Sphere{𝔽, Tuple{Int}}) where {𝔽}
    n = get_parameter(M.size)[1]
    return print(io, "Sphere($(n)$(𝔽 == ManifoldsBase.ℝ ? "" : ", $𝔽"); parameter=:field)")
end
function Base.show(io::IO, ::ArraySphere{𝔽, TypeParameter{tn}}) where {tn, 𝔽}
    return print(io, "ArraySphere($(join(tn.parameters, ", "))$(𝔽 == ManifoldsBase.ℝ ? "" : "; field=$(𝔽)"))")
end
function Base.show(io::IO, M::ArraySphere{𝔽, <:Tuple}) where {𝔽}
    n = M.size
    return print(io, "ArraySphere($(join(n, ", "));$(𝔽 == ManifoldsBase.ℝ ? "" : " field=$(𝔽),") parameter=:field)")
end

@doc raw"""
    parallel_transport_to(M::AbstractSphere, p, X, q)

Compute the parallel transport on the [`Sphere`](@ref) of the tangent vector `X` at `p`
to `q`, provided, the [`geodesic`](@extref `ManifoldsBase.geodesic-Tuple{AbstractManifold, Any, Any}`) between `p` and `q` is unique. The formula reads

````math
\mathcal P_{q←p}(X) = X - \frac{2\Re(⟨X,q⟩)}{\lVert p+q \rVert^2}(p+q).
````
"""
parallel_transport_to(::AbstractSphere, ::Any, ::Any, ::Any)

function parallel_transport_to!(::AbstractSphere, Y, p, X, q)
    m = p .+ q
    mnorm2 = real(dot(m, m))
    factor = 2 * real(dot(X, q)) / mnorm2
    Y .= X .- m .* factor
    return Y
end

@doc raw"""
    riemann_tensor(M::AbstractSphere{ℝ}, p, X, Y, Z)

Compute the Riemann tensor ``R(X,Y)Z`` at point `p` on [`AbstractSphere`](@ref) `M`.
The formula reads [MuralidharanFletcher:2012](@cite) (though note that a different convention is
used in that paper than in Manifolds.jl):

````math
R(X,Y)Z = \langle Z, Y \rangle X - \langle Z, X \rangle Y
````
"""
riemann_tensor(M::AbstractSphere{ℝ}, p, X, Y, Z)

function riemann_tensor!(M::AbstractSphere{ℝ}, Xresult, p, X, Y, Z)
    innerZX = inner(M, p, Z, X)
    innerZY = inner(M, p, Z, Y)
    Xresult .= innerZY .* X .- innerZX .* Y
    return Xresult
end

@doc raw"""
    sectional_curvature(::AbstractSphere, p, X, Y)

Sectional curvature of [`AbstractSphere`](@ref) `M` is 1 if dimension is greater than 1
and 0 otherwise.
"""
function sectional_curvature(M::AbstractSphere, p, X, Y)
    return manifold_dimension(M) > 1 ? 1.0 : 0.0
end

@doc raw"""
    sectional_curvature_max(::AbstractSphere)

Sectional curvature of [`AbstractSphere`](@ref) `M` is 1 if dimension is greater than 1
and 0 otherwise.
"""
function sectional_curvature_max(M::AbstractSphere)
    return manifold_dimension(M) > 1 ? 1.0 : 0.0
end

@doc raw"""
    sectional_curvature_min(M::AbstractSphere)

Sectional curvature of [`AbstractSphere`](@ref) `M` is 1 if dimension is greater than 1
and 0 otherwise.
"""
function sectional_curvature_min(M::AbstractSphere)
    return manifold_dimension(M) > 1 ? 1.0 : 0.0
end

@doc raw"""
    volume_density(M::AbstractSphere{ℝ}, p, X)

Compute volume density function of a sphere, i.e. determinant of the differential of
exponential map `exp(M, p, X)`. The formula reads ``(\sin(\lVert X\rVert)/\lVert X\rVert)^{n-1}``
where `n` is the dimension of `M`. It is derived from Eq. (4.1) in [ChevallierLiLuDunson:2022](@cite).
"""
function volume_density(M::AbstractSphere{ℝ}, p, X)
    Xnorm = norm(X)
    n = manifold_dimension(M) - 1
    return usinc(Xnorm)^n
end

@doc raw"""
    Y = Weingarten(M::AbstractSphere, p, X, V)
    Weingarten!(M::AbstractSphere, Y, p, X, V)

Compute the Weingarten map ``\mathcal W_p`` at `p` on the [`AbstractSphere`](@ref) `M` with respect to the
tangent vector ``X \in T_p\mathcal M`` and the normal vector ``V \in N_p\mathcal M``.

The formula reads

```math
\mathcal W_p(X,V) = -\Re(⟨p,V⟩)X,
```

where ``⟨⋅,⋅⟩`` denotes the inner product in the embedding, whose real part is the inner product
of the embedding as a real vector space.
This is ``\mathcal W_p(X, P_p^{\perp}U) = P_p(D_XP)U`` of Theorem 1 in [AbsilMahonyTrumpf:2013](@cite)
for the orthogonal projection ``P_p`` onto ``T_p\mathcal M``, which Section 4.2 there evaluates
to ``-Xp^{\mathrm{T}}V`` on the real unit sphere.
"""
Weingarten(::AbstractSphere, p, X, V)

function Weingarten!(::AbstractSphere, Y, p, X, V)
    Y .= -real(dot(p, V)) .* X
    return Y
end

"""
    StereographicAtlas()

The stereographic atlas of ``S^n`` with two charts: one centered at (-1, 0, ..., 0) with the
singular point (1, 0, ..., 0) (called `:south`) and one centered at (1, 0, ..., 0) with the
singular point (-1, 0, ..., 0) (called `:north`).
"""
struct StereographicAtlas <: AbstractAtlas{ℝ} end

@doc raw"""
    get_chart_index(M::Sphere, A::StereographicAtlas, p)
    get_chart_index(M::Sphere, A::StereographicAtlas, i, a)

Return the preferred chart index for a point `p` on `M`, or for coordinates `a` in
chart `i`. The `:south` chart is selected for points with a negative first coordinate;
the equator belongs to the `:north` chart.
"""
function get_chart_index(::Sphere{ℝ}, ::StereographicAtlas, p)
    if p[1] < 0
        return :south
    else
        return :north
    end
end
function get_chart_index(::Sphere{ℝ}, ::StereographicAtlas, i::Symbol, a)
    anorm2 = dot(a, a)
    if i === :north
        return anorm2 > 1 ? :south : :north
    else
        return anorm2 < 1 ? :south : :north
    end
end

@doc raw"""
    get_parameters!(M::Sphere, x, A::StereographicAtlas, i, p)

Store in `x` the stereographic coordinates of the point `p` in chart `i` of `A`.
For ``p = (p_1,p_{2:n+1})``, the coordinate maps are

````math
\varphi_{\mathrm{north}}(p) = \frac{p_{2:n+1}}{1+p_1},
\qquad
\varphi_{\mathrm{south}}(p) = \frac{p_{2:n+1}}{1-p_1}.
````
"""
function get_parameters!(::Sphere{ℝ}, x, ::StereographicAtlas, i::Symbol, p)
    if i === :north
        return x .= p[2:end] ./ (1 + p[1])
    else
        return x .= p[2:end] ./ (1 - p[1])
    end
end

@doc raw"""
    get_point!(M::Sphere, p, A::StereographicAtlas, i, x)

Store in `p` the point on `M` represented by stereographic coordinates `x` in chart
`i` of `A`. For ``r^2 = \lVert x \rVert^2``, the inverse coordinate maps are

````math
\varphi_{\mathrm{north}}^{-1}(x) =
\left(\frac{1-r^2}{1+r^2}, \frac{2x}{1+r^2}\right),
\qquad
\varphi_{\mathrm{south}}^{-1}(x) =
\left(\frac{r^2-1}{1+r^2}, \frac{2x}{1+r^2}\right).
````
"""
function get_point!(::Sphere{ℝ}, p, ::StereographicAtlas, i::Symbol, x)
    xnorm2 = dot(x, x)
    if i === :north
        p[1] = (1 - xnorm2) / (xnorm2 + 1)
    else
        p[1] = (xnorm2 - 1) / (xnorm2 + 1)
    end
    p[2:end] .= 2 * x / (xnorm2 + 1)
    return p
end

"""
    get_coordinates_induced_basis!(M::Sphere, cX, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:StereographicAtlas})

Store in `cX` the stereographic coordinate representation of the tangent vector `X`
at `p` with respect to the induced basis `B`.
"""
function get_coordinates_induced_basis!(
        M::Sphere{ℝ}, cX, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:StereographicAtlas}
    )
    n = get_parameter(M.size)[1]
    if B.i === :north
        for i in 1:n
            cX[i] = X[i + 1] / (1 + p[1]) - X[1] * p[i + 1] / (1 + p[1])^2
        end
    else
        for i in 1:n
            cX[i] = X[i + 1] / (1 - p[1]) + X[1] * p[i + 1] / (1 - p[1])^2
        end
    end
    return cX
end

"""
    get_vector_induced_basis!(M::Sphere, X, p, cX, B::InducedBasis{ℝ, TangentSpaceType, <:StereographicAtlas})

Store in `X` the tangent vector at `p` represented by stereographic coordinates `cX`
with respect to the induced basis `B`.
"""
function get_vector_induced_basis!(
        M::Sphere{ℝ}, X, p, cX, B::InducedBasis{ℝ, TangentSpaceType, <:StereographicAtlas}
    )
    n = get_parameter(M.size)[1]
    a = get_parameters(M, B.A, B.i, p)
    mult = inv(1 + dot(a, a))^2

    X[1] = 0
    for j in 1:n
        X[1] -= 4 * a[j] * mult * cX[j]
    end
    if B.i === :south
        X[1] *= -1
    end
    for i in 2:(n + 1)
        X[i] = 0
        for j in 1:n
            if i == j + 1
                X[i] += 2 * (1 + dot(a, a) - 2 * a[i - 1]^2) * mult * cX[j]
            else
                X[i] -= 4 * a[i - 1] * a[j] * mult * cX[j]
            end
        end
    end
    return X
end


@doc raw"""
    local_metric(M::Sphere{ℝ}, A::StereographicAtlas, i, a)

Return the local representation of the spherical metric in the stereographic atlas
at coordinates ``a``. The formula reads

````math
g_a = \frac{4}{(1 + \lVert a \rVert^2)^2} I.
````
"""
function local_metric(M::Sphere{ℝ}, A::StereographicAtlas, i, a)
    return Diagonal(fill(4 / (1 + dot(a, a))^2, length(a)))
end
function inner(::Sphere{ℝ}, ::StereographicAtlas, i, a, Xc, Yc)
    return 4 * dot(Xc, Yc) / (1 + dot(a, a))^2
end
function det_local_metric(M::Sphere{ℝ}, ::StereographicAtlas, i, a)
    return (4 / (1 + dot(a, a))^2)^manifold_dimension(M)
end
# The InducedBasis variant of `local_metric` is deprecated, kept for compatibility with older versions of Manifolds.jl
function local_metric(
        M::Sphere{ℝ}, p, B::InducedBasis{ℝ, TangentSpaceType, StereographicAtlas, Symbol}
    )
    a = get_parameters(M, B.A, B.i, p)
    return local_metric(M, B.A, B.i, a)
end

@doc raw"""
    affine_connection!(M::Sphere, Zc, A::StereographicAtlas, i, a, Xc, Yc)

Store in `Zc` the covariant derivative of the coordinate vector field `Yc` in the
coordinate direction `Xc` at stereographic coordinates `a` in chart `i` of `A`. Its
coordinate expression is

````math
\nabla_{X_c}Y_c = -\frac{2}{1 + \lVert a \rVert^2}
\left(X_c\langle a,Y_c\rangle + Y_c\langle a,X_c\rangle
- a\langle X_c,Y_c\rangle\right).
````
"""
function affine_connection!(M::Sphere{ℝ}, Zc, A::StereographicAtlas, i, a, Xc, Yc)
    factor = -2 / (1 + dot(a, a))
    Zc .= factor .* (Xc .* dot(a, Yc) .+ Yc .* dot(a, Xc) .- a .* dot(Xc, Yc))
    return Zc
end
