"""
    AbstractProjectiveSpace{𝔽} <: AbstractDecoratorManifold{𝔽}

An abstract type to represent a projective space over `𝔽` that is represented isometrically
in the embedding.
"""
abstract type AbstractProjectiveSpace{𝔽} <: AbstractDecoratorManifold{𝔽} end

@doc raw"""
    ProjectiveSpace{𝔽, n} <: AbstractProjectiveSpace{𝔽}

The projective space ``𝔽ℙ^n`` is the manifold of all lines in ``𝔽^{n+1}``.
The default representation is in the embedding, i.e. as unit norm vectors in
``𝔽^{n+1}``:
````math
𝔽ℙ^n := \bigl\{ [p] ⊂ 𝔽^{n+1} \ \big|\ \lVert p \rVert = 1, λ ∈ 𝔽, |λ| = 1, p ∼ p λ \bigr\},
````
where ``[p]`` is an equivalence class of points ``p``, and ``∼`` indicates equivalence.
For example, the real projective space ``ℝℙ^n`` is represented as the unit sphere ``𝕊^n``, where
antipodal points are considered equivalent.

The tangent space at point ``p`` is given by

````math
T_p 𝔽ℙ^{n} := \bigl\{ X ∈ 𝔽^{n+1}\ \big|\ ⟨p,X⟩ = 0 \bigr \},
````
where ``⟨⋅,⋅⟩`` denotes the inner product in the embedding ``𝔽^{n+1}``.

When ``𝔽 = ℍ``, this implementation of ``ℍℙ^n`` is the right-quaternionic projective
space.

# Constructor

    ProjectiveSpace(n[, field=ℝ]; parameter::Symbol=:type)

Generate the projective space ``𝔽ℙ^{n} ⊂ 𝔽^{n+1}``, defaulting to the real projective space
``ℝℙ^n``, where `field` can also be used to generate the complex- and right-quaternionic
projective spaces.
"""
struct ProjectiveSpace{𝔽, T} <: AbstractProjectiveSpace{𝔽}
    size::T
end
function ProjectiveSpace(n::Int, field::AbstractNumbers = ℝ; parameter::Symbol = :type)
    n < 0 && throw(
        DomainError(n, "The dimension n of a projective space must be nonnegative, but was $(n).")
    )
    size = wrap_type_parameter(parameter, (n,))
    return ProjectiveSpace{field, typeof(size)}(size)
end

@doc raw"""
    ArrayProjectiveSpace{𝔽, T<:Tuple} <: AbstractProjectiveSpace{𝔽}

The projective space ``𝔽ℙ^{n₁,n₂,…,nᵢ}`` is the manifold of all lines in ``𝔽^{n₁,n₂,…,nᵢ}``.
The default representation is in the embedding, i.e. as unit (Frobenius) norm matrices in
``𝔽^{n₁,n₂,…,nᵢ}``:

````math
𝔽ℙ^{n_1, n_2, …, n_i} := \bigl\{ [p] ⊂ 𝔽^{n_1, n_2, …, n_i} \ \big|\ \lVert p \rVert_{\mathrm{F}} = 1, λ ∈ 𝔽, |λ| = 1, p ∼ p λ \bigr\}.
````
where ``[p]`` is an equivalence class of points ``p``, ``∼`` indicates equivalence, and
``\lVert ⋅ \rVert_{\mathrm{F}}`` is the Frobenius norm.
Note that unlike [`ProjectiveSpace`](@ref), the argument for `ArrayProjectiveSpace`
is given by the size of the embedding.
This means that [`ProjectiveSpace(2)`](@ref) and `ArrayProjectiveSpace(3)` are the same
manifold.
Additionally, `ArrayProjectiveSpace(n,1;field=𝔽)` and [`Grassmann(n,1;field=𝔽)`](@ref) are
the same.

The tangent space at point ``p`` is given by

````math
T_p 𝔽ℙ^{n_1, n_2, …, n_i} := \bigl\{ X ∈ 𝔽^{n_1, n_2, …, n_i}\ |\ ⟨p,X⟩_{\mathrm{F}} = 0 \bigr \},
````

where ``⟨⋅,⋅⟩_{\mathrm{F}}`` denotes the (Frobenius) inner product in the embedding
``𝔽^{n_1, n_2, …, n_i}``.

# Constructor

    ArrayProjectiveSpace(n₁,n₂,...,nᵢ; field=ℝ, parameter::Symbol=:type)

Generate the projective space ``𝔽ℙ^{n_1, n_2, …, n_i}``, defaulting to the real projective
space, where `field` can also be used to generate the complex- and right-quaternionic
projective spaces.
"""
struct ArrayProjectiveSpace{𝔽, T} <: AbstractProjectiveSpace{𝔽}
    size::T
end
function ArrayProjectiveSpace(
        n::Vararg{Int, I};
        field::AbstractNumbers = ℝ, parameter::Symbol = :type,
    ) where {I}
    any(n .< 1) && throw(
        DomainError(
            n,
            "Every array size of an array projective space must be positive, but they were $(n).",
        ),
    )
    size = wrap_type_parameter(parameter, n)
    return ArrayProjectiveSpace{field, typeof(size)}(size)
end

function allocation_promotion_function(::AbstractProjectiveSpace{ℂ}, f, args::Tuple)
    return complex
end

@doc raw"""
    check_point(M::AbstractProjectiveSpace, p; kwargs...)

Check whether `p` is a valid point on the [`AbstractProjectiveSpace`](@ref) `M`, i.e.
that it has the same size as elements of the embedding and has unit Frobenius norm.
The tolerance for the norm check can be set using the `kwargs...`.
"""
function check_point(M::AbstractProjectiveSpace, p; kwargs...)
    if !isapprox(norm(p), 1; kwargs...)
        return DomainError(
            norm(p), "The point $(p) does not lie on the $(M) since its norm is not 1."
        )
    end
    return nothing
end

@doc raw"""
    check_vector(M::AbstractProjectiveSpace, p, X; kwargs... )

Check whether `X` is a tangent vector in the tangent space of `p` on the
[`AbstractProjectiveSpace`](@ref) `M`.
This requires that `X` has the same size as elements of the tangent space of the embedding
and that the Frobenius inner product ``⟨p, X⟩_{\mathrm{F}} = 0`` up to `max(atol, rtol * norm(X))`.
The relative tolerance `rtol` refers to the size of `X`; its default is the one of `isapprox`.
"""
function check_vector(
        M::AbstractProjectiveSpace, p, X::T;
        atol::Real = sqrt(prod(representation_size(M))) * eps(real(float(number_eltype(T)))),
        rtol::Real = sqrt(eps(real(float(number_eltype(T))))),
        kwargs...,
    ) where {T}
    r = abs(dot(p, X))
    if !(r <= atol || r <= rtol * norm(X))
        return DomainError(
            dot(p, X),
            "The vector $(X) is not a tangent vector to $(p) on $(M), since it is not" *
                " orthogonal in the embedding.",
        )
    end
    return nothing
end

function decorated_manifold(M::AbstractProjectiveSpace{𝔽}) where {𝔽}
    return Euclidean(representation_size(M)...; field = 𝔽)
end
function decorated_manifold(M::ProjectiveSpace{𝔽, <:Tuple}) where {𝔽}
    return Euclidean(representation_size(M)...; field = 𝔽, parameter = :field)
end
function decorated_manifold(M::ArrayProjectiveSpace{𝔽, <:Tuple}) where {𝔽}
    return Euclidean(representation_size(M)...; field = 𝔽, parameter = :field)
end

get_embedding(M::AbstractProjectiveSpace) = decorated_manifold(M)

function ManifoldsBase.get_embedding_type(::AbstractProjectiveSpace)
    return ManifoldsBase.IsometricallyEmbeddedManifoldType()
end

metric(::AbstractProjectiveSpace) = EuclideanMetric()

embed(::AbstractProjectiveSpace, p) = p
embed(::AbstractProjectiveSpace, p, X) = X

@doc raw"""
    distance(M::AbstractProjectiveSpace, p, q)

Compute the Riemannian distance on [`AbstractProjectiveSpace`](@ref) `M```=𝔽ℙ^n`` between
points `p` and `q`, i.e.
````math
d_{𝔽ℙ^n}(p, q) = \arccos\bigl| ⟨p, q⟩_{\mathrm{F}} \bigr|.
````

Note that this definition is similar to that of the [`AbstractSphere`](@ref).
However, the absolute value ensures that all equivalent `p` and `q` have the same pairwise
distance.
"""
function distance(::AbstractProjectiveSpace, p, q)
    z = dot(p, q)
    cosθ = abs(z)
    T = float(real(Base.promote_eltype(p, q)))
    # abs and relative error of acos is less than sqrt(eps(T))
    cosθ < 1 - sqrt(eps(T)) / 8 && return acos(cosθ)
    # improved accuracy for q close to p or -p
    λ = sign(z)
    return 2 * abs(atan(norm(p .* λ .- q), norm(p .* λ .+ q)))
end

function exp!(M::AbstractProjectiveSpace, q, p, X)
    θ = norm(M, p, X)
    q .= cos(θ) .* p .+ usinc(θ) .* X
    return q
end

function get_basis(M::ProjectiveSpace{ℝ}, p, B::DiagonalizingOrthonormalBasis{ℝ})
    n = get_parameter(M.size)[1]
    return get_basis(Sphere(n), p, B)
end

@doc raw"""
    get_coordinates(M::AbstractProjectiveSpace, p, X, B::DefaultOrthonormalBasis{ℝ})

Represent the tangent vector ``X`` at point ``p`` from the [`AbstractProjectiveSpace`](@ref)
``M = 𝔽ℙ^n`` in an orthonormal basis.
This is done by unitarily transforming the hyperplane containing ``X``, whose normal is ``p``,
to the hyperplane whose normal is the ``x``-axis.

Given ``q = p \overline{λ} + x``, where
``λ = \frac{⟨x, p⟩_{\mathrm{F}}}{|⟨x, p⟩_{\mathrm{F}}|}``, ``⟨⋅, ⋅⟩_{\mathrm{F}}`` denotes the
Frobenius inner product, and ``\overline{⋅}`` denotes complex or quaternionic conjugation, the
formula for ``Y`` is
````math
\begin{pmatrix}0 \\ Y\end{pmatrix} = \left(X - q\frac{2 ⟨q, X⟩_{\mathrm{F}}}{⟨q, q⟩_{\mathrm{F}}}\right)\overline{λ}.
````
"""
get_coordinates(::AbstractProjectiveSpace{ℝ}, p, X, ::DefaultOrthonormalBasis)

function _gc_impl!(c, p, X, n::Int)
    z = p[1]
    cosθ = abs(z)
    λ = nzsign(z, cosθ)
    pend, Xend = view(p, 2:(n + 1)), view(X, 2:(n + 1))
    factor = λ' * X[1] / (1 + cosθ)
    c .= (Xend .- pend .* factor) .* λ'
    return c
end
function get_coordinates_orthonormal!(M::AbstractProjectiveSpace{ℝ}, c, p, X, ::RealNumbers)
    n = manifold_dimension(M)
    return _gc_impl!(c, p, X, n)
end
function get_coordinates_orthonormal!(M::AbstractProjectiveSpace{ℂ}, c, p, X, ::ComplexNumbers)
    n = div(manifold_dimension(M), 2)
    return _gc_impl!(c, p, X, n)
end
function get_coordinates_orthonormal!(
        M::AbstractProjectiveSpace{ℍ}, c, p, X, ::QuaternionNumbers
    )
    n = div(manifold_dimension(M), 4)
    return _gc_impl!(c, p, X, n)
end

@doc raw"""
    get_vector(M::AbstractProjectiveSpace, p, X, B::DefaultOrthonormalBasis{ℝ})

Convert a one-dimensional vector of coefficients ``X`` in the basis `B` of the tangent space
at ``p`` on the [`AbstractProjectiveSpace`](@ref) ``M=𝔽ℙ^n`` to a tangent vector ``Y`` at ``p``.
This is done by unitarily transforming the hyperplane containing ``X``, whose normal is the
``x``-axis, to the hyperplane whose normal is ``p``.

Given ``q = p \overline{λ} + x``, where
``λ = \frac{⟨x, p⟩_{\mathrm{F}}}{|⟨x, p⟩_{\mathrm{F}}|}``, ``⟨⋅, ⋅⟩_{\mathrm{F}}`` denotes the
Frobenius inner product, and ``\overline{⋅}`` denotes complex or quaternionic conjugation, the
formula for ``Y`` is
````math
Y = \left(X - q\frac{2 \left\langle q, \begin{pmatrix}0 \\ X\end{pmatrix}\right\rangle_{\mathrm{F}}}{⟨q, q⟩_{\mathrm{F}}}\right) λ.
````
"""
get_vector(::AbstractProjectiveSpace, p, X, ::DefaultOrthonormalBasis{ℝ})

function _gv_impl!(Y, p, X, n::Int)
    z = p[1]
    cosθ = abs(z)
    λ = nzsign(z, cosθ)
    pend = view(p, 2:(n + 1))
    pX = dot(pend, X)
    Y[1] = -λ * pX * λ
    Y[2:(n + 1)] .= (X .- pend .* (pX / (1 + cosθ))) .* λ
    return Y
end
function get_vector_orthonormal!(M::AbstractProjectiveSpace{ℝ}, Y, p, X, ::RealNumbers)
    n = manifold_dimension(M)
    return _gv_impl!(Y, p, X, n)
end
function get_vector_orthonormal!(M::AbstractProjectiveSpace{ℂ}, Y, p, X, ::ComplexNumbers)
    n = div(manifold_dimension(M), 2)
    return _gv_impl!(Y, p, X, n)
end
function get_vector_orthonormal!(M::AbstractProjectiveSpace{ℍ}, Y, p, X, ::QuaternionNumbers)
    n = div(manifold_dimension(M), 4)
    return _gv_impl!(Y, p, X, n)
end

injectivity_radius(::AbstractProjectiveSpace) = π / 2
injectivity_radius(::AbstractProjectiveSpace, p) = π / 2
injectivity_radius(::AbstractProjectiveSpace, ::AbstractRetractionMethod) = π / 2
injectivity_radius(::AbstractProjectiveSpace, p, ::AbstractRetractionMethod) = π / 2

@doc raw"""
    inverse_retract(M::AbstractProjectiveSpace, p, q, method::ProjectionInverseRetraction)
    inverse_retract(M::AbstractProjectiveSpace, p, q, method::PolarInverseRetraction)
    inverse_retract(M::AbstractProjectiveSpace, p, q, method::QRInverseRetraction)

Compute the equivalent inverse retraction [`ProjectionInverseRetraction`](@extref `ManifoldsBase.ProjectionInverseRetraction`),
[`PolarInverseRetraction`](@extref `ManifoldsBase.PolarInverseRetraction`) and
[`QRInverseRetraction`](@extref `ManifoldsBase.QRInverseRetraction`) on the
[`AbstractProjectiveSpace`](@ref) manifold `M```=𝔽ℙ^n``, i.e.
````math
\operatorname{retr}_p^{-1} q = q \frac{1}{⟨p, q⟩_{\mathrm{F}}} - p,
````
where ``⟨⋅, ⋅⟩_{\mathrm{F}}`` is the Frobenius inner product.

Note that this inverse retraction is equivalent to the three corresponding inverse
retractions on [`Grassmann(n+1,1,𝔽)`](@ref), where the three inverse retractions in this
case coincide.
For ``ℝℙ^n``, it is the same as the `ProjectionInverseRetraction` on the real
[`Sphere`](@ref).
"""
inverse_retract(
    ::AbstractProjectiveSpace,
    p,
    q,
    ::Union{ProjectionInverseRetraction, PolarInverseRetraction, QRInverseRetraction},
)

function inverse_retract_qr!(::AbstractProjectiveSpace, X, p, q)
    X .= q ./ dot(p, q) .- p
    return X
end
function inverse_retract_polar!(::AbstractProjectiveSpace, X, p, q)
    X .= q ./ dot(p, q) .- p
    return X
end
function inverse_retract_project!(::AbstractProjectiveSpace, X, p, q)
    X .= q ./ dot(p, q) .- p
    return X
end

@doc raw"""
    isapprox(M::AbstractProjectiveSpace, p, q; kwargs...)

Check that points `p` and `q` on the [`AbstractProjectiveSpace`](@ref) `M```=𝔽ℙ^n`` are
members of the same equivalence class, i.e. that ``p = q λ`` for some element ``λ ∈ 𝔽`` with
unit absolute value, that is, ``|λ| = 1``.
This is equivalent to the Riemannian
[`distance`](@ref distance(::AbstractProjectiveSpace, p, q)) being 0, so the test is performed by
checking that ``d_{\mathcal M}(p,q) \approx 0`` with the classical `isapprox`, which
also receives the `kwargs...` for the tolerance. `atol` defaults to the square root of the
machine epsilon of the entries of `p` and `q`.
"""
function _isapprox(M::AbstractProjectiveSpace, p, q; atol = sqrt(max_eps(p, q)), kwargs...)
    return isapprox(distance(M, p, q), 0; atol = atol, kwargs...)
end

"""
    is_flat(M::AbstractProjectiveSpace)

Return true if [`AbstractProjectiveSpace`](@ref) is of dimension 1 and false otherwise.
"""
is_flat(M::AbstractProjectiveSpace) = manifold_dimension(M) == 1

@doc raw"""
    log(M::AbstractProjectiveSpace, p, q)

Compute the logarithmic map on [`AbstractProjectiveSpace`](@ref) `M``` = 𝔽ℙ^n``,
i.e. the tangent vector whose corresponding [`geodesic`](@extref `ManifoldsBase.geodesic-Tuple{AbstractManifold, Any, Any}`) starting from `p`
reaches `q` after time 1 on `M`. The formula reads

````math
\log_p q = (q λ - \cos θ p) \frac{θ}{\sin θ},
````
where ``θ = \arccos|⟨q, p⟩_{\mathrm{F}}|`` is the
[`distance`](@ref distance(::AbstractProjectiveSpace, p, q)) between ``p`` and ``q``,
``⟨⋅, ⋅⟩_{\mathrm{F}}`` is the Frobenius inner product, and
``λ = \frac{⟨q, p⟩_{\mathrm{F}}}{|⟨q, p⟩_{\mathrm{F}}|} ∈ 𝔽`` is the unit scalar that
minimizes ``d_{𝔽^{n+1}}(p - q λ)``.
That is, ``q λ`` is the member of the equivalence class ``[q]`` that is closest to ``p`` in the
embedding.
As a result, ``\exp_p \circ \log_p \colon q ↦ q λ``.

The logarithmic maps for the real [`AbstractSphere`](@ref) ``𝕊^n`` and the real projective
space ``ℝℙ^n`` are identical when ``p`` and ``q`` are in the same hemisphere.
"""
log(::AbstractProjectiveSpace, p, q)

function log!(M::AbstractProjectiveSpace, X, p, q)
    z = dot(q, p)
    cosθ = abs(z)
    λ = nzsign(z, cosθ)
    X .= (q .* λ .- cosθ .* p) ./ usinc_from_cos(cosθ)
    return project!(M, X, p, X)
end

@doc raw"""
    manifold_dimension(M::AbstractProjectiveSpace{𝔽}) where {𝔽}

Return the real dimension of the [`AbstractProjectiveSpace`](@ref) `M`, respectively i.e.
the real dimension of the embedding minus the real dimension of the field `𝔽`.
"""
function manifold_dimension(M::AbstractProjectiveSpace{𝔽}) where {𝔽}
    return manifold_dimension(get_embedding(M)) - real_dimension(𝔽)
end

@doc raw"""
    manifold_volume(M::AbstractProjectiveSpace{ℝ})

Volume of the ``n``-dimensional [`AbstractProjectiveSpace`](@ref) `M`. The formula reads:

````math
\frac{\pi^{(n+1)/2}}{Γ((n+1)/2)},
````

where ``Γ`` denotes the [Gamma function](https://en.wikipedia.org/wiki/Gamma_function).
For details see [BoyaSudarshanTilma:2003](@cite).
"""
function manifold_volume(M::AbstractProjectiveSpace{ℝ})
    n = manifold_dimension(M) + 1
    return pi^(n / 2) / gamma(n / 2)
end

"""
    mean(
        M::AbstractProjectiveSpace,
        x::AbstractVector,
        [w::AbstractWeights,]
        method = GeodesicInterpolationWithinRadius(π/4);
        kwargs...,
    )

Compute the Riemannian [`mean`](@ref mean(M::AbstractManifold, args...)) of points in vector `x`
using [`GeodesicInterpolationWithinRadius`](@extref `ManifoldsBase.GeodesicInterpolationWithinRadius`).
"""
mean(::AbstractProjectiveSpace, ::Any...)

@doc raw"""
    mean(
        M::AbstractProjectiveSpace,
        x::AbstractVector,
        w::AbstractWeights,
        ::ExtrinsicEstimation{EfficientEstimator},
    )

Compute the extrinsic mean of `x`, where a point `p`, written as a column, is embedded as the
orthogonal projector ``pp^{\mathrm{H}}`` on the line it represents. The result is the leading
eigenvector of the weighted mean of these projectors. It does not depend on the choice of
representatives of points.
"""
mean(::AbstractProjectiveSpace, ::AbstractVector, ::AbstractWeights, ::ExtrinsicEstimation{EfficientEstimator})
function Statistics.mean!(
        ::AbstractProjectiveSpace, y, x::AbstractVector, w::AbstractWeights, ::ExtrinsicMean;
        kwargs...,
    )
    q, _ = _leading_eigenvectors(_sum_projectors(map(vec, x), w), 1)
    return copyto!(y, q)
end

function default_approximation_method(::AbstractProjectiveSpace, ::typeof(mean))
    return GeodesicInterpolationWithinRadius(π / 4)
end

function mid_point!(M::ProjectiveSpace, q, p1, p2)
    z = dot(p2, p1)
    λ = nzsign(z)
    q .= p1 .+ p2 .* λ
    project!(M, q, q)
    return q
end

@doc raw"""
    project(M::AbstractProjectiveSpace, p)

Orthogonally project the point `p` from the embedding onto the
[`AbstractProjectiveSpace`](@ref) `M`:
````math
\operatorname{proj}(p) = \frac{p}{\lVert p \rVert}_{\mathrm{F}},
````
where ``\lVert ⋅ \rVert_{\mathrm{F}}`` denotes the Frobenius norm.
This is identical to projection onto the [`AbstractSphere`](@ref).
"""
project(::AbstractProjectiveSpace, ::Any)

project!(::AbstractProjectiveSpace, q, p) = (q .= p ./ norm(p))

@doc raw"""
    project(M::AbstractProjectiveSpace, p, X)

Orthogonally project the point `X` onto the tangent space at `p` on the
[`AbstractProjectiveSpace`](@ref) `M`:

````math
\operatorname{proj}_p (X) = X - p⟨p, X⟩_{\mathrm{F}},
````
where ``⟨⋅, ⋅⟩_{\mathrm{F}}`` denotes the Frobenius inner product.
For the real [`AbstractSphere`](@ref) and `AbstractProjectiveSpace`, this projection is the
same.
"""
project(::AbstractProjectiveSpace, ::Any, ::Any)

project!(::AbstractProjectiveSpace, Y, p, X) = (Y .= X .- p .* dot(p, X))

@doc raw"""
    representation_size(M::AbstractProjectiveSpace)

Return the size points on the [`AbstractProjectiveSpace`](@ref) `M` are represented as,
i.e., the representation size of the embedding.
"""
function representation_size(M::ArrayProjectiveSpace)
    return get_parameter(M.size)
end
function representation_size(M::ProjectiveSpace)
    n = get_parameter(M.size)[1]
    return (n + 1,)
end

@doc raw"""
    retract(M::AbstractProjectiveSpace, p, X, method::ProjectionRetraction)
    retract(M::AbstractProjectiveSpace, p, X, method::PolarRetraction)
    retract(M::AbstractProjectiveSpace, p, X, method::QRRetraction)

Compute the equivalent retraction [`ProjectionRetraction`](@extref `ManifoldsBase.ProjectionRetraction`),
[`PolarRetraction`](@extref `ManifoldsBase.PolarRetraction`)
and [`QRRetraction`](@extref `ManifoldsBase.QRRetraction`) on the [`AbstractProjectiveSpace`](@ref) manifold `M```=𝔽ℙ^n``,
i.e.
````math
\operatorname{retr}_p X = \operatorname{proj}_p(p + X).
````

Note that this retraction is equivalent to the three corresponding retractions on
[`Grassmann(n+1,1,𝔽)`](@ref), where in this case they coincide.
For ``ℝℙ^n``, it is the same as the `ProjectionRetraction` on the real [`Sphere`](@ref).
"""
retract(
    ::AbstractProjectiveSpace,
    p,
    X,
    ::Union{ProjectionRetraction, PolarRetraction, QRRetraction},
)

function ManifoldsBase.retract_polar!(M::AbstractProjectiveSpace, q, p, X)
    q .= p .+ X
    return project!(M, q, q)
end
function ManifoldsBase.retract_polar_fused!(M::AbstractProjectiveSpace, q, p, X, t::Number)
    q .= p .+ t .* X
    return project!(M, q, q)
end

function ManifoldsBase.retract_project!(M::AbstractProjectiveSpace, q, p, X)
    q .= p .+ X
    return project!(M, q, q)
end

function ManifoldsBase.retract_project_fused!(M::AbstractProjectiveSpace, q, p, X, t::Number)
    q .= p .+ t .* X
    return project!(M, q, q)
end

function ManifoldsBase.retract_qr!(M::AbstractProjectiveSpace, q, p, X)
    q .= p .+ X
    return project!(M, q, q)
end
function ManifoldsBase.retract_qr_fused!(M::AbstractProjectiveSpace, q, p, X, t::Number)
    q .= p .+ t .* X
    return project!(M, q, q)
end

function Base.show(io::IO, ::ProjectiveSpace{𝔽, TypeParameter{Tuple{n}}}) where {n, 𝔽}
    return print(io, "ProjectiveSpace($(n), $(𝔽))")
end
function Base.show(io::IO, M::ProjectiveSpace{𝔽, Tuple{Int}}) where {𝔽}
    n = get_parameter(M.size)[1]
    return print(io, "ProjectiveSpace($(n), $(𝔽); parameter=:field)")
end
function Base.show(io::IO, ::ArrayProjectiveSpace{𝔽, TypeParameter{tn}}) where {tn <: Tuple, 𝔽}
    return print(io, "ArrayProjectiveSpace($(join(tn.parameters, ", ")); field=$(𝔽))")
end
function Base.show(io::IO, M::ArrayProjectiveSpace{𝔽, <:Tuple}) where {𝔽}
    n = M.size
    return print(io, "ArrayProjectiveSpace($(join(n, ", ")); field=$(𝔽), parameter=:field)")
end

@doc raw"""
    parallel_transport_to(M::AbstractProjectiveSpace, p, X, q)

Parallel transport a vector `X` from the tangent space at a point `p` on the
[`AbstractProjectiveSpace`](@ref) `M```=𝔽ℙ^n`` to the tangent space at another point `q`.

This implementation proceeds by transporting ``X`` to ``T_{q λ} M`` using the same approach as
[`parallel_transport_direction`](@ref parallel_transport_direction(::AbstractProjectiveSpace, p, X, d)),
where ``λ = \frac{⟨q, p⟩_{\mathrm{F}}}{|⟨q, p⟩_{\mathrm{F}}|} ∈ 𝔽`` is the unit scalar that
takes ``q`` to the member ``q λ`` of its equivalence class ``[q]`` closest to ``p`` in the
embedding.
It then maps the transported vector from ``T_{q λ} M`` to ``T_{q} M``.
The resulting transport to ``T_{q} M`` is
````math
\mathcal{P}_{q ← p}(X) = \left(X - \left(p \frac{\sin θ}{θ} + d \frac{1 - \cos θ}{θ^2}\right) ⟨d, X⟩_p\right) \overline{λ},
````
where ``d = \log_p q`` is the direction of the transport, ``θ = \lVert d \rVert_p`` is the
[`distance`](@ref distance(::AbstractProjectiveSpace, p, q)) between ``p`` and ``q``, and
``\overline{⋅}`` denotes complex or quaternionic conjugation.
"""
parallel_transport_to(::AbstractProjectiveSpace, ::Any, ::Any, ::Any)

function parallel_transport_to!(::AbstractProjectiveSpace, Y, p, X, q)
    z = dot(q, p)
    λ = nzsign(z)
    m = p .+ q .* λ # un-normalized midpoint
    mnorm2 = real(dot(m, m))
    factor = λ' * dot(q, X) * (2 / mnorm2) # λ' * dot(q, X) ≡ dot(q * λ, X)
    # multiply by λ' to bring from T_{\exp_p(\log_p q)} M to T_q M
    # this ensures that subsequent functions like `exp(M, q, Y)` do the right thing
    Y .= (X .- m .* factor) .* λ'
    return Y
end
function vector_transport_to_project!(M::AbstractProjectiveSpace, Y, p, X, q)
    project!(M, Y, q, X)
    return Y
end

@doc raw"""
    parallel_transport_direction(M::AbstractProjectiveSpace, p, X, d)

Parallel transport a vector `X` from the tangent space at a point `p` on the
[`AbstractProjectiveSpace`](@ref) `M` along the [`geodesic`](@extref `ManifoldsBase.geodesic-Tuple{AbstractManifold, Any, Any}`) in the direction
indicated by the tangent vector `d`, i.e.

````math
\mathcal{P}_{\exp_p (d) ← p}(X) = X - \left(p \frac{\sin θ}{θ} + d \frac{1 - \cos θ}{θ^2}\right) ⟨d, X⟩_p,
````

where ``θ = \lVert d \rVert``, and ``⟨⋅, ⋅⟩_p`` is the [`inner`](@ref) product at the point ``p``.
For the real projective space, this is equivalent to the same vector transport on the real
[`AbstractSphere`](@ref).
"""
parallel_transport_direction(::AbstractProjectiveSpace, ::Any, ::Any, ::Any)

function parallel_transport_direction!(M::AbstractProjectiveSpace, Y, p, X, d)
    θ = norm(M, p, d)
    cosθ = cos(θ)
    dX = inner(M, p, d, X)
    α = usinc(θ) * dX
    β = ifelse(iszero(θ), zero(cosθ), (1 - cosθ) / θ^2) * dX
    Y .= X .- p .* α .- d .* β
    return Y
end

function Random.rand!(
        rng::AbstractRNG, M::AbstractProjectiveSpace, pX;
        vector_at = nothing, σ::Real = one(real(float(eltype(pX)))),
    )
    if vector_at === nothing
        randn!(rng, pX)
        project!(M, pX, pX)
    else
        randn!(rng, pX)
        pX .*= σ
        project!(M, pX, vector_at, pX) #project to TpM (keeps Gaussianness)
    end
    return pX
end
