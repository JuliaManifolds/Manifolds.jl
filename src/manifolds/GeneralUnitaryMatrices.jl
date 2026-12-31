@doc """
    AbstractMatrixType

A plain type to distinguish different types of matrices, for example [`DeterminantOneMatrixType`](@ref)
and [`AbsoluteDeterminantOneMatrixType`](@ref).
"""
abstract type AbstractMatrixType end

@doc """
    DeterminantOneMatrixType <: AbstractMatrixType

A type to indicate that we require special (orthogonal / unitary) matrices, i.e. of determinant 1.
"""
struct DeterminantOneMatrixType <: AbstractMatrixType end

@doc """
    AbsoluteDeterminantOneMatrixType <: AbstractMatrixType

A type to indicate that we require (orthogonal / unitary) matrices with normed determinant,
i.e. that the absolute value of the determinant is 1.
"""
struct AbsoluteDeterminantOneMatrixType <: AbstractMatrixType end

@doc raw"""
    GeneralUnitaryMatrices{𝔽, T, S<:AbstractMatrixType} <: AbstractDecoratorManifold

A common parametric type for matrices with a unitary property of size ``n×n`` over the field ``𝔽``
which additionally have the `AbstractMatrixType`, e.g. are [`DeterminantOneMatrixType`](@ref).
"""
struct GeneralUnitaryMatrices{𝔽, T, S <: AbstractMatrixType} <: AbstractDecoratorManifold{𝔽}
    size::T
end

function GeneralUnitaryMatrices(
        n::Int, field, matrix_type::Type{<:AbstractMatrixType};
        parameter::Symbol = :type,
    )
    n < 0 && throw(
        DomainError(n, "The matrix size n of general unitary matrices must be nonnegative, but was $(n).")
    )
    size = wrap_type_parameter(parameter, (n,))
    return GeneralUnitaryMatrices{field, typeof(size), matrix_type}(size)
end


@doc raw"""
    change_metric(M::GeneralUnitaryMatrices, ::EuclideanMetric, p, X)

Change `X` to the corresponding vector with respect to the metric of the [`GeneralUnitaryMatrices`](@ref) `M`,
which is just the identity, since the manifold is isometrically embedded.
"""
change_metric(M::GeneralUnitaryMatrices, ::EuclideanMetric, ::Any, ::Any)

function change_metric!(::GeneralUnitaryMatrices, Y, ::EuclideanMetric, p, X)
    copyto!(Y, X)
    return Y
end

@doc raw"""
    change_representer(M::GeneralUnitaryMatrices, ::EuclideanMetric, p, X)

Change `X` to the corresponding representer of a cotangent vector at `p`.
Since the [`GeneralUnitaryMatrices`](@ref) manifold `M` is isometrically embedded, this is the identity.
"""
change_representer(::GeneralUnitaryMatrices, ::EuclideanMetric, ::Any, ::Any)

function change_representer!(::GeneralUnitaryMatrices, Y, ::EuclideanMetric, p, X)
    copyto!(Y, X)
    return Y
end

@doc raw"""
    check_point(M::UnitaryMatrices, p; kwargs...)
    check_point(M::OrthogonalMatrices, p; kwargs...)
    check_point(M::GeneralUnitaryMatrices, p; kwargs...)

Check whether `p` is a valid point on the [`UnitaryMatrices`](@ref) or [`OrthogonalMatrices`] `M`,
i.e. that ``p`` has a determinant of absolute value one.

The tolerance for the last test can be set using the `kwargs...`.
"""
function check_point(
        M::GeneralUnitaryMatrices{𝔽, <:Any, AbsoluteDeterminantOneMatrixType}, p;
        kwargs...,
    ) where {𝔽}
    if !isapprox(abs(det(p)), one(eltype(p)); kwargs...)
        return DomainError(
            abs(det(p)),
            "The absolute value of the determinant of $p has to be 1 but it is $(abs(det(p)))",
        )
    end
    if !isapprox(p' * p, one(p); kwargs...)
        return DomainError(
            norm(p' * p - one(p)), "$p must be orthogonal but it's not at kwargs $kwargs"
        )
    end
    return nothing
end

@doc raw"""
    check_point(M::Rotations, p; kwargs...)

Check whether `p` is a valid point on the [`UnitaryMatrices`](@ref) `M`,
i.e. that ``p`` has a determinant of absolute value one, i.e. that ``p^{\mathrm{H}}p = \mathrm{I}_n``

The tolerance for the last test can be set using the `kwargs...`.
"""
function check_point(
        M::GeneralUnitaryMatrices{𝔽, <:Any, DeterminantOneMatrixType}, p;
        kwargs...,
    ) where {𝔽}
    if !isapprox(det(p), one(eltype(p)); kwargs...)
        return DomainError(det(p), "The determinant of $p has to be +1 but it is $(det(p))")
    end
    if !isapprox(p' * p, one(p); kwargs...)
        return DomainError(
            norm(p' * p - one(p)), "$p must be orthogonal but it's not at kwargs $kwargs"
        )
    end
    return nothing
end

function check_size(M::GeneralUnitaryMatrices, p)
    n = get_parameter(M.size)[1]
    m = size(p)
    if length(m) != 2
        return DomainError(
            size(p),
            "The point $p is not a matrix (expected a length of size to be 2, got $(length(size(p))))",
        )
    end
    if m != (n, n)
        return DomainError(
            size(p), "The point $p is not a matrix of size $((n, n)), but $(size(p))."
        )
    end
    return nothing
end
function check_size(M::GeneralUnitaryMatrices, p, X)
    n = get_parameter(M.size)[1]
    m = size(X)
    if length(size(X)) != 2
        return DomainError(
            size(X),
            "The tangent vector $X is not a matrix (expected a length of size to be 2, got $(length(size(X))))",
        )
    end
    if m != (n, n)
        return DomainError(
            size(X), "The tangent vector $X is not a matrix of size $((n, n)), but $(size(X))."
        )
    end
    return nothing
end

@doc raw"""
    check_vector(M::UnitaryMatrices, p, X; kwargs... )
    check_vector(M::OrthogonalMatrices, p, X; kwargs... )
    check_vector(M::Rotations, p, X; kwargs... )
    check_vector(M::GeneralUnitaryMatrices, p, X; kwargs... )

Check whether `X` is a tangent vector to `p` on the [`UnitaryMatrices`](@ref)
space `M`, i.e. after [`check_point`](@ref)`(M,p)`, `X` has to be skew symmetric (Hermitian)
and orthogonal to `p`.

The tolerance for the last test can be set using the `kwargs...`.
"""
function check_vector(M::GeneralUnitaryMatrices{𝔽}, p, X; kwargs...) where {𝔽}
    n = get_parameter(M.size)[1]
    return check_point(SkewHermitianMatrices(n, 𝔽), X; kwargs...)
end

@doc raw"""
    cos_angles_4d_rotation_matrix(R)

4D rotations can be described by two orthogonal planes that are unchanged by
the action of the rotation (vectors within a plane rotate only within the
plane). The cosines of the two angles ``α,β`` of rotation about these planes may be
obtained from the distinct real parts of the eigenvalues of the rotation
matrix. This function computes these more efficiently by solving the system

```math
\begin{aligned}
\cos α + \cos β &= \frac{1}{2} \operatorname{tr}(R)\\
\cos α \cos β &= \frac{1}{8} \operatorname{tr}(R)^2
                 - \frac{1}{16} \operatorname{tr}((R - R^T)^2) - 1.
\end{aligned}
```

By convention, the returned values are sorted in decreasing order.
See also [`angles_4d_skew_sym_matrix`](@ref).
"""
function cos_angles_4d_rotation_matrix(R)
    a = tr(R)
    b = sqrt(clamp(2 * dot(transpose(R), R) - a^2 + 8, 0, Inf))
    return ((a + b) / 4, (a - b) / 4)
end

decorated_manifold(M::GeneralUnitaryMatrices) = get_embedding(M)

function default_approximation_method(::GeneralUnitaryMatrices{ℝ}, ::typeof(mean))
    return GeodesicInterpolationWithinRadius(π / 2 / √2)
end

default_vector_transport_method(::GeneralUnitaryMatrices) = ProjectionTransport()

embed(::GeneralUnitaryMatrices, p) = p

@doc raw"""
    embed(M::GeneralUnitaryMatrices, p, X)

Embed the tangent vector `X` at point `p` in `M` from
its Lie algebra representation (set of skew matrices) into the
Riemannian submanifold representation

The formula reads
```math
X_{\text{embedded}} = p * X
```
"""
embed(::GeneralUnitaryMatrices, p, X)

function embed!(::GeneralUnitaryMatrices, Y, p, X)
    # mul! does not support an output aliased with an input
    Y === X && return copyto!(Y, p * X)
    return mul!(Y, p, X)
end

@doc raw"""
    exp(M::Rotations, p, X)
    exp(M::OrthogonalMatrices, p, X)
    exp(M::UnitaryMatrices, p, X)

Compute the exponential map, that is, since ``X`` is represented in the Lie algebra,

```math
exp_p(X) = p\mathrm{e}^X
```

For different sizes, like ``n=2,3,4``, there are specialized implementations.

The algorithm used is a more numerically stable form of those proposed in
[GallierXu:2002](@cite) and [AndricaRohan:2013](@cite).
"""
exp(::GeneralUnitaryMatrices, p, X)

function exp!(M::GeneralUnitaryMatrices, q, p, X)
    return copyto!(M, q, p * exp(X))
end
function ManifoldsBase.exp_fused!(M::GeneralUnitaryMatrices, q, p, X, t::Number)
    return copyto!(M, q, p * exp(t * X))
end

function exp(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p::SMatrix, X::SMatrix)
    θ = get_coordinates(M, p, X, DefaultOrthogonalBasis())[1]
    sinθ, cosθ = sincos(θ)
    return p * SA[cosθ -sinθ; sinθ cosθ]
end
function ManifoldsBase.exp_fused(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p::SMatrix, X::SMatrix, t::Real
    )
    return exp(M, p, t * X)
end
@doc raw"""
    exp(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, p::SMatrix, X::SMatrix)

Compute the exponential map on the three by three real [`GeneralUnitaryMatrices`](@ref) `M`
for static matrices by the Rodrigues formula, Proposition 2.7 in [GallierQuaintance:2020](@cite),

```math
\exp_p X = p\mathrm{e}^X = p\bigl(I + aX + bX^2\bigr),
\qquad a = \frac{\sin θ}{θ},
\qquad b = \frac{1 - \cos θ}{θ^2},
\qquad θ = \frac{\lVert X \rVert_p}{\sqrt{2}}.
```

If ``θ^2`` evaluates to zero, ``a = 1 - θ^2/6`` and ``b = 1/2 - θ^2/24`` are used instead, the
first two terms of the series of ``a`` and ``b`` in the proof of Proposition 2.7, page 32, in
[GallierQuaintance:2020](@cite).
"""
function exp(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, p::SMatrix, X::SMatrix)
    θ = norm(M, p, X) / sqrt(2)
    if iszero(θ^2)
        a = 1 - θ^2 / 6
        b = 1 / 2 - θ^2 / 24
    else
        a = sin(θ) / θ
        b = (1 - cos(θ)) / θ^2
    end
    pinvq = I + a .* X .+ b .* (X^2)
    return p * pinvq
end
function exp!(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, q, p, X)
    @assert size(q) == (2, 2)
    θ = get_coordinates(M, p, X, DefaultOrthogonalBasis())[1]
    sinθ, cosθ = sincos(θ)
    return copyto!(q, p * SA[cosθ -sinθ; sinθ cosθ])
end
function ManifoldsBase.exp_fused!(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, q, p, X, t::Real
    )
    @assert size(q) == (2, 2)
    θ = get_coordinates(M, p, X, DefaultOrthogonalBasis())[1]
    sinθ, cosθ = sincos(t * θ)
    return copyto!(q, p * SA[cosθ -sinθ; sinθ cosθ])
end
function exp!(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, q, p, X)
    return exp_fused!(M, q, p, X, one(eltype(X)))
end
@doc raw"""
    exp_fused!(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, q, p, X, t::Real)

Compute ``\exp_p(tX)`` on the three by three real [`GeneralUnitaryMatrices`](@ref) `M` and store
the result in `q`, by the Rodrigues formula, Proposition 2.7 in [GallierQuaintance:2020](@cite),

```math
\exp_p(tX) = p\mathrm{e}^{tX} = p\bigl(I + a\,tX + b\,t^2X^2\bigr),
\qquad a = \frac{\sin θ}{θ},
\qquad b = \frac{1 - \cos θ}{θ^2},
\qquad θ = \frac{\lvert t \rvert \lVert X \rVert_p}{\sqrt{2}}.
```

If ``θ^2`` evaluates to zero, ``a = 1 - θ^2/6`` and ``b = 1/2 - θ^2/24`` are used instead, the
first two terms of the series of ``a`` and ``b`` in the proof of Proposition 2.7, page 32, in
[GallierQuaintance:2020](@cite).
"""
function ManifoldsBase.exp_fused!(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, q, p, X, t::Real
    )
    θ = abs(t) * norm(M, p, X) / sqrt(2)
    if iszero(θ^2)
        a = 1 - θ^2 / 6
        b = 1 / 2 - θ^2 / 24
    else
        a = sin(θ) / θ
        b = (1 - cos(θ)) / θ^2
    end
    pinvq = I + a .* t .* X .+ b .* t^2 .* (X^2)
    return copyto!(q, p * pinvq)
end
function ManifoldsBase.exp_fused!(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{4}}}, q, p, X, t::Real
    )
    return exp!(M, q, p, t * X)
end
function exp!(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{4}}}, q, p, X)
    T = eltype(X)
    α, β = angles_4d_skew_sym_matrix(X)
    sinα, cosα = sincos(α)
    sinβ, cosβ = sincos(β)
    α² = α^2
    β² = β^2
    Δ = β² - α²
    if !isapprox(Δ, 0; atol = 1.0e-6)  # Case α > β ≥ 0
        sincα = sinα / α
        sincβ = β == 0 ? one(T) : sinβ / β
        a₀ = (β² * cosα - α² * cosβ) / Δ
        a₁ = (β² * sincα - α² * sincβ) / Δ
        a₂ = (cosα - cosβ) / Δ
        a₃ = (sincα - sincβ) / Δ
    elseif α == 0 # Case α = β = 0
        a₀ = one(T)
        a₁ = one(T)
        a₂ = T(1 / 2)
        a₃ = T(1 / 6)
    else  # Case α ⪆ β ≥ 0, α ≠ 0
        sincα = sinα / α
        r = β / α
        c = 1 / (1 + r)
        d = α * (α - β) / 2
        if α < 1.0e-2
            e = @evalpoly(α², T(1 / 3), T(-1 / 30), T(1 / 840), T(-1 / 45360))
        else
            e = (sincα - cosα) / α²
        end
        a₀ = (α * sinα + (1 + r - d) * cosα) * c
        a₁ = ((3 - d) * sincα - (2 - r) * cosα) * c
        a₂ = (sincα - (1 - r) / 2 * cosα) * c
        a₃ = (e + (1 - r) * (e - sincα / 2)) * c
    end

    X² = X * X
    X³ = X² * X
    pinvq = a₀ * I + a₁ .* X .+ a₂ .* X² .+ a₃ .* X³
    return copyto!(q, p * pinvq)
end

@doc raw"""
    get_coordinates(M::Rotations, p, X)
    get_coordinates(M::OrthogonalMatrices, p, X)
    get_coordinates(M::UnitaryMatrices, p, X)

Extract the unique tangent vector components ``X^i`` at point `p` on [`Rotations`](@ref)
``\mathrm{SO}(n)`` from the matrix representation `X` of the tangent
vector.

The basis on the Lie algebra ``𝔰𝔬(n)`` is chosen such that
for ``\mathrm{SO}(2)``, ``X^1 = θ = X_{21}`` is the angle of rotation, and
for ``\mathrm{SO}(3)``, ``(X^1, X^2, X^3) = (X_{32}, X_{13}, X_{21}) = θ u`` is the
angular velocity and axis-angle representation, where ``u`` is the unit vector
along the axis of rotation.

For ``\mathrm{SO}(n)`` where ``n ≥ 4``, the additional elements of ``X^i`` are
``X^{j (j - 3)/2 + k + 1} = X_{jk}``, for ``j ∈ [4,n], k ∈ [1,j)``.
"""
get_coordinates(::GeneralUnitaryMatrices{ℝ}, ::Any...)
function get_coordinates(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}},
        p,
        X,
        ::DefaultOrthogonalBasis{ℝ, TangentSpaceType},
    )
    return [X[2]]
end
function get_coordinates(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}},
        p::SMatrix, X::SMatrix, ::DefaultOrthogonalBasis{ℝ, TangentSpaceType},
    )
    return SA[X[2]]
end

function get_coordinates(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}},
        p::SMatrix, X::SMatrix, ::DefaultOrthogonalBasis{ℝ, TangentSpaceType},
    )
    return SA[X[3, 2], X[1, 3], X[2, 1]]
end
function get_coordinates_orthogonal(M::GeneralUnitaryMatrices{ℝ}, p, X, N)
    Y = allocate_result(M, get_coordinates, p, X, DefaultOrthogonalBasis(N))
    return get_coordinates_orthogonal!(M, Y, p, X, N)
end

function get_coordinates_orthogonal!(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{1}}}, c, p, X, ::RealNumbers
    )
    return c
end
function get_coordinates_orthogonal!(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, c, p, X, ::RealNumbers
    )
    c[1] = X[2]
    return c
end
function get_coordinates_orthogonal!(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{n}}}, c, p, X, ::RealNumbers
    ) where {n}
    @assert length(c) == manifold_dimension(M)
    @assert size(X) == (n, n)
    @inbounds begin
        c[1] = X[3, 2]
        c[2] = X[1, 3]
        c[3] = X[2, 1]
        k = 4
        for i in 4:n, j in 1:(i - 1)
            c[k] = X[i, j]
            k += 1
        end
    end
    return c
end
function get_coordinates_orthogonal!(
        M::GeneralUnitaryMatrices{ℝ, Tuple{Int}}, c, p, X, ::RealNumbers
    )
    n = get_parameter(M.size)[1]
    @assert length(c) == manifold_dimension(M)
    @assert size(X) == (n, n)
    if n == 2
        c[1] = X[2]
    elseif n > 2
        @inbounds begin
            c[1] = X[3, 2]
            c[2] = X[1, 3]
            c[3] = X[2, 1]
            k = 4
            for i in 4:n, j in 1:(i - 1)
                c[k] = X[i, j]
                k += 1
            end
        end
    end
    return c
end
function get_coordinates_orthonormal!(M::GeneralUnitaryMatrices{ℝ}, c, p, X, num::RealNumbers)
    T = Base.promote_eltype(p, X)
    get_coordinates_orthogonal!(M, c, p, X, num)
    c .*= sqrt(T(2))
    return c
end

@doc raw"""
    get_embedding(M::OrthogonalMatrices)
    get_embedding(M::Rotations)
    get_embedding(M::UnitaryMatrices)

Return the embedding, i.e. The ``\mathbb F^{n×n}``, where ``\mathbb F = \mathbb R`` for the
first two and ``\mathbb F = \mathbb C`` for the unitary matrices.
"""
function get_embedding(::GeneralUnitaryMatrices{𝔽, TypeParameter{Tuple{n}}}) where {n, 𝔽}
    return Euclidean(n, n; field = 𝔽)
end
function get_embedding(M::GeneralUnitaryMatrices{𝔽, Tuple{Int}}) where {𝔽}
    n = get_parameter(M.size)[1]
    return Euclidean(n, n; field = 𝔽, parameter = :field)
end

function ManifoldsBase.get_embedding_type(::GeneralUnitaryMatrices)
    return ManifoldsBase.EmbeddedManifoldType()
end
function ManifoldsBase.get_embedding_type(
        ::GeneralUnitaryMatrices, ::Type{<:Quaternions.Quaternion}
    )
    return ManifoldsBase.EmbeddedManifoldType(ManifoldsBase.IndirectEmbedding())
end
@doc raw"""
    get_vector(M::OrthogonalMatrices, p, Xⁱ, B::DefaultOrthogonalBasis)
    get_vector(M::Rotations, p, Xⁱ, B::DefaultOrthogonalBasis)

Convert the unique tangent vector components `Xⁱ` at point `p` on [`Rotations`](@ref)
or [`OrthogonalMatrices`](@ref)
to the matrix representation ``X`` of the tangent vector. See
[`get_coordinates`](@ref get_coordinates(::GeneralUnitaryMatrices, ::Any...)) for the conventions used.
"""
get_vector(::GeneralUnitaryMatrices{ℝ}, ::Any...)

function get_vector_orthogonal(M::GeneralUnitaryMatrices{ℝ}, p, c, N::RealNumbers)
    Y = allocate_result(M, get_vector, p, c)
    return get_vector_orthogonal!(M, Y, p, c, N)
end

function get_vector_orthogonal(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p::SMatrix, Xⁱ, ::RealNumbers
    )
    return @SMatrix [0 -Xⁱ[]; Xⁱ[] 0]
end
function get_vector_orthogonal(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, p::SMatrix, c, ::RealNumbers
    )
    return @SMatrix [0 -c[3] c[2]; c[3] 0 -c[1]; -c[2] c[1] 0]
end

function get_vector_orthogonal!(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{1}}},
        X, p, c::AbstractVector, ::RealNumbers,
    )
    return X .= 0
end
function get_vector_orthogonal!(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}},
        X, p, c::AbstractVector, N::RealNumbers,
    )
    return get_vector_orthogonal!(M, X, p, c[1], N)
end
function get_vector_orthogonal!(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, X, p, c::Real, ::RealNumbers
    )
    @assert length(X) == 4
    @inbounds begin
        X[1] = 0
        X[2] = c
        X[3] = -c
        X[4] = 0
    end
    return X
end
function get_vector_orthogonal!(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{n}}},
        X, p, c::AbstractVector, ::RealNumbers,
    ) where {n}
    @assert size(X) == (n, n)
    @assert length(c) == manifold_dimension(M)
    @assert n > 2
    @inbounds begin
        X[1, 1] = 0
        X[1, 2] = -c[3]
        X[1, 3] = c[2]
        X[2, 1] = c[3]
        X[2, 2] = 0
        X[2, 3] = -c[1]
        X[3, 1] = -c[2]
        X[3, 2] = c[1]
        X[3, 3] = 0
        k = 4
        for i in 4:n
            for j in 1:(i - 1)
                X[i, j] = c[k]
                X[j, i] = -c[k]
                k += 1
            end
            X[i, i] = 0
        end
    end
    return X
end
function get_vector_orthogonal!(
        M::GeneralUnitaryMatrices{ℝ, Tuple{Int}}, X, p, Xⁱ, ::RealNumbers
    )
    n = get_parameter(M.size)[1]
    @assert size(X) == (n, n)
    @assert length(Xⁱ) == manifold_dimension(M)
    if n == 1
        X .= 0
    elseif n == 2
        @inbounds begin
            X[1] = 0
            X[2] = Xⁱ[1]
            X[3] = -Xⁱ[1]
            X[4] = 0
        end
    else
        @inbounds begin
            X[1, 1] = 0
            X[1, 2] = -Xⁱ[3]
            X[1, 3] = Xⁱ[2]
            X[2, 1] = Xⁱ[3]
            X[2, 2] = 0
            X[2, 3] = -Xⁱ[1]
            X[3, 1] = -Xⁱ[2]
            X[3, 2] = Xⁱ[1]
            X[3, 3] = 0
            k = 4
            for i in 4:n
                for j in 1:(i - 1)
                    X[i, j] = Xⁱ[k]
                    X[j, i] = -Xⁱ[k]
                    k += 1
                end
                X[i, i] = 0
            end
        end
    end
    return X
end
function get_vector_orthonormal(M::GeneralUnitaryMatrices{ℝ}, p, Xⁱ, N::RealNumbers)
    return get_vector_orthogonal(M, p, Xⁱ, N) ./ sqrt(eltype(Xⁱ)(2))
end

function get_vector_orthonormal!(
        M::GeneralUnitaryMatrices{ℝ}, X, p, Xⁱ::AbstractVector, N::RealNumbers
    )
    T = Base.promote_eltype(p, X)
    get_vector_orthogonal!(M, X, p, Xⁱ, N)
    X ./= sqrt(T(2))
    return X
end

@doc raw"""
    injectivity_radius(M::GeneralUnitaryMatrices)

Return the injectivity radius for general unitary matrix manifolds, which is[^1]

````math
    \operatorname{inj}_{\mathrm{U}(n)} = π.
````
"""
injectivity_radius(::GeneralUnitaryMatrices) = π

@doc raw"""
    injectivity_radius(M::Rotations)
    injectivity_radius(M::OrthogonalMatrices)
    injectivity_radius(M::Rotations, ::ExponentialRetraction)
    injectivity_radius(M::OrthogonalMatrices, ::ExponentialRetraction)

Return the radius of injectivity on the [`Rotations`](@ref) and [`OrthogonalMatrices`](@ref) `M`
of ``n×n`` matrices, which is ``π\sqrt{2}`` for ``n ≥ 2``[^1] and ``0`` for ``n = 1``.

[^1]:
    > For a derivation of the injectivity radius, see [sethaxen.com/blog/2023/02/the-injectivity-radii-of-the-unitary-groups/](https://sethaxen.com/blog/2023/02/the-injectivity-radii-of-the-unitary-groups/).
"""
function injectivity_radius(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{n}}}) where {n}
    return π * sqrt(2.0)
end
function injectivity_radius(M::GeneralUnitaryMatrices{ℝ, Tuple{Int}})
    n = get_parameter(M.size)[1]
    return n == 1 ? 0.0 : π * sqrt(2.0)
end
injectivity_radius(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{1}}}) = 0.0

# Resolve ambiguity on Rotations and Orthogonal
function _injectivity_radius(M::GeneralUnitaryMatrices{ℝ}, ::ExponentialRetraction)
    n = get_parameter(M.size)[1]
    return n == 1 ? 0.0 : π * sqrt(2.0)
end
function _injectivity_radius(M::GeneralUnitaryMatrices{ℝ}, ::PolarRetraction)
    n = get_parameter(M.size)[1]
    return n == 1 ? 0.0 : π / sqrt(2.0)
end

inner(::GeneralUnitaryMatrices, p, X, Y) = dot(X, Y)

@doc raw"""
    inverse_retract(M::Rotations, p, q, ::PolarInverseRetraction)
    inverse_retract(M::OrthogonalMatrices, p, q, ::PolarInverseRetraction)

Compute a vector `X` (as an element of the Lie algebra) from the tangent space ``T_p\mathcal M``
of the point `p` on the real [`GeneralUnitaryMatrices`](@ref) manifold `M`. This covers the
[`Rotations`](@ref) and the [`OrthogonalMatrices`](@ref), and with `X` the point `q` is reached by the
[`PolarRetraction`](@extref `ManifoldsBase.PolarRetraction`) from the point `p` after time 1.

The formula reads
````math
\operatorname{retr}^{-1}_p(q)
= -\frac{1}{2}(p^{\mathrm{T}}qs - (p^{\mathrm{T}}qs)^{\mathrm{T}})
````

where ``s`` is the solution to the Sylvester equation

``p^{\mathrm{T}}qs + s(p^{\mathrm{T}}q)^{\mathrm{T}} + 2I_n = 0.``

The polar retraction does not leave the connected component of `p`, since
``\operatorname{retr}_p(X) = p (I + X)(I - X^2)^{-1/2}`` and ``\det(I + X) > 0``.
Hence the inverse is only defined for `p` and `q` with ``\det(p^{\mathrm{T}}q) > 0``,
and a `DomainError` is thrown otherwise.
"""
inverse_retract(::GeneralUnitaryMatrices{ℝ}, ::Any, ::Any, ::PolarInverseRetraction)

function inverse_retract_polar!(M::GeneralUnitaryMatrices{ℝ}, X, p, q)
    n = get_parameter(M.size)[1]
    A = transpose(p) * q
    typeof(M) <: OrthogonalMatrices && det(A) < 0 && throw(
        DomainError(
            det(A),
            "The polar inverse retraction is not defined for $p and $q from different connected components, i.e. with a negative determinant of p'q.",
        ),
    )
    Amat = A isa StaticMatrix ? A : convert(Matrix, A)
    H = copyto!(allocate(Amat), -2I)
    try
        B = lyap(A, H)
        mul!(X, A, B)
    catch e
        e2 = OutOfInjectivityRadiusError()
        isa(e, LinearAlgebra.LAPACKException) ? throw(e2) : rethrow()
    end
    return project!(SkewSymmetricMatrices(n), X, p, X)
end

@doc raw"""
    inverse_retract(M::Rotations, p, q, ::QRInverseRetraction)
    inverse_retract(M::OrthogonalMatrices, p, q, ::QRInverseRetraction)

Compute a vector `X` (as an element of the Lie algebra) from the tangent space ``T_p\mathcal M``
of the point `p` on the real [`GeneralUnitaryMatrices`](@ref) manifold `M`. This covers the
[`Rotations`](@ref) and the [`OrthogonalMatrices`](@ref), and with `X` the point `q` is reached by the
[`QRRetraction`](@extref `ManifoldsBase.QRRetraction`) from the point `p` after time 1.

The QR retraction does not leave the connected component of `p`, since
``\operatorname{retr}_p(X) = p \operatorname{qf}(I + X)`` and ``\det(\operatorname{qf}(I + X)) = 1``.
Hence the inverse is only defined for `p` and `q` with ``\det(p^{\mathrm{T}}q) > 0``,
and a `DomainError` is thrown otherwise.
"""
inverse_retract(::GeneralUnitaryMatrices{ℝ}, ::Any, ::Any, ::QRInverseRetraction)

function inverse_retract_qr!(M::GeneralUnitaryMatrices{ℝ}, X, p, q)
    n = get_parameter(M.size)[1]
    A = transpose(p) * q
    typeof(M) <: OrthogonalMatrices && det(A) < 0 && throw(
        DomainError(
            det(A),
            "The QR inverse retraction is not defined for $p and $q from different connected components, i.e. with a negative determinant of p'q.",
        ),
    )
    R = zero(X)
    for i in 1:n
        b = zeros(i)
        b[end] = 1
        b[1:(end - 1)] = -transpose(R[1:(i - 1), 1:(i - 1)]) * A[i, 1:(i - 1)]
        R[1:i, i] = A[1:i, 1:i] \ b
    end
    mul!(X, A, R)
    return project!(SkewSymmetricMatrices(n), X, p, X)
end

"""
    is_flat(M::GeneralUnitaryMatrices)

Return true if [`GeneralUnitaryMatrices`](@ref) `M` is O(2), SO(2), U(1) or SU(1) and false otherwise.
"""
is_flat(M::GeneralUnitaryMatrices) = false
is_flat(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}) = true
is_flat(M::GeneralUnitaryMatrices{ℂ, TypeParameter{Tuple{1}}}) = true
function is_flat(M::GeneralUnitaryMatrices{ℝ, Tuple{Int64}})
    return M.size[1] == 2
end
function is_flat(M::GeneralUnitaryMatrices{ℂ, Tuple{Int64}})
    return M.size[1] == 1
end

@doc raw"""
    log(M::Rotations, p, X)
    log(M::OrthogonalMatrices, p, X)
    log(M::UnitaryMatrices, p, X)

Compute the logarithmic map, that is, since the resulting ``X`` is represented in the Lie algebra,

```math
\log_p q = \log(p^{\mathrm{H}}q)
```

which is projected onto the skew symmetric matrices for numerical stability.
"""
log(::GeneralUnitaryMatrices, p, q)

@doc raw"""
    log(M::Rotations, p, q)

Compute the logarithmic map on the [`Rotations`](@ref) manifold
`M` which is given by

```math
\log_p q = \log(p^{\mathrm{T}}q)
```

where ``\log`` denotes the matrix logarithm. For numerical stability,
the result is projected onto the set of skew symmetric matrices.

For antipodal rotations the function returns deterministically one of the tangent vectors
that point at `q`.
"""
log(::GeneralUnitaryMatrices{ℝ}, ::Any...)
function ManifoldsBase.log(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p, q)
    U = transpose(p) * q
    @assert size(U) == (2, 2)
    @inbounds θ = atan(U[2], U[1])
    return get_vector(M, p, θ, DefaultOrthogonalBasis())
end

function log(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, p::SMatrix, q::SMatrix)
    U = transpose(p) * q
    cosθ = (tr(U) - 1) / 2
    if cosθ ≈ -1
        eig = eigen_safe(U)
        ival = findfirst(λ -> isapprox(λ, 1), eig.values)
        inds = SVector{3}(1:3)
        #TODO this is to stop convert error of ax as a complex number
        ax::Vector{Float64} = eig.vectors[inds, ival]
        return get_vector(M, p, π * ax, DefaultOrthogonalBasis())
    end
    X = U ./ usinc_from_cos(cosθ)
    return (X .- X') ./ 2
end
function log!(M::GeneralUnitaryMatrices{ℝ}, X, p, q)
    U = transpose(p) * q
    X .= real(log_safe(U))
    n = get_parameter(M.size)[1]
    return project!(SkewSymmetricMatrices(n), X, p, X)
end
function log!(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, X, p, q)
    U = transpose(p) * q
    @assert size(U) == (2, 2)
    @inbounds θ = atan(U[2], U[1])
    return get_vector!(M, X, p, θ, DefaultOrthogonalBasis())
end
function log!(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, X, p, q)
    U = transpose(p) * q
    cosθ = (tr(U) - 1) / 2
    if cosθ ≈ -1
        eig = eigen_safe(U)
        ival = findfirst(λ -> isapprox(λ, 1), eig.values)
        inds = SVector{3}(1:3)
        ax = eig.vectors[inds, ival]
        return get_vector!(M, X, p, π * ax, DefaultOrthogonalBasis())
    end
    X .= U ./ usinc_from_cos(cosθ)
    return project!(SkewSymmetricMatrices(3), X, p, X)
end
function log!(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{4}}}, X, p, q)
    U = transpose(p) * q
    cosα, cosβ = Manifolds.cos_angles_4d_rotation_matrix(U)
    α = acos(clamp(cosα, -1, 1))
    β = acos(clamp(cosβ, -1, 1))
    if α ≈ 0 && β ≈ π
        A² = Symmetric((U - I) ./ 2)
        P = eigvecs(A²)
        E = similar(U)
        fill!(E, 0)
        @inbounds begin
            E[2, 1] = -β
            E[1, 2] = β
        end
        copyto!(X, P * E * transpose(P))
    else
        det(U) < 0 && throw(
            DomainError(
                "The logarithm is not defined for $p and $q with a negative determinant of p'q) ($(det(U)) < 0).",
            ),
        )
        copyto!(X, real(Manifolds.log_safe(U)))
    end
    return project!(SkewSymmetricMatrices(4), X, p, X)
end

function log!(M::GeneralUnitaryMatrices{𝔽}, X, p, q) where {𝔽}
    log_safe!(X, adjoint(p) * q)
    n = get_parameter(M.size)[1]
    project!(SkewHermitianMatrices(n, 𝔽), X, X)
    return X
end

@doc raw"""
    log(M::SpecialUnitaryMatrices, p, q)

Compute the logarithmic map on the [`SpecialUnitaryMatrices`](@ref) `M`.

Let ``p^{\mathrm{H}}q = V\operatorname{diag}(e^{\mathrm{i}θ_1}, …, e^{\mathrm{i}θ_n})V^{\mathrm{H}}``
with ``-π < θ_1 ≤ … ≤ θ_n ≤ π``. Since ``\det(p^{\mathrm{H}}q) = 1``, the angles sum to ``2πζ``
for an integer ``ζ``, and

```math
\log_p q = V\operatorname{diag}(\mathrm{i}φ_1, …, \mathrm{i}φ_n)V^{\mathrm{H}},
```

where ``φ_j = θ_j - 2π`` for the ``ζ`` largest angles if ``ζ > 0``, ``φ_j = θ_j + 2π`` for the
``-ζ`` smallest angles if ``ζ < 0``, and ``φ_j = θ_j`` otherwise. This is the logarithm of
``p^{\mathrm{H}}q`` in ``\mathfrak{su}(n)`` of minimal norm, Theorems 1 and 2 and Lemma 1 in
[Talaganis:2026](@cite).
"""
log(::GeneralUnitaryMatrices{ℂ, <:Any, DeterminantOneMatrixType}, ::Any, ::Any)
function log!(M::GeneralUnitaryMatrices{ℂ, <:Any, DeterminantOneMatrixType}, X, p, q)
    log_safe!(X, adjoint(p) * q)
    n = get_parameter(M.size)[1]
    project!(SkewHermitianMatrices(n, ℂ), X, X)
    ζ = round(Int, imag(tr(X)) / (2π))
    ζ == 0 && return X
    e = eigen(Hermitian(-im * X))
    θ = collect(e.values)
    ζ > 0 ? (θ[(end - ζ + 1):end] .-= 2π) : (θ[1:(-ζ)] .+= 2π)
    return copyto!(X, im * e.vectors * Diagonal(θ) * e.vectors')
end

norm(::GeneralUnitaryMatrices, p, X) = norm(X)

"""
    _exp_half(::GeneralUnitaryMatrices, d)

Calculate `exp(d / 2)`.
"""
_exp_half(::GeneralUnitaryMatrices, d) = exp(d / 2)
"""
    _exp_half(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, d)

Calculate `exp(d / 2)` for the three by three real matrices, that is [`Rotations`](@ref)`(3)` and
[`OrthogonalMatrices`](@ref)`(3)`, by the Rodrigues formula, Proposition 2.7 in [GallierQuaintance:2020](@cite).
For `d / 2` it reads `I + (a / 2) d + (b / 4) d^2` with
`a = sin(θ) / θ`, `b = (1 - cos(θ)) / θ^2` and `θ = norm(d) / (2 * sqrt(2))`.
If `θ^2` evaluates to zero, `a = 1 - θ^2 / 6` and `b = 1 / 2 - θ^2 / 24` are used instead, the
first two terms of the series of `a` and `b` in the proof of Proposition 2.7, page 32, in
[GallierQuaintance:2020](@cite).
"""
function _exp_half(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, d)
    θ = norm(d) / (2 * sqrt(2))
    if iszero(θ^2)
        a = 1 - θ^2 / 6
        b = 1 / 2 - θ^2 / 24
    else
        a = sin(θ) / θ
        b = (1 - cos(θ)) / θ^2
    end
    a /= 2
    b /= 4

    return I + a .* d .+ b .* (d^2)
end

@doc raw"""
    parallel_transport_direction(M::GeneralUnitaryMatrices, p, X, d)

Compute the parallel transport of `X` from `p` in direction `d` on the
[`GeneralUnitaryMatrices`](@ref) `M`. This covers the [`Rotations`](@ref), the
[`OrthogonalMatrices`](@ref), the [`UnitaryMatrices`](@ref) and the [`SpecialUnitaryMatrices`](@ref),
with tangent vectors represented in the Lie algebra. The formula, provided in
[Rentmeesters:2011](@cite) for the rotations, reads

```math
\mathcal P_{q\gets p}X = q^{\mathrm{H}}p \operatorname{Exp}(d/2) X \operatorname{Exp}(d/2),
```

where ``q = \exp_p d`` and ``\operatorname{Exp}`` denotes the matrix exponential.
"""
parallel_transport_direction(::GeneralUnitaryMatrices, p, X, d)
function parallel_transport_direction(M::GeneralUnitaryMatrices, p, X, d)
    expdhalf = _exp_half(M, d)
    q = exp(M, p, d)
    return q' * p * expdhalf * X * expdhalf
end
@doc raw"""
    parallel_transport_direction(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p, X, d)

Return `X`, the parallel transport of `X` from `p` in direction `d` on the two by two real
[`GeneralUnitaryMatrices`](@ref) `M`. Two skew-symmetric two by two matrices commute, so
``\operatorname{Exp}(-d/2) X \operatorname{Exp}(d/2) = X``.
"""
parallel_transport_direction(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p, X, d) = X

function parallel_transport_direction!(M::GeneralUnitaryMatrices, Y, p, X, d)
    expdhalf = _exp_half(M, d)
    q = exp(M, p, d)
    return copyto!(Y, q' * p * expdhalf * X * expdhalf)
end
function parallel_transport_direction!(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, Y, p, X, d
    )
    return copyto!(Y, X)
end

function parallel_transport_to!(M::GeneralUnitaryMatrices, Y, p, X, q)
    d = log(M, p, q)
    expdhalf = _exp_half(M, d)
    return copyto!(Y, q' * p * expdhalf * X * expdhalf)
end
function parallel_transport_to!(
        ::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, Y, p, X, q
    )
    return copyto!(Y, X)
end
function parallel_transport_to!(
        M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, Y, p, X, q
    )
    d = log(M, p, q)
    expdhalf = _exp_half(M, d)
    return copyto!(Y, q' * p * expdhalf * X * expdhalf)
end
@doc raw"""
    parallel_transport_to(M::GeneralUnitaryMatrices, p, X, q)

Compute the parallel transport of `X` from `p` to `q` on the [`GeneralUnitaryMatrices`](@ref)
`M`, with tangent vectors represented in the Lie algebra. With ``d = \log_p q``, the formula
of [Rentmeesters:2011](@cite) reads

```math
\mathcal P_{q\gets p}X = q^{\mathrm{H}}p \operatorname{Exp}(d/2) X \operatorname{Exp}(d/2),
```

where ``\operatorname{Exp}`` denotes the matrix exponential.
"""
parallel_transport_to(::GeneralUnitaryMatrices, p, X, q)
function parallel_transport_to(M::GeneralUnitaryMatrices, p, X, q)
    d = log(M, p, q)
    expdhalf = _exp_half(M, d)
    return q' * p * expdhalf * X * expdhalf
end
@doc raw"""
    parallel_transport_to(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p, X, q)

Return `X`, the parallel transport of `X` from `p` to `q` on the two by two real
[`GeneralUnitaryMatrices`](@ref) `M`. Two skew-symmetric two by two matrices commute, so
``\operatorname{Exp}(-d/2) X \operatorname{Exp}(d/2) = X`` for ``d = \log_p q``.
"""
parallel_transport_to(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p, X, q) = X

@doc raw"""
    manifold_dimension(M::Rotations)
    manifold_dimension(M::OrthogonalMatrices)

Return the dimension of the manifold orthogonal matrices and of the manifold of rotations
```math
\dim_{\mathrm{O}(n)} = \dim_{\mathrm{SO}(n)} = \frac{n(n-1)}{2}.
```
"""
function manifold_dimension(M::GeneralUnitaryMatrices{ℝ})
    n = get_parameter(M.size)[1]
    return div(n * (n - 1), 2)
end

@doc raw"""
    manifold_volume(::GeneralUnitaryMatrices{ℝ,<:Any,AbsoluteDeterminantOneMatrixType})

Volume of the manifold of real orthogonal matrices of absolute determinant one with respect
to the metric of [`inner`](@ref), Eq. (A27) in [ZyczkowskiSommers:2003](@cite):

```math
2^{n(n+3)/4} \prod_{k=1}^{n} \frac{π^{k/2}}{Γ(k/2)},
```

twice the volume of the [`Rotations`](@ref).
"""
function manifold_volume(M::GeneralUnitaryMatrices{ℝ, <:Any, AbsoluteDeterminantOneMatrixType})
    n = get_parameter(M.size)[1]
    return 2 * manifold_volume(GeneralUnitaryMatrices(n, ℝ, DeterminantOneMatrixType))
end
@doc raw"""
    manifold_volume(::GeneralUnitaryMatrices{ℝ,<:Any,DeterminantOneMatrixType})

Volume of the manifold of real orthogonal matrices of determinant one with respect to the
metric of [`inner`](@ref), Eq. (A31) in [ZyczkowskiSommers:2003](@cite):

```math
2^{n(n+3)/4-1} \prod_{k=1}^{n} \frac{π^{k/2}}{Γ(k/2)}.
```
"""
function manifold_volume(M::GeneralUnitaryMatrices{ℝ, <:Any, DeterminantOneMatrixType})
    n = get_parameter(M.size)[1]
    vol = 2.0^(n * (n + 3) / 4 - 1)
    for k in 1:n
        vol *= π^(k / 2) / gamma(k / 2)
    end
    return vol
end
@doc raw"""
    manifold_volume(::GeneralUnitaryMatrices{ℂ,<:Any,AbsoluteDeterminantOneMatrixType})

Volume of the manifold of complex general unitary matrices of absolute determinant one with
respect to the metric of [`inner`](@ref), Eq. (3.9) in [ZyczkowskiSommers:2003](@cite):

```math
(2π)^{n(n+1)/2} \prod_{k=1}^{n-1}\frac{1}{k!}.
```
"""
function manifold_volume(M::GeneralUnitaryMatrices{ℂ, <:Any, AbsoluteDeterminantOneMatrixType})
    n = get_parameter(M.size)[1]
    vol = (2π)^div(n * (n + 1), 2)
    kf = 1
    for k in 1:(n - 1)
        kf *= k
        vol /= kf
    end
    return vol
end

"""
    mean(
        M::Rotations,
        x::AbstractVector,
        [w::AbstractWeights,]
        method = GeodesicInterpolationWithinRadius(π/2/√2);
        kwargs...,
    )

Compute the Riemannian [`mean`](@ref mean(M::AbstractManifold, args...)) of `x` using
[`GeodesicInterpolationWithinRadius`](@extref `ManifoldsBase.GeodesicInterpolationWithinRadius`).
"""
mean(::GeneralUnitaryMatrices{ℝ}, ::Any)

function Statistics.mean(
        M::GeneralUnitaryMatrices, x::AbstractVector{P}, w::AbstractWeights, ::ExtrinsicMean; kwargs...,
    ) where {P <: Union{Number, SArray}}
    return _projected_mean(p -> project(M, p), x, w)
end

@doc raw"""
     project(G::UnitaryMatrices, p)
     project(G::OrthogonalMatrices, p)

Project the point ``p ∈ 𝔽^{n×n}`` to the nearest point in
``\mathrm{U}(n,𝔽)=``[`UnitaryMatrices(n,𝔽)`](@ref) under the Frobenius norm.
If ``p = U S V^\mathrm{H}`` is the singular value decomposition of ``p``, then the projection
is

````math
  \operatorname{proj}_{\mathrm{U}(n,𝔽)} \colon p ↦ U V^\mathrm{H}.
````
"""
project(::GeneralUnitaryMatrices{𝔽, <:Any, AbsoluteDeterminantOneMatrixType}, p) where {𝔽}

function project!(
        ::GeneralUnitaryMatrices{𝔽, <:Any, AbsoluteDeterminantOneMatrixType}, q, p
    ) where {𝔽}
    F = svd(p)
    mul!(q, F.U, F.Vt)
    return q
end

@doc raw"""
    project(M::OrthogonalMatrices, p, X)
    project(M::Rotations, p, X)
    project(M::UnitaryMatrices, p, X)

Orthogonally project the tangent vector ``X ∈ 𝔽^{n×n}``, ``\mathbb F ∈ \{\mathbb R, \mathbb C\}``
to the tangent space of `M` at `p`,
and change the representer to use the corresponding Lie algebra, i.e. we compute

```math
    \operatorname{proj}_p(X) = \frac{p^{\mathrm{H}} X - (p^{\mathrm{H}} X)^{\mathrm{H}}}{2}.
```
"""
project(::GeneralUnitaryMatrices, p, X)

function project!(M::GeneralUnitaryMatrices{𝔽}, Y, p, X) where {𝔽}
    n = get_parameter(M.size)[1]
    project!(SkewHermitianMatrices(n, 𝔽), Y, p \ X)
    return Y
end

@doc raw"""
    retract(M::Rotations, p, X, ::PolarRetraction)
    retract(M::OrthogonalMatrices, p, X, ::PolarRetraction)

Compute the SVD-based retraction on the [`Rotations`](@ref) and [`OrthogonalMatrices`](@ref) `M` from `p` in direction `X`
(as an element of the Lie algebra) and is a second-order approximation of the exponential map.
Let

````math
USV = p + pX
````

be the singular value decomposition, then the formula reads

````math
\operatorname{retr}_p X = UV^\mathrm{T}.
````
"""
retract(::GeneralUnitaryMatrices, ::Any, ::Any, ::PolarRetraction)

@doc raw"""
    retract(M::Rotations, p, X, ::QRRetraction)
    retract(M::OrthogonalMatrices, p, X, ::QRRetraction)

Compute the QR-based retraction on the [`Rotations`](@ref) and [`OrthogonalMatrices`](@ref) `M` from `p` in direction `X`
(as an element of the Lie algebra), which is a first-order approximation of the exponential map.

This is also the default retraction on these manifolds.
"""
retract(::GeneralUnitaryMatrices, ::Any, ::Any, ::QRRetraction)

function ManifoldsBase.retract_qr!(M::GeneralUnitaryMatrices, q, p, X)
    return ManifoldsBase.retract_qr_fused!(M, q, p, X, one(eltype(p)))
end

function ManifoldsBase.retract_qr_fused!(
        ::GeneralUnitaryMatrices, q::AbstractArray{T}, p, X, t::Number
    ) where {T}
    A = p + p * (t * X)
    qr_decomp = qr(A)
    d = diag(qr_decomp.R)
    D = Diagonal(sign.(d .+ convert(T, 0.5)))
    copyto!(q, qr_decomp.Q)
    mul!(q, qr_decomp.Q, D)
    return q
end

function ManifoldsBase.retract_polar!(M::GeneralUnitaryMatrices, q, p, X)
    return ManifoldsBase.retract_polar_fused!(M, q, p, X, one(eltype(p)))
end

function ManifoldsBase.retract_polar_fused!(M::GeneralUnitaryMatrices, q, p, X, t::Number)
    A = p + p * (t * X)
    project_kwargs = M isa Rotations ? (; check_det = false) : (;)
    return project!(M, q, A; project_kwargs...)
end

@doc raw"""
    riemann_tensor(::GeneralUnitaryMatrices, p, X, Y, Z)

Compute the value of Riemann tensor on the [`GeneralUnitaryMatrices`](@ref) manifold.
The formula reads [Rentmeesters:2011](@cite)

```math
R(X,Y)Z=\frac{1}{4}[Z, [X, Y]].
```
"""
riemann_tensor(::GeneralUnitaryMatrices, p, X, Y, Z)

function riemann_tensor!(::GeneralUnitaryMatrices, Xresult, p, X, Y, Z)
    Xtmp = X * Y - Y * X
    Xresult .= 1 // 4 .* (Z * Xtmp .- Xtmp * Z)
    return Xresult
end

@doc raw"""
    sectional_curvature(M::GeneralUnitaryMatrices, p, X, Y)

Compute the sectional curvature of the plane spanned by the tangent vectors `X` and `Y` at `p`
on the [`GeneralUnitaryMatrices`](@ref) `M`. Since the metric is bi-invariant, it reads,
see [CheegerEbin:2008](@cite), Corollary 3.19,

```math
κ_p(X, Y) = \frac{\lVert [X, Y] \rVert^2}{4\bigl(\lVert X \rVert^2 \lVert Y \rVert^2 - \operatorname{Re}(⟨X, Y⟩)^2\bigr)},
```

which is real also on complex manifolds, where the [`inner`](@ref) product is complex-valued.
"""
sectional_curvature(::GeneralUnitaryMatrices, p, X, Y) = _bi_invariant_sectional_curvature(X, Y)

function _bi_invariant_sectional_curvature(X, Y)
    C = X * Y - Y * X
    return norm(C)^2 / (4 * (norm(X)^2 * norm(Y)^2 - real(dot(X, Y))^2))
end

@doc raw"""
    volume_density(M::GeneralUnitaryMatrices{ℝ}, p, X)

Compute volume density function of `M`, i.e. determinant of the differential of
exponential map `exp(M, p, X)`. It is derived from Eq. (4.1) and Corollary 4.4
in [ChevallierLiLuDunson:2022](@cite). See also Theorem 4.1 in [FalorsideHaanDavidsonForre:2019](@cite),
(note that it uses a different convention).
"""
function volume_density(M::GeneralUnitaryMatrices{ℝ}, p, X)
    dens = one(complex(float(eltype(X))))
    B = get_basis(M, p, DefaultOrthonormalBasis())
    Ys = get_vectors(M, p, B)
    Z = similar(X)
    op_coeffs = similar(X, manifold_dimension(M), manifold_dimension(M))
    for k in 1:manifold_dimension(M)
        Y = Ys[k]
        Z .= X * Y .- Y * X
        get_coordinates!(M, view(op_coeffs, :, k), p, Z, DefaultOrthonormalBasis())
    end
    for ev in eigvals(op_coeffs)
        if abs(ev) > eps(eltype(X))
            dens *= -expm1(-ev) / ev
        end
    end

    return real(dens)
end

@doc raw"""
    volume_density(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, p, X)

Compute the volume density on O(3)/SO(3). With the rotation angle
``θ = \frac{\lVert X\rVert}{\sqrt{2}}`` it is the reciprocal of Eq. (5) in
[FalorsideHaanDavidsonForre:2019](@cite), that is

```math
\frac{2\bigl(1-\cos θ\bigr)}{θ^2} = \left(\frac{\sin\frac{θ}{2}}{\frac{θ}{2}}\right)^2.
```
"""
function volume_density(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{3}}}, p, X)
    return usinc(norm(M, p, X) / (2 * sqrt(2)))^2
end

@doc raw"""
    volume_density(M::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p, X)

Volume density on O(2)/SO(2) is equal to 1.
"""
function volume_density(::GeneralUnitaryMatrices{ℝ, TypeParameter{Tuple{2}}}, p, X)
    return one(eltype(X))
end
