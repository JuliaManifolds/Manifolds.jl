function check_point(M::Hyperbolic, p::PoincareHalfSpacePoint; kwargs...)
    if !(last(p.value) > 0)
        return DomainError(
            last(p.value),
            "The point $(p) does not lie on $(M) since its last entry is nonpositive.",
        )
    end
end

function check_size(M::Hyperbolic, p::PoincareHalfSpacePoint)
    N = get_parameter(M.size)[1]
    if size(p.value, 1) != N
        return DomainError(
            size(p.value, 1), "The point $p does not lie on $M since its length is not $N."
        )
    end
end

function check_size(
        M::Hyperbolic, p::PoincareHalfSpacePoint, X::PoincareHalfSpaceTangentVector;
        kwargs...,
    )
    N = get_parameter(M.size)[1]
    if size(X.value, 1) != N
        return DomainError(
            size(X.value, 1),
            "The tangent vector $X can not be a tangent vector for $M since its length is not $N.",
        )
    end
end

@doc raw"""
    convert(::Type{PoincareHalfSpacePoint}, p::PoincareBallPoint)

convert a point [`PoincareBallPoint`](@ref) `p` (from $ℝ^n$) from the
Poincaré ball model of the [`Hyperbolic`](@ref) manifold $\mathcal H^n$ to a [`PoincareHalfSpacePoint`](@ref) $π(p) ∈ ℝ^n$.
Denote by $\tilde p = (p_1,\ldots,p_{n-1})$. Then the isometry is defined by

````math
π(p) = \frac{1}{\lVert \tilde p \rVert^2 + (p_n-1)^2}
\begin{pmatrix}2p_1\\⋮\\2p_{n-1}\\1-\lVert p\rVert^2\end{pmatrix}.
````
"""
function convert(::Type{PoincareHalfSpacePoint}, p::PoincareBallPoint)
    return PoincareHalfSpacePoint(
        1 / (sum(abs2, p.value[1:(end - 1)]) + (last(p.value) - 1)^2) .*
            vcat(2 .* p.value[1:(end - 1)], 1 - sum(abs2, p.value)),
    )
end

@doc raw"""
    convert(::Type{PoincareHalfSpacePoint}, p::Hyperboloid)
    convert(::Type{PoincareHalfSpacePoint}, p)

convert a [`HyperboloidPoint`](@ref) or `Vector``p` (from $ℝ^{n+1}$) from the
Hyperboloid model of the [`Hyperbolic`](@ref) manifold $\mathcal H^n$ to a [`PoincareHalfSpacePoint`](@ref) $π(x) ∈ ℝ^{n}$.

This is done in two steps, namely transforming it to a Poincare ball point and from there further on to a PoincareHalfSpacePoint point.
"""
convert(::Type{PoincareHalfSpacePoint}, ::Any)
function convert(t::Type{PoincareHalfSpacePoint}, p::HyperboloidPoint)
    return convert(t, convert(PoincareBallPoint, p))
end
function convert(t::Type{PoincareHalfSpacePoint}, p::T) where {T <: AbstractVector}
    return convert(t, convert(PoincareBallPoint, p))
end

@doc raw"""
    convert(::Type{PoincareHalfSpaceTangentVector}, p::PoincareBallPoint, X::PoincareBallTangentVector)

Convert a [`PoincareBallTangentVector`](@ref) `X` at `p` to a [`PoincareHalfSpaceTangentVector`](@ref)
on the [`Hyperbolic`](@ref) manifold ``\mathcal H^n``.
This computes the push forward ``π_*(p)[X]`` of the isometry ``π`` that maps from the
Poincaré ball to the Poincaré half space, cf. [`convert(::Type{PoincareHalfSpacePoint}, ::PoincareBallPoint)`](@ref).

The formula reads

````math
π_*(p)[X] =
\frac{1}{\lVert \tilde p\rVert^2 + (1-p_n)^2}
\begin{pmatrix}
2X_1\\
⋮\\
2X_{n-1}\\
-2⟨X,p⟩
\end{pmatrix}
-
\frac{2}{(\lVert \tilde p\rVert^2 + (1-p_n)^2)^2}
\begin{pmatrix}
2p_1(⟨X,p⟩-X_n)\\
⋮\\
2p_{n-1}(⟨X,p⟩-X_n)\\
(1-\lVert p \rVert^2)(⟨X,p⟩-X_n)
\end{pmatrix}
````
where $\tilde p = \begin{pmatrix}p_1\\⋮\\p_{n-1}\end{pmatrix}$.
"""
function convert(
        ::Type{PoincareHalfSpaceTangentVector},
        p::PoincareBallPoint,
        X::PoincareBallTangentVector,
    )
    den = sum(abs2, p.value[1:(end - 1)]) + (last(p.value) - 1)^2
    scp = dot(p.value, X.value)
    c1 =
        (2 / den .* X.value[1:(end - 1)]) .-
        (4 * (scp - last(X.value)) / (den^2)) .* p.value[1:(end - 1)]
    c2 = -2 * scp / den - 2 * (1 - sum(abs2, p.value)) * (scp - last(X.value)) / (den^2)
    return PoincareHalfSpaceTangentVector(vcat(c1, c2))
end

@doc raw"""
    convert(::Type{PoincareHalfSpaceTangentVector}, p::HyperboloidPoint, ::HyperboloidTangentVector)
    convert(::Type{PoincareHalfSpaceTangentVector}, p::P, X::T) where {P<:AbstractVector, T<:AbstractVector}

Convert a [`HyperboloidTangentVector`](@ref) `X` at `p` to a [`PoincareHalfSpaceTangentVector`](@ref)
on the [`Hyperbolic`](@ref) manifold ``\mathcal H^n``.
This computes the push forward ``π_*(p)[X]`` of the isometry ``π`` that maps from the
Hyperboloid to the Poincaré half space, cf. [`convert(::Type{PoincareHalfSpacePoint}, ::HyperboloidPoint)`](@ref).

This is done similarly to the approach there, i.e. by using the Poincaré ball model as
an intermediate step.
"""
convert(::Type{PoincareHalfSpaceTangentVector}, ::Any)
function convert(
        t::Type{PoincareHalfSpaceTangentVector},
        p::HyperboloidPoint,
        X::HyperboloidTangentVector,
    )
    return convert(t, convert(AbstractVector, p), convert(AbstractVector, X))
end
function convert(
        ::Type{PoincareHalfSpaceTangentVector}, p::P, X::T
    ) where {P <: AbstractVector, T <: AbstractVector}
    return convert(
        PoincareHalfSpaceTangentVector,
        convert(Tuple{PoincareBallPoint, PoincareBallTangentVector}, (p, X))...,
    )
end

@doc raw"""
    convert(
        ::Type{Tuple{PoincareHalfSpacePoint,PoincareHalfSpaceTangentVector}},
        (p,X)::Tuple{PoincareBallPoint,PoincareBallTangentVector}
    )

Convert a [`PoincareBallPoint`](@ref) `p` and a [`PoincareBallTangentVector`](@ref) `X`
to a [`PoincareHalfSpacePoint`](@ref) and a [`PoincareHalfSpaceTangentVector`](@ref) simultaneously.
See [`convert(::Type{PoincareHalfSpacePoint}, ::PoincareBallPoint)`](@ref) and
[`convert(::Type{PoincareHalfSpaceTangentVector}, ::PoincareBallPoint,::PoincareBallTangentVector)`](@ref)
for the formulae.
"""
function convert(
        ::Type{Tuple{PoincareHalfSpacePoint, PoincareHalfSpaceTangentVector}},
        (p, X)::Tuple{PoincareBallPoint, PoincareBallTangentVector},
    )
    return (
        convert(PoincareHalfSpacePoint, p),
        convert(PoincareHalfSpaceTangentVector, p, X),
    )
end

@doc raw"""
    convert(
        ::Type{Tuple{PoincareHalfSpacePoint,PoincareHalfSpaceTangentVector}},
        (p,X)::Tuple{HyperboloidPoint,HyperboloidTangentVector}
    )
    convert(
        ::Type{Tuple{PoincareHalfSpacePoint,PoincareHalfSpaceTangentVector}},
        (p, X)::Tuple{P,T},
    ) where {P<:AbstractVector, T <: AbstractVector}

Convert a [`HyperboloidPoint`](@ref) `p` and a [`HyperboloidTangentVector`](@ref) `X`
to a [`PoincareHalfSpacePoint`](@ref) and a [`PoincareHalfSpaceTangentVector`](@ref) simultaneously.
See [`convert(::Type{PoincareHalfSpacePoint}, ::HyperboloidPoint)`](@ref) and
[`convert(::Type{PoincareHalfSpaceTangentVector}, ::Tuple{HyperboloidPoint,HyperboloidTangentVector})`](@ref)
for the formulae.
"""
function convert(
        ::Type{Tuple{PoincareHalfSpacePoint, PoincareHalfSpaceTangentVector}},
        (p, X)::Tuple{HyperboloidPoint, HyperboloidTangentVector},
    )
    return (
        convert(PoincareHalfSpacePoint, p),
        convert(PoincareHalfSpaceTangentVector, p, X),
    )
end
function convert(
        ::Type{Tuple{PoincareHalfSpacePoint, PoincareHalfSpaceTangentVector}},
        (p, X)::Tuple{P, T},
    ) where {P <: AbstractVector, T <: AbstractVector}
    return (
        convert(PoincareHalfSpacePoint, p),
        convert(PoincareHalfSpaceTangentVector, p, X),
    )
end

@doc raw"""
    distance(::Hyperbolic, p::PoincareHalfSpacePoint, q::PoincareHalfSpacePoint)

Compute the distance on the [`Hyperbolic`](@ref) manifold $\mathcal H^n$ represented in the
Poincaré half space model. The formula reads

````math
d_{\mathcal H^n}(p,q) = \operatorname{acosh}\Bigl( 1 + \frac{\lVert p - q \rVert^2}{2 p_n q_n} \Bigr)
````
"""
function distance(::Hyperbolic, p::PoincareHalfSpacePoint, q::PoincareHalfSpacePoint)
    return acosh(1 + sum(abs2, p.value .- q.value) / (2 * p.value[end] * q.value[end]))
end

embed(::Hyperbolic, p::PoincareHalfSpacePoint) = p.value
embed!(::Hyperbolic, q, p::PoincareHalfSpacePoint) = copyto!(q, p.value)
embed(::Hyperbolic, p::PoincareHalfSpacePoint, X::PoincareHalfSpaceTangentVector) = X.value
function embed!(::Hyperbolic, Y, p::PoincareHalfSpacePoint, X::PoincareHalfSpaceTangentVector)
    return copyto!(Y, X.value)
end

function get_embedding(
        ::Hyperbolic{TypeParameter{Tuple{n}}}, ::Type{<:PoincareHalfSpacePoint}
    ) where {n}
    return Euclidean(n)
end
function get_embedding(M::Hyperbolic{Tuple{Int}}, ::Type{<:PoincareHalfSpacePoint})
    n = get_parameter(M.size)[1]
    return Euclidean(n; parameter = :field)
end

function ManifoldsBase.get_embedding_type(::Hyperbolic, ::Type{<:PoincareHalfSpacePoint})
    return ManifoldsBase.IsometricallyEmbeddedManifoldType(ManifoldsBase.IndirectEmbedding())
end

@doc raw"""
    inner(
        ::Hyperbolic,
        p::PoincareHalfSpacePoint,
        X::PoincareHalfSpaceTangentVector,
        Y::PoincareHalfSpaceTangentVector
    )

Compute the inner product in the Poincaré half space model. The formula reads
````math
g_p(X,Y) = \frac{⟨X,Y⟩}{p_n^2}.
````
"""
function inner(
        ::Hyperbolic,
        p::PoincareHalfSpacePoint,
        X::PoincareHalfSpaceTangentVector,
        Y::PoincareHalfSpaceTangentVector,
    )
    return dot(X.value, Y.value) / last(p.value)^2
end

function norm(M::Hyperbolic, p::PoincareHalfSpacePoint, X::PoincareHalfSpaceTangentVector)
    return sqrt(inner(M, p, X, X))
end

@doc raw"""
    project(::Hyperbolic, ::PoincareHalfSpacePoint, ::PoincareHalfSpaceTangentVector)

projection of tangent vectors in the Poincaré half space model is just the identity, since
the tangent space consists of all $ℝ^n$.
"""
project(::Hyperbolic, ::PoincareHalfSpacePoint, ::PoincareHalfSpaceTangentVector)

function ManifoldsBase.allocate_result_embedding(
        ::Hyperbolic,
        ::typeof(project),
        X::PoincareHalfSpaceTangentVector,
        ::PoincareHalfSpacePoint,
    )
    return PoincareHalfSpaceTangentVector(allocate(X.value))
end

function project!(
        ::Hyperbolic,
        Y::PoincareHalfSpaceTangentVector,
        ::PoincareHalfSpacePoint,
        X::PoincareHalfSpaceTangentVector,
    )
    Y.value .= X.value
    return Y
end

@doc raw"""
    PoincareHalfSpaceAtlas()

The atlas of the [`Hyperbolic`](@ref) space ``\mathcal H^n`` with a single, global chart
given by the coordinates of the [Poincaré half space model](@ref poincare_halfspace), see
[`PoincareHalfSpacePoint`](@ref). For `n = 2` these are the coordinates of the Poincaré
upper half-plane. The chart index is `nothing`.

The parameters are ``a = (\tilde a, a_n) ∈ ℝ^{n-1} × (0, ∞)``. For a point
``p = (\tilde p, p_n, p_{n+1})`` in the [hyperboloid model](@ref hyperboloid_model), with
``\tilde p ∈ ℝ^{n-1}``, the chart and its inverse read

````math
φ(p) = \frac{1}{p_{n+1} - p_n}\begin{pmatrix}\tilde p\\ 1\end{pmatrix},
\qquad
φ^{-1}(a) = \frac{1}{2a_n}\begin{pmatrix}2\tilde a\\ \lVert a \rVert^2 - 1\\ \lVert a \rVert^2 + 1\end{pmatrix},
````

the same maps as `convert(PoincareHalfSpacePoint, p)` and
`convert(AbstractVector, PoincareHalfSpacePoint(a))`, written without square roots, so that
they can be differentiated everywhere. The metric is conformally flat,
``g_a = a_n^{-2} I``.
"""
struct PoincareHalfSpaceAtlas <: AbstractAtlas{ℝ} end

@doc raw"""
    affine_connection!(M::Hyperbolic, Zc, A::PoincareHalfSpaceAtlas, i, a, Xc, Yc)

Store in `Zc` the Levi-Civita connection ``Γ^k_{ij}X_c^iY_c^j`` in the
[`PoincareHalfSpaceAtlas`](@ref) at parameters `a`. For the metric ``g_a = a_n^{-2} I`` it reads

````math
∇_{X_c}Y_c = \frac{1}{a_n}\bigl(⟨X_c, Y_c⟩e_n - (X_c)_n Y_c - (Y_c)_n X_c\bigr).
````
"""
function affine_connection!(M::Hyperbolic, Zc, ::PoincareHalfSpaceAtlas, i, a, Xc, Yc)
    n = manifold_dimension(M)
    an = a[n]
    xn = Xc[n]
    yn = Yc[n]
    xy = dot(Xc, Yc)
    Zc .= (-xn .* Yc .- yn .* Xc) ./ an
    Zc[n] += xy / an
    return Zc
end

"""
    det_local_metric(M::Hyperbolic, A::PoincareHalfSpaceAtlas, i, a)

Return the determinant ``a_n^{-2n}`` of the local metric in the [`PoincareHalfSpaceAtlas`](@ref).
"""
det_local_metric(::Hyperbolic, ::PoincareHalfSpaceAtlas, i, a) = inv(a[end]^(2 * length(a)))

"""
    get_chart_index(M::Hyperbolic, A::PoincareHalfSpaceAtlas, p)
    get_chart_index(M::Hyperbolic, A::PoincareHalfSpaceAtlas, i, a)

Return `nothing`, the index of the single chart of the [`PoincareHalfSpaceAtlas`](@ref).
"""
get_chart_index(::Hyperbolic, ::PoincareHalfSpaceAtlas, p) = nothing
get_chart_index(::Hyperbolic, ::PoincareHalfSpaceAtlas, i, a) = nothing

"""
    get_coordinates_induced_basis!(
        M::Hyperbolic, c, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:PoincareHalfSpaceAtlas},
    )

Store in `c` the coordinates of the tangent vector `X` at `p` (hyperboloid model) in the basis
induced by the [`PoincareHalfSpaceAtlas`](@ref), i.e. the differential of its chart applied to `X`.
"""
function get_coordinates_induced_basis!(
        M::Hyperbolic, c, p, X, ::InducedBasis{ℝ, TangentSpaceType, <:PoincareHalfSpaceAtlas},
    )
    n = manifold_dimension(M)
    d = p[n + 1] - p[n]
    δ = X[n + 1] - X[n]
    for k in 1:(n - 1)
        c[k] = X[k] / d - p[k] * δ / d^2
    end
    c[n] = -δ / d^2
    return c
end

@doc raw"""
    get_parameters!(M::Hyperbolic, a, A::PoincareHalfSpaceAtlas, i, p)

Store in `a` the coordinates of `p` in the [`PoincareHalfSpaceAtlas`](@ref), which are the
coordinates of `p` in the Poincaré half space model. `p` is a point in the hyperboloid model,
or a [`HyperboloidPoint`](@ref), [`PoincareBallPoint`](@ref) or [`PoincareHalfSpacePoint`](@ref).
"""
function get_parameters!(::Hyperbolic, a, ::PoincareHalfSpaceAtlas, i, p)
    n = length(a)
    d = p[n + 1] - p[n]
    for k in 1:(n - 1)
        a[k] = p[k] / d
    end
    a[n] = 1 / d
    return a
end
function get_parameters!(M::Hyperbolic, a, A::PoincareHalfSpaceAtlas, i, p::HyperboloidPoint)
    return get_parameters!(M, a, A, i, p.value)
end
function get_parameters!(::Hyperbolic, a, ::PoincareHalfSpaceAtlas, i, p::PoincareBallPoint)
    return copyto!(a, convert(PoincareHalfSpacePoint, p).value)
end
function get_parameters!(::Hyperbolic, a, ::PoincareHalfSpaceAtlas, i, p::PoincareHalfSpacePoint)
    return copyto!(a, p.value)
end
function get_parameters(
        M::Hyperbolic, A::PoincareHalfSpaceAtlas, i,
        p::Union{HyperboloidPoint, PoincareBallPoint, PoincareHalfSpacePoint},
    )
    return get_parameters!(M, similar(p.value, manifold_dimension(M)), A, i, p)
end

@doc raw"""
    get_point!(M::Hyperbolic, p, A::PoincareHalfSpaceAtlas, i, a)

Store in `p` the point with coordinates `a` in the [`PoincareHalfSpaceAtlas`](@ref): a point in
the hyperboloid model, unless `p` is a [`HyperboloidPoint`](@ref), [`PoincareBallPoint`](@ref)
or [`PoincareHalfSpacePoint`](@ref).
"""
function get_point!(::Hyperbolic, p, ::PoincareHalfSpaceAtlas, i, a)
    n = length(a)
    y = a[n]
    s = sum(abs2, a)
    for k in 1:(n - 1)
        p[k] = a[k] / y
    end
    p[n] = (s - 1) / (2y)
    p[n + 1] = (s + 1) / (2y)
    return p
end
function get_point!(M::Hyperbolic, p::HyperboloidPoint, A::PoincareHalfSpaceAtlas, i, a)
    get_point!(M, p.value, A, i, a)
    return p
end
function get_point!(::Hyperbolic, p::PoincareBallPoint, ::PoincareHalfSpaceAtlas, i, a)
    p.value .= convert(PoincareBallPoint, PoincareHalfSpacePoint(a)).value
    return p
end
function get_point!(::Hyperbolic, p::PoincareHalfSpacePoint, ::PoincareHalfSpaceAtlas, i, a)
    copyto!(p.value, a)
    return p
end

@doc raw"""
    get_vector_induced_basis!(
        M::Hyperbolic, X, p, c, B::InducedBasis{ℝ, TangentSpaceType, <:PoincareHalfSpaceAtlas},
    )

Store in `X` the tangent vector at `p` (hyperboloid model) with coordinates `c` in the basis
induced by the [`PoincareHalfSpaceAtlas`](@ref), i.e. the differential of ``φ^{-1}`` applied to `c`.
"""
function get_vector_induced_basis!(
        M::Hyperbolic, X, p, c, ::InducedBasis{ℝ, TangentSpaceType, <:PoincareHalfSpaceAtlas},
    )
    n = manifold_dimension(M)
    # parameters a = (x, y) of p, ‖a‖² and ⟨x, c̃⟩
    y = 1 / (p[n + 1] - p[n])
    s = y^2
    xc = zero(s * c[1])
    for k in 1:(n - 1)
        xk = p[k] * y
        s += xk^2
        xc += xk * c[k]
        X[k] = c[k] / y - xk * c[n] / y^2
    end
    X[n] = xc / y + c[n] * (1 - (s - 1) / (2 * y^2))
    X[n + 1] = xc / y + c[n] * (1 - (s + 1) / (2 * y^2))
    return X
end

"""
    inner(M::Hyperbolic, A::PoincareHalfSpaceAtlas, i, a, Xc, Yc)

Compute the inner product ``⟨X_c, Y_c⟩/a_n^2`` of the coordinate vectors `Xc` and `Yc` at
parameters `a` in the [`PoincareHalfSpaceAtlas`](@ref).
"""
inner(::Hyperbolic, ::PoincareHalfSpaceAtlas, i, a, Xc, Yc) = dot(Xc, Yc) / a[end]^2

"""
    inverse_chart_injectivity_radius(M::Hyperbolic, A::PoincareHalfSpaceAtlas, i)

Return the injectivity radius of the inverse of the global chart of the
[`PoincareHalfSpaceAtlas`](@ref), which is infinite.
"""
inverse_chart_injectivity_radius(::Hyperbolic, ::PoincareHalfSpaceAtlas, i) = Inf

"""
    inverse_local_metric(M::Hyperbolic, A::PoincareHalfSpaceAtlas, i, a)

Return the inverse ``a_n^2 I`` of the local metric in the [`PoincareHalfSpaceAtlas`](@ref).
"""
function inverse_local_metric(::Hyperbolic, ::PoincareHalfSpaceAtlas, i, a)
    return Diagonal(fill(a[end]^2, length(a)))
end

"""
    local_metric(M::Hyperbolic, A::PoincareHalfSpaceAtlas, i, a)

Return the local metric ``a_n^{-2} I`` in the [`PoincareHalfSpaceAtlas`](@ref).
"""
local_metric(::Hyperbolic, ::PoincareHalfSpaceAtlas, i, a) = Diagonal(fill(inv(a[end]^2), length(a)))
