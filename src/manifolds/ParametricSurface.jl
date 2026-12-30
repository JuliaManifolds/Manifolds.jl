@doc raw"""
    ParametricSurface{TMP<:AbstractManifold{ℝ},TE<:Euclidean,TF,TIF,TDF} <: AbstractDecoratorManifold{ℝ}

Surface in ℝⁿ described by a parametric function `f` defined on a parameter space `M_param`.
The embedding ℝⁿ is described by a Euclidean manifold `M_embed`. The metric is the
restriction of the Euclidean metric to the surface.

More precisely, the surface is the image

```math
\mathcal M = \bigl\{f(u) \mid u \in \mathcal M_{\mathrm{param}}\bigr\}
\subseteq \mathbb R^n,
```

and its Riemannian metric is induced by the Euclidean inner product,

```math
g_u(\xi, \eta) = \left\langle \mathrm Df(u)[\xi], \mathrm Df(u)[\eta]\right\rangle.
```

The functions `f!`, `inverse_f!`, and `jacobian_f!` should be defined in-place. They map
parameters `p` to embedded points `q`, embedded points to parameters, and parameters to the
Jacobian of `f`, respectively.

Note that `inverse_f!` is required to accept any point in the embedding space, not just
points on the surface. It should return the parameters of the closest point on the surface
to the input point, i.e. parameters satisfying

```math
f\bigl(\operatorname{inverse\_f}(q)\bigr)
\in \underset{x \in \mathcal M}{\arg\min}\ \lVert q - x \rVert.
```

# Constructor

    ParametricSurface(M_param, M_embed, f!, inverse_f!, jacobian_f!)
"""
struct ParametricSurface{
        TMP <: AbstractManifold{ℝ}, TE <: Euclidean, TF, TIF, TDF,
    } <: AbstractDecoratorManifold{ℝ}
    M_param::TMP
    M_embed::TE
    f!::TF
    inverse_f!::TIF
    jacobian_f!::TDF
end

ManifoldsBase.@fieldwise_equality ParametricSurface

"""
    get_embedding(M::ParametricSurface)

Return the Euclidean embedding manifold of `M`.
"""
get_embedding(M::ParametricSurface) = M.M_embed

"""
    ManifoldsBase.get_embedding_type(::ParametricSurface)

Declare `ParametricSurface` as directly and isometrically embedded in its Euclidean embedding.
"""
ManifoldsBase.get_embedding_type(::ParametricSurface) =
    ManifoldsBase.IsometricallyEmbeddedManifoldType(ManifoldsBase.DirectEmbedding())

metric(::ParametricSurface) = EuclideanMetric()

"""
    manifold_dimension(M::ParametricSurface)

Return the dimension of the parameter space of `M`.
"""
manifold_dimension(M::ParametricSurface) = manifold_dimension(M.M_param)

function Statistics.mean(
        M::ParametricSurface, x::AbstractVector{P}, w::AbstractWeights, ::ExtrinsicMean; kwargs...,
    ) where {P <: SArray}
    return _projected_mean(p -> project(M, p), x, w)
end

"""
    representation_size(M::ParametricSurface)

Return the representation size of the Euclidean embedding of `M`.
"""
representation_size(M::ParametricSurface) = representation_size(M.M_embed)

@doc raw"""
    check_point(M::ParametricSurface, q; kwargs...)

Check whether the embedded point `q` lies on `M` by applying the inverse parametrization and
reconstructing it with `f!`.

The check verifies that ``q \approx f(\operatorname{inverse\_f}(q))``.
"""
function check_point(M::ParametricSurface, q; kwargs...)
    u = ManifoldsBase.allocate_on(M.M_param)
    M.inverse_f!(u, q)
    q_reconstructed = similar(q)
    M.f!(q_reconstructed, u)
    if !isapprox(q, q_reconstructed; kwargs...)
        norm_residual = norm(q - q_reconstructed)
        return DomainError(q, "The point $(q) does not lie on the $(M). Residual: $(norm_residual)")
    end
    return nothing
end

@doc raw"""
    check_vector(M::ParametricSurface, p, X; atol::Real=sqrt(eps(float(number_eltype(p)))), kwargs...)

Check whether `X` is tangent to the parametric surface `M` at embedded point `p`.
Computes Jacobian of the parametrization at the parameters corresponding to `p` and checks
whether the difference between `X` and its projection onto the tangent space is smaller than
`atol`.

At ``p = f(u)``, the tangent space is

```math
T_p\mathcal M = \operatorname{range}\bigl(\mathrm Df(u)\bigr).
```
"""
function check_vector(
        M::ParametricSurface, p, X;
        atol::Real = sqrt(eps(float(number_eltype(p)))), kwargs...,
    )
    residual = X - project(M, p, X)
    if !isapprox(norm(residual), 0; atol = atol, kwargs...)
        return DomainError(residual, "The vector $(X) is not tangent to $(p) from $(M). Residual norm: $(norm(residual))")
    end
    return nothing
end

@doc raw"""
    project!(M::ParametricSurface, q, p)

Project `p` onto `M` by applying the inverse parametrization followed by `f!` and store the
result in `q`. Thus, ``q = f(\operatorname{inverse\_f}(p))`` is a closest point on the
surface.
"""
function project!(M::ParametricSurface, q, p)
    u = ManifoldsBase.allocate_on(M.M_param)
    M.inverse_f!(u, p)
    M.f!(q, u)
    return q
end

@doc raw"""
    project!(M::ParametricSurface, Y, p, X)

Project the ambient vector `X` orthogonally onto the tangent space of `M` at `p` and store it
in `Y`.

For ``p = f(u)`` and ``J = \mathrm Df(u)``, this computes

```math
Y = J\bigl(J \backslash X\bigr),
```

where ``J \backslash X`` denotes the least-squares solution.
"""
function project!(M::ParametricSurface, Y, p, X)
    u = ManifoldsBase.allocate_on(M.M_param)
    M.inverse_f!(u, p)
    J = Matrix{promote_type(eltype(p), eltype(X))}(
        undef, manifold_dimension(M.M_embed), manifold_dimension(M.M_param)
    )
    M.jacobian_f!(J, u)
    Y .= J * (J \ X)
    return Y
end

"""
    ParametricSurfaceAtlas(A)

Atlas for a [`ParametricSurface`](@ref) obtained by forwarding the parameter-space atlas `A`.
"""
struct ParametricSurfaceAtlas{TA <: AbstractAtlas{ℝ}} <: AbstractAtlas{ℝ}
    A::TA
end

ManifoldsBase.@fieldwise_equality ParametricSurfaceAtlas

"""
    get_default_atlas(M::ParametricSurface)

Return the [`ParametricSurfaceAtlas`](@ref) forwarding the default atlas of the parameter
space of `M`.
"""
get_default_atlas(M::ParametricSurface) = ParametricSurfaceAtlas(get_default_atlas(M.M_param))

"""
    affine_connection!(M::ParametricSurface, Zc, A::ParametricSurfaceAtlas, i, a, Xc, Yc)

Store the Levi-Civita affine connection in forwarded chart coordinates in `Zc`.
"""
function affine_connection!(M::ParametricSurface, Zc, A::ParametricSurfaceAtlas, i, a, Xc, Yc)
    return levi_civita_affine_connection!(M, Zc, A, i, a, Xc, Yc)
end

"""
    check_chart_switch(M::ParametricSurface, A::ParametricSurfaceAtlas, i, a; kwargs...)

Delegate the chart-switch condition to the parameter-space atlas wrapped by `A`.
"""
check_chart_switch(M::ParametricSurface, A::ParametricSurfaceAtlas, i, a; kwargs...) =
    check_chart_switch(M.M_param, A.A, i, a; kwargs...)

@doc raw"""
    gaussian_curvature(M::ParametricSurface, p; kwargs...)

Return the Gaussian curvature of `M` at embedded point `p`, computed in its forwarded atlas.

For a surface, the Gaussian curvature is half of the Ricci scalar,

```math
K(p) = \tfrac{1}{2}\operatorname{Ric}(p).
```
"""
function gaussian_curvature(M::ParametricSurface, p; kwargs...)
    A = get_default_atlas(M)
    i = get_chart_index(M, A, p)
    a = get_parameters(M, A, i, p)
    return ricci_curvature(M, A, i, a; kwargs...) / 2
end

@doc raw"""
    inner(M::ParametricSurface, A::ParametricSurfaceAtlas, i, a, Xc, Yc)

Return the pullback Euclidean inner product of chart-coordinate vectors `Xc` and `Yc`.

Writing ``u`` for the parameter point and ``J = \mathrm Df(u)``, the metric is

```math
g_u(X_c, Y_c) = \langle JX_c, JY_c \rangle.
```
"""
function inner(M::ParametricSurface, A::ParametricSurfaceAtlas, i, a, Xc, Yc)
    u = get_point(M.M_param, A.A, i, a)
    J = Matrix{promote_type(eltype(u), eltype(Xc), eltype(Yc))}(
        undef, manifold_dimension(M.M_embed), manifold_dimension(M.M_param)
    )
    M.jacobian_f!(J, u)
    return dot(J * Xc, J * Yc)
end

"""
    get_chart_index(M::ParametricSurface, A::ParametricSurfaceAtlas, p)

Return the chart index in `A` containing embedded point `p`.
"""
function get_chart_index(M::ParametricSurface, A::ParametricSurfaceAtlas, p)
    u = ManifoldsBase.allocate_on(M.M_param)
    M.inverse_f!(u, p)
    return get_chart_index(M.M_param, A.A, u)
end

"""
    get_chart_index(M::ParametricSurface, A::ParametricSurfaceAtlas, i, a)

Return the chart index in `A` containing the point represented by local coordinates `a` in
chart `i`.
"""
function get_chart_index(M::ParametricSurface, A::ParametricSurfaceAtlas, i, a)
    u_a = get_point(M.M_param, A.A, i, a)
    return get_chart_index(M.M_param, A.A, u_a)
end

"""
    get_parameters!(M::ParametricSurface, a, A::ParametricSurfaceAtlas, i, p)

Store in `a` the local parameters of embedded point `p` in chart `i` of
[`ParametricSurfaceAtlas`](@ref) `A`.
"""
function get_parameters!(M::ParametricSurface, a, A::ParametricSurfaceAtlas, i, p)
    u = ManifoldsBase.allocate_on(M.M_param)
    M.inverse_f!(u, p)
    return get_parameters!(M.M_param, a, A.A, i, u)
end

"""
    get_point!(M::ParametricSurface, p, A::ParametricSurfaceAtlas, i, a)

Store in `p` the embedded point represented by local parameters `a` in chart `i` of
[`ParametricSurfaceAtlas`](@ref) `A`.
"""
function get_point!(M::ParametricSurface, p, A::ParametricSurfaceAtlas, i, a)
    u = ManifoldsBase.allocate_on(M.M_param)
    get_point!(M.M_param, u, A.A, i, a)
    M.f!(p, u)
    return p
end

"""
    get_coordinates_induced_basis!(
        M::ParametricSurface, cX, p, X,
        B::InducedBasis{ℝ, TangentSpaceType, <:ParametricSurfaceAtlas}
    )

Store in `cX` the coordinates of embedded tangent vector `X` at `p` in the basis induced by
forwarded atlas `B`.
"""
function get_coordinates_induced_basis!(
        M::ParametricSurface, cX, p, X,
        B::InducedBasis{ℝ, TangentSpaceType, <:ParametricSurfaceAtlas},
    )
    u = ManifoldsBase.allocate_on(M.M_param)
    M.inverse_f!(u, p)
    J = Matrix{promote_type(eltype(p), eltype(X))}(
        undef, manifold_dimension(M.M_embed), manifold_dimension(M.M_param)
    )
    M.jacobian_f!(J, u)
    B_param = induced_basis(M.M_param, B.A.A, B.i)
    return get_coordinates!(M.M_param, cX, u, J \ X, B_param)
end

"""
    get_vector_induced_basis!(
        M::ParametricSurface,
        X,
        p,
        cX,
        B::InducedBasis{ℝ, TangentSpaceType, <:ParametricSurfaceAtlas},
    )

Store in `X` the embedded tangent vector at `p` represented by coordinates `cX` in the basis
induced by forwarded atlas `B`.
"""
function get_vector_induced_basis!(
        M::ParametricSurface,
        X,
        p,
        cX,
        B::InducedBasis{ℝ, TangentSpaceType, <:ParametricSurfaceAtlas},
    )
    u = ManifoldsBase.allocate_on(M.M_param)
    M.inverse_f!(u, p)
    B_param = induced_basis(M.M_param, B.A.A, B.i)
    X_param = get_vector(M.M_param, u, cX, B_param)
    J = Matrix{promote_type(eltype(p), eltype(X_param))}(
        undef, manifold_dimension(M.M_embed), manifold_dimension(M.M_param)
    )
    M.jacobian_f!(J, u)
    X .= J * X_param
    return X
end
