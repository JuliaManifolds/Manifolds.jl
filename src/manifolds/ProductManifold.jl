function adjoint_Jacobi_field!(M::ProductManifold, Y, p, q, t, X, β::Tβ) where {Tβ}
    map(
        adjoint_Jacobi_field!,
        M.manifolds,
        submanifold_components(M, Y),
        submanifold_components(M, p),
        submanifold_components(M, q),
        ntuple(_ -> t, length(M.manifolds)),
        submanifold_components(M, X),
        ntuple(_ -> β, length(M.manifolds)),
    )
    return Y
end

metric(::ProductManifold) = ProductMetric()

@doc raw"""
    flat(M::ProductManifold, p, X::FVector{TangentSpaceType})

use the musical isomorphism to transform the tangent vector `X` from the tangent space at
`p` on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`)
`M` to a cotangent vector. This can be done elementwise for every entry of `X` (with respect
to the corresponding entry in `p`) separately.
"""
flat(::ProductManifold, ::Any...)

function jacobi_field!(M::ProductManifold, Y, p, q, t, X, β::Tβ) where {Tβ}
    map(
        jacobi_field!,
        M.manifolds,
        submanifold_components(M, Y),
        submanifold_components(M, p),
        submanifold_components(M, q),
        ntuple(_ -> t, length(M.manifolds)),
        submanifold_components(M, X),
        ntuple(_ -> β, length(M.manifolds)),
    )
    return Y
end

"""
    manifold_volume(M::ProductManifold)

Return the volume of [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`)
`M`, i.e. product of volumes of the manifolds `M` is constructed from.
"""
manifold_volume(M::ProductManifold) = mapreduce(manifold_volume, *, M.manifolds)

"""
    metric_signature(M::ProductManifold)

Return the signature of the metric of the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`)
`M`, i.e. the sum of the signatures of the manifolds `M` is constructed from.
"""
metric_signature(M::ProductManifold) = mapreduce(metric_signature, .+, M.manifolds)

function riemannian_gradient!(M::ProductManifold, Y, p, X)
    map(
        riemannian_gradient!,
        M.manifolds,
        submanifold_components(M, Y),
        submanifold_components(M, p),
        submanifold_components(M, X),
    )
    return Y
end

@doc raw"""
    Y = riemannian_Hessian(M::ProductManifold, p, G, H, X)
    riemannian_Hessian!(M::ProductManifold, Y, p, G, H, X)

Compute the Riemannian Hessian ``\operatorname{Hess} f(p)[X]`` given the
Euclidean gradient ``∇ f(\tilde p)`` in `G` and the Euclidean Hessian ``∇^2 f(\tilde p)[\tilde X]`` in `H`,
where ``\tilde p, \tilde X`` are the representations of ``p,X`` in the embedding,.

On a product manifold, this decouples and can be computed elementwise.
"""
riemannian_Hessian(M::ProductManifold, p, G, H, X)

function riemannian_Hessian!(M::ProductManifold, Y, p, G, H, X)
    map(
        riemannian_Hessian!,
        M.manifolds,
        submanifold_components(M, Y),
        submanifold_components(M, p),
        submanifold_components(M, G),
        submanifold_components(M, H),
        submanifold_components(M, X),
    )
    return Y
end

@doc raw"""
    sharp(M::ProductManifold, p, ξ::FVector{CotangentSpaceType})

Use the musical isomorphism to transform the cotangent vector `ξ` from the tangent space at
`p` on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`)
`M` to a tangent vector. This can be done elementwise for every entry of `ξ` (and `p`)
separately
"""
sharp(::ProductManifold, ::Any...)

@doc raw"""
    volume_density(M::ProductManifold, p, X)

Return volume density on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`)
`M`, i.e. product of constituent volume densities.
"""
function volume_density(M::ProductManifold, p, X)
    dens = map(
        volume_density, M.manifolds, submanifold_components(M, p), submanifold_components(M, X)
    )
    return prod(dens)
end

"""
    ProductAtlas(atlases::NTuple{N, AbstractAtlas{𝔽}}) where {N, 𝔽}

Atlas on a [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) obtained by
taking the product of the factor atlases in `atlases`. Chart indices are tuples of the
corresponding factor chart indices and coordinates are concatenated factor coordinates.
"""
struct ProductAtlas{𝔽, TA <: NTuple{N, AbstractAtlas{𝔽}} where {N}} <: AbstractAtlas{𝔽}
    atlases::TA
end

ManifoldsBase.@fieldwise_equality ProductAtlas

ProductAtlas(atlases::AbstractAtlas{𝔽}...) where {𝔽} = ProductAtlas{𝔽, typeof(atlases)}(atlases)

"""
    get_default_atlas(M::ProductManifold)

Return the product of the default atlases of the factor manifolds of `M`.
"""
get_default_atlas(M::ProductManifold) = ProductAtlas(map(get_default_atlas, M.manifolds))

get_chart_index(M::ProductManifold, A::ProductAtlas, p) =
    map(get_chart_index, M.manifolds, A.atlases, submanifold_components(M, p))

function get_chart_index(M::ProductManifold, A::ProductAtlas, i::Tuple, a)
    offset = 0
    return map(M.manifolds, A.atlases, i) do Mj, Aj, ij
        dim = manifold_dimension(Mj)
        result = get_chart_index(Mj, Aj, ij, view(a, (offset + 1):(offset + dim)))
        offset += dim
        return result
    end
end

function get_parameters!(M::ProductManifold, a, A::ProductAtlas, i::Tuple, p)
    offset = 0
    map(M.manifolds, A.atlases, i, submanifold_components(M, p)) do Mj, Aj, ij, pj
        dim = manifold_dimension(Mj)
        get_parameters!(Mj, view(a, (offset + 1):(offset + dim)), Aj, ij, pj)
        offset += dim
    end
    return a
end

function get_point!(M::ProductManifold, p, A::ProductAtlas, i::Tuple, a)
    offset = 0
    map(M.manifolds, submanifold_components(M, p), A.atlases, i) do Mj, pj, Aj, ij
        dim = manifold_dimension(Mj)
        get_point!(Mj, pj, Aj, ij, view(a, (offset + 1):(offset + dim)))
        offset += dim
    end
    return p
end

function get_coordinates_induced_basis!(
        M::ProductManifold, c, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:ProductAtlas}
    )
    offset = 0
    map(M.manifolds, submanifold_components(M, p), submanifold_components(M, X), B.A.atlases, B.i) do Mj, pj, Xj, Aj, ij
        dim = manifold_dimension(Mj)
        get_coordinates_induced_basis!(
            Mj, view(c, (offset + 1):(offset + dim)), pj, Xj, induced_basis(Mj, Aj, ij)
        )
        offset += dim
    end
    return c
end

function get_coordinates!(M::ProductManifold, c, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:ProductAtlas})
    return get_coordinates_induced_basis!(M, c, p, X, B)
end


function get_vector_induced_basis!(
        M::ProductManifold, Y, p, c, B::InducedBasis{ℝ, TangentSpaceType, <:ProductAtlas}
    )
    offset = 0
    map(M.manifolds, submanifold_components(M, Y), submanifold_components(M, p), B.A.atlases, B.i) do Mj, Yj, pj, Aj, ij
        dim = manifold_dimension(Mj)
        get_vector_induced_basis!(
            Mj, Yj, pj, view(c, (offset + 1):(offset + dim)), induced_basis(Mj, Aj, ij)
        )
        offset += dim
    end
    return Y
end

function get_vector!(M::ProductManifold, X, p, Xⁱ, B::InducedBasis{ℝ, TangentSpaceType, <:ProductAtlas})
    return get_vector_induced_basis!(M, X, p, Xⁱ, B)
end

@doc raw"""
    affine_connection!(M::ProductManifold, Zc, A::ProductAtlas, i, a, Xc, Yc)

Compute the affine connection on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) `M` in chart `i`
of the [`ProductAtlas`](@ref) `A`. It decouples and is computed separately on every factor.
"""
function affine_connection!(M::ProductManifold, Zc, A::ProductAtlas{ℝ}, i, a, Xc, Yc)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    map(M.manifolds, A.atlases, i, ranges) do Mj, Aj, ij, r
        affine_connection!(Mj, view(Zc, r), Aj, ij, view(a, r), view(Xc, r), view(Yc, r))
    end
    return Zc
end

"""
    check_chart_switch(M::ProductManifold, A::ProductAtlas, i, a)

Return `true` if the chart should be switched on at least one factor of the
[`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) `M`.
"""
function check_chart_switch(M::ProductManifold, A::ProductAtlas{ℝ}, i, a)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    switches = map(M.manifolds, A.atlases, i, ranges) do Mj, Aj, ij, r
        return check_chart_switch(Mj, Aj, ij, view(a, r))
    end
    return any(switches)
end

@doc raw"""
    det_local_metric(M::ProductManifold, A::ProductAtlas, i, a)

Return the determinant of the local metric on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`)
`M`, i.e. the product of the determinants of the local metrics of the factors.
"""
function det_local_metric(M::ProductManifold, A::ProductAtlas{ℝ}, i, a)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    dets = map(M.manifolds, A.atlases, i, ranges) do Mj, Aj, ij, r
        return det_local_metric(Mj, Aj, ij, view(a, r))
    end
    return prod(dets)
end

@doc raw"""
    inner(M::ProductManifold, A::ProductAtlas, i, a, Xc, Yc)

Compute the inner product of vectors with coefficients `Xc` and `Yc` in the basis induced by
chart `i` of the [`ProductAtlas`](@ref) `A`, i.e. the sum of the inner products on the factors
of the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) `M`.
"""
function inner(M::ProductManifold, A::ProductAtlas{ℝ}, i, a, Xc, Yc)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    inners = map(M.manifolds, A.atlases, i, ranges) do Mj, Aj, ij, r
        return inner(Mj, Aj, ij, view(a, r), view(Xc, r), view(Yc, r))
    end
    return sum(inners)
end

@doc raw"""
    inverse_local_metric(M::ProductManifold, A::ProductAtlas, i, a)

Return the inverse of the local metric on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) `M`.
It is block diagonal, with the inverse local metrics of the factors as blocks.
"""
inverse_local_metric(::ProductManifold, ::ProductAtlas{ℝ}, ::Any, ::Any)

function inverse_local_metric!(M::ProductManifold, ginv::AbstractMatrix, A::ProductAtlas{ℝ}, i, a)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    fill!(ginv, zero(eltype(ginv)))
    map(M.manifolds, A.atlases, i, ranges) do Mj, Aj, ij, r
        # not `inverse_local_metric!`, since atlases may specialize only the allocating variant
        ginv[r, r] .= inverse_local_metric(Mj, Aj, ij, view(a, r))
    end
    return ginv
end

@doc raw"""
    local_metric(M::ProductManifold, A::ProductAtlas, i, a)

Return the local metric on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) `M`.
It is block diagonal, with the local metrics of the factors as blocks.
"""
local_metric(::ProductManifold, ::ProductAtlas{ℝ}, ::Any, ::Any)

function local_metric!(M::ProductManifold, g::AbstractMatrix, A::ProductAtlas{ℝ}, i, a)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    fill!(g, zero(eltype(g)))
    map(M.manifolds, A.atlases, i, ranges) do Mj, Aj, ij, r
        # not `local_metric!`, since atlases may specialize only the allocating variant
        g[r, r] .= local_metric(Mj, Aj, ij, view(a, r))
    end
    return g
end

@doc raw"""
    log_local_metric_density(M::ProductManifold, A::ProductAtlas, i, a)

Return the logarithm of the metric density on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`)
`M`, i.e. the sum of the logarithms of the metric densities of the factors.
"""
function log_local_metric_density(M::ProductManifold, A::ProductAtlas{ℝ}, i, a)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    log_densities = map(M.manifolds, A.atlases, i, ranges) do Mj, Aj, ij, r
        return log_local_metric_density(Mj, Aj, ij, view(a, r))
    end
    return sum(log_densities)
end

@doc raw"""
    transition_map(M::ProductManifold, A_from::ProductAtlas, i_from, A_to::ProductAtlas, i_to, a)

Compute the transition map between charts of two [`ProductAtlas`](@ref)es on the
[`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) `M` separately on every factor.
"""
function transition_map(
        M::ProductManifold, A_from::ProductAtlas{ℝ}, i_from, A_to::ProductAtlas{ℝ}, i_to, a
    )
    return transition_map!(M, similar(a), A_from, i_from, A_to, i_to, a)
end

function transition_map!(
        M::ProductManifold, y, A_from::ProductAtlas{ℝ}, i_from, A_to::ProductAtlas{ℝ}, i_to, a
    )
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    map(
        M.manifolds, A_from.atlases, i_from, A_to.atlases, i_to, ranges
    ) do Mj, Aj_from, ij_from, Aj_to, ij_to, r
        transition_map!(Mj, view(y, r), Aj_from, ij_from, Aj_to, ij_to, view(a, r))
    end
    return y
end

@doc raw"""
    transition_map_diff(M::ProductManifold, A::ProductAtlas, i_from, a, c, i_to)

Compute the differential of the transition map between charts of the [`ProductAtlas`](@ref) `A`
on the [`ProductManifold`](@extref `ManifoldsBase.ProductManifold`) `M` separately on every factor.
"""
function transition_map_diff(M::ProductManifold, A::ProductAtlas{ℝ}, i_from, a, c, i_to)
    c_out = similar(c, promote_type(eltype(a), eltype(c)))
    return transition_map_diff!(M, c_out, A, i_from, a, c, i_to)
end

function transition_map_diff!(M::ProductManifold, c_out, A::ProductAtlas{ℝ}, i_from, a, c, i_to)
    ranges = ManifoldsBase._get_dim_ranges(map(manifold_dimension, M.manifolds))
    map(M.manifolds, A.atlases, i_from, i_to, ranges) do Mj, Aj, ij_from, ij_to, r
        transition_map_diff!(Mj, view(c_out, r), Aj, ij_from, view(a, r), view(c, r), ij_to)
    end
    return c_out
end
