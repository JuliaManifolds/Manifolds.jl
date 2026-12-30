function ManifoldsBase.allocate_coordinates(::ProductManifold, p::ArrayPartition, T, n::Int)
    return allocate(submanifold_component(p, 1), T, n)
end

function adjoint_Jacobi_field(
        M::ProductManifold, p::ArrayPartition, q::ArrayPartition, t, X::ArrayPartition, β::Tβ
    ) where {Tβ}
    return ArrayPartition(
        map(
            adjoint_Jacobi_field,
            M.manifolds,
            submanifold_components(M, p),
            submanifold_components(M, q),
            ntuple(_ -> t, length(M.manifolds)),
            submanifold_components(M, X),
            ntuple(_ -> β, length(M.manifolds)),
        )...,
    )
end

function allocate_result(M::ProductManifold, f::typeof(get_point), a::AbstractVector)
    return ArrayPartition(map(M_i -> allocate_result(M_i, f, a), M.manifolds)...)
end
# disambiguation
function allocate_result(M::ProductManifold, f::typeof(get_point), a::ArrayPartition)
    return @invoke allocate_result(M, f, a::AbstractVector)
end

function get_point(M::ProductManifold, A::ProductAtlas, i::Tuple, a)
    # componentwise instead of `get_point!`, to preserve immutable points
    return ArrayPartition(
        map(get_point, M.manifolds, A.atlases, i, _split_coordinates(M, a))
    )
end

function Manifolds._match_point_type(
        ::Type{ArrayPartition{T, S}}, y::ArrayPartition
    ) where {T, S <: Tuple}
    parts = ntuple(i -> Manifolds._match_point_type(fieldtype(S, i), y.x[i]), Val(fieldcount(S)))
    return ArrayPartition(parts...)
end

function mean(
        M::ProductManifold, x::AbstractVector{<:ArrayPartition}, w::AbstractWeights,
        e::Manifolds.ExtrinsicMean;
        kwargs...,
    )
    # componentwise instead of `mean!`, to preserve immutable points
    return ArrayPartition(
        map(M.manifolds, ntuple(identity, length(M.manifolds))) do N, i
            return mean(N, [submanifold_component(M, p, i) for p in x], w, e; kwargs...)
        end...,
    )
end

function get_coordinates(
        M::ProductManifold, p, X, B::InducedBasis{ℝ, Manifolds.TangentSpaceType, <:ProductAtlas}
    )
    subbases = map((Mj, Aj, ij) -> induced_basis(Mj, Aj, ij), M.manifolds, B.A.atlases, B.i)
    reps = map(
        get_coordinates,
        M.manifolds,
        submanifold_components(M, p),
        submanifold_components(M, X),
        subbases,
    )
    return vcat(reps...)
end

function get_vector(
        M::ProductManifold,
        p::ArrayPartition,
        Xⁱ,
        B::InducedBasis{ℝ, Manifolds.TangentSpaceType, <:ProductAtlas},
    )
    @assert length(Xⁱ) == manifold_dimension(M)
    tXⁱ = _split_coordinates(M, Xⁱ)
    subbases = map((Mj, Aj, ij) -> induced_basis(Mj, Aj, ij), M.manifolds, B.A.atlases, B.i)
    ts = Manifolds.ziptuples(M.manifolds, submanifold_components(M, p), tXⁱ, subbases)
    return ArrayPartition(map((@inline t -> get_vector(t...)), ts))
end

function jacobi_field(
        M::ProductManifold, p::ArrayPartition, q::ArrayPartition, t, X::ArrayPartition, β::Tβ
    ) where {Tβ}
    return ArrayPartition(
        map(
            jacobi_field,
            M.manifolds,
            submanifold_components(M, p),
            submanifold_components(M, q),
            ntuple(_ -> t, length(M.manifolds)),
            submanifold_components(M, X),
            ntuple(_ -> β, length(M.manifolds)),
        )...,
    )
end

function riemannian_gradient(M::ProductManifold, p::ArrayPartition, X::ArrayPartition)
    return ArrayPartition(
        map(
            riemannian_gradient,
            M.manifolds,
            submanifold_components(M, p),
            submanifold_components(M, X),
        ),
    )
end
