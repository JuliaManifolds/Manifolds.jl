"""
    ArrayPowerRepresentation

Representation of points and tangent vectors on a power manifold using multidimensional arrays.
The first dimensions are equal to [`representation_size`](@ref) of the wrapped manifold and
the following ones are equal to the number of elements in each direction.

[`Torus`](@ref) uses this representation.
"""
struct ArrayPowerRepresentation <: AbstractPowerRepresentation end

@doc raw"""
    PowerMetric <: AbstractMetric

Represent the [`AbstractMetric`](@extref `ManifoldsBase.AbstractMetric`)
on an `AbstractPowerManifold`, i.e. the inner
product on the tangent space is the sum of the inner product of each elements
tangent space of the power manifold.
"""
struct PowerMetric <: AbstractMetric end

function ManifoldsBase.PowerManifold(
        M::AbstractManifold{𝔽}, size::Integer...;
        parameter::Symbol = :field,
    ) where {𝔽}
    size_w = wrap_type_parameter(parameter, size)
    return PowerManifold{𝔽, typeof(M), typeof(size_w), ArrayPowerRepresentation}(M, size_w)
end

const PowerManifoldMultidimensional =
    AbstractPowerManifold{𝔽, <:AbstractManifold{𝔽}, ArrayPowerRepresentation} where {𝔽}

Base.:^(M::AbstractManifold, n) = PowerManifold(M, n...)

function allocate(::PowerManifoldNestedReplacing, x::AbstractArray{<:SArray})
    return similar(x)
end

for PowerRepr in [PowerManifoldNested, PowerManifoldNestedReplacing]
    @eval begin
        function allocate_result(M::$PowerRepr, ::typeof(get_point), a)
            return ManifoldsBase.allocate_on(M)
        end
        function allocate_result(M::$PowerRepr, f::typeof(get_parameters), p)
            return invoke(
                allocate_result, Tuple{AbstractManifold, typeof(get_parameters), Any}, M, f, p
            )
        end
    end
end

@doc raw"""
    flat(M::AbstractPowerManifold, p, X)

use the musical isomorphism to transform the tangent vector `X` from the tangent space at
`p` on an [`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`)  `M` to a cotangent vector.
This can be done elementwise for each entry of `X` (and `p`).
"""
flat(::AbstractPowerManifold, ::Any...)

function flat!(M::AbstractPowerManifold, ξ::RieszRepresenterCotangentVector, p, X)
    rep_size = representation_size(M.manifold)
    for i in get_iterator(M)
        p_i = _read(M, rep_size, p, i)
        flat!(
            M.manifold,
            RieszRepresenterCotangentVector(M.manifold, p_i, _write(M, rep_size, ξ.X, i)),
            p_i,
            _read(M, rep_size, X, i),
        )
    end
    return ξ
end

Base.@propagate_inbounds function Base.getindex(
        p::AbstractArray, M::PowerManifoldMultidimensional, I::Integer...
    )
    return collect(get_component(M, p, I...))
end
Base.@propagate_inbounds function Base.getindex(
        p::AbstractArray{T, N}, M::PowerManifoldMultidimensional, I::Vararg{Integer, N}
    ) where {T, N}
    return get_component(M, p, I...)
end

@doc raw"""
    manifold_volume(M::PowerManifold)

Return the manifold volume of an [`PowerManifold`](@extref `ManifoldsBase.PowerManifold`) `M`.
"""
function manifold_volume(M::PowerManifold)
    size = get_parameter(M.size)
    return manifold_volume(M.manifold)^prod(size)
end

@doc raw"""
    mean(
        M::AbstractPowerManifold,
        x::AbstractVector,
        w::AbstractWeights,
        ::ExtrinsicEstimation{EfficientEstimator},
    )

Compute the extrinsic mean of `x` separately for each component.
"""
mean(::AbstractPowerManifold, ::AbstractVector, ::AbstractWeights, ::ExtrinsicEstimation{EfficientEstimator})
function Statistics.mean!(
        M::AbstractPowerManifold, y, x::AbstractVector, w::AbstractWeights, e::ExtrinsicMean;
        kwargs...,
    )
    rep_size = representation_size(M.manifold)
    for i in get_iterator(M)
        xi = [_read(M, rep_size, p, i) for p in x]
        mean!(M.manifold, _write(M, rep_size, y, i), xi, w, e; kwargs...)
    end
    return y
end
function Statistics.mean!(
        M::PowerManifoldNestedReplacing, y, x::AbstractVector, w::AbstractWeights,
        e::ExtrinsicMean;
        kwargs...,
    )
    for i in get_iterator(M)
        y[i...] = mean(M.manifold, [p[i...] for p in x], w, e; kwargs...)
    end
    return y
end
# Nested points with immutable components
function Statistics.mean(
        M::AbstractPowerManifold, x::AbstractVector{<:AbstractArray{<:SArray}},
        w::AbstractWeights, e::ExtrinsicMean;
        kwargs...,
    )
    y = similar(first(x))
    for i in get_iterator(M)
        y[i...] = mean(M.manifold, [p[i...] for p in x], w, e; kwargs...)
    end
    return y
end

@doc raw"""
    metric_signature(M::AbstractPowerManifold)

Return the signature of the metric of the power manifold `M`, i.e. the signature of the
manifold that is raised to a power, multiplied by the number of its copies.
"""
function metric_signature(M::AbstractPowerManifold)
    return prod(power_dimensions(M)) .* metric_signature(M.manifold)
end

Base.@propagate_inbounds @inline function _read(
        ::PowerManifoldMultidimensional, rep_size::Tuple, x::AbstractArray, i::Tuple
    )
    return view(x, rep_size_to_colons(rep_size)..., i...)
end
Base.@propagate_inbounds @inline function _read(
        ::PowerManifoldMultidimensional, rep_size::Tuple{}, x::AbstractArray, i::NTuple{N, Int}
    ) where {N}
    return x[i...]
end

function Base.view(
        p::AbstractArray,
        M::PowerManifoldMultidimensional,
        I::Union{Integer, Colon, AbstractVector}...,
    )
    rep_size = representation_size(M.manifold)
    return _write(M, rep_size, p, I...)
end

function representation_size(M::PowerManifold)
    return (representation_size(M.manifold)..., get_parameter(M.size)...)
end

@doc raw"""
    Y = riemannian_Hessian(M::AbstractPowerManifold, p, G, H, X)
    riemannian_Hessian!(M::AbstractPowerManifold, Y, p, G, H, X)

Compute the Riemannian Hessian ``\operatorname{Hess} f(p)[X]`` given the
Euclidean gradient ``∇ f(\tilde p)`` in `G` and the Euclidean Hessian ``∇^2 f(\tilde p)[\tilde X]`` in `H`,
where ``\tilde p, \tilde X`` are the representations of ``p,X`` in the embedding,.

On an abstract power manifold, this decouples and can be computed elementwise.
"""
riemannian_Hessian(M::AbstractPowerManifold, p, G, H, X)

function riemannian_Hessian!(M::AbstractPowerManifold, Y, p, G, H, X)
    rep_size = representation_size(M.manifold)
    for i in get_iterator(M)
        riemannian_Hessian!(
            M.manifold,
            _write(M, rep_size, Y, i),
            _read(M, rep_size, p, i),
            _read(M, rep_size, G, i),
            _read(M, rep_size, H, i),
            _read(M, rep_size, X, i),
        )
    end
    return Y
end

@doc raw"""
    riemannian_gradient(M::PowerManifold, p, G; kwargs...)
    riemannian_gradient!(M::PowerManifold, X, p, G; kwargs...)

Compute the Riemannian gradient from the Euclidean gradient `G` of the representation in the
embedding. For the array and the nested power representation it decouples: for every index ``i``
the element ``X_i`` is the Riemannian gradient on the factor manifold at ``p_i`` computed from ``G_i``.
"""
riemannian_gradient(M::PowerManifold, p, G)

function riemannian_gradient!(
        M::PowerManifold{𝔽, TM, TSize, <:Union{ArrayPowerRepresentation, NestedPowerRepresentation}},
        X, p, G; kwargs...,
    ) where {𝔽, TM, TSize}
    rep_size = representation_size(M.manifold)
    for i in get_iterator(M)
        riemannian_gradient!(
            M.manifold, _write(M, rep_size, X, i), _read(M, rep_size, p, i),
            _read(M, rep_size, G, i); kwargs...,
        )
    end
    return X
end

@doc raw"""
    sharp(M::AbstractPowerManifold, p, ξ::RieszRepresenterCotangentVector)

Use the musical isomorphism to transform the cotangent vector `ξ` from the tangent space at
`p` on an [`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`)  `M` to a tangent vector.
This can be done elementwise for every entry of `ξ` (and `p`).
"""
sharp(::AbstractPowerManifold, ::Any...)

function sharp!(M::AbstractPowerManifold, X, p, ξ::RieszRepresenterCotangentVector)
    rep_size = representation_size(M.manifold)
    for i in get_iterator(M)
        p_i = _read(M, rep_size, p, i)
        sharp!(
            M.manifold,
            _write(M, rep_size, X, i),
            p_i,
            RieszRepresenterCotangentVector(M.manifold, p_i, _read(M, rep_size, ξ.X, i)),
        )
    end
    return X
end

function Base.show(
        io::IO, M::PowerManifold{𝔽, TM, TypeParameter{TSize}, ArrayPowerRepresentation}
    ) where {𝔽, TM <: AbstractManifold{𝔽}, TSize}
    return print(
        io, "PowerManifold($(M.manifold), $(join(TSize.parameters, ", ")), parameter=:type)"
    )
end
function Base.show(
        io::IO, M::PowerManifold{𝔽, TM, <:Tuple, ArrayPowerRepresentation}
    ) where {𝔽, TM <: AbstractManifold{𝔽}}
    size = get_parameter(M.size)
    return print(io, "PowerManifold($(M.manifold), $(join(size, ", ")))")
end

@doc raw"""
    volume_density(M::PowerManifold, p, X)

Return volume density on the [`PowerManifold`](@extref `ManifoldsBase.PowerManifold`) `M`, i.e. product of constituent
volume densities.
"""
function volume_density(M::PowerManifold, p, X)
    density = one(float(number_eltype(X)))
    rep_size = representation_size(M.manifold)
    for i in get_iterator(M)
        p_i = _read(M, rep_size, p, i)
        X_i = _read(M, rep_size, X, i)
        density *= volume_density(M.manifold, p_i, X_i)
    end
    return density
end

@inline function _write(
        ::PowerManifoldMultidimensional, rep_size::Tuple, x::AbstractArray, i::Tuple
    )
    return view(x, rep_size_to_colons(rep_size)..., i...)
end


"""
    PowerAtlas(atlas)

Atlas on an [`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`)
obtained by using `atlas` independently on every component. Chart indices have the power
dimensions of the manifold and coordinates concatenate the coordinates of its components.
"""
struct PowerAtlas{TA <: AbstractAtlas{ℝ}} <: AbstractAtlas{ℝ}
    atlas::TA
end

ManifoldsBase.@fieldwise_equality PowerAtlas

"""
    get_default_atlas(M::AbstractPowerManifold)

Return the power atlas induced by the default atlas of the underlying manifold of `M`.

# See also

[`PowerAtlas`](@ref)
"""
get_default_atlas(M::AbstractPowerManifold) = PowerAtlas(get_default_atlas(M.manifold))

@inline _power_index(i, j::Tuple) = i[j...]
@inline _power_index(i, j::Int) = i[j]
@inline _set_power_index!(i, j::Tuple, value) = (i[j...] = value; i)
@inline _set_power_index!(i, j::Int, value) = (i[j] = value; i)

function get_chart_index(M::AbstractPowerManifold, A::PowerAtlas, p)
    indices = Array{Any}(undef, power_dimensions(M)...)
    rep_size = representation_size(M.manifold)
    for j in get_iterator(M)
        _set_power_index!(indices, j, get_chart_index(M.manifold, A.atlas, _read(M, rep_size, p, j)))
    end
    return indices
end

function get_chart_index(M::AbstractPowerManifold, A::PowerAtlas, i, a)
    indices = Array{Any}(undef, power_dimensions(M)...)
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        _set_power_index!(indices, j, get_chart_index(M.manifold, A.atlas, _power_index(i, j), view(a, (offset + 1):(offset + dim))))
        offset += dim
    end
    return indices
end

function get_parameters!(M::AbstractPowerManifold, a, A::PowerAtlas, i, p)
    rep_size = representation_size(M.manifold)
    dim = manifold_dimension(M.manifold)
    offset = 0
    for j in get_iterator(M)
        get_parameters!(M.manifold, view(a, (offset + 1):(offset + dim)), A.atlas, _power_index(i, j), _read(M, rep_size, p, j))
        offset += dim
    end
    return a
end

function get_point!(M::AbstractPowerManifold, p, A::PowerAtlas, i, a)
    rep_size = representation_size(M.manifold)
    dim = manifold_dimension(M.manifold)
    offset = 0
    for j in get_iterator(M)
        get_point!(M.manifold, _write(M, rep_size, p, j), A.atlas, _power_index(i, j), view(a, (offset + 1):(offset + dim)))
        offset += dim
    end
    return p
end

function get_point!(M::PowerManifoldNestedReplacing, p, A::PowerAtlas, i, a)
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        _set_power_index!(p, j, get_point(M.manifold, A.atlas, _power_index(i, j), view(a, (offset + 1):(offset + dim))))
        offset += dim
    end
    return p
end

function get_coordinates_induced_basis!(
        M::AbstractPowerManifold, c, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas}
    )
    rep_size = representation_size(M.manifold)
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        get_coordinates_induced_basis!(
            M.manifold,
            view(c, (offset + 1):(offset + dim)),
            _read(M, rep_size, p, j),
            _read(M, rep_size, X, j),
            induced_basis(M.manifold, B.A.atlas, _power_index(B.i, j)),
        )
        offset += dim
    end
    return c
end

function get_vector_induced_basis!(
        M::AbstractPowerManifold, Y, p, c, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas}
    )
    rep_size = representation_size(M.manifold)
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        get_vector_induced_basis!(
            M.manifold,
            _write(M, rep_size, Y, j),
            _read(M, rep_size, p, j),
            view(c, (offset + 1):(offset + dim)),
            induced_basis(M.manifold, B.A.atlas, _power_index(B.i, j)),
        )
        offset += dim
    end
    return Y
end
function get_vector_induced_basis!(M::PowerManifoldNestedReplacing, Y, p, c, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas})
    dim = manifold_dimension(M.manifold)
    rep_size = representation_size(M.manifold)
    v_iter = 1
    for j in get_iterator(M)
        Y[j...] = get_vector(
            M.manifold,
            _read(M, rep_size, p, j),
            view(c, v_iter:(v_iter + dim - 1)),
            induced_basis(M.manifold, B.A.atlas, _power_index(B.i, j)),
        )
        v_iter += dim
    end
    return Y
end
function get_coordinates(
        M::AbstractPowerManifold, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas}
    )
    return get_coordinates_induced_basis(M, p, X, B)
end
function get_coordinates!(
        M::AbstractPowerManifold, c, p, X, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas}
    )
    return get_coordinates_induced_basis!(M, c, p, X, B)
end

function get_vector(
        M::AbstractPowerManifold, p, c, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas}
    )
    return get_vector_induced_basis(M, p, c, B)
end
function get_vector!(
        M::AbstractPowerManifold, Y, p, c, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas}
    )
    return get_vector_induced_basis!(M, Y, p, c, B)
end
function get_vector!(M::PowerManifoldNestedReplacing, Y, p, c, B::InducedBasis{ℝ, TangentSpaceType, <:PowerAtlas})
    return get_vector_induced_basis!(M, Y, p, c, B)
end

@doc raw"""
    affine_connection!(M::AbstractPowerManifold, Zc, A::PowerAtlas, i, a, Xc, Yc)

Compute the affine connection on the [`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`)
`M` in chart `i` of the [`PowerAtlas`](@ref) `A`. It decouples and is computed elementwise.
"""
function affine_connection!(M::AbstractPowerManifold, Zc, A::PowerAtlas, i, a, Xc, Yc)
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        affine_connection!(
            M.manifold, view(Zc, r), A.atlas, _power_index(i, j),
            view(a, r), view(Xc, r), view(Yc, r),
        )
        offset += dim
    end
    return Zc
end

@doc raw"""
    check_chart_switch(M::AbstractPowerManifold, A::PowerAtlas, i, a)

Return `true` if the chart should be switched on at least one component of the
[`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M`.
"""
function check_chart_switch(M::AbstractPowerManifold, A::PowerAtlas, i, a)
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        check_chart_switch(M.manifold, A.atlas, _power_index(i, j), view(a, r)) && return true
        offset += dim
    end
    return false
end

@doc raw"""
    det_local_metric(M::AbstractPowerManifold, A::PowerAtlas, i, a)

Return the determinant of the local metric on the
[`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M`,
i.e. the product of the determinants of the local metrics of the components.
"""
function det_local_metric(M::AbstractPowerManifold, A::PowerAtlas, i, a)
    dim, offset = manifold_dimension(M.manifold), 0
    d = one(float(eltype(a)))
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        d *= det_local_metric(M.manifold, A.atlas, _power_index(i, j), view(a, r))
        offset += dim
    end
    return d
end

@doc raw"""
    inner(M::AbstractPowerManifold, A::PowerAtlas, i, a, Xc, Yc)

Compute the inner product of vectors with coefficients `Xc` and `Yc` in the basis induced by
chart `i` of the [`PowerAtlas`](@ref) `A`, i.e. the sum of the inner products on the components
of the [`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M`.
"""
function inner(M::AbstractPowerManifold, A::PowerAtlas, i, a, Xc, Yc)
    dim, offset = manifold_dimension(M.manifold), 0
    s = zero(float(promote_type(eltype(a), eltype(Xc), eltype(Yc))))
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        s += inner(
            M.manifold, A.atlas, _power_index(i, j), view(a, r), view(Xc, r), view(Yc, r)
        )
        offset += dim
    end
    return s
end

@doc raw"""
    inverse_local_metric(M::AbstractPowerManifold, A::PowerAtlas, i, a)

Return the inverse of the local metric on the
[`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M`.
It is block diagonal, with the inverse local metrics of the components as blocks.
"""
inverse_local_metric(::AbstractPowerManifold, ::PowerAtlas, ::Any, ::Any)

function inverse_local_metric!(M::AbstractPowerManifold, ginv::AbstractMatrix, A::PowerAtlas, i, a)
    dim, offset = manifold_dimension(M.manifold), 0
    fill!(ginv, zero(eltype(ginv)))
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        # not `inverse_local_metric!`, since atlases may specialize only the allocating variant
        ginv[r, r] .= inverse_local_metric(M.manifold, A.atlas, _power_index(i, j), view(a, r))
        offset += dim
    end
    return ginv
end

@doc raw"""
    local_metric(M::AbstractPowerManifold, A::PowerAtlas, i, a)

Return the local metric on the
[`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M`.
It is block diagonal, with the local metrics of the components as blocks.
"""
local_metric(::AbstractPowerManifold, ::PowerAtlas, ::Any, ::Any)

function local_metric!(M::AbstractPowerManifold, g::AbstractMatrix, A::PowerAtlas, i, a)
    dim, offset = manifold_dimension(M.manifold), 0
    fill!(g, zero(eltype(g)))
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        # not `local_metric!`, since atlases may specialize only the allocating variant
        g[r, r] .= local_metric(M.manifold, A.atlas, _power_index(i, j), view(a, r))
        offset += dim
    end
    return g
end

@doc raw"""
    log_local_metric_density(M::AbstractPowerManifold, A::PowerAtlas, i, a)

Return the logarithm of the metric density on the
[`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M`,
i.e. the sum of the logarithms of the metric densities of the components.
"""
function log_local_metric_density(M::AbstractPowerManifold, A::PowerAtlas, i, a)
    dim, offset = manifold_dimension(M.manifold), 0
    s = zero(float(eltype(a)))
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        s += log_local_metric_density(M.manifold, A.atlas, _power_index(i, j), view(a, r))
        offset += dim
    end
    return s
end

@doc raw"""
    transition_map(M::AbstractPowerManifold, A_from::PowerAtlas, i_from, A_to::PowerAtlas, i_to, a)

Compute the transition map between charts of two [`PowerAtlas`](@ref)es on the
[`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M` elementwise.
"""
function transition_map(
        M::AbstractPowerManifold, A_from::PowerAtlas, i_from, A_to::PowerAtlas, i_to, a
    )
    return transition_map!(M, similar(a), A_from, i_from, A_to, i_to, a)
end

function transition_map!(
        M::AbstractPowerManifold, y, A_from::PowerAtlas, i_from, A_to::PowerAtlas, i_to, a
    )
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        transition_map!(
            M.manifold, view(y, r),
            A_from.atlas, _power_index(i_from, j), A_to.atlas, _power_index(i_to, j), view(a, r),
        )
        offset += dim
    end
    return y
end

@doc raw"""
    transition_map_diff(M::AbstractPowerManifold, A::PowerAtlas, i_from, a, c, i_to)

Compute the differential of the transition map between charts of the [`PowerAtlas`](@ref) `A`
on the [`AbstractPowerManifold`](@extref `ManifoldsBase.AbstractPowerManifold`) `M` elementwise.
"""
function transition_map_diff(M::AbstractPowerManifold, A::PowerAtlas, i_from, a, c, i_to)
    c_out = similar(c, promote_type(eltype(a), eltype(c)))
    return transition_map_diff!(M, c_out, A, i_from, a, c, i_to)
end

function transition_map_diff!(M::AbstractPowerManifold, c_out, A::PowerAtlas, i_from, a, c, i_to)
    dim, offset = manifold_dimension(M.manifold), 0
    for j in get_iterator(M)
        r = (offset + 1):(offset + dim)
        transition_map_diff!(
            M.manifold, view(c_out, r), A.atlas,
            _power_index(i_from, j), view(a, r), view(c, r), _power_index(i_to, j),
        )
        offset += dim
    end
    return c_out
end
