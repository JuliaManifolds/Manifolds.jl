@doc raw"""
    EssentialManifold <: AbstractPowerManifold{ℝ}

The essential manifold is the space of the essential matrices which is represented as
a quotient space of the [`Rotations`](@ref) manifold product ``\mathrm{SO}(3)^2``.

Let ``R_x(θ), R_y(θ), R_z(θ) \in ℝ^{3×3}`` denote the rotation around the ``x``,
``y``, and ``z`` axis in ``ℝ^3``, respectively, and further the groups

```math
H_z = \bigl\{(R_z(θ),R_z(θ))\ \big|\ θ ∈ [-π,π) \bigr\}
```

and

```math
H_π = \bigl\{ (I,I), (R_x(π), R_x(π)), (I,R_z(π)), (R_x(π), R_y(π))  \bigr\}
```

acting elementwise on the left from ``\mathrm{SO}(3)^2`` (component wise).

Then the unsigned Essential manifold ``\mathcal{M}_{\text{E}}`` can be identified
with the quotient space

````math
\mathcal{M}_{\text{E}} := (\text{SO}(3)×\text{SO}(3))/(H_z × H_π),
````

and for the signed Essential manifold ``\mathcal{M}_{\text{Ǝ}}``, the quotient reads

````math
\mathcal{M}_{\text{Ǝ}} := (\text{SO}(3)×\text{SO}(3))/(H_z).
````

An essential matrix is defined as

````math
E = (R'_1)^T [T'_2 - T'_1]_{×} R'_2,
````

where the poses of two cameras ``(R_i', T_i'), i=1,2``, are contained in the space of
rigid body transformations ``SE(3)`` and the operator ``[⋅]_{×}\colon ℝ^3 → \operatorname{SkewSym}(3)``
denotes the matrix representation of the cross product operator. For more details see [TronDaniilidis:2017](@cite).

# Constructor
    EssentialManifold(is_signed=true)

Generate the manifold of essential matrices, either the signed (`is_signed=true`) or
unsigned (`is_signed=false`) variant.

"""
struct EssentialManifold <: AbstractPowerManifold{ℝ, Rotations{TypeParameter{Tuple{3}}}, NestedPowerRepresentation}
    is_signed::Bool
    manifold::Rotations{TypeParameter{Tuple{3}}}
end

function EssentialManifold(is_signed::Bool = true)
    return EssentialManifold(is_signed, Rotations(3; parameter = :type))
end

@doc raw"""
    check_point(M::EssentialManifold, p; kwargs...)

Check whether the matrix is a valid point on the [`EssentialManifold`](@ref) `M`,
i.e. a 2-element array containing SO(3) matrices.
"""
function check_point(M::EssentialManifold, p; kwargs...)
    return check_point(PowerManifold(M.manifold, NestedPowerRepresentation(), 2), p; kwargs...)
end

"""
    check_vector(M::EssentialManifold, p, X; kwargs... )

Check whether `X` is a tangent vector to manifold point `p` on the [`EssentialManifold`](@ref) `M`,
i.e. `X` has to be a 2-element array of `3`-by-`3` skew-symmetric matrices.
"""
function check_vector(M::EssentialManifold, p, X; kwargs...)
    return check_vector(
        PowerManifold(M.manifold, NestedPowerRepresentation(), 2), p, X;
        kwargs...,
    )
end

@doc raw"""
    distance(M::EssentialManifold, p, q)

Compute the Riemannian distance between the two points `p` and `q` on the [`EssentialManifold`](@ref). This is done by
computing the distance of the equivalence classes ``[p]`` and ``[q]`` of the points
``p=(R_{p_1},R_{p_2}), q=(R_{q_1},R_{q_2}) ∈ SO(3)^2``, respectively. Two points in ``SO(3)^2`` are equivalent iff their
corresponding essential matrices, given by
````math
E = R_1^T [e_z]_{×}R_2,
````
are equal (up to a sign flip). Using the logarithmic map, the distance is given by
````math
\text{dist}([p],[q]) = \| \text{log}_{[p]} [q] \| = \| \log_p (S_z(t_{\text{opt}})q) \|,
````
where ``S_z ∈ H_z = \{(R_z(θ),R_z(θ))\colon θ \in [-π,π) \}`` in which ``R_z(θ)`` is the rotation around the z axis with angle
``θ`` and ``t_{\text{opt}}`` is the minimizer of the cost function
````math
f(t) = f_1 + f_2, \quad f_i = \frac{1}{2} θ^2_i(t), \quad θ_i(t)=d(R_{p_i},R_z(t)R_{b_i}) \text{ for } i=1,2,
````
where ``d(⋅,⋅)`` is the distance function in ``SO(3)`` [TronDaniilidis:2017](@cite).
"""
distance(M::EssentialManifold, p, q) = norm(M, p, log(M, p, q))

@doc raw"""
    exp(M::EssentialManifold, p, X)

Compute the exponential map on the [`EssentialManifold`](@ref) from `p` into direction
`X`, i.e.
````math
\text{exp}_p(X) =\text{exp}_g( \tilde X),  \quad g \in \text(SO)(3)^2,
````
where ``\tilde X`` is the horizontal lift of ``X``[TronDaniilidis:2017](@cite).
"""
exp(::EssentialManifold, ::Any...)

get_iterator(::EssentialManifold) = Base.OneTo(2)

@doc raw"""
    isapprox(M::EssentialManifold, p, q; kwargs...)

Test whether two points `p`, `q` on the [`EssentialManifold`](@ref) `M` are (approximately) the same.
Since this is a quotient manifold, the test is performed by checking their distance, that is
``d_{\mathcal M}(p,q) \approx 0`` with the classical `isapprox`. The `kwargs...` are passed on
to this; `atol` defaults to the square root of the machine epsilon of the entries of `p` and `q`.
"""
isapprox(::EssentialManifold, ::Any, ::Any)

function _isapprox(M::EssentialManifold, p, q; atol = sqrt(max_eps(p, q)), kwargs...)
    return isapprox(distance(M, p, q), 0; atol = atol, kwargs...)
end

@doc raw"""
    inverse_retract(M::EssentialManifold, p, q, ::LogarithmicInverseRetraction)

Compute the [logarithmic map](@ref log(::EssentialManifold, ::Any, ::Any)).
On `EssentialManifold` by default inverse retractions use the power manifold structure,
which is not correct for `LogarithmicInverseRetraction`.
"""
inverse_retract(::EssentialManifold, ::Any, ::Any, ::LogarithmicInverseRetraction)

# Without these methods the componentwise ones for power manifolds are used, which ignore the quotient.
function inverse_retract(M::EssentialManifold, p, q, ::LogarithmicInverseRetraction)
    return log(M, p, q)
end
function inverse_retract!(M::EssentialManifold, X, p, q, ::LogarithmicInverseRetraction)
    return log!(M, X, p, q)
end

"""
    is_flat(::EssentialManifold)

Return false. [`EssentialManifold`](@ref) is not a flat manifold.
"""
is_flat(M::EssentialManifold) = false

@doc raw"""
    log(M::EssentialManifold, p, q)

Compute the logarithmic map on the [`EssentialManifold`](@ref) `M`, i.e. the tangent vector,
whose geodesic starting from `p` reaches `q` after time 1. Here, ``p=(R_{p_1},R_{p_2})`` and
``q=(R_{q_1},R_{q_2})`` are elements of ``SO(3)^2``. We use that any essential matrix can, up to
scale, be decomposed to
````math
E = R_1^T [e_z]_{×}R_2,
````
where ``(R_1,R_2)∈SO(3)^2``. Two points in ``SO(3)^2`` are equivalent iff their corresponding
essential matrices are equal (up to a sign flip).
To compute the logarithm, we first move `q` to another representative of its equivalence class.
For this, we find ``t= t_{\text{opt}}`` for which the function
````math
f(t) = f_1 + f_2, \quad f_i = \frac{1}{2} θ^2_i(t), \quad θ_i(t)=d(R_{p_i},R_z(t)R_{b_i}) \text{ for } i=1,2,
````
where ``d(⋅,⋅)`` is the distance function in ``SO(3)``, is minimized. Further, the group ``H_z`` acting
on the left on ``SO(3)^2`` is defined as
````math
H_z = \{(R_z(θ),R_z(θ))\colon θ \in [-π,π) \},
````
where ``R_z(θ)`` is the rotation around the z axis with angle ``θ``. Points in ``H_z`` are denoted by
``S_z``. Then, the logarithm is defined
as
````math
\log_p (S_z(t_{\text{opt}})q) = [\text{Log}(R_{p_i}^T R_z(t_{\text{opt}})R_{b_i})]_{i=1,2},
````
where ``\text{Log}`` is the [`logarithm`](@ref log(::Rotations, ::Any...)) on ``SO(3)``. For more
details see [TronDaniilidis:2017](@cite).
"""
log(M::EssentialManifold, ::Any, ::Any)

function log!(M::EssentialManifold, X, p, q)
    # static arrays avoid allocations in the search for the closest representative of q
    ps = (SMatrix{3, 3}(p[1]), SMatrix{3, 3}(p[2]))
    qs = (SMatrix{3, 3}(q[1]), SMatrix{3, 3}(q[2]))
    q_min = qs
    t, f_min = dist_min_angle_pair(ps, qs)
    if !M.is_signed
        # other elements of the group H_π give other members of the equivalence class of q
        Rx, Ry, Rz = Diagonal(SA[1, -1, -1]), Diagonal(SA[-1, 1, -1]), Diagonal(SA[-1, -1, 1])
        for (h1, h2) in ((Rx, Ry), (I, Rz), (Rx, Rx))
            q_temp = (h1 * qs[1], h2 * qs[2])
            t_temp, f_temp = dist_min_angle_pair(ps, q_temp)
            if f_temp < f_min
                q_min = q_temp
                f_min = f_temp
                t = t_temp
            end
        end
    end
    s, c = sincos(t)
    Rzt = SA[c -s 0; s c 0; 0 0 1]

    # use the logarithmic map in SO(3)^2 and the corresponding geodesic between p and the representative of q to compute the solution
    for i in get_iterator(M)
        log!(M.manifold, X[i], p[i], Rzt * q_min[i])
    end
    return X
end

@doc raw"""
    dist_min_angle_pair(p, q)

This function computes the global minimizer of the function
````math
f(t) = f_1 + f_2, \quad f_i = \frac{1}{2} θ^2_i(t), \quad θ_i(t)=d(R_{p_i},R_z(t)R_{b_i}) \text{ for } i=1,2,
````
for the given values. This is done by finding the discontinuity points ``t_{d_i}, i=1,2`` of its derivative
and using Newton's method to minimize the function over the intervals ``[t_{d_1},t_{d_2}]`` and ``[t_{d_2},t_{d_1}+2π]``
separately. Then, the minimizer for which ``f`` is minimal is chosen and given back together with the minimal value.
For more details see Algorithm 1 in [TronDaniilidis:2017](@cite).
"""
function dist_min_angle_pair(p, q)
    #compute rotations
    q211 = q[1] * p[1]'
    q212 = q[2] * p[2]'

    #compute values from Proposition 9
    t_break1, c1, m1, Φ1 = dist_min_angle_pair_discontinuity_distance(q211)
    t_break2, c2, m2, Φ2 = dist_min_angle_pair_discontinuity_distance(q212)

    #check if cost is constant
    tol_m_zero = 5 * eps(eltype(q211)) # i.e. promoted from p and q
    tol_break = sqrt(sqrt(eps(eltype(q211))))
    t_difference = mod(t_break2 - t_break1 + pi, 2 * pi) - pi
    if (abs(m1) < tol_m_zero) && (abs(m2) < tol_m_zero)
        t_min = 0
        f_min = pi^2
    else
        if abs(t_difference) < tol_break
            # Both angles are close to π in the short interval between the discontinuity points,
            # so the minimum is in the other one. Derivatives at its ends are inaccurate.
            t_middle = t_break1 + t_difference / 2
            t_min, f_min = dist_min_angle_pair_df_newton(
                m1, Φ1, c1, m2, Φ2, c2, t_middle + pi,
                t_middle + abs(t_difference) / 2, t_middle + 2 * pi - abs(t_difference) / 2,
            )
        else
            t_search1 = t_break1
            t_search2 = t_break2
            if t_search1 > t_search2
                t_search1 = t_search1 - 2 * pi
            end

            #compute derivatives of each term at discontinuity points
            df1_break1 = dist_min_angle_pair_compute_df_break(q211)
            df2_break2 = dist_min_angle_pair_compute_df_break(q212)

            #compute derivative of each term at other's discontinuity
            # sin(θ) vanishes only at θ = 0, where the limit of the derivative is 0
            θ1_break2 = acos(clamp((m1 * sin(t_break2 + Φ1) + c1 - 1) / 2, -1.0, 1.0))
            s1_break2 = 2 * sin(θ1_break2)
            df1_break2 = iszero(s1_break2) ? zero(θ1_break2) : -θ1_break2 * (m1 * cos(t_break2 + Φ1)) / s1_break2
            θ2_break1 = acos(clamp((m2 * sin(t_break1 + Φ2) + c2 - 1) / 2, -1.0, 1.0))
            s2_break1 = 2 * sin(θ2_break1)
            df2_break1 = iszero(s2_break1) ? zero(θ2_break1) : -θ2_break1 * (m2 * cos(t_break1 + Φ2)) / s2_break1

            #compute left and right derivatives of sum of the two terms
            df_break1n = df1_break1 + df2_break1
            df_break1p = -df1_break1 + df2_break1
            df_break2n = df2_break2 + df1_break2
            df_break2p = -df2_break2 + df1_break2

            # no minimum found yet
            t_min = t_break1
            f_min = Inf
            if sign(df_break1p) != sign(df_break2n)
                #parabolic prediction of min
                t_min0 =
                    t_search1 -
                    df_break1p * (t_search2 - t_search1) / (df_break2n - df_break1p)
                #use Newton's search to find t_min
                t_min, f_min = dist_min_angle_pair_df_newton(
                    m1, Φ1, c1, m2, Φ2, c2, t_min0, t_search1, t_search2
                )
            end
            t_search1 = t_search1 + 2 * pi
            if sign(df_break2p) != sign(df_break1n)
                #parabolic prediction of min
                t_min0 =
                    t_search2 -
                    df_break2p * (t_search1 - t_search2) / (df_break1n - df_break2p)
                #use Newton's search to find t_min
                t_min2, f_min2 = dist_min_angle_pair_df_newton(
                    m1, Φ1, c1, m2, Φ2, c2, t_min0, t_search2, t_search1
                )
                #choose t with lower function values
                if f_min2 < f_min
                    t_min = t_min2
                    f_min = f_min2
                end
            end
        end
    end
    return t_min, f_min
end

@doc raw"""
    dist_min_angle_pair_discontinuity_distance(q)

This function computes the point ``t_{\text{di}}`` for which the first derivative of
````math
f(t) = f_1 + f_2, \quad f_i = \frac{1}{2} θ^2_i(t), \quad θ_i(t)=d(R_{p_i},R_z(t)R_{b_i}) \text{ for } i=1,2,
````
does not exist. This is the case for ``\sin(θ_i(t_{\text{di}})) = 0``. For more details see Proposition 9
and its proof, as well as Lemma 1 in [TronDaniilidis:2017](@cite).
"""
function dist_min_angle_pair_discontinuity_distance(q)
    c1 = q[1, 1] + q[2, 2]
    c2 = q[1, 2] - q[2, 1]
    c3 = q[3, 3]

    m = hypot(c1, c2)
    Φ = atan(c1, c2)

    t_break = -0.5 * pi - Φ
    return t_break, c3, m, Φ
end

@doc raw"""
    dist_min_angle_pair_compute_df_break(q)

This function computes the absolute value of the derivatives of each term ``f_i, i=1,2,`` at its discontinuity point
``t_{\text{di}}``. There ``R = R_z(t_{\text{di}})q`` is a half turn around a unit vector ``n``, so
``R = 2nn^{\mathrm{T}} - I`` and the derivative is ``π|n_3| = π\sqrt{(1 + q_{33})/2}``.
For more details see [TronDaniilidis:2017](@cite).
"""
function dist_min_angle_pair_compute_df_break(q)
    # 1 + q[3, 3], computed without cancellation when it is close to 0
    a = q[3, 3] < 0 ? (q[1, 3]^2 + q[2, 3]^2) / (1 - q[3, 3]) : 1 + q[3, 3]
    return pi * sqrt(a / 2)
end

@doc raw"""
    dist_min_angle_pair_df_newton(m1, Φ1, c1, m2, Φ2, c2, t_min, t_low, t_high)

This function computes the minimizer of the function
````math
f(t) = f_1 + f_2, \quad f_i = \frac{1}{2} θ^2_i(t), \quad θ_i(t)=d(R_{p_i},R_z(t)R_{b_i}) \text{ for } i=1,2,
````
in the interval ``[```t_low`, `t_high```]`` using Newton's method. For more details see [TronDaniilidis:2017](@cite).
"""
function dist_min_angle_pair_df_newton(m1, Φ1, c1, m2, Φ2, c2, t_min, t_low, t_high)
    tol_dist = sqrt(eps(eltype(t_min)))
    θ1 = zero(t_min)
    θ2 = zero(t_min)
    for i in 1:100
        #compute auxiliary values
        mc1 = m1 * cos(t_min + Φ1)
        mc2 = m2 * cos(t_min + Φ2)

        #compute θi, i=1,2
        θ1 = acos(clamp(((m1 * sin(t_min + Φ1) + c1 - 1) / 2), -1, 1))
        θ2 = acos(clamp(((m2 * sin(t_min + Φ2) + c2 - 1) / 2), -1, 1))

        #compute the first derivatives di, i=1,2
        # sin(θi) vanishes only at θi = 0, where also mci = 0 and the limit is 0
        s1 = 2 * sin(θ1)
        s2 = 2 * sin(θ2)
        d1 = iszero(s1) ? zero(θ1) : (-θ1 * mc1) / s1
        d2 = iszero(s2) ? zero(θ2) : (-θ2 * mc2) / s2
        d = d1 + d2

        #compute the second derivatives ddi, i=1,2
        # at θi = 0 the limit of the second derivative is 1
        eztuSq1 = iszero(s1) ? one(θ1) : (mc1 / s1)^2
        eztuSq2 = iszero(s2) ? one(θ2) : (mc2 / s2)^2
        dd1 = iszero(s1) ? one(θ1) : eztuSq1 + θ1 / 2 * cot(θ1 / 2) * (1 - eztuSq1)
        dd2 = iszero(s2) ? one(θ2) : eztuSq2 + θ2 / 2 * cot(θ2 / 2) * (1 - eztuSq2)
        dd = dd1 + dd2

        #compute the new t_min
        t_old = t_min
        t_min = clamp(t_old - d / dd, t_low + tol_dist, t_high - tol_dist)
        if abs(t_min - t_old) < tol_dist
            break
        end
    end
    f_min = (θ1^2 + θ2^2) / 2
    return t_min, f_min
end

@doc raw"""
    manifold_dimension(M::EssentialManifold)

Return the manifold dimension of the [`EssentialManifold`](@ref), which is `5`[TronDaniilidis:2017](@cite).
"""
function manifold_dimension(::EssentialManifold)
    return 5
end

function power_dimensions(::EssentialManifold)
    return (2,)
end

@doc raw"""
    mean(
        M::EssentialManifold,
        x::AbstractVector,
        w::AbstractWeights,
        ::ExtrinsicEstimation{EfficientEstimator},
    )

Throw an `ArgumentError`, since the extrinsic mean is not implemented on the
[`EssentialManifold`](@ref). It is a quotient of a power manifold, so components of points can not
be averaged separately. Use for example [`GeodesicInterpolation`](@extref `ManifoldsBase.GeodesicInterpolation`)
instead.
"""
mean(::EssentialManifold, ::AbstractVector, ::AbstractWeights, ::ExtrinsicEstimation{EfficientEstimator})
function Statistics.mean!(
        M::EssentialManifold, y, x::AbstractVector, w::AbstractWeights, ::ExtrinsicMean; kwargs...,
    )
    return _no_extrinsic_mean(M)
end
function Statistics.mean(
        M::EssentialManifold, x::AbstractVector{<:AbstractArray{<:SArray}}, w::AbstractWeights,
        ::ExtrinsicMean;
        kwargs...,
    )
    return _no_extrinsic_mean(M)
end

@doc raw"""
    project(M::EssentialManifold, p, X)

Project the matrix `X` onto the tangent space
````math
T_{p} \text{SO}(3)^2 = T_{\text{vp}}\text{SO}(3)^2 ⊕ T_{\text{hp}}\text{SO}(3)^2,
````
by first computing its projection onto the vertical space ``T_{\text{vp}}\text{SO}(3)^2`` using [`vert_proj`](@ref).
Then the orthogonal projection of `X` onto the horizontal space ``T_{\text{hp}}\text{SO}(3)^2`` is defined as
````math
\Pi_h(X) = X - \frac{\text{vert\_proj}_p(X)}{2} \begin{bmatrix} R_1^T e_z \\ R_2^T e_z \end{bmatrix},
````
with ``R_i = R_0 R'_i, i=1,2,`` where ``R'_i`` is part of the pose of camera ``i`` ``g_i = (R'_i,T'_i) ∈ \text{SE}(3)``
and ``R_0 ∈ \text{SO}(3)`` such that ``R_0(T'_2-T'_1) = e_z``.
"""
project(::EssentialManifold, ::Any, ::Any)

function project!(M::EssentialManifold, Y, p, X)
    X_proj = [pe' * Xe for (pe, Xe) in zip(p, X)]
    X_proj .= [0.5 * (Xe - Xe') for Xe in X_proj]
    # projection on the vertical component
    s = vert_proj(M, p, X_proj)
    # orthogonal projection
    copyto!(
        Y,
        [
            Xe - (s / 2) * get_vector(M.manifold, pe, pe[3, :], DefaultOrthogonalBasis())
                for (Xe, pe) in zip(X_proj, p)
        ],
    )
    return Y
end

@doc raw"""
    get_coordinates(M::EssentialManifold, p, X, ::DefaultOrthonormalBasis)
    get_coordinates!(M::EssentialManifold, c, p, X, ::DefaultOrthonormalBasis)

Compute the five coordinates of the horizontal tangent vector `X` at `p` ``= (R_1, R_2)`` in an
orthonormal basis of the horizontal space.

The vertical space is spanned by the velocity of the action of ``H_z`` at ``θ = 0``, which in the
coordinates of the two rotations reads ``(R_1^{\mathrm{T}}e_z, R_2^{\mathrm{T}}e_z)``, see
[`vert_proj`](@ref) and [TronDaniilidis:2017](@cite). The Householder reflection that maps this
direction to the last of the six coordinates maps the first five coordinate directions to an
orthonormal basis of its orthogonal complement, the horizontal space.
"""
function get_coordinates(M::EssentialManifold, p, X, B::DefaultOrthonormalBasis{ℝ, TangentSpaceType})
    return get_coordinates!(M, allocate_result(M, get_coordinates, p, X, B), p, X, B)
end
function get_coordinates!(M::EssentialManifold, c, p, X, B::DefaultOrthonormalBasis{ℝ, TangentSpaceType})
    d = vcat(get_coordinates(M.manifold, p[1], X[1], B), get_coordinates(M.manifold, p[2], X[2], B))
    return c .= view(_horizontal_reflection(p) * d, 1:5)
end

@doc raw"""
    get_vector(M::EssentialManifold, p, c, ::DefaultOrthonormalBasis)
    get_vector!(M::EssentialManifold, Y, p, c, ::DefaultOrthonormalBasis)

Compute the horizontal tangent vector at `p` with the five coordinates `c` in the basis that
`get_coordinates` on the [`EssentialManifold`](@ref) uses.
"""
function get_vector(M::EssentialManifold, p, c, B::DefaultOrthonormalBasis{ℝ, TangentSpaceType})
    return get_vector!(M, allocate_result(M, get_vector, p, c), p, c, B)
end
function get_vector!(M::EssentialManifold, Y, p, c, B::DefaultOrthonormalBasis{ℝ, TangentSpaceType})
    d = _horizontal_reflection(p) * vcat(c, 0)
    get_vector!(M.manifold, Y[1], p[1], view(d, 1:3), B)
    get_vector!(M.manifold, Y[2], p[2], view(d, 4:6), B)
    return Y
end

@doc raw"""
    get_basis(M::EssentialManifold, p, ::DefaultOrthonormalBasis)

Return the five orthonormal basis vectors of the horizontal space at `p` that `get_coordinates`
on the [`EssentialManifold`](@ref) uses.
"""
function get_basis(M::EssentialManifold, p, B::DefaultOrthonormalBasis{ℝ, TangentSpaceType})
    return CachedBasis(B, [get_vector(M, p, e, B) for e in eachcol(Matrix{eltype(p[1])}(I, 5, 5))])
end

const _EssentialCachedBasis = CachedBasis{ℝ, <:DefaultOrthonormalBasis{ℝ, TangentSpaceType}, <:AbstractVector}

function get_coordinates(M::EssentialManifold, p, X, B::_EssentialCachedBasis)
    return [inner(M, p, X, V) for V in B.data]
end
function get_coordinates!(M::EssentialManifold, c, p, X, B::_EssentialCachedBasis)
    return map!(V -> inner(M, p, X, V), c, B.data)
end
function get_vector(M::EssentialManifold, p, c, B::_EssentialCachedBasis)
    return get_vector!(M, allocate_result(M, get_vector, p, c), p, c, B)
end
function get_vector!(M::EssentialManifold, Y, p, c, B::_EssentialCachedBasis)
    return copyto!(Y, sum(c .* B.data))
end

function _horizontal_reflection(p)
    w = vcat(p[1][3, :], p[2][3, :]) ./ sqrt(2) # the vertical direction, of unit length
    w[end] += w[end] < 0 ? -1 : 1
    return I - 2 * w * w' / dot(w, w)
end

function Base.show(io::IO, M::EssentialManifold)
    return print(io, "EssentialManifold($(M.is_signed))")
end

function parallel_transport_direction(M::EssentialManifold, p, X, d)
    return parallel_transport_to(M, p, X, exp(M, p, d))
end
function parallel_transport_direction!(M::EssentialManifold, Y, p, X, d)
    parallel_transport_to!(M, Y, p, X, exp(M, p, d))
    return Y
end

@doc raw"""
    parallel_transport_to(M::EssentialManifold, p, X, q)

Compute the vector transport of the tangent vector `X` at `p` to `q` on the
[`EssentialManifold`](@ref) `M` using left translation of the ambient group.
"""
function parallel_transport_to(::EssentialManifold, p, X, q)
    # group operation in the ambient group
    pq = [qe' * pe for (pe, qe) in zip(p, q)]
    # left translation
    return [pqe * Xe * pqe' for (pqe, Xe) in zip(pq, X)]
end
function parallel_transport_to!(::EssentialManifold, Y, p, X, q)
    # group operation in the ambient group
    pq = [qe' * pe for (pe, qe) in zip(p, q)]
    # left translation
    copyto!(Y, [pqe * Xe * pqe' for (pqe, Xe) in zip(pq, X)])
    return Y
end

@doc raw"""
    rand(M::EssentialManifold; vector_at = nothing, σ::Real = 1.0)

When `vector_at` is `nothing`, return a random point on the [`EssentialManifold`](@ref) `M`,
a random point on each of the two [`Rotations`](@ref).

When `vector_at` is a point ``p = (R_1, R_2)``, draw a random tangent vector ``X_i`` at ``R_i`` on
the [`Rotations`](@ref) with standard deviation `σ` for ``i = 1, 2`` and return the projection
[`project`](@ref project(::EssentialManifold, ::Any, ::Any))`(M, p, (R_1X_1, R_2X_2))` of
``X = (X_1, X_2)`` onto the horizontal space,
````math
X - \frac{\text{vert\_proj}_p(X)}{2} \begin{bmatrix} R_1^T e_z \\ R_2^T e_z \end{bmatrix}.
````
"""
rand(::EssentialManifold; σ::Real = 1.0)

function Random.rand!(M::EssentialManifold, pX; kwargs...)
    return rand!(Random.default_rng(), M, pX; kwargs...)
end
function Random.rand!(
        rng::AbstractRNG, M::EssentialManifold, pX;
        vector_at = nothing, σ::Real = 1.0,
    )
    N = PowerManifold(M.manifold, NestedPowerRepresentation(), 2)
    rand!(rng, N, pX; vector_at = vector_at, σ = σ)
    # project takes the tangent vectors in the embedding, p * X
    if vector_at !== nothing
        project!(M, pX, vector_at, map((vi, pXi) -> embed(M.manifold, vi, pXi), vector_at, pX))
    end
    return pX
end


@doc raw"""
    vert_proj(M::EssentialManifold, p, X)

Project `X` onto the vertical space ``T_{\text{vp}}\text{SO}(3)^2`` with
````math
\text{vert\_proj}_p(X) = e_z^T(R_1 X_1 + R_2 X_2),
````
where ``e_z`` is the third unit vector, ``X_i ∈ T_{p}\text{SO}(3)`` for ``i=1,2,`` and it holds ``R_i = R_0 R'_i, i=1,2,`` where ``R'_i`` is part of the
pose of camera ``i`` ``g_i = (R_i,T'_i) ∈ \text{SE}(3)`` and ``R_0 ∈ \text{SO}(3)`` such that ``R_0(T'_2-T'_1) = e_z`` [TronDaniilidis:2017](@cite).
"""
function vert_proj(M::EssentialManifold, p, X)
    return sum(vert_proj.(Ref(M.manifold), p, X))
end
function vert_proj(M::Rotations{TypeParameter{Tuple{3}}}, p, X)
    return (p[3, :]' * get_coordinates(M, p, X, DefaultOrthogonalBasis()))
end
