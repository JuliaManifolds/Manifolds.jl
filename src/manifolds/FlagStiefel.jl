"""
    default_inverse_retraction_method(M::Flag)

Return [`PolarInverseRetraction`](@extref `ManifoldsBase.PolarInverseRetraction`)
as the default inverse retraction for the [`Flag`](@ref) manifold.
"""
default_inverse_retraction_method(::Flag) = PolarInverseRetraction()

"""
    default_retraction_method(M::Flag)

Return [`PolarRetraction`](@extref `ManifoldsBase.PolarRetraction`)
as the default retraction for the [`Flag`](@ref) manifold.
"""
default_retraction_method(::Flag) = PolarRetraction()

"""
    default_vector_transport_method(M::Flag)

Return the [`ProjectionTransport`](@extref `ManifoldsBase.ProjectionTransport`)
as the default vector transport method for the [`Flag`](@ref) manifold.
"""
default_vector_transport_method(::Flag) = ProjectionTransport()

function inner(
        M::Flag{<:Any, dp1}, p::AbstractMatrix, X::AbstractMatrix, Y::AbstractMatrix
    ) where {dp1}
    inner_prod = zero(eltype(X))
    pX = p' * X
    pY = p' * Y
    X_perp = X - p * pX
    Y_perp = Y - p * pY
    for i in 1:(dp1 - 1)
        for j in i:(dp1 - 1)
            block_X = _extract_flag(M, pX, j, i)
            block_Y = _extract_flag(M, pY, j, i)
            inner_prod += dot(block_X, block_Y)
        end
    end
    inner_prod += dot(X_perp, Y_perp)
    return inner_prod
end

@doc raw"""
    inverse_retract(M::Flag, p, q, ::PolarInverseRetraction)

Compute the inverse retraction for the [`PolarRetraction`](@extref `ManifoldsBase.PolarRetraction`), on the
[`Flag`](@ref) manifold `M`. The result does not depend on the choice of the matrix that represents
the flag `q`, and it reads
````math
\operatorname{retr}_p^{-1} q = qRS - p,
````
where ``R`` is a block diagonal orthogonal matrix, with one block for each of the ``d`` subspaces, and
``S`` is a symmetric positive definite matrix. They are determined by the condition that the result is
a tangent vector at `p`. This means that ``p^{\mathrm{T}}qRS - I`` is skew-symmetric with zero diagonal
blocks. For a given ``R`` the matrix ``S`` solves the Lyapunov equation
````math
(p^{\mathrm{T}}qR)S + S(p^{\mathrm{T}}qR)^{\mathrm{T}} = 2I,
````
and ``R`` is found using Newton's method.

In general the [`PolarRetraction`](@extref `ManifoldsBase.PolarRetraction`) does not reach all flags
from `p`. An `OutOfInjectivityRadiusError` is thrown if no solution is found, which may happen only for
distant points.
"""
inverse_retract(::Flag, ::Any, ::Any, ::PolarInverseRetraction)

function inverse_retract_polar!(M::Flag, X, p, q)
    mul!(X, q, _inverse_polar_factor(M, _to_dense(float(p' * q))))
    X .-= p
    # removes rounding errors, which are not small relative to X for points close to each other
    return project!(M, X, p, X)
end

"""
    _aligned_blocks(M::Flag, A::AbstractMatrix)

Return the block diagonal orthogonal matrix `R` for which diagonal blocks of `A * R` are symmetric
positive semidefinite. If the determinant of `A * R` is negative, then the direction with the
smallest singular value is reflected.
"""
function _aligned_blocks(M::Flag{<:Any, dp1}, A::AbstractMatrix) where {dp1}
    R = fill!(similar(A), 0)
    svds = [svd(_extract_flag(M, A, i)) for i in 1:(dp1 - 1)]
    for (i, s) in enumerate(svds)
        mul!(_extract_flag(M, R, i), s.V, s.U')
    end
    if det(A * R) < 0
        i = argmin(s -> last(svds[s].S), eachindex(svds))
        v, u = svds[i].V[:, end], svds[i].U[:, end]
        _extract_flag(M, R, i) .-= 2 .* v .* u'
    end
    return R
end

"""
    _inverse_polar_factor(M::Flag, A::AbstractMatrix; max_iterations = 50)

Return the matrix ``RS`` from the formula for the inverse of the polar retraction on [`Flag`](@ref)
for ``A = p^{\\mathrm{T}}q``.
"""
function _inverse_polar_factor(
        M::Flag{<:Any, dp1}, A::AbstractMatrix{T}; max_iterations::Int = 50
    ) where {dp1, T}
    k = size(A, 1)
    dims = M.subspace_dimensions
    # entries of skew-symmetric diagonal blocks
    inds = [(i, j) for l in 1:(dp1 - 1) for j in (dims[l - 1] + 1):dims[l] for i in (dims[l - 1] + 1):(j - 1)]
    skew_entries(B) = [(B[i, j] - B[j, i]) / 2 for (i, j) in inds]

    R = _aligned_blocks(M, A)
    converged = isempty(inds)
    J = Matrix{T}(undef, length(inds), length(inds))
    Ω = zeros(T, k, k)
    try
        for _ in 1:max_iterations
            B = A * R
            S = lyap(B, Matrix{T}(-2I, k, k))
            if converged
                isposdef(Symmetric(S)) || break
                return R * S
            end
            # Derivative of the diagonal blocks when R is multiplied by the exponential of a matrix
            # with entries 1 at (i, j) and -1 at (j, i).
            for (c, (i, j)) in enumerate(inds)
                H = B[:, i] .* S[:, j]' .- B[:, j] .* S[:, i]'
                dS = lyap(B, H + H')
                J[:, c] .= skew_entries(H + B * dS)
            end
            for ((i, j), x) in zip(inds, J \ skew_entries(B * S))
                Ω[i, j] = -x
                Ω[j, i] = x
            end
            nΩ = norm(Ω)
            # the convergence is quadratic
            converged = nΩ < sqrt(eps(T))
            nΩ > 1 && (Ω ./= nΩ)
            R = R * exp(Ω)
        end
    catch e
        e isa Union{LinearAlgebra.LAPACKException, LinearAlgebra.SingularException} || rethrow()
    end
    throw(OutOfInjectivityRadiusError())
end

function _extract_flag_stiefel(M::Flag, pX::AbstractMatrix, i::Int)
    range = (M.subspace_dimensions[i - 1] + 1):M.subspace_dimensions[i]
    return view(pX, :, range)
end

function check_point(M::Flag, p::AbstractMatrix)
    return check_point(get_embedding(M, typeof(p)), p)
end

@doc raw"""
    check_vector(M::Flag, p::AbstractMatrix, X::AbstractMatrix; kwargs... )

Check whether `X` is a tangent vector to point `p` on the [`Flag`](@ref) manifold `M`
``\operatorname{Flag}(n_1, n_2, ..., n_d; N)`` in the Stiefel representation,
i.e. that `X` is a matrix of the form
````math
X = \begin{bmatrix}
0                     & B_{1,2}               & ⋯ & B_{1,d} \\
-B_{1,2}^\mathrm{T}   & 0                     & ⋯ & B_{2,d} \\
\vdots                & \vdots                & ⋱ & \vdots  \\
-B_{1,d}^\mathrm{T}   & -B_{2,d}^\mathrm{T}   & ⋯ & 0       \\
-B_{1,d+1}^\mathrm{T} & -B_{2,d+1}^\mathrm{T} & ⋯ & -B_{d,d+1}^\mathrm{T}
\end{bmatrix}
````
where ``B_{i,j} ∈ ℝ^{(n_i - n_{i-1}) × (n_j - n_{j-1})}``, for  ``1 ≤ i < j ≤ d+1``.
"""
function check_vector(
        M::Flag{<:Any, dp1}, p::AbstractMatrix, X::AbstractMatrix;
        atol = sqrt(eps(eltype(X))),
    ) where {dp1}
    for i in 1:(dp1 - 1)
        p_i = _extract_flag_stiefel(M, p, i)
        X_i = _extract_flag_stiefel(M, X, i)

        pTX_norm = norm(p_i' * X_i)
        if pTX_norm > atol
            return DomainError(pTX_norm, "Orthogonality condition check failed at subspace $i.")
        end

        for j in i:(dp1 - 1)
            p_j = _extract_flag_stiefel(M, p, j)
            X_j = _extract_flag_stiefel(M, X, j)
            sum_norm = norm(p_i' * X_j + X_i' * p_j)
            if sum_norm > atol
                return DomainError(
                    sum_norm, "Tangent vector condition check failed at subspaces ($i, $j)"
                )
            end
        end
    end
    return nothing
end

@doc raw"""
    project(::Flag, p, X)

Project vector `X` in the Euclidean embedding to the tangent space at point `p` on
[`Flag`](@ref) manifold. The formula reads [YeWongLim:2021](@cite):

```math
Y_i = X_i - (p_i p_i^{\mathrm{T}}) X_i + \sum_{j \neq i} p_j X_j^{\mathrm{T}} p_i
```
for ``i`` from 1 to ``d`` where the resulting vector is ``Y = [Y_1, Y_2, …, Y_d]`` and
``X = [X_1, X_2, …, X_d]``, ``p = [p_1, p_2, …, p_d]`` are decompositions into basis vector
matrices for consecutive subspaces of the flag.
"""
project(::Flag, p, X)

function project!(
        M::Flag{<:Any, dp1}, Y::AbstractMatrix, p::AbstractMatrix, X::AbstractMatrix
    ) where {dp1}
    Xc = X .- p * (p' * X) ./ 2
    for i in 1:(dp1 - 1)
        Y_i = _extract_flag_stiefel(M, Y, i)
        p_i = _extract_flag_stiefel(M, p, i)
        Xc_i = _extract_flag_stiefel(M, Xc, i)

        Y_i .= Xc_i .- p_i * (p_i' * Xc_i)
        for j in 1:(dp1 - 1)
            i == j && continue
            p_j = _extract_flag_stiefel(M, p, j)
            Xc_j = _extract_flag_stiefel(M, Xc, j)
            Y_i .-= p_j * Xc_j' * p_i
        end
    end

    return Y
end
function project!(M::Flag, q::AbstractMatrix, p::AbstractMatrix)
    return project!(get_embedding(M, typeof(p)), q, p)
end

function Random.rand!(rng::AbstractRNG, M::Flag, pX::AbstractMatrix; vector_at = nothing)
    EM = get_embedding(M)
    if vector_at === nothing
        rand!(rng, EM, pX)
    else
        rand!(rng, EM, pX; vector_at = vector_at)
        project!(M, pX, vector_at, pX)
    end
    return pX
end

@doc raw"""
    retract(M::Flag, p, X, ::PolarRetraction)

Compute the SVD-based retraction [`PolarRetraction`](@extref `ManifoldsBase.PolarRetraction`) on the
[`Flag`](@ref) `M`. With $USV^\mathrm{H} = p + X$ the retraction reads
````math
\operatorname{retr}_p X = UV^\mathrm{H},
````

where $\cdot^{\mathrm{H}}$ denotes the complex conjugate transposed or Hermitian.
"""
retract(::Flag, ::Any, ::Any, ::PolarRetraction)

function ManifoldsBase.retract_polar!(M::Flag, q, p, X)
    return ManifoldsBase.retract_polar_fused!(M, q, p, X, one(eltype(p)))
end

function ManifoldsBase.retract_polar_fused!(::Flag, q, p, X, t::Number)
    s = svd(p .+ t .* X)
    return mul!(q, s.U, s.Vt)
end
