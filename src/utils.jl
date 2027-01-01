@doc raw"""
    usinc(θ::Real)

Unnormalized version of `sinc` function, i.e. ``\operatorname{usinc}(θ) = \frac{\sin(θ)}{θ}``.
This is equivalent to `sinc(θ/π)`.

Note that ForwardDiff.jl would return wrong answer at θ=0 if a simple equality was used.
"""
@inline usinc(θ::Real) = abs(θ) < eps(typeof(θ)) ? one(θ) : isinf(θ) ? zero(θ) : sin(θ) / θ

@doc raw"""
    usinc_from_cos(x::Real)

Unnormalized version of `sinc` function, i.e. ``\operatorname{usinc}(θ) = \frac{\sin(θ)}{θ}``,
computed from ``x = cos(θ)``.
"""
@inline function usinc_from_cos(x::Real)
    return if x >= 1
        one(x)
    elseif x <= -1
        zero(x)
    else
        sqrt(1 - x^2) / acos(x)
    end
end

@doc raw"""
    nzsign(z[, absz])

Compute a modified `sign(z)` that is always nonzero, i.e. where
````math
\operatorname{nzsign}(z) = \begin{cases}
    1 & \text{if } |z| < ε^2,\\
    \frac{z}{|z|} & \text{otherwise.}
\end{cases}
````
Here ``ε`` is `eps` of the floating point type of ``|z|``, and a given `absz` replaces ``|z|``.

Note that the condition `absz == 0` would be incorrectly handled by ForwardDiff.jl.
"""
@inline function nzsign(z, absz = abs(z))
    psignz = z / absz
    return ifelse(absz < eps(float(typeof(absz)))^2, one(psignz), psignz)
end

allocate(p::AbstractArray, s::Size{S}) where {S} = similar(p, S...)
allocate(p::StaticArray, s::Size{S}) where {S} = similar(p, maybesize(s))
allocate(p::AbstractArray, ::Type{T}, s::Size{S}) where {S, T} = similar(p, T, S...)
allocate(p::StaticArray, ::Type{T}, s::Size{S}) where {S, T} = similar(p, T, maybesize(s))

quat_promote(T::Type{<:Number}) = typeof(Quaternions.quat(zero(T)))

allocation_promotion_function(::AbstractManifold{ℍ}, f, args::Tuple) = quat_promote

"""
    eigen_safe(x)

Compute the eigendecomposition of `x`. If `x` is a `StaticMatrix`, it is
converted to a `Matrix` before the decomposition.
"""
@inline eigen_safe(x; kwargs...) = eigen(x; kwargs...)
@inline function eigen_safe(x::StaticMatrix; kwargs...)
    s = size(x)
    E = eigen!(Matrix(parent(x)); kwargs...)
    return Eigen(SizedVector{s[1]}(E.values), SizedMatrix{s...}(E.vectors))
end

"""
    _sylvc(A, B, C)

Solve the Sylvester equation ``AX + XB = C`` using `sylvc` from MatrixEquations.jl. That
function does not support static arrays, so they are converted to `Matrix` first.
"""
_sylvc(A, B, C) = sylvc(_to_dense(A), _to_dense(B), _to_dense(C))

_to_dense(A) = A
_to_dense(A::StaticMatrix) = Matrix(A)

"""
    _leading_eigenvectors(A::AbstractMatrix, k::Int)

Return the matrix of eigenvectors for the `k` largest eigenvalues of a Hermitian matrix `A`, in
decreasing order, and the vector of these eigenvalues. For quaternionic matrices only `k == 1`
is supported.
"""
function _leading_eigenvectors(A::AbstractMatrix{<:LinearAlgebra.BlasFloat}, k::Int)
    n = size(A, 1)
    # eigenvalues are sorted in increasing order
    F = eigen(Hermitian(Matrix(A)), (n - k + 1):n)
    return reverse(F.vectors; dims = 2), reverse(F.values)
end
# Selection of eigenvalues is available only in LAPACK, and not for example in GenericLinearAlgebra.jl.
function _leading_eigenvectors(A::AbstractMatrix{<:Union{Real, Complex}}, k::Int)
    n = size(A, 1)
    F = eigen(Hermitian(Matrix(A)))
    return F.vectors[:, n:-1:(n - k + 1)], F.values[n:-1:(n - k + 1)]
end
# With q = z₁ + z₂j, a quaternionic matrix is represented by the complex matrix [z₁ z₂; -z̄₂ z̄₁]
# and a quaternionic vector by the first column of such a matrix.
function _leading_eigenvectors(A::AbstractMatrix{<:Quaternions.Quaternion}, k::Int)
    k == 1 || throw(
        ArgumentError("Only one eigenvector of a quaternionic matrix can be computed, but k = $k."),
    )
    n = size(A, 1)
    z₁ = map(a -> complex(a.s, a.v1), Matrix(A))
    z₂ = map(a -> complex(a.v2, a.v3), Matrix(A))
    vectors, values = _leading_eigenvectors([z₁ z₂; -conj.(z₂) conj.(z₁)], 1)
    q = map(vectors[1:n, :], vectors[(n + 1):end, :]) do a, b
        # a - b̄j
        return Quaternions.Quaternion(real(a), imag(a), -real(b), imag(b))
    end
    return q, values
end

"""
    log_safe(x)

Compute the matrix logarithm of `x`. If `x` is a `StaticMatrix`, it is
converted to a `Matrix` before computing the log.
"""
@inline log_safe(x) = log(x)
@inline function log_safe(x::StaticMatrix)
    s = Size(x)
    return SizedMatrix{s[1], s[2]}(log(Matrix(parent(x))))
end

# NOTE: workaround until https://github.com/JuliaLang/julia/pull/39973 or similar is merged
"""
    log_safe!(y, x)

Compute the matrix logarithm of `x`. If the eltype of `y` is real, then the imaginary part
of `x` is ignored, and a `DomainError` is raised if `real(x)` has no real logarithm.
"""
function log_safe!(Y, A)
    if eltype(Y) <: Real
        if ishermitian(A)
            eigenF = eigen(Symmetric(real(A)))
            i = findfirst(≤(0), eigenF.values)
            if i !== nothing
                throw(
                    DomainError(
                        eigenF.values[i],
                        "All eigenvalues must be positive to compute a real logarithm.",
                    ),
                )
            end
            mul!(Y, eigenF.vectors .* log.(eigenF.values'), eigenF.vectors')
        elseif istriu(A)
            i = findfirst(≤(0), @view(A[diagind(A)]))
            if i !== nothing
                throw(
                    DomainError(
                        A[i, i], "All eigenvalues must be positive to compute a real logarithm."
                    ),
                )
            end
            copyto!(Y, real(log(UpperTriangular(A))))
        else
            schurF = schur(convert(Matrix, real(A)))
            i = findfirst(x -> isreal(x) && real(x) ≤ 0, schurF.values)
            if i !== nothing
                throw(
                    DomainError(
                        schurF.values[i],
                        "All eigenvalues must be positive to compute a real logarithm.",
                    ),
                )
            end
            if istriu(schurF.T)
                mul!(Y, schurF.Z, real(log(UpperTriangular(schurF.T))) * schurF.Z')
            else
                schurS = schur(complex(schurF.T))
                Y .= real.(schurS.Z * log(UpperTriangular(schurS.T)) * schurS.Z')
                mul!(Y, schurF.Z * Y, schurF.Z')
            end
        end
    else
        copyto!(Y, log_safe(A))
    end
    return Y
end

"""
    mul!_safe(Y, A, B) -> Y

Call `mul!` safely, that is, `A` and/or `B` are permitted to alias with `Y`.
"""
mul!_safe(Y, A, B) = (Y === A || Y === B) ? copyto!(Y, A * B) : mul!(Y, A, B)

@doc raw"""
    realify(X::AbstractMatrix{T𝔽}, 𝔽::AbstractNumbers) -> Y::AbstractMatrix{<:Real}

Given a matrix ``X ∈ 𝔽^{n×n}``, compute ``Y ∈ ℝ^{m×m}``, where ``m = n \operatorname{dim}_𝔽``,
and ``\operatorname{dim}_𝔽`` is the [`real_dimension`](@extref `ManifoldsBase.real_dimension-Tuple{ManifoldsBase.AbstractNumbers}`) of the number field ``𝔽``, using
the map ``ϕ \colon X ↦ Y``, that preserves the matrix product, so that for all
``C,D ∈ 𝔽^{n×n}``,
````math
ϕ(C) ϕ(D) = ϕ(CD).
````
See [`realify!`](@ref) for an in-place version, and [`unrealify!`](@ref) to compute the
inverse of ``ϕ``.
"""
function realify(X, 𝔽)
    n = LinearAlgebra.checksquare(X)
    nℝ = real_dimension(𝔽) * n
    Y = allocate(X, real(eltype(X)), nℝ, nℝ)
    return realify!(Y, X, 𝔽, n)
end
realify(X, ::typeof(ℝ)) = X

"""
    realify!(Y::AbstractMatrix{<:Real}, X::AbstractMatrix{T𝔽}, 𝔽::AbstractNumbers)

In-place version of [`realify`](@ref).
"""
realify!(Y, X, 𝔽)

@doc raw"""
    realify!(Y::AbstractMatrix{<:Real}, X::AbstractMatrix{<:Complex}, ::typeof(ℂ))

Given a complex matrix ``X = A + iB ∈ ℂ^{n×n}``, compute its realified matrix
``Y ∈ ℝ^{2n×2n}``, written
where
````math
Y = \begin{pmatrix}A & -B \\ B & A \end{pmatrix}.
````
"""
function realify!(Y, X, ::typeof(ℂ), n = LinearAlgebra.checksquare(X))
    for i in 1:n, j in 1:n
        Xr, Xi = reim(X[i, j])
        Y[i, j] = Y[n + i, n + j] = Xr
        Y[n + i, j] = Xi
        Y[i, n + j] = -Xi
    end
    return Y
end

@doc raw"""
    unrealify!(X::AbstractMatrix{T𝔽}, Y::AbstractMatrix{<:Real}, 𝔽::AbstractNumbers[, n])

Given a real matrix ``Y ∈ ℝ^{m×m}``, where ``m = n \operatorname{dim}_𝔽``, and
``\operatorname{dim}_𝔽`` is the [`real_dimension`](@extref `ManifoldsBase.real_dimension-Tuple{ManifoldsBase.AbstractNumbers}`) of the number field ``𝔽``, compute
in-place its equivalent matrix ``X ∈ 𝔽^{n×n}``. Note that this function does not check that
``Y`` has a valid structure to be un-realified.

See [`realify!`](@ref) for the inverse of this function.
"""
unrealify!(X, Y, 𝔽)

function unrealify!(X, Y, ::typeof(ℂ), n = LinearAlgebra.checksquare(X))
    for i in 1:n, j in 1:n
        X[i, j] = complex((Y[i, j] + Y[n + i, n + j]) / 2, (Y[n + i, j] - Y[i, n + j]) / 2)
    end
    return X
end
unrealify!(Y, X, ::typeof(ℝ), args...) = copyto!(Y, X)

@generated maybesize(s::Size{S}) where {S} = prod(S) > 100 ? S : :(s)

@doc raw"""
    symmetrize!(Y, X)

Given a square matrix `X` compute `1/2 .* (X' + X)` in place of `Y`.
"""
function symmetrize!(Y, X)
    Y .= (X' .+ X) ./ 2
    return Y
end

@doc raw"""
    symmetrize(X)

Given a square matrix `X` compute `1/2 .* (X' + X)`.
"""
function symmetrize(X)
    return (X' .+ X) ./ 2
end

@doc raw"""
    vec2skew!(X, v)
    vec2skew(v, k)

Create a skew symmetric matrix `X` of size ``k×k`` from a vector `v` (in place of `X`),
for example for `v=[1,2,3]` and `k=3` this
yields
````julia
[  0  1  2;
  -1  0  3;
  -2 -3  0
]
````
"""
function vec2skew!(X, v)
    k = size(X)[1]
    size(X)[2] != k && error("X is of wrong size, expected ($k,$k) got $(size(X)).")
    n = div(k * (k - 1), 2)
    length(v) < n && error("The vector $(v) is too short, expected $(n) got $(length(v)).")
    m = 0
    X .= [i < j ? (m += 1; v[m]) : zero(eltype(v)) for i in 1:k, j in 1:k]
    X .= X - X'
    return X
end
function vec2skew(v, k)
    X = similar(v, k, k)
    vec2skew!(X, v)
    return X
end

@doc raw"""
    isnormal(x; kwargs...) -> Bool

Check if the matrix or number `x` is normal, that is, if it commutes with its adjoint:
````math
x x^\mathrm{H} = x^\mathrm{H} x.
````
By default, this is an equality check. Provide `kwargs` for `isapprox` to perform an
approximate check.
"""
function isnormal(x; kwargs...)
    (isdiag(x) || ishermitian(x)) && return true
    isempty(kwargs) && return x * x' == x' * x
    return isapprox(x * x', x' * x; kwargs...)
end
isnormal(::LinearAlgebra.RealHermSymComplexHerm; kwargs...) = true

"""
    _eps_safe(T::Type, F::Type)

Return the machine epsilon of numbers of type `T` in computations performed in the floating point
type `F`. Numbers of exact types, such as integers, are converted to `F`, so the result is `eps(F)`.
"""
_eps_safe(::Type{<:Integer}, ::Type{F}) where {F} = eps(F)
_eps_safe(::Type{<:Rational}, ::Type{F}) where {F} = eps(F)
_eps_safe(::Type{T}, ::Type) where {T <: Real} = eps(T)
_eps_safe(::Type{T}, ::Type{F}) where {T <: Number, F} = _eps_safe(real(T), F)

"""
    max_eps(xs...)

Return the largest machine epsilon of real floating point numbers that represent `xs`, which
can be arbitrary points or tangent vectors on any manifold. Integers and rationals are treated
as the floating point type of the other elements of `xs`, or as `Float64` if there are none.
"""
function max_eps(xs...)
    Ts = map(number_eltype, xs)
    F = float(promote_type(map(real, Ts)...))
    return maximum(T -> _eps_safe(T, F), Ts)
end

"""
    sectional_curvature_matrix(M::AbstractManifold, p, B::AbstractBasis)

Compute the matrix of sectional curvatures of manifold `M` at point `p`.
Entry `(i, j)` corresponds to sectional curvature of the surface spanned by vectors
`i`  and `j` from basis `B`.
"""
function sectional_curvature_matrix(M::AbstractManifold, p, B::AbstractBasis)
    V = get_vectors(M, p, get_basis(M, p, B))
    N = length(V)
    result = zeros(real(float(number_eltype(p))), N, N)
    for (i, e_i) in enumerate(V)
        for (j, e_j) in enumerate(V)
            if i < j
                result[i, j] = sectional_curvature(M, p, e_i, e_j)
                result[j, i] = result[i, j]
            end
        end
    end
    return result
end

@doc raw"""
    estimated_sectional_curvature(M::AbstractManifold, p, X, Y; r::Real=1e-3, N::Int=10000)

Approximate sectional curvature of manifold `M` in the plane spanned by vectors `X` and `Y`
from tangent space at `p` using a circle on `M` of radius `r` divided into `N` segments.

The approximation is derived from the [Bertrand–Diguet–Puiseux theorem](https://en.wikipedia.org/wiki/Bertrand%E2%80%93Diguet%E2%80%93Puiseux_theorem)
which states that
````math
\kappa_p(X, Y) = \lim_{r \to 0^+} 3\frac{2\pi r-C(r)}{\pi r^3},
````
where ``C(r)`` is the circumference of the circle of radius ``r`` around `p` in submanifold
of `M` spanned by `X` and `Y`. The circumference calculation method has a tendency to
return curvature values larger than the exact ones.
`X` and `Y` are orthonormalized internally, so the estimate depends only on the plane they span.
"""
function estimated_sectional_curvature(
        M::AbstractManifold, p, X, Y;
        r::Real = 1.0e-3, N::Int = 10000,
    )
    Xn = X ./ norm(M, p, X)
    Yo = Y .- real(inner(M, p, Xn, Y)) .* Xn
    Yn = Yo ./ norm(M, p, Yo)
    circumference = 0.0
    p_i = allocate(p)
    p_ip1 = allocate(p)
    for i in 1:N
        θ_i = 2π * (i - 1) / N
        θ_ip1 = 2π * (i) / N
        exp!(M, p_i, p, r .* (sin(θ_i) .* Xn .+ cos(θ_i) .* Yn))
        exp!(M, p_ip1, p, r .* (sin(θ_ip1) .* Xn .+ cos(θ_ip1) .* Yn))

        circumference += distance(M, p_i, p_ip1)
    end
    return 3 * (2π * r - circumference) / (π * r^3)
end

"""
    estimated_sectional_curvature_matrix(M::AbstractManifold, p, B::AbstractBasis; r::Real=1e-3, N::Int=10000)

Estimate the matrix of sectional curvatures of manifold `M` at point `p` using
`estimated_sectional_curvature`. Entry `(i, j)` corresponds to sectional curvature of the
surface spanned by vectors `i`  and `j` from basis `B`.
"""
function estimated_sectional_curvature_matrix(
        M::AbstractManifold, p, B::AbstractBasis;
        r::Real = 1.0e-3, N::Int = 10000, N_pts::Union{Missing, Int} = missing,
    )
    if !ismissing(N_pts)
        @warn "The keyword `N_pts` of `estimated_sectional_curvature_matrix` is deprecated. Consider using `N` instead" maxlog = 1
        N = N_pts
    end
    V = get_vectors(M, p, get_basis(M, p, B))
    n = length(V)
    result = zeros(real(float(number_eltype(p))), n, n)
    for (i, e_i) in enumerate(V)
        for (j, e_j) in enumerate(V)
            if i < j
                result[i, j] = estimated_sectional_curvature(M, p, e_i, e_j; r = r, N = N)
                result[j, i] = result[i, j]
            end
        end
    end
    return result
end

function _ensure_nonzero_rng_determinant!(
        rng, M::AbstractManifold, pX;
        atol::Real = sqrt(eps(real(eltype(pX)))), kwargs...,
    )
    while abs(det(pX)) < atol
        rand!(rng, M, pX; kwargs...)
    end
    return pX
end
