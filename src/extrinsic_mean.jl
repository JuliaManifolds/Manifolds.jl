#
# Common parts of closed-form means for `ExtrinsicEstimation(EfficientEstimator())`.
#
# The generic method in `statistics.jl` averages embedded points and projects the result.
# Methods for specific manifolds are in their files. They cover three cases in which the generic one
# is not enough:
# * static arrays and numbers, where the mean can be computed without allocations,
# * quotient manifolds, where the representatives of points can not be averaged; instead, an
#   embedding that does not depend on the representative is used,
# * power and product manifolds, whose means are computed componentwise.
#

const ExtrinsicMean = ExtrinsicEstimation{EfficientEstimator}

function _check_number_of_weights(x, w)
    length(x) == length(w) || throw(
        DimensionMismatch(
            "The number of weights ($(length(w))) does not match the number of points for the mean ($(length(x))).",
        ),
    )
    return nothing
end

# Weighted arithmetic mean. It does not allocate for numbers and static arrays.
function _arithmetic_mean(x::AbstractVector, w::AbstractWeights)
    _check_number_of_weights(x, w)
    s = first(w) * first(x)
    for (p, wi) in Iterators.drop(zip(x, w), 1)
        s += wi * p
    end
    return s / sum(w)
end

# Mean of static arrays or numbers `x`, which are elements of a linear space and do not depend on
# a representative. The function `project` maps their arithmetic mean to the manifold.
function _projected_mean(project, x::AbstractVector{P}, w::AbstractWeights) where {P}
    return convert(P, project(_arithmetic_mean(x, w)))
end

function _no_extrinsic_mean(M::AbstractManifold)
    throw(
        ArgumentError(
            "The extrinsic mean is not implemented on $M, since points on it do not have unique " *
                "representatives. Use for example `GeodesicInterpolation()` instead.",
        ),
    )
end

# Weighted sum of the matrices `p * p'`, or `p * D * p'` for a diagonal matrix `D`
function _sum_projectors(x::AbstractVector, w::AbstractWeights, D...)
    _check_number_of_weights(x, w)
    return sum(((p, wi),) -> wi * *(p, D..., p'), zip(x, w))
end
