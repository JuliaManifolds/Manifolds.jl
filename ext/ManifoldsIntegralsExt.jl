module ManifoldsIntegralsExt

using Integrals: IntegralProblem, solve
using ManifoldsBase: AbstractManifold
using Manifolds
using Manifolds:
    ChartBoxPatch,
    _check_chart_patch_dimension,
    _partition_of_unity_weight
using SciMLBase: successful_retcode
import Manifolds: integrate

_chart_coordinates(a::Real) = [a]
_chart_coordinates(a::AbstractVector) = a

function integrate(
        M::AbstractManifold, f::F, method::PartitionOfUnityIntegral; kwargs...
    ) where {F}
    return sum(map(patch -> _integrate_patch(M, f, method, patch; kwargs...), method.patches))
end

function _integrate_patch(
        M::AbstractManifold, f::F, method::PartitionOfUnityIntegral, patch::ChartBoxPatch;
        kwargs...,
    ) where {F}
    _check_chart_patch_dimension(M, patch)
    A = method.atlas
    function integrand(a, _)
        c = _chart_coordinates(a)
        p = get_point(M, A, patch.i, c)
        χ = _partition_of_unity_weight(method.patches, patch, p)
        value = χ * exp(log_local_metric_density(M, A, patch.i, c)) * f(p)
        # the solver may evaluate the integrand outside of the support of the bump
        return iszero(χ) ? zero(value) : value
    end
    problem = IntegralProblem{false}(integrand, (patch.lower, patch.upper))
    solution = solve(problem, method.algorithm; kwargs...)
    successful_retcode(solution) || error(
        "Integration over the patch in chart $(patch.i) failed with return code $(solution.retcode).",
    )
    return solution.u
end

end
