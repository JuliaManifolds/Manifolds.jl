# Integration


This part of documentation covers integration of scalar functions defined on manifolds $f \colon \mathcal{M} \to ℝ$:

``` math
\int_{\mathcal M} f(p) \mathrm{d}p
```

The basic concepts are derived from geometric measure theory.
In principle, there are many ways in which a manifold can be equipped with a measure that can be later used to define an integral.
One of the most popular ways is based on pushing the Lebesgue measure on a tangent space through the exponential map.
Any other suitable atlas could be used, not just the one defined by normal coordinates, though each one requires different volume density corrections due to the Jacobian determinant of the pushforward.
`Manifolds.jl` provides the function [`volume_density`](@ref) that calculates that quantity, denoted $\theta_p(X)$.
See for example [LeBrigantPuechmorel:2019](@cite), Definition 11, for a precise description using Jacobi fields.

While many sources define volume density as a function of two points, `Manifolds.jl` decided to use the more general point-tangent vector formulation. The two-points variant can be implemented as

``` julia
using Manifolds
volume_density_two_points(M::AbstractManifold, p, q) = volume_density(M, p, log(M, p, q))
```

    volume_density_two_points (generic function with 1 method)

The simplest way of integrating a function on a compact manifold is through a [Monte Carlo integrator](https://en.wikipedia.org/wiki/Monte_Carlo_integration).
A simple variant can be implemented as follows (assuming uniform distribution of `rand`):

``` julia
using LinearAlgebra, Distributions, SpecialFunctions, Random
function simple_mc_integrate(M::AbstractManifold, f; N::Int = 1000, rng = Random.default_rng())
    V = manifold_volume(M)
    total = 0.0
    q = rand(rng, M)
    for i in 1:N
        total += f(M, q)
        rand!(rng, M, q)
    end
    return V * total / N
end
```

    simple_mc_integrate (generic function with 1 method)

We used the function [`manifold_volume`](@ref) to get the volume of the set over which the integration is performed, as described in the linked Wikipedia article.

## Partition-of-unity quadrature

One way to compute a quadrature is through charts from an atlas that cover (possibly multiple ones with an overlap) the entire manifold.
This way we can either design quadratures with fixed points, or utilize adaptive Euclidean quadratures.

Let $\varphi_i: U_i \to \mathbb R^d$ be charts on a $d$-dimensional compact Riemannian manifold. In each chart choose a bounded coordinate box $B_i$ whose image under $\varphi_i^{-1}$ lies within the chart. Choose nonnegative bumps $b_i$ supported in those images, with $\sum_j b_j(p)>0$ everywhere on the manifold. Then $\chi_i(p)=b_i(p)/\sum_j b_j(p)$ form a partition of unity. We also define a patch as an object of type [`ChartBoxPatch`](@ref) that combines a chart, a bump function and rectangular bounds on each chart parameter. The normalizing sum counts each point once in the integral, even when several patches overlap.

``` math
\int_{\mathcal M} f\,\mathrm dV
= \sum_i \int_{B_i} f(\varphi_i^{-1}(a))\,
\chi_i(\varphi_i^{-1}(a))\,\sqrt{\det g_i(a)}\,\mathrm da.
```

Here $g_i$ is the matrix of the metric in chart $i$, and [`log_local_metric_density`](@ref) computes the logarithm of its volume factor. Applying a Euclidean rule with nodes $a_{ik}$ and weights $v_{ik}$ yields manifold nodes $p_{ik}=\varphi_i^{-1}(a_{ik})$ with weights $v_{ik}\chi_i(p_{ik})\sqrt{\det g_i(a_{ik})}$. [`partition_of_unity_quadrature`](@ref) collects these points and weights into a [`ManifoldQuadrature`](@ref), which can be reused in repeated calls to [`integrate`](@ref).

This example uses tensor products of the $n$-node Gauss–Legendre rule on $[-L,L]$, with nodes and weights on $[-1,1]$ computed by [FastGaussQuadrature.jl](https://juliaapproximation.github.io/FastGaussQuadrature.jl/stable/), and a smooth cutoff $\eta(s)=e^{-1/s}$ for $s>0$ with $\eta(s)=0$ for $s\le 0$. The bump callbacks can be evaluated directly on the manifold, including at the poles of the stereographic charts.

``` julia
using FastGaussQuadrature: gausslegendre

smooth_cutoff(s) = s > 0 ? exp(-inv(s)) : zero(s)
north_sphere_bump(p) = smooth_cutoff(0.5 + p[1])
south_sphere_bump(p) = smooth_cutoff(0.5 - p[1])

function gauss_box_patch(index, L, d, n, bump)
    x, w = gausslegendre(n)
    parameters = vec([collect(a) for a in Iterators.product(ntuple(_ -> L .* x, d)...)])
    weights = vec([prod(v) for v in Iterators.product(ntuple(_ -> L .* w, d)...)])
    return ChartQuadraturePatch(index, bump, parameters, weights)
end

function sphere_quadrature(M, n)
    d = manifold_dimension(M)
    north = gauss_box_patch(:north, sqrt(3), d, n, north_sphere_bump)
    south = gauss_box_patch(:south, sqrt(3), d, n, south_sphere_bump)
    return partition_of_unity_quadrature(M, StereographicAtlas(), (north, south))
end

sphere = Sphere(2)
sphere_rule = sphere_quadrature(sphere, 64)
int_1 = integrate(sphere, _ -> 1, sphere_rule)
println("Integral of _ -> 1: ", int_1)
int_2 = integrate(sphere, p -> p[1]^2, sphere_rule)
println("Integral of p -> p[1]^2", int_2)
```

    Integral of _ -> 1: 12.566374666380044
    Integral of p -> p[1]^24.188789403114738

In `StereographicAtlas`, a point $p=(p_1, p_2, \dots, p_{d+1})$ with parameters $a$ in the north chart has $p_1=(1-\|a\|^2)/(1+\|a\|^2)$, with the opposite sign in the south chart. The bump $\eta(1/2\pm p_1)$ of a chart is positive precisely where $(1-\|a\|^2)/(1+\|a\|^2)>-1/2$ in its own parameters, that is, where $\|a\|^2<3$. Hence the box $[-\sqrt{3},\sqrt{3}]^d$ contains its support. The two positive regions cover the sphere and overlap across the region where $|p_1|<1/2$. The volume density in either chart is $(2/(1+\|a\|^2))^d$. For $S^2$ the two integrals above have exact values $4\pi$ and $4\pi/3$.

### Adaptive integration in the charts

Instead of fixing the nodes in advance, [`PartitionOfUnityIntegral`](@ref) solves the integral over each box in a chart with an algorithm from Integrals.jl. Its [`ChartBoxPatch`](@ref)es supply the corners of the same two-dimensional boxes, and `HCubatureJL()` chooses the nodes by subdividing each box. `QuadGKJL()` is an option for a one-dimensional chart with scalar corners. [Integrals.jl numerical integration tutorial](https://docs.sciml.ai/Integrals/dev/tutorials/numerical_integrals/)

``` julia
using Integrals: HCubatureJL

lower, upper = fill(-sqrt(3), 2), fill(sqrt(3), 2)
north = ChartBoxPatch(:north, north_sphere_bump, lower, upper)
south = ChartBoxPatch(:south, south_sphere_bump, lower, upper)
sphere_integral = PartitionOfUnityIntegral(StereographicAtlas(), (north, south), HCubatureJL())

adaptive_volume = integrate(sphere, _ -> 1, sphere_integral; abstol = 1.0e-7, reltol = 1.0e-8)
adaptive_moment = integrate(sphere, p -> p[1]^2, sphere_integral; abstol = 1.0e-7, reltol = 1.0e-8)
adaptive_volume, adaptive_moment
```

    (12.566370613943802, 4.188790204461271)

The solver receives its tolerances separately for each patch. For integrands with cancellation across patches, choose an absolute tolerance per patch based on the desired absolute accuracy of the sum.

### Integrating a gradient-enhanced surrogate

If the gradient of the integrand is available, we can fit a surrogate to function values and gradients at a few points and integrate the surrogate instead of the integrand. Gradient-enhanced Kriging ([GEK](https://docs.sciml.ai/Surrogates/stable/gek/)) from [Surrogates.jl](https://docs.sciml.ai/Surrogates/stable/) fits functions on boxes in $\mathbb R^d$. We therefore fit one surrogate $s_i \colon B_i \to \mathbb{R}$ to the pullback $f\circ\varphi_i^{-1}$ on each box $B_i$ and combine them with the partition of unity $\chi_i$:

``` math
f(p) \approx \tilde f(p) = \sum_i \chi_i(p)\, s_i(\varphi_i(p)).
```

The integral of $\tilde f$ can be calculated using the partition-of-unity formula with $s_i$ in place of $f\circ\varphi_i^{-1}$. Evaluating $\tilde f$ does not evaluate $f$, so we can integrate it with a fine chart rule at a potentially lower cost.

GEK needs the partial derivatives of the pullback $h_i=f\circ\varphi_i^{-1}\colon B_i\to\mathbb R$. Let $p=\varphi_i^{-1}(a)$. The differential of the inverse chart maps the $k$th standard basis vector $e_k\in\mathbb R^d$ to the tangent vector $E_k(p)=\mathrm d(\varphi_i^{-1})_a[e_k]\in T_p\mathcal M$. By the chain rule and the definition of the Riemannian gradient,

``` math
\frac{\partial h_i}{\partial a_k}(a)
= \left.\frac{\mathrm d}{\mathrm dt} f\bigl(\varphi_i^{-1}(a+t e_k)\bigr)\right|_{t=0}
= \mathrm df_p[E_k(p)]
= \langle \operatorname{grad}_{\mathcal M} f(p), E_k(p)\rangle_p.
```

Write $X=\operatorname{grad}_{\mathcal M} f(p)=\sum_{j=1}^d c_j E_j(p)$. Since $[g_i(a)]_{kj}=\langle E_k(p),E_j(p)\rangle_p$, the Euclidean gradient of the pullback in $\mathbb R^d$ is

``` math
\nabla h_i(a) = g_i(a)\,c,
```

where $c = [c_j]_{j=1}^d$.
This is why `chart_gek` multiplies the coefficients $c$ returned by `get_coordinates` by the matrix returned by `local_metric`.

In the sphere example, $f$ is the restriction of $F:\mathbb R^3\to\mathbb R$, $F(x)=x_1^2$, to $S^2$. The function `euclidean_gradient` returns the ambient Euclidean gradient $\nabla F(p)=(2p_1,0,0)^\mathsf{T}$, which need not be tangent to the sphere. With the induced metric, [`riemannian_gradient`](@extref `ManifoldDiff.riemannian_gradient-Tuple{AbstractManifold, Any, Any}`) projects this vector onto $T_p S^2$ to obtain

``` math
\operatorname{grad}_{S^2} f(p)
= \nabla F(p) - \langle \nabla F(p),p\rangle_{\mathbb R^3}\,p
= (2p_1,0,0)^\mathsf{T} - 2p_1^2 p.
```

The removed component is orthogonal to every $E_k(p)$, so $\langle\nabla F(p),E_k(p)\rangle_{\mathbb R^3}$ gives the same chart derivative.

The implementation consists of the following steps. The functions take the manifold, the atlas and the patches as arguments, so only the last block is specific to the sphere.

**Sampling.** Each chart draws [Sobol points](https://en.wikipedia.org/wiki/Sobol_sequence) in its box and keeps those where its bump is positive, since the surrogate contributes to the integral only there. Only these points are evaluated. The argument `n` is thus the number of points before filtering, and the fraction that is kept typically decreases with the dimension of the manifold, so a tight box saves samples. `sample` returns tuples (or numbers for $d=1$), which `collect` converts to the arrays expected by `get_point`. On a one-dimensional manifold, the corners of the patches should be one-element vectors and not numbers.

``` julia
using Surrogates: GEK, SobolSample, sample

function chart_samples(M::AbstractManifold, A::AbstractAtlas, patch::ChartBoxPatch, n)
    point_parameters = sample(n, patch.lower, patch.upper, SobolSample())
    return filter(a -> patch.bump(get_point(M, A, patch.i, collect(a))) > 0, point_parameters)
end
```

**Comparing correlation scales.** This function scores a fitted surrogate, and a higher value is better. It replicates the concentrated log-likelihood described in [Kriging docstring](https://docs.sciml.ai/Surrogates/stable/surrogate/#Surrogates.Kriging)

``` julia
function gek_log_likelihood(s)
    s.sigma > 0 || return -Inf
    return -length(s.y) / 2 * log(s.sigma) - logdet(s.R_fact) / 2
end
```

**Fitting a surrogate in one chart.** the integrand and its gradient are evaluated in a loop over the sampled parameters. The range of `scales` depends on the units of the chart parametrization. For other boxes, the range may need to be scaled differently. The parameter `theta` could also be omitted to let `GEK` fit one scale per coordinate, however that is more computationally expensive.

``` julia
function chart_gek(
        M::AbstractManifold, A::AbstractAtlas, patch::ChartBoxPatch, point_parameters::AbstractVector{<:NTuple}, f, euclidean_gradient;
        scales = exp10.(range(-1, 2.5; length = 36))
    )
    B = induced_basis(M, A, patch.i)
    values, gradients = Float64[], Float64[]
    for a in point_parameters
        a_vec = collect(a) # change Tuple to `AbstractVector`
        p = get_point(M, A, patch.i, a_vec)
        X = riemannian_gradient(M, p, euclidean_gradient(p))
        push!(values, f(p))
        append!(gradients, local_metric(M, A, patch.i, a_vec) * get_coordinates(M, p, X, B))
    end
    y = vcat(values, gradients) # values first, then the partial derivatives grouped by point
    fits = (GEK(point_parameters, y, patch.lower, patch.upper; theta = fill(θ, length(patch.lower))) for θ in scales)
    return argmax(gek_log_likelihood, fits)
end
```

**Blending the charts.** The result of `chart_gek` is an ordinary function of a point on the manifold, which can be passed to any integration method from this tutorial. The bumps do not have to sum to one because the function normalizes them, but at least one of them has to be positive at every point. The `iszero` check is necessary because a chart may be undefined where its bump vanishes. For example, the parameters of the pole $(-1,0,0)$ in the north chart are `NaN`.

``` julia
function blend_surrogates(M::AbstractManifold, A::AbstractAtlas, patches, surrogates)
    return function (p)
        bumps = map(patch -> patch.bump(p), patches)
        value = sum(zip(patches, surrogates, bumps)) do (patch, s, b)
            return iszero(b) ? zero(b) : b * s(get_parameters(M, A, patch.i, p))
        end
        return value / sum(bumps)
    end
end
```

**Running the example.** Finally, we bring together all discussed parts to actually approximate the integral.

``` julia
sphere_patches = (north, south)
fine_rule = sphere_quadrature(sphere, 160)
samples = map(patch -> chart_samples(sphere, StereographicAtlas(), patch, 128), sphere_patches)
surrogates = map(sphere_patches, samples) do patch, a
    return chart_gek(sphere, StereographicAtlas(), patch, a, p -> p[1]^2, p -> [2p[1], 0, 0])
end
surrogate = blend_surrogates(sphere, StereographicAtlas(), sphere_patches, surrogates)
println("Total number of samples: ", sum(length, samples))
println("Difference between the GEK approximation and the exact value: ", integrate(sphere, surrogate, fine_rule) - 4π / 3)
```

    Total number of samples: 200
    Difference between the GEK approximation and the exact value: -1.1171992566616495e-6

Here 200 evaluations of $p_1^2$ and its gradient give the integral $4\pi/3$ with an error of about $10^{-6}$. Each surrogate uses the Gaussian correlation $\exp(-\theta\lVert a-a'\rVert^2)$ with one scale $\theta$ for all parameters, because stereographic charts are conformal. Among the scales on a logarithmic grid, `chart_gek` picks the one with the largest likelihood of the observations. Every candidate requires a factorization of a dense matrix with $N(d+1)$ rows for $N$ points in the chart, so the grid has only 36 points. Without a given `theta`, `GEK` would instead search for one scale per coordinate from several random starting points. That search takes thousands of factorizations, and for the sphere it ends at nearly equal scales.

### Convergence on the sphere

A [spherical $t$-design](https://en.wikipedia.org/wiki/Spherical_design) uses equal weights $4\pi/N$ and integrates all restrictions of polynomials in three variables of degree at most $t$ exactly on $S^2$. The experiment below uses published antipodal designs with $N\simeq t^2/2$. Following the comparison across smoothness classes in [AnChen:2016](@cite), we use a smooth peak and a function with a cusp at a point. Both have known integrals since $z=u^\mathsf{T}p$ has surface measure $2\pi\,\mathrm dz$ for a unit vector $u$. Beentjes also compares chart-based product quadrature with sphere-specific rules. See [Beentjes, *Quadrature on a Spherical Surface*](https://cbeentjes.github.io/files/Ramblings/QuadratureSphere.pdf) and [Womersley’s antipodal spherical designs](https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/ss.html).

We plot absolute error against the number of integrand evaluations. Each Monte Carlo point is the root-mean-square error over 64 seeded repetitions with the same per-repetition budget as the corresponding $t$-design. For uniform independent samples and finite integrand variance, the Monte Carlo root-mean-square error is $\operatorname{vol}(\mathcal M)\sqrt{\operatorname{Var}(f)/N}$. The partition-of-unity budget counts only nodes with nonzero weight, since [`partition_of_unity_quadrature`](@ref) drops the others. The GEK budget counts the Sobol points kept in both charts, and each of its evaluations also returns the gradient. The comparison measures convergence per evaluation and excludes rule construction and surrogate fitting.

We first define the two integrands, $f_1(p)=e^{8(u^\mathsf{T}p-1)}$ and $f_2(p)=\sqrt{1-u^\mathsf{T}p}$. The first one is a smooth peak at $u$. The second one equals $\|p-u\|/\sqrt 2$, so it is continuous but not differentiable at $u$. We choose $u$ away from the coordinate axes so that it is not aligned with the centers of the charts. The ambient Euclidean gradients are needed only by the GEK surrogate. Substituting $z=u^\mathsf{T}p$ gives the exact values

``` math
2\pi\int_{-1}^1 e^{8(z-1)}\,\mathrm dz = \frac{\pi}{4}\bigl(1-e^{-16}\bigr),
\qquad
2\pi\int_{-1}^1 \sqrt{1-z}\,\mathrm dz = \frac{8\sqrt 2\,\pi}{3}.
```

``` julia
using Downloads, Printf, Statistics
import CairoMakie as Makie

u = normalize([1.0, 2.0, 3.0])
functions = (p -> exp(8 * (dot(u, p) - 1)), p -> sqrt(max(0, 1 - dot(u, p))))
euclidean_gradients = (p -> 8 * exp(8 * (dot(u, p) - 1)) * u, p -> -u / (2 * sqrt(max(0, 1 - dot(u, p)))))
exact = (π / 4 * (1 - exp(-16)), 8sqrt(2) * π / 3)
```

Each of the following four blocks tests one method and stores a collection of pairs. The first element of a pair is the number of integrand evaluations, and the second one is a tuple with the errors for $f_1$ and $f_2$.

**Partition of unity.** We reuse `sphere_quadrature` from the beginning of this section and increase the number $n$ of Gauss–Legendre nodes per coordinate. The two charts have $2n^2$ nodes in total, of which `Q.points` contains those with nonzero weight. The same rule is applied to both integrands.

``` julia
chart_errors = map((4, 6, 8, 10, 14, 18, 24, 32, 40, 52, 64)) do n
    Q = sphere_quadrature(sphere, n)
    return (length(Q.points), abs.(map(f -> integrate(sphere, f, Q), functions) .- exact))
end
```

**Spherical $t$-designs.** The function `spherical_design` downloads the design with $N$ points and degree $t$, unless the file is already in the given directory. Each line of the file contains the three coordinates of one point, and the assertion checks that there are $N$ points of unit norm. Since the points already lie on the sphere, no charts are needed, and we can construct a [`ManifoldQuadrature`](@ref) directly from the points and the equal weights $4\pi/N$. The pairs $(t,N)$ in `design_sizes` are taken from the published list.

``` julia
function spherical_design(t, N, directory)
    file = @sprintf("ss%03d.%05d", t, N)
    path = joinpath(directory, file)
    if !isfile(path)
        base = "https://web.maths.unsw.edu.au/~rsw/Sphere/Points/SS/SS31-Mar-2016/"
        Downloads.download(base * file, path; timeout = 30)
    end
    points = [parse.(Float64, split(line)) for line in eachline(path)]
    @assert length(points) == N && all(p -> length(p) == 3 && norm(p) ≈ 1, points)
    return points
end

design_sizes = ((5, 12), (7, 32), (9, 48), (13, 94), (17, 156), (23, 278), (31, 498), (41, 864), (55, 1542), (73, 2704))

# Set SPHERICAL_DESIGN_DIR to an existing directory of downloaded files to reuse them.
design_errors = mktempdir() do directory
    data = get(ENV, "SPHERICAL_DESIGN_DIR", directory)
    map(design_sizes) do (t, N)
        Q = ManifoldQuadrature(spherical_design(t, N, data), fill(4π / N, N))
        return (N, abs.(map(f -> integrate(sphere, f, Q), functions) .- exact))
    end
end
```

**Monte Carlo.** For each design size $N$, we call `simple_mc_integrate` 64 times with $N$ random points and compute the root-mean-square of the 64 errors. A single run would give a noisy curve, because its error can be small by chance. The seed of the random number generator is fixed to make the result reproducible.

``` julia
rng = MersenneTwister(6439)
mc_errors = map(design_sizes) do (_, N)
    rms = map(functions, exact) do f, value
        estimates = [simple_mc_integrate(sphere, (_, p) -> f(p); N, rng) for _ in 1:64]
        return sqrt(mean(abs2, estimates .- value))
    end
    return (N, rms)
end
```

**GEK surrogate.** We repeat the steps from the previous section with $n$ Sobol points drawn in each chart box. The sample points do not depend on the integrand, so both integrands share them. For each integrand, we fit one surrogate per chart, blend the two, and integrate the result with `fine_rule`. The rule evaluates only the surrogate, so its nodes do not count towards the budget.

``` julia
gek_errors = map((16, 32, 64, 128, 256, 512)) do n
    samples = map(patch -> chart_samples(sphere, StereographicAtlas(), patch, n), sphere_patches)
    errors = map(functions, euclidean_gradients, exact) do f, euclidean_gradient, value
        surrogates = map(sphere_patches, samples) do patch, a
            return chart_gek(sphere, StereographicAtlas(), patch, a, f, euclidean_gradient)
        end
        surrogate = blend_surrogates(sphere, StereographicAtlas(), sphere_patches, surrogates)
        return abs(integrate(sphere, surrogate, fine_rule) - value)
    end
    return (sum(length, samples), errors)
end
```

Finally, we plot the errors on logarithmic axes. Errors below the floating-point resolution of the exact value are raised to that level, since zero cannot be shown on a logarithmic axis.

``` julia
figure = Makie.Figure(size = (850, 330))
for (i, title) in enumerate(("Smooth peak", "Point cusp"))
    ax = Makie.Axis(
        figure[1, i]; title, xlabel = "Integrand evaluations", ylabel = "Error in integral",
        xscale = log10, yscale = log10
    )
    for (label, series) in zip(
            ("Partition of unity", "Spherical t-design", "Monte Carlo RMS", "GEK surrogate"),
            (chart_errors, design_errors, mc_errors, gek_errors)
        )
        Makie.scatterlines!(ax, collect(first.(series)), [max(e[i], eps(exact[i])) for (_, e) in series]; label)
    end
    i == 1 && Makie.axislegend(ax; position = :lb)
end
figure
```

![](integration_files/figure-commonmark/cell-17-output-1.png)

Spherical t-designs work well, although they only work for the sphere, while other methods can be applied to a wide range of manifolds and manifolds with corners. Also note that the regularization of the GEK covariance matrix limits its accuracy: doubling the number of points does not reduce the error for the peak much below $10^{-6}$. Fitting the surrogates takes most of the computing time in this comparison.

### Chart constructions on other compact manifolds

**Embedded torus.** A chart of the `DefaultTorusAtlas` is indexed by a pair of angle offsets $(\theta_0,\phi_0)$. It maps the local parameters $a=(a_1,a_2)$ to the point with angle $\theta=\theta_0+a_1$ around the tube of radius $r$ and angle $\phi=\phi_0+a_2$ around the $z$-axis,

``` math
\varphi_{(\theta_0,\phi_0)}^{-1}(a) = \bigl((R+r\cos\theta)\cos\phi,\ (R+r\cos\theta)\sin\phi,\ r\sin\theta\bigr).
```

We use the four charts with offsets $(\theta_0,\phi_0)\in\{0,-\pi\}^2$, each with the coordinate box $B=[-L,L]^2$ for $L=3\pi/4$. Since $L<\pi$, the box is mapped injectively into the torus.

The bump of each chart is a product of two one-dimensional bumps, one for each angle,

``` math
b_{(\theta_0,\phi_0)}(p) = \beta\bigl(\theta(p)-\theta_0\bigr)\,\beta\bigl(\phi(p)-\phi_0\bigr),
\qquad \beta(t) = \eta(\cos t-\cos L),
```

where $\theta(p)$ and $\phi(p)$ are the angles of $p$, so the arguments of $\beta$ are the local parameters of $p$ returned by `get_parameters`. Since $\cos t>\cos L$ exactly when $t$ is within $L$ of a multiple of $2\pi$, the factor $\beta(\theta(p)-\theta_0)$ is positive precisely on the arc of half-width $L$ around $\theta_0$, and the same holds for $\phi$. The bump is therefore supported in the image of the box $B$. Because $\beta$ is $2\pi$-periodic, the bump does not depend on which representative of an angle is used, in particular not across the seam at $\pm\pi$, where the angles computed from $p$ jump by $2\pi$. Every angle is within $\pi/2<L$ of $0$ or of $-\pi$, so at every point one of the two $\theta$ factors and one of the two $\phi$ factors are positive, and the four bumps have a positive sum everywhere on the torus.

In chart $(\theta_0,\phi_0)$, the metric is $\operatorname{diag}\bigl(r^2,(R+r\cos(\theta_0+a_1))^2\bigr)$, so the volume density is $r(R+r\cos(\theta_0+a_1))$. The exact area of the torus is $4\pi^2Rr$.

``` julia
torus = Manifolds.EmbeddedTorus(3.0, 1.0)
torus_atlas = Manifolds.DefaultTorusAtlas()
L = 3π / 4
torus_patches = map(Iterators.product((0.0, -Float64(π)), (0.0, -Float64(π)))) do index
    bump = p -> prod(a -> smooth_cutoff(cos(a) - cos(L)), get_parameters(torus, torus_atlas, index, p))
    return gauss_box_patch(index, L, 2, 64, bump)
end
torus_rule = partition_of_unity_quadrature(torus, torus_atlas, vec(torus_patches))
integrate(torus, _ -> 1, torus_rule), 4π^2 * torus.R * torus.r
```

    (118.43532800249237, 118.4352528130723)

**Real Grassmannian.** A point of $\operatorname{Gr}(n,k)$ is represented by an $n\times k$ matrix $P$ with orthonormal columns, $P^\mathsf{T}P=I_k$, where $P$ and $PQ$ represent the same point for every orthogonal $k\times k$ matrix $Q$. The index of a chart of the [`GrassmannAtlas`](@ref) is not a single number but a set $i\subseteq\{1,\dots,n\}$ of $k$ row indices, so there are $C=\binom{n}{k}$ charts. The set $j=\{1,\dots,n\}\setminus i$ contains the remaining $n-k$ row indices. We write $P_i$ and $P_j$ for the submatrices of $P$ consisting of the rows in $i$ and in $j$. Chart $i$ contains the points for which the $k\times k$ matrix $P_i$ is invertible. The parameters of such a point are the entries of the $(n-k)\times k$ matrix

``` math
Z = P_j P_i^{-1}.
```

In terms of the subspace spanned by the columns of $P$, the set $i$ selects $k$ entries of a vector $x\in\mathbb R^n$ that can be chosen freely, and the entries in $j$ are then determined by $x_j=Zx_i$. For example, a point of $\operatorname{Gr}(3,1)$ is a line through the origin in $\mathbb R^3$. The chart $i=\{1\}$, with $j=\{2,3\}$, contains the lines on which $x_1$ is not identically zero and describes each of them by the two ratios $x_2/x_1$ and $x_3/x_1$.

The parameters do not depend on the representative, since $(PQ)_j(PQ)_i^{-1}=P_jQQ^{-1}P_i^{-1}$. In the other direction, the chart places $Z$ in the rows $j$ and the identity in the rows $i$, and orthonormalizes the columns.

*Bumps.* By the [Cauchy–Binet formula](https://en.wikipedia.org/wiki/Cauchy%E2%80%93Binet_formula), $1=\det(P^\mathsf{T}P)=\sum_i\det(P_i)^2$, where the sum runs over all $C$ sets of $k$ rows. We use the bumps $b_i(P)=\eta(C\det(P_i)^2-1/2)$. Since $\det((PQ)_i)=\det(P_i)\det(Q)$ and $\det(Q)=\pm1$, they do not depend on the representative either. At least one of the $C$ terms of the sum is at least $1/C$, and the corresponding bump is positive, so the bumps have a positive sum everywhere. Moreover, $b_i$ vanishes wherever $P_i$ is singular, so it is supported in chart $i$.

*Coordinate box.* Let $r\in j$ be a row and $s\in\{1,\dots,k\}$ a column of $Z$. The row $z=P_rP_i^{-1}$ of $Z$ that corresponds to $r$ solves the linear system $P_i^\mathsf{T}z^\mathsf{T}=P_r^\mathsf{T}$. By [Cramer’s rule](https://en.wikipedia.org/wiki/Cramer%27s_rule),

``` math
Z_{rs} = z_s = \frac{\det\bigl(P_i \text{ with its } s\text{th row replaced by } P_r\bigr)}{\det(P_i)}.
```

Up to sign, the numerator is the minor $\det(P_{i'})$ for the set of $k$ rows $i'$ obtained from $i$ by replacing its $s$th element with $r$. By Cauchy–Binet, $\det(P_{i'})^2\le 1$. On the support of $b_i$, we have $\det(P_i)^2>1/(2C)$, hence $|Z_{rs}|<\sqrt{2C}$. The box $[-\sqrt{2C},\sqrt{2C}]^{k(n-k)}$ thus contains the support of the bump in every chart.

The volume density in this chart is $\det(I_k+Z^\mathsf{T}Z)^{-n/2}$. It is derived in the documentation of [`log_local_metric_density`](@ref log_local_metric_density(::Grassmann{ℝ}, ::GrassmannAtlas, ::AbstractVector, ::Any)) for the `GrassmannAtlas`, which `partition_of_unity_quadrature` calls. The example below uses $\operatorname{Gr}(3,1)$, the real projective plane, with $C=3$ charts. Its area is $2\pi$, half of the area of the round $S^2$ that covers it twice.

``` julia
grassmann = Grassmann(3, 1)
row_sets = ([1], [2], [3])
C = length(row_sets)
grassmann_patches = map(row_sets) do rows
    bump = p -> smooth_cutoff(C * abs2(det(p[rows, :])) - 0.5)
    return gauss_box_patch(rows, sqrt(2C), manifold_dimension(grassmann), 96, bump)
end
grassmann_rule = partition_of_unity_quadrature(grassmann, GrassmannAtlas(), grassmann_patches)
integrate(grassmann, _ -> 1, grassmann_rule), 2π
```

    (6.283123466220468, 6.283185307179586)

For `ProductAtlas` with a product metric, take products of the factor patches and bumps. The normalizing sum factors, as does the volume density, so the product nodes and product weights give the corresponding quadrature. The number of nodes also multiplies, which limits tensor rules in high dimensions.

The same construction works for any compact manifold with chart parametrizations and a local metric.

## Distributions

We will now try to verify that volume density correction correctly changes probability density of an exponential-wrapped normal distribution.
`pdf_tangent_space` (defined in the next code block) represents probability density of a normally distributed random variable $X_T$ in the tangent space $T_p \mathcal{M}$.
Its probability density (with respect to the Lebesgue measure of the tangent space) is $f_{X_T}\colon T_p \mathcal{M} \to ℝ$.

`pdf_manifold` (defined below) refers to the probability density of the distribution $X_M$ from the tangent space $T_p \mathcal{M}$ wrapped using exponential map on the manifold.
The formula for probability density with respect to pushforward measure of the Lebesgue measure in the tangent space reads

``` math
f_{X_M}(q) = \sum_{X \in T_p\mathcal{M}, \exp_p(X)=q} \frac{f_{X_T}(X)}{\theta_p(X)}
```

[`volume_density`](@ref) function calculates the correction $\theta_p(X)$.

``` julia
function pdf_tangent_space(M::AbstractManifold, p)
    return pdf(MvNormal(zeros(manifold_dimension(M)), 0.2 * I), p)
end

function pdf_manifold(M::AbstractManifold, q)
    p = [1.0, 0.0, 0.0]
    X = log(M, p, q)
    Xc = get_coordinates(M, p, X, DefaultOrthonormalBasis())
    vd = abs(volume_density(M, p, X))
    if vd > eps()
        return pdf_tangent_space(M, Xc) / vd
    else
        return 0.0
    end
end

println(simple_mc_integrate(Sphere(2), pdf_manifold; N = 1000000))
```

    0.9985503453781284

The function `simple_mc_integrate`, defined in the previous section, is used to verify that the density integrates to 1 over the manifold.

Note that our `pdf_manifold` implements a simplified version of $f_{X_M}$ which assumes that the probability mass of `pdf_tangent_space` outside of (local) injectivity radius at $p$ is negligible.
In such case there is only one non-zero summand in the formula for $f_{X_M}(q)$, namely $X=\log_p(q)$.
Otherwise we would have to consider other vectors $Y\in T_p \mathcal{M}$ such that $\exp_p(Y) = q$ in that sum.

Remarkably, exponential-wrapped distributions possess three important qualities [ChevallierLiLuDunson:2022](@cite):

- Densities of $X_M$ are explicit. There is no normalization constant that needs to be computed like in truncated distributions.
- Sampling from $X_M$ is easy. It suffices to get a sample from $X_T$ and pass it to the exponential map.
- If mean of $X_T$ is 0, then there is a simple correspondence between moments of $X_M$ and $X_T$, for example $p$ is the mean of $X_M$.

## Kernel density estimation

We can also make a Pelletier’s isotropic kernel density estimator. Given points $p_1, p_2, \dots, p_n$ on $d$-dimensional manifold $\mathcal M$
the density at point $q$ is defined as

``` math
f(q) = \frac{1}{n h^d} \sum_{i=1}^n \frac{1}{\theta_q(\log_q(p_i))}K\left( \frac{d(q, p_i)}{h} \right),
```

where $h$ is the bandwidth, a small positive number less than the injectivity radius of $\mathcal M$ and $K\colonℝ\toℝ$ is a kernel function.
Note that Pelletier’s estimator can only use radially-symmetric kernels.
The radially symmetric multivariate Epanechnikov kernel used in the example below is described in [LangreneWarin:2019](@cite).

``` julia
struct PelletierKDE{TM <: AbstractManifold, TPts <: AbstractVector}
    M::TM
    bandwidth::Float64
    pts::TPts
end

(kde::PelletierKDE)(::AbstractManifold, p) = kde(p)
function (kde::PelletierKDE)(p)
    n = length(kde.pts)
    d = manifold_dimension(kde.M)
    sum_kde = 0.0
    function epanechnikov_kernel(x)
        if x < 1
            return gamma(2 + d / 2) * (1 - x^2) / (π^(d / 2))
        else
            return 0.0
        end
    end
    for i in 1:n
        X = log(kde.M, p, kde.pts[i])
        Xn = norm(kde.M, p, X)
        sum_kde += epanechnikov_kernel(Xn / kde.bandwidth) / volume_density(kde.M, p, X)
    end
    sum_kde /= n * kde.bandwidth^d
    return sum_kde
end

M = Sphere(2)
pts = rand(M, 8)
kde = PelletierKDE(M, 0.7, pts)
println(simple_mc_integrate(Sphere(2), kde; N = 1000000))
println(kde(rand(M)))
```

    1.0008218399304114
    0.12310061027997947

## Technical notes

This section contains a few technical notes that are relevant to the problem of integration on manifolds but can be freely skipped on the first read of the tutorial.

### Conflicting statements about volume of a manifold

[`manifold_volume`](@ref) and [`volume_density`](@ref) are closely related to each other, though very few sources explore this connection, and some even claiming a certain level of arbitrariness in defining `manifold_volume`.
Volume is sometimes considered arbitrary because Riemannian metrics on some spaces like the manifold of rotations are defined with arbitrary constants.
However, once a constant is picked (and it must be picked before any useful computation can be performed), all geometric operations must follow in a consistent way: inner products, exponential and logarithmic maps, volume densities, etc.
`Manifolds.jl` consistently picks such constants and provides a unified framework, though it sometimes results in picking a different constant than what is the most popular in some sub-communities.

### Haar measures

On a Lie group $G$, we can ask that translating a region preserve its volume.
A left Haar measure $\mu$ satisfies $\mu(aA) = \mu(A)$ for every $a \in G$ and every [Borel set](https://en.wikipedia.org/wiki/Borel_set) $A \subseteq G$.
For a right Haar measure the corresponding condition is $\mu(Aa) = \mu(A)$ [Tornier:2020](@cite).

If the Riemannian metric is left-invariant, each left translation $p \mapsto ap$ is an isometry and therefore preserves Riemannian volume.
Thus the Riemannian volume measure is a left Haar measure.
Similarly, a right-invariant metric gives a right Haar measure.
Since left Haar measures are unique up to a positive constant, any two left-invariant metrics give proportional volume measures, and the same holds for right-invariant metrics.
In general, left and right Haar measures need not be proportional.

Can we obtain every Haar measure this way?
On an $n$-dimensional Lie group, multiplying the metric by a constant $c > 0$ multiplies its volume measure by $c^{n/2}$.
To see this, let $g = (g_{ij})$ be the matrix of the metric $g$ in local chart with parameters $a$.
The Riemannian volume element is $\mathrm{d}V(p) = \sqrt{\det g}\,\mathrm{d}a$, where $\mathrm{d}a$ denotes Lebesgue measure.
Rescaling $g$ by $c$ multiplies each of the $n$ rows of $g$ by $c$, so $\det(cg) = c^n \det g$.
Taking the square root gives the scaling factor $c^{n/2}$.

For $n > 0$, we can therefore obtain any left Haar measure by rescaling a left-invariant metric, and similarly for right Haar measures.
For $n = 0$, the scaling factor is always $1$.
In this case $G$ is discrete, and each tangent space contains only the zero vector, so there is just one Riemannian metric.
Its volume measure assigns mass $1$ to each point (the counting measure), whereas a Haar measure can assign any fixed positive mass to each point.

## Literature

``` @bibliography
Pages = ["integration.md"]
Canonical=false
```

 ```@raw html 
 <details> 
   <summary>Technical Details</summary> 
 ``` 

This tutorial is cached. It was last run on the following package versions.

    Status `~/.julia/dev/Manifolds/tutorials/Project.toml`
      [1a22d4ce] BoundaryValueDiffEqMIRK v1.19.4
      [336ed68f] CSV v1.3.0
      [13f3f980] CairoMakie v0.15.17
      [a93c6f00] DataFrames v1.8.3
    ⌃ [459566f4] DiffEqCallbacks v4.20.1
    ⌃ [31c24e10] Distributions v0.25.136
      [442a2c76] FastGaussQuadrature v1.3.0
      [1baab800] HybridArrays v0.4.16
    ⌃ [de52edbc] Integrals v5.6.1
      [9d80ff41] ManifoldMakie v0.1.3
      [1cead3c2] Manifolds v0.11.39 `.`
      [3362f125] ManifoldsBase v2.6.6
      [6f286f6a] MultivariateStats v0.10.5
      [51fcb6bd] NamedColors v0.2.3
    ⌃ [1dea7af3] OrdinaryDiffEq v7.8.3
      [91a5bcdd] Plots v1.41.11
    ⌃ [731186ca] RecursiveArrayTools v4.7.0
      [276daf66] SpecialFunctions v2.9.2
    ⌃ [90137ffa] StaticArrays v1.9.26
    ⌃ [6fc51010] Surrogates v9.0.1
      [d6f4376e] Markdown v1.11.0
    Info Packages marked with ⌃ have new versions available and may be upgradable.

This tutorial was last rendered December 28, 2026, 21:10:46.

```@raw html 
</details> 
``` 
